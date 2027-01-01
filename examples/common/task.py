"""What the examples prune: a model with its data, and the metrics and models of the four families.

Each family's ``runner.py`` holds one :class:`Task`. The family's ``main.py`` prunes it with the best
setting, and its ``compare_importance.py`` with every score.
"""
from __future__ import annotations

import argparse
import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import nn

import depth_pruning as dp
from common.report import parameter_count
from common.runtime import resolve_device
from depth_pruning.utils.metrics import count_ops_and_params

# Families and models


@dataclass(frozen=True)
class Category:
    """One family of models: its metric, and what the comparisons measure it with."""

    name: str
    title: str
    metric: str
    calibration: int
    """Samples that the scores may read."""
    evaluation: int
    """Other samples, for the reported numbers."""
    quality: Callable[[float], float]
    """The metric as a positive number, higher is better: what a trial removal measures."""
    shown: Callable[[float], float]
    """The metric as the tables show it, and how: the digits after the point, and which value is the best."""
    digits: int = 1
    best: Callable = max
    removals: int = 8
    """The fewest removals of a run."""
    stop_below: float = 0.02
    """A run also ends when its quality falls below this share of the untouched model's."""


def percent(share: float) -> float:
    """Convert a fraction to the percentage shown in the report."""
    return 100 * share


CATEGORIES = {category.name: category for category in (
    Category("cnns", "CNNs", "top-1", 512, 4488, quality=lambda top1: max(top1, 0.001), shown=percent),
    Category("yolo", "YOLO", "mAP50–95", 128, 500, quality=lambda precision: max(precision, 0.001), shown=percent),
    Category("llms", "Language models", "loss", 16, 32, quality=lambda loss: math.exp(-loss), shown=lambda loss: loss,
             digits=2, best=min, removals=12, stop_below=0),
    Category("speech", "Speech", "word error rate", 64, 200, quality=lambda rate: max(1 - rate, 0.001),
             shown=lambda rate: 100 * min(rate, 1), best=min),
)}


@dataclass(frozen=True)
class Model:
    """A model of the comparisons, by the name that its family loads."""

    name: str
    label: str
    category: str
    remove: float
    """A run goes on until this share of the parameters is gone, in percent."""

    @property
    def stem(self) -> str:
        """Return the checkpoint name without its repository prefix."""
        return self.name.rsplit("/", 1)[-1]


MODELS = {model.name: model for model in (
    Model("resnet50", "ResNet-50", "cnns", 20),
    Model("mobilenet_v2", "MobileNetV2", "cnns", 20),
    Model("mobilenet_v3_small", "MobileNetV3 small", "cnns", 20),
    Model("mobilenet_v3_large", "MobileNetV3 large", "cnns", 20),
    Model("yolov5nu", "YOLOv5nu", "yolo", 10),
    Model("yolov8n", "YOLOv8n", "yolo", 10),
    Model("yolo11n", "YOLO11n", "yolo", 10),
    Model("yolo26n", "YOLO26n", "yolo", 10),
    Model("yolo11l", "YOLO11l", "yolo", 5),
    Model("yolo26l", "YOLO26l", "yolo", 5),
    Model("Qwen/Qwen3-0.6B", "Qwen3-0.6B", "llms", 10),
    Model("Qwen/Qwen2.5-0.5B", "Qwen2.5-0.5B", "llms", 10),
    Model("NousResearch/Llama-3.2-1B", "Llama-3.2-1B", "llms", 10),
    Model("facebook/wav2vec2-base-960h", "Wav2Vec2 Base", "speech", 20),
    Model("openai/whisper-small", "Whisper Small", "speech", 20),
)}


# A model with its data


class Task:
    """A model with its calibration and evaluation data.

    A subclass sets :attr:`calibration`, which scorers can read, and
    :attr:`evaluation`, held-out data for the reported metrics. Both are
    in the form that :meth:`measure` takes.
    """

    category: Category
    model_help: str
    """What the family loads by name, for ``--model``."""
    own_data: tuple[str, str] | None = None
    """The option that brings other data than the family's own, and its help. The task takes it as ``data``."""

    example: torch.Tensor
    """One input, which MACs are counted for."""
    checkpoint: str
    """The exact weights, for the records."""
    data: str
    """The data set, for the records."""

    def __init__(self, name: str, device: str):
        self.name, self.device = name, device

    def pruner(self, depth, width) -> dp.DepthPruner:
        """A pruner with these two scorers over a fresh copy of the checkpoint."""
        raise NotImplementedError

    def rank(self, pruner: dp.DepthPruner) -> list[dp.ScoredGroup]:
        """The groups that compete, lowest score first."""
        return pruner.get_pruning_groups()

    def backward_pass(self, pruner: dp.DepthPruner) -> Callable[[nn.Module], None]:
        """Return the callback for ``pruner.calibrate``, which backpropagates the loss of all calibration data."""
        raise NotImplementedError

    def weight_gradients(self, pruner: dp.DepthPruner) -> None:
        """Leave the gradient of the calibration loss on the weights."""
        raise NotImplementedError

    def measure(self, model: nn.Module, data) -> float:
        """Compute the task metric on the supplied data."""
        raise NotImplementedError

    def evaluate(self, pruner: dp.DepthPruner) -> float:
        """Measure the current model on the held-out evaluation samples."""
        return pruner.measure(lambda model: self.measure(model, self.evaluation))

    def report(self, pruner: dp.DepthPruner) -> str:
        """Format the current parameter count and evaluation metric on one line."""
        return (f"{parameter_count(pruner.model) / 1e6:.2f} M parameters, "
                f"{self.category.metric} {self.evaluate(pruner):.4f}")

    def quality(self, model: nn.Module) -> float:
        """Convert the calibration metric to a positive score where higher is better."""
        return self.category.quality(self.measure(model, self.calibration))

    def macs(self, model: nn.Module) -> float | None:
        """The operations of one input, or ``None`` where they are not counted."""
        return float(count_ops_and_params(model, self.example)[0])


# The command line


def positive(text: str) -> int:
    """A count from the command line."""
    if (count := int(text)) < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return count


def example_parser(task: type[Task], description: str, model: str | None = None) -> argparse.ArgumentParser:
    """The options that the commands of a family share. With a default *model*, those of its ``main.py``.

    The sample counts are those of the results pages.
    """
    category = task.category
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    if model:
        parser.add_argument("--model", default=model, help=f"{task.model_help} ({model})")
        parser.add_argument("--steps", type=positive, default=3, metavar="N", help="Removals, one after the other (3)")
    parser.add_argument("--device", type=resolve_device, default="auto", help="auto is cuda, else mps, else cpu")
    parser.add_argument("--calib-size", type=positive, default=category.calibration, metavar="N",
                        help=f"Calibration samples, which the scores read ({category.calibration})")
    parser.add_argument("--eval-size", type=positive, default=category.evaluation, metavar="N",
                        help=f"Other samples, for the reported numbers ({category.evaluation})")
    parser.set_defaults(data=None)
    if task.own_data:
        option, words = task.own_data
        parser.add_argument(option, dest="data", help=words)
    return parser
