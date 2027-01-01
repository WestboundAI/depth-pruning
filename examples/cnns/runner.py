"""A torchvision classifier with ImageNet images: the pruner, the passes that the scorers read, and top-1.

Batches are pairs of normalized images and class indices, such as a ``DataLoader`` or
:class:`cnns.images.ImageBatches`. Each pass moves them to the device of the model.
"""
from __future__ import annotations

from collections.abc import Iterable, Iterator

import torch
from torch import nn
from torch.nn import functional as F
from torchvision import models

import depth_pruning as dp
from cnns.images import ImageBatches, load_samples, split, top1
from common.runtime import RAND_SEED
from common.task import CATEGORIES, Task

Batch = tuple[torch.Tensor, torch.Tensor]


def kept_layers(name: str, model: nn.Module) -> set:
    """What stays in the classifier *name*: its first convolution, and the head, which fixes the number of classes.

    A ResNet also keeps its projection shortcuts, and a VGG every linear layer.
    """
    if "resnet" in name:
        return {model.conv1, "downsample", "fc"}  # the blocks have a conv1 too, so the stem goes by its module
    if "vgg" in name:
        return {"features.0", "classifier"}
    convolutions = [module for module in model.modules() if isinstance(module, nn.Conv2d)]
    linear = [module for module in model.modules() if isinstance(module, nn.Linear)]
    return {convolutions[0], linear[-1]}


def build_pruner(name: str, model: nn.Module, example_inputs: torch.Tensor, *, depth_scorer, width_scorer) -> dp.DepthPruner:
    """A pruner over the classifier *name*, which keeps its stem and its classes."""
    return dp.DepthPruner(model, example_inputs=example_inputs, excluded=kept_layers(name, model),
                          depth_importance=depth_scorer, width_importance=width_scorer)


def _on_device_of(model: nn.Module, batches: Iterable[Batch]) -> Iterator[Batch]:
    device = next(model.parameters()).device
    for images, labels in batches:
        yield images.to(device), labels.to(device)


def make_activation_calib_fn(batches: Iterable[Batch]):
    """A repeatable backward pass for activation scorers, which freeze the parameters. Gradients start at the images."""
    def forward_fn(model: nn.Module) -> None:
        for images, labels in _on_device_of(model, batches):
            model.zero_grad(set_to_none=True)
            F.cross_entropy(model(images.detach().requires_grad_(True)), labels).backward()
        model.zero_grad(set_to_none=True)
    return forward_fn


def accumulate_weight_grads(model: nn.Module, batches: Iterable[Batch]) -> None:
    """Leave the gradient of the mean loss over all images on the parameters, for weight Taylor."""
    model.eval().requires_grad_(True)
    model.zero_grad(set_to_none=True)
    count = sum(len(labels) for _, labels in batches)
    for images, labels in _on_device_of(model, batches):
        (F.cross_entropy(model(images), labels, reduction="sum") / count).backward()


class Classifier(Task):
    """A torchvision classifier on ImageNet images, prepared as its checkpoint asks."""

    category = CATEGORIES["cnns"]
    model_help = "A torchvision classifier, such as mobilenet_v2"
    own_data = ("--images", "Your own ImageNet folder instead of the public images")

    def __init__(self, name: str, device: str, calib_size: int, eval_size: int, data=None):
        super().__init__(name, device)
        self.weights = models.get_model_weights(name).DEFAULT
        calibration, evaluation = split(load_samples(data), calib_size, eval_size, RAND_SEED)
        preset = self.weights.transforms()
        self.calibration = list(ImageBatches(calibration, preset, batch_size=16, device=device))
        self.evaluation = ImageBatches(evaluation, preset, batch_size=25, device=device)
        self.example = self.calibration[0][0][:1]
        self.checkpoint = str(self.weights)
        self.data = "own images" if data else "timm/mini-imagenet, test split"

    def pruner(self, depth, width):
        """Load fresh classifier weights and trace the model on the example batch."""
        network = models.get_model(self.name, weights=self.weights).to(self.device).train()
        return build_pruner(self.name, network, self.example, depth_scorer=depth, width_scorer=width)

    def backward_pass(self, pruner):
        """Return the calibration callback for activation gradients on the image batches."""
        return make_activation_calib_fn(self.calibration)

    def weight_gradients(self, pruner):
        """Accumulate classification loss gradients on the current weights."""
        accumulate_weight_grads(pruner.model, self.calibration)

    def measure(self, model, data):
        """Return the fraction of images classified correctly across all batches."""
        return top1(model, data)
