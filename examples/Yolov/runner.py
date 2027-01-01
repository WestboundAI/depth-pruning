"""An Ultralytics detector with COCO images: the pruner, the passes that the scorers read, and mAP."""
from __future__ import annotations

import hashlib
from collections.abc import Iterable
from dataclasses import replace
from pathlib import Path
from typing import Any

from torch import nn

import depth_pruning as dp
from common.runtime import RAND_SEED
from common.task import CATEGORIES, Task
from Yolov.utils._utils import make_activation_calib_fn, warm_gradients
from Yolov.utils.channel_splits import YOLO_ADDITION_POLICY, prepare_yolo_for_pruning
from Yolov.utils.dataset_utils import COCO_YAML, make_yolo_calibration_setup, make_yolo_val_setup
from Yolov.utils.metric_utils import run_graph_module_val
from Yolov.utils.model_adapters import build_pruned_detection_model, raw_predictions


def load_detector(weights: str, device: str) -> tuple[nn.Module, Any]:
    """Load the native checkpoint for baseline validation and detector metadata."""
    from ultralytics import YOLO

    yolo = YOLO(weights)
    return yolo.model.to(device), yolo


def build_pruner(det_model, example_inputs, *, depth_scorer, width_scorer):
    """Trace the detector up to the raw predictions that its loss reads, with a non-singleton batch."""
    trace_model = prepare_yolo_for_pruning(det_model, example_inputs).requires_grad_(True)
    # Rebuild the box grid on each call. The grid cached during tracing has no concrete values.
    trace_model.model[-1].dynamic = True
    return dp.DepthPruner(
        model=trace_model, example_inputs=example_inputs, output_transform=raw_predictions,
        customized_pruners={nn.SiLU: dp.OperationPruner()},
        addition_policy=YOLO_ADDITION_POLICY,
        excluded={f"model.{len(det_model.model)-1}"},
        depth_importance=depth_scorer,
        width_importance=width_scorer,
    )


class Batches:
    """The batches of a loader, read once and kept. Ultralytics changes a batch, so each pass gets its own."""

    def __init__(self, loader: Iterable[dict]):
        self.kept = list(loader)

    def __iter__(self):
        return (dict(batch) for batch in self.kept)


class Detector(Task):
    """An Ultralytics detector on images of COCO val2017."""

    category = CATEGORIES["yolo"]
    model_help = "An Ultralytics detector, such as yolo26n, or your own .pt file"
    own_data = ("--data", "An Ultralytics data file instead of COCO val2017")

    def __init__(self, name: str, device: str, calib_size: int, eval_size: int, data: str | None = None):
        super().__init__(name, device)
        self.detector, yolo = load_detector(name, device)
        setup = make_yolo_calibration_setup(self.detector, data_yaml=data or COCO_YAML, calib_size=calib_size,
                                            device=device, workers=0, seed=RAND_SEED)
        self.evaluation = make_yolo_val_setup(yolo, data or COCO_YAML, imgsz=setup.imgsz, device=device,
                                              val_size=eval_size, seed=RAND_SEED, workers=0,
                                              exclude_files=setup.image_files)
        self.evaluation.validator.args.plots = False  # the metrics need no curve files
        self.evaluation.loader = Batches(self.evaluation.loader)
        # Passes for gradients take four images at once, and measurements one.
        self.batches, images = Batches(setup.dataloader), setup.dataloader.dataset
        self.calibration = replace(self.evaluation, loader=Batches(
            images.collate_fn([images[index]]) for index in range(len(images))))
        self.inputs, self.example = setup.example_inputs, setup.example_inputs[:1]
        weights = Path(yolo.ckpt_path)
        self.checkpoint = f"{weights.name}, sha256 {hashlib.sha256(weights.read_bytes()).hexdigest()[:12]}"
        self.data = Path(data).name if data else "COCO val2017"

    def pruner(self, depth, width):
        """Trace the detector with the selected group and channel scorers."""
        return build_pruner(self.detector, self.inputs, depth_scorer=depth, width_scorer=width)

    def _with_loss(self, pruner):
        return build_pruned_detection_model(pruner.model, self.detector, self.inputs).eval()

    def backward_pass(self, pruner):
        """Return a calibration callback using the detection loss on the traced model."""
        detector, run = self._with_loss(pruner), make_activation_calib_fn(self.batches, self.device)
        return lambda _model: run(detector)

    def weight_gradients(self, pruner):
        """Accumulate detection loss gradients for weight Taylor scoring."""
        warm_gradients(self._with_loss(pruner), self.batches, self.device)

    def measure(self, model, data):
        """Return box mAP averaged over IoU thresholds from 0.50 to 0.95."""
        return float(run_graph_module_val(model, self.detector.model[-1], data)["metrics/mAP50-95(B)"])
