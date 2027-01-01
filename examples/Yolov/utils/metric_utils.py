"""mAP of a traced YOLO detector."""
from __future__ import annotations

import torch
from torch import nn

from Yolov.utils.dataset_utils import YoloValSetup
from Yolov.utils.model_adapters import head_on, output_device, to_device, yolo_detect_output


def run_graph_module_val(model: nn.Module, detect_head: nn.Module, val_setup: YoloValSetup) -> dict[str, float]:
    """mAP: ``model(img)`` → :func:`yolo_detect_output` → ``validator.postprocess``.

    Build *val_setup* once, with :func:`~Yolov.utils.dataset_utils.make_yolo_val_setup`. On an Apple GPU
    only the model runs there, see :func:`~Yolov.utils.model_adapters.output_device`.
    """
    val_setup.reset_metrics()
    validator, device = val_setup.validator, torch.device(val_setup.device)
    labels_device = output_device(device)
    if labels_device != device:
        detect_head = head_on(detect_head, labels_device)
    model.eval()
    for batch in val_setup.loader:
        batch = validator.preprocess(batch)
        with torch.no_grad():
            raw = to_device(model(batch["img"].to(device)), labels_device)
        preds = yolo_detect_output(raw, detect_head=detect_head)
        validator.update_metrics(validator.postprocess(preds), batch)
    return validator.get_stats()
