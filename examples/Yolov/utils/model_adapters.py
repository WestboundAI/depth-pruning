"""Adapt the live FX detector to Ultralytics loss and decoding interfaces."""
from __future__ import annotations
import copy
from typing import Any
import torch
from torch import nn
from torch.utils._pytree import tree_map
from ultralytics.nn.tasks import DetectionModel as _DETECTION_MODEL_BASE


def output_device(device) -> torch.device:
    """Where predictions meet the labels: beside the model, or on the CPU for an Apple GPU.

    There, Ultralytics' loss is not always the same for equal predictions: in one run in
    December 2026 (PyTorch 2.10) it changed for 2 of 48 batches, in others for none. So only
    the network runs on the GPU; the loss, the decoder, NMS and the metrics run on the CPU.
    Gradients flow back through the copy.
    """
    device = torch.device(device)
    return torch.device("cpu") if device.type == "mps" else device


def to_device(output, device):
    """Move the tensors of a nested output."""
    return tree_map(lambda t: t.to(device) if isinstance(t, torch.Tensor) else t, output)


def head_on(head: nn.Module, device) -> nn.Module:
    """A copy of a Detect head on *device*, with the strides and anchors that are no buffers."""
    head = copy.deepcopy(head).to(device)
    for name in ("stride", "anchors", "strides"):
        setattr(head, name, getattr(head, name).to(device))
    return head


def raw_predictions(output: tuple[torch.Tensor, dict]) -> tuple[torch.Tensor, ...]:
    """The raw predictions that a detector returns beside its decoded boxes, in an order independent of the dicts."""
    _decoded, predictions = output

    def tensors(branch):
        return (branch["boxes"], branch["scores"], *branch["feats"])

    if "one2many" in predictions:
        return tensors(predictions["one2many"]) + tensors(predictions["one2one"])
    return tensors(predictions)


def _named_predictions(output, head):
    """Restore the names that Ultralytics' criterion and decoder read, in the output of :func:`raw_predictions`."""
    end2end = getattr(head, "end2end", False)
    branch_size = 2 + head.nl
    expected = 2 * branch_size if end2end else branch_size
    if not isinstance(output, (tuple, list)) or len(output) != expected:
        raise TypeError(f"Expected {expected} raw prediction tensors (end2end={end2end})")

    def unpack(branch):
        boxes, scores, *feats = branch
        if not all(isinstance(t, torch.Tensor) for t in branch):
            raise TypeError("Expected tensors for Detect boxes, scores and feature maps")
        if boxes.ndim != 3 or boxes.shape[1] != 4 * head.reg_max:
            raise TypeError(f"Unexpected Detect box logits shape {tuple(boxes.shape)}")
        if scores.shape != (boxes.shape[0], head.nc, boxes.shape[2]) or any(f.ndim != 4 for f in feats):
            raise TypeError("Invalid scores or feature maps in the raw Detect predictions")
        return {"boxes": boxes, "scores": scores, "feats": feats}

    if end2end:
        return {"one2many": unpack(output[:branch_size]), "one2one": unpack(output[branch_size:])}
    return unpack(output)


def _decode_predictions(predictions, head):
    if getattr(head, "end2end", False):
        decoded = head._inference(predictions["one2one"])
        return head.postprocess(decoded.transpose(1, 2))
    return head._inference(predictions)


def yolo_detect_output(output: Any, *, detect_head: nn.Module) -> torch.Tensor:
    """Return native validator input from a detector's own output or from that of its traced graph."""
    if isinstance(output, (tuple, list)) and len(output) == 2:  # Native eval returns (decoded, raw).
        output = output[0]
    if isinstance(output, torch.Tensor):
        axis, width = (-1, 6) if getattr(detect_head, "end2end", False) else (1, 4 + detect_head.nc)
        if output.ndim != 3 or output.shape[axis] != width:
            raise TypeError(f"Unexpected decoded Detect shape {tuple(output.shape)}")
        return output
    with torch.inference_mode(False), torch.no_grad():
        return _decode_predictions(_named_predictions(output, detect_head), detect_head)


class PrunedDetectionModel(_DETECTION_MODEL_BASE):
    """``DetectionModel`` shell that computes Ultralytics' ``loss(batch)`` on the live graph.

    The predictions come from the graph's own Detect head. *detect*, a copy of
    the checkpoint's head, only supplies the decoder and the loss settings; its
    prediction layers never run, so it does not have to follow width edits.
    Loss and decoder run on the device of *detect*, see :func:`output_device`.
    """

    def __init__(self, pruned: nn.Module, detect: nn.Module, *, names: dict[int, str]):
        nn.Module.__init__(self)
        self.model = nn.Sequential(detect)  # first: the loss takes the device of the first parameter
        self.pruned = pruned
        self.save = []
        self.names = names
        self.stride = detect.stride
        self.inplace = True
        self.yaml = {"channels": 3, "nc": int(detect.nc)}

    def _predict_once(self, x, profile=False, visualize=False, embed=None):
        head = self.model[-1]
        predictions = _named_predictions(to_device(self.pruned(x), self.stride.device), head)
        return predictions if self.training else (_decode_predictions(predictions, head), predictions)


def build_pruned_detection_model(
    pruned_model: nn.Module,
    det_model: nn.Module,
    example_inputs: torch.Tensor,
) -> PrunedDetectionModel:
    """Give the traced detector Ultralytics' loss interface; the wrapper shares its weights."""
    from ultralytics.nn.modules.head import Detect
    from ultralytics.nn.tasks import DetectionModel

    if not isinstance(det_model, DetectionModel):
        raise TypeError("det_model must be ultralytics DetectionModel")
    head = det_model.model[-1]
    if not isinstance(head, Detect):
        raise TypeError(f"expected Detect head, got {type(head).__name__}")

    imgsz = int(example_inputs.shape[-1])
    max_stride = int(head.stride.max().item())
    if imgsz % max_stride != 0:
        raise ValueError(f"imgsz={imgsz} must be divisible by stride {max_stride}")

    device = example_inputs.device
    val_model = PrunedDetectionModel(
        pruned_model.to(device), head_on(head, output_device(device)),
        names=getattr(det_model, "names", {i: str(i) for i in range(head.nc)}),
    )
    if hasattr(det_model, "args"):
        val_model.args = det_model.args
    if hasattr(det_model, "hyp"):
        val_model.hyp = det_model.hyp
    return val_model
