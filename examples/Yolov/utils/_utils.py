"""The gradient passes of YOLO calibration."""
import torch
from torch import nn

from Yolov.utils.dataset_utils import preprocess_yolo_batch


def _flush_virtual_batch_abs_grads(
    model: nn.Module,
    accumulated_abs_grads: dict[nn.Parameter, torch.Tensor],
) -> None:
    with torch.no_grad():
        for param in model.parameters():
            if param.grad is not None:
                if param in accumulated_abs_grads:
                    accumulated_abs_grads[param].add_(param.grad.abs())
                else:
                    accumulated_abs_grads[param] = param.grad.abs()
    model.zero_grad(set_to_none=True)


def warm_gradients(model: nn.Module, dataloader, device: str, *, virtual_batch_size: int = 128) -> int:
    """Leave on each weight the sum of its absolute gradients over virtual batches. Returns the number of images."""
    model.eval().requires_grad_(True)
    acc = {}
    model.zero_grad(set_to_none=True)
    n_samples = 0
    try:
        for batch in dataloader:
            if not len(batch["img"]):
                continue
            batch = preprocess_yolo_batch(batch, device)
            n_samples += len(batch["img"])
            loss, _ = model(batch)
            (loss.sum() / virtual_batch_size).backward()
            if n_samples % virtual_batch_size == 0:
                _flush_virtual_batch_abs_grads(model, acc)
        if not n_samples:
            raise ValueError("Weight Taylor calibration requires at least one image")
        if n_samples % virtual_batch_size:
            _flush_virtual_batch_abs_grads(model, acc)
    except BaseException:
        model.zero_grad(set_to_none=True)
        raise
    for param, total in acc.items():
        param.grad = total
    return n_samples


def make_activation_calib_fn(dataloader, device: str):
    """A repeatable backward pass for activation scorers, which freeze the parameters. Gradients start at the images."""
    def forward_fn(model: nn.Module) -> None:
        for batch in dataloader:
            batch = preprocess_yolo_batch(batch, device)
            batch["img"].requires_grad_(True)
            model.zero_grad(set_to_none=True)
            loss, _ = model(batch)
            loss.sum().backward()
        model.zero_grad(set_to_none=True)
    return forward_fn
