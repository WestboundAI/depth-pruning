"""Calibration and validation data for Ultralytics YOLO detectors."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

if TYPE_CHECKING:
    from ultralytics import YOLO

COCO_YAML = "coco.yaml"  # ships with Ultralytics
_COCO_LABELS = "coco2017labels.zip"  # Ultralytics' box labels and image lists
_COCO_VAL_IMAGES = "http://images.cocodataset.org/zips/val2017.zip"


def fetch_coco_val2017() -> None:
    """Download COCO val2017 unless Ultralytics already finds it.

    ``coco.yaml`` ships with Ultralytics, and its own download script fetches
    the train and test images as well (about 26 GB). These examples read only
    the validation split, so they fetch that first: Ultralytics' labels (49 MB)
    and the 5,000 val2017 images (816 MB), into Ultralytics' datasets directory.
    If that leaves the split missing, this raises instead of letting the full
    download start.
    """
    from ultralytics.data.utils import check_det_dataset
    from ultralytics.utils import ASSETS_URL, DATASETS_DIR
    from ultralytics.utils.downloads import download

    try:
        check_det_dataset(COCO_YAML, autodownload=False)
        return
    except FileNotFoundError:
        pass
    root = Path(DATASETS_DIR) / "coco"
    print(f"Downloading COCO val2017 to {root}", flush=True)
    download(f"{ASSETS_URL}/{_COCO_LABELS}", dir=root.parent, delete=True, exist_ok=True)
    download(_COCO_VAL_IMAGES, dir=root / "images", delete=True)
    check_det_dataset(COCO_YAML, autodownload=False)


def resolve_data_yaml(data_yaml: str) -> str:
    """Return *data_yaml* as Ultralytics takes it; ``coco.yaml`` gets val2017 first."""
    path = Path(data_yaml)
    if path.is_file():
        return str(path.resolve())
    if data_yaml == COCO_YAML:
        fetch_coco_val2017()
    return data_yaml


@dataclass
class YoloCalibrationSetup:
    """Raw calibration batches plus normalized, device-ready tracing inputs."""

    dataloader: DataLoader
    imgsz: int
    example_inputs: torch.Tensor
    image_files: frozenset[str] = frozenset()


@dataclass
class YoloValSetup:
    """Reusable Ultralytics val validator + dataloader (build once per run)."""

    yolo: YOLO
    validator: Any
    loader: DataLoader
    device: str

    def reset_metrics(self) -> None:
        """Clear mAP accumulators before another ``run_graph_module_val`` pass."""
        from ultralytics.utils.torch_utils import unwrap_model

        self.validator.init_metrics(unwrap_model(self.yolo.model))


def example_inputs_from_batch(
    batch: dict[str, torch.Tensor],
    example_batch: int,
) -> torch.Tensor:
    """At least two tracing rows so export can infer a dynamic batch dimension.

    Export specializes singleton dimensions even with ``Dim.AUTO``. If the
    loader supplies only one image, duplicate it for tracing only; calibration
    continues to consume the original batches, including singleton remainders.
    """
    n = min(max(2, example_batch), int(batch["img"].shape[0]))
    images = batch["img"][:n]
    if n == 1:
        images = torch.cat((images, images), dim=0)
    return images.contiguous()


class _YoloSubset(Dataset):
    """``Subset`` that forwards ``collate_fn`` (required by ``build_dataloader``)."""

    def __init__(self, dataset: Dataset, indices: list[int]):
        self.dataset = dataset
        self.indices = indices
        self.collate_fn = getattr(dataset, "collate_fn", None)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        return self.dataset[self.indices[idx]]


def _sample_indices(
    dataset_len: int,
    size: int,
    seed: int | None,
    *,
    seed_offset: int = 0,
) -> list[int]:
    """Shuffled index subset (``seed + seed_offset`` for calib vs val separation)."""
    k = min(size, dataset_len)
    gen = torch.Generator()
    gen.manual_seed(0 if seed is None else int(seed) + seed_offset)
    return torch.randperm(dataset_len, generator=gen)[:k].tolist()


def _validation_indices(
    files: list[str],
    val_size: int,
    seed: int | None,
    exclude: frozenset[str],
) -> list[int]:
    """Indices of the validation images, without those in *exclude* (the calibration subset).

    A positive *val_size* draws that many of the rest with ``seed + 1``; 0 takes them all.
    """
    keep = [i for i, file in enumerate(files) if file not in exclude]
    if not keep:
        raise ValueError("Every validation image is a calibration image; "
                         "use other --data or a smaller --calib-size")
    if val_size > 0:
        return [keep[j] for j in _sample_indices(len(keep), val_size, seed, seed_offset=1)]
    return keep


def _build_yolo_val_dataset(
    det_model: nn.Module,
    data_yaml: str,
    *,
    imgsz: int,
    workers: int,
    batch: int = 1,
    rect: bool = False,
):
    from ultralytics.cfg import get_cfg
    from ultralytics.data import build_yolo_dataset
    from ultralytics.data.utils import check_det_dataset

    data_yaml = resolve_data_yaml(data_yaml)
    data = check_det_dataset(data_yaml)
    stride = int(max(det_model.stride.max().item(), 32))
    cfg = get_cfg(overrides={
        "data": data_yaml,
        "imgsz": imgsz,
        "batch": batch,
        "workers": workers,
        "task": "detect",
    })
    dataset = build_yolo_dataset(
        cfg,
        data["val"],
        batch=batch,
        data=data,
        mode="val",
        rect=rect,
        stride=stride,
    )
    return dataset, data, cfg


def preprocess_yolo_batch(batch: dict, device: str) -> dict:
    """Move a raw batch to *device* and normalize uint8 images once, in place.

    Mirrors ``DetectionTrainer.preprocess_batch``; callers must supply raw
    images in [0, 255], not already-normalized images.
    """
    torch_device = torch.device(device)
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            batch[k] = v.to(torch_device, non_blocking=torch_device.type == "cuda")
    batch["img"] = batch["img"].float() / 255
    return batch


def make_yolo_calibration_setup(
    det_model: nn.Module,
    *,
    data_yaml: str = COCO_YAML,
    calib_size: int,
    imgsz: int = 640,
    batch_size: int = 4,
    device: str = "cpu",
    workers: int = 4,
    example_batch: int = 2,
    seed: int | None = None,
) -> YoloCalibrationSetup:
    """Build a random val-split subset for calibration.

    Randomly samples ``calib_size`` images from the val split (reproducible with
    *seed*) and serves them in that order on every pass. Activation calibration
    runs its forward function twice, and both passes must read the same batches.

    The returned loader yields raw batches, which :mod:`Yolov.utils._utils`
    normalizes with :func:`preprocess_yolo_batch`. Only ``example_inputs``
    are already normalized and moved to *device*.

    Uses ``rect=False`` (required for a random ``_YoloSubset``; ``rect=True``
    assumes sorted indices and breaks ``collate_fn``).
    """
    from ultralytics.data import build_dataloader

    dataset, data, cfg = _build_yolo_val_dataset(
        det_model, data_yaml, imgsz=imgsz, workers=workers,
        batch=batch_size, rect=False,
    )
    indices = _sample_indices(len(dataset), calib_size, seed)
    if not indices:
        raise RuntimeError(f"No calibration images from dataset {data_yaml!r}")
    calib_dataset = _YoloSubset(dataset, indices)

    dataloader = build_dataloader(
        calib_dataset,
        batch=batch_size,
        workers=workers,
        shuffle=False,
        rank=-1,
    )

    det_model.nc = data["nc"]
    det_model.names = data["names"]
    det_model.args = cfg

    # Build a tracing batch without consuming the calibration iterator.
    trace_size = min(len(indices), batch_size, max(2, example_batch))
    trace_batch = dataset.collate_fn([dataset[i] for i in indices[:trace_size]])
    example_inputs = example_inputs_from_batch(preprocess_yolo_batch(trace_batch, device), example_batch)

    files = getattr(dataset, "im_files", None)
    return YoloCalibrationSetup(
        dataloader=dataloader,
        imgsz=imgsz,
        example_inputs=example_inputs,
        image_files=frozenset() if files is None else frozenset(files[i] for i in indices),
    )


def make_yolo_val_setup(
    yolo: YOLO,
    data_yaml: str,
    *,
    imgsz: int,
    device: str,
    val_size: int = 0,
    seed: int | None = None,
    workers: int = 4,
    exclude_files: frozenset[str] = frozenset(),
) -> YoloValSetup:
    """Build validator + val dataloader (batch=1, ``rect=False``) over :func:`_validation_indices`."""
    from ultralytics.data import build_dataloader
    from ultralytics.data.utils import check_det_dataset
    from ultralytics.utils.torch_utils import unwrap_model
    from Yolov.utils.model_adapters import output_device

    data_yaml = resolve_data_yaml(data_yaml)
    val_args = {
        **yolo.overrides,
        "rect": False,
        "batch": 1,
        "workers": workers,
        "mode": "val",
        "imgsz": imgsz,
    }
    validator = yolo._smart_load("validator")(args=val_args, _callbacks=yolo.callbacks)
    validator.stride = 32
    validator.data = check_det_dataset(data_yaml)
    validator.init_metrics(unwrap_model(yolo.model))
    validator.device = output_device(device)

    dataset, _data, _cfg = _build_yolo_val_dataset(
        yolo.model, data_yaml, imgsz=imgsz, workers=workers, batch=1,
    )
    loader = build_dataloader(
        _YoloSubset(dataset, _validation_indices(dataset.im_files, val_size, seed, exclude_files)),
        batch=1,
        workers=workers,
        shuffle=False,
        rank=-1,
    )
    return YoloValSetup(yolo=yolo, validator=validator, loader=loader, device=device)
