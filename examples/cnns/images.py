"""ImageNet images for calibration and top-1: a public set of 5,000, or your own folder.

The public set is the ``test`` split of ``timm/mini-imagenet`` on the Hugging Face Hub: 5,000
images of the ImageNet validation set at their original size, 50 for each of 100 classes. The
first call downloads its two files (662 MB) into the Hub's cache. Labels are the 1000-way
ImageNet indices, so a pretrained classifier needs no change::

    preset = models.get_model_weights("resnet50").DEFAULT.transforms()
    calibration, evaluation = split(load_samples(), 512)
    batches = ImageBatches(calibration, preset, batch_size=16, device="cpu")
    print(top1(model, ImageBatches(evaluation, preset, batch_size=25, device="cpu")))
"""
from __future__ import annotations

import json
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torchvision.datasets import ImageFolder
from torchvision.transforms import functional as F

REPOSITORY = "timm/mini-imagenet"
REVISION = "bd8779f9d33c061ea6e75fdd3bce4e43dd679060"
FILES = ("data/test-00000-of-00002.parquet", "data/test-00001-of-00002.parquet")

Sample = tuple["bytes | str", int]
"""An image, as the bytes or the path of its file, and its ImageNet class index."""

_INDEX_PATH = Path(__file__).with_name("imagenet_class_index.json")


def _load_wnid_to_idx() -> dict[str, int]:
    raw = json.loads(_INDEX_PATH.read_text())
    return {wnid: int(index) for index, (wnid, _name) in raw.items()}


def _folder_samples(root: Path) -> list[Sample]:
    dataset, index = ImageFolder(root), _load_wnid_to_idx()
    if unknown := [name for name in dataset.classes if name not in index]:
        raise RuntimeError(f"{root} has folders that are not ImageNet synsets ({', '.join(unknown[:5])}). "
                           "Class directories must be WordNet ids such as n01440764.")
    return [(path, index[dataset.classes[label]]) for path, label in dataset.samples]


def load_samples(root: str | Path | None = None) -> list[Sample]:
    """The images of the folder *root*, or the public set without one.

    *root* holds one folder per synset (``n01440764/*.JPEG``), or such folders in ``train``,
    ``val`` and ``test``, which are then pooled in this order.
    """
    if root is None:
        return _public_samples()
    root = Path(root).expanduser()
    splits = [root / name for name in ("train", "val", "test") if (root / name).is_dir()] or [root]
    return [sample for folder in splits for sample in _folder_samples(folder)]


def _public_samples() -> list[Sample]:
    import pyarrow.parquet as parquet
    from huggingface_hub import hf_hub_download

    index, samples = _load_wnid_to_idx(), []
    for name in FILES:
        path = hf_hub_download(REPOSITORY, name, repo_type="dataset", revision=REVISION)
        table = parquet.read_table(path, columns=["image", "label"])
        synsets = json.loads(table.schema.metadata[b"huggingface"])["info"]["features"]["label"]["names"]
        samples += [(image["bytes"], index[synsets[label]])
                    for image, label in zip(table["image"].to_pylist(), table["label"].to_pylist())]
    return samples


def split(samples: list[Sample], calib_size: int, eval_size: int = 0, seed: int = 1234) -> tuple[list[Sample], list[Sample]]:
    """Two random draws without a common image. ``eval_size=0`` evaluates all that calibration leaves."""
    if not 0 < calib_size < len(samples) or calib_size + eval_size > len(samples):
        raise ValueError(f"{len(samples)} images are too few for {calib_size} to calibrate with and "
                         f"{eval_size or 'others'} to evaluate")
    order = torch.randperm(len(samples), generator=torch.Generator().manual_seed(seed)).tolist()
    stop = calib_size + eval_size if eval_size else len(order)
    return [samples[i] for i in order[:calib_size]], [samples[i] for i in order[calib_size:stop]]


class ImageBatches:
    """Batches of normalized images and labels on *device*, the same on every pass.

    *preset* is the checkpoint's own torchvision preset, ``weights.transforms()``. The images
    are resized and cropped once and kept as bytes; each pass normalizes them again.
    """

    def __init__(self, samples: list[Sample], preset, *, batch_size: int, device: str):
        def load(sample: Sample) -> torch.Tensor:
            source, _ = sample
            with Image.open(BytesIO(source) if isinstance(source, bytes) else source) as image:
                image = F.resize(image.convert("RGB"), preset.resize_size, interpolation=preset.interpolation,
                                 antialias=preset.antialias)
                return F.pil_to_tensor(F.center_crop(image, preset.crop_size))

        with ThreadPoolExecutor(8) as pool:
            self.images = torch.stack(list(pool.map(load, samples)))
        self.labels = torch.tensor([label for _, label in samples])
        self.preset, self.batch_size, self.device = preset, batch_size, device

    def __len__(self) -> int:
        """The number of images."""
        return len(self.labels)

    def __iter__(self) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        for images, labels in zip(self.images.split(self.batch_size), self.labels.split(self.batch_size)):
            images = F.normalize(F.convert_image_dtype(images, torch.float), self.preset.mean, self.preset.std)
            yield images.to(self.device), labels.to(self.device)


@torch.no_grad()
def top1(model: nn.Module, batches) -> float:
    """The share of images whose highest logit is their class."""
    model.eval()
    correct = total = 0
    for images, labels in batches:
        correct += int((model(images).argmax(1) == labels).sum())
        total += len(labels)
    return correct / total
