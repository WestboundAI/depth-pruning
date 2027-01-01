"""YOLO calibration consumers must normalize raw image batches exactly once."""

import importlib
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.utils.data import Dataset


class SyntheticYoloDataset(Dataset):
    """Small labelled batches without COCO data or downloaded weights."""

    image = torch.tensor([0, 128, 255], dtype=torch.uint8).view(3, 1, 1).expand(3, 4, 4)

    def __len__(self):
        return 5

    def __getitem__(self, index):
        return {
            "img": self.image.clone(),
            "cls": torch.zeros(2, 1),
            "bboxes": torch.tensor([[0.5, 0.5, 0.25, 0.25]]).repeat(2, 1),
        }

    @staticmethod
    def collate_fn(samples):
        return {
            "img": torch.stack([sample["img"] for sample in samples]),
            "cls": torch.cat([sample["cls"] for sample in samples]),
            "bboxes": torch.cat([sample["bboxes"] for sample in samples]),
            "batch_idx": torch.cat([
                torch.full((len(sample["cls"]),), i, dtype=torch.float32)
                for i, sample in enumerate(samples)
            ]),
        }


class IndexedYoloDataset(SyntheticYoloDataset):
    """Images filled with their index, so the order of a pass is visible."""

    def __getitem__(self, index):
        sample = super().__getitem__(index)
        sample["img"] = torch.full_like(sample["img"], index)
        return sample


def make_setup(monkeypatch, dataset, **kwargs):
    pytest.importorskip("ultralytics")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples" / "Yolov"))
    data_utils = importlib.import_module("Yolov.utils.dataset_utils")
    monkeypatch.setattr(
        data_utils,
        "_build_yolo_val_dataset",
        lambda *args, **kwargs: (dataset, {"nc": 1, "names": {0: "object"}}, SimpleNamespace()),
    )
    return data_utils.make_yolo_calibration_setup(
        nn.Identity(), imgsz=4, workers=0, device="cpu", seed=0, **kwargs,
    )


@pytest.fixture
def calibration_setup(monkeypatch):
    return make_setup(monkeypatch, SyntheticYoloDataset(), calib_size=3, batch_size=2)


class RecordingLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(()))
        self.images = []
        self.input_gradients = []

    def forward(self, batch):
        image = batch["img"]
        self.images.append(image.detach().clone())
        if image.requires_grad:
            image.register_hook(lambda grad: self.input_gradients.append(grad.detach().clone()))
        return self.scale * image.sum(), None


def assert_normalized_images(images, num_samples):
    actual = torch.cat(images)
    expected = (SyntheticYoloDataset.image.float() / 255).expand(num_samples, -1, -1, -1)
    torch.testing.assert_close(actual, expected)


def test_loader_returns_raw_batches_but_tracing_inputs_are_normalized(calibration_setup):
    setup = calibration_setup
    assert len(setup.dataloader.dataset) == 3
    assert_normalized_images([setup.example_inputs], len(setup.example_inputs))
    for _ in range(2):
        batches = list(setup.dataloader)
        assert sorted(len(batch["img"]) for batch in batches) == [1, 2]
        for batch in batches:
            n = len(batch["img"])
            torch.testing.assert_close(batch["img"], SyntheticYoloDataset.image.expand(n, -1, -1, -1))
            assert batch["img"].device.type == "cpu"
            torch.testing.assert_close(batch["batch_idx"], torch.arange(n).float().repeat_interleave(2))
            assert batch["cls"].shape == (2 * n, 1)
            assert batch["bboxes"].shape == (2 * n, 4)


@pytest.mark.parametrize("rows,requested,expected", [(1, 1, 2), (4, 1, 2), (4, 3, 3)])
def test_tracing_batch_avoids_singleton_specialization(calibration_setup, rows, requested, expected):
    data_utils = importlib.import_module("Yolov.utils.dataset_utils")
    images = torch.rand(rows, 3, 4, 4)
    original = images.clone()
    actual = data_utils.example_inputs_from_batch({"img": images}, requested)
    assert actual.shape == (expected, 3, 4, 4)
    assert actual.is_contiguous()
    torch.testing.assert_close(actual, images.expand(2, -1, -1, -1) if rows == 1 else images[:expected])
    torch.testing.assert_close(images, original)


def test_activation_calibration_normalizes_once_on_each_pass(calibration_setup):
    example = importlib.import_module("Yolov.utils._utils")
    model = RecordingLoss()
    model.scale.requires_grad_(False)
    calibrate = example.make_activation_calib_fn(calibration_setup.dataloader, "cpu")
    calibrate(model)
    calibrate(model)
    assert_normalized_images(model.images, num_samples=6)
    gradients = torch.cat(model.input_gradients)
    torch.testing.assert_close(gradients, torch.ones(6, 3, 4, 4))


def test_every_calibration_pass_reads_the_same_batches(monkeypatch):
    """Activation calibration runs its forward twice; both passes must see the same images."""
    setup = make_setup(monkeypatch, IndexedYoloDataset(), calib_size=5, batch_size=2)
    example = importlib.import_module("Yolov.utils._utils")
    model = RecordingLoss()
    calibrate = example.make_activation_calib_fn(setup.dataloader, "cpu")
    passes = []
    for _ in range(3):
        model.images.clear()
        calibrate(model)
        passes.append(torch.cat(model.images))
    assert all(torch.equal(images, passes[0]) for images in passes)


def test_validation_skips_the_calibration_images(monkeypatch):
    class NamedYoloDataset(SyntheticYoloDataset):
        im_files = [f"image{i}.jpg" for i in range(5)]

    setup = make_setup(monkeypatch, NamedYoloDataset(), calib_size=2, batch_size=2)
    data_utils = importlib.import_module("Yolov.utils.dataset_utils")
    files, calibration = NamedYoloDataset.im_files, setup.image_files
    assert len(calibration) == 2 and calibration <= set(files)

    rest = data_utils._validation_indices(files, 0, 0, calibration)
    assert [files[i] for i in rest] == [file for file in files if file not in calibration]
    drawn = data_utils._validation_indices(files, 2, 0, calibration)
    assert len(set(drawn)) == 2 and not {files[i] for i in drawn} & calibration
    assert data_utils._validation_indices(files, 0, 0, frozenset({"other.jpg"})) == [0, 1, 2, 3, 4]
    assert data_utils._validation_indices(files, 2, 0, frozenset()) == data_utils._sample_indices(5, 2, 0, seed_offset=1)
    with pytest.raises(ValueError, match="calibration image"):
        data_utils._validation_indices(files, 0, 0, frozenset(files))


def test_weight_warmup_normalizes_once(calibration_setup):
    example = importlib.import_module("Yolov.utils._utils")
    model = RecordingLoss()
    count = example.warm_gradients(model, calibration_setup.dataloader, "cpu", virtual_batch_size=3)
    assert count == 3
    assert_normalized_images(model.images, num_samples=count)
    torch.testing.assert_close(model.scale.grad, (SyntheticYoloDataset.image.float() / 255).sum())


def test_weight_warmup_preserves_missing_and_measured_zero_across_windows():
    pytest.importorskip("ultralytics")
    from Yolov.utils._utils import warm_gradients

    class Loss(nn.Module):
        def __init__(self):
            super().__init__()
            self.weights = nn.ParameterList(nn.Parameter(torch.ones(())) for _ in range(4))

        def forward(self, batch):
            coefficient = batch["coefficient"]
            active, zero, early, unused = self.weights
            loss = active * coefficient + zero * 0
            if coefficient == 3:
                loss = loss + 2 * early
            return loss, None

    model = Loss()
    def batches():
        return [{"img": torch.ones(1, 1), "coefficient": c} for c in (3, -1, -4)]
    assert warm_gradients(model, batches(), "cpu", virtual_batch_size=2) == 3
    assert [None if p.grad is None else p.grad.item() for p in model.weights] == [3., 0., 1., None]
    for empty in ([], [{"img": torch.empty(0, 1)}]):
        with pytest.raises(ValueError, match="at least one image"):
            warm_gradients(model, empty, "cpu")
        assert all(p.grad is None for p in model.parameters())

    def interrupted():
        yield batches()[0]
        raise RuntimeError("interrupted loader")
    with pytest.raises(RuntimeError, match="interrupted loader"):
        warm_gradients(model, interrupted(), "cpu", virtual_batch_size=2)
    assert all(p.grad is None for p in model.parameters())
