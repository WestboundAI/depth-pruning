"""The CNN example's images: folders, the public set's files, the presets and top-1, without a download."""
from __future__ import annotations

import json
from io import BytesIO

import pytest
import torch
from torch import nn

pytest.importorskip("torchvision")
from PIL import Image  # noqa: E402
from torchvision import models  # noqa: E402

from cnns import images  # noqa: E402

TENCH, GOLDFISH = "n01440764", "n01443537"  # ImageNet classes 0 and 1


def _picture(seed: int, size=(300, 260)) -> Image.Image:
    pixels = torch.randint(0, 256, (size[1], size[0], 3), dtype=torch.uint8,
                           generator=torch.Generator().manual_seed(seed))
    return Image.fromarray(pixels.numpy())


def _encoded(picture: Image.Image) -> bytes:
    stream = BytesIO()
    picture.save(stream, "JPEG")
    return stream.getvalue()


def _folder(root, counts) -> None:
    for seed, (name, count) in enumerate(counts.items()):
        (root / name).mkdir(parents=True)
        for i in range(count):
            _picture(10 * seed + i, size=(32, 24)).save(root / name / f"{i}.JPEG")


def test_a_folder_pools_its_splits_in_order_with_imagenet_labels(tmp_path):
    _folder(tmp_path, {f"val/{TENCH}": 1, f"train/{GOLDFISH}": 2, f"train/{TENCH}": 1, f"test/{GOLDFISH}": 1})
    samples = images.load_samples(tmp_path)
    assert [str(path).removeprefix(f"{tmp_path}/").rpartition("/")[0] for path, _ in samples] == [
        f"train/{TENCH}", f"train/{GOLDFISH}", f"train/{GOLDFISH}", f"val/{TENCH}", f"test/{GOLDFISH}"]
    assert [label for _, label in samples] == [0, 1, 1, 0, 1]
    assert images.load_samples(tmp_path / "train") == samples[:3]  # a folder of synsets without splits


def test_the_public_set_is_read_from_its_two_files(tmp_path, monkeypatch):
    """Files in the layout of the Hub: a struct with the encoded image, and an index into the synsets of the split."""
    pyarrow = pytest.importorskip("pyarrow")
    hub = pytest.importorskip("huggingface_hub")
    import pyarrow.parquet as parquet

    pictures = [_encoded(_picture(i)) for i in range(4)]
    features = {"label": {"names": [GOLDFISH, TENCH], "_type": "ClassLabel"}}
    schema = pyarrow.schema([("image", pyarrow.struct([("bytes", pyarrow.binary()), ("path", pyarrow.string())])),
                             ("label", pyarrow.int64())],
                            metadata={"huggingface": json.dumps({"info": {"features": features}})})
    asked = []

    def download(repository, name, *, repo_type, revision):
        asked.append((repository, name, repo_type, revision))
        rows = [{"image": {"bytes": picture, "path": None}, "label": i % 2}
                for i, picture in enumerate(pictures) if i // 2 == images.FILES.index(name)]
        path = tmp_path / f"{images.FILES.index(name)}.parquet"
        parquet.write_table(pyarrow.Table.from_pylist(rows, schema=schema), path)
        return str(path)

    monkeypatch.setattr(hub, "hf_hub_download", download)
    assert images.load_samples() == list(zip(pictures, [1, 0, 1, 0]))
    assert asked == [(images.REPOSITORY, name, "dataset", images.REVISION) for name in images.FILES]


def test_the_two_draws_share_no_image_and_repeat():
    samples = [(str(i), i) for i in range(20)]
    calibration, evaluation = images.split(samples, 5)
    assert sorted(calibration + evaluation) == sorted(samples) and len(calibration) == 5
    assert images.split(samples, 5, 4) == (calibration, evaluation[:4])
    assert images.split(samples, 5, seed=1)[0] != calibration
    for sizes in ((20,), (0,), (5, 16)):
        with pytest.raises(ValueError, match="20 images are too few"):
            images.split(samples, *sizes)
    assert [len(part) for part in images.split(samples, 5, 15)] == [5, 15]


@pytest.mark.parametrize("name", ["resnet50", "mobilenet_v3_small"])
def test_batches_hold_what_the_checkpoints_preset_makes_of_each_image(name, tmp_path):
    preset = models.get_model_weights(name).DEFAULT.transforms()
    encoded = [_encoded(_picture(i)) for i in range(4)]
    path = tmp_path / "gray.png"
    _picture(4).convert("L").save(path)  # some ImageNet files have one channel
    samples = [*((picture, i) for i, picture in enumerate(encoded)), (str(path), 4)]
    batches = images.ImageBatches(samples, preset, batch_size=2, device="cpu")
    assert len(batches) == 5 and [len(labels) for _, labels in batches] == [2, 2, 1]
    expected = torch.stack([preset(Image.open(BytesIO(source) if isinstance(source, bytes) else source).convert("RGB"))
                            for source, _ in samples])
    for _ in range(2):  # every pass gives the same batches
        assert torch.equal(torch.cat([pixels for pixels, _ in batches]), expected)
        assert torch.cat([labels for _, labels in batches]).tolist() == [0, 1, 2, 3, 4]


def test_top1_counts_the_images_whose_highest_logit_is_their_class():
    class Echo(nn.Module):
        def forward(self, x):
            assert not self.training and not torch.is_grad_enabled()
            return x

    logits = torch.eye(4)
    batches = [(logits[:3], torch.tensor([0, 1, 0])), (logits[3:], torch.tensor([3]))]
    assert images.top1(Echo().train(), batches) == 3 / 4
