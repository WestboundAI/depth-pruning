"""The four families on small random models, without downloads: the tasks that the comparisons run, and each main.py."""
from __future__ import annotations

import math
from functools import partial
from types import SimpleNamespace

import pytest
import torch

import depth_pruning as dp
from common import comparison as compare
from common.report import parameter_count
from common.scores import SCORES, WIDTH_SCORERS, RandomGroups
from common.task import MODELS
from tests.helpers.qwen import tiny_language_model


def _check(task, names, steps: int = 2) -> dict[str, dict]:
    """Run each score, and check what every task must hold to."""
    runs = {}
    for name in names:
        score, run = SCORES[name], {}
        compare.prune_and_measure(task, MODELS[task.name], score, WIDTH_SCORERS[score.width], run, lambda: None, steps)
        assert run["end"] in ("steps", "quality") and 1 <= len(run["groups"]) <= steps, (name, run)
        assert run["params"] == sorted(run["params"], reverse=True) and len(set(run["params"])) == len(run["params"])
        assert all(math.isfinite(value) and value >= 0 for value in run["values"])
        runs[name] = run
    # Every run starts from the same checkpoint.
    assert len({(run["params"][0], run["macs"][0], run["values"][0]) for run in runs.values()}) == 1
    assert task.checkpoint and task.data
    return runs


@pytest.fixture
def example(monkeypatch, capsys):
    """Run a ``main.py`` for two removals, and check that it uses the best setting and ranks before each of them."""
    calls, pruners = [], []

    def record(name):
        original = getattr(dp.DepthPruner, name)

        def call(pruner, *args, **kwargs):
            calls.append((name, pruner.graph_version))
            pruners.append(pruner)
            return original(pruner, *args, **kwargs)

        monkeypatch.setattr(dp.DepthPruner, name, call)

    record("calibrate_width")
    record("step")

    def run(main, *options, chooses_channels):
        model = main.main([*map(str, options), "--device", "cpu", "--steps", "2"])
        [pruner] = set(pruners)
        assert type(pruner.depth_importance).__name__ == "TrialRemovalImportance" and pruner.depth_importance.cost is None
        assert isinstance(pruner.width_importance, dp.WidthActivationImportance) and pruner.width_importance.aligns_channels
        measured = ("calibrate_width", "step") if chooses_channels else ("step",)
        assert calls == [(name, version) for version in (1, 2) for name in measured]
        lines = [line.split() for line in capsys.readouterr().out.splitlines() if " M parameters, " in line]
        assert [line[0] for line in lines] == ["untouched:", "1.", "2."] and lines[1][1] != lines[2][1]
        assert all(math.isfinite(float(line[-1])) for line in lines)
        assert model is pruner.model and lines[2][2] == f"{parameter_count(model) / 1e6:.2f}"
        return model

    return run


# CNNs ----------------------------------------------------------------------------------


@pytest.fixture
def photos(tmp_path, monkeypatch):
    """A folder with six images of each of two ImageNet classes. Every network starts from random weights."""
    models = pytest.importorskip("torchvision").models
    from PIL import Image

    for k, synset in enumerate(("n01440764", "n01443537")):
        (tmp_path / synset).mkdir()
        for i in range(6):
            pixels = torch.randint(0, 256, (40, 50, 3), dtype=torch.uint8, generator=torch.Generator().manual_seed(10 * k + i))
            Image.fromarray(pixels.numpy()).save(tmp_path / synset / f"{i}.JPEG")
    original = models.get_model

    def untrained(name, weights):
        assert weights is models.get_model_weights(name).DEFAULT
        torch.manual_seed(0)
        return original(name, weights=None)

    monkeypatch.setattr(models, "get_model", untrained)
    return tmp_path


def test_a_classifier_keeps_its_stem_and_its_classes(photos):
    from cnns.runner import Classifier

    kept = {"resnet50": "conv1", "mobilenet_v3_small": "features.0.0", "shufflenet_v2_x1_0": "conv1.0"}
    for name, stem in kept.items():
        task = Classifier(name, "cpu", 8, 4, photos)
        assert len(task.evaluation) == 4 and sum(len(labels) for _, labels in task.calibration) == 8
        pruner = task.pruner(RandomGroups(0), WIDTH_SCORERS["weight-magnitude"].build())
        roots = " ".join(group.label for group in dp.discover_pruning_groups(pruner))
        last = [module for module, layer in pruner.name_to_module.items() if isinstance(layer, torch.nn.Linear)][-1]
        assert stem not in roots.split() and last not in roots.split() and "downsample" not in roots
    assert task.data == "own images" and "IMAGENET1K" in task.checkpoint
    _check(Classifier("mobilenet_v3_small", "cpu", 4, 2, photos), ["activation-taylor", "weight-taylor"], steps=1)


def test_the_cnn_example(photos, example):
    from cnns import main

    model = example(main, "--model", "mobilenet_v3_small", "--images", photos, "--calib-size", 4, "--eval-size", 2,
                    chooses_channels=True)
    assert model(torch.randn(1, 3, 224, 224)).shape == (1, 1000)


# YOLO ----------------------------------------------------------------------------------


@pytest.fixture
def scenes(tmp_path, monkeypatch):
    """The data file of six images with a box each, and a YOLOv8n with random weights that reads them at 64 pixels."""
    ultralytics = pytest.importorskip("ultralytics")
    from PIL import Image

    from Yolov import runner

    for folder in ("images", "labels"):
        (tmp_path / folder).mkdir()
    for i in range(6):
        pixels = torch.randint(0, 256, (48, 64, 3), dtype=torch.uint8, generator=torch.Generator().manual_seed(i))
        Image.fromarray(pixels.numpy()).save(tmp_path / "images" / f"{i}.jpg")
        (tmp_path / "labels" / f"{i}.txt").write_text(f"{i} 0.5 0.5 0.4 0.4\n")
    names = "".join(f"  {i}: class {i}\n" for i in range(80))
    (tmp_path / "data.yaml").write_text(f"path: {tmp_path}\ntrain: images\nval: images\nnames:\n{names}")
    monkeypatch.setattr(runner, "make_yolo_calibration_setup",  # smaller images than 640 pixels
                        partial(runner.make_yolo_calibration_setup, imgsz=64))
    monkeypatch.chdir(tmp_path)
    torch.manual_seed(0)
    ultralytics.YOLO("yolov8n.yaml").save("yolov8n.pt")
    return tmp_path / "data.yaml"


def test_a_detector_is_measured_on_calibration_and_on_other_images(scenes):
    from Yolov.runner import Detector

    task = Detector("yolov8n", "cpu", 3, 2, str(scenes))
    files = [[batch["im_file"] for batch in data.loader] for data in (task.calibration, task.evaluation)]
    assert [len(found) for found in files] == [3, 2] and not {str(f) for f in files[0]} & {str(f) for f in files[1]}
    assert [len(batch["img"]) for batch in task.batches] == [3]
    assert task.checkpoint.startswith("yolov8n.pt, sha256 ") and task.data == "data.yaml"
    before = [batch["img"].clone() for batch in task.calibration.loader]
    _check(task, ["activation-taylor", "weight-taylor"], steps=1)
    assert all(torch.equal(batch["img"], image) for batch, image in zip(task.calibration.loader, before))


def test_batches_hand_out_fresh_dictionaries():
    pytest.importorskip("ultralytics")
    from Yolov.runner import Batches

    loader = Batches({"img": torch.ones(1) * i} for i in range(2))
    for _ in range(2):
        for i, batch in enumerate(loader):
            assert batch["img"] == i
            batch["img"] = batch["img"] / 255 + 7  # as Ultralytics does


def test_the_yolo_example(scenes, example):
    from Yolov import main

    model = example(main, "--data", scenes, "--calib-size", 2, "--eval-size", 1, chooses_channels=True)
    assert model(torch.rand(3, 3, 64, 64))[0].shape[0] == 3


# Language models -----------------------------------------------------------------------


@pytest.fixture
def texts(monkeypatch):
    """Two-layer models of any family and random tokens. A name that is no family gives a Qwen3."""
    pytest.importorskip("transformers")
    pytest.importorskip("depth_pruning.custom")
    from llms import runner

    def pack(tokenizer, count, length):
        assert tokenizer == "tokenizer" and length == runner.LENGTH
        return [torch.randint(0, 64, (1, length), generator=torch.Generator().manual_seed(i)) for i in range(count)]

    def stub_loader(loader, build):
        def load(name, *, trust_remote_code, **options):
            assert trust_remote_code is False, loader.__name__
            return build(name)

        monkeypatch.setattr(loader, "from_pretrained", load)

    monkeypatch.setattr(runner, "LENGTH", 32)
    monkeypatch.setattr(runner, "pack_sequences", pack)
    stub_loader(runner.AutoTokenizer, lambda name: "tokenizer")
    stub_loader(runner.AutoConfig, lambda name: SimpleNamespace(_commit_hash="0123456789abcdef" if "/" in name else None))
    stub_loader(runner.AutoModelForCausalLM, lambda name: tiny_language_model("Qwen3" if "/" in name else name))
    return runner


def test_a_language_model_ranks_its_residual_blocks(texts):
    task = texts.LanguageModel("Qwen/Qwen3-0.6B", "cpu", 2, 1)
    runs = _check(task, [score for score in SCORES if "llms" in SCORES[score].categories])
    assert all(group.startswith("addition[") for run in runs.values() for group in run["groups"])
    assert len(task.calibration) == 2 and len(task.evaluation) == 1
    assert task.checkpoint == "Qwen/Qwen3-0.6B, revision 0123456789ab"
    assert texts.LanguageModel("Qwen3", "cpu", 2, 1).checkpoint == "Qwen3, revision local"
    assert all(run["macs"] == [None] * len(run["params"]) for run in runs.values())


def test_a_trace_with_another_loss_is_refused(texts, monkeypatch):
    losses = iter([2.0, 2.02])  # of the model, then of its trace
    monkeypatch.setattr(texts, "mean_nll", lambda model, batches: next(losses))
    with pytest.raises(RuntimeError, match="a loss of 2.0200, and the model itself 2.0000"):
        texts.LanguageModel("Qwen3", "cpu", 2, 1).pruner(None, None)


@pytest.mark.parametrize("family", ["Llama", "Qwen2", "Qwen3", "Qwen3_5"])
def test_the_language_model_example(family, texts, example):
    from llms import main

    model = example(main, "--model", family, "--calib-size", 2, "--eval-size", 1, chooses_channels=False)
    assert model(torch.randint(0, 64, (1, 32))).shape == (1, 32, 64)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs an Apple GPU")
def test_a_language_model_gives_the_same_losses_on_an_apple_gpu(texts):
    """The export runs on the CPU, and the graph then moves to the device of the data."""
    cpu, gpu = (_check(texts.LanguageModel("Qwen/Qwen3-0.6B", device, 2, 1), ["activation-taylor"])["activation-taylor"]
                for device in ("cpu", "mps"))
    assert gpu["groups"] == cpu["groups"] and gpu["params"] == cpu["params"]
    assert gpu["values"] == pytest.approx(cpu["values"], abs=1e-4)


# Speech --------------------------------------------------------------------------------


@pytest.fixture
def speech(tmp_path, monkeypatch):
    """One-layer recognizers and noise with a transcript of two words."""
    pytest.importorskip("transformers")
    soundfile = pytest.importorskip("soundfile")
    pytest.importorskip("depth_pruning.custom")
    from speech_models import runner
    from tests.helpers.speech import small_recognizer

    def utterances(split, count, *, seed):
        rows = []
        for i in range(count):
            path = tmp_path / f"{split}-{i}.flac"
            noise = torch.rand(320, generator=torch.Generator().manual_seed(len(split) + i)) - 0.5
            soundfile.write(path, noise.numpy(), 400)
            rows.append((path, f"WORD {i}"))
        return rows

    def load(hub_id, device):
        recognizer = small_recognizer({"facebook": "wav2vec2", "openai": "whisper"}[hub_id.split("/")[0]], monkeypatch, device)
        recognizer.network.model.model.config._commit_hash = "0123456789abcdef"
        return recognizer

    monkeypatch.setattr(runner, "load_recognizer", load)
    monkeypatch.setattr(runner, "utterances", utterances)
    return runner


RECOGNIZERS = ["facebook/wav2vec2-base-960h", "openai/whisper-small"]


@pytest.mark.parametrize("name", RECOGNIZERS)
def test_a_recognizer_starts_each_run_from_its_checkpoint(name, speech):
    task = speech.SpeechRecognizer(name, "cpu", 4, 2)
    assert [len(batch.texts) for batch in task.calibration] == [3, 1] and len(task.evaluation) == 1
    _check(task, [score for score in SCORES if "speech" in SCORES[score].categories])


@pytest.mark.parametrize("name", RECOGNIZERS)
def test_the_speech_example(name, speech, example):
    from speech_models import main

    example(main, "--model", name, "--calib-size", 4, "--eval-size", 2, chooses_channels=False)
