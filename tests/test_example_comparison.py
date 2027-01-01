"""The examples' comparisons on a toy model: every score, the end of a run, resuming, channel choices and the scripts."""
from __future__ import annotations

import json
import math
import re
import subprocess
from pathlib import Path

import pytest
import torch
import torch_pruning as tp
from torch import nn
from torch.nn import functional as F

import common
import depth_pruning as dp
from common import comparison as compare
from common.runtime import RAND_SEED, set_global_seeds
from common.scores import SCORES, WIDTH_SCORERS, LastLayerFirst, OneByOne, RandomChannels, RandomGroups
from common.task import CATEGORIES, MODELS, Task

EXAMPLES = Path(compare.__file__).resolve().parents[1]
FOLDERS = {"cnns": "cnns", "yolo": "Yolov", "llms": "llms", "speech": "speech_models"}  # category: its family's folder
CHANNELS = {"cnns": EXAMPLES / "cnns/run_channels.sh", "yolo": EXAMPLES / "Yolov/run_channels.sh"}
SCRIPTS = {category: EXAMPLES / folder / "run_importance.sh" for category, folder in FOLDERS.items()}
RUN_ALL = EXAMPLES / "run_benchmarks.sh"


class Net(nn.Module):
    """Four residual blocks, and a layer that narrows the features, so that its removal has to drop channels."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 16, 3, padding=1)
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.Conv2d(16, 8 * i, 3, padding=1), nn.BatchNorm2d(8 * i), nn.ReLU(), nn.Conv2d(8 * i, 16, 1))
            for i in range(1, 5))
        self.squeeze = nn.Conv2d(16, 12, 1)
        self.head = nn.Linear(12, 4)

    def forward(self, x):
        x = self.stem(x).relu()
        for block in self.blocks:
            x = x + block(x)
        return self.head(self.squeeze(x).relu().mean((2, 3)))


class Toy(Task):
    """The network on random images, labelled with its own predictions. Its metric is the labels' mean probability."""

    category = CATEGORIES["cnns"]
    own_data = ("--images", "Other images")
    checkpoint, data = "seed 0", "random images"
    made = []

    def __init__(self, name, device, calib_size=0, eval_size=0, data=None):
        super().__init__(name, device)
        self.made.append(self)
        torch.manual_seed(0)
        self.network = Net().eval()
        images = torch.rand(48, 3, 8, 8) * torch.linspace(0.5, 2, 48).view(-1, 1, 1, 1)
        with torch.no_grad():
            labels = self.network(images).argmax(1)
        self.calibration = [(images[:16], labels[:16]), (images[16:24], labels[16:24])]
        self.evaluation = [(images[24:], labels[24:])]
        self.example = images[:1]
        self.pruners = []

    def pruner(self, depth, width):
        torch.manual_seed(0)
        network = Net().train()
        self.pruners.append(dp.DepthPruner(network, example_inputs=self.example, excluded={"stem", "head"},
                                           depth_importance=depth, width_importance=width))
        return self.pruners[-1]

    def backward_pass(self, pruner):
        def run(model):
            for images, labels in self.calibration:
                F.cross_entropy(model(images.clone().requires_grad_()), labels).backward()
        return run

    def weight_gradients(self, pruner):
        pruner.model.eval().requires_grad_(True)
        self.backward_pass(pruner)(pruner.model)

    @torch.no_grad()
    def measure(self, model, data):
        found = [model(images).softmax(1).gather(1, labels[:, None]) for images, labels in data]
        return float(torch.cat(found).mean())


@pytest.fixture
def toy():
    return Toy("resnet50", "cpu")


def _run(task, name, **options) -> dict:
    run, score = {}, SCORES[name]
    compare.prune_and_measure(task, MODELS[task.name], score, WIDTH_SCORERS[options.pop("width", score.width)], run,
                              lambda: None, **options)
    return run


# -- Runs --------------------------------------------------------------------------------


@pytest.mark.parametrize("name", [name for name, score in SCORES.items() if "cnns" in score.categories])
def test_every_score_prunes_until_the_run_ends(name, toy):
    run = _run(toy, name, steps=3)
    assert len(run["groups"]) == len(run["seconds"]) == len(run["candidates"]) == 3
    assert len(run["params"]) == len(run["macs"]) == len(run["values"]) == 4
    assert len(set(run["groups"])) == 3 and "?" not in run["groups"]
    assert run["params"] == sorted(run["params"], reverse=True) and len(set(run["params"])) == 4
    assert run["macs"] == sorted(run["macs"], reverse=True)
    assert all(0 < value < 1 for value in run["values"]) and run["end"] == "steps"
    json.dumps(run, allow_nan=False)
    assert all(parameter.grad is None for parameter in toy.pruners[0].model.parameters())


@pytest.mark.parametrize("name", ["trial-per-parameter", "activation-taylor-per-parameter", "random-2"])
def test_a_run_repeats_itself(name, toy):
    first, second = _run(toy, name, steps=2), _run(toy, name, steps=2)
    del first["seconds"], second["seconds"]
    assert first == second


def test_last_layer_first_walks_back_from_the_end(toy):
    run = _run(toy, "last-layer")
    assert run["groups"] == ["squeeze", *(f"addition[blocks.{i}.3]" for i in (3, 2, 1, 0))]
    assert run["candidates"] == [5, 4, 3, 2, 1] and SCORES["last-layer"].width == "aligned"


def test_the_last_layer_is_the_one_whose_last_module_runs_last():
    """The run decides, not the definition of the network, and an activation counts with its layer."""

    class Branches(nn.Module):
        def __init__(self):
            super().__init__()
            self.right, self.left, self.first = (nn.Conv2d(8, 8, 3, padding=1) for _ in range(3))
            self.act, self.head = nn.ReLU(), nn.Conv2d(16, 4, 1)

        def forward(self, x):
            x = self.first(x)
            left, right = self.left(x), self.right(x)
            return self.head(torch.cat((self.act(left), right), 1))

    pruner = dp.DepthPruner(Branches().eval(), example_inputs=torch.rand(1, 8, 8, 8), excluded={"head"},
                            depth_importance=LastLayerFirst())
    assert [item.group.label for item in pruner.get_pruning_groups()] == ["left", "right", "first"]


def test_a_run_ends_without_groups(toy):
    run = _run(toy, "weight-magnitude")
    assert run["end"] == "no group left" and len(run["groups"]) == len(run["params"]) - 1


@pytest.mark.parametrize("model, params, values, end", [
    ("resnet50", [100, *range(99, 90, -1)], [0.8] * 10, None),  # 9 removals, 9 % of the parameters
    ("resnet50", [100, 70], [0.8, 0.8], None),  # 30 %, 1 removal
    ("resnet50", [100, *range(99, 92, -1), 80], [0.8] * 9, "size"),  # 8 removals, 20 %
    ("yolo11l", [100, *range(99, 92, -1), 95], [0.5] * 9, "size"),  # a large detector stops at 5 %
    ("resnet50", [100, 99], [0.8, 0.0159], "quality"), ("resnet50", [100, 99], [0.8, 0.0161], None),
    ("openai/whisper-small", [100, 99], [0.1, 1.4], "quality"),  # a word error rate above 1
    ("Qwen/Qwen3-0.6B", [100, 99], [3.0, 30.0], None),  # the loss of a language model may grow
    ("Qwen/Qwen3-0.6B", [100, *range(99, 88, -1)], [3.0] * 12, None),  # 11 removals
    ("Qwen/Qwen3-0.6B", [100, *range(99, 87, -1)], [3.0] * 13, "size"),
])
def test_the_end_of_a_run(model, params, values, end):
    assert compare.end_of_run({"params": params, "values": values}, MODELS[model]) == end


def test_a_failed_removal_leaves_the_turn_to_the_next_group(toy, monkeypatch, capsys):
    pruner = toy.pruner(RandomGroups(1), dp.WidthActivationImportance())
    compare.calibrate(toy, pruner, None, WIDTH_SCORERS["aligned"])
    ranked = pruner.get_pruning_groups()
    labels, step = [item.group.label for item in ranked], pruner.step

    def failing(groups):
        if groups[0] is ranked[0]:
            raise ValueError("this edit fails")
        step(groups=groups)

    monkeypatch.setattr(pruner, "step", failing)
    assert compare.remove_lowest(pruner, ranked) == labels[1]
    assert f"{labels[0]} stays: this edit fails" in capsys.readouterr().out

    def exhausted(groups):
        raise RuntimeError("MPS backend out of memory")

    monkeypatch.setattr(pruner, "step", exhausted)
    compare.calibrate(toy, pruner, None, WIDTH_SCORERS["aligned"])
    with pytest.raises(RuntimeError, match="out of memory"):  # no other group may take the turn
        compare.remove_lowest(pruner, pruner.get_pruning_groups())


def test_a_trial_without_memory_ends_the_run(toy, monkeypatch):
    """Its group would get no score, and the next one would go instead."""
    trial, failing = dp.PruningGroup.trial, []

    def exhausted(group, measure):
        if group.label not in failing:
            return trial(group, measure)
        group.unsupported_reason = "Trial edit failed: MPS backend out of memory"
        return None

    monkeypatch.setattr(dp.PruningGroup, "trial", exhausted)
    failing.append(_run(toy, "trial-per-parameter", steps=1)["groups"][0])
    for name in ("trial-per-parameter", "activation-taylor-per-parameter"):
        with pytest.raises(RuntimeError, match=f"{re.escape(failing[0])}: .*out of memory"):
            _run(toy, name, steps=1)
    failing[:] = ["squeeze"]
    with pytest.raises(RuntimeError, match="squeeze: .*out of memory"):
        compare.try_channel_choices(toy, WIDTH_SCORERS["aligned"], {}, lambda: None)


def test_groups_without_a_score_are_reported_once(toy, monkeypatch, capsys):
    score = dp.DepthActivationImportance.score_group

    def partial(self, group):
        if group.label != "squeeze":
            return score(self, group)
        group.unsupported_reason = "nothing known about it"
        return math.inf

    monkeypatch.setattr(dp.DepthActivationImportance, "score_group", partial)
    _run(toy, "activation-taylor", steps=2)
    printed = capsys.readouterr().out
    assert printed.count("get no score") == 1 and "1 of 5 groups get no score. squeeze: nothing known about it" in printed


# -- Width scorers -----------------------------------------------------------------------


def test_only_removals_that_must_drop_channels_are_tried(toy):
    untouched, runs = toy.measure(toy.network, toy.evaluation), {}
    for name, width in WIDTH_SCORERS.items():
        runs[name] = {}
        compare.try_channel_choices(toy, width, runs[name], lambda: None)
        assert runs[name]["groups"] == ["squeeze"] and runs[name]["values"][0] == pytest.approx(untouched)
        assert len(runs[name]["values"]) == len(runs[name]["calibration"]) == 2  # the untouched model comes first
        # Each trial is undone.
        assert toy.measure(toy.pruners[-1].model.eval(), toy.evaluation) == runs[name]["values"][0]
    assert len({run["values"][1] for run in runs.values()}) > 1


def test_the_width_scorer_of_a_trial_run_can_be_changed(toy):
    for name in ("one-by-one", "weight-taylor", "random-1"):
        _run(toy, "trial-per-parameter", width=name, steps=1)
    widths = [type(pruner.width_importance).__name__ for pruner in toy.pruners]
    assert widths == ["OneByOne", "GroupTaylorImportance", "RandomChannels"]


def test_random_orders_differ_between_models(toy):
    other = Toy("mobilenet_v2", "cpu")  # the same network
    orders = [_run(task, name, steps=4)["groups"] for task in (toy, other) for name in ("random-1", "random-2", "random-1")]
    assert orders[0] == orders[2] and orders[3] == orders[5]
    assert len({tuple(order) for order in orders}) == 4


def test_random_orders_repeat_and_differ_between_draws(toy):
    groups = dp.discover_pruning_groups(toy.pruner(RandomGroups(1), dp.WidthActivationImportance()))
    orders = [[scorer.score_group(group) for group in groups] for scorer in map(RandomGroups, (1, 1, 2))]
    assert orders[0] == orders[1] != orders[2]
    pruner = toy.pruners[0]
    cascade = pruner.dep_graph.get_pruning_group(
        pruner.model.get_submodule("stem"), tp.prune_conv_out_channels, list(range(16)))
    scores = [RandomChannels(draw)(cascade) for draw in (1, 1, 2)]
    assert torch.equal(scores[0], scores[1]) and not torch.equal(scores[0], scores[2]) and len(scores[0]) == 16


def test_one_by_one_differs_from_aligned_only_in_the_choice():
    assert issubclass(OneByOne, dp.WidthActivationImportance)
    assert dp.WidthActivationImportance.aligns_channels and not OneByOne.aligns_channels


# -- The command -------------------------------------------------------------------------


@pytest.fixture
def made(monkeypatch):
    """The toys that the command makes."""
    monkeypatch.setattr(Toy, "made", [])
    return Toy.made


def _command(*arguments) -> None:
    compare.main(Toy, "", [*map(str, arguments)])


def test_finished_runs_are_skipped_and_broken_ones_start_again(made, tmp_path, capsys):
    command = ["resnet50", "--device", "cpu", "--steps", 1, "--output", tmp_path, "--scores"]
    _command(*command, "weight-magnitude")
    path = tmp_path / "cnns" / "resnet50_weight-magnitude.json"
    first = json.loads(path.read_text())
    assert (first["model"], first["score"], first["width"], first["end"]) == (
        "resnet50", "weight-magnitude", "weight-magnitude", "steps")
    assert first["checkpoint"] == "seed 0" and first["environment"]["torch"] and first["settings"]["evaluation"] == 4488

    _command(*command, "weight-magnitude", "random-1")
    assert json.loads(path.read_text()) == first
    assert sorted(file.stem for file in path.parent.iterdir()) == ["resnet50_random-1", "resnet50_weight-magnitude"]
    _command(*command, "weight-magnitude", "random-1")
    assert len(made) == 2 and "all 2 runs are finished" in capsys.readouterr().out

    broken = {key: value for key, value in first.items() if key != "end"}
    path.write_text(json.dumps(broken))
    _command(*command, "weight-magnitude")
    assert json.loads(path.read_text())["groups"] == first["groups"] and len(made) == 3
    with pytest.raises(SystemExit, match="delete the file"):
        _command(*command, "weight-magnitude", "--eval-size", 10)


def test_runs_with_another_width_scorer_have_their_own_folder(made, tmp_path):
    command = ["resnet50", "--device", "cpu", "--steps", 1, "--output", tmp_path]
    _command(*command, "--scores", "trial-per-parameter", "--width", "random-1")
    _command(*command, "--scores", "trial-per-parameter", "--width", "aligned")
    _command(*command, "--channels", "aligned", "weight-magnitude")
    assert sorted(str(path.relative_to(tmp_path)) for path in tmp_path.rglob("*.json")) == [
        "channels/resnet50_aligned.json", "channels/resnet50_trial-per-parameter_random-1.json",
        "channels/resnet50_weight-magnitude.json", "cnns/resnet50_trial-per-parameter.json"]
    alone = json.loads((tmp_path / "channels" / "resnet50_aligned.json").read_text())
    assert alone["score"] is None and alone["groups"] == ["squeeze"] and alone["end"] == "every removal"


@pytest.mark.parametrize("arguments, message", [
    (["resnet50", "--scores", "angular"], "invalid choice: 'angular'"),  # a score of the language models
    (["yolov8n"], "invalid choice: 'yolov8n'"),
    (["resnet50", "--scores", "weight-taylor", "--width", "aligned"], "brings its own width scorer"),
    (["resnet50", "--scores", "activation-taylor", "--width", "random-1"], "brings its own width scorer"),
    (["resnet50", "--steps", "-1"], "must be positive"), (["resnet50", "--calib-size", "0"], "must be positive"),
])
def test_wrong_arguments_fail_before_anything_is_loaded(arguments, message, made, capsys):
    with pytest.raises(SystemExit):
        _command(*arguments)
    assert message in capsys.readouterr().err and not made


def _published(category: str) -> list[str]:
    """The scores that run without being asked for."""
    return [name for name, score in SCORES.items() if category in score.categories and not score.optional]


def test_without_names_every_published_score_of_the_category_runs():
    for model in MODELS.values():
        category = CATEGORIES[model.category]
        args = compare.parse_args(type("Any", (Task,), {"category": category}), "", [model.name, "--device", "cpu"])
        assert args.scores == _published(model.category)
        assert (args.calib_size, args.eval_size, args.data) == (category.calibration, category.evaluation, None)


def test_the_score_of_the_examples_runs_by_name(made, tmp_path):
    """The metric alone, as in every ``main.py``. The results pages have no runs of it, so no default list names it."""
    assert [name for name, score in SCORES.items() if score.optional] == ["trial"]
    _command("resnet50", "--device", "cpu", "--steps", 2, "--output", tmp_path, "--scores", "trial")
    run = json.loads((tmp_path / "cnns" / "resnet50_trial.json").read_text())
    [task] = made
    assert task.pruners[0].depth_importance.cost is None and task.pruners[0].width_importance.aligns_channels
    assert run["end"] == "steps" and len(run["groups"]) == 2


def test_other_data_reaches_the_task_and_the_settings(made, tmp_path, monkeypatch):
    seen, init = [], Toy.__init__

    def record(self, *sizes, **options):
        seen.append((*sizes, options))
        init(self, *sizes, **options)

    monkeypatch.setattr(Toy, "__init__", record)
    _command("resnet50", "--device", "cpu", "--steps", 1, "--calib-size", 8, "--images", "folder", "--output", tmp_path,
             "--scores", "random-1")
    assert seen == [("resnet50", "cpu", 8, 4488, {"data": "folder"})]
    used = json.loads((tmp_path / "cnns" / "resnet50_random-1.json").read_text())["settings"]
    assert used == compare.settings(CATEGORIES["cnns"], calibration=8, own_images=True, steps=1)


# -- The scripts -------------------------------------------------------------------------


def _default(script: Path, variable: str) -> list[str]:
    [names] = re.findall(rf'^{variable}=\$\{{{variable}:?-"(.*?)"\}}', script.read_text(), re.M | re.S)
    return names.split()


@pytest.mark.parametrize("category", CATEGORIES)
def test_each_script_names_every_model_and_score_of_its_category(category):
    script = SCRIPTS[category]
    assert _default(script, "MODELS") == [model.name for model in MODELS.values() if model.category == category]
    assert sorted(_default(script, "SCORES")) == sorted(_published(category))


@pytest.mark.parametrize("category", CHANNELS)
def test_the_channel_scripts_name_every_width_scorer(category):
    script = CHANNELS[category]
    assert _default(script, "WIDTHS") == list(WIDTH_SCORERS)
    models = _default(script, "MODELS")
    assert models and {MODELS[name].category for name in models} == {category}
    if "RUN_MODELS" in script.read_text():
        assert set(_default(script, "RUN_MODELS")) < set(models)


def test_the_scripts_parse_and_one_runs_them_all():
    parts = [*SCRIPTS.values(), *CHANNELS.values()]
    for script in (*parts, RUN_ALL):
        subprocess.run(["bash", "-n", str(script)], check=True)
    [named] = re.findall(r"^for script in (.*?); do$", RUN_ALL.read_text(), re.M | re.S)
    assert {EXAMPLES / f"{name}.sh" for name in named.replace("\\", "").split()} == set(parts)
    for category, script in SCRIPTS.items():  # each prints its own tables at the end
        assert script.read_text().splitlines()[-1].endswith(f"--section {category}")


def test_a_script_passes_names_and_options_on(tmp_path):
    """Run one script with a stand-in for Python that prints what it is asked to run."""
    python = tmp_path / "python"
    python.write_text('#!/bin/sh\necho "$@"\n')
    python.chmod(0o755)
    environment = {"PATH": "/usr/bin:/bin", "PYTHON": str(python), "MODELS": "a b", "SCORES": "c d", "DEVICE": "cpu"}
    done = subprocess.run(["bash", str(SCRIPTS["cnns"]), "--steps", "1"], env=environment, cwd=tmp_path,
                          capture_output=True, text=True, check=True)
    assert done.stdout.splitlines() == [
        *(f"examples/cnns/compare_importance.py {model} --scores c d --device cpu --output outputs/benchmarks --steps 1"
          for model in "ab"),
        "examples/common/results.py --runs outputs/benchmarks --section cnns"]


def test_run_all_runs_every_script(tmp_path):
    """All of them with the same stand-in: each names its own command, and every file that is run exists."""
    python = tmp_path / "python"
    python.write_text('#!/bin/sh\necho "$1"\n')
    python.chmod(0o755)
    done = subprocess.run(["bash", str(RUN_ALL)], env={"PATH": "/usr/bin:/bin", "PYTHON": str(python)}, cwd=tmp_path,
                          capture_output=True, text=True, check=True)
    assert set(done.stdout.splitlines()) == {
        "examples/common/results.py", *(f"examples/{folder}/compare_importance.py" for folder in FOLDERS.values())}
    assert all((EXAMPLES.parent / name).is_file() for name in set(done.stdout.splitlines()))


def test_the_former_common_module_names_still_import():
    # Scripts outside the repository import these from common.
    assert common.set_global_seeds is set_global_seeds and common.RAND_SEED == RAND_SEED == 1234
    assert common.__all__ == ["RAND_SEED", "set_global_seeds"]


def test_quality_is_positive_and_higher_is_better():
    for category, better, worse in (("cnns", 0.8, 0), ("yolo", 0.5, 0), ("llms", 2.5, 40), ("speech", 0.1, 1.7)):
        quality = CATEGORIES[category].quality
        assert quality(better) > quality(worse) > 0 and math.isfinite(quality(better))
