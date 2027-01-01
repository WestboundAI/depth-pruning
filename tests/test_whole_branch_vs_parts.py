"""Whole residual branches against their parts: the runs on a toy ResNet, the statistics, the tables and the figures."""
from __future__ import annotations

import math
import xml.etree.ElementTree as ElementTree
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

pytest.importorskip("depth_pruning.custom")

import depth_pruning as dp  # noqa: E402
from llms import whole_branch_vs_parts as ag  # noqa: E402
from depth_pruning.pruning.roots import AdditionRootSpec  # noqa: E402


class Block(nn.Module):
    """A basic block as torchvision writes it. With *middle* other than *width*, each part must also drop channels.

    Its ReLU is a module, which joins the inner part. A ReLU called as a function belongs to neither part, so
    removing both parts would leave ``x + relu(x)``.
    """

    def __init__(self, width: int, middle: int):
        super().__init__()
        self.conv1, self.bn1 = nn.Conv2d(width, middle, 3, padding=1), nn.BatchNorm2d(middle)
        self.conv2, self.bn2 = nn.Conv2d(middle, width, 3, padding=1), nn.BatchNorm2d(width)
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(self.bn2(self.conv2(self.relu(self.bn1(self.conv1(x))))) + x)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 8, 3, padding=1)
        self.layer1 = nn.Sequential(Block(8, 8), Block(8, 12))
        self.layer2 = nn.Sequential(Block(8, 12), Block(8, 8))
        self.head = nn.Linear(8, 4)

    def forward(self, x):
        return self.head(self.layer2(self.layer1(self.stem(x).relu())).mean((2, 3)))


class Toy:
    """The network on random images, labelled with its own predictions. Its values are the losses of four batches."""

    device, checkpoint, data = "cpu", "seed 0", "random images"

    def __init__(self):
        torch.manual_seed(0)
        network = Net().eval()  # the weights of every pruner below
        images = torch.rand(40, 3, 8, 8, generator=torch.Generator().manual_seed(1))
        with torch.no_grad():
            labels = network(images).argmax(1)
        self.calibration = [(images[:8], labels[:8]), (images[8:16], labels[8:16])]
        self.evaluation = [(images[16 + 6 * i:22 + 6 * i], labels[16 + 6 * i:22 + 6 * i]) for i in range(4)]
        self.probe = [images[16:22]]

    def pruner(self, depth, width):
        torch.manual_seed(0)  # the weights of the images' labels
        return dp.DepthPruner(Net().eval(), example_inputs=self.calibration[0][0][:1], excluded={"stem", "head"},
                              depth_importance=depth, width_importance=width)

    @torch.no_grad()
    def values(self, model, data=None):
        model.eval()
        return [float(F.cross_entropy(model(images), labels)) for images, labels in data or self.evaluation]

    def metric(self, values):
        return sum(values) / len(values)

    def quality(self, model):
        return math.exp(-self.metric(self.values(model, self.calibration)))

    def backward(self, pruner):
        def run(model):
            for images, labels in self.calibration:
                model.zero_grad(set_to_none=True)
                F.cross_entropy(model(images.detach().requires_grad_(True)), labels).backward()
            model.zero_grad(set_to_none=True)
        return run


@pytest.fixture
def toy():
    return Toy()


def make(run, task):
    record = {"test": run.test, "model": run.model, "units": run.units or None, "rank": run.rank or None,
              "width": run.width, "settings": run.settings(task)}
    with ag.pair_limit(ag.PAIR_LIMIT):
        if run.test == "steps":
            ag.run_steps(task, run, record, lambda: None)
        else:
            ag.run_alone(task, run, record, lambda: None)
    return record


# Units --------------------------------------------------------------------------------------


@pytest.mark.parametrize("label, unit", [
    ("addition[model.layers.17.self_attn.o_proj]", ag.WHOLE), ("attention[model.layers.17.self_attn]", ag.INNER),
    ("model.layers.17.self_attn.o_proj", ag.OUTPUT), ("mlp[model.layers.3.mlp]", ag.INNER),
    ("model.layers.3.mlp.down_proj", ag.OUTPUT), ("layer4.0.conv1", ag.INNER), ("layer4.0.conv2", ag.OUTPUT)])
def test_each_group_has_its_branch_and_unit(label, unit):
    root = object.__new__(AdditionRootSpec) if unit == ag.WHOLE else object()
    group = SimpleNamespace(label=label, root_spec=root)
    assert ag.unit_of(group) == unit
    assert ag.place(group) in {("17", "attention"), ("3", "mlp"), ("layer4.0", "block")}


def test_blocks_sort_by_their_numbers():
    keys = [("10", "mlp", ag.WHOLE), ("9", "mlp", ag.OUTPUT), ("9", "attention", ag.INNER), ("9", "mlp", ag.WHOLE)]
    assert sorted(keys, key=ag.in_order) == [keys[2], keys[3], keys[1], keys[0]]


def test_the_runs_have_names_of_their_own(capsys):
    assert len({run.name for run in ag.RUNS}) == len(ag.RUNS)
    ag.main(["--list", "steps"])
    assert capsys.readouterr().out.split() == [run.name for run in ag.RUNS if run.test == "steps"]


def test_the_pair_limit_is_lifted_only_inside_a_run():
    before = ag.selection.MAX_PAIR_COSTS
    with ag.pair_limit(ag.PAIR_LIMIT):
        assert ag.selection.MAX_PAIR_COSTS == ag.PAIR_LIMIT
    assert ag.selection.MAX_PAIR_COSTS == before


# Runs on the toy ------------------------------------------------------------------------------


def test_each_unit_alone_leaves_the_model_as_it_was(toy):
    record = make(ag.Run("alone", "toy"), toy)
    measured = {(row["block"], row["unit"]) for row in record["units"] if "values" in row}
    assert measured == {(block, unit) for block in ("layer1.0", "layer1.1", "layer2.0", "layer2.1") for unit in ag.UNITS}
    assert record["unchanged"]
    assert all(row["correction"]["input_unchanged"] for row in record["units"] if row["unit"] != ag.WHOLE)
    # Both parts, one after the other, are the whole branch.
    assert [row["order"] for row in record["both_parts"]] == [[ag.OUTPUT, ag.INNER], [ag.INNER, ag.OUTPUT]]
    for row in record["both_parts"]:
        assert row["same_values"] and row["second"]["regime"] == "FULL_BRANCH"


def test_a_channel_run_is_named_by_its_width_scorer():
    assert ag.Run("channels", ag.QWEN3, width="random-1").name == "channels_Qwen3-0.6B_random-1"


@pytest.mark.parametrize("units, rank", [("whole", "trial"), ("parts", "trial"), ("free", "trial"),
                                         ("whole", "activation"), ("parts", "activation")])
def test_every_arm_shrinks_the_model_with_its_own_units(units, rank, toy, monkeypatch):
    monkeypatch.setattr(ag, "SMALLER", 30)
    record = make(ag.Run("steps", "toy", units, rank), toy)
    removed = {unit for _, _, unit, _ in record["removed"]}
    assert record["removed"] and record["end"] in ("size", "no group left")
    assert removed <= ({ag.WHOLE} if units == "whole" else {ag.INNER, ag.OUTPUT} if units == "parts" else set(ag.UNITS))
    assert record["params"] == sorted(record["params"], reverse=True)
    assert len(record["values"]) == len(record["calibration"]) == len(record["removed"]) + 1


def test_whole_branches_ranked_by_trials_go_in_the_order_of_the_library_scorer(toy):
    record = make(ag.Run("steps", "toy", "whole", "trial"), toy)
    pruner = toy.pruner(ag.TrialRemovalImportance(toy.quality), ag.width_scorer("aligned"))
    ranked = sorted(ag.offered(pruner, True), key=lambda item: item.importance)
    assert record["removed"][0][3] == ranked[0].group.label


# Statistics -------------------------------------------------------------------------------


def test_the_t_quantile_is_close_to_the_exact_one():
    for freedom, exact in ((10, 2.2281), (31, 2.0395), (179, 1.9733)):
        assert ag.t_quantile(freedom) == pytest.approx(exact, abs=0.003)


def test_a_gap_is_paired_and_in_the_metric_of_its_model():
    worse, better = [3.0, 4.0, 5.0, 6.0], [2.0, 2.5, 3.0, 3.5]
    more, half = ag.gap({"model": "Qwen/Qwen3-0.6B"}, worse, better)
    assert more == pytest.approx(1.75)
    assert half == pytest.approx(ag.t_quantile(3) * math.sqrt(sum((d - 1.75) ** 2 for d in (1, 1.5, 2, 2.5)) / 3 / 4))
    # A classifier's values are right answers per batch; more of them hurt less, and the gap is in points of top-1.
    more, _ = ag.gap({"model": "resnet18", "settings": {"evaluation": 100}}, [10, 20], [20, 30])
    assert more == pytest.approx(20.0)


def record_alone(costs: dict[tuple[str, str, str], list[float]], freed: dict[str, int]) -> dict:
    return {"model": "Qwen/Qwen3-0.6B", "untouched": [1.0, 1.0, 1.0],
            "units": [{"block": block, "branch": branch, "unit": unit, "values": values, "freed": freed[unit]}
                      for (block, branch, unit), values in costs.items()]}


def test_a_part_wins_only_when_its_interval_leaves_out_zero():
    record = record_alone({
        ("1", "mlp", ag.WHOLE): [1.1, 1.2, 1.3], ("1", "mlp", ag.INNER): [1.5, 1.6, 1.7],  # the part hurts more
        ("1", "mlp", ag.OUTPUT): [1.0, 1.1, 1.2],  # the part hurts less
        ("2", "mlp", ag.WHOLE): [1.1, 1.2, 1.3], ("2", "mlp", ag.INNER): [1.3, 1.2, 1.1],  # open
    }, {ag.WHOLE: 10, ag.INNER: 6, ag.OUTPUT: 4})
    winners = {(row["block"], row["unit"]): row["winner"] for row in ag.comparisons(record)}
    assert winners == {("1", ag.INNER): ag.WHOLE, ("1", ag.OUTPUT): ag.OUTPUT, ("2", ag.INNER): None}
    listed = ag.part_wins({ag.Run("alone", ag.QWEN3).name: record})
    assert "| layer 1 | Transform: `down_proj` | Addition hurts more |" in listed and "| layer 2 | Custom: `gate_proj`, `up_proj` | Open |" in listed
    assert "layer 1 | Custom: `gate_proj`" not in listed


def test_each_size_counts_the_best_model_that_is_small_enough():
    record = {"params": [100, 97, 95, 92, 89], "calibration": [1.0, 1.2, 1.1, 1.3, 1.4],
              "values": [[1.0], [1.2], [1.1], [1.3], [1.4]],
              "removed": [["1", "mlp", ag.INNER, "a"], ["1", "mlp", ag.OUTPUT, "b"], ["2", "mlp", ag.INNER, "c"],
                          ["3", "mlp", ag.WHOLE, "d"]]}
    chosen = ag.equal_size(record)
    assert chosen[0] == 2  # 0.05% smaller: the model of 95 has a lower calibration loss than that of 97
    assert chosen[-1] == 4 and set(chosen) == {2, 3, 4}
    assert ag.half_removed(record, 2) == 0 and ag.half_removed(record, 3) == 1


# The document ----------------------------------------------------------------------------------


def runs_for_the_figures(toy) -> dict[str, dict]:
    alone = make(ag.Run("alone", "toy"), toy)
    runs = {ag.Run("alone", ag.QWEN3).name: {**alone, "model": ag.QWEN3}}
    for units, rank in (("whole", "trial"), ("parts", "trial")):
        runs[ag.Run("steps", ag.QWEN3, units, rank).name] = {
            "model": ag.QWEN3, "params": [100, 95, 89], "calibration": [1.0, 1.1, 1.2],
            "values": [[1.0, 1.1], [1.1, 1.2], [1.3, 1.2]], "removed": [["1", "mlp", ag.WHOLE, "a"]] * 2,
            "seconds": [60.0, 30.0]}
    return runs


def test_figures_are_valid_and_keep_every_mark_inside(toy):
    for name, svg in ag.figures(runs_for_the_figures(toy)).items():
        root = ElementTree.fromstring(svg)
        width, height = (float(value) for value in root.get("viewBox").split()[2:])
        for element in root.iter():
            for key in ("cx", "x"):
                if element.get(key) is not None:
                    assert -12 <= float(element.get(key)) <= width, (name, element.attrib)


def test_every_table_has_its_place_in_the_document(toy):
    document = ag.DOCUMENT.read_text()
    filled = ag.fill(document, ag.tables(runs_for_the_figures(toy)))
    assert filled != document and ag.fill(document, ag.tables({})) is not None


def test_the_document_shows_the_committed_runs():
    found, text = ag.committed(), ag.DOCUMENT.read_text()
    assert sorted(found) == sorted(run.name for run in ag.RUNS) and all(record["end"] for record in found.values())
    assert ag.fill(text, ag.tables(found)) == text and "TODO" not in text
    mine = {name: (ag.ASSETS / "figures" / name).read_text() for name in ag.FIGURES.values()}
    assert mine == ag.figures(found)
    assert {path.name for path in (ag.ASSETS / "figures").iterdir() if path.name.startswith("whole-branch-vs-parts")} == set(mine)
    assert all(f"/benchmarks/figures/{name})" in text for name in mine)
