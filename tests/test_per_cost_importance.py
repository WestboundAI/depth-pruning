"""``PerCostImportance``: the division, what passes through to the inner scorer, and how it fails closed.

The scorer is a plug-in: one module and this file, the only test file
that names the module. ``tests/test_scorers_are_optional.py`` runs the
core without it.

Most tests rank :class:`Kernels`, three layers that free 72, 584 and 1608
parameters, under :class:`Table`, which sets each layer's score by hand.
"""
from __future__ import annotations

import math

import pytest
import torch
import torch_pruning as tp
from torch import nn

import depth_pruning as dp
from depth_pruning.pruning.importance.depth_scorers.per_cost import PerCostImportance
from tests.helpers.fixtures import FIXTURES
from tests.helpers.models import AdditionChain
from tests.helpers.pruners import BUILDERS

IMAGES = torch.randn(2, 3, 8, 8, generator=torch.Generator().manual_seed(0))
ROWS = torch.randn(4, 6, generator=torch.Generator().manual_seed(0))
SIZES = {"layers.0": 72, "layers.1": 584, "layers.2": 1608}
ADDITIONS = ["addition[g.0]", "addition[g.1]"]


class Kernels(nn.Module):
    """Three convolutions of one width and growing kernels. Each is a group that selects no channels."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 8, 1)
        self.layers = nn.Sequential(*(nn.Conv2d(8, 8, kernel, padding=kernel // 2) for kernel in (1, 3, 5)))
        self.head = nn.Conv2d(8, 2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.layers(self.stem(x)))


class Table(dp.DepthImportance):
    """A scorer that reads each group's score from a table and records which groups it was asked about."""

    supports_addition_groups = True

    def __init__(self, scores: dict[str, float | Exception]):
        self.scores, self.asked = scores, []

    def score_group(self, group: dp.PruningGroup) -> float:
        self.asked.append(group.label)
        score = self.scores[group.label]
        if isinstance(score, Exception):
            raise score
        return score


class Batch(Table):
    """The same table for a whole ranking at once."""

    scores_in_batch = True

    def score_groups(self, groups):
        self.asked.append([group.label for group in groups])
        return [self.scores[group.label] for group in groups]


def _kernels(scores, cost=None, scorer=Table) -> tuple[dp.DepthPruner, Table]:
    torch.manual_seed(0)
    inner = scorer(scores)
    pruner = dp.DepthPruner(Kernels().eval(), IMAGES, excluded={"stem", "head"},
                            depth_importance=PerCostImportance(inner, cost))
    return pruner, inner


def _missing(model: nn.Module) -> list[str]:
    left = dict(model.named_modules())
    return [name for name in SIZES if name not in left]


def _parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def _scores(ranked: list[dp.ScoredGroup]) -> list[tuple[str, float]]:
    return [(item.group.label, item.importance) for item in ranked]


def _reasons(ranked: list[dp.ScoredGroup]) -> dict[str, str]:
    return {item.group.label: item.group.unsupported_reason for item in ranked if math.isinf(item.importance)}


# -- The division ----------------------------------------------------------------------

def test_a_score_is_divided_by_the_parameters_that_the_removal_frees():
    """The largest layer scores highest and still goes first: it costs least per parameter."""
    scores = {"layers.0": 1.0, "layers.1": 2.0, "layers.2": 3.0}
    pruner, inner = _kernels(scores)
    before, state = pruner.model.code, {name: value.clone() for name, value in pruner.model.state_dict().items()}
    ranked = pruner.get_pruning_groups()
    assert _scores(ranked) == [(name, scores[name] / SIZES[name]) for name in ("layers.2", "layers.1", "layers.0")]
    assert inner.asked == list(SIZES)

    # The trials leave no trace, and the step removes the first group.
    live = pruner.model.state_dict()
    assert pruner.model.code == before and live.keys() == state.keys()
    assert all(torch.equal(live[name], state[name]) for name in state)
    pruner.step()
    assert _missing(pruner.model) == ["layers.2"]


def test_a_cost_of_ones_own_replaces_the_parameters():
    """It is counted once on the model as it is and once per scored group."""
    frees, calls = {"layers.0": 10.0, "layers.1": 1.0, "layers.2": 4.0}, []

    def cost(model):
        calls.append(_missing(model))
        return 100.0 - sum(frees[name] for name in _missing(model))

    pruner, _ = _kernels(dict.fromkeys(SIZES, 2.0), cost)
    assert _scores(pruner.get_pruning_groups()) == [("layers.0", 0.2), ("layers.2", 0.5), ("layers.1", 2.0)]
    assert calls == [[], ["layers.0"], ["layers.1"], ["layers.2"]]


@pytest.mark.parametrize("name", ["resnet18", "yolov8n-activation", "qwen3-activation-additions"])
def test_on_real_architectures_each_score_is_the_inner_score_over_what_the_prune_frees(name):
    """Compared with the inner scorer alone and with a prune of the first, a middle and the last group."""
    plain, divided = FIXTURES[name](), FIXTURES[name]()
    divided.pruner.set_importance(PerCostImportance(divided.pruner.depth_importance))
    for setup in (plain, divided):
        if setup.calibrate is not None:
            setup.calibrate(setup.pruner)
    alone = {item.group.label: item for item in plain.pruner.get_pruning_groups()}
    ranked = divided.pruner.get_pruning_groups()
    assert {item.group.label for item in ranked} == set(alone)
    assert _reasons(ranked) == _reasons(list(alone.values()))
    scored = [item for item in ranked if math.isfinite(item.importance)]
    for item in scored:
        assert item.group.decision.edits == alone[item.group.label].group.decision.edits
    for label in {scored[index].group.label for index in (0, len(scored) // 2, -1)}:
        setup = FIXTURES[name]()
        if setup.calibrate is not None:
            setup.calibrate(setup.pruner)
        before = _parameters(setup.pruner.model)
        [item] = [item for item in setup.pruner.get_pruning_groups() if item.group.label == label]
        setup.pruner.step(groups=[item])
        freed = before - _parameters(setup.pruner.model)
        [score] = [item.importance for item in scored if item.group.label == label]
        assert score == alone[label].importance / freed


# -- What passes through to the inner scorer -------------------------------------------

def _backward(model):
    model(ROWS.clone().requires_grad_()).square().sum().backward()


def _chain(builder, per_cost: bool, excluded=("stem", "tail")) -> dp.DepthPruner:
    """A chain of width-changing additions under activation Taylor, alone or per cost."""
    torch.manual_seed(0)
    width = dp.WidthActivationImportance()
    depth = dp.DepthActivationImportance(width_scorer=width)
    return dp.DepthPruner(AdditionChain((4, 8, 6, 10, 7)).eval(), ROWS, graph_builder_cls=builder,
                          excluded=set(excluded), width_importance=width,
                          depth_importance=PerCostImportance(depth) if per_cost else depth)


@BUILDERS
def test_a_calibrated_scorer_is_calibrated_and_chooses_its_channels_through_the_wrapper(builder):
    """Over two removals, the scores and the channels are those of the inner scorer on the same graph."""
    alone, pruner = _chain(builder, per_cost=False), _chain(builder, per_cost=True)
    for _ in range(2):
        for each in (alone, pruner):
            each.calibrate(_backward)
        reference = {item.group.label: item for item in alone.get_pruning_groups()}
        ranked = pruner.get_pruning_groups()
        assert len(ranked) == len(reference) and not _reasons(ranked)
        for item in ranked:
            same = reference[item.group.label]
            before = _parameters(pruner.model)
            freed = before - item.group.trial(_parameters)
            assert item.importance == same.importance / freed
            assert item.group.decision.edits == same.group.decision.edits
        pruner.step(groups=ranked)
        alone.step(groups=[reference[ranked[0].group.label]])
        assert pruner.model.code == alone.model.code


def test_a_new_calibration_makes_an_old_ranking_stale():
    pruner = _chain(dp.GraphBuilder, per_cost=True)
    pruner.calibrate(_backward)
    ranked, key = pruner.get_pruning_groups(), pruner.state_key
    pruner.calibrate(_backward)
    assert pruner.state_key != key
    with pytest.raises(dp.StalePruningDecision, match="Stale calibration"):
        pruner.step(groups=ranked)


def test_the_width_scorer_is_filled_by_the_inner_scorers_calibration():
    pruner = _chain(dp.GraphBuilder, per_cost=True)
    assert pruner.width_importance.filled_by(pruner.depth_importance)
    with pytest.raises(RuntimeError, match="PerCostImportance fills the width scorer in its own calibration"):
        pruner.calibrate_width(_backward)


def test_a_scorer_without_calibration_needs_none():
    """The weights alone: no revision and no width scorer of its own, so the pruner's defaults apply."""
    torch.manual_seed(0)
    magnitude = tp.importance.GroupMagnitudeImportance(p=2, group_reduction="sum", normalizer=None)
    scorer = PerCostImportance(dp.AggregateDepthImportance(magnitude))
    pruner = dp.DepthPruner(AdditionChain().eval(), ROWS, excluded={"stem", "tail"},
                            depth_importance=scorer, width_importance=magnitude)
    assert pruner.state_key[1] == 0 and pruner.width_calibrated
    alone = {item.group.label: item.importance for item in pruner.get_pruning_groups(depth_importance=scorer.scorer)}
    ranked = pruner.get_pruning_groups()
    assert {item.group.label for item in ranked} == set(alone) and set(ADDITIONS) <= set(alone)
    for item in ranked:
        assert item.importance == alone[item.group.label] / (
            _parameters(pruner.model) - item.group.trial(_parameters))


def test_the_wrapper_is_bound_through_its_inner_scorer():
    """The pruner reads ``scorer.pruner`` to decide whether a scorer must be bound again."""
    width = dp.WidthActivationImportance()
    inner = dp.DepthActivationImportance(width_scorer=width)
    pruner = dp.DepthPruner(Kernels().eval(), IMAGES, excluded={"stem", "head"},
                            depth_importance=PerCostImportance(inner), width_importance=width)
    assert pruner.depth_importance.pruner is inner.pruner is pruner
    # A scorer that keeps no binding, such as this table, has none to show.
    assert getattr(PerCostImportance(Table({})), "pruner", None) is getattr(Table({}), "pruner", None)


def test_a_batch_scorer_is_asked_once_about_every_group():
    pruner, inner = _kernels({"layers.0": 72.0, "layers.1": 1168.0, "layers.2": 4824.0}, scorer=Batch)
    assert _scores(pruner.get_pruning_groups()) == [("layers.0", 1.0), ("layers.1", 2.0), ("layers.2", 3.0)]
    assert inner.asked == [list(SIZES)]
    assert dp.score_pruning_groups([], pruner.depth_importance) == [] and inner.asked[1:] == [[]]


def test_the_wrapper_scores_the_groups_that_the_inner_scorer_supports():
    class TransformsOnly(Table):
        supports_addition_groups = False

    model = AdditionChain().eval()
    scorer = PerCostImportance(TransformsOnly({}))
    with pytest.raises(ValueError, match="PerCostImportance cannot score addition groups"):
        dp.DepthPruner(model, ROWS, depth_importance=scorer)
    assert not scorer.supports_addition_width  # nor additions that align channels
    ranked = dp.DepthPruner(model, ROWS, excluded={"stem", "tail"}, width_importance=lambda group: torch.ones(
        len(group[0].idxs)), depth_importance=PerCostImportance(Table(dict.fromkeys(["f.2", "g.2"], 1.0)))
    ).get_pruning_groups()
    assert _reasons(ranked) == dict.fromkeys(ADDITIONS, "Scorer does not support width-aligned additions")


# -- Groups without a score ------------------------------------------------------------

def test_a_group_that_the_inner_scorer_leaves_unscored_keeps_its_reason_and_gets_no_trial():
    class Refusing(Table):
        def score_group(self, group):
            if group.label == "layers.0":
                group.unsupported_reason = "not this one"
                return math.inf
            return super().score_group(group)

    trials = []
    pruner, _ = _kernels({"layers.1": dp.InvalidWidthPlan("no channels to take"), "layers.2": 1608.0},
                         lambda model: trials.append(_missing(model)) or _parameters(model), scorer=Refusing)
    ranked = pruner.get_pruning_groups()
    assert _scores(ranked)[0] == ("layers.2", 1.0) and trials == [[], ["layers.2"]]
    assert _reasons(ranked) == {"layers.0": "not this one", "layers.1": "no channels to take"}
    with pytest.raises(ValueError, match="Cannot prune an unscored group layers.1: no channels to take"):
        pruner.step(groups=[item for item in ranked if item.group.label == "layers.1"])


def test_without_a_calibration_nothing_is_tried():
    for per_cost in (False, True):
        pruner = _chain(dp.GraphBuilder, per_cost=per_cost)
        with pytest.raises(ValueError, match=r"^Cannot rank addition\[g\.0\]: The depth scorer is not calibrated"):
            pruner.get_pruning_groups()
        assert pruner.graph_rollbacks == 0


def test_one_error_covers_the_gradients_that_either_scorer_lacks_before_anything_is_tried():
    """Weight Taylor twice: ``layers.0`` lacks the gradient of its score, ``head`` that of the channels to choose."""
    def rank(*excluded):
        torch.manual_seed(0)
        model, trials = Kernels().eval(), []
        pruner = dp.DepthPruner(model, IMAGES, excluded={"stem", *excluded}, depth_importance=PerCostImportance(
            dp.AggregateDepthImportance(), lambda model: trials.append(model) or _parameters(model)))
        for name in ("layers.0", "head"):
            pruner.model.get_submodule(name).requires_grad_(False)
        pruner.model(IMAGES).pow(2).sum().backward()
        return pruner, trials

    pruner, trials = rank()
    with pytest.raises(ValueError, match="^Cannot rank 2 of the 4 groups: Both scorers read weight gradients.*"
                                         r'\. To rank the others, add to excluded: "layers\.0", "head"$'):
        pruner.get_pruning_groups()
    assert not trials
    pruner, trials = rank("layers.0", "head")
    assert {label for label, _ in _scores(pruner.get_pruning_groups())} == {"layers.1", "layers.2"} and len(trials) == 3


@BUILDERS
def test_a_group_whose_edit_fails_keeps_the_error_as_its_reason(builder):
    """Removing ``stem`` leaves layers that cannot read the input, so its edit fails the forward check."""
    pruner = _chain(builder, per_cost=True, excluded=("tail",))
    pruner.calibrate(_backward)
    [(label, reason)] = _reasons(pruner.get_pruning_groups()).items()
    assert label == "stem" and reason.startswith("Trial edit failed: ")


@pytest.mark.parametrize("freed, why", [(0.0, "frees nothing"), (-1.0, "frees nothing"),
                                        (math.nan, "frees a cost of nan"), (math.inf, "frees a cost of inf")])
def test_a_removal_that_frees_nothing_has_no_score(freed, why):
    pruner, _ = _kernels(dict.fromkeys(SIZES, 1.0),
                         lambda model: 10.0 - sum(freed if name == "layers.1" else 1.0 for name in _missing(model)))
    ranked = pruner.get_pruning_groups()
    assert _scores(ranked)[:2] == [("layers.0", 1.0), ("layers.2", 1.0)]
    assert _reasons(ranked) == {"layers.1": f"PerCostImportance cannot score a removal that {why}"}


def test_an_error_of_the_cost_ends_the_ranking_and_leaves_the_model_as_it_was():
    def cost(model):
        if _missing(model) == ["layers.1"]:
            raise ZeroDivisionError("the cost broke")
        return _parameters(model)

    pruner, _ = _kernels(dict.fromkeys(SIZES, 1.0), cost)
    code = pruner.model.code
    with pytest.raises(ZeroDivisionError, match="the cost broke"):
        pruner.get_pruning_groups()
    assert pruner.model.code == code and not _missing(pruner.model)


@pytest.mark.parametrize("scorer", [tp.importance.GroupTaylorImportance(), lambda group: 1.0])
def test_only_a_depth_scorer_has_a_score_to_divide(scorer):
    with pytest.raises(TypeError, match=r"divides the score of a DepthImportance, not of a .*AggregateDepthImportance"):
        PerCostImportance(scorer)
