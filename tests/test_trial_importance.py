"""``TrialRemovalImportance``: its score, its limit, its schedule of trials and what it reuses.

The scorer is a plug-in: one module and this file, the only test file
that names the module. Deleting both leaves the rest of the suite as it
is; ``tests/test_scorers_are_optional.py`` runs the core without the
module.

Most tests rank :class:`Stages` under :class:`Table`, a metric that reads
only which layers are left, so each removal's outcome is set by hand. The
others use a metric that runs the model: how close its outputs stay to
those of the unpruned model.
"""
from __future__ import annotations

import gc
import math
import re
import subprocess
import sys
import weakref
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.utils._pytree import tree_leaves
from torch_pruning.dependency import DependencyGraph

import depth_pruning as dp
from depth_pruning.pruning.importance.depth_scorers.trial import TrialRemovalImportance
from tests.helpers.fixtures import FIXTURES
from tests.helpers.models import AdditionChain
from tests.helpers.perf import CallCounter, assert_exact_counts
from tests.helpers.pruners import BUILDERS

MODULE = "depth_pruning.pruning.importance.depth_scorers.trial"
X = torch.randn(4, 6, generator=torch.Generator().manual_seed(0))
LAYERS = [f"stages.{stage}.{layer}" for stage in range(3) for layer in range(4)]
LONG = (4, 8, 6, 10, 7, 9, 5, 8, 6, 10)
NOT_TRIED = "TrialRemovalImportance cannot score a group it did not try in this ranking"
NOT_CALIBRATED = "The width scorer is not calibrated for this graph; call pruner.calibrate_width(forward_fn)"


class Stages(nn.Module):
    """Three stages of four equal layers. Each layer is a group, and its stage is its layer in the schedule."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Linear(6, 8)
        self.stages = nn.ModuleList(nn.Sequential(*(nn.Linear(8, 8) for _ in range(4))) for _ in range(3))
        self.head = nn.Linear(8, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        for stage in self.stages:
            x = stage(x)
        return self.head(x)


def _missing(model: nn.Module) -> list[str]:
    left = dict(model.named_modules())
    return [name for name in LAYERS if name not in left]


class Table:
    """A metric that reads only which layers of :class:`Stages` are left.

    The whole model measures *before*. Each missing layer multiplies that
    by its factor in *after*, or by *default*: with ``before=1`` the factor
    is what the layer's removal leaves.
    """

    def __init__(self, after: dict[str, float] | None = None, before: float = 1.0, default: float = 0.9):
        self.after, self.before, self.default, self.calls = dict(after or {}), before, default, 0

    def __call__(self, model: nn.Module) -> float:
        self.calls += 1
        value = self.before
        for name in _missing(model):
            value *= self.after.get(name, self.default)
        return value


def _cost(frees: dict[str, float]):
    """A cost by table: 100, less what each missing layer frees (1 unless *frees* says otherwise)."""
    return lambda model: 100.0 - sum(frees.get(name, 1.0) for name in _missing(model))


def _stages(metric, **options) -> tuple[dp.DepthPruner, TrialRemovalImportance]:
    torch.manual_seed(0)
    scorer = TrialRemovalImportance(metric, **options)
    return dp.DepthPruner(Stages().eval(), X, excluded={"stem", "head"}, depth_importance=scorer), scorer


class Closeness:
    """A metric that runs the model: 1 while its outputs are those of the unpruned model, less as they move away."""

    def __init__(self, pruner: dp.DepthPruner, run=lambda model: model(X)):
        self.run, self.calls = run, 0
        with torch.no_grad():
            self.reference = self._leaves(pruner.model)

    def _leaves(self, model: nn.Module) -> list[torch.Tensor]:
        return [leaf.detach().float().clone() for leaf in tree_leaves(self.run(model)) if torch.is_tensor(leaf)]

    def __call__(self, model: nn.Module) -> float:
        self.calls += 1
        pairs = zip(self._leaves(model), self.reference)
        return 1 / (1 + sum((leaf - reference).abs().mean().item() for leaf, reference in pairs))


class ChannelOrder:
    """Width scores that rise with the channel index, or fall with it once :attr:`falling` holds a true value."""

    def __init__(self):
        self.falling = [False]  # a list, so that a copy of this scorer shares the switch

    def __call__(self, group):
        scores = torch.arange(len(group[0].idxs)).float()
        return scores.flip(0) if self.falling[0] else scores


def _chain(builder=dp.GraphBuilder, widths=(4, 8, 6, 10), width=None, excluded=("stem", "tail"),
           **options) -> tuple[dp.DepthPruner, TrialRemovalImportance]:
    """A chain of width-changing additions, ranked by how close each removal leaves the outputs."""
    torch.manual_seed(0)
    pruner = dp.DepthPruner(AdditionChain(widths).eval(), X, graph_builder_cls=builder, excluded=set(excluded),
                            width_importance=ChannelOrder() if width is None else width)
    scorer = TrialRemovalImportance(Closeness(pruner), **options)
    pruner.set_importance(scorer)
    return pruner, scorer


def _parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def _row(scorer: TrialRemovalImportance, group: dp.PruningGroup | str):
    """The row of the last ranking for *group*, given as a group or as its label."""
    [trial] = [trial for trial in scorer.trials
               if (trial.label == group if isinstance(group, str) else trial.root_key == group.root_key)]
    return trial


def _tried(scorer: TrialRemovalImportance) -> list[str]:
    """The groups of the last ranking whose removal was measured."""
    return [trial.label for trial in scorer.trials if trial.after is not None]


def _labels(ranked: list[dp.ScoredGroup]) -> list[str]:
    return [item.group.label for item in ranked]


def _unscored(ranked: list[dp.ScoredGroup]) -> dict[str, str]:
    """Each group without a score, with its reason; such a group carries no decision."""
    assert all((item.group.decision is None) == math.isinf(item.importance) for item in ranked)
    return {item.group.label: item.group.unsupported_reason for item in ranked if math.isinf(item.importance)}


# -- The score ------------------------------------------------------------------------

def test_a_score_is_the_log_of_the_metric_that_a_removal_costs_per_parameter_it_frees():
    after = {"stages.0.0": 0.95, "stages.0.1": 1.05, "stages.1.0": 0.9, "stages.1.1": 0.9}
    metric = Table(after, before=0.8, default=0.6)
    pruner, scorer = _stages(metric)
    ranked = pruner.get_pruning_groups()
    assert metric.calls == 1 + 12 and _tried(scorer) == LAYERS  # the model as it is, then one trial per group

    # Equal scores keep the order in which the groups were found.
    assert _labels(ranked) == ["stages.0.1", "stages.0.0", "stages.1.0", "stages.1.1",
                               *(name for name in LAYERS if name not in after)]
    for item in ranked:
        trial = _row(scorer, item.group)
        assert (trial.label, trial.before, trial.after) == (
            item.group.label, 0.8, 0.8 * after.get(item.group.label, 0.6))
        assert trial.freed == 8 * 8 + 8 and trial.safe and trial.reason is None
        assert item.importance == trial.score == math.log(trial.before / trial.after) / trial.freed
    assert ranked[0].importance < 0  # its removal raised the metric

    pruner.step()
    assert _missing(pruner.model) == ["stages.0.1"] and pruner.measure(metric) == 0.8 * 1.05


def test_the_cost_that_a_removal_frees_divides_its_score():
    """A removal that costs more of the metric is still the first when it frees far more."""
    metric = Table({"stages.0.0": 0.99, "stages.2.3": 0.9}, default=0.6)
    pruner, scorer = _stages(metric, cost=_cost({"stages.2.3": 50.0}))
    ranked = pruner.get_pruning_groups()
    assert _labels(ranked)[:2] == ["stages.2.3", "stages.0.0"]
    rows = [_row(scorer, item.group) for item in ranked[:2]]
    assert [(row.freed, row.score) for row in rows] == [(50.0, math.log(1 / 0.9) / 50), (1.0, math.log(1 / 0.99))]


def test_without_a_cost_the_metric_alone_ranks():
    """``cost=None``: what a removal frees is still counted, but it divides nothing."""
    pruner, scorer = _stages(Table({"stages.0.0": 0.99, "stages.2.3": 0.9}, default=0.6), cost=None)
    ranked = pruner.get_pruning_groups()
    assert _labels(ranked)[:2] == ["stages.0.0", "stages.2.3"]
    rows = [_row(scorer, item.group) for item in ranked[:2]]
    assert [(row.freed, row.score) for row in rows] == [(72, math.log(1 / 0.99)), (72, math.log(1 / 0.9))]


@pytest.mark.parametrize("options", [{}, {"cost": None}])
def test_a_larger_removal_goes_first_only_where_its_size_divides_the_score(options):
    """Of two layers, the wide one costs more of the metric, but less per parameter."""
    model = nn.Sequential(nn.Linear(6, 40), nn.Linear(40, 40), nn.Linear(40, 8), nn.Linear(8, 8), nn.Linear(8, 3))
    left = {"1": 0.8, "3": 0.9}
    scorer = TrialRemovalImportance(
        lambda model: math.prod(kept for name, kept in left.items() if not hasattr(model, name)), **options)
    pruner = dp.DepthPruner(model.eval(), X, excluded={"0", "2", "4"}, depth_importance=scorer)
    assert _labels(pruner.get_pruning_groups()) == (["3", "1"] if options else ["1", "3"])


def test_a_removal_that_leaves_less_than_half_of_the_best_ranks_behind_every_safe_one():
    after = {"stages.0.0": 0.9,  # the best removal
             "stages.0.1": 0.45,  # half of it: safe
             "stages.0.2": 0.44,  # not safe, though it frees the most
             "stages.0.3": 0.1, "stages.1.0": 0.0, "stages.1.1": -0.5}
    unsafe = ["stages.0.2", "stages.0.3", "stages.1.0", "stages.1.1"]
    pruner, scorer = _stages(Table(after, default=0.8), cost=_cost({"stages.0.2": 99.0}))
    ranked = pruner.get_pruning_groups()

    assert [trial.label for trial in scorer.trials if not trial.safe] == unsafe
    assert _labels(ranked)[-4:] == unsafe  # behind every safe group, the least damage first
    highest = max(trial.score for trial in scorer.trials if trial.safe)
    assert highest == _row(scorer, "stages.0.1").score == math.log(1 / 0.45)
    for label in unsafe:
        assert _row(scorer, label).score == highest + 1 + (1 - after[label] / 0.9)
    # Per cost freed alone, the removal that halves the metric would be the first.
    assert math.log(1 / 0.44) / 99 < ranked[0].importance == math.log(1 / 0.9)
    # An unsafe group is ranked, so it can still be pruned by name.
    assert not _unscored(ranked)


# -- Groups without a score -----------------------------------------------------------

@pytest.mark.parametrize("before", [0.0, -0.3, math.nan, math.inf])
def test_a_model_whose_metric_is_not_positive_has_no_removal_to_rank(before):
    metric = Table(before=before)
    pruner, scorer = _stages(metric)
    ranked = pruner.get_pruning_groups()
    reason = (f"TrialRemovalImportance cannot score removals from a model whose metric is {before}: "
              "it must be positive and finite")
    assert _unscored(ranked) == dict.fromkeys(LAYERS, reason)
    assert [(trial.after, trial.score, trial.reason) for trial in scorer.trials] == [(None, math.inf, reason)] * 12
    assert metric.calls == 1 and pruner.graph_rollbacks == 0  # no trial was made
    with pytest.raises(ValueError, match="Cannot prune an unscored group stages.0.0: TrialRemovalImportance cannot"):
        pruner.step()
    assert metric.calls == 1


def test_removals_that_all_leave_no_positive_metric_are_not_ranked():
    pruner, scorer = _stages(Table({"stages.0.0": -1.0}, default=0.0))
    reason = "TrialRemovalImportance cannot score removals of which none leaves a positive metric"
    assert _unscored(pruner.get_pruning_groups()) == dict.fromkeys(LAYERS, reason)
    assert _tried(scorer) == LAYERS and not any(trial.safe for trial in scorer.trials)


def test_a_removal_that_frees_nothing_or_leaves_no_number_says_so():
    after = {"stages.0.0": math.nan, "stages.0.1": math.inf}
    frees = {"stages.1.0": 0.0, "stages.1.1": -1.0, "stages.1.2": math.nan}
    pruner, scorer = _stages(Table(after), cost=_cost(frees))
    ranked = pruner.get_pruning_groups()
    cannot = "TrialRemovalImportance cannot score a removal that "
    assert _unscored(ranked) == {
        "stages.0.0": cannot + "leaves a metric of nan", "stages.0.1": cannot + "leaves a metric of inf",
        "stages.1.0": cannot + "frees nothing", "stages.1.1": cannot + "frees nothing",
        "stages.1.2": cannot + "frees a cost of nan",
    }
    # Their rows keep what was measured. The other groups are ranked as if these were not there.
    assert _row(scorer, "stages.1.1").freed == -1.0 and math.isinf(_row(scorer, "stages.0.1").after)
    assert [(trial.score, trial.safe, trial.reason) for trial in scorer.trials if trial.label not in {**after, **frees}
            ] == [(math.log(1 / 0.9), True, None)] * 7
    with pytest.raises(ValueError, match="Cannot prune an unscored group stages.1.0: .* frees nothing"):
        pruner.step(groups=[item for item in ranked if item.group.label == "stages.1.0"])


@BUILDERS
def test_a_group_whose_edit_fails_keeps_the_error_as_its_reason(builder):
    """Removing ``stem`` leaves layers that cannot read the input, so its edit fails the forward check."""
    pruner, scorer = _chain(builder, excluded={"tail"})
    ranked = pruner.get_pruning_groups()
    [(label, reason)] = _unscored(ranked).items()
    assert label == "stem" and reason.startswith("Trial edit failed: ")
    assert (_row(scorer, "stem").after, _row(scorer, "stem").reason) == (None, reason)
    assert scorer.metric.calls == 1 + 4 and pruner.graph_rollbacks == 5  # the failed edit never reached the metric

    # The same state again: the edit is not tried a second time, and the group says the same.
    assert _unscored(pruner.get_pruning_groups()) == {"stem": reason}
    assert scorer.metric.calls == 1 + 4 and pruner.graph_rollbacks == 5


def test_a_group_is_scored_only_as_one_of_a_ranking():
    pruner, scorer = _stages(Table({"stages.0.0": 0.95}), shortlist=1)
    alone = "TrialRemovalImportance cannot score a group on its own: rank the groups together"
    group = dp.discover_pruning_groups(pruner)[0]
    assert math.isinf(scorer.score_group(group)) and group.unsupported_reason == alone

    # While the pruner is in the state that was ranked, a group has the score of that ranking.
    pruner.step()
    ranked = pruner.get_pruning_groups()
    assert len(_unscored(ranked)) == 8  # all but the layer of the removal, which holds the shortlist
    for item in ranked:
        group = next(group for group in dp.discover_pruning_groups(pruner) if group.root_key == item.group.root_key)
        assert scorer.score_group(group) == item.importance
        assert group.unsupported_reason == (NOT_TRIED if math.isinf(item.importance) else None)
    pruner.invalidate_selections()
    assert math.isinf(scorer.score_group(group)) and group.unsupported_reason == alone


def test_an_error_of_the_metric_ends_the_ranking_and_leaves_the_model_as_it_was():
    class Broken(Table):
        def __call__(self, model):
            value = super().__call__(model)
            if self.calls == 3:
                raise ZeroDivisionError("the metric broke")
            return value

    metric = Broken()
    pruner, scorer = _stages(metric)
    code, state = pruner.model.code, {name: value.clone() for name, value in pruner.model.state_dict().items()}
    with pytest.raises(ZeroDivisionError, match="the metric broke"):
        pruner.get_pruning_groups()
    live = pruner.model.state_dict()
    assert metric.calls == 3 and pruner.model.code == code
    assert live.keys() == state.keys() and all(torch.equal(live[name], state[name]) for name in state)

    # What was measured before the error is kept for the ranking that follows.
    assert not _unscored(pruner.get_pruning_groups()) and metric.calls == 3 + 11


@pytest.mark.parametrize("shortlist", [0, -1, 1.5, True, "12"])
def test_the_shortlist_is_a_positive_number_of_groups(shortlist):
    with pytest.raises(ValueError, match="shortlist is a positive number of groups or None"):
        TrialRemovalImportance(Table(), shortlist=shortlist)


# -- Which groups get a trial ---------------------------------------------------------

def _losses(**loss: float) -> dict[str, float]:
    """Factors for :class:`Table` from each layer's log drop, given as ``a0=0.02`` for ``stages.0.0``."""
    return {f"stages.{'abc'.index(name[0])}.{name[1]}": math.exp(-value) for name, value in loss.items()}


def test_a_later_ranking_tries_the_shortlist_and_the_layer_of_the_last_removal():
    metric = Table(_losses(b2=0.01, a0=0.02, a1=0.03, c0=0.04, c1=0.05, a2=0.06, a3=0.07, b0=0.08, b1=0.09,
                           b3=0.10, c2=0.11, c3=0.12))
    pruner, scorer = _stages(metric, shortlist=3)

    # The first ranking tries every group.
    pruner.step()
    assert _missing(pruner.model) == ["stages.1.2"] and metric.calls == 1 + 12

    # The second: the three that scored lowest among the groups that are left, and the layer that lost a group.
    metric.after.update(_losses(a0=0.5, b3=0.001))
    ranked = pruner.get_pruning_groups()
    assert metric.calls == 13 + 1 + 6
    assert _tried(scorer) == ["stages.0.0", "stages.0.1", "stages.1.0", "stages.1.1", "stages.1.3", "stages.2.0"]
    assert _labels(ranked)[:6] == ["stages.1.3", "stages.0.1", "stages.2.0", "stages.1.0", "stages.1.1", "stages.0.0"]
    untried = ["stages.0.2", "stages.0.3", "stages.2.1", "stages.2.2", "stages.2.3"]
    assert _unscored(ranked) == dict.fromkeys(untried, NOT_TRIED)
    rows = [_row(scorer, label) for label in untried]
    assert [(row.after, row.freed, row.safe) for row in rows] == [(None, None, False)] * 5

    # The third: the tried groups are placed by their new scores, ahead of the untried in their old order.
    # So stages.0.0, second of the first ranking and last of the tried in the second, has no trial.
    pruner.step()
    assert _missing(pruner.model) == ["stages.1.2", "stages.1.3"]
    pruner.get_pruning_groups()
    assert _tried(scorer) == ["stages.0.1", "stages.1.0", "stages.1.1", "stages.2.0"] and metric.calls == 20 + 1 + 4

    # The fourth: a group that went untried twice is tried when its layer loses a group.
    pruner.step()
    assert _missing(pruner.model) == ["stages.0.1", "stages.1.2", "stages.1.3"]
    pruner.get_pruning_groups()
    assert _tried(scorer) == ["stages.0.0", "stages.0.2", "stages.0.3", "stages.1.0", "stages.1.1", "stages.2.0"]


@pytest.mark.parametrize("new_state", [False, True])
def test_a_group_that_was_never_measured_is_tried(new_state):
    pruner, scorer = _stages(Table(), shortlist=2)
    two_stages = [group for group in dp.discover_pruning_groups(pruner) if not group.label.startswith("stages.2")]
    dp.score_pruning_groups(two_stages, scorer)
    assert _tried(scorer) == LAYERS[:8]

    calls = scorer.metric.calls
    if new_state:
        pruner.invalidate_selections()  # as a calibration does: the shortlist, and the four without a place
        pruner.get_pruning_groups()
        assert _tried(scorer) == LAYERS[:2] + LAYERS[8:] and scorer.metric.calls == calls + 1 + 6
    else:  # the eight are not measured again
        pruner.get_pruning_groups()
        assert _tried(scorer) == LAYERS and scorer.metric.calls == calls + 4

    # Every group has a place by now, so the next state tries the shortlist alone.
    pruner.invalidate_selections()
    pruner.get_pruning_groups()
    assert _tried(scorer) == LAYERS[:2]


def test_without_a_shortlist_every_ranking_tries_every_group():
    metric = Table()
    pruner, scorer = _stages(metric, shortlist=None)
    for left in (12, 11, 10):
        calls = metric.calls
        pruner.step()
        assert metric.calls == calls + 1 + left and len(_tried(scorer)) == left


def test_a_scorer_starts_again_on_another_pruner():
    metric = Table()
    pruner, scorer = _stages(metric, shortlist=2)
    pruner.step()
    pruner.get_pruning_groups()
    assert _tried(scorer) == LAYERS[1:4]  # the layer of the removal, which holds the shortlist

    other, _ = _stages(metric)
    other.set_importance(scorer)
    other.get_pruning_groups()
    assert _tried(scorer) == LAYERS


# -- What is reused, and what the prune replays ---------------------------------------

@BUILDERS
def test_ranking_a_state_again_measures_nothing_and_the_step_prunes_what_was_tried(builder):
    pruner, scorer = _chain(builder, LONG)
    metric = scorer.metric
    picks = []
    for left in (10, 9, 8):
        calls = metric.calls
        ranked = pruner.get_pruning_groups()
        rollbacks = pruner.graph_rollbacks
        assert metric.calls == calls + 1 + left and len(_tried(scorer)) == left  # fewer groups than the shortlist

        # The same state again: the same ranking, and neither a trial nor the metric of the model as it is.
        again = pruner.get_pruning_groups()
        assert [(item.importance, item.group.label) for item in again] == [
            (item.importance, item.group.label) for item in ranked]
        pick, parameters = _row(scorer, ranked[0].group), _parameters(pruner.model)
        pruner.step()  # ranks a third time
        assert (metric.calls, pruner.graph_rollbacks) == (calls + 1 + left, rollbacks)

        # The pruned model is the model that the trial measured.
        assert pruner.measure(metric) == pick.after and parameters - _parameters(pruner.model) == pick.freed
        picks.append(pick.label)
    assert any(label.startswith("addition[") for label in picks)  # a removal that aligns channels among them


def test_a_group_whose_channels_changed_is_tried_again():
    """Measurements are kept by what a removal removes, so another choice of channels is another trial."""
    order = ChannelOrder()
    pruner, scorer = _chain(width=order)
    first = {item.group.label: item.importance for item in pruner.get_pruning_groups()}
    assert scorer.metric.calls == 1 + 4

    order.falling[0] = True  # the state stays: neither a calibration nor invalidate_selections()
    second = {item.group.label: item.importance for item in pruner.get_pruning_groups()}
    aligned = ["addition[g.0]", "addition[g.1]"]
    assert scorer.metric.calls == 5 + 2 and all(second[label] != first[label] for label in aligned)
    assert {label: score for label, score in second.items() if label not in aligned} == {
        label: score for label, score in first.items() if label not in aligned}

    # The step prunes the channels of the second ranking.
    pick = _row(scorer, min(second, key=second.get))
    pruner.step()
    assert scorer.metric.calls == 7 and pruner.measure(scorer.metric) == pick.after


@pytest.mark.parametrize("name", ["resnet18-additions", "chain-aligned-additions", "yolov8n-additions",
                                  "qwen3-aggregate"])
def test_a_pick_measures_after_its_prune_what_its_trial_measured(name):
    """On the guard suites' models: additions, width edits, a detection head and declared attention heads."""
    setup = FIXTURES[name]()
    pruner = setup.pruner
    metric = Closeness(pruner, setup.run)
    scorer = TrialRemovalImportance(metric)
    pruner.set_importance(scorer)
    for _ in range(2):
        calls = metric.calls
        ranked = pruner.get_pruning_groups()
        tried = len(_tried(scorer))
        assert metric.calls == calls + 1 + tried and tried >= min(len(ranked), 12)
        assert all(math.isfinite(trial.score) for trial in scorer.trials if trial.after is not None)
        pick, parameters = _row(scorer, ranked[0].group), _parameters(pruner.model)
        pruner.step()
        assert metric.calls == calls + 1 + tried  # the step ranked again and measured nothing
        assert pruner.measure(metric) == pick.after and parameters - _parameters(pruner.model) == pick.freed


def test_a_calibrated_width_scorer_selects_the_channels_of_a_trial():
    """The loop of the guide "Choose a score": fill the width scorer for the graph as it is, then rank and prune."""
    def backward(model):
        model(X.clone().requires_grad_()).square().sum().backward()

    pruner, scorer = _chain(width=dp.WidthActivationImportance())
    # Before any calibration, the first addition that selects channels stops the ranking, before any trial.
    with pytest.raises(ValueError, match=re.escape(f"Cannot rank addition[g.0]: {NOT_CALIBRATED}")):
        pruner.step()
    assert pruner.graph_rollbacks == 0 and scorer.metric.calls == 0

    picks = []
    for left in (4, 3):
        pruner.calibrate_width(backward)
        ranked = pruner.get_pruning_groups()
        assert len(ranked) == left == len(_tried(scorer)) and not _unscored(ranked)
        pick = _row(scorer, ranked[0].group)
        pruner.step()
        assert pruner.measure(scorer.metric) == pick.after
        picks.append(pick.label)
        if left == 4:
            # The channel scores describe the graph before the removal, so the next ranking asks for a calibration.
            with pytest.raises(ValueError, match=re.escape(NOT_CALIBRATED)):
                pruner.get_pruning_groups()
    assert any(label.startswith("addition[") for label in picks)


def test_a_ranking_without_a_group_to_try_leaves_no_trials_behind():
    pruner, scorer = _chain()
    pruner.get_pruning_groups()
    assert scorer.trials
    assert dp.score_pruning_groups([], scorer) == [] and scorer.trials == []


# -- Cost ------------------------------------------------------------------------------

def _alive() -> tuple[int, int]:
    """How many FX graphs and dependency graphs are alive."""
    gc.collect()
    kinds = [type(obj) for obj in gc.get_objects()]
    return kinds.count(torch.fx.Graph), kinds.count(DependencyGraph)


@BUILDERS
def test_twenty_trials_keep_no_edited_graph_alive(builder):
    pruner, scorer = _chain(builder, LONG)
    seen = weakref.WeakSet()
    alive_at_each_call = []
    closeness = scorer.metric

    def metric(model):
        seen.add(model.graph)
        alive_at_each_call.append(len(seen))
        return closeness(model)

    scorer.metric = metric
    pruner.get_pruning_groups()
    alive = _alive()
    pruner.invalidate_selections()
    pruner.get_pruning_groups()
    # One graph at a time: the model's own, then each trial's edit of it.
    assert alive_at_each_call == [1] * (2 * (1 + 10)) and not seen
    assert _alive() == alive and pruner.graph_rollbacks == 20
    assert len(scorer.trials) == 10


def _discoveries(count: int) -> dict[str, int]:
    """Finding the roots *count* times: a dependency graph, both discoveries and an analysis signature each."""
    found = ["build_dependency", "discover_in_context", "discover_transforms", "analysis_signature"]
    return dict.fromkeys(found, count)


COUNTS = {
    # 12 groups, each tried. The ranking's own part: one discovery, and 4 dependency helpers per group.
    # A trial adds three recompiles (one for its edit, and two as the restore puts the saved graph back)
    # and one helper. Every trial but the first also finds its root again, on the graph that the trial
    # before it restored: one discovery, with a helper per group.
    "rank": {**_discoveries(1 + 11), "DepGraphHelper": 4 * 12 + 12 + 11 * 12, "recompile": 3 * 12},
    # The same state again: no trial. The discovery is on the graph that the last trial restored.
    "rank again": {**_discoveries(1), "DepGraphHelper": 4 * 12},
    # The prune of a group ranked since the last trial: as under any scorer.
    "step": {"analysis_signature": 1, "DepGraphHelper": 1, "recompile": 1},
    # The next state, in one call: a ranking of 11 groups with 3 trials, as above, then the prune of its
    # pick. The pick was ranked before the trials, so its root is found again: one more discovery.
    "next step": {**_discoveries(1 + 2 + 1), "DepGraphHelper": (4 * 11 + 3 + 2 * 11) + (11 + 1),
                  "recompile": 3 * 3 + 1},
}
"""The expensive calls of each public call under the scorer: those of any ranking, plus a part per trial."""


def test_expensive_calls_per_trial():
    pruner, scorer = _stages(Table(_losses(a0=0.01, a1=0.02, a2=0.03)), shortlist=3)
    counts = {}
    with CallCounter() as counter:
        pruner.get_pruning_groups()
    counts["rank"] = dict(counter.counts)
    with CallCounter() as counter:
        ranked = pruner.get_pruning_groups()
    counts["rank again"] = dict(counter.counts)
    with CallCounter() as counter:
        pruner.step(groups=ranked)
    counts["step"] = dict(counter.counts)
    with CallCounter() as counter:
        pruner.step()
    counts["next step"] = dict(counter.counts)
    assert _tried(scorer) == ["stages.0.1", "stages.0.2", "stages.0.3"] and _missing(pruner.model) == LAYERS[:2]
    assert_exact_counts(counts, COUNTS, "COUNTS")


# -- A plug-in -------------------------------------------------------------------------

def test_the_library_neither_loads_nor_exports_the_scorer():
    """So ``tests/test_scorers_are_optional.py`` finds the module and runs the core without it."""
    assert not hasattr(dp, "TrialRemovalImportance") and "TrialRemovalImportance" not in dp.__all__
    script = f"import sys; import depth_pruning; print({MODULE!r} in sys.modules)"
    result = subprocess.run([sys.executable, "-c", script], cwd=Path(__file__).resolve().parents[1],
                            capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == ["False"]
