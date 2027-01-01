"""What a scorer that tries removals builds on, shown with a toy scorer.

The capabilities are generic: a ranking that hands every group to the
scorer at once (``scores_in_batch``), :meth:`PruningGroup.trial`, which makes
a group's edit, measures the edited model and undoes the edit,
:meth:`DepthPruner.measure`, :attr:`DepthPruner.state_key`, and
:meth:`DepthPruner.calibrate_width`, which fills a calibrated width scorer
without a depth scorer that calibrates. :class:`MetricAfterRemoval` is a
whole scorer written with them. It uses public names only, so a capability
that it cannot reach is not generic yet.
"""
from __future__ import annotations

import gc
import math
import re
import weakref

import pytest
import torch
import torch_pruning as tp
from torch import nn
from torch.utils._pytree import tree_leaves
from torch_pruning.dependency import DependencyGraph

import depth_pruning as dp
from depth_pruning.pruning.width import selection
from tests.helpers.fixtures import FIXTURES
from tests.helpers.models import AdditionChain
from tests.helpers.pruners import BUILDERS

X = torch.randn(4, 6, generator=torch.Generator().manual_seed(0))
LONG = (4, 8, 6, 10, 7, 9, 5, 8, 6, 10)


class MetricAfterRemoval(dp.DepthImportance):
    """A user's own trial scorer: the less metric a removal leaves, the higher its score."""

    scores_in_batch = True
    supports_addition_groups = supports_addition_width = True

    def __init__(self, metric):
        self.metric = metric

    def score_groups(self, groups):
        left = [group.trial(self.metric) for group in groups]  # None: the edit failed; the group has the reason
        return [math.inf if after is None else -after for after in left]

    def score_group(self, group):
        return self.score_groups([group])[0]


class ChannelOrder:
    """Width scores that rise with the channel index."""

    def __call__(self, group):
        return torch.arange(len(group[0].idxs)).float()


def _closeness(target: torch.Tensor):
    """A metric: how close the model's output stays to *target* (higher is better, 0 at most)."""
    return lambda model: -(model(X) - target).abs().mean().item()


def _chain(builder=dp.GraphBuilder, widths=(4, 8, 6, 10), metric=None, width=None, **kwargs) -> dp.DepthPruner:
    """A chain of width-changing additions under the toy scorer; its last layer stays."""
    torch.manual_seed(0)
    model = AdditionChain(widths).eval()
    metric = _closeness(model(X).detach()) if metric is None else metric
    kwargs.setdefault("excluded", {"stem", "tail"})
    kwargs.setdefault("depth_importance", MetricAfterRemoval(metric))
    return dp.DepthPruner(model, X, graph_builder_cls=builder,
                          width_importance=ChannelOrder() if width is None else width, **kwargs)


def _leaves(output) -> list[torch.Tensor]:
    return [t.detach().clone() for t in tree_leaves(output) if torch.is_tensor(t)]


def _equal(left: list[torch.Tensor], right: list[torch.Tensor]) -> bool:
    return len(left) == len(right) and all(torch.equal(a, b) for a, b in zip(left, right))


def _snapshot(pruner, run) -> tuple:
    """Everything a trial must restore: the weights and buffers, the generated code and the outputs."""
    with torch.no_grad():
        outputs = _leaves(run(pruner.model))
    return {name: value.clone() for name, value in pruner.model.state_dict().items()}, pruner.model.code, outputs


def _unchanged(pruner, run, snapshot) -> bool:
    state, code, outputs = snapshot
    live = pruner.model.state_dict()
    with torch.no_grad():
        return (live.keys() == state.keys() and all(torch.equal(live[name], state[name]) for name in state)
                and pruner.model.code == code and _equal(_leaves(run(pruner.model)), outputs))


# -- Trials on the golden fixtures ----------------------------------------------

@pytest.fixture(scope="module", params=list(FIXTURES))
def calibrated(request):
    """One golden fixture, calibrated once for the two tests below."""
    setup = FIXTURES[request.param]()
    if setup.calibrate is not None:
        setup.calibrate(setup.pruner)
    return setup


def _removes(decision) -> tuple | None:
    """What a decision removes: its region and channels, without the revisions it was captured at."""
    if decision is None:
        return None
    plan = decision.addition_plan
    return (decision.root, decision.regime, decision.region, decision.sources, decision.edits,
            plan and (plan.removed, plan.actions))


def _ranking(pruner, decision=_removes) -> list[tuple]:
    """A ranking as values: each group's score, label, reason and decision."""
    return [(item.importance, item.group.label, item.group.unsupported_reason, decision(item.group.decision))
            for item in pruner.get_pruning_groups()]


def test_a_scorer_ranks_in_batch_as_it_ranks_group_by_group(calibrated):
    """The default ``score_groups`` maps ``score_group``, so only the order of capture and score differs."""
    pruner = calibrated.pruner
    one_by_one = _ranking(pruner, decision=lambda decision: decision)
    pruner.depth_importance.scores_in_batch = True
    try:
        assert _ranking(pruner, decision=lambda decision: decision) == one_by_one
    finally:
        del pruner.depth_importance.scores_in_batch
    assert any(decision is not None for *_, decision in one_by_one)
    assert pruner.graph_rollbacks == 0


def test_a_trial_of_every_group_restores_the_model_and_equals_its_prune(calibrated):
    pruner, run = calibrated.pruner, calibrated.run
    ranking = _ranking(pruner)
    ranked = [item for item in pruner.get_pruning_groups() if math.isfinite(item.importance)]
    before, key = _snapshot(pruner, run), pruner.state_key
    measured = {}
    for item in ranked:
        decision = item.group.decision
        measured[item.group.label] = item.group.trial(lambda model: _leaves(run(model)))
        assert item.group.unsupported_reason is None and item.group.decision is decision
        assert _unchanged(pruner, run, before), item.group.label
    assert pruner.state_key == key and pruner.graph_rollbacks == len(ranked) > 0

    # The groups rank as before the trials, channels included.
    assert _ranking(pruner) == ranking

    # The group tried first is pruned for good, after every other trial: the same edit, so the same outputs.
    label = ranked[0].group.label
    pruner.step(groups=ranked)
    with torch.no_grad():
        assert _equal(_leaves(run(pruner.model)), measured[label])
    assert not _equal(measured[label], before[2])


# -- The toy scorer ---------------------------------------------------------------

def _pruned_alone(builder, label: str, **kwargs) -> dp.DepthPruner:
    """A fresh pruner with *label* pruned, its channels chosen by the width scorer alone."""
    pruner = _chain(builder, **kwargs)
    [group] = [group for group in dp.discover_pruning_groups(pruner) if group.label == label]
    group.prune()
    return pruner


@BUILDERS
def test_the_toy_scorer_ranks_by_what_each_removal_leaves_and_prunes_its_pick(builder):
    pruner = _chain(builder)
    metric = pruner.depth_importance.metric
    before = _snapshot(pruner, lambda model: model(X))
    ranked = pruner.get_pruning_groups()
    assert _unchanged(pruner, lambda model: model(X), before)
    assert sorted(item.group.label for item in ranked) == ["addition[g.0]", "addition[g.1]", "f.2", "g.2"]

    # Each score is the metric of the model with that group really pruned.
    for item in ranked:
        alone = _pruned_alone(builder, item.group.label)
        assert item.importance == -alone.measure(metric)
    assert [item.importance for item in ranked] == sorted(item.importance for item in ranked)

    pick = ranked[0].group.label
    pruner.step()
    assert _equal(_leaves(pruner.model(X)), _leaves(_pruned_alone(builder, pick).model(X)))


@BUILDERS
def test_a_failed_trial_fails_closed_among_ten_that_work(builder):
    """Removing ``stem`` leaves layers that cannot read the input, so its edit fails the forward check."""
    pruner = _chain(builder, LONG, excluded={"tail"})
    before = _snapshot(pruner, lambda model: model(X))
    ranked = pruner.get_pruning_groups()
    assert _unchanged(pruner, lambda model: model(X), before)
    assert len(ranked) == 11 and pruner.graph_rollbacks == 11

    *working, failed = ranked
    assert failed.group.label == "stem" and math.isinf(failed.importance) and failed.group.decision is None
    assert failed.group.unsupported_reason.startswith("Trial edit failed: ")
    with pytest.raises(ValueError, match="Cannot prune an unscored group stem: Trial edit failed"):
        pruner.step(groups=[failed])
    assert all(math.isfinite(item.importance) and item.group.decision is not None for item in working)

    # Any of them can still be pruned: here the one whose trial ran first, ten rollbacks ago.
    first = next(item for item in working if item.group.label == "addition[g.0]")
    pruner.step(groups=[first])
    alone = _pruned_alone(builder, "addition[g.0]", widths=LONG, excluded={"tail"})
    assert _equal(_leaves(pruner.model(X)), _leaves(alone.model(X)))
    assert first.importance == -alone.measure(pruner.depth_importance.metric)


def test_an_error_in_the_measurement_propagates_after_the_restore():
    calls = []

    def metric(model):
        calls.append(model)
        if len(calls) == 2:
            raise ZeroDivisionError("the metric broke")
        return 1.0

    pruner = _chain(metric=metric)
    before = _snapshot(pruner, lambda model: model(X))
    with pytest.raises(ZeroDivisionError, match="the metric broke"):
        pruner.get_pruning_groups()
    assert len(calls) == 2 and pruner.graph_rollbacks == 2
    assert _unchanged(pruner, lambda model: model(X), before)


def test_a_nonfinite_batch_score_clears_the_decision():
    class Unsure(MetricAfterRemoval):
        def score_groups(self, groups):
            scores = super().score_groups(groups)
            groups[1].unsupported_reason = "not sure about this one"
            return [math.nan if index < 2 else score for index, score in enumerate(scores)]

    pruner = _chain()
    pruner.set_importance(Unsure(pruner.depth_importance.metric))
    ranked = pruner.get_pruning_groups()
    unscored = [item for item in ranked if math.isinf(item.importance)]
    assert len(unscored) == 2 and all(item.group.decision is None for item in unscored)
    assert sorted(item.group.unsupported_reason for item in unscored) == [
        "Required importance measurements are missing or nonfinite", "not sure about this one"]
    with pytest.raises(ValueError, match="Cannot prune an unscored group"):
        pruner.step(groups=unscored)
    # Nor tried: the reason it was left unscored stays.
    reasons = [item.group.unsupported_reason for item in unscored]
    assert [item.group.trial(lambda model: 1.0) for item in unscored] == [None, None]
    assert [item.group.unsupported_reason for item in unscored] == reasons and pruner.graph_rollbacks == 4


def test_a_batch_scorer_must_score_every_group():
    class Short(MetricAfterRemoval):
        def score_groups(self, groups):
            return super().score_groups(groups)[:-1]

    pruner = _chain()
    pruner.set_importance(Short(pruner.depth_importance.metric))
    with pytest.raises(RuntimeError, match="Short.score_groups returned 3 scores for 4 groups"):
        pruner.get_pruning_groups()


def test_a_batch_scorer_sees_only_the_groups_that_pass_the_checks():
    """A group refused before scoring keeps its reason and its place among the unscored."""
    class NoWidthAlignment(MetricAfterRemoval):
        supports_addition_width = False
        seen: list[str] = []

        def score_groups(self, groups):
            self.seen[:] = [group.label for group in groups]
            assert all(group.decision is not None for group in groups)
            return super().score_groups(groups)

    pruner = _chain()
    pruner.set_importance(NoWidthAlignment(pruner.depth_importance.metric))
    ranked = pruner.get_pruning_groups()
    assert sorted(NoWidthAlignment.seen) == ["f.2", "g.2"]
    refused = {item.group.label: item.group.unsupported_reason for item in ranked if math.isinf(item.importance)}
    assert refused == dict.fromkeys(["addition[g.0]", "addition[g.1]"],
                                    "Scorer does not support width-aligned additions")

    # When no group passes them, the scorer is told so: it is asked once for every ranking.
    pruner.step(groups=[item for item in ranked if item.group.label == "f.2"])
    pruner.step(groups=[item for item in pruner.get_pruning_groups() if item.group.label == "g.2"])
    ranked = pruner.get_pruning_groups()
    assert ranked and all(math.isinf(item.importance) for item in ranked)
    assert NoWidthAlignment.seen == []


# -- trial(), measure() and state_key ----------------------------------------------

def _alive() -> tuple[int, int]:
    """How many FX graphs and dependency graphs are alive."""
    gc.collect()
    kinds = [type(obj) for obj in gc.get_objects()]
    return kinds.count(torch.fx.Graph), kinds.count(DependencyGraph)


@BUILDERS
def test_trials_keep_no_edited_graph_alive(builder):
    """A trial abandons the graph it edited, with its erased nodes, and collects it before it returns."""
    edited = weakref.WeakSet()
    alive_at_each_trial = []

    def metric(model):
        edited.add(model.graph)
        alive_at_each_trial.append(len(edited))
        return 1.0

    pruner = _chain(builder, LONG, metric=metric, excluded={"tail"})
    assert len(pruner.get_pruning_groups()) == 11  # ten trials reach the metric; the stem's edit fails
    assert alive_at_each_trial == [1] * 10 and not edited

    # Nor do later rankings add a graph, whether a trial's edit worked or failed.
    alive = _alive()
    for _ in range(2):
        pruner.get_pruning_groups()
    assert pruner.graph_rollbacks == 33 and _alive() == alive


def test_an_unranked_group_can_be_tried():
    pruner = _chain()
    [group] = [group for group in dp.discover_pruning_groups(pruner) if group.label == "addition[g.1]"]
    assert group.decision is None

    def measure(model):
        """Whether the addition's branch is still there, and the width of the tensor that replaces it."""
        return "g.1" in dict(model.named_modules()), model.get_submodule("f.0").out_features

    assert measure(pruner.model) == (True, 8)
    assert group.trial(measure) == (False, 6)
    assert measure(pruner.model) == (True, 8)
    assert group.decision is None and group.unsupported_reason is None


def test_a_trial_measures_in_eval_mode_without_gradients_and_puts_the_modes_back():
    pruner = _chain()
    pruner.model.train()
    pruner.model.get_submodule("f.0").eval()
    modes = {name: module.training for name, module in pruner.model.named_modules()}

    def measure(model):
        return torch.is_grad_enabled(), any(module.training for module in model.modules())

    assert pruner.measure(measure) == (False, False)
    assert {name: module.training for name, module in pruner.model.named_modules()} == modes
    [group] = [group for group in dp.discover_pruning_groups(pruner) if group.label == "f.2"]
    assert group.trial(measure) == (False, False)
    assert {name: module.training for name, module in pruner.model.named_modules()} == modes
    assert torch.is_grad_enabled()


def test_the_state_key_changes_with_what_a_ranking_reads_and_not_with_a_trial():
    torch.manual_seed(0)
    width = dp.WidthActivationImportance()
    depth = dp.DepthActivationImportance(width_scorer=width)
    pruner = dp.DepthPruner(AdditionChain().eval(), X, excluded={"stem", "tail"},
                            depth_importance=depth, width_importance=width)

    def calibrate():
        pruner.calibrate(lambda model: model(X.clone().requires_grad_()).sum().backward())

    calibrate()
    keys = [pruner.state_key]
    hash(keys[0])

    ranked = pruner.get_pruning_groups()
    assert all(item.group.trial(lambda model: True) for item in ranked)
    assert pruner.graph_rollbacks == len(ranked) and pruner.state_key == keys[0]

    # A calibration, dropped selections, new scorers and an edit each give a key that was never seen.
    for change in (calibrate, pruner.invalidate_selections, lambda: pruner.set_importance(depth, width),
                   calibrate, pruner.step):
        change()
        assert pruner.state_key not in keys
        keys.append(pruner.state_key)


def test_a_trial_while_ranking_group_by_group_fails_closed():
    """Group by group, a decision is captured after its score, so there is nothing to try yet."""
    class OneByOne(dp.DepthImportance):
        supports_addition_groups = supports_addition_width = True

        def score_group(self, group):
            after = group.trial(lambda model: 1.0)
            return math.inf if after is None else -after

    pruner = _chain()
    ranked = pruner.get_pruning_groups(depth_importance=OneByOne())
    assert len(ranked) == 4 and pruner.graph_rollbacks == 0
    assert {(item.importance, item.group.unsupported_reason) for item in ranked} == {
        (math.inf, "A trial needs the group's decision; a scorer that tries edits while ranking sets scores_in_batch")}


# -- Width calibration at the pruner ------------------------------------------------

NOT_CALIBRATED = "The width scorer is not calibrated for this graph; call pruner.calibrate_width(forward_fn)"


def _backward(model) -> None:
    """A calibration callback: one forward and one backward pass."""
    model(X.clone().requires_grad_()).square().sum().backward()


def _ranked(pruner) -> dict[str, dp.ScoredGroup]:
    return {item.group.label: item for item in pruner.get_pruning_groups()}


def _needs_calibration(pruner, reason: str = NOT_CALIBRATED) -> str:
    """The group at which the ranking stops for *reason*."""
    with pytest.raises(ValueError, match=re.escape(f": {reason}") + "$") as raised:
        pruner.get_pruning_groups()
    return re.match(r"Cannot rank (.+?): ", str(raised.value))[1]


def _refused(ranked: dict[str, dp.ScoredGroup]) -> dict[str, str]:
    return {label: item.group.unsupported_reason for label, item in ranked.items() if math.isinf(item.importance)}


def _stores(pruner, width) -> dict[str, dict[str, torch.Tensor]]:
    """A calibrated width scorer's two stores, by module name."""
    names = {id(module): name for name, module in pruner.model.named_modules()}
    return {kind: {names[key]: scores for key, scores in store.items()}
            for kind, store in (("output", width.scores), ("input", width.scores_in))}


@BUILDERS
def test_a_calibrated_width_scorer_selects_channels_on_the_graph_it_was_filled_on(builder):
    """The two additions of the chain align widths, so their removal selects channels; ``f.2`` and ``g.2`` do not."""
    width = dp.WidthActivationImportance()
    pruner = _chain(builder, width=width)
    aligned = ["addition[g.0]", "addition[g.1]"]

    # Never calibrated: a group that selects channels stops the ranking before any trial. The others rank alone.
    assert not pruner.width_calibrated
    assert _needs_calibration(pruner) == "addition[g.0]" and pruner.graph_rollbacks == 0
    others = [group for group in dp.discover_pruning_groups(pruner) if group.label not in aligned]
    scored = dp.score_pruning_groups(others, pruner.depth_importance)
    assert sorted(item.group.label for item in scored) == ["f.2", "g.2"]
    assert all(math.isfinite(item.importance) for item in scored)

    key = pruner.state_key
    pruner.calibrate_width(_backward)
    assert pruner.width_calibrated and width.calibrated_for(pruner) and pruner.state_key != key
    ranked = _ranked(pruner)
    assert not _refused(ranked)
    for label in aligned:  # the scorer chooses them from what this pass recorded
        root = ranked[label].group.root_spec
        low, high = root.width_bounds()
        side = "out" if root.spec.alignment.expanding else "in"
        choice = selection.ChannelChoice(root, root.width_measurement_groups()[0], side, high, high - low)
        assert list(ranked[label].group.decision.addition_plan.removed) == width.choose_removed(choice)

    # An edit: the scores describe the graph before it, so nothing is selected from them.
    pruner.step(groups=[ranked["addition[g.0]"]])
    assert not pruner.width_calibrated
    assert _needs_calibration(pruner) == "addition[g.1]"
    pruner.calibrate_width(_backward)
    assert pruner.width_calibrated and not _refused(_ranked(pruner))


@BUILDERS
def test_a_width_calibration_records_what_a_depth_calibration_records(builder):
    """One pass at the same sites with the same evaluator: the same scores as the width pass of a depth scorer."""
    alone = dp.WidthActivationImportance()
    pruner = _chain(builder, width=alone)
    calls = []
    pruner.calibrate_width(lambda model: (calls.append(model), _backward(model)))
    assert calls == [pruner.model]  # one pass

    shared = dp.WidthActivationImportance()
    other = _chain(builder, width=shared, depth_importance=dp.DepthActivationImportance(width_scorer=shared))
    other.calibrate(_backward)

    mine, theirs = _stores(pruner, alone), _stores(other, shared)
    assert sorted(mine["input"]) == sorted(theirs["input"]) == ["f.1", "g.1"]
    assert not mine["output"] and not theirs["output"]
    assert all(torch.equal(mine["input"][name], theirs["input"][name]) for name in mine["input"])
    assert shared.calibrated_for(other) and not shared.calibrated_for(pruner)


def test_a_width_scorer_that_reads_no_calibration_is_left_alone():
    pruner = _chain(width=tp.importance.GroupMagnitudeImportance())
    key = pruner.state_key
    assert pruner.width_calibrated
    pruner.calibrate_width(lambda model: pytest.fail("no pass is needed"))
    assert pruner.width_calibrated and pruner.state_key == key
    assert not _refused(_ranked(pruner))


def test_a_depth_scorer_that_fills_the_width_scorer_calibrates_it_itself():
    """Its depth scores are taken at the channels its own calibration chose."""
    width = dp.WidthActivationImportance()
    pruner = _chain(width=width, depth_importance=dp.DepthActivationImportance(width_scorer=width))
    with pytest.raises(RuntimeError, match=r"DepthActivationImportance fills the width scorer in its own "
                                           r"calibration.*call pruner\.calibrate\(forward_fn\)"):
        pruner.calibrate_width(lambda model: pytest.fail("no pass is run"))
    assert not pruner.width_calibrated

    # An unranked group that selects channels names that call too.
    [group] = [group for group in dp.discover_pruning_groups(pruner) if group.label == "addition[g.0]"]
    with pytest.raises(ValueError, match=r"not calibrated for this graph; call pruner\.calibrate\("):
        group.prune()
    pruner.calibrate(_backward)
    assert pruner.width_calibrated
    group.prune()
    assert not pruner.width_calibrated


@BUILDERS
@pytest.mark.parametrize("own", [False, True], ids=["no width scorer", "another width scorer"])
def test_a_depth_calibration_selects_no_channels_from_a_stale_width_scorer(builder, own):
    """A depth scorer that does not fill the pruner's width scorer needs ``calibrate_width`` first, on each graph."""
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(6, 6), nn.Linear(6, 4), nn.Linear(4, 4), nn.Linear(4, 3))
    width = dp.WidthActivationImportance()
    depth = dp.DepthActivationImportance(width_scorer=dp.WidthActivationImportance() if own else None)
    pruner = dp.DepthPruner(model.eval(), X, graph_builder_cls=builder, width_importance=width,
                            depth_importance=depth, excluded={"3"}, residual_groups=False)
    stale = f"{NOT_CALIBRATED} before pruner.calibrate(forward_fn)"

    pruner.calibrate(_backward)
    assert _needs_calibration(pruner, stale) == "1"  # only "1" changes the width
    others = [group for group in dp.discover_pruning_groups(pruner) if group.label != "1"]
    scored = dp.score_pruning_groups(others, pruner.depth_importance)  # they need no channels
    assert len(scored) == 2 and all(math.isfinite(item.importance) for item in scored)
    pruner.calibrate_width(_backward)
    pruner.calibrate(_backward)
    ranked = _ranked(pruner)
    assert not _refused(ranked) and pruner.width_calibrated

    # An edit, then a depth calibration alone: the width scores describe the graph before the edit.
    pruner.step(groups=[ranked["2"]])
    pruner.calibrate(_backward)
    assert _needs_calibration(pruner, stale) == "1"
    [group] = [group for group in dp.discover_pruning_groups(pruner) if group.label == "1"]
    with pytest.raises(ValueError, match=r"call pruner\.calibrate_width\("):
        group.prune()
    pruner.calibrate_width(_backward)
    pruner.calibrate(_backward)
    fresh = _ranked(pruner)
    assert not _refused(fresh)
    pruner.step(groups=[fresh["1"]])
    assert pruner.model(X).shape == (4, 3)


def test_stores_that_the_caller_fills_select_channels_once_they_are_marked():
    filled = dp.WidthActivationImportance()
    source = _chain(width=filled)
    source.calibrate_width(_backward)
    filled.pair_costs.clear()  # the caller fills channel scores alone, so the lowest-scoring channels go
    expected = {label: item.group.decision.edits for label, item in _ranked(source).items()}

    stores = {}
    width = dp.WidthActivationImportance(scores_in=stores)
    pruner = _chain(width=width)
    for name, scores in _stores(source, filled)["input"].items():
        stores[id(pruner.model.get_submodule(name))] = scores
    _needs_calibration(pruner)

    width.mark_calibrated(pruner)
    ranked = _ranked(pruner)
    assert {label: item.group.decision.edits for label, item in ranked.items()} == expected
    pruner.step(groups=[ranked["addition[g.0]"]])
    _needs_calibration(pruner)


def test_a_failed_width_calibration_leaves_the_scorer_empty():
    width = dp.WidthActivationImportance()
    pruner = _chain(width=width)
    pruner.calibrate_width(_backward)
    ranked = _ranked(pruner)
    key = pruner.state_key

    def failing(model):
        _backward(model)
        raise ZeroDivisionError("the data ran out")

    modes = {name: module.training for name, module in pruner.model.named_modules()}
    with pytest.raises(ZeroDivisionError, match="the data ran out"):
        pruner.calibrate_width(failing)
    assert not width.scores and not width.scores_in and not pruner.width_calibrated
    assert {name: module.training for name, module in pruner.model.named_modules()} == modes
    assert all(not parameter.requires_grad or parameter.grad is None for parameter in pruner.model.parameters())

    # The selections ranked before it ended with the scores they were made from.
    assert pruner.state_key != key
    with pytest.raises(dp.StalePruningDecision):
        pruner.step(groups=[ranked["addition[g.0]"]])
    _needs_calibration(pruner)


class EveryGroupAlike:
    """A scorer that is a callable and says that its score covers a channel alignment."""

    supports_addition_width = True

    def __call__(self, group):
        return 1.0


def test_any_depth_scorer_selects_channels_from_a_width_calibration():
    """The weight scorer keeps the interface's ``width_plan_for``, as a user's own scorer does."""
    magnitude = tp.importance.GroupMagnitudeImportance(p=2, group_reduction="sum", normalizer=None)
    width = dp.WidthActivationImportance()
    pruner = _chain(width=width, depth_importance=dp.AggregateDepthImportance(scorer=magnitude))
    _needs_calibration(pruner)
    pruner.calibrate_width(_backward)
    ranked = _ranked(pruner)
    assert not _refused(ranked) and len(ranked) == 4
    pruner.step()
    _needs_calibration(pruner)

    # So does a callable, for which the collection asks the group itself for a plan.
    pruner.calibrate_width(_backward)
    every = dp.score_pruning_groups(dp.discover_pruning_groups(pruner), EveryGroupAlike())
    assert len(every) == 3 and all(item.importance == 1.0 for item in every)
    assert any(item.group.decision.addition_plan is not None for item in every)


class Normed(nn.Module):
    """An RMSNorm between the layers: the pruner then ranks channels with its own copy of the width scorer."""

    def __init__(self):
        super().__init__()
        self.first = nn.Linear(6, 8)
        self.norm = nn.RMSNorm(8)
        self.middle = nn.Linear(8, 12)
        self.last = nn.Linear(12, 6)

    def forward(self, x):
        return self.last(self.middle(self.norm(self.first(x))))


def test_the_pruner_s_copy_of_a_width_scorer_shares_its_calibration():
    torch.manual_seed(0)
    magnitude = tp.importance.GroupMagnitudeImportance(p=2, group_reduction="sum", normalizer=None)
    width = dp.WidthActivationImportance()
    pruner = dp.DepthPruner(Normed().eval(), X, excluded={"first", "last"}, width_importance=width,
                            depth_importance=dp.AggregateDepthImportance(scorer=magnitude))
    copy = pruner.width_importance
    assert copy is not width and copy.scores is width.scores and copy.scores_in is width.scores_in
    assert _needs_calibration(pruner) == "middle"

    pruner.calibrate_width(_backward)
    assert width.calibrated_for(pruner) and copy.calibrated_for(pruner)
    assert sorted(_stores(pruner, width)["input"]) == ["last"]
    assert not _refused(_ranked(pruner))
    pruner.step()
    assert not width.calibrated_for(pruner) and not copy.calibrated_for(pruner)


def test_a_width_calibration_must_run_the_traced_graph():
    magnitude = tp.importance.GroupMagnitudeImportance(p=2, group_reduction="sum", normalizer=None)
    width = dp.WidthActivationImportance()
    pruner = _chain(width=width, depth_importance=dp.AggregateDepthImportance(scorer=magnitude))
    torch.manual_seed(0)
    another = AdditionChain().eval()
    for forward_fn in (lambda model: None, lambda model: _backward(another)):
        with pytest.raises(RuntimeError, match="did not run the traced graph; forward_fn must run pruner.model"):
            pruner.calibrate_width(forward_fn)
        assert not pruner.width_calibrated and not width.scores and not width.scores_in

    # A pass without gradients records nothing, so the groups that select channels cannot be ranked.
    pruner.calibrate_width(lambda model: model(X))
    assert pruner.width_calibrated and not width.scores_in
    with pytest.raises(ValueError, match="^Cannot rank .*: The width scorer reads activation gradients, and some are missing"):
        _ranked(pruner)


@BUILDERS
def test_width_calibrations_keep_nothing_of_the_one_before(builder):
    magnitude = tp.importance.GroupMagnitudeImportance(p=2, group_reduction="sum", normalizer=None)
    width = dp.WidthActivationImportance()
    older = _alive()
    pruner = _chain(builder, LONG, width=width, depth_importance=dp.AggregateDepthImportance(scorer=magnitude))
    built = weakref.WeakSet()
    for _ in range(4):
        pruner.calibrate_width(_backward)
        built.add(pruner.dep_graph)
        pruner.step()
        assert not pruner.width_calibrated
    assert len(built) <= 1
    assert _alive()[1] <= older[1] + 1
