"""A rolled-back edit leaves the other decisions of its ranking prunable.

A rollback restores the model exactly, but the graph it restores is a copy:
its nodes are new objects, and the width plans, the storage analysis and
the dependency graph are dropped. A group or decision from before it is
therefore resolved again on the live graph, as after an edit, and its
channels are proved there, never selected again. The plans of a calibration
stay valid: the groups rank after the rollback as they did before it.
"""
from __future__ import annotations

import math

import pytest
import torch
import torch_pruning as tp
from torch import nn

import depth_pruning as dp
from depth_pruning.errors import StalePruningDecision
from depth_pruning.graph.dependency import routing_restore_point
from tests.helpers.models import AdditionChain
from tests.helpers.pruners import BUILDERS

X = torch.randn(4, 6, generator=torch.Generator().manual_seed(0))


class ChannelOrder:
    """Width scores that rise with the channel index, or fall with it once :attr:`reverse` is set."""

    def __init__(self):
        self.reverse = False

    def __call__(self, group):
        values = torch.arange(len(group[0].idxs)).float()
        return values.flip(0) if self.reverse else values


class EveryGroupAlike:
    """Ranks every group the same; it reads nothing, so only the decisions matter."""

    supports_addition_width = True

    def __call__(self, group) -> float:
        return 1.0


def _chain() -> tuple[nn.Module, dict]:
    """Two additions that change the width and two layers before the last addition; the ends stay."""
    return AdditionChain(), dict(excluded={"stem", "tail"})


def _layers() -> tuple[nn.Module, dict]:
    """Two removable layers between two that stay."""
    model = nn.Sequential(nn.Linear(6, 5), nn.Linear(5, 5), nn.Linear(5, 5), nn.Linear(5, 3))
    return model, dict(excluded={"0", "3"}, residual_groups=False)


def _pruner(builder, toy=_chain, **kwargs) -> dp.DepthPruner:
    torch.manual_seed(0)
    model, setup = toy()
    return dp.DepthPruner(model.eval(), X, graph_builder_cls=builder, width_importance=ChannelOrder(),
                          **setup, **kwargs)


def _rank(pruner) -> dict[str, dp.ScoredGroup]:
    ranked = dp.score_pruning_groups(dp.discover_pruning_groups(pruner), EveryGroupAlike())
    return {item.group.label: item for item in ranked if math.isfinite(item.importance)}


def _state(pruner) -> tuple:
    """Everything a rollback must restore: the weights, the generated code and the output."""
    with torch.no_grad():
        output = pruner.model(X)
    return ({name: value.clone() for name, value in pruner.model.state_dict().items()},
            pruner.model.code, output)


def _same(left: tuple, right: tuple) -> bool:
    return (left[0].keys() == right[0].keys() and all(torch.equal(left[0][k], right[0][k]) for k in left[0])
            and left[1] == right[1] and torch.equal(left[2], right[2]))


def _roll_back(group: dp.PruningGroup, monkeypatch) -> None:
    """Make *group*'s whole edit, then fail it, so that the transaction restores the model."""
    kind = type(group.root_spec)
    edit = kind.prune_payload

    def failing(self, live):
        edit(self, live)
        raise RuntimeError("the edit failed")

    with monkeypatch.context() as patch:
        patch.setattr(kind, "prune_payload", failing)
        with pytest.raises(RuntimeError, match="the edit failed"):
            group.prune()


def _pruned_alone(builder, label: str, **kwargs) -> tuple:
    """The state after pruning *label* on a fresh pruner."""
    pruner = _pruner(builder, **kwargs)
    pruner.step(groups=[_rank(pruner)[label]])
    return _state(pruner)


@BUILDERS
def test_a_rollback_is_counted_and_keeps_the_graph_version(builder, monkeypatch):
    pruner = _pruner(builder)
    ranked = _rank(pruner)
    before, version = _state(pruner), pruner.graph_version
    assert pruner.graph_rollbacks == 0
    for count, item in enumerate(ranked.values(), start=1):
        _roll_back(item.group, monkeypatch)
        assert _same(_state(pruner), before)
        assert (pruner.graph_version, pruner.graph_rollbacks) == (version, count)
    assert all(item.group.decision.graph_rollbacks == 0 for item in ranked.values())


@BUILDERS
@pytest.mark.parametrize("then", ["addition[g.0]", "addition[g.1]"], ids=["the same group", "another group"])
def test_a_width_aligned_addition_is_pruned_after_a_rollback(builder, then, monkeypatch):
    """The decision's own channels are applied: a new selection would take the other end of the tensor."""
    pruner = _pruner(builder)
    ranked = _rank(pruner)
    decision = ranked[then].group.decision
    assert decision.addition_plan is not None and decision.edits

    _roll_back(ranked["addition[g.0]"].group, monkeypatch)
    pruner.width_importance.reverse = True
    pruner.step(groups=[ranked[then]])

    assert _same(_state(pruner), _pruned_alone(builder, then))
    assert ranked[then].group.decision is decision


@BUILDERS
def test_every_decision_of_a_ranking_survives_the_rollback_of_all_of_them(builder, monkeypatch):
    labels = list(_rank(_pruner(builder)))
    assert sorted(labels) == ["addition[g.0]", "addition[g.1]", "f.2", "g.2"]
    for label in labels:
        pruner = _pruner(builder)
        ranked = _rank(pruner)
        for item in ranked.values():
            _roll_back(item.group, monkeypatch)
        pruner.step(groups=[ranked[label]])
        assert _same(_state(pruner), _pruned_alone(builder, label)), label


class KeptNodeRoot(dp.TransformRootSpec):
    """A transform root that reads its consumers through an FX node it keeps, as a root of a graph region does."""

    kind = "kept node"
    claims_members = True

    @classmethod
    def discover(cls, pruner, *, claimed=frozenset()):
        roots = super().discover(pruner, claimed=claimed)
        for root in roots:
            [root.call] = pruner.group_builder.call_sites(pruner.module_to_name[root.get_module()])
        return roots

    def region(self):
        region, sources = super().region()
        return (region, tuple(user.name for user in self.call.users)), sources


class KeptNodes:
    """Declares :class:`KeptNodeRoot` as the kind of every transform root."""

    def bind(self, pruner):
        return dp.CustomRootBinding("kept nodes", KeptNodeRoot, key=())


@BUILDERS
@pytest.mark.filterwarnings("ignore:Custom root 'kept nodes' matches no module")
@pytest.mark.parametrize("then", ["1", "2"], ids=["the same group", "another group"])
def test_a_root_that_keeps_graph_nodes_is_found_again_after_a_rollback(builder, then, monkeypatch):
    setup = dict(toy=_layers, custom_roots=[KeptNodes()])
    pruner = _pruner(builder, **setup)
    ranked = _rank(pruner)
    assert set(ranked) == {"1", "2"}
    assert all(type(item.group.root_spec) is KeptNodeRoot for item in ranked.values())
    stale = ranked["1"].group.root_spec.call

    _roll_back(ranked["1"].group, monkeypatch)
    assert stale not in pruner.model.graph.nodes  # the restored graph is a copy
    pruner.step(groups=[ranked[then]])

    assert then not in pruner.name_to_module
    assert _same(_state(pruner), _pruned_alone(builder, then, **setup))


class Arms(nn.Module):
    """Two heads read three concatenated arms, so a head's width edit cuts all three and moves the offsets."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 8, 3, padding=1)
        self.a0 = nn.Conv2d(8, 8, 1)
        self.b0, self.b1 = nn.Conv2d(8, 6, 1), nn.Conv2d(6, 8, 1)
        self.c0, self.c1 = nn.Conv2d(8, 5, 1), nn.Conv2d(5, 8, 1)
        self.wide, self.narrow = nn.Conv2d(24, 8, 1), nn.Conv2d(24, 6, 1)

    def forward(self, x):
        s = self.stem(x)
        c = torch.cat([self.a0(s), self.b1(self.b0(s)), self.c1(self.c0(s))], dim=1)
        return self.wide(c), self.narrow(c)


@BUILDERS
@pytest.mark.parametrize("how", ["trial", "failed edit"])
def test_a_calibrated_ranking_is_the_same_after_a_rollback(builder, how, monkeypatch):
    """The calibration's width plans read concat offsets that a prune moves in place."""
    torch.manual_seed(0)
    x = torch.randn(3, 3, 8, 8)
    width = dp.WidthActivationImportance()
    pruner = dp.DepthPruner(
        Arms().eval(), x, graph_builder_cls=builder, width_importance=width,
        depth_importance=dp.DepthActivationImportance(width_scorer=width), excluded={"stem"},
    )

    def calibrate():
        pruner.calibrate(lambda m: sum(y.square().sum() for y in m(x.clone().requires_grad_())).backward())

    def rank():
        ranked = {item.group.label: item for item in pruner.get_pruning_groups()}
        return ranked, {label: (item.importance, item.group.decision.edits) for label, item in ranked.items()}

    for label in ("a0", "b0", "b1", "c0", "c1", "wide", "narrow"):
        calibrate()  # its plans read the dependency graph that the next edit changes
        ranked, before = rank()
        assert len(before) == 7 and len(before["wide"][1]) == 3
        if how == "trial":
            assert ranked[label].group.trial(lambda model: 1.0) == 1.0
        else:
            _roll_back(ranked[label].group, monkeypatch)
        assert rank()[1] == before, label


@BUILDERS
@pytest.mark.parametrize("how", ["trial", "failed edit"])
def test_an_addition_that_changes_the_width_keeps_its_calibrated_score_after_a_rollback(builder, how, monkeypatch):
    """The rollback drops the plan that calibration proved; the ranking proves the same channels again."""
    def calibrated():
        torch.manual_seed(0)
        model, setup = _chain()
        width = dp.WidthActivationImportance()
        pruner = dp.DepthPruner(
            model.eval(), X, graph_builder_cls=builder, width_importance=width,
            depth_importance=dp.DepthActivationImportance(width_scorer=width), **setup)
        pruner.calibrate(lambda m: m(X.clone().requires_grad_()).square().sum().backward())
        return pruner

    def rank(pruner):
        ranked = {item.group.label: item for item in pruner.get_pruning_groups()}
        return ranked, {label: (item.importance, item.group.decision.edits) for label, item in ranked.items()}

    pruner = calibrated()
    ranked, before = rank(pruner)
    aligned = [label for label, (_, edits) in before.items() if label.startswith("addition") and edits]
    assert len(aligned) == 2 and len(before) == 4
    for label in before:
        if how == "trial":
            assert ranked[label].group.trial(lambda model: 1.0) == 1.0
        else:
            _roll_back(ranked[label].group, monkeypatch)
        ranked, after = rank(pruner)
        assert after == before, label

    for label in aligned:
        undisturbed = calibrated()
        undisturbed.step(groups=[rank(undisturbed)[0][label]])
        pruner = calibrated()
        rank(pruner)[0]["addition[g.0]"].group.trial(lambda model: 1.0)
        pruner.step(groups=[rank(pruner)[0][label]])
        assert _same(_state(pruner), _state(undisturbed))


class Routes(nn.Module):
    """A concatenation, a split and a slice between one convolution and its readers."""

    def __init__(self):
        super().__init__()
        self.stem, self.side = nn.Conv2d(3, 8, 1), nn.Conv2d(3, 4, 1)
        self.left, self.right = nn.Conv2d(6, 2, 1), nn.Conv2d(6, 2, 1)
        self.part = nn.Conv2d(5, 2, 1)

    def forward(self, x):
        joined = torch.cat([self.stem(x), self.side(x)], dim=1)
        left, right = torch.split(joined, [6, 6], dim=1)
        return self.left(left), self.right(right), self.part(joined[:, 2:7])


def _routing(dep_graph) -> list:
    """The channel counts and edge mappings that a prune edits in the dependency graph."""
    counts = [(node.module.id, {name: value if isinstance(value, int) else list(value)
                                for name, value in vars(node.module).items()
                                if name in ("concat_sizes", "split_sizes", "offsets", "start", "end")})
              for node in dep_graph.module2node.values()
              if node.type in (tp.ops.OPTYPE.CONCAT, tp.ops.OPTYPE.SPLIT, tp.ops.OPTYPE.SLICE)]
    mappings = [[None if mapping is None else (type(mapping).__name__, repr(vars(mapping)))
                 for mapping in dep.index_mapping]
                for node in dep_graph.module2node.values() for dep in node.dependencies]
    return [counts, mappings]


def test_the_routing_of_a_dependency_graph_is_put_back():
    model = Routes().eval()
    dep_graph = tp.DependencyGraph().build_dependency(model, torch.randn(1, 3, 4, 4))
    cut = lambda: dep_graph.get_pruning_group(model.stem, tp.prune_conv_out_channels, [0, 3]).prune()  # noqa: E731
    dep_graph.get_pruning_group(model.stem, tp.prune_conv_out_channels, [0])
    before = _routing(dep_graph)
    assert len(before[0]) == 3

    restore = routing_restore_point(dep_graph)
    cut()
    cut()
    counts, mappings = _routing(dep_graph)
    assert all(after != saved for after, saved in zip(counts, before[0])) and mappings != before[1]
    restore()
    assert _routing(dep_graph) == before

    routing_restore_point(None)()


@BUILDERS
def test_an_unranked_group_from_before_a_rollback_must_be_rediscovered(builder, monkeypatch):
    pruner = _pruner(builder, toy=_layers)
    first, second = dp.discover_pruning_groups(pruner)
    assert first.discovered_on_live_graph()
    _roll_back(first, monkeypatch)

    assert not second.discovered_on_live_graph()
    with pytest.raises(StalePruningDecision, match="Stale transform group; rediscover before pruning"):
        second.prune()
    [refused] = dp.score_pruning_groups([second], EveryGroupAlike())
    assert math.isinf(refused.importance)
    assert refused.group.unsupported_reason == "Stale discovery; rediscover groups before ranking"

    again = {group.label: group for group in dp.discover_pruning_groups(pruner)}
    assert again[second.label].discovered_on_live_graph()
    again[second.label].prune()
    assert second.label not in pruner.name_to_module
