"""Live, read-only regime classification agrees with structural pruning."""

import pytest
import torch
import torch_pruning as tp
from torch import nn

import depth_pruning as dp
from depth_pruning.pruning import collection, discovery
from depth_pruning.pruning.group import PruningGroup
from depth_pruning.pruning.regime import PruneRegime
from depth_pruning.pruning.roots import RootSpec, TransformRootSpec
from depth_pruning.pruning.roots.base import build_out_channel_cascade


class AttentionBranch(nn.Module):
    """Small Q/K/V graph with selectable residual boundaries."""

    def __init__(self, boundary="residual", *, projection=False):
        super().__init__()
        self.attn = nn.Module()
        for name in ("q_proj", "k_proj", "v_proj"):
            self.attn.add_module(name, nn.Linear(4, 4, bias=False))
        if projection:
            self.attn.o_proj = nn.Linear(4, 4, bias=False)
        self.boundary = boundary

    def forward(self, x):
        y = torch.stack((self.attn.q_proj(x), self.attn.k_proj(x),
                         self.attn.v_proj(x))).sum(dim=0)
        if hasattr(self.attn, "o_proj"):
            y = self.attn.o_proj(y)
        if self.boundary == "none":
            return y
        if self.boundary == "kwargs":
            return torch.add(input=x, other=y)
        return x + y


def attention_group(boundary="residual", *, projection=False):
    """A pruner of the branch whose Q/K/V are one custom root, and that root's group."""
    custom = pytest.importorskip("depth_pruning.custom")
    attention = custom.CustomRoot("attention", ("q_proj", "k_proj", "v_proj"))
    pruner = dp.DepthPruner(AttentionBranch(boundary, projection=projection), torch.randn(2, 4),
                            residual_groups=False, custom_roots=[attention])
    group = next(g for g in dp.discover_pruning_groups(pruner) if g.label == "attention[attn]")
    return pruner, group


@pytest.mark.parametrize("boundary", ["residual", "kwargs"])
def test_attention_probe_is_read_only_and_tracks_graph_edits(boundary):
    pruner, group = attention_group(boundary)
    model = pruner.model
    x = torch.randn(2, 4)
    before_output = model(x).detach().clone()
    before_graph = str(model.graph)
    before_params = {name: p.detach().clone() for name, p in model.named_parameters()}

    for _ in range(2):
        assert dp.detect_regime(group) is PruneRegime.FULL_BRANCH
    assert str(model.graph) == before_graph
    torch.testing.assert_close(model(x), before_output)
    for name, parameter in model.named_parameters():
        torch.testing.assert_close(parameter, before_params[name])

    # The boundaries that detection reads are the ones the prune removes.
    group.prune()
    pruner.model.graph.lint()
    torch.testing.assert_close(pruner.model(x), x)
    assert not any(n.op == "call_module" for n in pruner.model.graph.nodes)


@pytest.mark.parametrize("case", ["no_merge", "projection"])
def test_attention_stays_partial_where_no_addition_can_lose_it(case):
    pruner, group = attention_group("none" if case == "no_merge" else "residual", projection=case == "projection")
    before = str(pruner.model.graph)
    assert dp.detect_regime(group) is PruneRegime.WIDTH_PARTIAL
    assert group.root_spec.splice_nodes is None
    assert str(pruner.model.graph) == before


class TransformBranch(nn.Module):
    def __init__(self, full_branch):
        super().__init__()
        self.producer = nn.Linear(4, 4)
        self.root = nn.Linear(4, 4)
        self.head = nn.Linear(4, 1)
        self.full_branch = full_branch

    def forward(self, x):
        x = self.producer(x)
        y = self.root(x)
        return self.head(x + y if self.full_branch else y)


@pytest.mark.parametrize("full_branch", [False, True])
def test_transform_regime_agrees_with_measurement_and_execution(full_branch):
    x = torch.randn(2, 4)
    pruner = dp.DepthPruner(TransformBranch(full_branch), x,
                           excluded={"producer", "head"}, residual_groups=False)
    group = next(g for g in dp.discover_pruning_groups(pruner)
                 if g.get_root_module() is pruner.model.root)
    before = str(pruner._fx_graph.graph)
    expected = PruneRegime.FULL_BRANCH if full_branch else PruneRegime.WIDTH_PARTIAL
    assert dp.detect_regime(group) is expected
    assert group.root_spec.chain_sites().is_full_branch is full_branch
    assert str(pruner._fx_graph.graph) == before

    with torch.no_grad():
        bypass = pruner.model.head(pruner.model.producer(x))
    group.prune()
    assert "root" not in dict(pruner.model.named_modules())
    torch.testing.assert_close(pruner.model(x), bypass)


def test_custom_roots_can_override_regime_without_changing_dispatch():
    class CustomRoot(RootSpec):
        op_subtree_names = []

        @classmethod
        def discover(cls, pruner, **kwargs):
            return [cls()]

        def get_module(self):
            return nn.Identity()

        def prune_payload(self, group):
            pass

    class ResidualCustomRoot(CustomRoot):
        def detect_regime(self):
            return PruneRegime.ADDITION

    assert dp.detect_regime(dp.PruningGroup(None, CustomRoot())) is PruneRegime.WIDTH_PARTIAL
    assert dp.detect_regime(dp.PruningGroup(None, ResidualCustomRoot())) is PruneRegime.ADDITION


def test_root_kinds_without_planners_fail_closed():
    class CustomRoot(RootSpec):
        @classmethod
        def discover(cls, pruner, **kwargs):
            return [cls()]

        def get_module(self):
            return nn.Identity()

        def prune_payload(self, group):
            pass

    root = CustomRoot()
    with pytest.raises(TypeError, match="Unsupported width root: CustomRoot"):
        root.width_bounds()
    with pytest.raises(TypeError, match="Unsupported width root: CustomRoot"):
        root.plan_width(None, refresh=True)
    # No splice nodes and no chain: nothing to measure, so no width cascade either.
    assert root.depth_measurement() is None
    with pytest.raises(ValueError, match="No width cascade for CustomRoot"):
        root.width_measurement_groups()
    # A custom root selects no channels unless it changes width, and owns no plan type.
    assert not root.needs_width_selection(PruneRegime.WIDTH_PARTIAL)
    assert list(root.width_seeds(None, PruneRegime.WIDTH_PARTIAL)) == []
    with pytest.raises(TypeError, match="Unsupported width plan for CustomRoot: object"):
        list(root.width_seeds(object(), PruneRegime.WIDTH_PARTIAL))
    # Nor does it have a recorded selection to replay, or rules of its own for claims.
    assert root.replay_width([0]) is None
    assert root.kind == "user" and not root.resolve_before_prune and not root.separates_own_claims
    # It declares no regimes, so no scorer capability is required of it.
    assert root.regimes == frozenset()
    # Without splice nodes it has no residual boundary to measure.
    assert root.measurement_pair is None


class _UnknownRoot(RootSpec):
    """A root kind no built-in scorer knows."""

    def __init__(self, pruner, name):
        self.pruner, self.name, self.op_subtree_names = pruner, name, []

    @classmethod
    def discover(cls, pruner, *, claimed=frozenset()):
        return [cls(pruner, "2")]

    def get_module(self):
        return self.pruner.name_to_module[self.name]

    def prune_payload(self, group):
        raise AssertionError("an unscored group is never pruned")


def test_capability_checks_read_the_regimes_a_root_kind_declares():
    """A root kind that can prune in the addition regime needs a capable scorer."""

    class AdditionLikeRoot(_UnknownRoot):
        regimes = frozenset({PruneRegime.ADDITION})

    class NoAdditions(dp.DepthImportance):
        def score_group(self, group):
            return 1.0

    model = nn.Sequential(nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 2))
    pruner = dp.DepthPruner(model, torch.randn(4, 8), residual_groups=False, excluded={"0", "4"})
    with pytest.raises(TypeError, match="NoAdditions cannot score addition groups"):
        collection.score_pruning_groups([PruningGroup(pruner, AdditionLikeRoot(pruner, "2"))], NoAdditions())
    [ranked] = collection.score_pruning_groups([PruningGroup(pruner, _UnknownRoot(pruner, "2"))], NoAdditions())
    assert ranked.importance == 1.0


def test_custom_roots_key_and_describe_themselves():
    model = nn.Sequential(nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 2))
    pruner = dp.DepthPruner(model, torch.randn(4, 8), residual_groups=False, excluded={"0", "4"})
    group = PruningGroup(pruner, _UnknownRoot(pruner, "2"))
    assert group.root_key == (_UnknownRoot, "2")
    assert "\n[0] User Root: 2  (Linear) \n[1] Operations (0):\n" in str(group)


def test_aggregate_scores_a_custom_root_kind_from_the_values_it_declares():
    """The scorer reads the regime and the depth cascade, not the root class."""

    class FullBranchRoot(_UnknownRoot):
        regimes = frozenset({PruneRegime.FULL_BRANCH})

        def detect_regime(self):
            return PruneRegime.FULL_BRANCH

        @property
        def depth_partition_root(self):
            return self.get_module()

        def build_d_cascade(self):
            return build_out_channel_cascade(self.pruner.dep_graph, self.get_module())

    model = nn.Sequential(nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 2))
    magnitude = tp.importance.GroupMagnitudeImportance(group_reduction="sum", normalizer=None)
    pruner = dp.DepthPruner(model, torch.randn(4, 8), depth_importance=dp.AggregateDepthImportance(magnitude),
                            residual_groups=False, excluded={"0", "4"})
    group = PruningGroup(pruner, FullBranchRoot(pruner, "2"))
    # imp(D) of a whole deletion of layer 2: its weight rows, bias excluded.
    expected = float(pruner.name_to_module["2"].weight.detach().pow(2).sum())
    assert pruner.depth_importance.score_group(group) == pytest.approx(expected, rel=1e-6)
    assert group.unsupported_reason is None


class _UnknownPlan:
    """A width plan type no built-in scorer can cost."""


def _narrowing_pruner(depth):
    """Layer 2 narrows 16 channels to 8, so pruning it plans a width edit."""
    model = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 8), nn.ReLU(), nn.Linear(8, 2))
    return dp.DepthPruner(model, torch.randn(4, 8), depth_importance=depth,
                          residual_groups=False, excluded={"0", "4"})


def test_aggregate_ranks_a_width_plan_it_cannot_cost_last(monkeypatch):
    magnitude = tp.importance.GroupMagnitudeImportance(group_reduction="sum", normalizer=None)
    pruner = _narrowing_pruner(dp.AggregateDepthImportance(magnitude))
    monkeypatch.setattr(TransformRootSpec, "plan_width", lambda self, scorer, refresh=False: _UnknownPlan())
    [ranked] = pruner.get_pruning_groups()
    assert ranked.importance == float("inf")
    assert ranked.group.unsupported_reason.endswith("cannot score _UnknownPlan width plans")


def test_activation_ranks_a_width_plan_it_cannot_cost_last():
    """An unknown plan type once added a width cost of zero."""
    x = torch.randn(4, 8)
    pruner = _narrowing_pruner(dp.DepthActivationImportance())
    pruner.model(x).sum().backward()  # weight gradients for the default Taylor width scorer
    depth = pruner.depth_importance
    pruner.calibrate(lambda m: m(x.clone().requires_grad_()).sum().backward())
    [key] = depth.calibration_result.width_plans
    depth.calibration_result.width_plans[key] = _UnknownPlan()
    [ranked] = pruner.get_pruning_groups()
    assert ranked.importance == float("inf")
    assert ranked.group.unsupported_reason == "DepthActivationImportance cannot score _UnknownPlan width plans"


class _UnknownRegimeTransform(TransformRootSpec):
    @classmethod
    def discover(cls, pruner, *, claimed=frozenset()):
        return [cls(pruner, pruner.name_to_module["2"])]

    def detect_regime(self):
        return PruneRegime.ADDITION


@pytest.mark.parametrize("scorer", ["aggregate", "activation"])
@pytest.mark.parametrize("root_cls, reason", [(_UnknownRoot, "_UnknownRoot roots"),
                                              (_UnknownRegimeTransform, "a transform root in the addition regime")],
                         ids=["unknown-root", "unknown-regime"])
def test_unknown_root_kinds_and_regimes_rank_last(monkeypatch, scorer, root_cls, reason):
    """A score of 0 would rank a group no scorer understands first."""
    x = torch.randn(4, 8)
    model = nn.Sequential(nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 2))
    magnitude = tp.importance.GroupMagnitudeImportance(group_reduction="sum", normalizer=None)
    depth = dp.AggregateDepthImportance(magnitude) if scorer == "aggregate" else dp.DepthActivationImportance()
    pruner = dp.DepthPruner(model, x, depth_importance=depth, residual_groups=False, excluded={"0", "4"})
    monkeypatch.setattr(discovery, "ROOT_DISCOVERERS", [root_cls])
    if scorer == "activation":
        pruner.calibrate(lambda m: m(x.clone().requires_grad_()).sum().backward())
    [ranked] = pruner.get_pruning_groups()
    assert ranked.importance == float("inf")
    assert ranked.group.unsupported_reason.endswith(f"cannot score {reason}")
    with pytest.raises(ValueError, match="unscored group"):
        ranked.group.prune()


class _CountedTransform(TransformRootSpec):
    """A subclass with its own discovery, which the inherited key does not describe."""

    calls = 0

    @classmethod
    def discover(cls, pruner, *, claimed=frozenset()):
        cls.calls += 1
        return super().discover(pruner, claimed=claimed)


def test_discovery_reuses_roots_until_what_it_reads_changes(monkeypatch):
    model = nn.Sequential(nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 2))
    magnitude = tp.importance.GroupMagnitudeImportance(group_reduction="sum", normalizer=None)
    pruner = dp.DepthPruner(model, torch.randn(4, 8), depth_importance=dp.AggregateDepthImportance(magnitude),
                            residual_groups=False, excluded={"4"})

    def roots():
        return [group.root_spec for group in dp.discover_pruning_groups(pruner)]

    first = roots()
    assert [rs.label for rs in first] == ["0", "2"]
    assert all(again is rs for again, rs in zip(roots(), first, strict=True))
    pruner.excluded_modules.add(pruner.name_to_module["0"])
    assert [rs.label for rs in roots()] == ["2"]
    pruner.excluded_modules.clear()
    pruner.excluded_keywords.add("2")
    assert [rs.label for rs in roots()] == ["0"]
    pruner.excluded_keywords.discard("2")
    second = roots()
    assert [rs.label for rs in second] == ["0", "2"] and second[0] is not first[0]
    pruner.invalidate_selections()
    assert all(again is not rs for again, rs in zip(roots(), second, strict=True))
    pruner.step()
    assert [rs.label for rs in roots()] in (["0"], ["2"])

    monkeypatch.setattr(discovery, "ROOT_DISCOVERERS", [_CountedTransform])
    roots()
    roots()
    assert _CountedTransform.calls == 2
