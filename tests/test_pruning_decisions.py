"""Public ranking, revalidation and transaction contracts."""
import copy
import json
import math

import pytest
import torch
import torch_pruning as tp
from torch import nn
from torch.nn import functional as F

import depth_pruning as dp
from depth_pruning.errors import PruningBatchError, StalePruningDecision
from depth_pruning.pruning.width.edits import _execute_width_plan
from tests.helpers.models import WidthSiblings
from tests.helpers.pruners import BUILDERS
from tests.helpers.qwen import make_qwen3_pruner, tiny_qwen3


def magnitude():
    return dp.AggregateDepthImportance(tp.importance.GroupMagnitudeImportance(
        group_reduction="sum", normalizer=None))


class ChannelOrder:
    def __init__(self):
        self.reverse = False
        self.calls = 0

    def __call__(self, group):
        self.calls += 1
        values = torch.arange(len(group[0].idxs)).float()
        return values.flip(0) if self.reverse else values


def chain(before=4, after=8, *, width=None, depth=None):
    model = nn.Sequential(nn.Linear(6, before), nn.Linear(before, after), nn.Linear(after, 2))
    return dp.DepthPruner(model, torch.randn(2, 6), excluded={"0", "2"}, residual_groups=False,
                          depth_importance=depth, width_importance=width)


@pytest.mark.parametrize("before,after", [(4, 8), (8, 4)])
@pytest.mark.parametrize("use_step", [True, False])
def test_ranked_transform_applies_scored_indices_once(before, after, use_step):
    width = ChannelOrder()
    p = chain(before, after, width=width, depth=magnitude())
    ref = copy.deepcopy(p.model)
    [item] = p.get_pruning_groups()
    assert math.isfinite(item.importance) and width.calls == 1
    width.reverse = True
    if use_step:
        p.step(groups=[item])
    else:
        item.group.prune()
    assert width.calls == 1
    x = torch.randn(2, 6, requires_grad=True)
    h = ref.get_submodule("0")(x)
    head = ref.get_submodule("2")
    expected = (nn.functional.linear(h, head.weight[:, 4:], head.bias) if before < after
                else head(h[:, 4:]))
    actual = p.model(x)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual.sum(), x)[0],
                               torch.autograd.grad(expected.sum(), x)[0])


@pytest.mark.parametrize("scores", [None, torch.ones(3), torch.ones(9), torch.full((8,), float("nan"))])
def test_unavailable_width_never_splices_the_root(scores):
    p = chain(width=lambda _: scores, depth=magnitude())
    x, version = p.example_inputs, p.graph_version
    out, params = p.model(x).detach(), dict(p.model.named_parameters())
    [item] = p.get_pruning_groups()
    assert item.importance == math.inf and item.group.unsupported_reason
    for prune in (lambda: p.step(groups=[item]), item.group.prune, dp.discover_pruning_groups(p)[0].prune):
        with pytest.raises((ValueError, RuntimeError), match="width|channel"):
            prune()
        assert dict(p.model.named_parameters()) == params and p.graph_version == version
        torch.testing.assert_close(p.model(x), out)


def test_unavailable_taylor_and_measured_zero_are_distinct():
    p = chain(4, 4)
    version = p.graph_version
    x = p.example_inputs
    out = p.model(x).detach()
    for call in (p.get_pruning_groups, p.step):
        with pytest.raises(ValueError, match="Cannot rank 1: The depth scorer reads weight gradients"):
            call()
    torch.testing.assert_close(p.model(x), out)
    assert p.graph_version == version
    (p.model(x).sum() * 0).backward()
    [item] = p.get_pruning_groups()
    assert item.importance == 0
    p.step(groups=[item])
    assert "1" not in p.name_to_module


@pytest.mark.parametrize("after", [4, 8])
def test_frozen_addition_parameters_need_taylor_evidence_but_have_magnitude(after):
    x = torch.randn(2, 6, requires_grad=True)
    p = dp.DepthPruner(WidthSiblings(4, after).requires_grad_(False), x, width_importance=ChannelOrder())
    def ranked_addition(scorer=None):
        return next(item for item in p.get_pruning_groups(depth_importance=scorer)
                    if isinstance(item.group.root_spec, dp.AdditionRootSpec))
    before = p.model(x).detach()
    for call in (ranked_addition, p.step):
        with pytest.raises(ValueError, match="The depth scorer reads weight gradients"):
            call()
    torch.testing.assert_close(p.model(x), before)
    assert 0 < ranked_addition(magnitude()).importance < math.inf


@pytest.mark.parametrize("which", ["depth", "width"])
def test_unexpected_scorer_error_retains_root_and_cause(which):
    def broken(_):
        raise IndexError("scorer bug")
    p = chain(width=broken if which == "width" else ChannelOrder(), depth=magnitude())
    with pytest.raises(RuntimeError, match=r"rank 1: scorer bug") as raised:
        p.get_pruning_groups(depth_importance=broken if which == "depth" else None)
    assert isinstance(raised.value.__cause__, IndexError)
    if which == "width":
        p = chain(width=broken, depth=dp.DepthActivationImportance(width_scorer=broken))
        with pytest.raises(RuntimeError, match=r"width channels for 1: scorer bug") as raised:
            p.calibrate(lambda m: m(p.example_inputs.requires_grad_()).sum().backward())
        assert isinstance(raised.value.__cause__, IndexError)


def test_foreign_and_rediscovered_duplicate_fail_before_first_edit():
    a = chain(4, 4, depth=magnitude())
    b = chain(4, 4, depth=magnitude())
    [first] = a.get_pruning_groups()
    for other, message in ((b.get_pruning_groups()[0], "another pruner"),
                           (a.get_pruning_groups()[0], "Duplicate")):
        with pytest.raises(ValueError, match=message):
            a.step(2, groups=[first, other])
        assert a.graph_version == b.graph_version == 1


@pytest.mark.parametrize("n", [0, -1])
def test_nonpositive_step_skips_ranking(n, monkeypatch):
    pruner = chain()
    version = pruner.graph_version
    monkeypatch.setattr(pruner, "get_pruning_groups", lambda **_: pytest.fail("Unexpected ranking"))
    pruner.step(n)
    assert pruner.graph_version == version


def test_batch_can_bypass_adjacent_ranked_transforms():
    x = torch.randn(2, 4, requires_grad=True)
    model = nn.Sequential(*(nn.Linear(4, 4) for _ in range(4)))
    p = dp.DepthPruner(model, x, depth_importance=magnitude(), residual_groups=False,
                       excluded={"0", "3"})
    first, second = sorted(p.get_pruning_groups(), key=lambda item: item.group.label)
    expected = model[3](model[0](x))
    p.step(2, groups=[first, second])
    assert p.graph_version == 3
    actual = p.model(x)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual.sum(), x)[0],
                               torch.autograd.grad(expected.sum(), x)[0])


def test_batch_rejects_later_group_if_its_input_width_changed():
    model = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 8), nn.Linear(8, 8), nn.Linear(8, 2))
    pruner = dp.DepthPruner(model, torch.randn(2, 4), depth_importance=magnitude(),
                            width_importance=ChannelOrder(), excluded={"0", "3"}, residual_groups=False)
    selected = sorted(pruner.get_pruning_groups(), key=lambda item: item.group.label)
    version = pruner.graph_version

    with pytest.raises(PruningBatchError, match="channel dimensions changed") as failure:
        pruner.step(2, groups=selected)

    assert failure.value.committed_roots == ("1",)
    assert failure.value.failed_root == "2"
    assert pruner.graph_version == version + 1
    assert pruner.model.get_submodule("2").in_features == 4


def test_recalibration_supersedes_old_ranked_addition_without_a_graph_edit():
    width = ChannelOrder()
    depth = dp.DepthActivationImportance(width_scorer=width)
    x = torch.randn(2, 6)
    p = dp.DepthPruner(WidthSiblings().eval(), x, width_importance=width, depth_importance=depth)
    discovered = [g for g in dp.discover_pruning_groups(p) if isinstance(g.root_spec, dp.AdditionRootSpec)]
    def rank():
        p.calibrate(lambda model: model(x.detach().requires_grad_()).sum().backward())
        return dp.score_pruning_groups(discovered, depth)[0]
    first = rank()
    width.reverse = True
    second = rank()
    assert first.group is not second.group
    assert all(math.isfinite(item.importance) for item in (first, second))
    assert "Retained channels: [4, 5, 6, 7]" in str(first.group)
    assert "Retained channels: [0, 1, 2, 3]" in str(second.group)
    expected = p.model(x).detach()
    weights = p.model.tail.weight.detach().clone()
    with pytest.raises(RuntimeError, match="Stale calibration"):
        p.step(groups=[first])
    assert p.graph_version == 1
    torch.testing.assert_close(p.model(x), expected)
    p.step(groups=[second])
    torch.testing.assert_close(p.model.tail.weight, weights[:, :4])


def test_unranked_group_after_an_edit_is_a_stale_decision():
    model = nn.Sequential(nn.Linear(6, 4), nn.Linear(4, 4), nn.Linear(4, 4), nn.Linear(4, 2))
    p = dp.DepthPruner(model, torch.randn(2, 6), excluded={"0", "3"}, residual_groups=False,
                       depth_importance=magnitude())
    first, second = dp.discover_pruning_groups(p)
    first.prune()
    with pytest.raises(StalePruningDecision, match="rediscover before pruning"):
        second.prune()


def test_dropped_addition_width_plan_is_a_stale_decision():
    width = ChannelOrder()
    depth = dp.DepthActivationImportance(width_scorer=width)
    x = torch.randn(2, 6)
    p = dp.DepthPruner(WidthSiblings().eval(), x, width_importance=width, depth_importance=depth)
    p.calibrate(lambda model: model(x.detach().requires_grad_()).sum().backward())
    item = next(g for g in p.get_pruning_groups() if isinstance(g.group.root_spec, dp.AdditionRootSpec))
    assert math.isfinite(item.importance) and item.group.is_dimension_changing
    expected = p.model(x).detach()
    p._addition_state.invalidate_width_plans()
    with pytest.raises(StalePruningDecision, match="Stale addition width plan"):
        p.step(groups=[item])
    with pytest.raises(StalePruningDecision, match="Stale addition width plan"):
        _execute_width_plan(item.group.root_spec, item.group._decision.addition_plan)
    torch.testing.assert_close(p.model(x), expected)


def _width_addition(pruner):
    return next(item for item in pruner.get_pruning_groups()
                if isinstance(item.group.root_spec, dp.AdditionRootSpec))


def test_decision_types_and_errors_are_public():
    from depth_pruning.errors import InvalidWidthPlan
    from depth_pruning.pruning.decision import PruningDecision
    assert dp.PruningDecision is PruningDecision
    assert dp.StalePruningDecision is StalePruningDecision
    assert dp.InvalidWidthPlan is InvalidWidthPlan


def test_invalidated_selection_is_a_stale_decision():
    width = ChannelOrder()
    x = torch.randn(2, 6)
    p = dp.DepthPruner(WidthSiblings().eval(), x, width_importance=width, depth_importance=magnitude())
    assert all(group.decision is None for group in dp.discover_pruning_groups(p))
    item = _width_addition(p)
    assert isinstance(item.group.decision, dp.PruningDecision) and item.group.is_dimension_changing
    calls = width.calls
    p.invalidate_selections()
    with pytest.raises(dp.StalePruningDecision, match="Stale calibration"):
        p.step(groups=[item])
    assert p.graph_version == 1
    p.step(groups=[_width_addition(p)])
    assert width.calls > calls and p.graph_version == 2


def test_set_importance_swaps_scorers_and_drops_selections():
    x = torch.randn(2, 6)
    p = dp.DepthPruner(WidthSiblings().eval(), x, width_importance=ChannelOrder(), depth_importance=magnitude())
    item = _width_addition(p)
    width, depth = ChannelOrder(), magnitude()
    p.set_importance(depth, width)
    assert p.width_importance is width and p.depth_importance is depth
    with pytest.raises(dp.StalePruningDecision, match="Stale calibration"):
        p.step(groups=[item])
    width.reverse = True
    weights = p.model.tail.weight.detach().clone()
    p.step(groups=[_width_addition(p)])
    torch.testing.assert_close(p.model.tail.weight, weights[:, :4])


def test_recorded_addition_width_replays_on_a_fresh_trace():
    torch.manual_seed(0)
    model, x = WidthSiblings().eval(), torch.randn(2, 6)
    reverse = ChannelOrder()
    reverse.reverse = True
    ranked = dp.DepthPruner(copy.deepcopy(model), x, width_importance=reverse, depth_importance=magnitude())
    item = _width_addition(ranked)
    record = json.loads(json.dumps(item.group.decision.to_record()))
    assert record["removed"] == [4, 5, 6, 7]
    ranked.step(groups=[item])

    def no_selection(group):
        raise AssertionError("a replay selected channels again")

    fresh = dp.DepthPruner(copy.deepcopy(model), x, width_importance=no_selection, depth_importance=magnitude())
    [group] = [g for g in dp.discover_pruning_groups(fresh) if isinstance(g.root_spec, dp.AdditionRootSpec)]
    for changed in ({**record, "signature": "another edit"}, {**record, "removed": [0, 1, 2, 3]},
                    {**record, "sources": ["another_source"]}, None):
        with pytest.raises(ValueError, match="generate a fresh ranking"):
            group.replay(changed)
    group.replay(record)
    assert group.decision.to_record() == record
    fresh.step(groups=[dp.ScoredGroup(item.importance, group)])
    torch.testing.assert_close(fresh.model(x), ranked.model(x))


def test_only_width_aligned_additions_have_a_record():
    p = chain(4, 8, width=ChannelOrder(), depth=magnitude())
    [item] = p.get_pruning_groups()
    with pytest.raises(ValueError, match="width-aligned addition"):
        item.group.decision.to_record()
    with pytest.raises(ValueError, match="generate a fresh ranking"):
        item.group.replay({"removed": [0], "sources": [], "signature": ""})


def test_replacement_refreshes_live_maps_and_invalidates_a_ranked_group():
    depth = dp.DepthActivationImportance()
    p = chain(4, 4, depth=depth)
    p.calibrate(lambda m: m(p.example_inputs.requires_grad_()).sum().backward())
    [item] = p.get_pruning_groups()
    old_module, old_dg = p.name_to_module["1"], p.dep_graph
    replacement = nn.Linear(4, 4)
    p.replace_module_by_name("1", replacement)
    assert p.name_to_module["1"] is replacement
    assert old_module not in p.module_to_name and old_dg is not p.dep_graph
    assert p._addition_state.provenance.modules["1"] is replacement
    assert p.group_builder.get_node("1") is not None
    with pytest.raises(RuntimeError, match="module replacement"):
        item.group.prune()
    with pytest.raises(ValueError, match="not calibrated for this graph"):
        p.get_pruning_groups()


def test_scorer_rebind_requires_each_owners_calibration():
    d = dp.DepthActivationImportance()
    a = chain(4, 4, depth=d)
    b = chain(4, 4, depth=magnitude())
    a.calibrate(lambda m: m(a.example_inputs.requires_grad_()).sum().backward())
    [old] = a.get_pruning_groups()
    assert math.isfinite(old.importance)
    for rank in (lambda: b.get_pruning_groups(depth_importance=d), a.get_pruning_groups):
        with pytest.raises(ValueError, match="not calibrated for this graph"):
            rank()
    with pytest.raises(RuntimeError, match="Stale calibration"):
        a.step(groups=[old])


def test_failed_width_splice_rolls_back_only_uncommitted_edit(monkeypatch):
    class Parallel(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 8), nn.Linear(8, 2))
            self.b = copy.deepcopy(self.a)

        def forward(self, x):
            return self.a(x), self.b(x)

    x = torch.randn(2, 4)
    p = dp.DepthPruner(Parallel(), x, width_importance=ChannelOrder(), depth_importance=magnitude(),
                       excluded={"0", "2"}, residual_groups=False)
    first, second = sorted(p.get_pruning_groups(), key=lambda g: g.group.label)
    second_out = p.model(x)[1].detach()
    original = dict(p.model.b.named_parameters())
    rewire = p._graph_builder.fx_rewire_and_delete
    def fail_on_second(names, *args, **kwargs):
        rewire(names, *args, **kwargs)
        if second.group.label in names or "b.1" in names:
            raise RuntimeError("injected after splice")
    monkeypatch.setattr(p._graph_builder, "fx_rewire_and_delete", fail_on_second)
    with pytest.raises(PruningBatchError, match="injected after splice") as failure:
        p.step(2, groups=[first, second])
    assert failure.value.committed_roots == ("a.1",)
    assert p.graph_version == 2
    assert "a.1" not in p.name_to_module and p.model.a.get_submodule("2").in_features == 4
    assert dict(p.model.b.named_parameters()) == original
    torch.testing.assert_close(p.model(x)[1], second_out)


@pytest.mark.parametrize("last", [True, False])
def test_last_axis_branch_removal_keeps_sibling_and_correct_consumer_columns(last):
    class LastAxis(nn.Module):
        def __init__(self):
            super().__init__()
            self.arm = nn.Linear(4, 2)
            self.other = nn.Linear(4, 3)
            self.head = nn.Linear(5, 1)

        def forward(self, x):
            arms = (self.other(x), self.arm(x)) if last else (self.arm(x), self.other(x))
            return self.head(torch.cat(arms, dim=-1))

    x = torch.randn(2, 3, 4, requires_grad=True)
    p = dp.DepthPruner(LastAxis(), x, depth_importance=magnitude(), excluded={"other", "head"})
    head, other = copy.deepcopy(p.model.head), copy.deepcopy(p.model.other)
    expected = nn.functional.linear(other(x), head.weight[:, :3] if last else head.weight[:, 2:], head.bias)
    [item] = p.get_pruning_groups()
    assert math.isfinite(item.importance)
    p.step(groups=[item])
    torch.testing.assert_close(p.model(x), expected)
    torch.testing.assert_close(p.model.other.weight, other.weight)


class ArmConcat(nn.Module):
    """``head(cat([a(x), b(x)], dim))`` with Linear or 1x1 Conv layers."""

    def __init__(self, layer, dim, widths=(3, 5)):
        super().__init__()
        self.dim = dim
        self.a = layer(4, widths[0])
        self.b = layer(4, widths[1])
        self.head = layer(sum(widths), 2)

    def forward(self, x):
        return self.head(torch.cat([self.a(x), self.b(x)], dim=self.dim))


def conv1x1(in_channels, out_channels):
    return nn.Conv2d(in_channels, out_channels, 1)


def concat_pruner(model, x, builder):
    return dp.DepthPruner(copy.deepcopy(model), x, graph_builder_cls=builder, excluded={"head"},
                          residual_groups=False, depth_importance=magnitude(),
                          width_importance=tp.importance.GroupMagnitudeImportance(
                              group_reduction="sum", normalizer=None))




@BUILDERS
@pytest.mark.parametrize("layer,dim,shape", [
    (nn.Linear, -1, (2, 6, 4)),
    (nn.Linear, 2, (2, 6, 4)),
    (nn.Linear, 1, (2, 4)),
    (nn.Linear, -1, (2, 4)),
    (conv1x1, 1, (2, 4, 5, 5)),
    (conv1x1, -3, (2, 4, 5, 5)),
], ids=["linear-BSC-dim-1", "linear-BSC-dim2", "linear-BC-dim1", "linear-BC-dim-1",
        "conv-NCHW-dim1", "conv-NCHW-dim-3"])
def test_concat_arm_prune_is_exact_however_the_channel_axis_is_written(builder, layer, dim, shape):
    torch.manual_seed(0)
    model = ArmConcat(layer, dim).eval()
    x = torch.randn(*shape)
    p = concat_pruner(model, x, builder)
    [item] = [g for g in p.get_pruning_groups() if g.group.label == "a"]
    assert math.isfinite(item.importance)
    p.step(groups=[item])
    head = model.head
    linear = F.linear if isinstance(head, nn.Linear) else F.conv2d
    with torch.no_grad():
        torch.testing.assert_close(p.model(x), linear(model.b(x), head.weight[:, 3:], head.bias))


@BUILDERS
def test_sequence_axis_concat_fails_closed(builder):
    model = ArmConcat(nn.Linear, 1, widths=(4, 4)).eval()
    model.head = nn.Linear(4, 2)
    ranked = concat_pruner(model, torch.randn(2, 6, 4), builder).get_pruning_groups()
    assert sorted(g.group.label for g in ranked) == ["a", "b"]
    assert all(math.isinf(g.importance) and g.group.unsupported_reason for g in ranked)


class InPlaceAfterResidual(nn.Module):
    """``relu_`` writes the sum; without ``a`` it would write the caller's input."""

    def __init__(self):
        super().__init__()
        self.a = nn.Conv2d(3, 3, 1)
        self.head = nn.Linear(48, 2)

    def forward(self, x):
        return self.head(torch.relu_(torch.flatten(x + self.a(x), 1)))


@BUILDERS
@pytest.mark.parametrize("residual", [True, False], ids=["residual", "transform"])
def test_rewire_that_would_expose_an_in_place_write_fails_closed(builder, residual):
    from depth_pruning.pruning.collection import discover_pruning_groups

    torch.manual_seed(0)
    x = torch.randn(2, 3, 4, 4)
    p = dp.DepthPruner(InPlaceAfterResidual().eval(), x, graph_builder_cls=builder, excluded={"head"},
                       residual_groups=residual, depth_importance=magnitude())
    [item] = p.get_pruning_groups()
    assert item.group.label == "a" and math.isinf(item.importance)
    assert "Unsafe graph rewrite" in item.group.unsupported_reason
    names = [n.name for n in p.model.graph.nodes]
    [group] = discover_pruning_groups(p)
    with pytest.raises(ValueError, match="Unsafe graph rewrite"):
        group.prune()
    assert [n.name for n in p.model.graph.nodes] == names


class FreshScratch(nn.Module):
    """An in-place write on fresh storage that no rewrite can reach."""

    def __init__(self):
        super().__init__()
        self.a = nn.Linear(4, 4)
        self.head = nn.Linear(4, 2)

    def forward(self, x):
        h = self.a(x)
        return self.head(h * torch.ones_like(h).mul_(2))


@BUILDERS
def test_write_out_of_rewrite_reach_needs_no_dry_run(builder, monkeypatch):
    from depth_pruning.graph.rewrite import delete

    def copy_graph(graph):
        raise AssertionError("no rewrite can reach the write")

    torch.manual_seed(0)
    model = FreshScratch().eval()
    x = torch.randn(3, 4)
    p = concat_pruner(model, x, builder)
    monkeypatch.setattr(delete, "copy_graph", copy_graph)
    [item] = p.get_pruning_groups()
    assert item.group.label == "a" and math.isfinite(item.importance)
    p.step(groups=[item])
    with torch.no_grad():
        torch.testing.assert_close(p.model(x), model.head(2 * x))


class DuplicateAfterPrune(nn.Module):
    """Removing ``a`` leaves ``cat([x, x])``, which the prune folds into ``head``."""

    def __init__(self):
        super().__init__()
        self.a = nn.Conv2d(3, 3, 1)
        self.head = nn.Conv2d(6, 2, 1)

    def forward(self, x):
        return self.head(torch.cat([x + self.a(x), x], 1)).relu_()


@BUILDERS
def test_rewrite_dry_run_leaves_the_model_untouched(builder, monkeypatch):
    from depth_pruning.graph.rewrite import delete

    copies = []
    real = delete.copy_graph
    monkeypatch.setattr(delete, "copy_graph", lambda graph: copies.append(graph) or real(graph))
    torch.manual_seed(0)
    model = DuplicateAfterPrune().eval()
    x = torch.randn(2, 3, 4, 4)
    p = concat_pruner(model, x, builder)
    names = [n.name for n in p.model.graph.nodes]
    [item] = p.get_pruning_groups()
    assert copies and math.isfinite(item.importance)
    assert [n.name for n in p.model.graph.nodes] == names
    assert torch.equal(p.model.get_submodule("head").weight, model.head.weight)
    p.step(groups=[item])
    with torch.no_grad():
        torch.testing.assert_close(p.model(x), model.head(torch.cat([x, x], 1)).relu())


def test_attention_dry_run_agrees_with_the_ranking(monkeypatch):
    from depth_pruning.graph.rewrite import delete
    from depth_pruning.graph.addition import validation

    p = make_qwen3_pruner(tiny_qwen3())

    def ranking():
        return [(g.group.label, g.importance, g.group.unsupported_reason) for g in p.get_pruning_groups()]

    expected = ranking()
    names = [n.name for n in p.model.graph.nodes]
    copies = []
    real = delete.copy_graph
    monkeypatch.setattr(delete, "copy_graph", lambda graph: copies.append(graph) or real(graph))
    monkeypatch.setattr(validation, "effects_in_rewrite_reach", lambda ctx: True)
    assert ranking() == expected
    assert len(copies) == len(expected)
    assert [n.name for n in p.model.graph.nodes] == names
