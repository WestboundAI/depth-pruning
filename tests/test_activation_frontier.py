"""Analytical checks for operation-level activation-Taylor frontiers."""

from depth_pruning.pruning.calibration import CalibrationRunner

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from depth_pruning.custom_pruners import OperationPruner
from depth_pruning.graph.dependency import trace_dependency_graph
from depth_pruning.pruning.importance.width_scorers.recorded_scores import (
    activation_scores_for_group,
    score_activation_frontier,
)
from depth_pruning.pruning.importance.depth_scorers.activation import DepthActivationImportance
from depth_pruning.pruning.importance.width_scorers.activation import WidthActivationImportance
from depth_pruning.pruning.calibration.planning import (
    ActivationMeasurementPlan,
    ActivationSite,
    resolve_width_activation_frontier,
)


def dependency_group(model, root, example, *, input_prune=False, idxs=None):
    dg = trace_dependency_graph(
        model=model.eval(), example_inputs=(example,), customized_pruners={nn.ReLU: OperationPruner()})
    pruner = dg.get_pruner_of_module(root)
    handler = pruner.prune_in_channels if input_prune else pruner.prune_out_channels
    count = pruner.get_in_channels(root) if input_prune else pruner.get_out_channels(root)
    return dg.get_pruning_group(root, handler, list(range(count)) if idxs is None else idxs)


def all_module_measurements(model):
    return ActivationMeasurementPlan(width_sites={
        ActivationSite(module, kind)
        for module in model.modules() if module is not model
        for kind in ("input", "output")
    })


def measured_width(model, example, *, multivariable=False):
    """Exercise the actual depth-calibration hook installation and cleanup."""
    width = WidthActivationImportance(multivariable=multivariable)
    depth = DepthActivationImportance(width_scorer=width)
    runner = CalibrationRunner(depth)
    runner.prepare_callbacks(all_module_measurements(model), bypass=False)

    def calibration(m):
        x = example.detach().clone().requires_grad_(True)
        m(x).sum().backward()

    runner.run_pass(model, calibration)
    assert not runner.session.handles
    return width


class Residual(nn.Module):
    def __init__(self, weight, head):
        super().__init__()
        self.p = nn.Linear(2, 2, bias=False)
        self.bn = nn.BatchNorm1d(2)
        self.f = nn.Linear(2, 2, bias=False)
        self.c = nn.Linear(2, 1, bias=False)
        with torch.no_grad():
            self.bn.running_var.fill_(1 - self.bn.eps)
            self.p.weight.copy_(torch.eye(2))
            self.f.weight.copy_(torch.tensor(weight, dtype=torch.float))
            self.c.weight.copy_(torch.tensor([head], dtype=torch.float))

    def forward(self, x):
        x = self.bn(self.p(x))
        return self.c(x + self.f(x))


@pytest.mark.parametrize("weight,head,expected", [
    ([[0, 0], [3, 0]], [0, 1], [3, 4]),
    ([[3, 0], [0, 0]], [1, 0], [7, 0]),
    ([[3, 0], [-3, 0]], [1, 1], [4, 2]),
])
def test_residual_preserves_distinct_input_and_output_operations(weight, head, expected):
    model = Residual(weight, head)
    example = torch.ones(1, 2)
    group = dependency_group(model, model.p, example)
    sites = resolve_width_activation_frontier(group)
    assert sites is not None
    assert {(s.module, s.kind) for s in sites} == {(model.f, "input"), (model.c, "input")}
    width = measured_width(model, example)
    torch.testing.assert_close(width(group), torch.tensor(expected, dtype=torch.float))


class Fanout(nn.Module):
    def __init__(self):
        super().__init__()
        self.p = nn.Linear(2, 2, bias=False)
        self.a = nn.Linear(2, 1, bias=False)
        self.b = nn.Linear(2, 1, bias=False)
        with torch.no_grad():
            self.p.weight.copy_(torch.eye(2))
            self.a.weight.fill_(1)
            self.b.weight.fill_(-1)

    def forward(self, x):
        x = self.p(x)
        return self.a(x) + self.b(x)


@pytest.mark.parametrize("multivariable", [False, True])
def test_fanout_uses_consumer_gradients_and_requires_every_branch(multivariable):
    model, x = Fanout(), torch.ones(1, 2)
    group = dependency_group(model, model.p, x)
    width = measured_width(model, x, multivariable=multivariable)
    torch.testing.assert_close(width.scores[id(model.p)], torch.zeros(2))
    torch.testing.assert_close(width(group), torch.full((2,), 2.0))
    # Even available output data must not replace a missing required edge.
    del width.scores_in[id(model.b)]
    assert width(group) is None
    assert activation_scores_for_group(group, width.scores, n_out=2,
                                       scores_in=width.scores_in) is None


class Merge(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.a = nn.Linear(2, 2, bias=False)
        self.b = nn.Linear(2, 2, bias=False)
        self.c = nn.Linear(4 if kind == "cat" else 2, 1, bias=False)
        with torch.no_grad():
            self.a.weight.copy_(torch.eye(2))
            self.b.weight.copy_(-torch.eye(2))
            self.c.weight.fill_(1)

    def forward(self, x):
        a, b = self.a(x), self.b(x)
        if self.kind == "add":
            z = a + b
        elif self.kind == "mul":
            z = a * b
        elif self.kind == "repeat":
            z = torch.cat([a, a], dim=1)
        else:
            z = torch.cat([a, b], dim=1)
        return self.c(z)


@pytest.mark.parametrize("kind,expected", [("add", [0, 0]), ("mul", [4, 9]), ("cat", [2, 3])])
def test_merge_uses_one_post_merge_boundary(kind, expected):
    model, x = Merge(kind), torch.tensor([[2., 3.]])
    group = dependency_group(model, model.a, x)
    sites = resolve_width_activation_frontier(group)
    assert sites is not None and len(sites) == 1
    assert sites[0].module is model.c and sites[0].kind == "input"
    torch.testing.assert_close(measured_width(model, x)(group), torch.tensor(expected, dtype=torch.float))


def test_cat_offset_and_repeated_root_positions():
    model, x = Merge("cat"), torch.tensor([[2., 3.]])
    group = dependency_group(model, model.b, x)
    sites = resolve_width_activation_frontier(group)
    assert sites[0].local_idxs == (2, 3)
    assert sites[0].root_idxs == (0, 1)
    torch.testing.assert_close(measured_width(model, x)(group), torch.tensor([2., 3.]))

    model = Merge("repeat")
    model.c = nn.Linear(4, 1, bias=False)
    nn.init.ones_(model.c.weight)
    group = dependency_group(model, model.a, x)
    sites = resolve_width_activation_frontier(group)
    assert sites[0].local_idxs == (0, 1, 2, 3)
    assert sites[0].root_idxs == (0, 1, 0, 1)
    torch.testing.assert_close(measured_width(model, x)(group), torch.tensor([4., 6.]))


@pytest.mark.parametrize("input_prune", [False, True])
def test_bn_and_activation_aliases_continue_to_consumer(input_prune):
    model = nn.Sequential(nn.Linear(2, 4), nn.BatchNorm1d(4), nn.ReLU(), nn.Linear(4, 2))
    root = model[3] if input_prune else model[0]
    x = torch.ones(1, 2)
    group = dependency_group(model, root, x, input_prune=input_prune)
    sites = resolve_width_activation_frontier(group)
    assert len(sites) == 1 and sites[0].module is model[3]
    assert sites[0].kind == "input"
    width = measured_width(model, x)
    torch.testing.assert_close(width(group), width.scores_in[id(model[3])])


def test_depthwise_handler_alias_also_continues():
    model = nn.Sequential(nn.Conv2d(2, 4, 1), nn.Conv2d(4, 4, 1, groups=4), nn.Conv2d(4, 2, 1))
    group = dependency_group(model, model[0], torch.ones(1, 2, 2, 2))
    sites = resolve_width_activation_frontier(group)
    assert len(sites) == 1 and sites[0].module is model[2]


def test_output_fallback_and_noncontiguous_root_domain():
    model = nn.Sequential(nn.Linear(2, 4, bias=False))
    nn.init.ones_(model[0].weight)
    x = torch.ones(1, 2)
    group = dependency_group(model, model[0], x, idxs=[1, 3])
    sites = resolve_width_activation_frontier(group)
    assert len(sites) == 1 and sites[0].kind == "output"
    width = measured_width(model, x)
    torch.testing.assert_close(width(group), torch.tensor([2., 2.]))
    # An input exclusion must preserve the same module's output contribution.
    torch.testing.assert_close(score_activation_frontier(
        group, width.scores, width.scores_in, exclude_input_modules=frozenset({model[0]}),
    ), torch.tensor([2., 2.]))


@pytest.mark.parametrize("last_first", [False, True])
def test_split_keeps_channel_routes(last_first):
    class Split(nn.Module):
        def __init__(self):
            super().__init__()
            self.p = nn.Linear(2, 4, bias=False)
            self.a = nn.Linear(2, 1, bias=False)
            self.b = nn.Linear(2, 1, bias=False)
            for p in self.parameters():
                nn.init.ones_(p)
        def forward(self, x):
            a, b = self.p(x).split(2, dim=1)
            return self.b(b) + self.a(a) if last_first else self.a(a) + self.b(b)
    model, x = Split(), torch.ones(1, 2)
    group = dependency_group(model, model.p, x)
    sites = resolve_width_activation_frontier(group)
    assert {(s.module, s.root_idxs) for s in sites} == {
        (model.a, (0, 1)), (model.b, (2, 3)),
    }
    torch.testing.assert_close(measured_width(model, x)(group), torch.full((4,), 2.))


def test_stale_vector_size_is_not_silently_truncated():
    model = Fanout()
    group = dependency_group(model, model.p, torch.ones(1, 2))
    width = WidthActivationImportance(scores_in={
        id(model.a): torch.ones(3), id(model.b): torch.ones(2),
    })
    assert width(group) is None


@pytest.mark.parametrize("bad_root", [None, -1, 2])
def test_invalid_lineage_does_not_become_zero(bad_root):
    model = Fanout()
    group = dependency_group(model, model.p, torch.ones(1, 2))
    group[-1].root_idxs[0] = bad_root
    assert resolve_width_activation_frontier(group) is None


@pytest.mark.parametrize("bad_score", [float("nan"), float("inf"), -1.])
def test_invalid_measurement_is_unscored(bad_score):
    model = Fanout()
    group = dependency_group(model, model.p, torch.ones(1, 2))
    width = WidthActivationImportance(scores_in={
        id(model.a): torch.tensor([bad_score, 0.]), id(model.b): torch.zeros(2),
    })
    assert width(group) is None


def test_calibration_exception_cleans_up_and_restores_flags():
    model = nn.Sequential(nn.Linear(2, 2), nn.BatchNorm1d(2))
    model.train()
    model[1].eval()
    flags = [m.training for m in model.modules()]
    width = WidthActivationImportance()
    depth = DepthActivationImportance(width_scorer=width)
    runner = CalibrationRunner(depth)
    runner.prepare_callbacks(all_module_measurements(model), bypass=False)
    def fail(m):
        m(torch.ones(2, 2, requires_grad=True))
        raise RuntimeError("calibration failed")
    with pytest.raises(RuntimeError, match="calibration failed"):
        runner.run_pass(model, fail)
    assert [m.training for m in model.modules()] == flags
    assert all(p.requires_grad for p in model.parameters())
    assert not runner.session.handles
    assert all(not m._forward_pre_hooks and not m._forward_hooks for m in model.modules())


def test_cleanup_removes_pending_tensor_hooks():
    model = nn.Sequential(nn.Linear(2, 2))
    width = WidthActivationImportance()
    depth = DepthActivationImportance(width_scorer=width)
    runner = CalibrationRunner(depth)
    runner.prepare_callbacks(all_module_measurements(model), bypass=False)
    held = []
    runner.run_pass(model, lambda m: held.append(m(torch.ones(1, 2, requires_grad=True))))
    held[0].sum().backward()
    assert width.scores == {} and width.scores_in == {}


@pytest.mark.parametrize("bad_score", [float("inf"), float("nan")])
def test_step_rejects_unscored_candidates_before_any_mutation(bad_score):
    from depth_pruning import DepthPruner
    from depth_pruning.graph.addition.state import AdditionState
    from depth_pruning.pruning.collection import ScoredGroup
    first, second = Mock(), Mock()
    groups = [ScoredGroup(0., first), ScoredGroup(bad_score, second)]
    with pytest.raises(ValueError, match="unscored group"):
        DepthPruner.step(SimpleNamespace(_addition_state=AdditionState(None)), n=2, groups=groups)
    first.prune.assert_not_called()
    second.prune.assert_not_called()


def test_ancestor_plan_rejects_one_missing_required_slice():
    from depth_pruning.graph.cat_ancestors import CatAncestorGroup
    from depth_pruning.pruning.width.transform import _plan_ancestor_width

    model = Merge("cat")
    model.c = nn.Linear(4, 2)
    full = dependency_group(model, model.c, torch.ones(1, 2), input_prune=True)
    scorer = lambda group: None if group[0].dep.target.module is model.b else torch.ones(2)
    pruner = SimpleNamespace(dep_graph=full._DG, width_importance=scorer)
    rs = SimpleNamespace(pruner=pruner, get_module=lambda: model.c,
                         build_full_cascade_for_prune=lambda helper: full)
    groups = [CatAncestorGroup("a", model.a, 1, 2), CatAncestorGroup("b", model.b, 1, 2)]
    assert _plan_ancestor_width(rs, None, 4, 2, scorer, groups) is None
