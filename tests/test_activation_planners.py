"""Measurement-first planning, selective probes, and retained width selection."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn
from torch.fx import symbolic_trace

import depth_pruning as dp
from depth_pruning.pruning.importance.depth_scorers.activation import DepthActivationImportance
from depth_pruning.pruning.importance.width_scorers.activation import WidthActivationImportance
from depth_pruning.pruning.calibration import HookSession
from depth_pruning.pruning.calibration.planning import (
    ActivationMeasurementPlan,
    ActivationSite,
    fx_activation_site,
    plan_activation_measurements,
    plan_module_activation_site,
)
from depth_pruning.pruning.calibration.runner import CalibrationRunner
from depth_pruning.pruning.importance.width_scorers.unit_scorers import activation_cost_at
from depth_pruning.graph.fx_grouping import FxGroupBuilder
from depth_pruning.pruning.discovery import iter_root_specs
from tests.helpers.models import HEAD_INPUT, CatMergeCNN, HeadAttentionBlock
from tests.helpers.pruners import calibrated_activation_pruner


class Chain(nn.Module):
    def __init__(self):
        super().__init__()
        self.p = nn.Linear(2, 4, bias=False)
        self.root = nn.Linear(4, 2, bias=False)
        self.head = nn.Linear(2, 1, bias=False)
        with torch.no_grad():
            self.p.weight.fill_(1)
            self.root.weight.copy_(torch.tensor([[1., 2., 0., 0.], [0., 0., 3., 4.]]))
            self.head.weight.fill_(1)

    def forward(self, x):
        return self.head(self.root(self.p(x)))


def make_pruner(model=None, *, exclude_producer=True):
    model = Chain() if model is None else model
    width = WidthActivationImportance()
    depth = DepthActivationImportance(width_scorer=width)
    pruner = dp.DepthPruner(
        model, torch.ones(1, 2), width_importance=width, depth_importance=depth,
        excluded={"p", "head"} if exclude_producer else {"head"},
        residual_groups=False,
    )
    return pruner, width, depth


def backward(model):
    model(torch.ones(1, 2, requires_grad=True)).sum().backward()


def test_planning_reads_no_scores_and_deduplicates_shared_frontier():
    pruner, width, depth = make_pruner(exclude_producer=False)
    pruner.width_importance = Mock(side_effect=AssertionError("planning read importance"))
    before = pruner.model.code
    plan = plan_activation_measurements(pruner, iter_root_specs(pruner))
    assert set(plan.depth) == {"p", "root"}
    assert set(plan.width_groups) == {"p", "root"}
    assert plan.width_sites == {ActivationSite(pruner.model.root, "input")}
    assert not plan.unsupported
    assert width.scores == {} and width.scores_in == {}
    assert pruner.model.code == before
    assert all(not m._forward_hooks and not m._forward_pre_hooks for m in pruner.model.modules())


def test_calibration_installs_only_planned_hooks_and_uses_analytical_scores():
    pruner, width, depth = make_pruner()
    observed = []
    def calibrate(model):
        observed.append({name: (len(m._forward_pre_hooks), len(m._forward_hooks))
                         for name, m in model.named_modules()})
        backward(model)
    pruner.calibrate(forward_fn=calibrate)
    assert len(observed) == 2
    assert observed[0]["root"] == (1, 1)  # width input, which is also the pair costs' X; their Y
    assert observed[1]["root"] == (1, 1)  # depth X / Z
    assert observed[0]["p"] == observed[1]["p"] == (0, 0)
    assert observed[0]["head"] == observed[1]["head"] == (0, 0)
    assert width.scores == {}
    assert set(width.scores_in) == {id(pruner.model.root)}
    torch.testing.assert_close(width.scores_in[id(pruner.model.root)], torch.tensor([2., 4., 6., 8.]))
    # Every input channel is 2, so each costs the same in either place: |6-2| and |14-2|.
    torch.testing.assert_close(width.pair_costs["root"], torch.tensor([[4., 12.]] * 4))
    torch.testing.assert_close(depth.calibration_result.width_plans["root"].root_indices, torch.tensor([0, 1]))
    # Width selection still sees 2+4, but the bypass covers the removed root.
    # There are no surviving width consumers: total = |6-2| + |14-2| = 16.
    torch.testing.assert_close(width(depth.calibration_result.width_plans["root"].full_group),
                               torch.tensor([2., 4., 6., 8.]))
    assert pruner.get_pruning_groups()[0].importance == pytest.approx(16.)


@pytest.mark.parametrize("conv", [False, True], ids=["linear", "conv"])
@pytest.mark.parametrize("sibling_weights,expected", [([2., 3.], 3.), ([-1., -2.], 2.)])
def test_contracting_root_excludes_only_its_own_consumer_score(conv, sibling_weights, expected):
    class Fanout(nn.Module):
        def __init__(self):
            super().__init__()
            def layer(n_in, n_out):
                return (nn.Conv2d(n_in, n_out, 1, bias=False) if conv else
                        nn.Linear(n_in, n_out, bias=False))
            self.p = layer(2, 2)
            self.root = layer(2, 1)
            self.post = layer(1, 1)
            self.sibling = layer(2, 1)
            with torch.no_grad():
                self.p.weight.copy_(torch.eye(2).reshape_as(self.p.weight))
                self.root.weight.fill_(1)
                self.post.weight.fill_(1)
                self.sibling.weight.copy_(torch.tensor(sibling_weights).reshape_as(self.sibling.weight))

        def forward(self, x):
            x = self.p(x)
            return self.post(self.root(x)) + self.sibling(x)

    example = torch.ones(1, 2, 1, 1) if conv else torch.ones(1, 2)
    width = WidthActivationImportance()
    depth = DepthActivationImportance(width_scorer=width)
    pruner = dp.DepthPruner(Fanout(), example, width_importance=width, depth_importance=depth,
                            excluded={"p", "post", "sibling"}, residual_groups=False)
    pruner.calibrate(forward_fn=lambda model: model(example.clone().requires_grad_(True)).sum().backward())
    model = pruner.model
    assert depth.measurement_plan.width_sites == {
        ActivationSite(model.root, "input"), ActivationSite(model.sibling, "input"),
    }
    plan = depth.calibration_result.width_plans["root"]
    torch.testing.assert_close(plan.root_indices, torch.tensor([0]))
    torch.testing.assert_close(width.scores_in[id(model.root)], torch.ones(2))
    full_width = torch.ones(2) + torch.tensor(sibling_weights).abs()
    torch.testing.assert_close(width(plan.full_group), full_width)
    assert depth.scores["root"] == pytest.approx(1.)
    assert pruner.get_pruning_groups()[0].importance == pytest.approx(expected)
    # Scoring must not mutate shared width data or change pruning's selection.
    torch.testing.assert_close(width(plan.full_group), full_width)
    pruner.step()
    result = pruner.model(example)
    torch.testing.assert_close(result, torch.full_like(result, 1. + sibling_weights[1]))


def test_shared_width_probe_remains_in_expanding_candidates_score():
    pruner, width, depth = make_pruner(exclude_producer=False)
    pruner.calibrate(forward_fn=backward)
    # Producer expansion and root contraction share root.input. Only the
    # contracting candidate excludes it; producer width still costs 2+4.
    scores = {pruner.module_to_name[item.group.get_root_module()]: item.importance
              for item in pruner.get_pruning_groups()}
    assert scores["root"] == pytest.approx(16.)
    assert depth.scores["p"] == pytest.approx(7.)
    assert scores["p"] == pytest.approx(13.)


@pytest.mark.parametrize("bad_measurement", [torch.tensor([float("nan"), 4., 6., 8.]), torch.ones(3)])
def test_excluding_root_width_still_requires_valid_measurements(bad_measurement):
    pruner, width, depth = make_pruner()
    pruner.calibrate(forward_fn=backward)
    width.scores_in[id(pruner.model.root)] = bad_measurement
    assert pruner.get_pruning_groups()[0].importance == float("inf")
    del width.scores_in[id(pruner.model.root)]
    with pytest.raises(ValueError, match="reads activation gradients, and some are missing"):
        pruner.get_pruning_groups()


def test_depth_scoring_keeps_calibrated_selection_when_scorer_changes():
    pruner, width, depth = make_pruner()
    pruner.calibrate(forward_fn=backward)
    expected = pruner.get_pruning_groups()[0].importance
    pruner.width_importance = Mock(side_effect=AssertionError("unexpected reselection"))
    assert pruner.get_pruning_groups()[0].importance == expected
    pruner.width_importance.assert_not_called()


def test_weight_width_calibration_preserves_gradients_for_pruning():
    import torch_pruning as tp

    model = Chain()
    width = tp.importance.GroupTaylorImportance(group_reduction="sum", normalizer=None)
    depth = DepthActivationImportance(width_scorer=width)
    pruner = dp.DepthPruner(model, torch.ones(1, 2), excluded={"p", "head"},
                            depth_importance=depth, width_importance=width,
                            residual_groups=False)
    backward(pruner.model)
    gradients = [p.grad.clone() for p in pruner.model.parameters()]
    pruner.calibrate(forward_fn=backward)
    for p, grad in zip(pruner.model.parameters(), gradients):
        torch.testing.assert_close(p.grad, grad)
    assert pruner.get_pruning_groups()[0].importance == pytest.approx(16.)
    pruner.step()
    assert pruner.model(torch.ones(1, 2)).shape == (1, 1)


def test_full_branch_and_square_candidates_skip_width_calibration():
    pruner, width, calls = calibrated_activation_pruner(CatMergeCNN())
    assert calls["n"] == 1
    assert pruner.depth_importance.measurement_plan.width_sites == set()
    assert width.scores == {} and width.scores_in == {}
    assert all(torch.isfinite(torch.tensor(g.importance)) for g in pruner.get_pruning_groups())


def test_missing_width_measurement_stops_the_ranking():
    pruner, width, depth = make_pruner()
    # No gradient-enabled inputs: there can be no Taylor observations.
    pruner.calibrate(forward_fn=lambda model: model(torch.ones(1, 2)))
    assert "root" in depth.measurement_plan.missing
    with pytest.raises(ValueError, match="^Cannot rank root: The width scorer reads activation gradients, and some are missing"):
        pruner.get_pruning_groups()


def test_torch_pruning_failure_in_width_planning_marks_the_group_unsupported(monkeypatch):
    def fail(root_spec):
        # Torch-Pruning's slice mapping on a slice without a start index.
        raise TypeError("'>=' not supported between instances of 'int' and 'NoneType'")

    monkeypatch.setattr(dp.TransformRootSpec, "width_measurement_groups", fail)
    pruner, _, depth = make_pruner()

    plan = plan_activation_measurements(pruner, iter_root_specs(pruner))
    assert plan.unsupported["root"].startswith(
        "Torch-Pruning cannot build the width cascade: TypeError"
    )

    pruner.calibrate(forward_fn=backward)
    assert pruner.get_pruning_groups()[0].importance == float("inf")


@pytest.mark.parametrize("with_siblings", [False, True])
def test_cat_ancestor_plans_share_one_consumer_probe(with_siblings):
    class Cat(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = nn.Linear(2, 2, bias=False)
            self.b = nn.Linear(2, 2, bias=False)
            self.root = nn.Linear(4, 2, bias=False)
            self.head = nn.Linear(2, 1, bias=False)
            self.side_a = nn.Linear(2, 1, bias=False)
            self.side_b = nn.Linear(2, 1, bias=False)
            with torch.no_grad():
                self.a.weight.copy_(torch.eye(2))
                self.b.weight.copy_(2*torch.eye(2))
                self.root.weight.copy_(torch.tensor([[1., 2., 0., 0.], [0., 0., 3., 4.]]))
                self.head.weight.fill_(1)
                self.side_a.weight.fill_(1)
                self.side_b.weight.fill_(1)
        def forward(self, x):
            a, b = self.a(x), self.b(x)
            y = self.head(self.root(torch.cat([a, b], dim=1)))
            return y + self.side_a(a) + self.side_b(b) if with_siblings else y

    model = Cat()
    width = WidthActivationImportance()
    depth = DepthActivationImportance(width_scorer=width)
    pruner = dp.DepthPruner(model, torch.ones(1, 2), excluded={"a", "b", "head", "side_a", "side_b"},
                            depth_importance=depth, width_importance=width,
                            residual_groups=False)
    plan = plan_activation_measurements(pruner, iter_root_specs(pruner))
    assert len(plan.width_groups["root"]) == 2
    expected_sites = {ActivationSite(model.root, "input")}
    if with_siblings:
        expected_sites.update({ActivationSite(model.side_a, "input"), ActivationSite(model.side_b, "input")})
    assert plan.width_sites == expected_sites
    pruner.calibrate(forward_fn=backward)
    assert [sl.indices for sl in depth.calibration_result.width_plans["root"].ancestor_slices] == [[0], [0]]
    torch.testing.assert_close(width.scores_in[id(model.root)], torch.tensor([1., 2., 6., 8.]))
    # Cat positions [0,2] contribute 1+6 through root.input, excluded from the
    # total. Bypass = 2+12; surviving sibling consumers contribute 1+2.
    assert pruner.get_pruning_groups()[0].importance == pytest.approx(17. if with_siblings else 14.)


def test_depth_snapshots_match_each_forward_before_combined_backward():
    pruner, width, depth = make_pruner()
    def calibrate(model):
        first = model(torch.ones(1, 2, requires_grad=True))
        second = model(torch.full((1, 2), 2., requires_grad=True))
        (first.sum() + second.sum()).backward()
    pruner.calibrate(forward_fn=calibrate)
    assert depth.scores["root"] == pytest.approx(16. * 3)
    assert pruner.get_pruning_groups()[0].importance == pytest.approx(16. * 3)


@pytest.mark.parametrize("fail", [False, True])
def test_functional_depth_probe_is_temporary_and_exception_safe(fail):
    class Residual(nn.Module):
        def __init__(self):
            super().__init__()
            self.branch = nn.Linear(2, 2, bias=False)
            self.head = nn.Linear(2, 1, bias=False)
            with torch.no_grad():
                self.branch.weight.copy_(torch.diag(torch.tensor([1., 2.])))
                self.head.weight.fill_(1)
        def forward(self, x):
            return self.head(x + self.branch(x))

    width = WidthActivationImportance()
    depth = DepthActivationImportance(width_scorer=width)
    pruner = dp.DepthPruner(Residual(), torch.ones(1, 2), excluded={"head"},
                            width_importance=width, depth_importance=depth)
    code = pruner.model.code
    nodes = tuple(pruner.model.graph.nodes)
    def calibrate(model):
        assert tuple(model.graph.nodes) != nodes
        value = model(torch.tensor([[2., 3.]], requires_grad=True))
        if fail:
            raise RuntimeError("test failure")
        value.sum().backward()
    if fail:
        with pytest.raises(RuntimeError, match="test failure"):
            pruner.calibrate(forward_fn=calibrate)
        assert not depth.calibration_result.complete
    else:
        pruner.calibrate(forward_fn=calibrate)
        assert pruner.get_pruning_groups()[0].importance == pytest.approx(8.)
    assert pruner.model.code == code
    assert tuple(pruner.model.graph.nodes) == nodes
    assert all(not m._forward_hooks and not m._forward_pre_hooks for m in pruner.model.modules())


@pytest.mark.parametrize("multivariable", [False, True])
@pytest.mark.parametrize("mode", ["bypass", "full_branch", "residual"])
@pytest.mark.parametrize("opposing_samples", [False, True])
@pytest.mark.parametrize("layout", ["nc", "bsh", "nchw"])
def test_multivariable_depth_calibration(multivariable, mode, opposing_samples, layout):
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.branch = (nn.Conv2d(2, 2, 1, bias=False) if layout == "nchw"
                           else nn.Linear(2, 2, bias=False))
            self.head = (nn.Conv2d(2, 1, 1, bias=False) if layout == "nchw"
                         else nn.Linear(2, 1, bias=False))
            with torch.no_grad():
                weights = [2., 0.] if mode == "bypass" else [1., -1.]
                self.branch.weight.copy_(torch.diag(torch.tensor(weights)).reshape_as(self.branch.weight))
                self.head.weight.fill_(1)

        def forward(self, x):
            y = self.branch(x)
            return self.head(y if mode == "bypass" else x + y)

    width = WidthActivationImportance()
    depth = DepthActivationImportance(width_scorer=width, multivariable=multivariable)
    if layout == "nc":
        x = torch.tensor([[1., 2.], [-1., -2.]]) if opposing_samples else torch.ones(1, 2)
        # Without spatial/token positions, True and False must agree even
        # when channel contributions and sample contributions have opposite signs.
        expected = 6. if opposing_samples else 2.
    else:
        x = torch.tensor([[[2., 3.], [-1., -1.]]])
        if opposing_samples:
            x = torch.cat((x, -x))
        if layout == "nchw":
            x = x.transpose(1, 2).unsqueeze(2)
        # Per sample: channel totals are +1 and -2, so score 3 (not 1).
        # Elementwise absolute reduction gives 7. Opposing samples add.
        expected = (3. if multivariable else 7.) * x.shape[0]
    pruner = dp.DepthPruner(Model(), torch.ones_like(x[:1]), excluded={"head"},
                            width_importance=width, depth_importance=depth,
                            residual_groups=mode == "residual")
    pruner.calibrate(forward_fn=lambda m: m(x.clone().requires_grad_(True)).sum().backward())
    groups = pruner.get_pruning_groups()
    assert len(groups) == 1
    assert groups[0].importance == pytest.approx(expected)
    if opposing_samples:
        def calibrate_separately(m):
            for sample in x.split(1):
                m(sample.clone().requires_grad_(True)).sum().backward()
        pruner.calibrate(forward_fn=calibrate_separately)
        assert pruner.get_pruning_groups()[0].importance == pytest.approx(expected)


@pytest.mark.parametrize("fail", [False, True])
def test_inlined_width_input_gets_one_consumer_specific_fx_edge(fail):
    class Mix(nn.Module):
        def forward(self, x):
            return 2*x + 3*x
    class Fanout(nn.Module):
        def __init__(self):
            super().__init__()
            self.mix = Mix()
        def forward(self, x):
            return self.mix(x) - 5*x

    original = Fanout()
    gm = symbolic_trace(original)
    pruner = SimpleNamespace(_fx_graph=gm, module_to_name={original.mix: "mix"},
                             group_builder=FxGroupBuilder(gm, gm, set(), set(), set()))
    site = plan_module_activation_site(pruner, original.mix, "input")
    output_site = plan_module_activation_site(pruner, original.mix, "output")
    assert len(site.consumers) == 2
    assert output_site.node_name is not None and output_site.consumers == ()
    code = gm.code
    terms, handles = [], []
    def observe(edge):
        snapshot = edge.detach().clone()
        handles.append(edge.register_hook(lambda g: terms.append(float((snapshot*g).abs().sum()))))
    # Two logical subscriptions at the same physical boundary share one clone.
    alias = ActivationSite(None, "input", site.node_name, site.consumers)
    callbacks = {site: [observe], alias: [observe], output_site: [observe]}
    x = torch.tensor([[2.]], requires_grad=True)
    try:
        with HookSession(gm) as session:
            session.install(callbacks)
            assert sum(n.op == "call_function" and getattr(n.target, "__name__", "") == "input_probe"
                       for n in gm.graph.nodes) == 1
            result = gm(x)
            torch.testing.assert_close(result, original(x))
            result.sum().backward()
            assert terms == [10., 10., 10.]
            torch.testing.assert_close(x.grad, torch.zeros_like(x))
            if fail:
                raise RuntimeError("test failure")
    except RuntimeError as exc:
        assert fail and str(exc) == "test failure"
    finally:
        for handle in handles:
            handle.remove()
    assert gm.code == code
    gm.graph.lint()


def test_width_scores_at_an_fx_value_are_kept_under_its_name():
    """A site that no module stands for keeps its own channel scores, which a cost there reads.

    The reshape that feeds o_proj is the tensor o_proj reads, so both sites
    record the same scores. The SDPA output, another such value, keeps a
    store of its own instead of sharing one with every module-less site.
    """
    width = WidthActivationImportance()
    depth = DepthActivationImportance(width_scorer=width)
    pruner = dp.DepthPruner(HeadAttentionBlock().eval(), (HEAD_INPUT,), width_importance=width,
                            depth_importance=depth, residual_groups=False)
    o_proj = pruner.name_to_module["o_proj"]
    reshape = pruner.group_builder.get_node("o_proj").args[0]
    attention = next(n for n in pruner.model.graph.nodes
                     if getattr(n.target, "__name__", "") == "scaled_dot_product_attention")
    value, other = fx_activation_site(pruner, reshape.name), fx_activation_site(pruner, attention.name)
    consumer = plan_module_activation_site(pruner, o_proj, "input")
    assert value.module is None and other.module is None

    runner = CalibrationRunner(depth)
    runner.prepare_callbacks(ActivationMeasurementPlan(width_sites={value, other, consumer}),
                             accumulate_act=True, bypass=False)
    runner.run_pass(pruner.model, lambda m: m(HEAD_INPUT.detach().requires_grad_(True)).sum().backward())

    result = depth.calibration_result
    assert set(result.value_channel_scores) == {reshape.name, attention.name}
    torch.testing.assert_close(result.value_channel_scores[reshape.name], result.channel_scores_in[id(o_proj)])
    cut = SimpleNamespace(high=32, root_indices=torch.tensor([1, 5, 30]))
    assert activation_cost_at(result, value, cut) == activation_cost_at(result, consumer, cut) > 0
