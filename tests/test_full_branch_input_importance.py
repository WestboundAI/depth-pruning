"""A full branch is scored on one side, which its merge decides.

Where the merge drops the branch or reads it as zero, the score reads the
branch's own input and its gradient, so sibling branches do not count.
Where the merge multiplies by it, the score reads the output, against one.
A branch that meets a plain number is no full branch: the prune bypasses it.
"""

import operator
from dataclasses import replace

import pytest
import torch
from torch import nn

import depth_pruning as dp
from depth_pruning.pruning.calibration import CalibrationRunner
from depth_pruning.pruning.importance import DepthActivationImportance, WidthActivationImportance
from depth_pruning.pruning.regime import PruneRegime
from depth_pruning.pruning.roots import detect_regime
from tests.helpers.pruners import BUILDERS


class Fanout(nn.Module):
    """A branch that is concatenated with a sibling of far larger gradients."""

    def __init__(self, layout="nc"):
        super().__init__()
        layer = {"nc": nn.Linear, "bsc": nn.Linear, "ncl": nn.Conv1d,
                 "nchw": nn.Conv2d}[layout]
        args = () if layer is nn.Linear else (1,)
        self.channel_axis = -1 if layer is nn.Linear else 1
        self.root = layer(3, 2, *args)
        self.sibling = layer(3, 1, *args, bias=False)
        self.head = layer(3, 1, *args, bias=False)
        with torch.no_grad():
            self.root.weight.copy_(torch.tensor([[2., -1., 0.], [0., 1., -3.]])
                                   .reshape_as(self.root.weight))
            self.root.bias.copy_(torch.tensor([5., 7.]))
            self.sibling.weight.fill_(100.)
            self.head.weight.fill_(1.)

    def forward(self, x):
        return self.head(torch.cat((self.root(x), self.sibling(x)), dim=self.channel_axis))


class Gated(nn.Module):
    """A branch that multiplies its sibling, as ``up_proj`` does in a gated MLP."""

    def __init__(self):
        super().__init__()
        self.root = nn.Linear(2, 2)
        self.sibling = nn.Linear(2, 2, bias=False)
        self.head = nn.Linear(2, 1, bias=False)
        with torch.no_grad():
            self.root.weight.copy_(torch.diag(torch.tensor([2., 3.])))
            self.root.bias.fill_(5.)
            self.sibling.weight.copy_(torch.eye(2))
            self.head.weight.fill_(1.)

    def forward(self, x):
        return self.head(self.root(x) * self.sibling(x))


def make_pruner(layout="nc", *, multivariable=False):
    # The depth setting must control depth reduction independently of width.
    width = WidthActivationImportance(multivariable=not multivariable)
    depth = DepthActivationImportance(width_scorer=width, multivariable=multivariable)
    shape = {"nc": (1, 3), "bsc": (1, 2, 3), "ncl": (1, 3, 2),
             "nchw": (1, 3, 1, 2)}[layout]
    pruner = dp.DepthPruner(
        Fanout(layout), torch.ones(shape), width_importance=width, depth_importance=depth,
        excluded={"sibling", "head"}, residual_groups=False,
    )
    return pruner, width, depth


@pytest.mark.parametrize("multivariable", [False, True])
def test_a_concatenated_branch_is_scored_at_its_input_without_its_siblings(multivariable):
    pruner, width, depth = make_pruner(multivariable=multivariable)
    hooks = []
    x = torch.ones(1, 3, requires_grad=True)
    code = pruner.model.code

    def calibrate(model):
        hooks.append((len(model.root._forward_pre_hooks), len(model.root._forward_hooks)))
        torch.testing.assert_close(model(x).sum(), torch.tensor(311.))
        model(x).sum().backward()

    pruner.calibrate(forward_fn=calibrate)
    assert hooks == [(1, 0)]
    groups = pruner.get_pruning_groups()
    assert len(groups) == 1
    assert detect_regime(groups[0].group) is PruneRegime.FULL_BRANCH
    assert depth.scores["root"] == pytest.approx(5.)
    assert groups[0].importance == pytest.approx(5.)
    # The unisolated producer gradient would include 100 from the sibling.
    torch.testing.assert_close(x.grad, torch.tensor([[102., 100., 97.]]))
    assert depth.measurement_plan.width_sites == set()
    assert width.scores == width.scores_in == {}
    assert depth.calibration_result.width_plans == {}
    assert pruner.model.code == code
    assert all(not m._forward_pre_hooks and not m._forward_hooks for m in pruner.model.modules())


@pytest.mark.parametrize("layout", ["bsc", "ncl", "nchw"])
@pytest.mark.parametrize("multivariable", [False, True])
def test_input_score_only_cancels_spatial_positions(layout, multivariable):
    pruner, _, depth = make_pruner(layout, multivariable=multivariable)
    # Per-input-channel gradients are [2,0,-3]. Within one sample the
    # spatial sums are [1,2,3], giving 2+0+9=11; elementwise gives 6+0+15=21.
    x = torch.tensor([[[2., 3., 4.], [-1., -1., -1.]]])
    x = torch.cat((x, -x))  # Opposite samples must add, not cancel.
    if layout != "bsc":
        x = x.transpose(1, 2)
    if layout == "nchw":
        x = x.unsqueeze(2)
    expected = 22. if multivariable else 42.
    pruner.calibrate(forward_fn=lambda m: m(x.clone().requires_grad_(True)).sum().backward())
    assert pruner.get_pruning_groups()[0].importance == pytest.approx(expected)

    def separate_samples(model):
        # Two forwards before backward exercise invocation-specific snapshots.
        outputs = [model(sample.clone().requires_grad_(True)) for sample in x.split(1)]
        sum(output.sum() for output in outputs).backward()

    pruner.calibrate(forward_fn=separate_samples)
    assert pruner.get_pruning_groups()[0].importance == pytest.approx(expected)
    assert depth.calibration_result.observation_counts == {"root": 2}


def test_input_depth_and_width_share_one_physical_probe():
    pruner, width, depth = make_pruner()
    runner = CalibrationRunner(depth)
    measurements = runner.prepare_sites()
    measurements.width_sites.add(measurements.depth["root"].x)
    runner.compute_bypass_plans()
    runner.prepare_callbacks(measurements)

    def calibrate(model):
        assert len(model.root._forward_pre_hooks) == 1
        assert not model.root._forward_hooks
        model(torch.ones(1, 3, requires_grad=True)).sum().backward()

    runner.run_pass(pruner.model, calibrate)
    assert depth.scores["root"] == pytest.approx(5.)
    torch.testing.assert_close(width.scores_in[id(pruner.model.root)], torch.tensor([2., 0., 3.]))


def test_output_only_and_bypass_share_an_input_used_only_by_the_bypass():
    from depth_pruning.pruning.calibration.planning import ActivationSite

    pruner, _, depth = make_pruner()
    runner = CalibrationRunner(depth)
    measurements = runner.prepare_sites()
    # As if a product consumed the branch: then its score reads the output alone.
    full = measurements.depth["root"] = replace(measurements.depth["root"], merge_target=operator.mul)
    measurements.depth["bypass"] = replace(full, key="bypass", full_branch=False,
                                            y=ActivationSite(pruner.model.head, "input"))
    runner.compute_bypass_plans()
    runner.prepare_callbacks(measurements)
    assert len(runner.callbacks[full.x]) == 1
    runner.run_pass(pruner.model, lambda m: m(torch.ones(1, 3, requires_grad=True)).sum().backward())
    assert depth.scores == pytest.approx({"root": 9., "bypass": 308.})


@pytest.mark.parametrize("multivariable,expected", [(False, 16.), (True, 10.)])
def test_a_multiplied_branch_is_scored_at_its_output_against_one(multivariable, expected):
    # At the two positions (y - 1) * grad is [6, 7] and [-2, -1]: 16 in absolute values, 4 + 6 summed by channel.
    x = torch.tensor([[[1., 1.], [-1., -1.]]])
    depth = DepthActivationImportance(multivariable=multivariable)
    pruner = dp.DepthPruner(Gated(), x, depth_importance=depth, excluded={"sibling", "head"}, residual_groups=False)
    hooks = []

    def calibrate(model):
        hooks.append((len(model.root._forward_pre_hooks), len(model.root._forward_hooks)))
        model(x.clone().requires_grad_(True)).sum().backward()

    pruner.calibrate(forward_fn=calibrate)
    assert hooks == [(0, 1)]
    [ranked] = pruner.get_pruning_groups()
    assert detect_regime(ranked.group) is PruneRegime.FULL_BRANCH
    assert ranked.importance == pytest.approx(expected)

    # The output is linear in the branch, so the signed terms add up to what the prune changes.
    before = pruner.model(x).sum().item()
    pruner.step()
    assert before - pruner.model(x).sum().item() == pytest.approx(10.)


class Merged(nn.Module):
    """``merge(self, s)`` combines the stem's features ``s`` with the branch ``root(s)``."""

    def __init__(self, merge, out=8):
        super().__init__()
        self.merge = merge
        self.stem = nn.Conv2d(3, 8, 3, padding=1)
        self.root = nn.Conv2d(8, out, 3, padding=1)
        self.sibling = nn.Conv2d(8, 8, 3, padding=1)
        self.head = nn.Conv2d(8, 4, 1)
        self.wide_head = nn.Conv2d(8 + out, 4, 1)

    def forward(self, x):
        return self.merge(self, torch.relu(self.stem(x)))


def _merged_pruner(builder, merge, out=8):
    torch.manual_seed(0)
    model, x = Merged(merge, out).eval(), torch.randn(4, 3, 6, 6)
    width = WidthActivationImportance()
    depth = DepthActivationImportance(width_scorer=width)
    pruner = dp.DepthPruner(
        model, x, graph_builder_cls=builder, depth_importance=depth, width_importance=width,
        excluded={"stem", "sibling", "head", "wide_head"}, residual_groups=False,
    )
    pruner.calibrate(lambda m: m(x.clone().requires_grad_()).square().sum().backward())
    [ranked] = pruner.get_pruning_groups()
    return pruner, ranked, x


def _boundary(pruner, x):
    """The branch's input, its output, and the loss gradient at the output."""
    seen = {}
    root = pruner.model.get_submodule("root")
    hook = root.register_forward_hook(lambda m, args, out: seen.update(x=args[0], y=out) or out.retain_grad())
    pruner.model(x).square().sum().backward()
    hook.remove()
    return seen["x"].detach(), seen["y"].detach(), seen["y"].grad


@BUILDERS
@pytest.mark.parametrize("merge", [
    pytest.param(lambda m, s: m.head(s + 0.2 * m.root(s)), id="scaled residual"),
    pytest.param(lambda m, s: m.wide_head(torch.cat([m.sibling(s), 0.2 * m.root(s)], 1)), id="scaled, concatenated"),
    pytest.param(lambda m, s: m.wide_head(torch.cat([m.sibling(s), m.root(s) + 1], 1)), id="shifted, concatenated"),
])
def test_a_branch_that_meets_a_plain_number_is_scored_as_the_bypass_the_prune_makes(builder, merge):
    pruner, ranked, x = _merged_pruner(builder, merge)
    read, y, grad = _boundary(pruner, x)
    torch.manual_seed(0)
    bypassed = Merged(merge).eval()
    bypassed.root = nn.Identity()

    assert detect_regime(ranked.group) is PruneRegime.WIDTH_PARTIAL
    assert ranked.importance == pytest.approx(float(((y - read) * grad).abs().sum()), rel=1e-5)
    pruner.step()
    torch.testing.assert_close(pruner.model(x), bypassed(x))


class Filled(nn.Module):
    """What a product (1) or a sum (0) reads in the place of a branch that is gone."""

    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, x):
        return torch.full_like(x, self.value)


@BUILDERS
@pytest.mark.parametrize("merge, value", [
    pytest.param(lambda m, s: m.head(m.root(s) * s.mean((2, 3), keepdim=True)), 1., id="scaled per channel"),
    pytest.param(lambda m, s: m.head(m.root(s) + s.mean(1, keepdim=True)), 0., id="shifted per position"),
])
def test_a_branch_beside_a_smaller_operand_is_a_full_branch(builder, merge, value):
    """A product scores its output against 1, a sum its input."""
    pruner, ranked, x = _merged_pruner(builder, merge)
    read, y, grad = _boundary(pruner, x)
    read.requires_grad_()
    pruner.model.get_submodule("root")(read).backward(grad)
    expected = (y - 1) * grad if value else read * read.grad
    torch.manual_seed(0)
    without = Merged(merge).eval()
    without.root = Filled(value)

    assert detect_regime(ranked.group) is PruneRegime.FULL_BRANCH
    assert ranked.importance == pytest.approx(float(expected.abs().sum()), rel=1e-5)
    pruner.step()
    torch.testing.assert_close(pruner.model(x), without(x))


@BUILDERS
def test_a_scaled_branch_that_widens_gives_its_extra_channels_back(builder):
    """``root`` maps 8 channels to 16: its bypass feeds 8, so the concatenation's reader loses 8 inputs."""
    pruner, ranked, x = _merged_pruner(
        builder, lambda m, s: m.wide_head(torch.cat([m.sibling(s), 0.2 * m.root(s)], 1)), out=16)

    assert detect_regime(ranked.group) is PruneRegime.WIDTH_PARTIAL and ranked.group.decision.edits
    pruner.step()
    assert pruner.model.get_submodule("wide_head").in_channels == 16
    assert pruner.model(x).shape == (4, 4, 6, 6)


@pytest.mark.parametrize("merge", [
    pytest.param(lambda m, s, b: s * b + b, id="product first"),
    pytest.param(lambda m, s, b: b + s * b, id="sum first"),
    pytest.param(lambda m, s, b: (b + s) * b, id="sum inside the product"),
])
def test_a_branch_that_a_product_and_a_sum_read_is_scored_at_its_input(merge):
    """A product would read the removed branch as one, the sum as zero: the order of the two must not decide."""
    pruner, ranked, x = _merged_pruner(dp.GraphBuilder, lambda m, s: m.head(merge(m, s, m.root(s))))
    root = pruner.model.get_submodule("root")
    read, _, grad = _boundary(pruner, x)
    read.requires_grad_()
    root(read).backward(grad)

    assert detect_regime(ranked.group) is PruneRegime.FULL_BRANCH
    assert ranked.importance == pytest.approx(float((read * read.grad).abs().sum()), rel=1e-5)


@pytest.mark.parametrize("failure", ["forward", "backward"])
def test_input_probe_cleanup_on_failure(failure):
    pruner, _, depth = make_pruner()
    pruner.calibrate(lambda m: m(torch.ones(1, 3, requires_grad=True)).sum().backward())
    [old] = pruner.get_pruning_groups()
    model = pruner.model
    parameters = list(model.parameters())
    for p in parameters:
        p.grad = torch.ones_like(p)
    old_grads = [p.grad for p in parameters]
    old_training = [m.training for m in model.modules()]
    code = model.code

    def fail(grad=None):
        raise RuntimeError("calibration failed")

    def calibrate(m):
        x = torch.ones(1, 3, requires_grad=True)
        x.register_hook(fail)
        out = m(x)
        if failure == "forward":
            fail()
        out.sum().backward()

    with pytest.raises(RuntimeError, match="calibration failed"):
        pruner.calibrate(forward_fn=calibrate)
    assert not depth.calibration_result.complete
    assert not depth.scores and not depth.calibration_result.observation_counts
    assert not pruner._addition_state.width_plans
    with pytest.raises(RuntimeError, match="Stale calibration"):
        pruner.step(groups=[old])
    assert model.code == code
    assert all(p.requires_grad and p.grad is grad for p, grad in zip(parameters, old_grads))
    assert [m.training for m in model.modules()] == old_training
    assert all(not m._forward_pre_hooks and not m._forward_hooks for m in model.modules())


def test_input_mode_without_gradients_does_not_report_zero():
    pruner, _, depth = make_pruner()
    pruner.calibrate(forward_fn=lambda m: m(torch.ones(1, 3)))
    assert depth.scores == {}
    with pytest.raises(ValueError, match="reads activation gradients, and some are missing"):
        pruner.get_pruning_groups()
