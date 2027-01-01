"""The aligned channel choice: a width edit keeps the set of channels that costs least as a whole.

A removed layer, or an addition that goes with all its branches, maps a
wide tensor X to a narrower Y, and the kept channels of X then stand in
Y's places, in order. The kernels are ``numerics.pair_taylor`` (what each
channel costs in each place) and ``selection.aligned_keep`` (the cheapest
order-preserving set). Calibration measures the costs in its width pass,
and ``WidthActivationImportance`` chooses with them wherever the planner
of a transform root or an addition offers the choice. Everywhere else the
lowest-scoring channels go.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pytest
import torch
import torch_pruning as tp
from torch import nn

import depth_pruning as dp
from depth_pruning.graph.addition.spec import Replacement
from depth_pruning.pruning.calibration import runner
from depth_pruning.pruning.importance import numerics
from depth_pruning.pruning.width import selection
from depth_pruning.pruning.width.plans import TransformWidthPlanType
from tests.helpers.models import AdditionChain


def _total(cost, skip, keep) -> float:
    kept = set(keep)
    return sum(cost[i, j] for j, i in enumerate(keep)) + sum(skip[i] for i in range(len(skip)) if i not in kept)


def test_aligned_keep_is_the_brute_force_minimum():
    rng = np.random.default_rng(0)
    for _ in range(300):
        n = int(rng.integers(2, 9))
        k = int(rng.integers(0, n + 1))
        cost, skip = rng.random((n, k)), rng.random(n)
        keep = selection.aligned_keep(cost, skip)
        assert len(keep) == k and keep == sorted(set(keep)) and all(0 <= i < n for i in keep)
        best = min(_total(cost, skip, chosen) for chosen in combinations(range(n), k))
        assert _total(cost, skip, keep) == pytest.approx(best, abs=1e-9)


def test_aligned_keep_weighs_the_place_against_the_loss_elsewhere():
    # Channel 0 fits the one place best, but dropping channel 1 costs more elsewhere than the worse fit.
    cost = torch.tensor([[0.0], [1.0], [5.0]])
    assert selection.aligned_keep(cost, torch.zeros(3)) == [0]
    assert selection.aligned_keep(cost, torch.tensor([0.0, 3.0, 0.0])) == [1]
    # Equal totals keep the later channel.
    assert selection.aligned_keep(torch.zeros(3, 1), torch.zeros(3)) == [2]


@pytest.mark.parametrize("cost, skip", [
    (np.zeros((2, 3)), np.zeros(2)),                    # more places than channels
    (np.zeros((3, 2)), np.zeros(2)),                    # one skip loss per channel
    (np.array([[np.nan], [0.0]]), np.zeros(2)),
    (np.zeros((2, 1)), np.array([0.0, np.inf])),
])
def test_aligned_keep_refuses_costs_it_cannot_minimise(cost, skip):
    with pytest.raises(ValueError):
        selection.aligned_keep(cost, skip)


def _feature_maps(cx, cy):
    return torch.randn(3, cx, 4, 5), torch.randn(3, cy, 4, 5), torch.randn(3, cy, 4, 5)


def _tokens(cx, cy):
    return torch.randn(3, 6, cx), torch.randn(3, 6, cy), torch.randn(3, 6, cy)


def _rows(cx, cy):
    return torch.randn(7, cx), torch.randn(7, cy), torch.randn(7, cy)


def _vector(cx, cy):
    return torch.randn(cx), torch.randn(cy), torch.randn(cy)


LAYOUTS = {"feature maps": (_feature_maps, 1), "tokens": (_tokens, 2), "rows": (_rows, 1), "vector": (_vector, 0)}


@pytest.mark.parametrize("layout", LAYOUTS)
def test_pair_taylor_is_the_signed_cost_of_each_channel_in_each_place(layout):
    make, axis = LAYOUTS[layout]
    torch.manual_seed(0)
    x, y, grad = make(5, 2)
    cost = numerics.pair_taylor(x, y, grad)
    assert cost.shape == (5, 2)
    for i in range(5):
        for j in range(2):
            terms = (y.select(axis, j) - x.select(axis, i)) * grad.select(axis, j)
            # Positions cancel inside a sample; samples do not cancel one another.
            per_sample = terms.reshape(1, -1) if axis == 0 else terms.reshape(terms.shape[0], -1)
            assert float(cost[i, j]) == pytest.approx(float(per_sample.sum(1).abs().sum()), rel=1e-4, abs=1e-5)


@pytest.mark.parametrize("layout", LAYOUTS)
def test_the_pair_costs_of_a_kept_set_sum_to_the_signed_bypass_term(layout):
    make, axis = LAYOUTS[layout]
    rng = np.random.default_rng(1)
    torch.manual_seed(1)
    for _ in range(20):
        wide = int(rng.integers(2, 9))
        narrow = int(rng.integers(1, wide))
        keep = sorted(rng.choice(wide, narrow, replace=False).tolist())
        remove = torch.tensor(sorted(set(range(wide)) - set(keep)))
        # A narrowing layer: kept channels of the wide X stand in Y's places.
        x, y, grad = make(wide, narrow)
        cost = numerics.pair_taylor(x, y, grad)
        bypass = numerics.bypass_taylor(x, y, grad, full_branch=False, remove_indices=remove,
                                        low=narrow, high=wide, multivariable=True)
        assert float(sum(cost[i, j] for j, i in enumerate(keep))) == pytest.approx(bypass, rel=1e-4, abs=1e-5)
        # A widening layer: the channels of the narrow X fill the kept places of Y.
        x, y, grad = make(narrow, wide)
        cost = numerics.pair_taylor(x, y, grad)
        bypass = numerics.bypass_taylor(x, y, grad, full_branch=False, remove_indices=remove,
                                        low=narrow, high=wide, multivariable=True)
        assert float(sum(cost[j, i] for j, i in enumerate(keep))) == pytest.approx(bypass, rel=1e-4, abs=1e-5)


def test_pair_taylor_sums_a_large_batch_in_parts(monkeypatch):
    torch.manual_seed(0)
    x, y, grad = _feature_maps(6, 3)
    whole = numerics.pair_taylor(x, y, grad)
    monkeypatch.setattr(numerics, "_PAIR_BLOCK", 6 * 3)     # one sample per part
    assert torch.allclose(numerics.pair_taylor(x, y, grad), whole, rtol=1e-5, atol=1e-6)


def test_pair_taylor_refuses_layouts_that_differ_outside_the_channels():
    y = grad = torch.randn(2, 3, 4, 4)
    assert numerics.pair_taylor(torch.randn(2, 5, 8, 8), y, grad) is None     # another resolution
    assert numerics.pair_taylor(torch.randn(2, 16, 5), y, grad) is None       # another rank
    assert numerics.pair_taylor(torch.randn(2, 5, 4, 4), y, torch.randn(2, 5, 4, 4)) is None


# -- The choice a planner offers ------------------------------------------------------------------------------------

def _choice(side, width, n_to_remove, arm=None, places=None):
    return selection.ChannelChoice(None, None, side, width, n_to_remove, arm, places)


def test_choice_costs_orient_the_pair_costs_for_each_kind_of_choice():
    pairs = torch.arange(12.0 * 6).reshape(12, 6)     # X has 12 channels, Y has 6
    # A narrowing root keeps channels of X for the places of Y.
    assert torch.equal(selection.choice_costs(pairs, _choice("in", 12, 6)), pairs.double())
    # A widening root keeps places of Y for the channels of X.
    assert torch.equal(selection.choice_costs(pairs.T, _choice("out", 12, 6)), pairs.double())
    # An arm of 4 channels that the concatenation repeats twice, keeping 2: both of its blocks count.
    blocks = pairs[0:4, 0:2] + pairs[4:8, 2:4]
    assert torch.equal(selection.choice_costs(pairs, _choice("in", 4, 2, (0, 0, 2))), blocks.double())
    # The arm after it starts where that one ends, on both sides.
    assert torch.equal(selection.choice_costs(pairs, _choice("in", 4, 2, (8, 4, 1))), pairs[8:12, 4:6].double())
    # The root's output loses channel 1 as well: the places after it move up by one.
    blocks = pairs[0:4, [0, 2]] + pairs[4:8, [3, 4]]
    assert torch.equal(selection.choice_costs(pairs, _choice("in", 4, 2, (0, 0, 2), (0, 2, 3, 4, 5))), blocks.double())


@pytest.mark.parametrize("pairs, choice", [
    (torch.zeros(12, 6), _choice("in", 12, 5)),               # the costs are those of another width
    (torch.zeros(12, 6), _choice("out", 12, 6)),              # or of the other side
    (torch.zeros(12, 6), _choice("in", 4, 2, (10, 4, 1))),    # an arm that runs past the costs
    (torch.zeros(12, 6), _choice("in", 4, 2, (0, 0, 0))),     # an arm that never reaches the concatenation
    (torch.full((12, 6), float("nan")), _choice("in", 12, 6)),
    (torch.zeros(12), _choice("in", 12, 6)),
])
def test_choice_costs_are_missing_when_they_do_not_fit_the_choice(pairs, choice):
    assert selection.choice_costs(pairs, choice) is None


class _Chooses(selection.ChannelChooser):
    def __init__(self, removed):
        self.removed = removed

    def choose_removed(self, choice):
        return self.removed


def test_a_planner_takes_a_scorers_choice_only_when_it_is_a_set_of_the_right_size():
    choice = _choice("in", 8, 3)
    assert selection.chosen_removed(_Chooses([6, 0, 2]), choice) == [0, 2, 6]
    assert selection.chosen_removed(_Chooses(torch.tensor([7, 1, 4])), choice) == [1, 4, 7]
    assert selection.chosen_removed(_Chooses(None), choice) is None                     # left to the scores
    assert selection.chosen_removed(selection.ChannelChooser(), choice) is None         # the default leaves it
    assert selection.chosen_removed(lambda group: torch.zeros(8), choice) is None       # not a chooser
    for wrong in ([0, 1], [0, 1, 1], [0, 1, 8], [-1, 0, 1]):
        with pytest.raises(dp.InvalidWidthPlan, match="chose"):
            selection.chosen_removed(_Chooses(wrong), choice)


# -- A removal that narrows, and one that widens ----------------------------------------------------------------------

LAYOUTS_OF_LAYERS = {
    "feature maps": (lambda a, b: nn.Conv2d(a, b, 3, padding=1), (2, 3, 6, 6), 1),
    "tokens": (nn.Linear, (2, 5, 3), 2),
    "rows": (nn.Linear, (6, 3), 1),
}


class Branches(nn.Module):
    """``f(x) + g(x)``, two branches of two layers: the addition goes with both, and ``x`` takes its place."""

    def __init__(self, layer, before, after):
        super().__init__()
        self.f, self.g = (nn.Sequential(layer(before, 5), nn.Tanh(), layer(5, after)) for _ in range(2))

    def forward(self, x):
        return self.f(x) + self.g(x)


#: What the toys below remove: one layer, or an addition with both its branches.
BODIES = {"layer": lambda layer, before, after: layer(before, after), "addition": Branches}
each_body = pytest.mark.parametrize("body", BODIES)


class Narrowing(nn.Module):
    """Removing ``body`` leaves the stem 4 of its 8 channels; ``side`` reads the stem as well."""

    def __init__(self, layer, body="layer"):
        super().__init__()
        self.stem, self.body, self.side = layer(3, 8), BODIES[body](layer, 8, 4), layer(8, 4)
        self.head, self.tail = layer(4, 2), layer(4, 2)

    def forward(self, x):
        h = self.stem(x)
        return self.head(self.body(h)) + self.tail(self.side(h))

    def by_hand(self, x):
        """``body``'s input and output, the loss gradient at its output, and the gradient at each surviving reader."""
        h = self.stem(x).detach()
        to_body, to_side = h.clone().requires_grad_(), h.clone().requires_grad_()
        y = self.body(to_body)
        y.retain_grad()
        _loss(self.head(y) + self.tail(self.side(to_side))).backward()
        return h, y.detach(), y.grad, [to_side.grad]


class Widening(nn.Module):
    """Removing ``body`` leaves ``head`` and ``side`` 4 of their 8 input channels."""

    def __init__(self, layer, body="layer"):
        super().__init__()
        self.stem, self.body = layer(3, 4), BODIES[body](layer, 4, 8)
        self.head, self.side = layer(8, 2), layer(8, 2)

    def forward(self, x):
        y = self.body(self.stem(x))
        return self.head(y) + self.side(y)

    def by_hand(self, x):
        h = self.stem(x).detach()
        y = self.body(h).detach()
        to_head, to_side = y.clone().requires_grad_(), y.clone().requires_grad_()
        _loss(self.head(to_head) + self.side(to_side)).backward()
        return h, y, to_head.grad + to_side.grad, [to_head.grad, to_side.grad]


def _loss(output):
    return output.square().sum()


def _calibrated(model, x, *, multivariable=False, width=None, depth=None, **kwargs):
    """A pruner that can remove ``body`` (or ``root``), calibrated on *x* once.

    Where that is a layer, it is the only group. An addition may not narrow
    an excluded layer, so nothing is excluded around one.
    """
    width = dp.WidthActivationImportance(multivariable=multivariable) if width is None else width
    if depth is None:
        depth = dp.DepthActivationImportance(width_scorer=width, multivariable=multivariable)
    addition = isinstance(getattr(model, "body", None), Branches)
    around = {name for name, _ in model.named_children() if name not in ("body", "root")}
    pruner = dp.DepthPruner(model, x, excluded=set() if addition else around, residual_groups=addition,
                            depth_importance=depth, width_importance=width, **kwargs)

    def forward_fn(traced):
        _loss(traced(x.clone().requires_grad_())).backward()

    if isinstance(depth, dp.DepthActivationImportance):
        pruner.calibrate(forward_fn)
    else:
        pruner.calibrate_width(forward_fn)
    return pruner, width, depth


def _rows(tensor, axis):
    """*tensor* as ``[samples, channels, positions]``."""
    return tensor.movedim(axis, 1).reshape(tensor.shape[0], tensor.shape[axis], -1)


def _pairs_by_hand(x, y, grad, axis):
    """``c[i, j] = Σ_samples |Σ_positions (y_j − x_i) · grad_j|``, one pair at a time."""
    xs, ys, gs = _rows(x, axis), _rows(y, axis), _rows(grad, axis)
    return torch.tensor([[float(((ys[:, j] - xs[:, i]) * gs[:, j]).sum(1).abs().sum()) for j in range(ys.shape[1])]
                         for i in range(xs.shape[1])], dtype=torch.float64)


def _signed(activation, grad, axis):
    """``Σ_samples |Σ_positions a_c · grad_c|`` per channel: the loss of dropping the channel at one reader."""
    return (_rows(activation, axis) * _rows(grad, axis)).sum(2).abs().sum(0).double()


def _cheapest(cost, skip):
    """The cheapest order-preserving kept set by brute force, and its total."""
    n, k = cost.shape
    keep = min(combinations(range(n), k), key=lambda chosen: _total(cost, skip, chosen))
    return list(keep), float(_total(cost, skip, keep))


def _kept(plan):
    """The channels of the 8 on the wider side that *plan* keeps."""
    removed = set(plan.root_indices.tolist())
    return [index for index in range(8) if index not in removed]


def _removes_body(group):
    return all(name.split(".")[0] in ("body", "root") for name in group.root_spec.member_names)


def _ranked(pruner):
    """The removal of ``body`` (or ``root``) in a new ranking."""
    (item,) = [item for item in pruner.get_pruning_groups() if _removes_body(item.group)]
    return item


def _discovered(pruner):
    """The removal of ``body`` (or ``root``), not ranked."""
    (group,) = [group for group in dp.discover_pruning_groups(pruner) if _removes_body(group)]
    return group


def _lowest(width, root_spec):
    """The four channels with the lowest scores of their own."""
    (cascade,) = root_spec.width_measurement_groups()
    return sorted(selection.lowest_k(width(cascade), 4))


@pytest.mark.parametrize("multivariable", [False, True], ids=["abs", "signed"])
@pytest.mark.parametrize("layout", LAYOUTS_OF_LAYERS)
@pytest.mark.parametrize("toy", [Narrowing, Widening])
@each_body
def test_a_removal_keeps_the_cheapest_set_and_is_scored_at_it(body, toy, layout, multivariable):
    layer, shape, axis = LAYOUTS_OF_LAYERS[layout]
    torch.manual_seed(0)
    model, x = toy(layer, body).eval(), torch.randn(shape)
    pruner, width, depth = _calibrated(model, x, multivariable=multivariable)
    h, y, grad, at_readers = model.by_hand(x)
    wide = h if toy is Narrowing else y
    pairs = _pairs_by_hand(h, y, grad, axis)
    cost = pairs if toy is Narrowing else pairs.T      # a widening layer keeps places of its output
    skip = sum(_signed(wide, at_reader, axis) for at_reader in at_readers)
    keep, total = _cheapest(cost, skip)

    ranked = _ranked(pruner)
    rs = ranked.group.root_spec
    assert rs.kind == ("transform" if body == "layer" else "addition") and rs.width_bounds() == (4, 8)
    assert torch.allclose(width.pair_costs[rs.measurement_key].double(), pairs, rtol=1e-4, atol=1e-6)
    plan = depth.calibration_result.width_plans[rs.measurement_key]
    # The kept set is the cheapest one under the signed costs, whichever kernel ranks the group.
    assert _kept(plan) == keep
    lowest = _lowest(width, rs)
    assert lowest != plan.root_indices.tolist()          # and it is not the four lowest scores here

    # The group's score is the score of the chosen channels: the bypass with them, plus what the
    # dropped ones cost at the readers that survive.
    removed = plan.root_indices
    bypass = numerics.bypass_taylor(h, y, grad, full_branch=False, remove_indices=removed, low=4, high=8,
                                    multivariable=multivariable)
    dropped = sum(float(numerics.channel_taylor(wide, at_reader, axis, multivariable=multivariable)[removed].sum())
                  for at_reader in at_readers)
    assert ranked.importance == pytest.approx(bypass + dropped, rel=1e-4)
    if multivariable:
        assert ranked.importance == pytest.approx(total, rel=1e-4)   # the signed score is the minimum itself
    # No other set of four scores lower under the signed kernel, the four lowest scores included.
    others = float(_total(cost, skip, [index for index in range(8) if index not in lowest]))
    assert total < others


@each_body
def test_a_trial_and_a_prune_replay_the_chosen_channels(body):
    layer, shape, _ = LAYOUTS_OF_LAYERS["feature maps"]
    torch.manual_seed(0)
    model, x = Narrowing(layer, body).eval(), torch.randn(shape)
    pruner, width, depth = _calibrated(model, x)
    ranked = _ranked(pruner)
    group = ranked.group
    keep = _kept(depth.calibration_result.width_plans[group.root_spec.measurement_key])
    stem, side = model.stem.weight.detach().clone(), model.side.weight.detach().clone()
    removed_layers = {name for name in pruner.name_to_module if name == "body" or name.startswith(("body.f.", "body.g."))}

    [edit] = group.decision.edits
    assert body != "layer" or (edit.seed.module, edit.seed.direction) == ("body", "in")
    assert sorted(set(range(8)) - set(edit.seed.indices)) == keep       # the decision holds the choice

    def narrowed(edited):
        return edited.get_submodule("stem").weight.detach().clone(), edited.get_submodule("side").weight.detach().clone()

    tried = group.trial(narrowed)
    assert torch.equal(tried[0], stem[keep]) and torch.equal(tried[1], side[:, keep])
    assert torch.equal(pruner.name_to_module["stem"].weight, stem)      # the trial was undone
    assert removed_layers <= set(pruner.name_to_module)

    width.pair_costs.clear()                 # a prune replays the decision; it never chooses again
    group.prune()
    assert not any(isinstance(module, nn.Conv2d) for name, module in pruner.name_to_module.items()
                   if name in removed_layers)
    assert torch.equal(pruner.name_to_module["stem"].weight, stem[keep])
    assert torch.equal(pruner.name_to_module["side"].weight, side[:, keep])
    assert pruner.model(x).shape == model(x).shape


@each_body
def test_a_width_only_calibration_measures_the_same_costs_and_makes_the_same_choice(body):
    layer, shape, _ = LAYOUTS_OF_LAYERS["feature maps"]
    torch.manual_seed(0)
    model, x = Narrowing(layer, body).eval(), torch.randn(shape)
    pruner, measured, depth = _calibrated(model, x)
    key = _discovered(pruner).root_spec.measurement_key
    keep = _kept(depth.calibration_result.width_plans[key])

    magnitude = dp.AggregateDepthImportance(
        scorer=tp.importance.GroupMagnitudeImportance(group_reduction="sum", normalizer=None))
    pruner, width, _ = _calibrated(model, x, depth=magnitude)
    assert key in width.pair_costs and width.pair_costs.keys() == measured.pair_costs.keys()
    assert all(torch.equal(width.pair_costs[name], costs) for name, costs in measured.pair_costs.items())
    assert all(torch.equal(width.signed_scores_in[key], measured.signed_scores_in[key]) for key in measured.signed_scores_in)
    group = _discovered(pruner)
    assert _kept(group.width_plan()) == keep
    # A failed pass leaves no costs behind.
    with pytest.raises(RuntimeError, match="stop"):
        pruner.calibrate_width(lambda traced: (_ for _ in ()).throw(RuntimeError("stop")))
    assert not width.pair_costs and not width.signed_scores and not width.signed_scores_in


# -- Where the lowest-scoring channels still go -------------------------------------------------------------------------

def _forget_pair_costs(width, key):
    width.pair_costs.clear()


def _forget_skip_losses(width, key):
    width.signed_scores.clear()
    width.signed_scores_in.clear()


def _costs_of_another_width(width, key):
    width.pair_costs[key] = torch.zeros(8, 3)


@pytest.mark.parametrize("forget", [_forget_pair_costs, _forget_skip_losses, _costs_of_another_width])
@each_body
def test_the_lowest_scores_go_where_a_cost_is_missing(body, forget):
    layer, shape, _ = LAYOUTS_OF_LAYERS["feature maps"]
    torch.manual_seed(0)
    model, x = Narrowing(layer, body).eval(), torch.randn(shape)
    pruner, width, depth = _calibrated(model, x)
    group = _discovered(pruner)
    key = group.root_spec.measurement_key
    aligned = depth.calibration_result.width_plans[key].root_indices.tolist()
    forget(width, key)
    plan = group.root_spec.plan_width(width, refresh=True)
    assert plan.root_indices.tolist() != aligned
    assert sorted(plan.root_indices.tolist()) == _lowest(width, group.root_spec)


@each_body
def test_a_boundary_above_the_size_limit_is_not_measured(body, monkeypatch):
    layer, shape, _ = LAYOUTS_OF_LAYERS["feature maps"]
    torch.manual_seed(0)
    model, x = Narrowing(layer, body).eval(), torch.randn(shape)
    monkeypatch.setattr(selection, "MAX_PAIR_COSTS", 8 * 4)      # the boundary's 32 costs just fit
    pruner, width, _ = _calibrated(model, x)
    key = _discovered(pruner).root_spec.measurement_key
    assert key in width.pair_costs

    monkeypatch.setattr(selection, "MAX_PAIR_COSTS", 8 * 4 - 1)
    pruner, width, depth = _calibrated(model, x)
    assert key not in width.pair_costs
    ranked = _ranked(pruner)
    assert ranked.importance < float("inf")
    plan = depth.calibration_result.width_plans[key]
    assert sorted(plan.root_indices.tolist()) == _lowest(width, ranked.group.root_spec)


def test_pair_costs_add_up_over_batches_until_a_batch_does_not_line_up():
    store = {}
    with runner.HookSession() as session:
        keep_x, observe_y = runner._pair_observers(lambda: session, store, "body")

        def batch(x_shape):
            x, y = torch.randn(x_shape), torch.randn(2, 4, 6, 6, requires_grad=True)
            keep_x(x)
            observe_y(y)
            weights = torch.randn_like(y)
            (y * weights).sum().backward()
            return numerics.pair_taylor(x, y.detach(), weights)

        torch.manual_seed(0)
        first, second = batch((2, 8, 6, 6)), batch((2, 8, 6, 6))
        assert torch.allclose(store["body"], first + second)
        observe_y(torch.randn(2, 4, 6, 6, requires_grad=True))     # an output without its input adds nothing
        assert torch.allclose(store["body"], first + second)
        assert batch((2, 8, 3, 3)) is None      # another resolution: the costs are undefined,
        assert not store                        # so the boundary is left unmeasured
        batch((2, 8, 6, 6))
        assert not store                        # for the rest of the pass


def test_pair_costs_read_what_the_removal_leaves_in_place_of_the_input():
    """An addition whose replacement is a multiple of its input is compared with that multiple."""
    store = {}
    torch.manual_seed(0)
    x, y = torch.randn(2, 8, 6, 6), torch.randn(2, 4, 6, 6, requires_grad=True)
    with runner.HookSession() as session:
        keep_x, observe_y = runner._pair_observers(lambda: session, store, "add", Replacement("x", 2))
        keep_x(x)
        observe_y(y)
        y.square().sum().backward()
    assert torch.allclose(store["add"], numerics.pair_taylor(2 * x, y.detach(), 2 * y.detach()))


@each_body
def test_a_weight_scorer_is_not_asked_to_choose(body):
    layer, shape, _ = LAYOUTS_OF_LAYERS["feature maps"]
    torch.manual_seed(0)
    model, x = Narrowing(layer, body).eval(), torch.randn(shape)
    magnitude = tp.importance.GroupMagnitudeImportance(group_reduction="sum", normalizer=None)
    pruner, _, depth = _calibrated(model, x, width=magnitude,
                                   depth=dp.DepthActivationImportance(width_scorer=magnitude))
    group = _discovered(pruner)
    plan = depth.calibration_result.width_plans[group.root_spec.measurement_key]
    assert sorted(plan.root_indices.tolist()) == _lowest(pruner.width_importance, group.root_spec)


def _watch_choices(monkeypatch):
    """Record every choice a planner offers, and what the scorer answered."""
    offered = []
    ask = selection.chosen_removed

    def watching(scorer, choice):
        answer = ask(scorer, choice)
        offered.append((choice, answer))
        return answer

    monkeypatch.setattr(selection, "chosen_removed", watching)
    return offered


# -- Additions: every channel of the wider side is in one choice ---------------------------------------------------------

def test_every_addition_that_changes_the_width_is_offered_the_choice(monkeypatch):
    torch.manual_seed(0)
    x = torch.randn(4, 6)
    width = dp.WidthActivationImportance()
    depth = dp.DepthActivationImportance(width_scorer=width)
    pruner = dp.DepthPruner(AdditionChain().eval(), x, excluded={"stem", "tail"},
                            depth_importance=depth, width_importance=width)
    offered = _watch_choices(monkeypatch)
    pruner.calibrate(lambda traced: _loss(traced(x.clone().requires_grad_())).backward())
    aligning = {item.group.root_spec.measurement_key: item for item in pruner.get_pruning_groups()
                if item.group.root_spec.kind == "addition" and item.group.decision.edits}
    assert len(aligning) == 2 and all(item.importance < float("inf") for item in aligning.values())
    assert aligning.keys() <= width.pair_costs.keys()
    answers = {choice.root.measurement_key: (choice.side, choice.width, answer) for choice, answer in offered}
    for key, item in aligning.items():
        low, high = item.group.root_spec.width_bounds()
        side, wide, removed = answers[key]
        assert side == ("out" if item.group.root_spec.spec.alignment.expanding else "in")
        assert wide == high and len(removed) == high - low
        assert item.group.decision.addition_plan.removed == tuple(removed)


class JoinedInput(nn.Module):
    """Removing ``body`` leaves ``cat([a, b])`` 4 of its 8 channels; ``extra`` reads ``a`` as well."""

    def __init__(self, a_channels=3):
        super().__init__()
        self.stem = nn.Conv2d(3, 4, 1)
        self.a, self.b = nn.Conv2d(4, a_channels, 1), nn.Conv2d(4, 8 - a_channels, 1)
        self.body = Branches(lambda before, after: nn.Conv2d(before, after, 1), 8, 4)
        self.head, self.extra = nn.Conv2d(4, 2, 1), nn.Conv2d(a_channels, 2, 1)

    def forward(self, x):
        x = self.stem(x)
        a = self.a(x)
        return self.head(self.body(torch.cat([a, self.b(x)], dim=1))) + self.extra(a)

    def by_hand(self, x):
        h = self.stem(x).detach()
        a = self.a(h).detach()
        joined, to_extra = torch.cat([a, self.b(h).detach()], dim=1).requires_grad_(), a.clone().requires_grad_()
        y = self.body(joined)
        y.retain_grad()
        _loss(self.head(y) + self.extra(to_extra)).backward()
        return a, joined.detach(), y.detach(), y.grad, to_extra.grad


@pytest.mark.parametrize("multivariable", [False, True], ids=["abs", "signed"])
def test_an_addition_chooses_across_the_modules_concatenated_into_its_input(multivariable):
    torch.manual_seed(1)
    model, x = JoinedInput().eval(), torch.randn(2, 3, 5, 5)
    pruner, width, depth = _calibrated(model, x, multivariable=multivariable)
    a, joined, y, grad, at_extra = model.by_hand(x)
    # Only ``extra`` still reads a channel after the removal, and only those of ``a``.
    skip = torch.cat([_signed(a, at_extra, 1), torch.zeros(5, dtype=torch.float64)])
    keep, total = _cheapest(_pairs_by_hand(joined, y, grad, 1), skip)
    ranked = _ranked(pruner)
    assert _kept(ranked.group.decision.addition_plan) == keep
    if multivariable:
        assert ranked.importance == pytest.approx(total, rel=1e-4)
    before = {name: getattr(model, name).weight.detach().clone() for name in ("a", "b")}
    ranked.group.prune()
    assert torch.equal(pruner.name_to_module["a"].weight, before["a"][[i for i in keep if i < 3]])
    assert torch.equal(pruner.name_to_module["b"].weight, before["b"][[i - 3 for i in keep if i >= 3]])
    assert pruner.model(x).shape == (2, 2, 5, 5)


def test_a_set_that_would_empty_a_layer_is_not_taken(monkeypatch):
    torch.manual_seed(0)
    model, x = JoinedInput().eval(), torch.randn(2, 3, 5, 5)
    pruner, width, _ = _calibrated(model, x)
    a, joined, y, grad, at_extra = model.by_hand(x)
    skip = torch.cat([_signed(a, at_extra, 1), torch.zeros(5, dtype=torch.float64)])
    keep, _ = _cheapest(_pairs_by_hand(joined, y, grad, 1), skip)
    assert min(keep) >= 3                     # the cheapest set has none of the three channels of ``a``

    offered = _watch_choices(monkeypatch)
    group = _discovered(pruner)
    plan = group.root_spec.plan_width(width, refresh=True)
    assert [answer for _, answer in offered] == [sorted(set(range(8)) - set(keep))]
    assert sorted(plan.removed) == _lowest(width, group.root_spec)      # so the lowest-scoring channels go
    group.prune()
    assert pruner.name_to_module["a"].out_channels >= 1 and pruner.model(x).shape == (2, 2, 5, 5)


def test_channels_that_a_grouped_layer_ties_together_go_by_score(monkeypatch):
    class GroupedHead(nn.Module):
        """``head`` reads the sum in two groups of 4, so channels ``i`` and ``i + 4`` go together."""

        def __init__(self):
            super().__init__()
            self.stem, self.body = nn.Conv2d(3, 4, 1), Branches(lambda before, after: nn.Conv2d(before, after, 1), 4, 8)
            self.head = nn.Conv2d(8, 4, 1, groups=2)

        def forward(self, x):
            return self.head(self.body(self.stem(x)))

    torch.manual_seed(0)
    x = torch.randn(2, 3, 5, 5)
    offered = _watch_choices(monkeypatch)
    pruner, width, depth = _calibrated(GroupedHead().eval(), x)
    ranked = _ranked(pruner)
    (cascade,) = ranked.group.root_spec.width_measurement_groups()
    pairs = width(cascade).reshape(2, 4).sum(0)
    removed = ranked.group.decision.addition_plan.removed
    assert not any(choice.root.kind == "addition" for choice, _ in offered) and ranked.importance < float("inf")
    assert sorted(removed) == sorted(i + 4 * half for i in selection.lowest_k(pairs, 2) for half in (0, 1))


# -- Modules concatenated into the root's input -------------------------------------------------------------------------

class RepeatedArm(nn.Module):
    """``root`` reads ``cat([a, a, b])``: ``a`` feeds the concatenation twice, and ``extra`` reads ``a`` as well.

    With *b_twice* it reads ``cat([a, a, b, b])``, so every channel an arm gives up removes two of the root's.
    """

    def __init__(self, root_channels=6, b_twice=False):
        super().__init__()
        self.b_repeats = 2 if b_twice else 1
        self.stem = nn.Conv2d(3, 4, 1)
        self.a, self.b = nn.Conv2d(4, 4, 1), nn.Conv2d(4, 4, 1)
        self.root = nn.Conv2d(8 + 4 * self.b_repeats, root_channels, 1)
        self.head, self.extra = nn.Conv2d(root_channels, 2, 1), nn.Conv2d(4, 2, 1)

    def forward(self, x):
        x = self.stem(x)
        a, b = self.a(x), self.b(x)
        return self.head(self.root(torch.cat([a, a, *[b] * self.b_repeats], dim=1))) + self.extra(a)

    def by_hand(self, x):
        h = self.stem(x).detach()
        a, b = self.a(h).detach(), self.b(h).detach()
        joined, to_extra = torch.cat([a, a, *[b] * self.b_repeats], dim=1).requires_grad_(), a.clone().requires_grad_()
        y = self.root(joined)
        y.retain_grad()
        _loss(self.head(y) + self.extra(to_extra)).backward()
        return a, joined.detach(), y.detach(), y.grad, to_extra.grad


@pytest.mark.parametrize("multivariable", [False, True], ids=["abs", "signed"])
def test_an_arm_that_feeds_the_concatenation_twice_sums_its_blocks_of_the_costs(multivariable):
    torch.manual_seed(0)
    model, x = RepeatedArm().eval(), torch.randn(2, 3, 5, 5)
    pruner, width, depth = _calibrated(model, x, multivariable=multivariable)
    a, joined, y, grad, at_extra = model.by_hand(x)
    pairs = _pairs_by_hand(joined, y, grad, 1)                      # [12, 6]
    # ``a`` keeps 2 of its 4 channels. They stand in places 0-1 and, repeated, in places 2-3.
    keep_a, total_a = _cheapest(pairs[0:4, 0:2] + pairs[4:8, 2:4], _signed(a, at_extra, 1))
    # ``b`` keeps 2 of 4, in places 4-5. Nothing else reads it.
    keep_b, total_b = _cheapest(pairs[8:12, 4:6], torch.zeros(4, dtype=torch.float64))

    ranked = _ranked(pruner)
    plan = depth.calibration_result.width_plans["root"]
    assert plan.plan_type is TransformWidthPlanType.ANCESTORS and plan.root_overshoot_indices is None
    removed = {pruner.module_to_name[piece.ancestor_module]: sorted(piece.indices) for piece in plan.ancestor_slices}
    assert removed == {"a": sorted(set(range(4)) - set(keep_a)), "b": sorted(set(range(4)) - set(keep_b))}
    if multivariable:
        assert ranked.importance == pytest.approx(total_a + total_b, rel=1e-4)
    before = {name: getattr(model, name).weight.detach().clone() for name in ("a", "b")}
    pruner.step()
    assert torch.equal(pruner.name_to_module["a"].weight, before["a"][keep_a])
    assert torch.equal(pruner.name_to_module["b"].weight, before["b"][keep_b])
    assert pruner.model(x).shape == (2, 2, 5, 5)


@pytest.mark.parametrize("multivariable", [False, True], ids=["abs", "signed"])
@pytest.mark.parametrize("seed", range(4))
def test_the_channels_a_concatenation_leaves_over_on_the_root_go_by_score(seed, multivariable, monkeypatch):
    torch.manual_seed(seed)
    # 16 → 9 removes 7 channels, but the arms remove them two at a time: they remove 8, and the root's
    # output gives up the one channel that is then left over.
    model, x = RepeatedArm(root_channels=9, b_twice=True).eval(), torch.randn(2, 3, 5, 5)
    offered = _watch_choices(monkeypatch)
    lowest = []
    take = selection.lowest_k
    monkeypatch.setattr(selection, "lowest_k", lambda scores, k: lowest.append(k) or take(scores, k))
    pruner, width, depth = _calibrated(model, x, multivariable=multivariable)
    plan = depth.calibration_result.width_plans["root"]
    assert plan.plan_type is TransformWidthPlanType.ANCESTORS and len(plan.root_overshoot_indices) == 1
    assert [piece.channels_to_prune for piece in plan.ancestor_slices] == [2, 2]
    # Each arm was offered and chosen as a set; only the root's own left-over channel went by score.
    assert [(choice.arm, answer is not None) for choice, answer in offered] == [((0, 0, 2), True), ((8, 4, 2), True)]
    assert lowest == [1]
    # The channels the arms keep stand in the 8 places that the output keeps, and are the cheapest there.
    stay = [place for place in range(9) if place not in plan.root_overshoot_indices]
    assert [choice.places for choice, _ in offered] == [tuple(stay)] * 2
    a, joined, y, grad, at_extra = model.by_hand(x)
    pairs = _pairs_by_hand(joined, y, grad, 1)[:, stay]             # [16, 8]
    keep_a, total_a = _cheapest(pairs[0:4, 0:2] + pairs[4:8, 2:4], _signed(a, at_extra, 1))
    keep_b, total_b = _cheapest(pairs[8:12, 4:6] + pairs[12:16, 6:8], torch.zeros(4, dtype=torch.float64))
    assert [sorted(piece.indices) for piece in plan.ancestor_slices] == [
        sorted(set(range(4)) - set(keep)) for keep in (keep_a, keep_b)]
    # The score compares the channels that meet after the prune, and adds what the dropped ones cost where they are read.
    ranked = _ranked(pruner)
    per_channel = lambda t, g: numerics.channel_taylor(t, g, 1, multivariable=multivariable)  # noqa: E731
    kept = [channel for channel in range(16) if channel % 4 in (keep_a if channel < 8 else keep_b)]
    lost = per_channel(y, grad)[plan.root_overshoot_indices].sum()
    dropped = per_channel(a, at_extra)[plan.ancestor_slices[0].indices].sum()
    bypass = per_channel(y[:, stay] - joined[:, kept], grad[:, stay]).sum()
    assert ranked.importance == pytest.approx(float(bypass + dropped + lost), rel=1e-4)
    if multivariable:
        assert ranked.importance == pytest.approx(total_a + total_b + float(lost), rel=1e-4)
    pruner.step()
    assert pruner.model(x).shape == (2, 2, 5, 5)
