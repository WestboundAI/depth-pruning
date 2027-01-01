"""A width unit and its scorer that a declaration brings plan, freeze, apply and score width edits."""

from __future__ import annotations

from itertools import combinations

import pytest
import torch
import torch.nn.functional as F
import torch_pruning as tp
from torch import nn

import depth_pruning as dp
from depth_pruning.custom import CustomRoot
from depth_pruning.pruning.width import selection
from depth_pruning.pruning.width.plans import TransformWidthPlan
from tests.helpers.models import HEAD_INPUT

GATE_UP = ("mlp.gate_proj", "mlp.up_proj")


class PairScorer(dp.ChannelScorer):
    """A pair costs what its two channels cost, plus a constant that shows this hook ran."""

    EXTRA = 1000.0

    def weight_cost(self, pruner, match, plan, scorer, rs):
        terms = super().weight_cost(pruner, match, plan, scorer, rs)
        return None if terms is None else (terms[0] + self.EXTRA, terms[1])


class PairUnit(dp.WidthUnit):
    """Removes channels in adjacent pairs."""

    name = "pair"
    default_scorer = PairScorer()

    def select(self, pruner, match, scores, n):
        if n % 2:
            return None
        pairs = torch.topk(scores.reshape(-1, 2).sum(dim=1), n // 2, largest=False).indices
        return tuple(c for pair in sorted(pairs.tolist()) for c in (2 * pair, 2 * pair + 1))


class _Interleaved:
    """Width scores whose lowest channels are the even ones, but whose lowest pairs come first."""

    def __call__(self, group):
        n = len(group[0].idxs)
        return torch.tensor([float(i // 2) if i % 2 == 0 else 100.0 for i in range(n)])


class _GatedMLP(nn.Module):
    def __init__(self, inner: int):
        super().__init__()
        self.gate_proj, self.up_proj = nn.Linear(16, inner), nn.Linear(16, inner)
        self.down_proj = nn.Linear(inner, 16)

    def forward(self, h):
        return self.down_proj(F.silu(self.gate_proj(h)) * self.up_proj(h))


class _MLPBlock(nn.Module):
    """A pre-norm gated MLP residual with *inner* hidden channels."""

    def __init__(self, inner: int = 32):
        super().__init__()
        self.norm = nn.LayerNorm(16)
        self.mlp = _GatedMLP(inner)

    def forward(self, x):
        return x + self.mlp(self.norm(x))


def _pruner(unit=None, *, inner: int = 32, **root) -> dp.DepthPruner:
    """A pruner of the seeded block whose gate and up projections are the custom root ``mlp``."""
    magnitude = tp.importance.GroupMagnitudeImportance()
    torch.manual_seed(0)
    return dp.DepthPruner(
        _MLPBlock(inner).eval(), HEAD_INPUT, residual_groups=False, width_importance=_Interleaved(),
        depth_importance=dp.AggregateDepthImportance(scorer=magnitude),
        custom_roots=[CustomRoot("mlp", ("gate_proj", "up_proj"), width_unit=unit, **root)])


def _ranked(pruner) -> dict:
    groups = dp.discover_pruning_groups(pruner)
    return {sg.group.label: sg for sg in dp.score_pruning_groups(groups, pruner.depth_importance)}


def test_channels_and_pairs_select_differently():
    """The scores make the unit visible: channels take the even ones, pairs the first ones."""
    channels = _pruner()
    plan = next(g for g in dp.discover_pruning_groups(channels) if g.label == "mlp[mlp]").width_plan()
    assert isinstance(plan, TransformWidthPlan)
    assert plan.root_indices.tolist() == list(range(0, 32, 2))


def test_a_unit_plans_freezes_and_applies_through_its_hooks_alone():
    pruner = _pruner(PairUnit())
    before = pruner.name_to_module["mlp.down_proj"].weight.detach().clone()
    group = _ranked(pruner)["mlp[mlp]"].group
    [match] = pruner.unit_scorers()

    [edit] = group.decision.edits
    assert edit.seed.module == "mlp.gate_proj" and edit.seed.direction == "out"
    assert edit.seed.indices == tuple(range(16)) and edit.seed.unit.match == match
    group.prune()

    # The bypass deleted the pair's members; the down projection kept the columns of the other pairs.
    assert not set(GATE_UP) & set(pruner.name_to_module)
    assert torch.equal(pruner.name_to_module["mlp.down_proj"].weight, before[:, 16:])
    assert pruner.model(HEAD_INPUT).shape == HEAD_INPUT.shape


def test_a_unit_refuses_a_count_it_cannot_remove():
    pruner = _pruner(PairUnit(), inner=33)
    ranked = _ranked(pruner)
    message = "Required width measurements or channel plan are missing"
    for label in ("mlp[mlp]", "mlp.down_proj"):
        assert ranked[label].importance == float("inf")
        assert ranked[label].group.unsupported_reason == message
    with pytest.raises(dp.InvalidWidthPlan, match=message):
        next(g for g in dp.discover_pruning_groups(pruner) if g.label == "mlp[mlp]").prune()


def test_the_down_projection_plans_in_pairs_too():
    """The unit governs its members' output channels, so the down projection's cascade is planned in it."""
    pruner = _pruner(PairUnit())
    [match] = pruner.unit_scorers()
    down = next(g for g in dp.discover_pruning_groups(pruner) if g.label == "mlp.down_proj")
    plan = down.width_plan()
    assert isinstance(plan, dp.UnitWidthPlan) and plan.match == match
    assert plan.root_indices.tolist() == list(range(16))
    before = {name: pruner.name_to_module[name].weight.detach().clone() for name in GATE_UP}
    down.prune()
    assert "mlp.down_proj" not in pruner.name_to_module
    for name in GATE_UP:
        assert torch.equal(pruner.name_to_module[name].weight, before[name][16:])
    assert pruner.model(HEAD_INPUT).shape == HEAD_INPUT.shape


def test_the_unit_scorer_comes_from_the_units_default():
    pruner = _pruner(PairUnit())
    assert isinstance(next(iter(pruner.unit_scorers().values())), PairScorer)
    channel_scored = _pruner(PairUnit(), unit_scorer=dp.ChannelScorer())
    scored, plain = _ranked(pruner), _ranked(channel_scored)
    for label in ("mlp[mlp]", "mlp.down_proj"):
        assert plain[label].importance < float("inf")
        assert scored[label].importance == pytest.approx(plain[label].importance + PairScorer.EXTRA)


def _calibrated(unit=None, *, inner: int = 32, multivariable: bool = False):
    """The seeded block's pruner and its depth scorer, calibrated once with the activation scorers."""
    width = dp.WidthActivationImportance(multivariable=multivariable)
    depth = dp.DepthActivationImportance(width_scorer=width, multivariable=multivariable)
    torch.manual_seed(0)
    pruner = dp.DepthPruner(
        _MLPBlock(inner).eval(), HEAD_INPUT, residual_groups=False, width_importance=width, depth_importance=depth,
        custom_roots=[CustomRoot("mlp", ("gate_proj", "up_proj"), width_unit=unit)])
    pruner.calibrate(lambda model: model(HEAD_INPUT.clone().requires_grad_()).square().sum().backward())
    return pruner, width, depth


@pytest.mark.parametrize("unit", [None, PairUnit()], ids=["channels", "pairs"])
def test_a_scorer_that_chooses_kept_sets_is_asked_only_where_no_unit_governs(unit, monkeypatch):
    """A custom root that cuts channels offers the choice, as a transform root does; a declared unit selects itself."""
    offered = {}
    ask = selection.chosen_removed
    monkeypatch.setattr(selection, "chosen_removed",
                        lambda scorer, choice: offered.setdefault(choice.root.label, ask(scorer, choice)))
    _, width, depth = _calibrated(unit)
    plans = depth.calibration_result.width_plans
    assert set(plans) == {"mlp[mlp]", "mlp.down_proj"}
    if unit is None:
        assert set(offered) == set(width.pair_costs) == set(plans)
        for label, plan in plans.items():
            assert isinstance(plan, TransformWidthPlan) and plan.root_indices.tolist() == offered[label]
            assert sorted(selection.lowest_k(plan.selection.scores, 16)) != offered[label]
    else:
        # The custom root's boundary is not even measured: its own unit cuts it.
        assert not offered and set(width.pair_costs) == {"mlp.down_proj"}
        assert all(isinstance(plan, dp.UnitWidthPlan) for plan in plans.values())


@pytest.mark.parametrize("multivariable", [False, True], ids=["abs", "signed"])
def test_a_custom_root_keeps_the_cheapest_set_and_is_scored_at_it(multivariable):
    """The 16 entry channels take the places of 16 of the exit's 20, in order; the down projection loses the others."""
    pruner, width, _ = _calibrated(inner=20, multivariable=multivariable)
    block = pruner.model
    with torch.no_grad():
        h = block.norm(HEAD_INPUT)
        y = F.silu(block.mlp.gate_proj(h)) * block.mlp.up_proj(h)
    at_down = y.clone().requires_grad_()
    (HEAD_INPUT + block.mlp.down_proj(at_down)).square().sum().backward()
    grad = at_down.grad

    # What it costs to read entry channel i where the down projection expects exit channel j, and to drop channel j there.
    cost = torch.stack([((y - h[..., i:i + 1]) * grad).sum(1).abs().sum(0) for i in range(16)]).double()
    drop = (y * grad).sum(1).abs().sum(0).double()
    assert torch.allclose(width.pair_costs["mlp[mlp]"].double(), cost, rtol=1e-4, atol=1e-6)
    sets = torch.tensor(list(combinations(range(20), 16)))
    totals = cost[torch.arange(16), sets].sum(1) + drop.sum() - drop[sets].sum(1)
    keep = sets[totals.argmin()].tolist()

    group = _ranked(pruner)["mlp[mlp]"]
    [edit] = group.group.decision.edits
    assert sorted(set(range(20)) - set(edit.seed.indices)) == keep
    if multivariable:
        assert group.importance == pytest.approx(float(totals.min()), rel=1e-4)
    before = block.mlp.down_proj.weight.detach().clone()
    group.group.prune()
    assert torch.equal(pruner.name_to_module["mlp.down_proj"].weight, before[:, keep])
    assert pruner.model(HEAD_INPUT).shape == HEAD_INPUT.shape
