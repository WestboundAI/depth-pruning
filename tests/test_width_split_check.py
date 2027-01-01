"""Width plans in channels stop where a reshape splits channels into groups.

A view that lays a projection's output channels out as heads × head width
makes single channels meaningless: removing one cuts into a head. Without a
declared width unit that governs those channels, the plan is refused
before anything is selected, ranking scores the group ``inf`` with the
reason, and ``prune()`` raises it. A reshape that merges channels with
other axes, such as the flatten before a classifier, is not a split.
"""

from __future__ import annotations

import re

import pytest
import torch
from torch import nn

import depth_pruning as dp
from depth_pruning.graph.ops import splits_axis
from depth_pruning.pruning.width.plans import TransformWidthPlan, TransformWidthPlanType
from tests.helpers.models import HEAD_INPUT, DropPath, HeadAttentionBlock
from tests.helpers.pruners import make_width_pruner
from tests.helpers.qwen import make_qwen3_pruner, tiny_qwen3


def _refusal(root: str, producer: str, sizes: str = "4 × 8") -> re.Pattern:
    """The refusal of *root*; *producer* and *sizes* are patterns.

    The producer named is the first one the cascade reaches, an order the
    tests leave to Torch-Pruning.
    """
    return re.compile(
        re.escape(f"{root}: its channels cannot be removed one at a time. Its cascade reaches ")
        + f"{producer}, whose output channels a view splits into {sizes}"
        + re.escape(f". Declare these modules in a custom root with a width unit that removes whole "
                    f"groups, or exclude {root}."))


def _state(model: nn.Module) -> dict[str, torch.Tensor]:
    return {name: value.clone() for name, value in model.state_dict().items()}


@pytest.mark.parametrize("in_shape, out_shape, axis, sizes", [
    ((2, 5, 32), (2, 5, 4, 8), -1, (4, 8)),
    ((2, 32), (2, 4, 8, 1), 1, (4, 8)),
    ((2, 5, 32), (2, 5, 1, 32), -1, None),
    ((2, 5, 32), (10, 32), -1, None),
    ((2, 8, 4, 4), (2, 128), 1, None),
    ((2, 5, 32), (2, 5, 4, 8), 1, None),
    ((6,), (4,), 0, None),
], ids=["heads", "heads-and-unit", "unit-axis", "merged-batch", "flatten", "other-axis", "unpaired"])
def test_splits_axis(in_shape, out_shape, axis, sizes):
    assert splits_axis(in_shape, out_shape, axis) == sizes


def test_undeclared_heads_refuse_the_output_projection():
    model = HeadAttentionBlock()
    pruner = make_width_pruner(model, (HEAD_INPUT,), residual_groups=False)
    groups = dp.discover_pruning_groups(pruner)
    ranked = {sg.group.label: sg for sg in dp.score_pruning_groups(groups, pruner.depth_importance)}

    refusal = _refusal("o_proj", r"attn\.[qkv]_proj")
    assert ranked["o_proj"].importance == float("inf")
    assert refusal.fullmatch(ranked["o_proj"].group.unsupported_reason)
    # Undeclared, the projections are transform roots, refused for the same split.
    for name in ("attn.q_proj", "attn.k_proj", "attn.v_proj"):
        assert _refusal(name, re.escape(name)).fullmatch(ranked[name].group.unsupported_reason)

    before = _state(pruner.model)
    o_proj = next(g for g in groups if g.label == "o_proj")
    with pytest.raises(dp.InvalidWidthPlan) as info:
        o_proj.prune()
    assert refusal.fullmatch(str(info.value))
    after = pruner.model.state_dict()
    assert before.keys() == after.keys() and all(torch.equal(before[k], after[k]) for k in before)


def test_activation_ranking_reports_the_refusal():
    """Calibration records the refusal, and ranking reports it rather than a missing plan."""
    width = dp.WidthActivationImportance()
    depth = dp.DepthActivationImportance(width_scorer=width)
    pruner = dp.DepthPruner(HeadAttentionBlock().eval(), (HEAD_INPUT,), depth_importance=depth,
                            width_importance=width, residual_groups=False)

    def forward_fn(model):
        for _ in range(2):
            model.zero_grad(set_to_none=True)
            model(HEAD_INPUT.detach().requires_grad_(True)).sum().backward()

    pruner.calibrate(forward_fn=forward_fn)
    ranked = {sg.group.label: sg for sg in dp.score_pruning_groups(dp.discover_pruning_groups(pruner), depth)}
    assert ranked["o_proj"].importance == float("inf")
    assert _refusal("o_proj", r"attn\.[qkv]_proj").fullmatch(ranked["o_proj"].group.unsupported_reason)


def test_undeclared_heads_refuse_on_the_export_path():
    """Tiny Qwen3 without heads: export metadata shows the split of each projection."""
    pruner = make_qwen3_pruner(tiny_qwen3(), heads=False)
    groups = dp.discover_pruning_groups(pruner)
    ranked = {sg.group.label: sg for sg in dp.score_pruning_groups(groups, pruner.depth_importance)}
    o_proj = "model.layers.0.self_attn.o_proj"
    # Four query heads, or two key/value heads, of 8 channels.
    refusal = _refusal(o_proj, r"model\.layers\.0\.self_attn\.[qkv]_proj", "[42] × 8")
    assert ranked[o_proj].importance == float("inf")
    assert refusal.fullmatch(ranked[o_proj].group.unsupported_reason)
    with pytest.raises(dp.InvalidWidthPlan):
        next(g for g in groups if g.label == o_proj).prune()


class _SplitBehind(nn.Module):
    """A projection whose output a view splits into heads behind *between*."""

    def __init__(self, between):
        super().__init__()
        self.q, self.between, self.o = nn.Linear(16, 32), between, nn.Linear(32, 16)

    def forward(self, x):
        heads = self.between(self.q(x)).view(2, 5, 4, 8)
        return self.o(heads.softmax(-1).flatten(2))


@pytest.mark.parametrize("between", [nn.Identity(), nn.Dropout(), DropPath()], ids=lambda m: type(m).__name__)
def test_a_split_behind_a_layer_that_hands_its_input_on_is_seen(between):
    pruner = make_width_pruner(_SplitBehind(between), (HEAD_INPUT,), residual_groups=False)
    ranked = {sg.group.label: sg for sg in dp.score_pruning_groups(
        dp.discover_pruning_groups(pruner), pruner.depth_importance)}
    assert _refusal("q", "q").fullmatch(ranked["q"].group.unsupported_reason)


class _FlattenHead(nn.Module):
    """A convolution whose output a view flattens, with space, into a classifier's input."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 8, 3, padding=1)
        self.fc = nn.Linear(8 * 4 * 4, 10)

    def forward(self, x):
        return self.fc(torch.relu(self.conv(x)).view(x.size(0), -1))


def test_a_flattening_view_still_plans_channels():
    x = torch.randn(2, 3, 4, 4)
    pruner = make_width_pruner(_FlattenHead(), (x,), residual_groups=False)
    conv = next(g for g in dp.discover_pruning_groups(pruner) if g.label == "conv")
    plan = conv.width_plan()
    assert type(plan) is TransformWidthPlan and plan.plan_type is TransformWidthPlanType.DIRECT
    assert plan.n_to_prune == 5
    conv.prune()
    assert pruner.model.fc.in_features == 3 * 4 * 4
    assert pruner.model(x).shape == (2, 10)
