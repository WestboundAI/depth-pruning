"""Tests for cat-ancestor analysis and channel budgets."""

from __future__ import annotations

import torch
import pytest
from torch import nn

import depth_pruning as dp

from depth_pruning.graph.cat_ancestors import CatAncestorGroup
from depth_pruning.pruning.width.selection import ancestor_channel_budgets
from depth_pruning.pruning.width.plans import AncestorWidthSlice
from depth_pruning.pruning.width.transform import (
    cat_input_remove_indices_from_ancestor_slices,
)


def _group(name: str, mult: int, ch: int) -> CatAncestorGroup:
    return CatAncestorGroup(name, object(), mult, ch)


@pytest.mark.parametrize("repeat,root_channels", [(1, 8), (2, 19)])
def test_activation_width_prunes_all_cat_arms_before_bypassing_root(repeat, root_channels, monkeypatch):
    class ThreeArmModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem = nn.Conv2d(2, 4, 1)
            self.a = nn.Conv2d(4, 4, 1)
            self.b = nn.Conv2d(4, 4, 1)
            self.c = nn.Conv2d(4, 4, 1)
            self.root = nn.Conv2d(12 * repeat, root_channels, 1)
            self.head = nn.Conv2d(root_channels, 2, 1)

        def forward(self, x):
            x = self.stem(x)
            arms = (self.a(x), self.b(x), self.c(x)) * repeat
            return self.head(self.root(torch.cat(arms, dim=1)))

    model = ThreeArmModel().eval()
    x = torch.randn(1, 2, 4, 4)
    width = dp.WidthActivationImportance()
    depth = dp.DepthActivationImportance(width_scorer=width)
    pruner = dp.DepthPruner(model, x, excluded={"stem", "a", "b", "c", "head"},
                            width_importance=width, depth_importance=depth)
    pruner.calibrate(forward_fn=lambda m: m(x.detach().requires_grad_(True)).sum().backward())
    groups = pruner.get_pruning_groups()
    assert len(groups) == 1
    rewire = pruner._graph_builder.fx_rewire_and_delete

    def check_aligned_root(*args, **kwargs):
        # Repeated arms can overshoot the requested removal; the root output
        # and downstream head must be trimmed by that extra channel as well.
        expected_channels = root_channels - root_channels % repeat
        assert repeat * sum(pruner.name_to_module[name].out_channels for name in ("a", "b", "c")) == expected_channels
        assert pruner.name_to_module["root"].in_channels == expected_channels
        assert pruner.name_to_module["root"].out_channels == expected_channels
        assert pruner.name_to_module["head"].in_channels == expected_channels
        assert pruner.model(x).shape == (1, 2, 4, 4)
        return rewire(*args, **kwargs)

    monkeypatch.setattr(pruner._graph_builder, "fx_rewire_and_delete", check_aligned_root)
    pruner.step(groups=groups)
    assert "root" not in dict(pruner.model.named_modules())
    assert pruner.model(x).shape == (1, 2, 4, 4)


class TestAncestorChannelBudgets:
    def test_c2f_style_budgets_match_target_without_overshoot(self):
        """YOLO C2f-like: cv0 mult=1, cv1 mult=4, prune 576 of 960."""
        groups = [_group("cv0", 1, 192), _group("cv1", 4, 192)]
        budgets = ancestor_channel_budgets(groups, 576)
        removed = sum(
            b * g.effective_multiplier for b, g in zip(budgets, groups)
        )
        assert removed == 576
        assert budgets[0] < budgets[1]

    def test_three_arm_equal_slices_cover_target(self):
        groups = [_group(f"a{i}", 1, 96) for i in range(4)]
        budgets = ancestor_channel_budgets(groups, 64)
        removed = sum(
            b * g.effective_multiplier for b, g in zip(budgets, groups)
        )
        assert removed == 64

    def test_reconcile_prefers_low_multiplier_on_overshoot(self):
        """Overshoot trim should spare the mult=1 arm when possible."""
        groups = [_group("low", 1, 100), _group("high", 4, 100)]
        budgets = ancestor_channel_budgets(groups, 10)
        removed = sum(
            b * g.effective_multiplier for b, g in zip(budgets, groups)
        )
        assert removed == 10
        assert budgets[0] <= budgets[1]

    def test_feasible_targets_exact_for_c2f_and_mult_one(self):
        c2f = [_group("cv0", 1, 192), _group("cv1", 4, 192)]
        for target in range(1, 576):
            budgets = ancestor_channel_budgets(c2f, target)
            removed = sum(
                b * g.effective_multiplier for b, g in zip(budgets, c2f)
            )
            assert removed == target

        equal = [_group(f"a{i}", 1, 96) for i in range(4)]
        max_equal = sum((g.ancestor_channels - 1) * g.effective_multiplier for g in equal)
        for target in range(1, max_equal + 1):
            budgets = ancestor_channel_budgets(equal, target)
            removed = sum(
                b * g.effective_multiplier for b, g in zip(budgets, equal)
            )
            assert removed == target

    def test_zero_width_ancestors_get_zero_budgets(self):
        groups = [_group("empty0", 1, 0), _group("empty1", 2, 0)]
        assert ancestor_channel_budgets(groups, 8) == [0, 0]
        assert ancestor_channel_budgets([], 8) == []


class TestBypassRemoveIndices:
    def test_a_repeated_ancestor_removes_every_copy_of_a_channel(self):
        groups = [
            _group("cv0", 1, 96),
            _group("cv1", 4, 96),
        ]
        slices = [
            AncestorWidthSlice(groups[0].ancestor_module, 2, [0, 1]),
            AncestorWidthSlice(groups[1].ancestor_module, 2, [0, 1]),
        ]
        remove = cat_input_remove_indices_from_ancestor_slices(groups, slices)
        assert remove.tolist() == [0, 1, *(96 * (1 + copy) + channel for copy in range(4) for channel in (0, 1))]
