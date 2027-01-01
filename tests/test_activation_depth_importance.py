"""Tests for DepthActivationImportance."""

from __future__ import annotations

import itertools
import math

import torch
import pytest
from torch import nn

import torch_pruning as tp

import depth_pruning as dp
from depth_pruning.pruning.importance.depth_scorers.activation import DepthActivationImportance
from depth_pruning.pruning.importance.width_scorers.activation import WidthActivationImportance
from depth_pruning.pruning.importance.numerics import (
    align_bypass,
    bypass_taylor,
    channel_dim,
)
from depth_pruning.pruning.roots import build_out_channel_cascade
from depth_pruning.graph.cat_ancestors import CatAncestorGroup
from depth_pruning.pruning.calibration.planning import fx_activation_site, resolve_width_activation_frontier
from depth_pruning.pruning.regime import PruneRegime
from depth_pruning.pruning.width.plans import TransformWidthPlan, TransformWidthPlanType
from depth_pruning.pruning.width.transform import (
    cat_input_remove_indices_from_ancestor_slices,
    plan_transform_width_prune,
)
from tests.helpers.models import (
    CNN_EXCLUDED,
    CNN_INPUT,
    AddMergeCNN,
    CatMergeCNN,
    MulTwoBranchModel,
)
from tests.helpers.pruners import calibrated_activation_pruner
from tests.helpers.qwen import qwen3_attention, tiny_qwen3


def _width_scorer() -> tp.importance.Importance:
    return tp.importance.GroupTaylorImportance(group_reduction="sum", normalizer=None)


def _warm_gradients(model: nn.Module, inputs: torch.Tensor, steps: int = 5) -> None:
    model.train()
    for _ in range(steps):
        model.zero_grad(set_to_none=True)
        out = model(inputs)
        out.sum().backward()


def _make_pruner(model: nn.Module, depth_scorer: dp.DepthImportance) -> dp.DepthPruner:
    _warm_gradients(model, CNN_INPUT)
    return dp.DepthPruner(
        model=model,
        example_inputs=CNN_INPUT,
        excluded=CNN_EXCLUDED,
        depth_importance=depth_scorer,
        width_importance=_width_scorer(),
        residual_groups=False,
    )


class TestAlignBypassTensors:
    def test_channel_dim_matches_layout(self):
        assert channel_dim(torch.empty(2, 4, 8)) == 2
        assert channel_dim(torch.empty(2, 4, 3, 3)) == 1

    def test_expanding_pairs_x_positionally_with_kept_y_channels(self):
        # Width prune removes Y channels at remove_indices; rewiring then
        # feeds X positionally into the kept slots: X[k] <-> Y[keep[k]].
        low, high = 2, 4
        x = torch.tensor([[[[10.0]], [[11.0]]]])
        y = torch.tensor([[[[1.0]], [[2.0]], [[3.0]], [[4.0]]]])
        y_grad = torch.arange(1.0, 5.0).view(1, high, 1, 1)
        remove = torch.tensor([1, 3], dtype=torch.long)

        aligned = align_bypass(
            x, y, y_grad, remove, low=low, high=high,
        )
        assert aligned is not None
        x_a, y_a, g_a = aligned
        assert torch.equal(x_a, x)
        assert torch.equal(y_a, torch.tensor([[[[1.0]], [[3.0]]]]))
        assert torch.equal(g_a, torch.tensor([[[[1.0]], [[3.0]]]]))

    def test_expanding_requires_planner_count_to_match_dims(self):
        # keep must have exactly `low` entries; partial planner output
        # cannot be aligned and must not produce a bogus score.
        low, high = 2, 4
        x = torch.ones(1, low, 1, 1)
        y = torch.ones(1, high, 1, 1)
        y_grad = torch.ones(1, high, 1, 1)
        remove = torch.tensor([2], dtype=torch.long)

        aligned = align_bypass(
            x, y, y_grad, remove, low=low, high=high,
        )
        assert aligned is None

    def test_expanding_bypass_score_uses_kept_channels_only(self):
        low, high = 2, 4
        x = torch.tensor([[[[5.0]], [[6.0]]]])
        y = torch.tensor([[[[1.0]], [[2.0]], [[3.0]], [[4.0]]]])
        y_grad = torch.ones(1, high, 1, 1)
        remove = torch.tensor([0, 2], dtype=torch.long)  # keep [1, 3]

        score = bypass_taylor(
            x,
            y,
            y_grad,
            full_branch=False,
            remove_indices=remove,
            low=low,
            high=high,
        )
        # |Y[1]-X[0]| + |Y[3]-X[1]| = |2-5| + |4-6| = 5
        assert score == 5.0

    def test_contracting_still_uses_planner_complement_on_input(self):
        low, high = 2, 4
        x = torch.tensor([[[[10.0]], [[11.0]], [[12.0]], [[13.0]]]])
        y = torch.tensor([[[[1.0]], [[2.0]]]])
        y_grad = torch.ones(1, low, 1, 1)
        remove = torch.tensor([1, 3], dtype=torch.long)

        aligned = align_bypass(
            x, y, y_grad, remove, low=low, high=high,
        )
        assert aligned is not None
        x_a, y_a, g_a = aligned
        assert x_a.shape == (1, low, 1, 1)
        assert y_a.shape == (1, low, 1, 1)
        assert torch.equal(x_a, torch.tensor([[[[10.0]], [[12.0]]]]))
        assert torch.equal(y_a, y)

    def test_contracting_bypass_has_no_score_without_a_plan(self):
        low, high = 2, 4
        x = torch.ones(1, high, 1, 1)
        y = torch.ones(1, low, 1, 1)
        y_grad = torch.ones(1, low, 1, 1)

        score = bypass_taylor(
            x,
            y,
            y_grad,
            full_branch=False,
            remove_indices=torch.tensor([], dtype=torch.long),
            low=low,
            high=high,
        )
        assert score is None

    @pytest.mark.parametrize("removed", [[], [0, 1], [0], [1, 4], [-1, 0]], ids=str)
    def test_shapes_and_indices_that_do_not_fit_the_edit_have_no_score(self, removed):
        """No error, and no number that would mean nothing, whatever the ranks, the axes and the indices are."""
        narrow, wide = [(2,), (3, 2), (3, 5, 2), (3, 2, 5, 5)], [(4,), (3, 4), (3, 5, 4), (3, 4, 5, 5)]
        # Channels on the last axis of an image, with other and with as many rows as channels.
        elsewhere = [(), (3, 5, 5, 2), (3, 5, 5, 4), (3, 4, 4, 2), (3, 4, 4, 4), (3, 1, 2), (3, 1, 4, 5, 5)]
        remove, pairs = torch.tensor(removed, dtype=torch.long), {*zip(narrow, wide), *zip(wide, narrow)}
        for x, y in itertools.product(narrow + wide + elsewhere, repeat=2):
            score = bypass_taylor(torch.zeros(x), torch.ones(y), torch.ones(y), full_branch=False,
                                  remove_indices=remove, low=2, high=4)
            fits = (x, y) in pairs if removed == [0, 1] else x == y and not removed
            assert (score is not None) == fits, (x, y)
            assert not fits or score == math.prod(min(x, y))

    def test_contracting_bypass_nonzero_when_remove_matches_planner_count(self):
        low, high = 2, 4
        x = torch.tensor([[[[10.0]], [[11.0]], [[12.0]], [[13.0]]]])
        y = torch.tensor([[[[1.0]], [[2.0]]]])
        y_grad = torch.ones(1, low, 1, 1)
        remove = torch.tensor([1, 3], dtype=torch.long)

        score = bypass_taylor(
            x,
            y,
            y_grad,
            full_branch=False,
            remove_indices=remove,
            low=low,
            high=high,
        )
        assert score > 0.0

    def test_contracting_bypass_nonzero_for_bsh_layout(self):
        """``(batch, seq, hidden)`` uses the last dim as channels (LLM linears)."""
        low, high = 2, 4
        x = torch.tensor([[[10.0, 11.0, 12.0, 13.0], [0.0, 0.0, 0.0, 0.0]]])
        y = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]])
        y_grad = torch.ones_like(y)
        remove = torch.tensor([1, 3], dtype=torch.long)

        score = bypass_taylor(
            x,
            y,
            y_grad,
            full_branch=False,
            remove_indices=remove,
            low=low,
            high=high,
        )
        assert score > 0.0

    @pytest.mark.parametrize("multivariable", [False, True])
    @pytest.mark.parametrize("expanding", [False, True])
    @pytest.mark.parametrize("layout", ["nchw", "bsh"])
    def test_spatial_only_cancellation_after_channel_alignment(self, multivariable, expanding, layout):
        # Kept-channel Taylor terms have opposing channel totals (+1, -2),
        # and the second sample negates the first. Neither may cancel.
        terms = torch.tensor([[[[2., -1.]], [[-3., 1.]]]])
        terms = torch.cat((terms, -terms))
        wide = torch.full((2, 4, 1, 2), 1000.)
        wide[:, [1, 3]] = terms if expanding else -terms
        narrow = torch.zeros_like(terms)
        x, y = (narrow, wide) if expanding else (wide, narrow)
        if layout == "bsh":
            x, y = (t.squeeze(2).transpose(1, 2) for t in (x, y))
        score = bypass_taylor(
            x, y, torch.ones_like(y), full_branch=False,
            remove_indices=torch.tensor([0, 2]), low=2, high=4,
            multivariable=multivariable,
        )
        assert score == pytest.approx(6. if multivariable else 14.)

    @pytest.mark.parametrize("multivariable", [False, True])
    @pytest.mark.parametrize("multiply", [False, True])
    def test_full_branch_spatial_only_cancellation_uses_merge_identity(self, multivariable, multiply):
        import operator

        terms = torch.tensor([[[[2., -1.]], [[-3., 1.]]]])
        terms = torch.cat((terms, -terms))
        y = terms + (1. if multiply else 0.)
        score = bypass_taylor(
            y, y, torch.ones_like(y), full_branch=True,
            merge_target=operator.mul if multiply else operator.add,
            remove_indices=None, low=0, high=0, multivariable=multivariable,
        )
        assert score == pytest.approx(6. if multivariable else 14.)

    @pytest.mark.parametrize("multivariable", [False, True])
    def test_unbatched_vector_has_no_spatial_cancellation(self, multivariable):
        y = torch.tensor([5., -5.])
        score = bypass_taylor(
            torch.zeros_like(y), y, torch.ones_like(y), full_branch=False,
            remove_indices=None, low=0, high=0, multivariable=multivariable,
        )
        assert score == pytest.approx(10.)

    def test_full_branch_mul_uses_identity_one(self):
        y = torch.tensor([[[[2.0]], [[3.0]]]])
        y_grad = torch.ones_like(y)
        import operator

        mul_score = bypass_taylor(
            y,
            y,
            y_grad,
            full_branch=True,
            merge_target=operator.mul,
            remove_indices=torch.tensor([], dtype=torch.long),
            low=0,
            high=0,
        )
        add_score = bypass_taylor(
            y,
            y,
            y_grad,
            full_branch=True,
            merge_target=operator.add,
            remove_indices=torch.tensor([], dtype=torch.long),
            low=0,
            high=0,
        )
        assert mul_score == pytest.approx(3.0)
        assert add_score == pytest.approx(5.0)


class TestFullBranchMergeBypassConstant:
    def test_merge_identity_constants(self):
        import operator

        from depth_pruning.pruning.importance.numerics import (
            full_branch_bypass_constant,
        )

        assert full_branch_bypass_constant(operator.add) == 0.0
        assert full_branch_bypass_constant(torch.mul) == 1.0

    def test_mul_branch_resolves_merge_target(self):
        from torch.fx import symbolic_trace

        from depth_pruning.graph.fx_grouping import FxGroupBuilder
        from depth_pruning.pruning.importance.numerics import (
            full_branch_bypass_constant,
        )
        from depth_pruning.pruning.calibration.planning import merge_target_after_chain

        model = MulTwoBranchModel()
        traced = symbolic_trace(model)
        gb = FxGroupBuilder(
            fx_graph=traced,
            model=model,
            transform_types={nn.Conv2d},
            coupled_types=set(),
            boundary_types=set(),
        )
        target = merge_target_after_chain(gb, "branch_a", [])
        assert full_branch_bypass_constant(target) == 1.0


class TestCatInputRemoveIndicesFromAncestorSlices:
    def test_maps_four_arm_c2f_style_slices_to_global_cat_indices(self):
        groups = [
            CatAncestorGroup("a0", object(), 1, 96),
            CatAncestorGroup("a1", object(), 1, 96),
            CatAncestorGroup("a2", object(), 1, 96),
            CatAncestorGroup("a3", object(), 1, 96),
        ]
        from depth_pruning.pruning.width.plans import AncestorWidthSlice

        slices = [
            AncestorWidthSlice(groups[i].ancestor_module, 2, [0, 1])
            for i in range(4)
        ]
        idx = cat_input_remove_indices_from_ancestor_slices(groups, slices)
        assert idx.numel() == 8
        assert idx.tolist() == [0, 1, 96, 97, 192, 193, 288, 289]


class TestAttentionBlockBypassScore:
    def test_residual_branch_delta_equals_branch_times_grad(self):
        x = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]], requires_grad=False)
        branch = torch.tensor([[[0.5, -1.0], [2.0, 0.0]]], requires_grad=True)
        y = (x + branch).detach().requires_grad_(True)
        y_grad = torch.ones_like(y)
        score = bypass_taylor(
            x,
            y,
            y_grad,
            full_branch=False,
            merge_target=None,
            remove_indices=torch.tensor([], dtype=torch.long),
            low=0,
            high=0,
        )
        assert score == pytest.approx(branch.detach().abs().sum().item())


class TestChainSiteResolution:
    def test_add_merge_y_is_post_activation(self):
        model = AddMergeCNN()
        scorer = DepthActivationImportance()
        pruner = _make_pruner(model, scorer)
        groups = dp.discover_pruning_groups(pruner)
        conv2a = next(
            g for g in groups
            if pruner.module_to_name.get(g.get_root_module()) == "conv2a"
        )
        sites = conv2a.root_spec.chain_sites()
        assert sites is not None
        assert sites.x_module is model.conv2a
        assert sites.y_module is model.relu2a
        assert sites.is_full_branch is True

    def test_cat_merge_branch_sites(self):
        model = CatMergeCNN()
        scorer = DepthActivationImportance()
        pruner = _make_pruner(model, scorer)
        groups = dp.discover_pruning_groups(pruner)
        conv2b = next(
            g for g in groups
            if pruner.module_to_name.get(g.get_root_module()) == "conv2b"
        )
        sites = conv2b.root_spec.chain_sites()
        assert sites is not None
        assert sites.y_module is model.relu2b
        assert sites.is_full_branch is True


class IdentityBranchCNN(nn.Module):
    """Branch B is near-identity; branch A has larger weights."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(16)
        self.relu1 = nn.ReLU()

        self.conv2a = nn.Conv2d(16, 16, 3, padding=1)
        self.bn2a = nn.BatchNorm2d(16)
        self.relu2a = nn.ReLU()

        self.conv2b = nn.Conv2d(16, 16, 3, padding=1)
        self.bn2b = nn.BatchNorm2d(16)
        self.relu2b = nn.ReLU()
        nn.init.zeros_(self.conv2b.weight)
        nn.init.zeros_(self.conv2b.bias)

        self.conv3 = nn.Conv2d(16, 16, 1)
        self.bn3 = nn.BatchNorm2d(16)
        self.relu3 = nn.ReLU()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(16, 4)

    def forward(self, x):
        x = self.relu1(self.bn1(self.conv1(x)))
        xa = self.relu2a(self.bn2a(self.conv2a(x)))
        xb = self.relu2b(self.bn2b(self.conv2b(x)))
        x = xa + xb
        x = self.relu3(self.bn3(self.conv3(x)))
        x = self.pool(x).flatten(1)
        return self.fc(x)


class TestActivationDepthScoring:
    def test_near_identity_branch_scores_lower(self):
        model = IdentityBranchCNN()
        _warm_gradients(model, CNN_INPUT, steps=8)
        width = _width_scorer()
        depth = DepthActivationImportance(width_scorer=width)
        pruner = dp.DepthPruner(
            model=model,
            example_inputs=CNN_INPUT,
            excluded=CNN_EXCLUDED,
            depth_importance=depth,
            width_importance=width,
            residual_groups=False,
        )

        def _calib(m: nn.Module) -> None:
            for _ in range(3):
                x = CNN_INPUT.detach().requires_grad_(True)
                m.zero_grad(set_to_none=True)
                m(x).sum().backward()

        pruner.calibrate(forward_fn=_calib)
        groups = pruner.get_pruning_groups()
        by_root = {
            pruner.module_to_name[g.group.get_root_module()]: g.importance
            for g in groups
        }
        if "conv2a" in by_root and "conv2b" in by_root:
            assert by_root["conv2b"] <= by_root["conv2a"]


class ContractCNN(nn.Module):
    """Simple chain with a contracting (dim-changing) conv2: 32 -> 16."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu1 = nn.ReLU()
        self.conv2 = nn.Conv2d(32, 16, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(16)
        self.relu2 = nn.ReLU()
        self.conv3 = nn.Conv2d(16, 16, 1)
        self.bn3 = nn.BatchNorm2d(16)
        self.relu3 = nn.ReLU()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(16, 10)

    def forward(self, x):
        x = self.relu1(self.bn1(self.conv1(x)))
        x = self.relu2(self.bn2(self.conv2(x)))
        x = self.relu3(self.bn3(self.conv3(x)))
        x = self.pool(x).flatten(1)
        return self.fc(x)


class FanOutContractCNN(nn.Module):
    """conv1 fans out to a contracting chain (conv2: 32 -> 16) and a skip.

    The in-channel cascade of conv2 cannot reach conv1's out-channels
    (shared with convb), so the width planner sees only in-channel deps
    -- exercising the ``scores_in`` fallback of
    :class:`WidthActivationImportance`.
    """

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu1 = nn.ReLU()
        self.conv2 = nn.Conv2d(32, 16, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(16)
        self.relu2 = nn.ReLU()
        self.conv3 = nn.Conv2d(16, 16, 1)
        self.bn3 = nn.BatchNorm2d(16)
        self.relu3 = nn.ReLU()
        self.convb = nn.Conv2d(32, 16, 1)
        self.bnb = nn.BatchNorm2d(16)
        self.relub = nn.ReLU()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(16, 10)

    def forward(self, x):
        x = self.relu1(self.bn1(self.conv1(x)))
        xa = self.relu2(self.bn2(self.conv2(x)))
        xa = self.relu3(self.bn3(self.conv3(xa)))
        xb = self.relub(self.bnb(self.convb(x)))
        x = xa + xb
        x = self.pool(x).flatten(1)
        return self.fc(x)


class TestWidthActivationImportance:
    def test_returns_none_without_calibration(self):
        model = CatMergeCNN()
        width = WidthActivationImportance()
        depth = DepthActivationImportance(width_scorer=width)
        pruner = dp.DepthPruner(
            model=model,
            example_inputs=CNN_INPUT,
            excluded=CNN_EXCLUDED,
            depth_importance=depth,
            width_importance=width,
            residual_groups=False,
        )
        group = build_out_channel_cascade(pruner.dep_graph, model.conv1)
        assert group is not None
        assert width(group) is None

    def test_two_pass_calibration_fills_store(self):
        model = ContractCNN()
        pruner, width, calls = calibrated_activation_pruner(model)
        assert calls["n"] == 2  # pass A (activations) + pass B (bypass)
        assert width.scores_in

        group = build_out_channel_cascade(pruner.dep_graph, model.conv1)
        scores = width(group)
        assert scores is not None
        assert scores.shape == (32,)
        assert bool((scores >= 0).all())
        assert float(scores.sum()) > 0

    def test_calibration_result_keeps_its_stores_through_recalibration(self):
        pruner, width, _ = calibrated_activation_pruner(ContractCNN())
        depth = pruner.depth_importance
        result = depth.calibration_result
        stores = (result.scores, result.channel_scores, result.channel_scores_in)
        assert result.complete and result.graph_version == pruner.graph_version
        assert result.channel_scores is width.scores and result.channel_scores_in is width.scores_in
        assert depth.scores is result.scores and depth.measurement_plan is result.plan
        measured = dict(result.scores)

        def forward(m):
            for _ in range(2):
                m(CNN_INPUT.detach().requires_grad_(True)).sum().backward()

        pruner.calibrate(forward_fn=forward)
        assert depth.calibration_result is result and result.complete
        assert all(a is b for a, b in zip(stores, (result.scores, width.scores, width.scores_in)))
        # The second calibration replaces the first one's sums instead of adding to them.
        assert result.scores == pytest.approx(measured)

        def fail(m):
            raise RuntimeError("calibration failed")

        with pytest.raises(RuntimeError, match="calibration failed"):
            pruner.calibrate(forward_fn=fail)
        assert not result.complete and result.graph_version is None
        assert not result.scores and not width.scores and not result.width_plans
        assert all(a is b for a, b in zip(stores, (result.scores, width.scores, width.scores_in)))

    def test_width_scoring_sums_terminal_consumer_inputs(self):
        model = FanOutContractCNN()
        pruner, width, _ = calibrated_activation_pruner(model)
        assert width.act_types
        assert id(model.relu1) not in width.scores

        groups = dp.discover_pruning_groups(pruner)
        conv2 = next(
            g for g in groups
            if pruner.module_to_name.get(g.get_root_module()) == "conv2"
        )
        plan = plan_transform_width_prune(conv2.root_spec, width)
        assert plan is not None

        sites = resolve_width_activation_frontier(plan.full_group)
        assert sites is not None
        assert {(s.module, s.kind) for s in sites} == {
            (model.conv2, "input"), (model.convb, "input"),
        }

        scores = width(plan.full_group)
        assert scores is not None
        torch.testing.assert_close(
            scores, width.scores_in[id(model.conv2)] + width.scores_in[id(model.convb)],
        )

    def test_planner_selects_lowest_activation_channels_at_an_unmeasured_boundary(self):
        model = ContractCNN()
        pruner, width, _ = calibrated_activation_pruner(model)
        assert "conv2" in width.pair_costs
        width.pair_costs.clear()  # without pair costs the channels are chosen one by one
        groups = dp.discover_pruning_groups(pruner)
        conv2 = next(
            g for g in groups
            if pruner.module_to_name.get(g.get_root_module()) == "conv2"
        )
        assert conv2.root_spec.is_dimension_changing

        plan = plan_transform_width_prune(conv2.root_spec, width)
        assert isinstance(plan, TransformWidthPlan)
        assert plan.n_to_prune == 16

        scores = width(plan.full_group)
        assert scores is not None
        expected = torch.argsort(scores)[: plan.n_to_prune]
        assert set(plan.root_indices.tolist()) == set(expected.tolist())

    def test_in_channel_fallback_for_fanout_contracting_root(self):
        model = FanOutContractCNN()
        pruner, width, _ = calibrated_activation_pruner(model)
        assert width.scores_in  # input-side store filled during pass A

        groups = dp.discover_pruning_groups(pruner)
        conv2 = next(
            g for g in groups
            if pruner.module_to_name.get(g.get_root_module()) == "conv2"
        )
        assert conv2.root_spec.is_dimension_changing

        plan = plan_transform_width_prune(conv2.root_spec, width)
        assert isinstance(plan, TransformWidthPlan)
        assert plan.n_to_prune == 16
        scores = width(plan.full_group)
        assert scores is not None
        assert scores.shape == (32,)
        assert float(scores.sum()) > 0

    def test_depth_scoring_without_weight_grads(self):
        # No _warm_gradients anywhere: scoring must not require param.grad.
        model = CatMergeCNN()
        pruner, _, _ = calibrated_activation_pruner(model)
        assert all(p.grad is None for p in pruner.model.parameters())
        groups = pruner.get_pruning_groups()
        assert groups
        assert all(g.importance == g.importance for g in groups)  # no NaNs

    def test_step_with_activation_width(self):
        model = ContractCNN()
        pruner, _, _ = calibrated_activation_pruner(model)
        pruner.step()
        pruner.model.eval()
        with torch.no_grad():
            out = pruner.model(CNN_INPUT)
        assert out.shape == (1, 10)


class ChannelsLast(nn.Module):
    """Linear layers on channels-last images, as in ConvNeXt. Two of them change the width."""

    def __init__(self):
        super().__init__()
        self.stem, self.head = nn.Conv2d(3, 4, 1), nn.Linear(4, 2)
        self.up, self.down, self.same = nn.Linear(4, 8), nn.Linear(8, 4), nn.Linear(4, 4)
        self.act_up, self.act_down, self.act_same = nn.ReLU(), nn.ReLU(), nn.ReLU()

    def forward(self, x):
        x = self.act_up(self.up(self.stem(x).permute(0, 2, 3, 1)))
        x = self.act_same(self.same(self.act_down(self.down(x))))
        return self.head(x.mean((1, 2)))


class ChannelsMove(nn.Module):
    """The channels of ``root`` stand on the third axis at its activation.

    The concatenation gives up two channels at a time, so ``root`` gives up one of its own outputs as well.
    """

    def __init__(self):
        super().__init__()
        self.stem, self.head = nn.Conv2d(3, 4, 1), nn.Conv2d(9, 2, 1)
        self.root, self.same = nn.Conv2d(16, 9, 1), nn.Conv2d(9, 9, 1)
        self.act, self.act_same = nn.ReLU(), nn.ReLU()

    def forward(self, x):
        x = self.stem(x)
        x = self.act(self.root(torch.cat([x, x, x, x], dim=1)).unsqueeze(1)).squeeze(1)
        return self.head(self.act_same(self.same(x)))


@pytest.mark.parametrize("model_cls, size, misplaced", [
    (ChannelsLast, 2, {"up", "down"}),
    (ChannelsLast, 8, {"up", "down"}),   # as many rows as channels, so no index is out of range
    (ChannelsMove, 5, {"root"}),
])
def test_a_group_whose_channels_lie_on_another_axis_ranks_last_with_a_reason(model_cls, size, misplaced):
    torch.manual_seed(0)
    x, width = torch.randn(2, 3, size, size), WidthActivationImportance()
    pruner = dp.DepthPruner(
        model_cls().eval(), x, residual_groups=False, excluded={"stem", "head"},
        width_importance=width, depth_importance=DepthActivationImportance(width_scorer=width),
    )
    pruner.calibrate(lambda model: model(x.detach().requires_grad_()).square().sum().backward())
    ranked = {item.group.label: item for item in pruner.get_pruning_groups()}
    assert ranked.keys() == misplaced | {"same"}
    assert {label for label, item in ranked.items() if math.isinf(item.importance)} == misplaced
    for label in misplaced:
        assert ranked[label].group.unsupported_reason == "Invalid boundary alignment or unsupported tensor layout"


class TestIntegrationSmoke:
    def test_step_on_add_merge(self):
        model = AddMergeCNN()
        _warm_gradients(model, CNN_INPUT)
        width = _width_scorer()
        depth = DepthActivationImportance(width_scorer=width)
        pruner = dp.DepthPruner(
            model=model,
            example_inputs=CNN_INPUT,
            excluded=CNN_EXCLUDED,
            depth_importance=depth,
            width_importance=width,
            residual_groups=False,
        )

        def _calib(m: nn.Module) -> None:
            x = CNN_INPUT.detach().requires_grad_(True)
            m(x).sum().backward()

        pruner.calibrate(forward_fn=_calib)
        pruner.step()
        pruner.model.eval()
        with torch.no_grad():
            out = pruner.model(CNN_INPUT)
        assert out.shape == (1, 10)


def _qwen_activation_pruner(model):
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm

    example_inputs = torch.randint(0, 100, (1, 8))

    width = WidthActivationImportance()
    depth = DepthActivationImportance(width_scorer=width)
    return dp.DepthPruner(
        model=model,
        example_inputs=example_inputs,
        output_transform=lambda output: output.logits,
        graph_builder_cls=dp.DynamoGraphBuilder,
        customized_pruners={
            nn.SiLU: dp.OperationPruner(),
            Qwen3RMSNorm: dp.RMSNormPruner(),
        },
        norm_types=dp.TORCH_NORMS | {Qwen3RMSNorm},
        excluded={"lm_head", "embed_tokens"},
        custom_roots=[qwen3_attention()],
        depth_importance=depth,
        width_importance=width,
        residual_groups=False,
    ), example_inputs, depth


class TestAttentionChainSiteResolution:
    def test_gqa_attention_sites_are_the_regions_entry_and_exit(self):
        pytest.importorskip("transformers")
        model = tiny_qwen3()
        pruner, _, _ = _qwen_activation_pruner(model)
        groups = dp.discover_pruning_groups(pruner)
        rs = next(g for g in groups if g.label == "attention[model.layers.0.self_attn]").root_spec
        region = rs.module_region
        [q_call] = pruner.group_builder.call_sites("model.layers.0.self_attn.q_proj")
        [o_call] = pruner.group_builder.call_sites("model.layers.0.self_attn.o_proj")
        # Q reads the region's entry, and the output projection reads its exit.
        assert q_call.args[0] is region.entry and o_call.args[0] is region.exit
        # The removed KV channels are costed where the output projection reads them.
        depth = rs.depth_measurement()
        assert depth.regime is PruneRegime.WIDTH_PARTIAL and depth.needs_width
        assert depth.x == fx_activation_site(pruner, region.entry.name)
        assert depth.width_cost_site == depth.y == fx_activation_site(pruner, region.exit.name)


class TestAttentionActivationDepthScoring:
    def test_attention_score_uses_block_boundary_not_weight_fallback(self):
        pytest.importorskip("transformers")
        model = tiny_qwen3()
        pruner, example_inputs, depth = _qwen_activation_pruner(model)

        def _calib(m: nn.Module) -> None:
            embed = pruner.name_to_module["model.embed_tokens"]
            for p in embed.parameters():
                p.requires_grad_(True)
            m.zero_grad(set_to_none=True)
            m(example_inputs).sum().backward()

        pruner.calibrate(forward_fn=_calib)
        groups = pruner.get_pruning_groups()
        by_name = {g.group.label: g.importance for g in groups}
        attn_name = "attention[model.layers.0.self_attn]"
        o_proj_name = "model.layers.0.self_attn.o_proj"
        assert attn_name in by_name
        assert o_proj_name in by_name
        assert by_name[attn_name] > 0.0
        assert by_name[attn_name] < 500.0
        assert by_name[attn_name] < by_name[o_proj_name] * 50
