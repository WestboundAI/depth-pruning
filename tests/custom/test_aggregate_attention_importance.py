"""Tests for regime-aware attention depth importance and width planners."""

from __future__ import annotations

import pytest
import torch
from torch import nn

import depth_pruning as dp
from depth_pruning.custom.head_unit import HeadGeometry, _attention_channel_cascade, head_geometry
from depth_pruning.errors import InvalidWidthPlan
from depth_pruning.graph.dependency import partition_items
from depth_pruning.pruning.importance import score_d
from depth_pruning.pruning.regime import PruneRegime
from depth_pruning.pruning.roots.base import detect_regime
from depth_pruning.pruning.roots.transform import TransformRootSpec
from depth_pruning.pruning.width.plans import TransformWidthPlanType, UnitWidthPlan
from depth_pruning.pruning.width.selection import lowest_k, selection_scores
from depth_pruning.pruning.width.transform import plan_transform_width_prune
from tests.helpers.qwen import make_qwen3_pruner, tiny_qwen3


def _attention_group_layer0(pruner: dp.DepthPruner):
    """Return the layer-0 self-attention custom group, ranked."""
    for g in pruner.get_pruning_groups():
        if g.group.label == "attention[model.layers.0.self_attn]":
            assert g.group.root_spec.kind == "custom"
            return g
    raise AssertionError("no layer-0 attention group")


def _o_proj_groups(pruner: dp.DepthPruner, attn: nn.Module):
    return [g for g in pruner.get_pruning_groups() if g.group.get_root_module() is attn.o_proj]


def _head_indices(pruner: dp.DepthPruner, q_proj: nn.Module, full_group, n_to_prune: int, scorer):
    """The query channels that the head unit governing *q_proj* selects on *full_group*."""
    match, unit = pruner.member_unit(pruner.module_to_name[q_proj])
    chosen = unit.select(pruner, match, selection_scores(scorer, full_group, q_proj.out_features), n_to_prune)
    return None if chosen is None else torch.tensor(chosen, dtype=torch.long)


class TestChannelIndicesParity:
    """Planner indices match the KV-group expansion used in prune."""

    def test_indices_match_kv_group_layout(self):
        model = tiny_qwen3()
        pruner = make_qwen3_pruner(model)
        g = _attention_group_layer0(pruner)
        rs = g.group.root_spec
        q_proj = rs.get_module()
        assert q_proj is model.model.layers[0].self_attn.q_proj
        (full_group,) = rs.width_measurement_groups()
        n_to_prune = q_proj.out_features - q_proj.in_features
        mag = pruner.width_importance
        indices = _head_indices(pruner, q_proj, full_group, n_to_prune, mag)
        assert indices is not None
        assert indices.numel() == 16  # one KV-group: 2 heads * 8 head_dim

        naive = torch.argsort(mag(full_group))[:16]
        assert not torch.equal(indices.sort()[0], naive.sort()[0])


class TestOProjTransformPlan:
    def test_o_proj_plan_is_attention_type(self):
        model = tiny_qwen3()
        pruner = make_qwen3_pruner(model)
        attn = model.model.layers[0].self_attn
        groups = _o_proj_groups(pruner, attn)
        assert len(groups) == 1
        rs = groups[0].group.root_spec
        assert isinstance(rs, TransformRootSpec)
        plan = plan_transform_width_prune(rs, pruner.depth_importance._scorer)
        assert plan is not None
        assert isinstance(plan, UnitWidthPlan)
        assert plan.root_indices.numel() == 16


class TestRegimeBranching:
    def test_attention_width_regime_is_not_scored_by_the_aggregate(self):
        model = tiny_qwen3()
        pruner = make_qwen3_pruner(model)
        ag = _attention_group_layer0(pruner)
        assert detect_regime(ag.group) is PruneRegime.WIDTH_PARTIAL
        assert ag.importance == float("inf")
        assert ag.group.unsupported_reason == "AggregateDepthImportance cannot score head width edits"
        assert ag.group.decision is None

    def test_o_proj_head_plan_is_not_scored_by_the_aggregate(self):
        model = tiny_qwen3()
        pruner = make_qwen3_pruner(model)
        (og,) = _o_proj_groups(pruner, model.model.layers[0].self_attn)
        assert og.importance == float("inf")
        assert og.group.unsupported_reason == "AggregateDepthImportance cannot score head width edits"
        with pytest.raises(ValueError, match="cannot score head width edits"):
            pruner.step(groups=[og], n=1)

    def test_attention_leaves_the_residual_after_o_proj_prune(self):
        model = tiny_qwen3()
        pruner = make_qwen3_pruner(model)
        attn = model.model.layers[0].self_attn
        # The aggregate leaves the o_proj head plan unscored, so prune the
        # discovered group directly: it plans its width without the depth scorer.
        (o_proj,) = [g for g in dp.discover_pruning_groups(pruner) if g.get_root_module() is attn.o_proj]
        o_proj.prune()

        ag = _attention_group_layer0(pruner)
        assert detect_regime(ag.group) is PruneRegime.FULL_BRANCH

        scorer = pruner.depth_importance._scorer
        rs = ag.group.root_spec
        expected = score_d(scorer, rs)
        assert pruner.depth_importance.score_group(ag.group) == expected

        plan = rs.plan_width(scorer)
        assert plan is None


class TestPlanAttentionWidth:
    def test_plan_matches_channel_indices_helper(self):
        model = tiny_qwen3()
        pruner = make_qwen3_pruner(model)
        rs = _attention_group_layer0(pruner).group.root_spec
        mag = pruner.width_importance
        plan = rs.plan_width(mag)
        assert plan is not None
        direct = _head_indices(pruner, rs.get_module(), plan.full_group, plan.n_to_prune, mag)
        assert torch.equal(plan.root_indices, direct)


class TestDirectWidthPlan:
    """MLP (or square) paths use direct lowest_k when not attention."""

    def test_direct_lowest_k_on_mlp_if_present(self):
        model = tiny_qwen3()
        pruner = make_qwen3_pruner(model)
        mag = pruner.width_importance
        for g in pruner.get_pruning_groups():
            rs = g.group.root_spec
            if not isinstance(rs, TransformRootSpec):
                continue
            mod = rs.get_module()
            name = pruner.module_to_name.get(mod, "")
            if "mlp" not in name.lower():
                continue
            if not rs.is_dimension_changing:
                continue
            plan = plan_transform_width_prune(rs, mag)
            if plan is None:
                continue
            if plan.plan_type is TransformWidthPlanType.DIRECT:
                scores = mag(plan.full_group)
                expected = lowest_k(scores, plan.n_to_prune)
                assert plan.root_indices.tolist() == expected
                return
        pytest.skip("no dimension-changing MLP group in tiny Qwen3")


class TestPartitionRootWithOp:
    """Membership filter for imp(D) must not duplicate modules."""

    @staticmethod
    def _fake_item(mod: nn.Module):
        from types import SimpleNamespace

        return SimpleNamespace(
            dep=SimpleNamespace(target=SimpleNamespace(module=mod)),
        )

    def test_keeps_first_item_per_target_module(self):
        root = nn.Linear(4, 4)
        op = nn.Linear(4, 4)
        other = nn.Linear(4, 4)
        first_root = self._fake_item(root)
        first_op = self._fake_item(op)
        group = [
            first_root,
            first_op,
            self._fake_item(root),
            self._fake_item(op),
            self._fake_item(other),
        ]
        m2n = {root: "root", op: "block.op", other: "block.other"}
        out = partition_items(
            group, root, ["block.op"], m2n,
        )
        assert out == [first_root, first_op]


class TestHeadGeometry:
    """``head_geometry`` reads one block's head counts and refuses inconsistent ones."""

    @staticmethod
    def _geometry(widths, counts):
        layers = [nn.Linear(8, width) for width in widths]
        heads = {layer: count for layer, count in zip(layers, counts) if count is not None}
        return head_geometry(layers, heads)

    def test_reads_gqa_and_mha_blocks(self):
        assert self._geometry((32, 16, 16), (4, 2, 2)) == HeadGeometry(4, 2, 8, 2)
        assert self._geometry((32, 32, 32), (4, 4, 4)) == HeadGeometry(4, 4, 8, 1)

    @pytest.mark.parametrize("widths, counts", [
        ((), ()),                      # no projections
        ((32, 16, 16), (4, 2, None)),  # V has no head count
        ((32, 16, 16), (5, 2, 2)),     # 32 query channels do not split into 5 heads
        ((32, 16, 16), (4, 4, 4)),     # query heads are 8 wide, key/value heads 4
        ((48, 32, 32), (6, 4, 4)),     # 6 query heads over 4 key/value heads
    ])
    def test_refuses_inconsistent_blocks(self, widths, counts):
        assert self._geometry(widths, counts) is None

    def test_width_edit_cascade_refuses_inconsistent_block(self):
        q, k = nn.Linear(8, 32), nn.Linear(8, 16)
        with pytest.raises(InvalidWidthPlan, match="head geometry"):
            _attention_channel_cascade(q, None, [q, k], {q: 4}, None, (0,))
