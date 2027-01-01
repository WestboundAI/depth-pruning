"""Integration tests for GQA attention head pruning.

Verifies that the head unit removes whole KV groups from a
Grouped-Query-Attention (GQA) block: each removed group drops
``heads_per_kv`` Q-heads, 1 K-head, and 1 V-head together, and the head
counts the unit reads from the narrowed widths follow for all three
projections.

These tests guard against the regression where Q-space indices
propagated verbatim through the cascade ``aten.expand`` op (because
``_GQAIndexMapping`` was not installed under ``torch.export``) and
collapsed ``k_proj.out_features`` / ``v_proj.out_features`` to 0.

A tiny Qwen3 model (1 layer, ``hidden=16``, ``n_q=4``, ``n_kv=2``,
``head_dim=8``) is used because reproducing HF's exact ``view`` /
``expand`` / ``reshape`` literal pattern is fragile when the block
is hand-written.  Constructing a real ``Qwen3ForCausalLM`` exercises
the same code path the bug was discovered in.
"""

from __future__ import annotations

import pytest
import torch
from torch import nn

import depth_pruning as dp
from tests.helpers.qwen import make_qwen3_pruner, tiny_qwen3


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _o_proj_groups(pruner: dp.DepthPruner, attn: nn.Module):
    """The discovered o_proj groups.

    The aggregate scorer leaves head width edits unscored, so the tests
    prune the discovered group directly: it plans whole KV groups with the
    pruner's width importance, as a ranked step would.
    """
    return [g for g in dp.discover_pruning_groups(pruner) if g.get_root_module() is attn.o_proj]


# ---------------------------------------------------------------------------
# Tests: prune o_proj.in_features -> remove 1 KV-group
# ---------------------------------------------------------------------------


class TestGQAOneKVGroupRemoval:
    """Pruning ``o_proj.in_features`` from 32 to 16 removes 1 KV-group.

    With ``heads_per_kv = 2`` and ``head_dim = 8``, the pruner picks
    ``n_kv_groups = 16 // (2 * 8) = 1`` -- exactly one KV-group, i.e.
    2 Q-heads + 1 K-head + 1 V-head.
    """

    @pytest.fixture
    def setup(self):
        model = tiny_qwen3()
        pruner = make_qwen3_pruner(model)
        attn = model.model.layers[0].self_attn
        # Sanity on starting shapes (matches Qwen3 GQA layout).
        assert attn.q_proj.out_features == 32
        assert attn.k_proj.out_features == 16
        assert attn.v_proj.out_features == 16
        assert attn.o_proj.in_features == 32
        return model, pruner, attn

    def test_one_kv_group_removed_shapes(self, setup):
        model, pruner, attn = setup
        groups = _o_proj_groups(pruner, attn)
        assert len(groups) == 1, "expected exactly one o_proj pruning group"

        groups[0].prune()

        # heads_per_kv=2, head_dim=8 -> 1 KV-group removal:
        # q_proj.out -= 2*8 = 16 -> 16; k/v_proj.out -= 1*8 = 8 -> 8.
        assert attn.q_proj.out_features == 16
        assert attn.k_proj.out_features == 8
        assert attn.v_proj.out_features == 8
        assert attn.o_proj.in_features == 16
        # Untouched dims stay constant.
        assert attn.q_proj.in_features == 16
        assert attn.o_proj.out_features == 16

    def test_one_kv_group_removed_head_counts(self, setup):
        model, pruner, attn = setup
        groups = _o_proj_groups(pruner, attn)
        match, unit = pruner.member_unit(pruner.module_to_name[attn.q_proj])

        groups[0].prune()

        # 4 - heads_per_kv query heads, and 2 - 1 key and value heads.
        assert unit.head_counts(pruner, match) == {attn.q_proj: 2, attn.k_proj: 1, attn.v_proj: 1}

    def test_post_prune_forward_runs(self, setup):
        model, pruner, attn = setup
        groups = _o_proj_groups(pruner, attn)

        groups[0].prune()

        with torch.no_grad():
            out = pruner.model(torch.randint(0, 100, (1, 8)))

        # logits shape must match the (unpruned) vocab + (unchanged) seq.
        logits = out.logits if hasattr(out, "logits") else out
        assert logits.shape == (1, 8, 100)

    def test_kv_not_zeroed(self, setup):
        """Regression: K/V must not collapse to ``out_features == 0``.

        Pre-fix bug: 16 Q-channels propagated verbatim onto K/V's
        16-channel range and zeroed them out (one full KV-group's
        worth of Q indices happens to cover all of K's range when
        the lowest-importance KV-group lands in the lower half).
        Post-fix: K/V shrink by ``head_dim`` per removed KV-group.
        """
        model, pruner, attn = setup
        groups = _o_proj_groups(pruner, attn)

        groups[0].prune()

        assert attn.k_proj.out_features > 0
        assert attn.v_proj.out_features > 0
