"""Pruning-aware scorers count each RMSNorm weight once, however many channels it serves.

A norm shared by every head of a projection repeats each weight on the
reduced axis once per head, so its mass is split among the copies; a norm
as wide as the axis scatters one to one.
"""

from __future__ import annotations

import pytest
import torch
import torch_pruning as tp
from torch import nn

from depth_pruning.pruning.importance.width_scorers.tp_adapter.reduce import (
    _RmsnormContribution,
    _rmsnorm_per_weight_imp,
    _scatter_rmsnorm,
)


class TestRmsnormScatter:
    """Qwen head-shared norm vs Llama full-width norm."""

    def test_per_weight_imp_length_matches_weight(self):
        layer = nn.RMSNorm(128)
        layer.weight.data.fill_(0.5)
        imp = _rmsnorm_per_weight_imp(
            tp.importance.GroupMagnitudeImportance(p=2), layer,
        )
        assert imp is not None
        assert imp.numel() == 128

    def test_qwen_head_shared_no_overcount_in_sum(self):
        """weight_dim=128, Q axis=16*128 → divide by 16."""
        head_dim, heads = 128, 16
        per_w = torch.ones(head_dim, dtype=torch.float32)
        row = _RmsnormContribution(per_weight_imp=per_w, head_dim=head_dim)
        reduced = torch.zeros(heads * head_dim)
        _scatter_rmsnorm(reduced, row)
        assert reduced.sum().item() == pytest.approx(float(head_dim))

    def test_llama_one_to_one_no_head_scaling(self):
        """weight_dim == reduced size (e.g. hidden_size norm): no / n_heads."""
        hidden = 64
        per_w = torch.arange(hidden, dtype=torch.float32)
        row = _RmsnormContribution(per_weight_imp=per_w, head_dim=hidden)
        reduced = torch.zeros(hidden)
        _scatter_rmsnorm(reduced, row)
        assert torch.equal(reduced, per_w)
