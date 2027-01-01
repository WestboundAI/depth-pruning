# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""Measure parameter counts, estimated multiply-accumulates (MACs) and relative savings."""

from __future__ import annotations

import torch
from torch.nn import Module


def count_ops_and_params(
    model: Module, example_inputs: torch.Tensor,
) -> tuple[float, int]:
    """Return Torch-Pruning's estimated MACs and total parameter count, including frozen weights.

    The counter uses hooks on supported modules. Inlined operations can
    go uncounted after tracing. It divides by the first positional input's
    batch size, or reports the batch total for keyword-only inputs.
    """
    from torch_pruning.utils import count_ops_and_params as _tp_count
    return _tp_count(model, example_inputs)


def get_param_count(model: Module) -> int:
    """Count trainable parameters only."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def compute_sparsity(current_params: int, baseline_params: int) -> float:
    """Return the fraction of baseline parameters removed, or zero for a nonpositive baseline."""
    if baseline_params <= 0:
        return 0.0
    return 1 - (current_params / baseline_params)


def compute_macs_sparsity(current_macs: float, baseline_macs: float) -> float:
    """Return the fraction of baseline MACs saved, or zero for a nonpositive baseline."""
    if baseline_macs <= 0:
        return 0.0
    return 1 - (current_macs / baseline_macs)
