# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""Measure model size and compute savings relative to a baseline."""

from depth_pruning.utils.metrics import (
    count_ops_and_params, get_param_count,
    compute_sparsity, compute_macs_sparsity,
)

__all__ = [
    "count_ops_and_params", "get_param_count",
    "compute_sparsity", "compute_macs_sparsity",
]
