# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""Default weight Taylor scorers for group ranking and channel selection."""
from __future__ import annotations

from torch_pruning.pruner import importance as tp_importance

from depth_pruning.pruning.importance.depth_scorers.aggregate import AggregateDepthImportance
from depth_pruning.pruning.importance.interface import DepthImportance, WidthImportance


def default_depth_importance() -> DepthImportance:
    """Sum weight Taylor scores over removed parameters using existing gradients."""
    return AggregateDepthImportance()


def default_width_importance() -> WidthImportance:
    """Sum weight Taylor scores per channel across each dependency group."""
    return tp_importance.GroupTaylorImportance(group_reduction="sum", normalizer=None)
