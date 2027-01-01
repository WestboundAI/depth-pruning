# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""Discover removable groups, rank them and apply their pruning decisions."""

from depth_pruning.pruning.group import PruningGroup
from depth_pruning.pruning.regime import PruneRegime
from depth_pruning.pruning.roots.addition import AdditionRootSpec
from depth_pruning.pruning.roots.base import RootSpec, detect_regime
from depth_pruning.pruning.roots.transform import TransformRootSpec
from depth_pruning.pruning.collection import collect_pruning_groups, ScoredGroup
from depth_pruning.pruning.importance import (
    WidthActivationImportance, DepthActivationImportance,
    BaseActivationDepthImportance, DepthAngularImportance,
    AggregateDepthImportance,
    DepthImportance,
    score_cascade_per_channel,
    score_d,
)

__all__ = [
    # Core API
    "PruningGroup",
    "RootSpec",
    "TransformRootSpec",
    "AdditionRootSpec",
    "collect_pruning_groups",
    "ScoredGroup",
    # Importance estimation
    "DepthImportance",
    "WidthActivationImportance", "DepthActivationImportance",
    "BaseActivationDepthImportance", "DepthAngularImportance",
    "AggregateDepthImportance",
    "PruneRegime",
    "detect_regime",
    "score_cascade_per_channel",
    "score_d",
]
