# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""Describe how each kind of pruning group is discovered and removed.

Addition groups claim their members first when enabled. Declared custom
roots follow, then eligible transform layers. A root's live regime
determines which operations and channels a removal affects.
"""

from depth_pruning.pruning.roots.addition import AdditionRootSpec
from depth_pruning.pruning.roots.base import RootSpec, build_out_channel_cascade, detect_regime
from depth_pruning.pruning.roots.transform import TransformRootSpec

__all__ = [
    "AdditionRootSpec",
    "RootSpec",
    "TransformRootSpec",
    "build_out_channel_cascade",
    "detect_regime",
]
