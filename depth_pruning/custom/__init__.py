# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""Declare groups of modules to prune together.

``CustomRoot`` binds module names to a region of the graph. Use
``HeadUnit`` and ``HeadScorer`` for attention edits that remove whole
heads. The core interfaces live in ``depth_pruning``.
"""

from depth_pruning.custom.declaration import CustomRoot
from depth_pruning.custom.head_scorer import HeadScorer
from depth_pruning.custom.head_unit import HeadUnit
from depth_pruning.custom.root import CustomRootSpec

__all__ = ["CustomRoot", "CustomRootSpec", "HeadScorer", "HeadUnit"]
