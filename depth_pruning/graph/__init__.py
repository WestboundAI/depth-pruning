# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""Trace models, track channel dependencies and rewrite FX graphs after pruning."""

from depth_pruning.graph.dependency import (
    DepGraphHelper,
    DependencyDirection,
    get_out_channels,
)
from depth_pruning.graph.fx_grouping import FxGroupBuilder
from depth_pruning.graph.rewrite.branches import is_tree_full_branch_removal
from depth_pruning.graph.rewrite.delete import fx_rewire_and_delete
from depth_pruning.graph.cat_ancestors import (
    CatAncestorGroup,
    walk_to_ancestors,
    resolve_representative,
    analyze_cat_predecessor,
)
from depth_pruning.graph.graph_builder import GraphBuilder
from depth_pruning.graph.export.builder import DynamoGraphBuilder

__all__ = [
    # Dependency-graph helpers
    "DepGraphHelper", "DependencyDirection",
    # FX group builder
    "FxGroupBuilder",
    # Graph builders
    "GraphBuilder",
    "DynamoGraphBuilder",
    # FX rewiring
    "fx_rewire_and_delete",
    "is_tree_full_branch_removal",
    # Cat-ancestor analysis
    "CatAncestorGroup",
    "get_out_channels",
    "walk_to_ancestors",
    "resolve_representative",
    "analyze_cat_predecessor",
]
