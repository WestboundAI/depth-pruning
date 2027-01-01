# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""FX rewrites that take a pruned group out of the traced graph.

* :mod:`.branches` decides whether a pruned chain is a whole branch, and
  whether its merge or split needs a width edit.
* :mod:`.merges` repairs merges and splits that lost an operand.
* :mod:`.lone_operands` repeats what a sum or product keeps and is too small
  to take the place of its result.
* :mod:`.delete` rewires around deleted modules, erases orphaned nodes and
  splices out residual additions.
* :mod:`.writes` keeps in-place calls off the tensors that the edit made
  them share.
"""

from depth_pruning.graph.rewrite.branches import (
    is_tree_full_branch_removal,
    needs_merge_width,
    needs_split_width,
)
from depth_pruning.graph.rewrite.delete import (
    copy_graph,
    delete_unused_attrs,
    fx_rewire_and_delete,
    fx_splice_addition,
    module_purity,
    rewire_graph,
)
from depth_pruning.graph.rewrite.writes import replace_shared_writes

__all__ = [
    "copy_graph",
    "delete_unused_attrs",
    "fx_rewire_and_delete",
    "fx_splice_addition",
    "is_tree_full_branch_removal",
    "module_purity",
    "needs_merge_width",
    "needs_split_width",
    "replace_shared_writes",
    "rewire_graph",
]
