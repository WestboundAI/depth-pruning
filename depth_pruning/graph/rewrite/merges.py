# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""Repair merges and splits after a pruned branch is removed.

Merges lose the operands whose whole branch went
(:func:`detach_from_merge_nodes`) and collapse once trivial
(:func:`simplify_merge_nodes`). List splits drop the sizes of the chunks
that went (:func:`live_split_chunks`, :func:`update_split_args`).
"""

from __future__ import annotations

import operator
from collections.abc import Iterable

from torch.fx import Graph, GraphModule, Node

from depth_pruning.graph.merge_handlers import (
    ElementWiseHandler,
    _node_channel_width,
    get_handler_for_target,
)
from depth_pruning.graph.ops import CHUNK_TARGETS, SPLIT_TARGETS


def detach_from_merge_nodes(
    node: Node, full_removals: dict[Node, set[Node]],
) -> None:
    """Remove *node* from the merges where its whole branch goes.

    *full_removals* maps each merge to the pruned operands whose branch
    is **fully removed**; the matching :class:`MergeOpHandler` detaches
    them.  For partial removals the standard ``replace_all_uses_with``
    redirect preserves the surviving branch prefix as the new merge input.
    """
    for user in list(node.users.keys()):
        if node in full_removals.get(user, ()):
            get_handler_for_target(user.target).detach_input(user, node)


_UNKNOWN_CHUNK = object()


def live_split_chunks(graph: Graph) -> dict[Node, dict[Node, object]]:
    """Map each split/chunk node to its live users and the chunk each reads.

    A user that is not ``getitem`` with a plain non-negative index reads
    ``_UNKNOWN_CHUNK``.  Unused ``getitem`` nodes are left out, so dead
    code removed later is not mistaken for a pruned chunk.
    """
    record: dict[Node, dict[Node, object]] = {}
    for node in graph.nodes:
        if node.op != "call_function" or node.target not in SPLIT_TARGETS:
            continue
        chunks: dict[Node, object] = {}
        for user in node.users:
            if (
                user.op == "call_function"
                and user.target is operator.getitem
                and type(user.args[1]) is int
                and user.args[1] >= 0
            ):
                if user.users:
                    chunks[user] = user.args[1]
            else:
                chunks[user] = _UNKNOWN_CHUNK
        record[node] = chunks
    return record


def update_split_args(
    traced: GraphModule,
    before: dict[Node, dict[Node, object]],
) -> None:
    """Drop the sizes of the chunks this edit removed from list splits.

    *before* is :func:`live_split_chunks` from before the edit.  A split
    whose live chunks did not change is left alone, whatever its unused
    chunks.  When a full-branch width edit cut a removed chunk's channels
    upstream (see :func:`needs_split_width`), its size is dropped and the
    surviving ``getitem`` indices are renumbered.  The new sizes must sum
    to the input's live width; otherwise this raises, so the caller's
    transaction rolls the edit back instead of leaving a broken split.
    ``chunk`` and an integer split size need no rewrite: the forward
    check after a width edit validates them.
    """
    for node in traced.graph.nodes:
        chunks = before.get(node)
        if chunks is None:
            continue
        live = {chunk for user, chunk in chunks.items() if user in node.users}
        removed = {chunk for user, chunk in chunks.items() if user not in node.users} - live
        if not removed:
            continue
        if node.target in CHUNK_TARGETS:
            continue
        sizes_arg = node.args[1] if len(node.args) > 1 else None
        if isinstance(sizes_arg, int):
            continue
        if (
            not isinstance(sizes_arg, (list, tuple))
            or not all(type(size) is int for size in sizes_arg)
            or _UNKNOWN_CHUNK in chunks.values()
        ):
            raise RuntimeError(
                f"Cannot update split {node.name!r} after removing a chunk: its "
                "sizes or chunk indices are not plain integers."
            )
        sizes = list(sizes_arg)
        width = _node_channel_width(traced, node.args[0])
        if width == sum(sizes):
            continue
        kept = [i for i in range(len(sizes)) if i not in removed]
        new_sizes = [sizes[i] for i in kept]
        if not new_sizes or width is None or sum(new_sizes) != width:
            raise RuntimeError(
                f"Cannot update split {node.name!r}: removing chunks {sorted(removed)} "
                f"of sizes {sizes} leaves {sum(new_sizes)} channels, but the input "
                f"has {width}."
            )
        old_to_new = {old: new for new, old in enumerate(kept)}
        readers = [user for user in node.users if user.target is operator.getitem]
        if len(readers) != len(node.users) or any(
            type(user.args[1]) is not int or user.args[1] not in old_to_new
            for user in readers
        ):
            raise RuntimeError(
                f"Cannot update split {node.name!r}: a surviving user does not "
                "read one of the kept chunks."
            )
        node.args = (node.args[0], new_sizes, *node.args[2:])
        for user in readers:
            user.args = (user.args[0], old_to_new[user.args[1]])


def is_self_merge(node: Node) -> bool:
    """An element-wise merge whose two operands are the same node."""
    return (
        node.op == "call_function"
        and isinstance(get_handler_for_target(node.target), ElementWiseHandler)
        and len(node.args) >= 2
        and isinstance(node.args[0], Node)
        and node.args[0] is node.args[1]
    )


def simplify_merge_nodes(
    graph: Graph,
    keep: Iterable[Node] = (),
) -> None:
    """Simplify merge-type ``call_function`` nodes that became trivial.

    Dispatches to :meth:`MergeOpHandler.simplify` for each registered
    handler.  Typical simplifications:

    * **add(x, x) / mul(x, x) -> x** -- both operands are the same node.
    * **cat([x], dim=...) -> x** -- single-element concatenation list.
    * **cat([..., x, x, ...]) -> cat([..., x, ...])** -- duplicate input
      branches folded losslessly into dense conv/linear consumers (see
      :meth:`CatHandler._fold_duplicate_branches`).  Because the residual
      ``add`` that creates the duplicate is visited before the ``cat`` in
      topological order, a single pass handles both.

    Nodes in *keep* are left alone: element-wise merges whose operands
    were already one node before the prune compute ``x op x`` in the
    model itself, like an l2norm's ``x * x``, and collapsing them to
    ``x`` would change the result.
    """
    keep = set(keep)
    for node in list(graph.nodes):
        if node.op != "call_function" or node in keep:
            continue
        handler = get_handler_for_target(node.target)
        if handler is not None:
            handler.simplify(node, graph)
