# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""Keep in-place calls off the tensors that an edit made them share.

An edit hands the uses of a removed layer to the value that the layer read.
An in-place call after the layer, such as the ReLU after a residual
addition, then writes a tensor that earlier operations still hold. The
forward values stay right, which the checks before the edit require
(:mod:`~depth_pruning.graph.addition.validation`), but autograd may have
saved the tensor, and then the next backward pass fails.
:func:`replace_shared_writes` lets such a call return a new tensor.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from torch.fx import Graph, Node

from depth_pruning.graph.ops import fresh_target

if TYPE_CHECKING:
    from depth_pruning.graph.addition.context import GraphContext


def replace_shared_writes(graph: Graph, before: GraphContext) -> bool:
    """Let an in-place call return a new tensor if this edit gave the tensor it writes an earlier use.

    *before* is the storage analysis of *graph* from before the edit. A
    write that follows no other operation than before was the model's own
    choice and stays. Nothing says which operations save a tensor, so every
    earlier use counts. A call stays in place if PyTorch has no variant
    that returns a new tensor, or if the write shows elsewhere
    (:func:`_late_readers`).

    Returns whether the graph changed. The ``inplace`` flag of a module is
    not part of it.
    """
    if not before.written:
        return False
    changed = False
    now = before.after_edit(graph)
    for writer in before.written:
        if writer not in now.written or now.uses_before_write(writer) <= before.uses_before_write(writer):
            continue
        readers = _late_readers(writer, now)
        if readers is None or not _return_new_tensor(writer, now):
            continue
        for reader in readers:
            reader.replace_input_with(writer.args[0], writer)
        changed = changed or bool(readers) or writer.op != "call_module"
        now = before.after_edit(graph)
    return changed


def _late_readers(writer: Node, storage: GraphContext) -> list[Node] | None:
    """The nodes after *writer* that read the written tensor by the name it had before.

    They must read *writer* itself once that returns a new tensor. ``None``
    if this is not enough: the write shows outside the graph, in an input,
    a parameter or a buffer, or through another view of the tensor.
    """
    root, operand = storage.root[writer], next(iter(writer.args), None)
    if storage.written[writer] != {root} or root.op in ("placeholder", "get_attr"):
        return None
    current, late = {writer}, []
    for node in storage.graph.nodes:
        if storage.order[node] <= storage.order[writer]:
            continue
        names = [n for n in node.all_input_nodes if root in storage.roots([n]) and n not in current]
        if any(name is not operand for name in names):
            return None
        if names:
            late.append(node)
        if root in storage.roots([node]):
            current.add(node)
    return late


def _return_new_tensor(writer: Node, storage: GraphContext) -> bool:
    """Make the in-place call *writer* return a new tensor, and say whether it could."""
    if writer.op == "call_module":
        module = storage.module(writer.target)
        # The flag holds for every call of the module, and another call can still need its write.
        if len(storage.call_sites[writer.target]) > 1 or not getattr(module, "inplace", False):
            return False
        module.inplace = False
    elif writer.kwargs.get("inplace") is True:
        writer.kwargs = {**writer.kwargs, "inplace": False}
    else:
        target = fresh_target(writer.target)
        if target is None:
            return False
        writer.target = target
    return True
