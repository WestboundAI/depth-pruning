# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""Give what a sum or product keeps without a branch the shape of the result.

``f(h) * gate`` without ``f`` is the gate, which may hold one value per
channel or per position. A sum or product that reads it broadcasts it
again, as in ``h + f(h) * gate``. Any other reader needs the shape that the
result had, and there the gate is repeated.
"""

from __future__ import annotations

import operator
from collections.abc import Callable, Sequence

import torch
from torch.fx import Graph, Node

from depth_pruning.graph.chain_walk import first_data_predecessor
from depth_pruning.graph.dependency import get_out_channels, out_channel_axis
from depth_pruning.graph.ops import BROADCAST_META_KEY, INPLACE_OPERATORS, broadcast_axes, tensor_rank


def repeat_lone_operands(
    graph: Graph, branch: Sequence[Node], layer: torch.nn.Module, source: Node, before: Callable[[Node], Node],
) -> bool:
    """Repeat what sums and products keep without *branch*, where it is too small for what reads the result.

    *branch* holds the calls that will go: of *layer*, then of its norms and
    activations. *before* leads from one of them, or from a reshape between
    them, to the previous one.

    The sizes come from *source*, a value that stays and has the sizes of
    what the layer reads, so the model still takes inputs of any size. Only
    the channels are a fixed number, the layer's own: a later width edit can
    narrow *source*, but not what reads the gate. Returns whether the graph
    changed.
    """
    channel_axis, channels = out_channel_axis(layer), get_out_channels(None, layer)
    changed = False
    for merge in [user for node in branch for user in node.users if BROADCAST_META_KEY in user.meta]:
        for kept in [arg for arg in merge.args if arg not in branch]:
            axes = broadcast_axes(merge, kept)
            if not axes or _broadcast_again(merge, axes):
                continue
            [node] = [arg for arg in merge.args if arg is not kept]
            reshapes = []
            while node is not branch[0]:
                if node.op != "call_module":
                    reshapes.insert(0, node)
                node = before(node)
            repeats = [1] * tensor_rank(merge)
            with graph.inserting_before(merge):
                full = _reshaped_output(graph, source, channel_axis, channels, reshapes) if reshapes else source
                for axis in sorted(axes):
                    fixed = axis == channel_axis and not reshapes
                    repeats[axis] = channels if fixed else graph.call_method("size", (full, axis))
                merge.replace_input_with(kept, graph.call_method("repeat", (kept, *repeats)))
            changed = True
    return changed


def _reshaped_output(graph: Graph, source: Node, channel_axis: int, channels: int, reshapes: Sequence[Node]) -> Node:
    """A view with the shape that the layer's output has after *reshapes*: the first channel of *source*, repeated."""
    after = -1 - channel_axis
    first = graph.call_function(operator.getitem, (source, (..., slice(0, 1), *[slice(None)] * after)))
    shape = graph.call_function(
        torch.broadcast_shapes, (graph.call_function(getattr, (first, "shape")), (channels, *[1] * after)))
    value = graph.call_method("expand", (first, shape))
    for reshape in reshapes:
        read = first_data_predecessor(reshape)
        value = graph.node_copy(reshape, lambda arg: value if arg is read else arg)
    return value


def _broadcast_again(merge: Node, axes: frozenset[int]) -> bool:
    """Whether all that reads *merge* gives the same result from a value of size 1 along *axes*, and note it there.

    Such a reader is a sum or product whose other operand has the full size,
    and which does not write its result into the smaller one.
    """
    for reader in merge.users:
        others = [arg for arg in reader.args if arg is not merge]
        if BROADCAST_META_KEY not in reader.meta or len(others) != 1:
            return False
        lacking = broadcast_axes(reader, others[0])
        if lacking is None or lacking & axes or (reader.target in INPLACE_OPERATORS and reader.args[0] is merge):
            return False
    for reader in merge.users:
        reader.meta[BROADCAST_META_KEY] = tuple(
            broadcast_axes(reader, arg) | (axes if arg is merge else frozenset()) for arg in reader.args)
    return True
