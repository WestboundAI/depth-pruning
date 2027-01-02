# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""Calls that name a device read it from an input of the model.

``torch.zeros(3, device=x.device)`` creates its tensor where the model runs.
A trace can write down the device of the example in its place: an export
always does, a symbolic trace where the model asks a buffer or a weight.
:func:`follow_inputs` puts ``x.device`` back, so a traced model can move.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from torch.fx import Graph, GraphModule, Node
from torch.fx.node import map_aggregate


def follow_inputs(gm: GraphModule, given: Mapping[Node, Any], device: torch.device) -> None:
    """Let each call of *gm* that names *device*, where it was traced, read the device of an input.

    *given* has the example value of each input. Of the tensors that were on
    *device*, the one with the most axes answers for the model, because a
    flag or a list of lengths can stay on the CPU. A call that names another
    device keeps it. The branches of ``torch.cond`` are graphs of their own,
    and each of them asks its own inputs.
    """
    here = ask_an_input(gm, given, device)
    if isinstance(here, Node):
        if read_from(gm.graph, here, device):
            gm.recompile()
        else:
            gm.graph.erase_node(here)
    for node in gm.graph.nodes:
        inner = gm.get_submodule(node.target) if node.op == "get_attr" and _is_module(gm, node.target) else None
        if isinstance(inner, GraphModule):
            inputs = (value for value in inner.graph.nodes if value.op == "placeholder")
            follow_inputs(inner, {value: value.meta.get("val") for value in inputs}, device)


def ask_an_input(gm: GraphModule, given: Mapping[Node, Any], device: torch.device) -> Node | torch.device:
    """A new value of *gm* that holds the device of the input that answers for the model, or *device* if none was there."""
    there = [node for node, value in given.items() if isinstance(value, torch.Tensor) and value.device == device]
    if not there:
        return device
    source = max(there, key=lambda node: given[node].dim())
    with gm.graph.inserting_after(list(given)[-1]):
        return gm.graph.call_function(getattr, (source, "device"))


def read_from(graph: Graph, here: Node, device: torch.device) -> bool:
    """Write *here* for *device* in the arguments of every call of *graph*, and return whether one had it."""
    changed = False
    for node in graph.nodes:
        if node.op not in ("call_function", "call_method", "call_module"):
            continue
        found: list[torch.device] = []

        def renamed(value: Any) -> Any:
            if isinstance(value, torch.device) and _is(value, device):
                found.append(value)
                return here
            return value

        args, kwargs = map_aggregate((node.args, node.kwargs), renamed)
        if found:
            node.args, node.kwargs, changed = args, kwargs, True
    return changed


def _is(named: torch.device, device: torch.device) -> bool:
    """Whether a tensor that is created on *named* lies on *device*. Without an index, PyTorch takes one."""
    return named.type == device.type and torch.empty(0, device=named).device == device


def _is_module(gm: GraphModule, path: str) -> bool:
    try:
        gm.get_submodule(path)
    except AttributeError:
        return False
    return True
