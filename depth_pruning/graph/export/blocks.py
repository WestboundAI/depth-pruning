# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""Take the ``with`` blocks of an export apart, and make a layer of each at the end.

In between, every step of the model stands in one plain graph, in which two
traces can be compared and a call can be changed without asking where it is:

* :func:`unpack_blocks` writes the steps of each block into the graph that
  has the block, and notes on each step the blocks around it.
* :func:`blocks_to_layers` turns the steps of each block into a
  :class:`~depth_pruning.graph.with_blocks.WithBlock`.
"""

from __future__ import annotations

import operator
from collections.abc import Callable

import torch
from torch.fx import Graph, GraphModule, Node

from depth_pruning.graph.chain_walk import free_path
from depth_pruning.graph.ops import target_name
from depth_pruning.graph.with_blocks import BLOCKS_META_KEY, Block, WithBlock

_STACK = "nn_module_stack"


def unpack_blocks(gm: GraphModule, device: torch.device) -> None:
    """Write the steps of the blocks of *gm*, which was exported on *device*, into its own graph.

    A step gets the module that has the block as its own. ``unflatten`` would
    otherwise make a layer of some steps, and the layers of a block are its
    steps as well.
    """
    for inner in tuple(gm.children()):
        if isinstance(inner, GraphModule):
            unpack_blocks(inner, device)
    changed = False
    for node in tuple(gm.graph.nodes):
        found = _block_call(node, device)
        if found is None:
            continue
        held, args, block = found
        body, changed = gm.get_submodule(held.target), True
        branches = {name: _take_in(gm, name, branch) for name, branch in body.named_children()}
        values = dict(zip(body.graph.find_nodes(op="placeholder"), args))
        with gm.graph.inserting_before(node):
            results = gm.graph.graph_copy(body.graph, values)
        for step, copy in values.items():
            if step.op == "placeholder":
                continue
            copy.meta = {**step.meta, _STACK: node.meta.get(_STACK),
                         BLOCKS_META_KEY: (block, *step.meta.get(BLOCKS_META_KEY, ()))}
            if step.op == "get_attr":  # a branch of torch.cond
                copy.target = branches[step.target]
        for part in tuple(node.users):  # A block returns a tuple.
            part.replace_all_uses_with(results[part.args[1]])
            gm.graph.erase_node(part)
        gm.graph.erase_node(node)
        if not held.users:
            _erase_graph(gm, held)
    if changed:
        gm.recompile()


def _block_call(node: Node, device: torch.device) -> tuple[Node, tuple, Block] | None:
    """The steps of the block that *node* calls, what they read, and the block. Or ``None``."""
    name = target_name(node) if node.op == "call_function" else ""
    if name == "wrap_with_set_grad_enabled":
        gradients, body, *args = node.args
        return body, tuple(args), Block(gradients=gradients)
    if name == "wrap_with_autocast":
        kind, dtype, enabled, cache_enabled, body, *args = node.args
        kind = None if kind == device.type else kind
        return body, tuple(args), Block(autocast=(kind, dtype if enabled else None, enabled, cache_enabled))
    return None


def _take_in(gm: GraphModule, name: str, graph: GraphModule) -> str:
    """Give *gm* the *graph*, a branch of a block, and return its name there."""
    while hasattr(gm, name):
        name = f"{name}_"
    gm.add_submodule(name, graph)
    return name


def _erase_graph(gm: GraphModule, held: Node) -> None:
    """Erase *held*, which nobody reads, and the graph that it reads if no other node does."""
    gm.graph.erase_node(held)
    if not gm.graph.find_nodes(op="get_attr", target=held.target):
        gm.delete_submodule(held.target)


def blocks_to_layers(gm: GraphModule, place: Callable[[Node], Node | torch.device]) -> None:
    """Make a layer of the steps of each block in *gm*, the innermost blocks first. The caller recompiles *gm*.

    *place* tells a block that switches autocast where the model runs.
    """
    while True:
        around = {node: node.meta[BLOCKS_META_KEY] for node in gm.graph.nodes if node.meta.get(BLOCKS_META_KEY)}
        depth = max(map(len, around.values()), default=0)
        if not depth:
            break
        steps: dict[Block, list[Node]] = {}
        for node, blocks in around.items():
            if len(blocks) == depth:
                steps.setdefault(blocks[-1], []).append(node)
        for block, inside in steps.items():
            _enclose(gm, block, inside, place)
    for node in gm.graph.nodes:
        node.meta.pop(BLOCKS_META_KEY, None)


def _enclose(gm: GraphModule, block: Block, steps: list[Node],
             place: Callable[[Node], Node | torch.device]) -> None:
    """Turn *steps*, which stand in a row, into the layer for *block*."""
    inside, body, values = set(steps), Graph(), {}
    for step in steps:
        for value in step.all_input_nodes:
            if value not in inside and value not in values:
                values[value] = body.placeholder(value.name)
    args = tuple(values)
    for step in steps:
        values[step] = body.node_copy(step, values.__getitem__)
        values[step].meta.pop(BLOCKS_META_KEY)
    results = [step for step in steps if not inside.issuperset(step.users)]
    body.output(tuple(values[step] for step in results))

    stack = _common_stack(steps)
    path = free_path(gm, next(reversed(stack.values()))[0] if stack else None, "with_block")
    gm.add_submodule(path, WithBlock(GraphModule(gm, body), gradients=block.gradients, autocast=block.autocast))
    around = {_STACK: stack, BLOCKS_META_KEY: steps[0].meta[BLOCKS_META_KEY][:-1]}
    with gm.graph.inserting_before(steps[-1].next):
        call = gm.graph.call_module(path, args)
        call.meta = {**around, "val": tuple(step.meta.get("val") for step in results)}
        for number, step in enumerate(results):
            part = gm.graph.call_function(operator.getitem, (call, number))
            part.meta = {**step.meta, **around}
            step.replace_all_uses_with(part, delete_user_cb=lambda user: user not in inside)
    for step in reversed(steps):
        if step.op == "get_attr":
            _erase_graph(gm, step)
        else:
            gm.graph.erase_node(step)
    if block.autocast is not None and block.autocast[0] is None:
        call.kwargs = {"device": place(call)}


def _common_stack(steps: list[Node]) -> dict:
    """The modules that all *steps* belong to, as an export notes them on a step."""
    common: list[tuple] = []
    for entries in zip(*((step.meta.get(_STACK) or {}).items() for step in steps)):
        if any(entry != entries[0] for entry in entries):
            break
        common.append(entries[0])
    return dict(common)
