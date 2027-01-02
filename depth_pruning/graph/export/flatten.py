# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""Inline the module hierarchy of an unflattened export into one flat FX graph.

The flat graph keeps the model's transform, norm, activation and dropout
modules as ``call_module`` leaves, so pruning sees the user's modules, and
inlines everything else.
"""

from __future__ import annotations

import operator
import re
from typing import Any

import torch
from torch import nn
from torch.fx import Graph, GraphModule, Node
from torch.nn import Module

from depth_pruning._types import is_training_only
from depth_pruning.graph.ops import leaves
from depth_pruning.graph.second_trace import SEEN_META_KEY, seen_of_layer

_LATER_CALL = re.compile(r"@\d+")
"""What ``unflatten`` adds to a module's name for a later call that computes something else."""


def flatten_module_graph(
    uf_module: GraphModule,
    original_model: Module,
    *,
    strip_prefix: str = "",
    leaf_types: tuple[type, ...] = (nn.Linear, nn.modules.conv._ConvNd),
) -> GraphModule:
    """Recursively inline hierarchical sub-graphs into a single flat graph.

    Parameters
    ----------
    uf_module:
        The ``UnflattenedModule`` produced by ``torch.export.unflatten()``.
    original_model:
        The user's original ``nn.Module`` -- used to back the resulting
        ``GraphModule`` so that ``named_modules()`` returns the real
        module types (not ``InterpreterModule`` wrappers).
    strip_prefix:
        If non-empty, strip this prefix from all ``call_module`` targets.
        Used when the export went through the output wrapper which
        adds a ``model.`` prefix.
    leaf_types:
        Module types kept as ``call_module`` leaves.  A module of these
        types stays a leaf only when its unflattened graph takes one
        input and returns one value (see :func:`_should_inline`);
        otherwise it is inlined.  Derived from ``transform_types`` in
        practice -- the same types that are pruning group roots and
        that Torch-Pruning needs to see via forward hooks.

    Returns
    -------
    A flat ``GraphModule`` whose ``call_module`` targets are
    fully-qualified names matching *original_model*'s hierarchy.
    """
    flat_graph = Graph()
    node_map: dict[int, Node] = {}  # id(old_node) -> new_node

    # Seed: root-level placeholders
    for node in uf_module.graph.nodes:
        if node.op == "placeholder":
            new_ph = flat_graph.placeholder(node.name)
            new_ph.meta = _strip_meta_module_stack(
                dict(node.meta), strip_prefix,
            )
            node_map[id(node)] = new_ph

    multi_output: dict[int, list[Node]] = {}
    lent: list[tuple[Module, str]] = []
    flat_gm = None

    try:
        # Recursively inline
        out_nodes = _inline_subgraph(
            uf_module, "", flat_graph, node_map, strip_prefix,
            original_model, multi_output, leaf_types, lent,
        )

        # Output
        if out_nodes:
            out = flat_graph.output(out_nodes[0] if len(out_nodes) == 1 else tuple(out_nodes))
            result = uf_module.graph.output_node()
            if len(leaves(out)) == len(leaves(result)):
                out.meta = dict(result.meta)

        flat_graph.lint()
        flat_gm = GraphModule(original_model, flat_graph)
        return flat_gm
    finally:  # The graph module has its own references, except in the modules that it shares.
        shared = set() if flat_gm is None else set(flat_gm.modules())
        for parent, name in lent:
            if parent not in shared:
                delattr(parent, name)


def _inline_subgraph(
    module: Module,
    prefix: str,
    flat_graph: Graph,
    node_map: dict[int, Node],
    strip_prefix: str,
    original_model: Module,
    multi_output: dict[int, list[Node]],
    leaf_types: tuple[type, ...],
    lent: list[tuple[Module, str]],
) -> list[Node]:
    """Recursively inline *module*'s graph into *flat_graph*.

    Returns the flat-graph nodes corresponding to the sub-graph's outputs.

    *multi_output* tracks inlined modules that returned multiple values
    so that downstream ``operator.getitem`` nodes can be resolved
    directly to the correct result node. *lent* collects what
    *original_model* gets for the graph (:func:`_ensure_attr_on_original`).
    """
    graph = module.graph
    results: list[Node] = []

    for node in graph.nodes:
        if node.op == "placeholder":
            continue

        if node.op == "output":
            out_arg = node.args[0]
            if isinstance(out_arg, (tuple, list)):
                results = [
                    node_map[id(a)] if isinstance(a, Node) else a
                    for a in out_arg
                ]
            elif isinstance(out_arg, Node):
                results = [node_map[id(out_arg)]]
            continue

        new_args = _remap_args(node.args, node_map)
        new_kwargs = _remap_kwargs(node.kwargs, node_map)

        if node.op == "call_module":
            fqn = f"{prefix}.{node.target}" if prefix else node.target

            child_mod = module
            for part in node.target.split("."):
                child_mod = getattr(child_mod, part)

            target = _own_name(_strip(fqn, strip_prefix), original_model)
            if _should_inline(child_mod, original_model, target, leaf_types):
                child_phs = [
                    n for n in child_mod.graph.nodes if n.op == "placeholder"
                ]
                input_args = (
                    new_args if isinstance(new_args, (tuple, list)) else (new_args,)
                )
                for ph, inp in zip(child_phs, input_args):
                    if isinstance(inp, Node):
                        node_map[id(ph)] = inp

                child_results = _inline_subgraph(
                    child_mod, fqn, flat_graph, node_map, strip_prefix,
                    original_model, multi_output, leaf_types, lent,
                )
                if len(child_results) > 1:
                    multi_output[id(node)] = child_results
                    node_map[id(node)] = child_results[0]
                elif child_results:
                    node_map[id(node)] = child_results[0]
            else:
                new_node = flat_graph.call_module(target, new_args, new_kwargs)
                new_node.meta = _strip_meta_module_stack(
                    dict(node.meta), strip_prefix,
                )
                new_node.meta[SEEN_META_KEY] = seen_of_layer(child_mod.graph)
                node_map[id(node)] = new_node

        elif node.op == "call_function":
            if (
                node.target is operator.getitem
                and isinstance(node.args[0], Node)
                and id(node.args[0]) in multi_output
            ):
                idx = node.args[1]
                results_list = multi_output[id(node.args[0])]
                if isinstance(idx, int) and idx < len(results_list):
                    node_map[id(node)] = results_list[idx]
                    continue

            new_node = flat_graph.call_function(
                node.target, new_args, new_kwargs,
            )
            new_node.meta = _strip_meta_module_stack(
                dict(node.meta), strip_prefix,
            )
            node_map[id(node)] = new_node

        elif node.op == "get_attr":
            fqn = f"{prefix}.{node.target}" if prefix else node.target
            target = _ensure_attr_on_original(
                module, node.target, original_model, _strip(fqn, strip_prefix), lent,
            )
            new_node = flat_graph.get_attr(target)
            new_node.meta = _strip_meta_module_stack(
                dict(node.meta), strip_prefix,
            )
            node_map[id(node)] = new_node

    return results


def _own_name(name: str, original_model: Module) -> str:
    """The module of *original_model* to call where ``unflatten`` calls *name*.

    A later call that computes something else has a name of its own, such as
    ``path@1``, which the model does not know. A layer that works only in
    training hands its input on in every call, so all of them call the layer
    itself.
    """
    own = _LATER_CALL.sub("", name)
    if own == name:
        return name
    try:
        return own if is_training_only(original_model.get_submodule(own)) else name
    except AttributeError:
        return name


def _should_inline(
    child_mod: Module,
    original_model: Module,
    target: str,
    leaf_types: tuple[type, ...],
) -> bool:
    """Decide whether *child_mod* should be inlined into the flat graph.

    Only modules whose type matches *leaf_types* are kept as
    ``call_module`` leaves.  Everything else is inlined so that
    ``torch.export``'s decomposition mismatches don't break forward.

    A module is forced-inlined when its InterpreterModule returns
    multiple values (e.g. ``Qwen3RMSNorm`` whose intermediate
    ``to(float32)`` is fused by ``unflatten`` into the norm's scope,
    producing a 2-element output tuple), or when it does not take
    exactly one input.  A kept leaf runs the original module on the
    unflattened call site's arguments, which follow ``unflatten``'s
    input order rather than the module's signature: the gated norm
    ``Qwen3_5RMSNormGated(hidden_states, gate)`` would receive
    ``(gate, hidden_states)``.
    """
    if not hasattr(child_mod, "graph"):
        return False
    if any(n.op == "call_module" for n in child_mod.graph.nodes):
        return True
    if sum(n.op == "placeholder" for n in child_mod.graph.nodes) != 1:
        return True

    for n in child_mod.graph.nodes:
        if n.op == "output":
            out = n.args[0]
            if isinstance(out, (tuple, list)) and len(out) > 1:
                return True
            break

    try:
        orig_mod = original_model
        for part in target.split("."):
            orig_mod = getattr(orig_mod, part)
    except AttributeError:
        return True

    return not isinstance(orig_mod, leaf_types)


def _ensure_attr_on_original(
    interpreter_mod: Module,
    attr_target: str,
    original_model: Module,
    flat_target: str,
    lent: list[tuple[Module, str]],
) -> str:
    """Lend the original model an attribute of an InterpreterModule
    that it doesn't have, and return its name there.

    During ``torch.export`` + ``unflatten``, InterpreterModules may
    acquire attributes (sub-modules, lifted tensors, constants) that
    don't exist on the original model.  When these modules are inlined,
    the flat graph's ``get_attr`` nodes reference these attributes via
    the original model.  This helper ensures they're present, and adds
    them to *lent*, so that the model can be left as it was.

    A graph that the export made, such as the steps of a ``with`` block,
    is never the model's own.  If the model has something of that name,
    left from an earlier export, the graph gets another name.
    """
    src = interpreter_mod
    for part in attr_target.split("."):
        src = getattr(src, part, None)
        if src is None:
            return flat_target

    *path, name = flat_target.split(".")
    parent = original_model
    for part in path:
        parent = getattr(parent, part, None)
        if parent is None:
            return flat_target

    while isinstance(src, GraphModule) and getattr(parent, name, src) is not src:
        name = f"{name}_"
    if not hasattr(parent, name):
        if isinstance(src, torch.Tensor):
            parent.register_buffer(name, src)
        elif isinstance(src, Module):
            parent.add_module(name, src)
        else:
            setattr(parent, name, src)
        lent.append((parent, name))
    return ".".join((*path, name))


def _strip(name: str, prefix: str) -> str:
    if prefix and name.startswith(prefix):
        name = name[len(prefix):]
        if name.startswith("."):
            name = name[1:]
    return name


def _strip_meta_module_stack(meta: dict, strip_prefix: str) -> dict:
    """Return a copy of *meta* with ``nn_module_stack`` FQNs prefix-stripped.

    The output wrapper adds a ``model.`` prefix to every FQN that
    ``torch.export`` records in ``nn_module_stack``.  After the flatten
    pass strips that same prefix from ``call_module`` targets we must
    strip it from the meta as well, otherwise downstream consumers
    (e.g. :func:`depth_pruning.graph.chain_walk.innermost_stack_fqn`)
    resolve to FQNs that no longer exist in the flat module hierarchy.

    ``meta`` is returned unchanged when ``strip_prefix`` is empty or
    when ``nn_module_stack`` is absent / malformed.
    """
    if not strip_prefix or not meta:
        return meta
    stack = meta.get("nn_module_stack")
    if not stack:
        return meta
    new_stack = {}
    mutated = False
    for k, v in stack.items():
        if isinstance(v, tuple) and v and isinstance(v[0], str):
            stripped = _strip(v[0], strip_prefix)
            if stripped != v[0]:
                mutated = True
            new_stack[k] = (stripped,) + v[1:]
        else:
            new_stack[k] = v
    if not mutated:
        return meta
    new_meta = dict(meta)
    new_meta["nn_module_stack"] = new_stack
    return new_meta


def _remap_args(args: Any, node_map: dict[int, Node]) -> Any:
    if isinstance(args, Node):
        return node_map.get(id(args), args)
    if isinstance(args, (tuple, list)):
        cls = type(args)
        return cls(_remap_args(a, node_map) for a in args)
    return args


def _remap_kwargs(kwargs: dict, node_map: dict[int, Node]) -> dict:
    return {
        k: node_map[id(v)] if isinstance(v, Node) else v
        for k, v in kwargs.items()
    }
