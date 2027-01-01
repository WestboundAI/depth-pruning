# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""Layers that read a tensor through ``detach``, as the dependency graph has to see them.

Torch-Pruning follows autograd history, and a detached tensor has none.
Its trace ends there, so a layer that reads the tensor behind the detach
would miss every cascade that narrows it. :func:`attach_layer_reads`
gives the trace a graph in which such a layer reads a copy that keeps the
history.

:func:`find_layer_reads` tries which readers are such layers, rather than
inferring it: the example call runs once more with twice the channels
behind each detach, and a layer that fails on them reads them. Every
other reader keeps the detach, such as an output, a gate averaged over
the channels, a learned scale or a layer over the positions. It runs on
any number of channels, so no cascade has to reach it.
"""

from __future__ import annotations

import copy
import logging
import warnings
from collections.abc import Iterator
from typing import Any, NamedTuple

import torch
from torch import nn
from torch.fx import GraphModule, Interpreter, Node
from torch.fx.node import map_arg
from torch.utils._pytree import tree_map

from depth_pruning.graph.dependency import out_channel_axis
from depth_pruning.graph.ops import target_name
from depth_pruning.utils.example_run import interpret_example

logger = logging.getLogger(__name__)


def _is_detach(node: Node) -> bool:
    """A method, a function or an exported operation."""
    return node.op in ("call_function", "call_method") and target_name(node) == "detach"


def _makes_channels(module: nn.Module) -> bool:
    """Whether *module* has a weight matrix. A norm or an activation with weights passes on the channels it reads."""
    return any(parameter.dim() > 1 for parameter in module.parameters())


def _shapes(value: Any) -> Any:
    """*value* with the shape in place of each tensor."""
    return tree_map(lambda leaf: leaf.shape if isinstance(leaf, torch.Tensor) else leaf, value)


class _Trial(NamedTuple):
    """Twice the channels on the way to *detach*, or, with *user*, in what that user reads from it."""

    detach: Node
    user: Node | None = None


class _LayerReads(Interpreter):
    """Run a graph, and the part around each ``detach`` again with twice the channels.

    The layers ahead of a detach put out their channels twice, which shows
    the axis that holds them in the detached tensor. Each user of the
    detach then reads that tensor, and the operations behind it follow
    until one returns what it returns without the extra channels. A layer
    that fails before that reads them: its user goes to :attr:`found`.
    """

    def __init__(self, gm: GraphModule, detaches: list[Node]) -> None:
        super().__init__(gm)
        self.found: dict[Node, list[Node]] = {}
        self._tried: dict[Node, dict[_Trial, Any]] = {}
        self._layers_ahead: dict[Node, list[Node]] = {}
        self._between: dict[Node, set[Node]] = {}
        for detach in detaches:
            self._between[detach] = between = {detach}
            stack = list(detach.all_input_nodes)
            while stack:
                node = stack.pop()
                if node in between:
                    continue
                if node.op == "call_module" and _makes_channels(self.fetch_attr(node.target)):
                    self._layers_ahead.setdefault(node, []).append(detach)
                else:
                    between.add(node)
                    stack.extend(node.all_input_nodes)

    def _holds_weights(self, node: Node) -> bool:
        """A module with parameters or buffers, or an operation that reads a parameter."""
        if node.op == "call_module":
            module = self.fetch_attr(node.target)
            return any(True for _ in module.parameters()) or any(True for _ in module.buffers())
        return any(operand.op == "get_attr" and isinstance(self.fetch_attr(operand.target), nn.Parameter)
                   for operand in node.all_input_nodes)

    def run_node(self, node: Node) -> Any:
        result = super().run_node(node)
        tried = {trial: value for trial in self._trials(node)
                 if (value := self._again(node, trial, result)) is not None}
        for detach in self._layers_ahead.get(node, ()):
            if isinstance(result, torch.Tensor):
                tried[_Trial(detach)] = torch.cat([result, result], out_channel_axis(self.fetch_attr(node.target)))
        if _Trial(node) in tried:
            doubled = tried.pop(_Trial(node))
            tried.update({_Trial(node, user): doubled for user in node.users})
        self._tried[node] = tried
        for operand in self.user_to_last_uses.get(node, ()):
            self._tried.pop(operand, None)
        return result

    def _trials(self, node: Node) -> Iterator[_Trial]:
        """The trials that reach *node* through one of its operands."""
        if node.op == "output":
            return
        for trial in {trial: None for operand in node.all_input_nodes for trial in self._tried.get(operand, ())
                      if operand is not trial.detach or node is trial.user}:
            if trial.user is None and node in self._between[trial.detach]:
                yield trial
            elif trial.user is not None and trial.user not in self.found.get(trial.detach, ()):
                yield trial

    def _again(self, node: Node, trial: _Trial, result: Any) -> Any:
        """What *node* returns in *trial*, or ``None`` where that has the shape of its *result*."""
        def value(operand: Node) -> Any:
            if operand is trial.detach and node is not trial.user:
                return self.env[operand]
            return self._tried.get(operand, {}).get(trial, self.env[operand])

        args, kwargs = map_arg(node.args, value), map_arg(node.kwargs, value)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                if node.op == "call_module":
                    again = self.fetch_attr(node.target).forward(*args, **kwargs)   # without the hooks on it
                else:
                    again = getattr(self, node.op)(node.target, args, kwargs)
        except Exception:
            if trial.user is not None and self._holds_weights(node):
                self.found.setdefault(trial.detach, []).append(trial.user)
                return None
            again = self._widened(result, [(self.env[operand], value(operand)) for operand in node.all_input_nodes])
        return None if again is None or _shapes(again) == _shapes(result) else again

    @staticmethod
    def _widened(result: Any, operands: list[tuple[Any, Any]]) -> Any:
        """*result* with more channels, for an operation that fails on them although it has no weights to cut.

        It merges them with a tensor of the old width, which the same prune
        cuts, or splits them at fixed sizes. ``None`` when *result* does not
        hold the channels on the axis where the wider operand has them.
        """
        parts = result if isinstance(result, (tuple, list)) else (result,)
        for before, after in operands:
            if not all(isinstance(tensor, torch.Tensor) for tensor in (before, after, *parts)):
                continue
            for axis in range(-1, -1 - min(tensor.dim() for tensor in (before, *parts)), -1):
                old, new = before.shape[axis], after.shape[axis]
                if old != new and sum(part.shape[axis] for part in parts) == old > 0:
                    wider = tuple(torch.cat([part] * -(-new // old), axis).narrow(axis, 0, part.shape[axis] * new // old)
                                  for part in parts)
                    return wider if parts is result else wider[0]
        return None


def find_layer_reads(gm: GraphModule, example_call: tuple[tuple, dict]) -> dict[str, tuple[str, ...]]:
    """Each ``detach`` of *gm* that a layer reads the channels of, with the users through which layers do.

    Runs *gm* once on *example_call*, and only when the graph has a detach.
    Nodes go by name, so the result holds for a copy of the graph.
    """
    detaches = [node for node in gm.graph.nodes if _is_detach(node)]
    if not detaches:
        return {}
    reads = _LayerReads(gm, detaches)
    try:
        interpret_example(reads, example_call)
    except Exception as exc:
        logger.warning("Could not look for the layers behind a detach on the example call: %s", exc)
        return {}
    return {detach.name: tuple(user.name for user in users) for detach, users in reads.found.items()}


def attach_layer_reads(gm: GraphModule, reads: dict[str, tuple[str, ...]]) -> GraphModule:
    """*gm* as Torch-Pruning should trace it: each layer behind a ``detach`` reads a copy with history.

    *reads* is what :func:`find_layer_reads` found. Returns *gm* itself when
    that is nothing. Otherwise the result is a module with its own graph and
    the submodules and parameters of *gm*, which stays as it is and keeps
    its detach.
    """
    if not reads:
        return gm
    graph = copy.deepcopy(gm.graph)
    nodes = {node.name: node for node in graph.nodes}
    for detach, users in reads.items():
        with graph.inserting_after(nodes[detach]):
            attached = graph.call_function(torch.clone, (nodes[detach].all_input_nodes[0],))
        for user in users:
            nodes[user].replace_input_with(nodes[detach], attached)
    for node in list(graph.nodes):
        # The clone can now have a gradient history. Clearing requires_grad
        # on a non-leaf would fail, and the original detach already disabled it.
        if node.op == "call_method" and node.target == "requires_grad_" and False in (*node.args[1:], *node.kwargs.values()):
            node.replace_all_uses_with(node.args[0])
            graph.erase_node(node)
    return GraphModule(gm, graph)
