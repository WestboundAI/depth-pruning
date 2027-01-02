# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""Which tensor tells a call where it works, now that the model may have moved.

``torch.zeros(3, device=x.device)`` creates its tensor where ``x`` is. A
trace can write down the device of the example in its place: an export always
does, a symbolic trace where the model asks a tensor of its own. Where the
second trace shows such a device (:mod:`~depth_pruning.graph.second_trace`),
the call reads it from a tensor again, and :class:`DeviceFinder` says from which one.
"""

from __future__ import annotations

import operator
from collections.abc import Mapping
from typing import Any

import torch
from torch.fx import GraphModule, Node

from depth_pruning._types import is_linear
from depth_pruning.graph.ops import (
    CONVERSION_METHODS, data_inputs, every_graph, is_shape_query, leaves, nearest, operands, reads_device,
    target_name, tells_place,
)


class DeviceFinder:
    """Finds for a call of a graph the tensor that is where the call works.

    That is a weight of the model, or a buffer if it has none, unless the
    result meets something else first. A mask that is made from a list of
    lengths has to be where the list is, and that can stay on the CPU. What
    meets the result of a call that names its device itself, as in
    ``x.to("cpu")``, has to be there too.

    Args:
        gm: The graph, or a branch of ``torch.cond``, in which an input answers because it has no tensors of its own.
        device: Where the model was traced. An input that was elsewhere says nothing about the model, and
            neither does one without axes, because a flag may stay on the CPU when the model moves.
        given: The example value of each input. An export shows them itself.
    """

    def __init__(self, gm: GraphModule, device: torch.device, given: Mapping[str, Any] | None = None):
        self.gm, self.device = gm, device
        self.inputs: list[Node] = []
        for node in gm.graph.find_nodes(op="placeholder"):
            value = node.meta.get("val") if given is None else given.get(node.target)
            if isinstance(value, torch.Tensor) and value.device == device and value.dim():
                self.inputs.append(node)
        #: The calls that name a device, and which one. The second trace takes those out that follow a tensor.
        self.named = {node: name for node in gm.graph.nodes if (name := _named_device(node)) is not None}
        self._answers: dict[Node | str, Node] = {}

    def __call__(self, node: Node) -> Node | torch.device:
        """The device on which *node* works: a value of the graph, or a name that no tensor can change."""
        met = nearest(node, _together, self._is_known)
        if met in self.named:
            return self.named[met]
        if met not in self.inputs:
            # Numbers in the code of a model are on the CPU, also if the model was traced on a GPU.
            met = next(iter((*_own_tensors(self.gm, self.device), *self.inputs)), None)
        return self.device if met is None else self._ask(met)

    def _is_known(self, node: Node) -> bool:
        """Whether *node* is an input, comes from a tensor of the model, or names its device."""
        if node.op == "call_module":
            layer = self.gm.get_submodule(node.target)
            return any(True for tensors in (layer.parameters, layer.buffers) for _ in tensors())
        return node in self.named or node in self.inputs or (
            node.op == "get_attr" and isinstance(operator.attrgetter(node.target)(self.gm), torch.Tensor))

    def _ask(self, tensor: Node | str) -> Node:
        """The value that holds the device of *tensor*, an input or the name of a weight or buffer, ahead of all steps."""
        if tensor not in self._answers:
            graph = self.gm.graph
            with graph.inserting_before(next(node for node in graph.nodes if node.op != "placeholder")):
                asked = graph.get_attr(tensor) if isinstance(tensor, str) else tensor
                self._answers[tensor] = graph.call_function(getattr, (asked, "device"))
        return self._answers[tensor]


def _together(node: Node) -> list[Node]:
    """The values that are where *node* is, because one call makes the one from the other, or reads both."""
    return _mixed(node) + [user for user in node.users if node in _mixed(user)]


def _mixed(node: Node) -> list[Node]:
    """What the call *node* reads from the device on which it leaves its result."""
    if node.op in ("placeholder", "get_attr", "output") or is_shape_query(node) or _named_device(node) is not None \
            or any(map(reads_device, node.all_input_nodes)):
        return []
    # ``x.to(y)`` is where ``y`` is.
    targets = [value for value in operands(node)[1:] if not is_shape_query(value)]
    return targets if targets and target_name(node) in CONVERSION_METHODS else data_inputs(node)


def _named_device(node: Node) -> torch.device | None:
    """The device that the call *node* names, as ``x.to("cpu")`` and ``x.cpu()`` do."""
    if node.op == "call_method" and node.target in ("cpu", "cuda"):
        return torch.device(node.target)
    for value in leaves(node):
        if isinstance(value, torch.device):
            return value
    name = node.kwargs.get("device", node.args[1] if node.target == "to" and len(node.args) > 1 else None)
    return torch.device(name) if isinstance(name, str) else None


def names(gm: GraphModule, device: torch.device) -> bool:
    """Whether a call of *gm* names *device*, also one in its branches."""
    return any(_named_device(node) == device for graph in every_graph(gm) for node in graph.graph.nodes)


def _own_tensors(gm: GraphModule, device: torch.device | None = None) -> list[str]:
    """The names of the tensors of *gm* that can tell where it is, the best ones first. Only those on *device*, if given.

    A weight comes before a buffer: PyTorch traces a saved graph again when
    it is loaded, and a buffer then leaves its device in the graph. Those of
    linear layers come last, because quantization puts layers without a
    weight in their place.
    """
    return [name for tensors in (gm.named_parameters(), gm.named_buffers())
            for name in sorted((name for name, tensor in tensors if device in (None, tensor.device)),
                               key=lambda name: is_linear(gm.get_submodule(name.rpartition(".")[0])))]


def ask_another_tensor(gm: GraphModule) -> None:
    """Let another tensor of *gm* tell where the model is, if an edit took the one that was asked.

    If nothing is left, the first input tells it. The caller recompiles *gm*.
    """
    own = _own_tensors(gm)
    for node in gm.graph.find_nodes(op="get_attr"):
        if not tells_place(node) or node.target in own:
            continue
        if own:
            node.target = own[0]
        else:
            node.replace_all_uses_with(gm.graph.find_nodes(op="placeholder")[0])
            gm.graph.erase_node(node)
