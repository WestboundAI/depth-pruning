# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""The ``with torch.no_grad():`` and ``with torch.autocast(...):`` blocks of an exported model.

``torch.export`` keeps the code of such a block as a graph of its own, and
calls it through an operator of PyTorch. The operator holds the device type
of the trace, and it is gone once the graph was saved and loaded. So each
block becomes a layer, :class:`WithBlock`, that switches gradients or
autocast where the model runs now.

A model may ask whether autocast is on, and switch it off for a step only
then. :func:`autocast_on_paper` lets an export record that step, although
the trace itself runs in the number format of the weights.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from typing import Any

import torch
from torch import nn
from torch.fx import GraphModule, Node
from torch.overrides import TorchFunctionMode

from depth_pruning.graph.devices import read_from
from depth_pruning.graph.ops import target_name


class WithBlock(nn.Module):
    """The steps of a ``with`` block, and what the block switches while they run.

    Args:
        body: The steps. The first input of this graph is the device on which the model runs.
        gradients: Whether the block records gradients, or ``None`` if it switches autocast.
        autocast: What ``torch.autocast`` gets: device type, number format,
            whether it is on, and whether it caches. A device type of ``None``
            stands for the one on which the model runs.
    """

    def __init__(self, body: GraphModule, *, gradients: bool | None = None,
                 autocast: tuple[str | None, torch.dtype | None, bool, bool | None] | None = None):
        super().__init__()
        self.body = body
        self.gradients = gradients
        self.autocast = autocast

    @property
    def code(self) -> str:
        """The code of the steps, by which the analysis of additions knows the block."""
        return self.body.code

    def forward(self, *args: Any, device: torch.device) -> Any:
        """Run the steps on *args*. *device* is where the model runs."""
        with self._switched(device):
            return self.body(device, *args)

    def _switched(self, device: torch.device) -> AbstractContextManager:
        if self.autocast is None:  # ``set_grad_enabled`` switches twice, and an export of that cannot be loaded again.
            return torch.enable_grad() if self.gradients else torch.no_grad()
        kind, dtype, enabled, cache_enabled = self.autocast
        kind = kind or device.type
        if kind == "meta":  # It has no autocast, and no numbers to cast.
            return nullcontext()
        return torch.autocast(kind, dtype if enabled else None, enabled, cache_enabled)

    def extra_repr(self) -> str:
        """What the block switches."""
        return f"gradients={self.gradients}" if self.autocast is None else f"autocast={self.autocast}"


def _block_call(node: Node) -> tuple[Node, tuple, dict[str, Any]] | None:
    """The steps of the block that *node* calls, what they read, and what the block switches. Or ``None``."""
    name = target_name(node) if node.op == "call_function" else ""
    if name == "wrap_with_set_grad_enabled":
        gradients, body, *args = node.args
        return body, tuple(args), {"gradients": gradients}
    if name == "wrap_with_autocast":
        kind, dtype, enabled, cache_enabled, body, *args = node.args
        return body, tuple(args), {"autocast": (kind, dtype, enabled, cache_enabled)}
    return None


def unpack_outside(program: torch.export.ExportedProgram) -> None:
    """Let the module that has a block also take the results out of it.

    A block returns a tuple. An export marks the step behind it as a part of
    the layer *in* the block that made the result, and ``unflatten`` would
    then call this layer on the tuple.
    """
    for module in program.graph_module.modules():
        for node in module.graph.nodes if isinstance(module, GraphModule) else ():
            if _block_call(node) is not None:
                for user in node.users:
                    user.meta = {**user.meta, "nn_module_stack": node.meta.get("nn_module_stack")}


def blocks_to_layers(gm: GraphModule, device: torch.device) -> None:
    """Turn the blocks of *gm*, which was traced on *device*, into layers. The caller recompiles *gm*."""
    layers: dict[str, WithBlock] = {}
    for node in tuple(gm.graph.nodes):
        found = _block_call(node)
        if found is None:
            continue
        held, args, switched = found
        if held.target not in layers:  # A module that runs twice has its block once.
            layers[held.target] = _layer(gm.get_submodule(held.target), switched, device)
            gm.add_submodule(held.target, layers[held.target])
        with gm.graph.inserting_before(node):
            call = gm.graph.call_module(held.target, args, {"device": device})
        call.meta = dict(node.meta)
        node.replace_all_uses_with(call)
        gm.graph.erase_node(node)
        if not held.users:
            gm.graph.erase_node(held)


def _layer(body: GraphModule, switched: dict[str, Any], device: torch.device) -> WithBlock:
    """The block with the steps *body*, which from now on read *device* from an input of their own."""
    blocks_to_layers(body, device)
    name, taken = "device", {node.target for node in body.graph.nodes if node.op == "placeholder"}
    while name in taken:
        name = f"_{name}"
    with body.graph.inserting_before(next(iter(body.graph.nodes))):
        here = body.graph.placeholder(name)
    read_from(body.graph, here, device)
    body.recompile()
    if "autocast" in switched:
        kind, *rest = switched["autocast"]
        switched["autocast"] = (None if kind == device.type else kind, *rest)
    return WithBlock(body, **switched)


def _nesting() -> int:
    """How many ``with torch.autocast(...):`` blocks the running code is in."""
    torch.autocast_increment_nesting()
    return torch.autocast_decrement_nesting()


class _CastsNothing(TorchFunctionMode):
    """Keeps each call of PyTorch out of an autocast that is only on paper.

    The blocks that the model itself opens work as written.
    """

    def __init__(self, kind: str):
        super().__init__()
        self.kind, self.outside = kind, _nesting()

    def __torch_function__(self, call, types, args=(), kwargs=None):
        if _nesting() > self.outside or not torch.is_autocast_enabled(self.kind):
            return call(*args, **(kwargs or {}))
        torch.set_autocast_enabled(self.kind, False)
        try:
            return call(*args, **(kwargs or {}))
        finally:
            torch.set_autocast_enabled(self.kind, True)


@contextmanager
def autocast_on_paper(device: torch.device, dtype: torch.dtype) -> Iterator[None]:
    """Let the model find autocast switched on for *device*, while no call casts anything.

    Autocast that casts to *dtype*, the number format of the weights,
    changes nothing either, so the model's own code for autocast gives the
    numbers that it gives without. An autocast that is on already stays.
    """
    kind = device.type
    if not torch.amp.is_autocast_available(kind) or torch.is_autocast_enabled(kind):
        yield
        return
    before = torch.get_autocast_dtype(kind)
    torch.set_autocast_enabled(kind, True)
    torch.set_autocast_dtype(kind, dtype)
    try:
        with _CastsNothing(kind):
            yield
    finally:
        torch.set_autocast_enabled(kind, False)
        torch.set_autocast_dtype(kind, before)
