# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""Dropout that follows ``train()`` and ``eval()`` in a traced graph.

A trace writes the training flag of a function call down as a constant,
while a layer reads its own flag in every call. So the graph keeps dropout
as layers: :func:`dropout_calls_to_layers` turns the calls of ``F.dropout``
and its like into layers, and :func:`recorded_by_export` keeps an export
from losing the layers that do nothing in evaluation mode, such as
stochastic depth, and from writing a dropout in the place of its input.

The model is traced in evaluation mode, so two things that only training
computes are not in the graph: a dropout whose rate the model itself sets
to zero outside training, as some attention layers do, and code under
``if self.training:`` in a module that has more to do than that.
"""

from __future__ import annotations

from collections.abc import Collection, Iterator
from contextlib import contextmanager
from numbers import Real
from typing import Any

import torch
from torch import nn
from torch.fx import GraphModule, Node
from torch.overrides import TorchFunctionMode

from depth_pruning.graph.chain_walk import innermost_stack_fqn
from depth_pruning.graph.ops import target_name, tensor_rank

_LAYERS = {
    "dropout": nn.Dropout, "dropout1d": nn.Dropout1d, "dropout2d": nn.Dropout2d, "dropout3d": nn.Dropout3d,
    "alpha_dropout": nn.AlphaDropout, "feature_alpha_dropout": nn.FeatureAlphaDropout,
}
"""PyTorch's dropout functions, by name, each with the layer that calls it."""
_CHANNEL_LAYERS = {3: nn.Dropout1d, 4: nn.Dropout2d, 5: nn.Dropout3d}
"""The layers behind ``feature_dropout``, the one name that an export shows for them, by the rank of the input."""


def dropout_calls_to_layers(gm: GraphModule) -> None:
    """Turn the dropout calls of *gm*, traced in evaluation mode, into layers that follow its mode.

    A call whose flag is on in evaluation mode drops in both modes, and one
    with rate zero in neither, so both stay. Any other flag is taken to be
    the mode of the module that made the call. The new layer is named after
    that module.
    """
    changed = False
    for node in tuple(gm.graph.nodes):
        found = _layer_for(node)
        if found is None:
            continue
        layer, value = found
        path = _free_path(gm, innermost_stack_fqn(node))
        gm.add_submodule(path, layer)
        with gm.graph.inserting_before(node):
            call = gm.graph.call_module(path, (value,))
        call.meta = dict(node.meta)
        node.replace_all_uses_with(call)
        gm.graph.erase_node(node)
        changed = True
    if changed:
        gm.recompile()


def _layer_for(node: Node) -> tuple[nn.Module, Node] | None:
    """The layer for a dropout call that follows the mode, and the value it reads. ``None`` for any other node."""
    if node.op != "call_function" or (getattr(node.target, "__module__", None) or "").partition(".")[0] != "torch":
        return None
    name = target_name(node)
    given = _given(node.args, node.kwargs)
    value, rate, training = given.get("input"), given.get("p", 0.5), given.get("training", given.get("train"))
    if training is not False or not isinstance(value, Node) or not isinstance(rate, Real) or not 0 < rate <= 1:
        return None
    kind = name.removesuffix("_")
    layer = _CHANNEL_LAYERS.get(tensor_rank(value)) if kind == "feature_dropout" else _LAYERS.get(kind)
    if layer is None:
        return None
    return layer(float(rate), inplace=given.get("inplace") is True or name.endswith("_")).eval(), value


def _given(args: tuple, kwargs: dict[str, Any]) -> dict[str, Any]:
    """The arguments of a dropout call by name."""
    return {**dict(zip(("input", "p", "training", "inplace"), args)), **kwargs}


def _free_path(gm: GraphModule, owner: str | None) -> str:
    """Where a new dropout layer of the module *owner* goes: the first name there that nothing has yet."""
    try:
        parent = gm.get_submodule(owner or "")
    except AttributeError:  # the module holds no layer of its own, so the graph has no place for it yet
        parent = None
    name, index = "dropout", 0
    while hasattr(parent, name):
        index += 1
        name = f"dropout_{index}"
    return f"{owner}.{name}" if owner else name


class _ReadsACopy(TorchFunctionMode):
    """Hand each dropout call a copy of its input, unless it works in place.

    A dropout that is off returns its input itself, and an export then
    shows the dropout wherever the model reads that input again. So
    ``h + f(dropout(h))`` would drop values of both in training. Alpha
    dropout and dropout of whole channels do so in every version of PyTorch,
    plain dropout from 2.16 on.
    """

    def __torch_function__(self, call, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if getattr(call, "__name__", None) in (*_LAYERS, "feature_dropout"):
            given = _given(args, kwargs)
            if isinstance(given.get("input"), torch.Tensor) and not given.get("inplace"):
                copy = torch.alias_copy(given["input"])
                args, kwargs = ((copy, *args[1:]), kwargs) if args else (args, {**kwargs, "input": copy})
        return call(*args, **kwargs)


def erase_copies(program: torch.export.ExportedProgram) -> None:
    """Let each dropout in *program* read its input, where :func:`recorded_by_export` handed it a copy."""
    for module in program.graph_module.modules():
        if not isinstance(module, GraphModule):
            continue
        copies = [node for node in module.graph.nodes if node.target is torch.ops.aten.alias_copy.default]
        for node in copies:
            node.replace_all_uses_with(node.args[0])
            module.graph.erase_node(node)
        if copies:
            module.recompile()


@contextmanager
def recorded_by_export(model: nn.Module, layer_types: Collection[type]) -> Iterator[None]:
    """Let an export of *model* that runs in the block record every dropout as a step of its own.

    An export records operations. In evaluation mode a layer of
    *layer_types* such as stochastic depth returns its input itself, so
    nothing would be left that could stay a call of the layer; a copy of
    the input stands for it. A call in the exported graph passes only
    tensors, so a layer that also gets its rate as an argument is left out.
    A dropout call reads a copy instead, which :func:`erase_copies` then
    takes out of the graph.
    """
    def copied(_layer: nn.Module, args: tuple, kwargs: dict[str, Any], output: Any) -> Any:
        given = (*args, *kwargs.values())
        return output.clone() if len(given) == 1 and given[0] is output else None

    hooks = [module.register_forward_hook(copied, with_kwargs=True)
             for module in model.modules() if type(module) in layer_types]
    try:
        with _ReadsACopy():
            yield
    finally:
        for hook in hooks:
            hook.remove()
