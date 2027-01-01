# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""Torch-Pruning dependency-graph pruners (not FX graph code).

``DependencyGraph.build_dependency(..., customized_pruners={...})`` needs a
``BasePruningFunc`` per module type so TP can trace width constraints and build
pruning groups.  Stock TP covers Conv / Linear / BN / LayerNorm; this module
supplies the rest used by depth pruning:

* :class:`OperationPruner` — register activations (e.g. SiLU) as DepGraph nodes.
* :class:`RMSNormPruner` — width-prune ``weight`` on ``nn.RMSNorm`` and HF
  ``*RMSNorm`` layers (Llama, Qwen, …).
* :func:`build_merged_custom_pruners` / :func:`build_dep_graph_args` — assemble
  kwargs for ``DependencyGraph.build_dependency``.

:class:`~depth_pruning.pruner.DepthPruner` calls :func:`build_dep_graph_args` at init.
Pass extra types only via ``customized_pruners`` when not covered by the defaults.
"""

from __future__ import annotations

from typing import Any, Callable, Sequence

from torch import nn
from torch_pruning.pruner.function import BasePruningFunc

from depth_pruning._types import discover_activation_types, is_rmsnorm_type


def build_merged_custom_pruners(
    model: nn.Module,
    act_types: set[type],
    norm_types: set[type],
    customized_pruners: dict[type, Any] | None = None,
) -> dict[type, Any]:
    """The Torch-Pruning pruners for the layers of *model*: the library's own, and yours in place of them.

    Activations present in *model* and *act_types* receive a shared
    :class:`OperationPruner`.  RMSNorm-like types in *norm_types* receive
    :class:`RMSNormPruner`.  *customized_pruners* is applied last (overrides).
    """
    merged: dict[type, Any] = {}
    op_pruner = OperationPruner()
    for act_t in discover_activation_types(model, act_types):
        merged[act_t] = op_pruner
    for norm_t in norm_types:
        if is_rmsnorm_type(norm_t):
            merged[norm_t] = RMSNormPruner()
    if customized_pruners:
        merged.update(customized_pruners)
    return merged


def build_dep_graph_args(
    model: nn.Module,
    example_inputs: Any,
    act_types: set[type],
    norm_types: set[type],
    *,
    customized_pruners: dict[type, Any] | None = None,
    output_transform: Callable | None = None,
) -> dict[str, Any]:
    """The arguments with which Torch-Pruning builds its dependency graph of *model*."""
    args: dict[str, Any] = {
        "model": model,
        "example_inputs": example_inputs,
    }
    merged = build_merged_custom_pruners(
        model, act_types, norm_types, customized_pruners,
    )
    if merged:
        args["customized_pruners"] = merged
    if output_transform is not None:
        args["output_transform"] = output_transform
    return args


class OperationPruner(BasePruningFunc):
    """Stands in for modules without parameters, such as activations, in Torch-Pruning's dependency graph.

    Torch-Pruning then follows channels through them. There is nothing to cut.
    """

    def prune_out_channels(self, layer, idxs):
        """Return *layer* as it is."""
        return layer

    prune_in_channels = prune_out_channels

    def get_out_channels(self, layer):
        """``None``: the module has no width of its own."""
        return None

    def get_in_channels(self, layer):
        """``None``: the module has no width of its own."""
        return None


class RMSNormPruner(BasePruningFunc):
    """Cuts the channels of RMSNorm modules, such as ``nn.RMSNorm`` and ``LlamaRMSNorm``.

    A norm without a weight (``nn.RMSNorm(n, elementwise_affine=False)``)
    has no parameters to cut; its width is the last entry of
    ``normalized_shape``, which a prune shortens.
    """

    def _width(self, layer: nn.Module) -> int | None:
        weight = getattr(layer, "weight", None)
        if weight is not None:
            return weight.size(0)
        shape = getattr(layer, "normalized_shape", None)
        return int(shape[-1]) if shape else None

    def prune_out_channels(self, layer: nn.Module, idxs: Sequence[int]) -> nn.Module:
        """Remove the channels *idxs* from *layer* and return it."""
        width = self._width(layer)
        if width is None:
            return layer
        keep_idxs = sorted(set(range(width)) - set(idxs))
        if getattr(layer, "weight", None) is not None:
            layer.weight = self._prune_parameter_and_grad(layer.weight, keep_idxs, 0)
        if hasattr(layer, "normalized_shape"):
            layer.normalized_shape = (*tuple(layer.normalized_shape)[:-1], len(keep_idxs))
        return layer

    prune_in_channels = prune_out_channels

    def get_out_channels(self, layer):
        """The width of *layer*, or ``None`` when neither a weight nor a shape gives it."""
        return self._width(layer)

    def get_in_channels(self, layer):
        """The same as :meth:`get_out_channels`: a norm keeps its width."""
        return self._width(layer)
