# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""Comprehensive module type registry for depth pruning, and the walks that
find registered types in a model.

Follows the pattern of torch_pruning/ops.py -- provides base type references
and pre-built sets that cover standard PyTorch module types out of the box.
Users can extend these sets for custom module types (e.g. LlamaRMSNorm).
"""

from __future__ import annotations

import inspect
import sys
from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn as nn

# Standard module type references (mirrors torch_pruning.ops)
TORCH_CONV = nn.modules.conv._ConvNd
TORCH_LINEAR = nn.Linear
TORCH_BATCHNORM = nn.modules.batchnorm._BatchNorm
TORCH_LAYERNORM = nn.LayerNorm
TORCH_GROUPNORM = nn.GroupNorm
TORCH_INSTANCENORM = nn.modules.instancenorm._InstanceNorm
TORCH_RMSNORM = nn.RMSNorm
TORCH_EMBED = nn.Embedding
TORCH_PRELU = nn.PReLU
TORCH_LSTM = nn.LSTM
try:
    TORCH_MHA = nn.MultiheadAttention
except AttributeError:
    TORCH_MHA = None

# Composite type sets used by DepthPruner

TORCH_TRANSFORM = {TORCH_LINEAR, TORCH_CONV}
"""Module types treated as transform layers (pruning group roots)."""

TORCH_ACTIVATIONS: set[type] = {
    nn.ELU, nn.Hardshrink, nn.Hardsigmoid, nn.Hardtanh, nn.Hardswish,
    nn.LeakyReLU, nn.LogSigmoid, nn.PReLU, nn.ReLU, nn.ReLU6,
    nn.RReLU, nn.SELU, nn.CELU, nn.GELU, nn.Sigmoid,
    nn.SiLU, nn.Mish, nn.Softplus, nn.Softshrink, nn.Softsign,
    nn.Tanh, nn.Tanhshrink, nn.Threshold, nn.GLU,
    nn.Softmin, nn.Softmax, nn.Softmax2d, nn.LogSoftmax,
    nn.AdaptiveLogSoftmaxWithLoss,
}
"""Module types treated as activation functions (operation subtree candidates).

The Hugging Face activation classes join the set once ``transformers`` has
loaded them: when this module is imported, and whenever a pruner resolves
its registries.
"""

_HF_ACTIVATIONS = (
    "SiLUActivation", "GELUActivation", "FastGELUActivation",
    "QuickGELUActivation", "ClippedGELUActivation",
    "AccurateGELUActivation", "MishActivation", "LinearActivation",
    "LaplaceActivation", "ReLUSquaredActivation",
    "PytorchGELUTanh", "NewGELUActivation",
)


def _add_loaded_hf_activations() -> None:
    """Add the Hugging Face activation classes to :data:`TORCH_ACTIVATIONS`.

    Importing ``transformers`` takes most of a second, so this library never
    does. A model built from it has already loaded ``transformers.activations``.
    """
    hf_act = sys.modules.get("transformers.activations")
    if hf_act is None:
        return
    for name in _HF_ACTIVATIONS:
        cls = getattr(hf_act, name, None)
        if cls is not None:
            TORCH_ACTIVATIONS.add(cls)


_add_loaded_hf_activations()

TORCH_NORMS = {
    nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d,
    nn.LazyBatchNorm1d, nn.LazyBatchNorm2d, nn.LazyBatchNorm3d,
    nn.GroupNorm, nn.SyncBatchNorm,
    nn.InstanceNorm1d, nn.InstanceNorm2d, nn.InstanceNorm3d,
    nn.LazyInstanceNorm1d, nn.LazyInstanceNorm2d, nn.LazyInstanceNorm3d,
    nn.LayerNorm, nn.LocalResponseNorm, nn.RMSNorm,
}
"""Module types treated as normalization layers (operation subtree candidates)."""

# Boundary type sets (stop BFS during group discovery)

TORCH_POOLING = {
    nn.MaxPool1d, nn.MaxPool2d, nn.MaxPool3d,
    nn.AvgPool1d, nn.AvgPool2d, nn.AvgPool3d,
    nn.AdaptiveMaxPool1d, nn.AdaptiveMaxPool2d, nn.AdaptiveMaxPool3d,
    nn.AdaptiveAvgPool1d, nn.AdaptiveAvgPool2d, nn.AdaptiveAvgPool3d,
    nn.LPPool1d, nn.LPPool2d, nn.FractionalMaxPool2d, nn.FractionalMaxPool3d,
}
"""Module types treated as pooling layers (group boundary)."""

TORCH_DROPOUT = {
    nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d,
    nn.AlphaDropout, nn.FeatureAlphaDropout,
}
"""Module types treated as dropout layers (coupled with their transform)."""

TORCH_RESHAPE = {
    nn.Flatten, nn.Unflatten,
}
"""Module types treated as reshape layers (group boundary)."""


# Predicates

TORCH_FORWARD_CONVS = (nn.Conv1d, nn.Conv2d, nn.Conv3d)
"""Convolutions that are not transposed; the lazy ones subclass these."""

TORCH_NORM_LAYERS = (
    TORCH_BATCHNORM, TORCH_LAYERNORM, TORCH_GROUPNORM, TORCH_INSTANCENORM, TORCH_RMSNORM,
)
"""PyTorch's own normalization layers and their subclasses."""


def is_conv(module: object) -> bool:
    """Any convolution, transposed and lazy ones included."""
    return isinstance(module, TORCH_CONV)


def is_forward_conv(module: object) -> bool:
    """A ``Conv1d``, ``Conv2d`` or ``Conv3d``; never a transposed convolution."""
    return isinstance(module, TORCH_FORWARD_CONVS)


def is_linear(module: object) -> bool:
    """Return whether *module* is a PyTorch linear layer."""
    return isinstance(module, TORCH_LINEAR)


def is_torch_norm(module: object) -> bool:
    """A batch, layer, group, instance or RMS norm layer of PyTorch itself.

    Registered norm types (:data:`TORCH_NORMS` and the Hugging Face RMSNorm
    classes a model holds) are a separate, configurable question.
    """
    return isinstance(module, TORCH_NORM_LAYERS)


def is_training_only(module: nn.Module | None) -> bool:
    """Whether *module* leaves its input alone in evaluation mode, as stochastic depth does.

    Such a layer holds no parameters, buffers or layers, reads its training
    flag, and returns its input itself in evaluation mode. A run on inputs
    of one element shows the last point, so the layer is known by what it
    does, whatever its library calls it.
    """
    forward = inspect.unwrap(getattr(type(module), "forward", None))
    if "training" not in getattr(getattr(forward, "__code__", None), "co_names", ()):
        return False
    if any(next(held(), None) is not None for held in (module.parameters, module.buffers, module.children)):
        return False
    training, module.training = module.training, False
    try:
        return any(_returns_itself(forward, module, torch.full((1,) * rank, -1.0)) for rank in range(1, 6))
    finally:
        module.training = training


def _returns_itself(forward: Callable, module: nn.Module, x: torch.Tensor) -> bool:
    """Whether *forward* hands *x* through as it is. A layer can refuse the rank of *x*."""
    try:
        return forward(module, x) is x and x.item() == -1
    except Exception:
        return False


def hands_input_on(module: nn.Module | None) -> bool:
    """Whether *module* returns its input itself in evaluation mode: an identity, dropout, or stochastic depth."""
    return isinstance(module, (*TORCH_DROPOUT, nn.Identity)) or is_training_only(module)


# Types present in a model


def is_rmsnorm_type(module_type: type) -> bool:
    """Whether a class is ``nn.RMSNorm`` or named like one, such as ``LlamaRMSNorm``."""
    if hasattr(nn, "RMSNorm") and issubclass(module_type, nn.RMSNorm):
        return True
    return "RMSNorm" in module_type.__name__


def discover_rmsnorm_types(model: nn.Module) -> set[type]:
    """The RMSNorm classes in *model*."""
    found: set[type] = set()
    for mod in model.modules():
        t = type(mod)
        if is_rmsnorm_type(t):
            found.add(t)
    return found


def discover_dropout_types(model: nn.Module) -> set[type]:
    """PyTorch's dropout layers, and the classes in *model* that :func:`is_training_only` recognizes."""
    return TORCH_DROPOUT | {type(mod) for mod in model.modules() if is_training_only(mod)}


def discover_activation_types(
    model: nn.Module,
    act_types: set[type],
) -> set[type]:
    """The classes in *model* that are among *act_types*."""
    found: set[type] = set()
    for mod in model.modules():
        t = type(mod)
        if t in act_types:
            found.add(t)
    return found


@dataclass(frozen=True)
class TypeRegistries:
    """Transform / activation / norm type sets used by :class:`DepthPruner`."""

    transform_types: set[type]
    act_types: set[type]
    norm_types: set[type]


def resolve_type_registries(
    model: nn.Module,
    *,
    transform_types: set[type] | None = None,
    act_types: set[type] | None = None,
    norm_types: set[type] | None = None,
    customized_act: set[type] | None = None,
) -> TypeRegistries:
    """Resolve default type registries and merge model-specific / user extensions.

    Every set is a copy, so a pruner that extends its registries changes
    neither the module defaults nor the caller's sets.

    * *act_types* defaults to :data:`TORCH_ACTIVATIONS`, with the Hugging Face
      activation classes once ``transformers`` is loaded, then ``|= customized_act``.
    * *norm_types* defaults to :data:`TORCH_NORMS`, then unions HF RMSNorm
      classes found in *model* via :func:`discover_rmsnorm_types`.
    """
    if act_types is None:
        _add_loaded_hf_activations()
    resolved_act = set(act_types if act_types is not None else TORCH_ACTIVATIONS)
    if customized_act:
        resolved_act |= customized_act
    resolved_norm = set(norm_types if norm_types is not None else TORCH_NORMS)
    resolved_norm |= discover_rmsnorm_types(model)
    return TypeRegistries(
        transform_types=set(transform_types if transform_types is not None else TORCH_TRANSFORM),
        act_types=resolved_act,
        norm_types=resolved_norm,
    )
