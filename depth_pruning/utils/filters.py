# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""Checks that look at a module alone: exclusion keywords and convolution geometry.

Checks that read a pruner's settings live in :mod:`depth_pruning.pruning.eligibility`.
"""

from __future__ import annotations

from dataclasses import dataclass

from torch.nn import Module

from depth_pruning._types import is_conv


@dataclass(frozen=True)
class ExclusionSpec:
    """Keyword and module-instance exclusions for pruning group collection."""

    keywords: set[str]
    modules: set[Module]


def parse_excluded(excluded: set[str | Module] | None) -> ExclusionSpec:
    """Split the mixed ``excluded`` set into keywords and module instances."""
    items = excluded or set()
    return ExclusionSpec(
        keywords={x for x in items if isinstance(x, str)},
        modules={x for x in items if isinstance(x, Module)},
    )


def get_num_conv_dims(conv_module: Module) -> int:
    """Number of spatial dims of any convolution, transposed and lazy included."""
    if not is_conv(conv_module):
        raise TypeError(f"Type {type(conv_module)} not supported.")
    # PyTorch stores kernel_size as a per-dimension tuple on every _ConvNd.
    return len(conv_module.kernel_size)


def _per_dim(value: int | tuple, num_dims: int) -> tuple:
    return tuple(value) if isinstance(value, tuple) else (value,) * num_dims


def get_conv_params_per_dim(conv_module: Module, num_dims: int) \
    -> tuple[tuple | str, tuple, tuple, tuple]:
    """Returns per-dimension (padding, dilation, kernel_size, stride) tuples.

    ``padding="valid"`` reads as zeros.  ``padding="same"`` is returned as
    the string ``"same"``: PyTorch splits it between the two sides
    according to the kernel, and it always preserves the spatial size.
    """
    padding = conv_module.padding
    if padding == "valid":
        padding = (0,) * num_dims
    elif padding != "same":
        padding = _per_dim(padding, num_dims)
    return (
        padding,
        _per_dim(conv_module.dilation, num_dims),
        _per_dim(conv_module.kernel_size, num_dims),
        _per_dim(conv_module.stride, num_dims),
    )


def changes_feature_map_dims(num_dims: int, padding: tuple | str, dilation: tuple,
                              kernel_size: tuple, stride: tuple) -> bool:
    """Whether a (non-transposed) conv with these parameters changes the
    spatial size of some input.

    ``H_out = floor((H + 2p - d(k-1) - 1) / s) + 1`` equals ``H`` for every
    ``H`` exactly when ``s == 1`` and ``2p == d(k-1)`` in each dim.
    """
    if padding == "same":
        return any(s != 1 for s in stride)
    assert num_dims == len(padding) == len(dilation) == len(kernel_size) == len(stride)
    return any(
        s != 1 or 2 * p != d * (k - 1)
        for p, d, k, s in zip(padding, dilation, kernel_size, stride)
    )


def preserves_spatial_size(conv_module: _ConvNd) -> bool:
    """Whether a convolution's output has its input's spatial size for any input.

    A transposed conv gives ``H_out = (H-1)s - 2p + d(k-1) + output_padding + 1``,
    which equals ``H`` for every ``H`` exactly when ``s == 1`` and
    ``d(k-1) + output_padding == 2p`` in each dim.
    """
    num_dims = get_num_conv_dims(conv_module)
    padding, dilation, kernel, stride = get_conv_params_per_dim(conv_module, num_dims)
    if not conv_module.transposed:
        return not changes_feature_map_dims(num_dims, padding, dilation, kernel, stride)
    if padding == "same":
        return all(s == 1 for s in stride)
    output_padding = _per_dim(conv_module.output_padding, num_dims)
    return all(
        s == 1 and d * (k - 1) + op == 2 * p
        for p, d, k, s, op in zip(padding, dilation, kernel, stride, output_padding)
    )


def matches_excluded_keyword(module_name: str, keyword: str) -> bool:
    """Whether *keyword* spans whole dot-separated segments of *module_name*.

    ``"head"`` matches ``model.head.fc`` but not ``model.ahead``, and
    ``"model.22"`` matches ``model.22.cv2`` but not ``model.220``.
    """
    return f".{keyword.strip('.')}." in f".{module_name}."


def is_spatial_downsample(module: Module) -> bool:
    """Check if a conv performs a uniform stride-based spatial downsample.

    Removing such a conv cannot preserve the spatial transform, so these
    layers are excluded from depth-pruning group discovery.  A strided
    transposed conv upsamples instead;
    :func:`is_feature_map_transforming_conv` excludes it.
    """
    if not is_conv(module) or module.transposed:
        return False
    stride = module.stride
    if isinstance(stride, int):
        return stride > 1
    return all(s > 1 for s in stride) and len(set(stride)) == 1


def is_feature_map_transforming_conv(module: Module) -> bool:
    """Exclude convs whose removal would change the feature-map spatial dims."""
    return is_conv(module) and not preserves_spatial_size(module)


def is_grouped_transposed_conv(module: Module) -> bool:
    """Torch-Pruning prunes a transposed conv only when ``groups == 1``.

    Its weight is ``[in, out/groups, ...]``, and the pinned Torch-Pruning
    indexes the grouped output axis as if it were whole.
    """
    return is_conv(module) and module.transposed and module.groups > 1
