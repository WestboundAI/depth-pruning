# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""Which modules and roots a pruner may turn into pruning groups.

These checks read the pruner's settings: its transform types, exclusions
and declared custom-root members. Checks that look at a module alone live
in :mod:`depth_pruning.utils.filters`. :func:`names_to_exclude` turns the
exclusions around: it finds the names that leave given roots out.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING, Type

from torch.nn import Module

from depth_pruning.utils.filters import (
    is_feature_map_transforming_conv,
    is_grouped_transposed_conv,
    is_spatial_downsample,
    matches_excluded_keyword,
)

if TYPE_CHECKING:
    from depth_pruning.pruner import DepthPruner
    from depth_pruning.pruning.roots.base import RootSpec


def is_transform_type(pruner: DepthPruner, module_type: Type) -> bool:
    """Check whether a type is a transform type (Linear/Conv)."""
    return any(issubclass(module_type, t) for t in pruner.transform_types)


def contains_excluded_keyword(pruner: DepthPruner, module_name: str) -> bool:
    """Match whole path components against the pruner's string exclusions."""
    return any(
        matches_excluded_keyword(module_name, kw) for kw in pruner.excluded_keywords
    )


def is_declared_member(pruner: DepthPruner, module_name: str) -> bool:
    """Whether a custom-root declaration names the module *module_name* as a member.

    A declared member is pruned only with its declaration's group, never as
    a transform root, even when discovery rejects the match.
    """
    return module_name in pruner.declared_members


def meets_exclusion_criteria(pruner: DepthPruner, module: Module, module_name: str) -> bool:
    """Check module exclusions before group-specific pruning paths are known."""
    return (
        module in pruner.excluded_modules
        or contains_excluded_keyword(pruner, module_name)
        or is_declared_member(pruner, module_name)
        or is_spatial_downsample(module)
        or is_feature_map_transforming_conv(module)
        or is_grouped_transposed_conv(module)
    )


def names_to_exclude(pruner: DepthPruner, left_out: Iterable[RootSpec], kept: Iterable[RootSpec]) -> list[str]:
    """Suggest Python expressions for ``excluded`` that skip *left_out* while preserving *kept*.

    Cover the transform layers of each rejected root so they cannot become
    individual candidates. Use the shortest path prefix that misses every
    retained root. If even the full path would match another layer, use
    a module reference such as ``model.conv1``.

    Return an empty list if a rejected root has no named module. No list
    keeps an addition that trims a layer of *left_out*: additions refuse
    to trim excluded layers.
    """
    modules = pruner.name_to_module

    def claimed(root: RootSpec) -> set[str]:
        return set(root.claimed_names) if root.claims_members else {pruner.module_to_name[root.get_module()]}

    stay = set().union(*map(claimed, kept))
    leave: set[str] = set()
    for root in left_out:
        names = claimed(root) & modules.keys()
        if not names:
            return []
        leave |= {name for name in names if is_transform_type(pruner, type(modules[name]))} or names

    keywords: list[str] = []
    written: list[str] = []
    for name in (name for name in modules if name in leave):
        if any(matches_excluded_keyword(name, keyword) for keyword in keywords):
            continue
        parts = name.split(".")
        starts = (".".join(parts[:end]) for end in range(1, len(parts) + 1))
        keyword = next((start for start in starts
                        if not any(matches_excluded_keyword(other, start) for other in stay)), None)
        if keyword is not None:
            keywords.append(keyword)
            written.append(f'"{keyword}"')
        elif all(part.isidentifier() for part in parts):
            written.append(f"model.{name}")
        else:
            written.append(f'model.get_submodule("{name}")')
    return written
