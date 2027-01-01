# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""Root discovery: every root kind's roots, coarse to fine, with claims.

:data:`ROOT_DISCOVERERS` lists the built-in root kinds from coarse to fine,
and :func:`root_kinds` adds a pruner's custom-root kinds right after the
addition kind. :func:`iter_root_specs` runs each kind's ``discover()``, or
reuses its last roots while the kind's discovery key holds, and reserves
the members of a claiming kind against the finer ones, and
:func:`resolve_root_spec` finds one root again on the live graph by kind
and key. Both return root specs, so groups, calibration and ranking can
all build on them.
"""

from __future__ import annotations

import logging
from collections.abc import Hashable, Iterator, Sequence
from typing import TYPE_CHECKING

from depth_pruning.pruning.roots.addition import AdditionRootSpec
from depth_pruning.pruning.roots.base import RootSpec
from depth_pruning.pruning.roots.transform import TransformRootSpec

if TYPE_CHECKING:
    from depth_pruning.pruner import DepthPruner

logger = logging.getLogger(__name__)


ROOT_DISCOVERERS: list[type[RootSpec]] = [
    AdditionRootSpec,
    TransformRootSpec,
]
"""The built-in root kinds from coarse to fine.

A pruner discovers the kinds of its custom-root bindings as well
(:func:`root_kinds`).
"""


def root_kinds(pruner: DepthPruner) -> list[type[RootSpec]]:
    """*pruner*'s root kinds from coarse to fine.

    The kinds of its custom-root bindings
    (:class:`~depth_pruning.pruning.roots.base.CustomRootBinding`) run
    right after the addition kind, so an addition group claims a declared
    block first and a custom group claims its members before transform
    discovery. Several bindings of one kind discover together.
    """
    kinds = list(ROOT_DISCOVERERS)
    declared = [kind for kind in dict.fromkeys(b.kind for b in getattr(pruner, "custom_root_bindings", ()))
                if kind not in kinds]
    at = kinds.index(AdditionRootSpec) + 1 if AdditionRootSpec in kinds else 0
    kinds[at:at] = declared
    return kinds


def iter_root_specs(pruner: DepthPruner, through: type[RootSpec] | None = None) -> Iterator[RootSpec]:
    """Yield every root of every kind in :func:`root_kinds` order.

    Members of a claiming kind are reserved against later kinds. A kind
    that :attr:`~RootSpec.separates_own_claims` is checked only against
    coarser kinds: addition discovery already checks node overlap, and
    distinct addition regions may contain separate calls to a shared
    module, which survives until its last call is removed. The walk
    stops after the kind *through*, keeping the claims it saw.
    """
    claimed: set[str] = set()
    for root_cls in root_kinds(pruner):
        prior_claimed = frozenset(claimed)
        for root_spec in _discover(pruner, root_cls, prior_claimed):
            names = root_spec.claimed_names
            conflicts = prior_claimed if root_spec.separates_own_claims else claimed
            if not conflicts.isdisjoint(names):
                logger.debug("Dropping %s: overlaps a claimed group", root_spec)
                continue
            if root_cls.claims_members:
                claimed |= names
            yield root_spec
        if root_cls is through:
            break


def _discover(pruner: DepthPruner, root_cls: type[RootSpec], claimed: frozenset[str]) -> Sequence[RootSpec]:
    """*root_cls*'s roots, reused while its :meth:`~RootSpec.discovery_key` holds.

    A key describes the :meth:`~RootSpec.discover` it was written for, so a
    subclass that overrides ``discover`` alone is discovered on every walk.
    """
    def owner(name: str) -> type:
        return next(cls for cls in root_cls.__mro__ if name in vars(cls))

    key = None
    if issubclass(owner("discovery_key"), owner("discover")):
        key = root_cls.discovery_key(pruner, claimed)
    if key is None:
        return root_cls.discover(pruner, claimed=claimed)
    cached = pruner._discovered_roots.get(root_cls)
    if cached is not None and cached[0] == key:
        return cached[1]
    roots = tuple(root_cls.discover(pruner, claimed=claimed))
    pruner._discovered_roots[root_cls] = (key, roots)
    return roots


def resolve_root_spec(pruner: DepthPruner, key: tuple[type[RootSpec], Hashable]) -> RootSpec | None:
    """The live root whose ``(type(root), root.key)`` is *key*, or ``None``."""
    return next((rs for rs in iter_root_specs(pruner, through=key[0])
                 if (type(rs), rs.key) == key), None)
