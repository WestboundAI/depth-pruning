# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""Record the channel choices used to score and apply a width edit."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any, TypeAlias

import torch
from torch.nn import Module
from torch_pruning.dependency import Group

from depth_pruning.graph.cat_ancestors import CatAncestorGroup

if TYPE_CHECKING:
    from depth_pruning.pruning.width.units import UnitMatch


@dataclass(frozen=True)
class WidthAction:
    """Map local input or output indices to their root channels for one module."""
    module: str
    direction: str
    indices: tuple[int, ...]
    roots: tuple[int, ...]


@dataclass(frozen=True)
class WidthTopology:
    """Dependencies and channel bundles that constrain an addition's width edit."""
    seed: str
    direction: str
    high: int
    low: int
    actions: tuple[WidthAction, ...]
    bundles: tuple[tuple[int, ...], ...]
    signature: tuple


@dataclass(frozen=True)
class WidthAlignmentPlan:
    """Channel removals and dependent edits selected for one addition on one graph revision."""
    group: str
    graph_version: int
    topology: WidthTopology
    removed: tuple[int, ...]
    actions: tuple[WidthAction, ...]
    selection_revision: int = 0

    @property
    def root_indices(self):
        """Removed root channels as a tensor of integer indices."""
        return torch.tensor(self.removed, dtype=torch.long)

    @property
    def kept(self):
        """Retained channels in their original order."""
        removed = set(self.removed)
        return tuple(i for i in range(self.topology.high) if i not in removed)


@dataclass(frozen=True, eq=False)
class ChannelSelection:
    """The channel scores a planner ranked a plan's full cascade by, and its scorer.

    A depth scorer that would score the cascade the same way reuses them
    (:func:`~depth_pruning.pruning.importance.width_scorers.terms.plan_channel_scores`).
    They describe the weights and gradients the planner read.
    """

    scores: torch.Tensor
    scorer: Any


class TransformWidthPlanType(str, Enum):
    """Apply cuts directly at the transform or upstream of a concatenation."""
    ANCESTORS = "ancestors"
    DIRECT = "direct"


@dataclass
class AncestorWidthSlice:
    """One ancestor module's planned channel removals."""

    ancestor_module: Module
    channels_to_prune: int
    indices: list[int]


@dataclass
class TransformWidthPlan:
    """Read-only channel selections for scoring and transform width pruning."""

    plan_type: TransformWidthPlanType
    full_group: Group
    high: int
    n_to_prune: int
    root_indices: torch.Tensor
    ancestor_slices: list[AncestorWidthSlice] = field(default_factory=list)
    root_overshoot_indices: list[int] | None = None
    cat_ancestor_groups: list[CatAncestorGroup] = field(default_factory=list)
    ancestor_importance: float | None = None
    #: The scores of a direct selection; ancestor plans score other groups.
    selection: ChannelSelection | None = None


@dataclass
class UnitWidthPlan:
    """A channel selection constrained by a declared unit, such as an attention head.

    ``root_indices`` refers to positions in the dependency group seeded at
    ``cascade_root``. The unit maps those positions to every coupled tensor.
    """

    full_group: Group
    high: int
    n_to_prune: int
    root_indices: torch.Tensor
    match: UnitMatch
    cascade_root: Module
    selection: ChannelSelection | None = None


WidthPlan: TypeAlias = TransformWidthPlan | UnitWidthPlan | WidthAlignmentPlan
