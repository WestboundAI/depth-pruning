# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""Width planning: the channels a width edit removes, chosen before any edit.

* :mod:`.plans` holds the plan records.
* :mod:`.selection` scores and selects channels.
* :mod:`.units` holds the width units: channels by default, and the
  interface a declared unit, such as attention heads, implements.
* :mod:`.transform` and :mod:`.alignment` plan the edits of transform roots
  and of width-aligned additions.
* :mod:`.edits` freezes a plan into width edits, checks them against the
  live graph, and applies them.
"""

from depth_pruning.pruning.width.alignment import bind_addition_width, plan_addition_width_prune
from depth_pruning.pruning.width.edits import ChannelAction, ChannelSeed, UnitSeed, WidthEdit
from depth_pruning.pruning.width.plans import (
    AncestorWidthSlice,
    TransformWidthPlan,
    TransformWidthPlanType,
    UnitWidthPlan,
    WidthAction,
    WidthAlignmentPlan,
    WidthPlan,
    WidthTopology,
)
from depth_pruning.pruning.width.transform import (
    bypass_remove_indices_for_width_plan,
    plan_transform_width_prune,
)
from depth_pruning.pruning.width.units import (
    ChannelUnit,
    UnitMatch,
    WidthUnit,
    plan_cascade_width,
)

__all__ = [
    "AncestorWidthSlice",
    "ChannelAction",
    "ChannelSeed",
    "ChannelUnit",
    "TransformWidthPlan",
    "TransformWidthPlanType",
    "UnitMatch",
    "UnitSeed",
    "UnitWidthPlan",
    "WidthAction",
    "WidthAlignmentPlan",
    "WidthEdit",
    "WidthPlan",
    "WidthTopology",
    "WidthUnit",
    "bind_addition_width",
    "bypass_remove_indices_for_width_plan",
    "plan_addition_width_prune",
    "plan_cascade_width",
    "plan_transform_width_prune",
]
