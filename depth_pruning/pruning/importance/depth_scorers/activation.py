# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""Estimate the change in loss from a removal using activation Taylor scores."""
from __future__ import annotations

import math
from typing import TYPE_CHECKING

from torch_pruning.pruner import importance as tp_importance

from depth_pruning.pruning.importance import numerics
from depth_pruning.pruning.importance.calibrated_base import BaseActivationDepthImportance
from depth_pruning.pruning.importance.interface import (
    MeasurementRequirements,
    unscorable,
    unscorable_regime,
)
from depth_pruning.pruning.importance.width_scorers.activation import WidthActivationImportance
from depth_pruning.pruning.importance.width_scorers.unit_scorers import plan_unit_scorer

if TYPE_CHECKING:
    from depth_pruning.pruning.group import PruningGroup


def _scored_at_input(measurement) -> bool:
    """Whether *measurement* is a full branch that its merge drops or reads as zero."""
    return measurement.full_branch and numerics.full_branch_bypass_constant(measurement.merge_target) == 0


class DepthActivationImportance(BaseActivationDepthImportance):
    """Estimate the first-order change in loss from bypassing a group and trimming channels.

    Call ``pruner.calibrate(forward_fn)`` with a task loss and backward
    pass. For a bypass from ``X`` to ``Y``, sum ``|(Y − X) · ∂L/∂Y|``
    elementwise after aligning channels. A full transform branch dropped
    from a sum or concatenation uses its own input sensitivity, which misses
    what a bias or normalization adds. A branch that disappears from a
    product is measured against a replacement of one.

    Args:
        width_scorer: Chooses channels for additions that change width.
            The pruner's ``width_importance`` chooses them for all other
            groups. The default weight Taylor scorer needs a separate
            backward pass before calibration. To share activation
            measurements, pass the pruner's ``WidthActivationImportance``
            instance here too. Calibration can then run *forward_fn*
            twice, once for channels and once for groups.
        pruner: Optional pruner to bind. ``DepthPruner`` binds its own scorer.
        multivariable: Sum over spatial or token positions within each
            sample and channel before taking the absolute value. A change
            takes effect at the next calibration. A shared activation
            width scorer uses its own setting for channels.
    """

    supports_addition_width = True

    def __init__(self, width_scorer=None, pruner=None, *, multivariable=False):
        self.multivariable = multivariable
        if width_scorer is None:
            width_scorer = tp_importance.GroupTaylorImportance(group_reduction="sum", normalizer=None)
        super().__init__(width_scorer, pruner)

    def width_measurement_scorer(self):
        """Use the shared width scorer or collect channel costs in this calibration result."""
        if self.fills_width_scorer:
            return self.width_scorer
        result = self.calibration_result
        return WidthActivationImportance(result.channel_scores, result.channel_scores_in,
                                         multivariable=self.multivariable)

    def bypass_taylor(self, x, y, grad, **kwargs):
        """Estimate the loss change when *x* replaces *y*."""
        return numerics.bypass_taylor(x, y, grad, multivariable=self.multivariable, **kwargs)

    def residual_taylor(self, x, z, grad):
        """Estimate the loss change when *x* replaces residual output *z*."""
        return numerics.residual_taylor(x, z, grad, multivariable=self.multivariable)

    def measurement_requirements(self, measurement):
        """Choose input gradients for dropped branches and output gradients for other edits."""
        if _scored_at_input(measurement):
            return MeasurementRequirements(input_only=True)
        return MeasurementRequirements(needs_x=not measurement.full_branch)

    def measure_depth(self, measurement, x, y, grad, alignment):
        """Estimate the loss change at one boundary, returning ``None`` if alignment fails."""
        if _scored_at_input(measurement):
            per_channel = numerics.channel_taylor(
                x, grad, numerics.activation_channel_axis(measurement.x.module, x),
                multivariable=self.multivariable,
            )
            return float(per_channel.sum().item())
        remove, low, high = alignment
        if measurement.residual:
            aligned = self.align_bypass(x, y, grad, remove, low=low, high=high)
            return None if aligned is None else self.residual_taylor(*aligned)
        return self.bypass_taylor(x if x is not None else y, y, grad,
                                  full_branch=measurement.full_branch,
                                  merge_target=measurement.merge_target,
                                  remove_indices=remove, low=low, high=high)

    def score_group(self, group: PruningGroup) -> float:
        """Combine the calibrated bypass score with the cost of the selected channels."""
        self.require_calibration(group)
        score = self._removal_score(group)
        if math.isinf(score) and group.unsupported_reason is None:
            self.require_gradients(group)
        return score

    def _removal_score(self, group: PruningGroup) -> float:
        """The recorded score of *group* with its width cost, or ``inf`` when a measurement is missing."""
        rs = group.root_spec
        regime = None
        if rs.measurement_pair is None:
            # A residual boundary scores any root; a chain needs a declared regime.
            if not rs.regimes:
                return unscorable(group, self, f"{type(rs).__name__} roots")
            regime = rs.detect_regime()
        key = rs.measurement_key
        result = self.calibration_result
        if self._refused(group, key):
            return float("inf")
        if regime is not None and regime not in rs.regimes:
            return unscorable_regime(group, self, regime)
        bypass = result.scores.get(key, float("inf"))
        depth = result.plan.depth.get(key)
        if depth is None or not depth.needs_width:
            return bypass
        plan = self.width_plan_for(group)
        if plan is None:
            return float("inf")
        act_types = self.width_scorer.act_types if self.fills_width_scorer else ()
        match, unit_scorer = plan_unit_scorer(group.pruner, plan)
        width = unit_scorer.activation_cost(group.pruner, match, plan, result, rs,
                                            site=depth.width_cost_site, act_types=act_types)
        if width is None:
            return unscorable(group, self, unit_scorer.edits(plan))
        return bypass + width
