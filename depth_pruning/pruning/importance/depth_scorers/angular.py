# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""Measure how much a residual branch changes the direction of its input."""
from __future__ import annotations

from depth_pruning.pruning.importance import numerics
from depth_pruning.pruning.importance.calibrated_base import BaseActivationDepthImportance
from depth_pruning.pruning.importance.interface import MeasurementRequirements


class DepthAngularImportance(BaseActivationDepthImportance):
    """Rank groups by the angle between a residual output and its replacement.

    This applies to width-preserving addition groups and to custom groups
    that feed directly into a sum. Calibration needs forward passes only.
    For vectors and batches of vectors the score is the mean angle divided
    by π. For batches of token sequences it uses the last token.
    """

    angular_distance = staticmethod(numerics.angular_distance)

    def __init__(self, pruner=None):
        super().__init__(pruner=pruner)

    def measurement_requirements(self, measurement):
        """Request both sides of a residual boundary without gradients."""
        reason = None if measurement.residual else "Angular importance supports residual boundaries only"
        return MeasurementRequirements(needs_gradient=False, reduction="mean", unsupported_reason=reason)

    def measure_depth(self, measurement, x, y, grad, alignment):
        """Return the normalized angle for matching vectors or sequences, or ``None`` otherwise."""
        if x.shape != y.shape or x.ndim not in (1, 2, 3):
            return None
        return self.angular_distance(x, y)

    def score_group(self, group):
        """Read the calibrated angle, or return infinity for an unsupported boundary."""
        pair = group.root_spec.measurement_pair
        self.require_calibration(group)
        if pair is None:
            return float("inf")
        if self._refused(group, pair[1]):
            return float("inf")
        return self.calibration_result.scores.get(pair[1], float("inf"))
