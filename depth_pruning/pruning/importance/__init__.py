# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""Score pruning groups and the channel edits they require.

A depth scorer ranks whole groups. A width scorer chooses channels
when a removal changes the width. The default weight Taylor scorers
both read parameter gradients. Choose each scorer independently and
supply the measurements that each one needs.

To add a depth scorer, implement :meth:`DepthImportance.score_group`.
For scores that depend on the full ranking, also implement
:meth:`DepthImportance.score_groups` and set ``scores_in_batch = True``.
"""

from depth_pruning.pruning.importance.depth_scorers.aggregate import AggregateDepthImportance
from depth_pruning.pruning.importance.depth_scorers.weight_terms import (
    score_d,
    score_params,
    score_residual,
)
from depth_pruning.pruning.importance.width_scorers.terms import (
    overlap_importance_at_indices,
    score_cascade_per_channel,
)
from depth_pruning.pruning.importance.width_scorers.tp_adapter.wrap import (
    make_pruning_aware_importance,
    needs_handler_wrap,
    should_wrap_handler_scorer,
)
from depth_pruning.pruning.importance.interface import (
    DepthImportance,
    MeasurementRequirements,
    WidthImportance,
    unscorable,
)
from depth_pruning.pruning.importance.calibrated_base import BaseActivationDepthImportance, CalibratedWidthImportance
from depth_pruning.pruning.importance.depth_scorers.activation import DepthActivationImportance
from depth_pruning.pruning.importance.depth_scorers.angular import DepthAngularImportance
from depth_pruning.pruning.importance.width_scorers.activation import WidthActivationImportance
from depth_pruning.pruning.importance.width_scorers.recorded_scores import (
    activation_scores_for_group,
    group_out_handlers,
)
from depth_pruning.pruning.importance.width_scorers.unit_scorers import ChannelScorer, UnitScorer

__all__ = [
    # Scorer interfaces and extension points
    "DepthImportance",
    "WidthImportance",
    "MeasurementRequirements",
    "CalibratedWidthImportance",
    "unscorable",
    # Score-term helpers
    "score_cascade_per_channel",
    "score_d",
    "overlap_importance_at_indices",
    "score_params",
    "score_residual",
    # Pruning-aware TP scorer factory
    "make_pruning_aware_importance",
    "needs_handler_wrap",
    "should_wrap_handler_scorer",
    # Concrete implementations
    "WidthActivationImportance", "DepthActivationImportance",
    "BaseActivationDepthImportance", "DepthAngularImportance",
    "activation_scores_for_group",
    "group_out_handlers",
    "AggregateDepthImportance",
    # Unit scorers
    "UnitScorer",
    "ChannelScorer",
]
