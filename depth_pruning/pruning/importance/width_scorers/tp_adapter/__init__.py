# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""Pruning-aware Torch-Pruning scorers for declared width units and RMSNorm.

:mod:`.wrap` decides when to wrap a scorer and builds the wrapper class;
:mod:`.reduce` analyses a dependency group and reduces its rows.
"""

from depth_pruning.pruning.importance.width_scorers.tp_adapter.wrap import (
    HandlerRegistry,
    PruningAwareGroupMagnitudeImportance,
    PruningAwareGroupTaylorImportance,
    build_handler_registry,
    make_pruning_aware_importance,
    needs_handler_wrap,
    should_wrap_handler_scorer,
)

__all__ = [
    "PruningAwareGroupMagnitudeImportance",
    "PruningAwareGroupTaylorImportance",
    "HandlerRegistry",
    "build_handler_registry",
    "make_pruning_aware_importance",
    "needs_handler_wrap",
    "should_wrap_handler_scorer",
]
