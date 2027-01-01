# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""Observation and calibration lifecycle for pruning importance scorers.

Planners select measurement sites (:mod:`.planning`); scorers provide
numerical policies. This package runs the measurements and owns temporary
hooks and model state. What a calibration measured lands in a
:class:`~.results.CalibrationResult`.
"""

from depth_pruning.pruning.calibration.hooks import HookSession
from depth_pruning.pruning.calibration.planning import (
    ActivationMeasurementPlan,
    ActivationSite,
    ChainHookSites,
    DepthMeasurementPlan,
    WidthFrontierSite,
    plan_activation_measurements,
    plan_module_activation_site,
    plan_width_measurements,
    resolve_width_activation_frontier,
)
from depth_pruning.pruning.calibration.results import CalibrationResult

__all__ = [
    "ActivationMeasurementPlan",
    "ActivationSite",
    "CalibrationResult",
    "CalibrationRunner",
    "ChainHookSites",
    "DepthMeasurementPlan",
    "HookSession",
    "WidthFrontierSite",
    "calibration_state",
    "plan_activation_measurements",
    "plan_module_activation_site",
    "plan_width_measurements",
    "resolve_width_activation_frontier",
]


def __getattr__(name):
    # The runner imports root discovery, and the roots import this package's
    # planning module, so the runner loads on first use.
    if name in ("CalibrationRunner", "calibration_state"):
        from depth_pruning.pruning.calibration import runner
        return getattr(runner, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
