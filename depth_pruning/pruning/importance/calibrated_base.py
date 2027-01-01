# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""Base classes of the scorers that calibration fills, one per role.

:class:`BaseActivationDepthImportance` runs the calibration, keeps its
result and revision, and answers whether they cover a group.
:class:`CalibratedWidthImportance` holds the channel stores that the same
calibration fills. :class:`PrunerSlot` is the pruner binding that the
shallow copies of a width scorer share.
"""
from __future__ import annotations

from abc import abstractmethod
from collections.abc import Iterable
from copy import copy
from typing import TYPE_CHECKING, ClassVar

import torch
from torch_pruning.pruner import importance as tp_importance

from depth_pruning.errors import InvalidWidthPlan, MissingGradients, MissingMeasurements
from depth_pruning.pruning.calibration.planning import plan_width_measurements
from depth_pruning.pruning.calibration.results import CalibrationResult, unrecorded
from depth_pruning.pruning.calibration.runner import CalibrationRunner
from depth_pruning.pruning.importance import numerics
from depth_pruning.pruning.importance.interface import DepthImportance, MeasurementRequirements
from depth_pruning.pruning.width.selection import ChannelChooser

if TYPE_CHECKING:
    from torch_pruning.dependency import Group

    from depth_pruning.pruner import DepthPruner
    from depth_pruning.pruning.calibration.planning import ActivationMeasurementPlan, ActivationSite


class PrunerSlot:
    """Share the bound pruner and calibration version across shallow copies.

    The original width scorer and the copy used by the pruner share this
    slot so both can check which graph produced the stored measurements.
    """

    __slots__ = ("pruner", "graph_version")

    def __init__(self) -> None:
        self.pruner: DepthPruner | None = None
        #: ``pruner.graph_version`` at the calibration that filled the stores, else ``None``.
        self.graph_version: int | None = None


class CalibratedWidthImportance(tp_importance.Importance, ChannelChooser):
    """Base class for channel scorers that use measurements from the current graph.

    A shared depth scorer populates ``scores`` and ``scores_in`` during
    ``pruner.calibrate``. Otherwise use ``pruner.calibrate_width``. These
    stores hold one vector per measured module output or consumer input.

    If you populate the stores yourself, call ``mark_calibrated(pruner)``
    after filling them for each new graph. Set ``aligns_channels`` when a
    subclass also needs signed scores and pairwise alignment costs.
    """

    aligns_channels: ClassVar[bool] = False
    """Whether calibration also records what an aligned channel choice reads."""

    def __init__(
        self,
        scores: dict[int, torch.Tensor] | None = None,
        scores_in: dict[int, torch.Tensor] | None = None,
    ):
        #: out-channel store: ``id(module) -> |h · ∇h|`` per output channel
        self.scores: dict[int, torch.Tensor] = scores if scores is not None else {}
        #: in-channel store: consumer-specific ``|x · grad_input|`` vectors.
        self.scores_in: dict[int, torch.Tensor] = (
            scores_in if scores_in is not None else {}
        )
        #: The signed sums ``Σ_samples |Σ_positions h_c · ∇h_c|`` at the sites of
        #: :attr:`scores`, whichever kernel :meth:`channel_taylor` uses.
        self.signed_scores: dict[int, torch.Tensor] = {}
        #: The same at the sites of :attr:`scores_in`.
        self.signed_scores_in: dict[int, torch.Tensor] = {}
        #: pair-cost store: ``measurement key -> [C_x, C_y]`` costs of reading
        #: channel ``i`` of a boundary's input where channel ``j`` of its
        #: output was expected (:func:`numerics.pair_taylor`).
        self.pair_costs: dict[str, torch.Tensor] = {}
        #: The sites that the last calibration observed without a gradient, so their channels have no scores.
        self.unmeasured: set[ActivationSite] = set()
        #: Activation types that an out-channel convention prefers; set
        #: automatically during depth calibration.
        self.act_types: tuple[type, ...] = ()
        #: The pruner whose declared width units govern some cascades and
        #: the graph the stores were filled on; shallow copies share it.
        self.bound = PrunerSlot()

    def bind_pruner(self, pruner: DepthPruner) -> None:
        """Bind the pruner for this scorer and every shallow copy of it."""
        if self.bound.pruner is not pruner:
            self.bound.graph_version = None
        self.bound.pruner = pruner

    def calibrated_for(self, pruner: DepthPruner) -> bool:
        """Check that measurements belong to this pruner and its current graph version."""
        return self.bound.pruner is pruner and self.bound.graph_version == pruner.graph_version

    def filled_by(self, depth_scorer) -> bool:
        """Check whether *depth_scorer* calibrates this width scorer or a copy sharing its measurements."""
        return getattr(depth_scorer, "fills_width_scorer", False) and depth_scorer.width_scorer.bound is self.bound

    def mark_calibrated(self, pruner: DepthPruner) -> None:
        """Associate the latest width measurements with the current graph version."""
        self.bind_pruner(pruner)
        self.bound.graph_version = pruner.graph_version

    def forget_calibration(self) -> None:
        """Clear all measurements and discard the recorded graph version."""
        for store in (self.scores, self.scores_in, self.signed_scores, self.signed_scores_in, self.pair_costs,
                      self.unmeasured):
            store.clear()
        self.bound.graph_version = None

    def note_unmeasured(self, sites: Iterable[ActivationSite]) -> None:
        """Record which observed sites received no channel scores."""
        modules = [site for site in sites if site.module is not None]
        self.unmeasured.update(unrecorded(modules, self.scores, self.scores_in))

    def lacks_gradients(self, cascade: Group) -> bool:
        """Check whether a planned observation site for *cascade* received no gradient.

        Use this when the cascade has no score. A site that calibration cannot
        observe is unsupported even if the loss changes.
        """
        pruner = self.bound.pruner
        if pruner is None or not self.unmeasured:
            return False
        try:
            return not self.unmeasured.isdisjoint(plan_width_measurements(pruner, (cascade,)))
        except ValueError:
            return False

    @abstractmethod
    def channel_taylor(self, activation: torch.Tensor, grad: torch.Tensor, channel_axis: int) -> torch.Tensor:
        """One score per channel of *activation*, given the loss gradient at it."""


_NOT_CALIBRATED = "The depth scorer is not calibrated for this graph; call pruner.calibrate(forward_fn)"


class BaseActivationDepthImportance(DepthImportance):
    """Base class for depth scorers that measure activations during calibration.

    ``calibration_result`` holds the latest measurements. Inspect ``scores``
    and ``measurement_plan`` for per-group results and skipped boundaries.
    """

    supports_addition_groups = True
    align_bypass = staticmethod(numerics.align_bypass)

    def __init__(self, width_scorer=None, pruner=None):
        #: The width scorer that selects the channels the depth scores are taken at.
        self.width_scorer = width_scorer
        #: The pruner this scorer is bound to; ``None`` until :meth:`bind_pruner`.
        self.pruner = None
        self.calibration_revision = 0
        # An activation width scorer reads the channel scores this scorer records.
        self.calibration_result = CalibrationResult(
            channel_scores=width_scorer.scores if self.fills_width_scorer else {},
            channel_scores_in=width_scorer.scores_in if self.fills_width_scorer else {},
            pair_costs=width_scorer.pair_costs if self.fills_width_scorer else {},
        )
        if pruner is not None:
            self.bind_pruner(pruner)

    @property
    def scores(self) -> dict[str, float]:
        """Depth score per measurement key."""
        return self.calibration_result.scores

    @property
    def measurement_plan(self) -> ActivationMeasurementPlan:
        """Planned boundaries and the reasons unsupported groups are unscored."""
        return self.calibration_result.plan

    @property
    def fills_width_scorer(self) -> bool:
        """Whether calibration also fills ``width_scorer``, in a first pass of its own if any channels need it."""
        return isinstance(self.width_scorer, CalibratedWidthImportance)

    def bind_pruner(self, pruner):
        """Bind the depth and shared width scorers, clearing measurements if the pruner changes."""
        if self.pruner is not None and self.pruner is not pruner:
            self.cleanup()
        self.pruner = pruner
        if self.fills_width_scorer:
            self.width_scorer.bind_pruner(pruner)

    def calibrate(self, model, forward_fn, **kwargs):
        """Run the calibration passes for this scorer on the current graph. Keyword arguments are for subclasses."""
        CalibrationRunner(self).calibrate(model, forward_fn)

    def cleanup(self):
        """Clear depth measurements and any shared width calibration."""
        self.calibration_revision += 1
        self.calibration_result.reset()
        if self.fills_width_scorer:
            self.width_scorer.forget_calibration()

    def calibrated_for(self, group) -> bool:
        """Check that calibration completed on *group*'s pruner and its current graph version."""
        result = self.calibration_result
        return (self.pruner is group.pruner and result.complete
                and result.graph_version == group.pruner.graph_version)

    def require_calibration(self, group) -> None:
        """Raise ``MissingMeasurements`` if calibration is missing or stale for *group*."""
        if not self.calibrated_for(group):
            raise MissingMeasurements(_NOT_CALIBRATED)

    def _refused(self, group, key: str) -> bool:
        """Whether calibration measured nothing for *key*. *group* keeps the reason, unless only gradients were missing."""
        plan = self.calibration_result.plan
        if key in plan.unsupported and key not in plan.missing:
            group.unsupported_reason = plan.unsupported[key]
        return key in plan.unsupported

    def require_gradients(self, group) -> None:
        """Raise the error that calibration kept for *group*, or ``MissingGradients`` if gradients are missing.

        A boundary that is unsupported for another reason needs no check.
        """
        result, key = self.calibration_result, group.root_spec.measurement_key
        plan = result.plan
        if key in plan.missing:
            raise copy(plan.missing[key])
        depth = plan.depth.get(key)
        if depth is None or key in plan.unsupported:
            return
        sites = plan_width_measurements(group.pruner, plan.width_groups.get(key, ()))
        if depth.width_cost_site is not None:
            sites.add(depth.width_cost_site)
        if key not in result.scores or unrecorded(
                sites, result.channel_scores, result.channel_scores_in, result.value_channel_scores):
            raise MissingGradients("activation", "depth")

    def width_plan_for(self, group):
        """Return the calibrated width plan for *group* on the live graph, or ``None`` if there is no plan.

        Raise ``MissingMeasurements`` for missing or stale measurements and
        ``InvalidWidthPlan`` if calibration rejected the plan.
        """
        self.require_calibration(group)
        result = self.calibration_result
        key = group.root_spec.measurement_key
        plan = result.width_plans.get(key)
        if plan is None and key in result.plan.unsupported:
            if key in result.plan.missing:
                raise copy(result.plan.missing[key])
            raise InvalidWidthPlan(result.plan.unsupported[key])
        return None if plan is None else group.root_spec.live_width_plan(plan)

    def width_measurement_scorer(self):
        """Activation vector evaluator, if this policy needs width measurements."""
        return None

    @abstractmethod
    def measurement_requirements(self, measurement) -> MeasurementRequirements:
        """Declare supported sites, gradient requirements, and accumulation."""

    @abstractmethod
    def measure_depth(self, measurement, x, y, grad, alignment) -> float | None:
        """Score a boundary observation or return ``None`` for an invalid measurement.

        For input-only observations, ``y`` is ``None`` and ``grad`` belongs
        to ``x``. Otherwise ``grad`` belongs to ``y`` and ``x`` is the
        optional bypass input.
        """
