# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""Calibration passes: plan, subscribe, accumulate, and restore the model.

:class:`CalibrationRunner` runs a depth scorer's calibration. It writes to
that scorer's
:class:`~depth_pruning.pruning.calibration.results.CalibrationResult`,
whose channel stores are a calibrated width scorer's own, and keeps its
own temporary state. :func:`calibrate_width` fills a calibrated width
scorer in one pass of its own, without a depth scorer. For a width scorer
that chooses kept sets, either width pass also records the signed
per-channel sums and the pair costs that the choice reads.
"""
from __future__ import annotations

import gc
from collections.abc import Callable
from contextlib import contextmanager
from copy import copy
from typing import TYPE_CHECKING

import torch

from depth_pruning.errors import InvalidWidthPlan, MissingMeasurements
from depth_pruning.pruning.calibration.hooks import HookSession
from depth_pruning.pruning.calibration.planning import (
    channel_choice_boundary,
    plan_activation_measurements,
    plan_width_measurements,
    plan_width_sites,
)
from depth_pruning.pruning.discovery import iter_root_specs
from depth_pruning.pruning.importance.numerics import (
    activation_channel_axis,
    channel_dim,
    channel_taylor,
    has_channels,
    pair_taylor,
    without_channels,
)
from depth_pruning.pruning.width import selection
from depth_pruning.pruning.width.transform import bypass_remove_indices_for_width_plan, output_channels_lost

if TYPE_CHECKING:
    from depth_pruning.graph.addition.spec import Replacement
    from depth_pruning.pruner import DepthPruner
    from depth_pruning.pruning.calibration.planning import ActivationSite
    from depth_pruning.pruning.importance.calibrated_base import CalibratedWidthImportance
    from depth_pruning.pruning.importance.interface import CalibrationTarget


@contextmanager
def calibration_state(model):
    """Restore flags and existing parameter gradients on success or failure."""
    parameters = [(p, p.requires_grad, p.grad) for p in model.parameters()]
    training = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        for p, _, _ in parameters:
            p.requires_grad_(False)
        model.zero_grad(set_to_none=True)
        yield
    finally:
        for p, requires_grad, grad in parameters:
            p.requires_grad_(requires_grad)
            p.grad = grad
        for module, flag in training:
            module.training = flag
        gc.collect()


def _add(store: dict, key, value: torch.Tensor) -> None:
    if key in store:
        store[key] += value
    else:
        store[key] = value


def _width_observer(session: Callable[[], HookSession], evaluator, site: ActivationSite,
                    store: dict, key, signed: dict | None = None) -> Callable:
    """Observe *site*: on the backward pass, add its per-channel scores to ``store[key]``.

    *session* returns the hook session of the pass that is running, and
    *evaluator* computes the scores (``channel_taylor``). With *signed*,
    the signed per-channel sums are added to ``signed[key]`` as well. A
    value without a gradient is not observed.
    """
    def observe(value):
        if not torch.is_tensor(value) or not value.requires_grad:
            return
        held = [value.detach().clone()]

        def backward(grad):
            snapshot, held[0] = held[0], None
            if snapshot is None:
                return
            axis = activation_channel_axis(site.module, snapshot)
            _add(store, key, evaluator.channel_taylor(snapshot, grad, axis).cpu())
            if signed is not None:
                _add(signed, key, channel_taylor(snapshot, grad, axis, multivariable=True).cpu())

        session().watch_gradient(value, backward)
    return observe


def _kept_value(value: torch.Tensor, replacement: Replacement | None) -> torch.Tensor:
    """A copy of *value* as a removal leaves it: an addition may keep a multiple of its input."""
    snapshot = value.detach().clone()
    return snapshot if replacement is None else replacement.evaluate(snapshot)


def _pair_observers(session: Callable[[], HookSession], store: dict, key: str,
                    replacement: Replacement | None = None) -> tuple[Callable, Callable]:
    """Observe one depth boundary: on the backward pass, add its pair costs to ``store[key]``.

    The first observer keeps the boundary's input ``X``, or what the
    addition's *replacement* makes of it; the second reads its output
    ``Y`` and watches the gradient there. A boundary is left unmeasured,
    with no entry in *store*, when its costs would be more than
    ``selection.MAX_PAIR_COSTS`` numbers or when ``X`` and ``Y`` differ
    outside the channel axis.
    """
    held: list[torch.Tensor] = []
    refused = False

    def refuse():
        nonlocal refused
        refused = True
        store.pop(key, None)

    def keep_x(value):
        held[:] = [_kept_value(value, replacement)] if torch.is_tensor(value) and not refused else []

    def observe_y(value):
        x = held.pop() if held else None
        if x is None or refused or not torch.is_tensor(value) or not value.requires_grad:
            return
        axis = channel_dim(value)
        if x.dim() != value.dim() or x.shape[axis] * value.shape[axis] > selection.MAX_PAIR_COSTS:
            refuse()
            return
        snapshots = [(x, value.detach().clone())]

        def backward(grad):
            pair, snapshots[0] = snapshots[0], None
            if pair is None or refused:
                return
            costs = pair_taylor(pair[0], pair[1], grad)
            if costs is None:
                refuse()
            else:
                _add(store, key, costs.cpu())

        session().watch_gradient(value, backward)

    return keep_x, observe_y


def calibrate_width(pruner: DepthPruner, width_scorer: CalibratedWidthImportance, forward_fn: Callable) -> None:
    """Fill *width_scorer*'s channel stores for *pruner*'s graph in one pass, without a depth scorer.

    The pass observes every site that a channel selection on the graph
    reads (:func:`~depth_pruning.pruning.calibration.planning.plan_width_sites`)
    and ends the channel selections made so far. Scores at an FX value
    that no module stands for are not kept: only a depth scorer's width
    cost reads them. A scorer that chooses kept sets also gets the pair
    costs of every boundary that offers the choice. If the pass fails, the
    stores are left empty.
    """
    width_scorer.forget_calibration()
    pruner.invalidate_selections()
    width_scorer.bind_pruner(pruner)
    width_scorer.act_types = tuple(pruner.act_types)
    running: list[HookSession] = []
    reached: set[ActivationSite] = set()

    aligned = width_scorer.aligns_channels

    def observer(site: ActivationSite) -> Callable:
        incoming = site.kind == "input"
        store = width_scorer.scores_in if incoming else width_scorer.scores
        signed = (width_scorer.signed_scores_in if incoming else width_scorer.signed_scores) if aligned else None
        record = _width_observer(lambda: running[0], width_scorer, site, store, id(site.module), signed)

        def observe(value):
            reached.add(site)
            record(value)
        return observe

    try:
        sites, _, boundaries = plan_width_sites(pruner, iter_root_specs(pruner))
        callbacks = {site: [observer(site)] for site in sites if site.module is not None}
        planned = bool(callbacks)
        for key, depth in (boundaries.items() if aligned else ()):
            keep_x, observe_y = _pair_observers(lambda: running[0], width_scorer.pair_costs, key, depth.replacement)
            callbacks.setdefault(depth.x, []).append(keep_x)
            callbacks.setdefault(depth.y, []).append(observe_y)
        model = pruner.model
        try:
            with calibration_state(model), HookSession(pruner._fx_graph) as session:
                running.append(session)
                session.install(callbacks)
                forward_fn(model)
        finally:
            callbacks.clear()
            running.clear()
        if planned and not reached:
            raise RuntimeError(
                "Width calibration did not run the traced graph; forward_fn must run pruner.model "
                "or a module that calls it")
    except BaseException:
        width_scorer.forget_calibration()
        pruner._addition_state.invalidate_width_plans()
        raise
    width_scorer.note_unmeasured(sites)
    width_scorer.mark_calibrated(pruner)


class CalibrationRunner:
    """Run the existing measurement plan using a scorer's declared requirements."""

    def __init__(self, scorer: CalibrationTarget):
        self.scorer = scorer
        self.callbacks = {}
        self.session = None
        #: Depth keys whose boundary a pass reached, for the traced-graph check.
        self.observed_depth: set[str] = set()

    def prepare_sites(self):
        """Plan measurements for the current graph and skip unsupported boundaries."""
        scorer = self.scorer
        result = scorer.calibration_result
        plan = plan_activation_measurements(scorer.pruner, iter_root_specs(scorer.pruner), scorer)
        rejected = False
        for key, measurement in plan.depth.items():
            reason = scorer.measurement_requirements(measurement).unsupported_reason
            if reason:
                plan.unsupported[key] = reason
                rejected = True
        if rejected:
            # Rejected groups must not make forward-only calibration request gradients.
            plan.width_sites = set()
            for key, groups in plan.width_groups.items():
                if key not in plan.unsupported:
                    plan.width_sites.update(plan_width_measurements(scorer.pruner, groups))
        result.plan = plan
        result.graph_version = scorer.pruner.graph_version
        return plan

    def compute_bypass_plans(self):
        """Record the channel alignment for each bypass before measuring depth."""
        scorer = self.scorer
        result = scorer.calibration_result
        result.bypass_plans.clear()
        result.width_plans.clear()
        # Additions use the calibration scorer. Other roots consult the pruner's
        # width scorer, which may need its own calibration before this pass.
        pruner = scorer.pruner
        pruner_selects = pruner.width_calibrated or pruner.width_importance.filled_by(scorer)
        for key, measurement in result.plan.depth.items():
            if key in result.plan.unsupported:
                continue
            rs = measurement.root_spec
            plan = None
            low, high = 0, 0
            if measurement.needs_width:
                if not pruner_selects and not measurement.residual:
                    self._leave_out(key, MissingMeasurements(
                        "The width scorer is not calibrated for this graph; call "
                        "pruner.calibrate_width(forward_fn) before pruner.calibrate(forward_fn)"))
                    continue
                low, high = rs.width_bounds()
                try:
                    plan = rs.plan_width(scorer.width_scorer, refresh=True)
                except MissingMeasurements as exc:
                    # Defer the error until a ranking actually includes this group.
                    self._leave_out(key, exc)
                    continue
                except InvalidWidthPlan as exc:
                    result.plan.unsupported[key] = str(exc)
                    continue
                except Exception as exc:
                    raise RuntimeError(f"Could not select width channels for {rs.label}: {exc}") from exc
                if plan is None:
                    result.plan.unsupported[key] = "Required width measurements or channel plan are missing"
                    continue
                result.width_plans[key] = plan
            remove = (bypass_remove_indices_for_width_plan(plan) if plan is not None
                      else torch.tensor([], dtype=torch.long))
            result.bypass_plans[key] = (remove, low - len(output_channels_lost(plan)), high)

    def _leave_out(self, key: str, error: MissingMeasurements) -> None:
        """Measure no depth score for *key*, and keep *error* for the ranking that asks for one."""
        plan = self.scorer.calibration_result.plan
        plan.unsupported[key] = str(error)
        plan.missing[key] = copy(error)   # without the traceback, which would hold this run's frames

    def prepare_callbacks(self, measurements, *, accumulate_act=True, bypass=True, alignment=False):
        """Subscribe the width sites (*accumulate_act*) and the depth boundaries (*bypass*) of one pass.

        With *alignment*, a width scorer that chooses kept sets also gets
        its signed per-channel sums and the pair costs of every boundary
        that offers the choice.
        """
        scorer = self.scorer
        result = scorer.calibration_result
        callbacks = {}

        def subscribe(site, callback):
            callbacks.setdefault(site, []).append(callback)

        width_evaluator = scorer.width_measurement_scorer()
        aligned = scorer.width_scorer if (
            alignment and scorer.fills_width_scorer and scorer.width_scorer.aligns_channels) else None

        def width_callback(site):
            signed = None
            if site.module is None:
                store, key = result.value_channel_scores, site.node_name
            else:
                incoming = site.kind == "input"
                store = result.channel_scores_in if incoming else result.channel_scores
                key = id(site.module)
                if aligned is not None:
                    signed = aligned.signed_scores_in if incoming else aligned.signed_scores
            return _width_observer(lambda: self.session, width_evaluator, site, store, key, signed)

        if accumulate_act and measurements.width_sites:
            if width_evaluator is None:
                raise ValueError("Scorer has no activation width measurement evaluator")
            for site in measurements.width_sites:
                subscribe(site, width_callback(site))
            for key, depth in (measurements.depth.items() if aligned is not None else ()):
                if key not in measurements.unsupported and channel_choice_boundary(depth):
                    keep_x, observe_y = _pair_observers(
                        lambda: self.session, result.pair_costs, key, depth.replacement)
                    subscribe(depth.x, keep_x)
                    subscribe(depth.y, observe_y)

        for key, measurement in (measurements.depth.items() if bypass else ()):
            if key in measurements.unsupported:
                continue
            requirements = scorer.measurement_requirements(measurement)
            if requirements.unsupported_reason:
                measurements.unsupported[key] = requirements.unsupported_reason
                continue
            captured = []

            def keep_x(value, held=captured, replacement=measurement.replacement):
                held[:] = [_kept_value(value, replacement)] if torch.is_tensor(value) else []

            def observe_depth(value, held=captured, measurement=measurement, key=key, requirements=requirements):
                self.observed_depth.add(key)
                if not torch.is_tensor(value):
                    return
                if requirements.input_only:
                    x = value.detach().clone()
                else:
                    x = held.pop() if held else None
                if requirements.needs_x and x is None:
                    return
                if requirements.needs_gradient and not value.requires_grad:
                    return
                y = None if requirements.input_only else value.detach().clone()
                snapshots = [(x, y)]

                def evaluate(grad=None):
                    pair, snapshots[0] = snapshots[0], None
                    if pair is None:
                        return
                    x, y = pair
                    alignment = result.bypass_plans.get(key, (torch.tensor([], dtype=torch.long), 0, 0))
                    lost = output_channels_lost(result.width_plans.get(key))
                    fits = not lost or all(has_channels(t, lost) for t in (y, grad) if t is not None)
                    if lost and fits:
                        y, grad = (None if t is None else without_channels(t, lost) for t in (y, grad))
                    score = scorer.measure_depth(measurement, x, y, grad, alignment) if fits else None
                    if score is None:
                        measurements.unsupported[key] = "Invalid boundary alignment or unsupported tensor layout"
                        return
                    result.scores[key] = result.scores.get(key, 0.0) + score
                    result.observation_counts[key] = result.observation_counts.get(key, 0) + 1

                if requirements.needs_gradient:
                    self.session.watch_gradient(value, evaluate)
                else:
                    evaluate()

            if requirements.input_only:
                subscribe(measurement.x, observe_depth)
            else:
                if requirements.needs_x:
                    subscribe(measurement.x, keep_x)
                subscribe(measurement.y, observe_depth)
        self.callbacks = callbacks

    def run_pass(self, model, forward_fn):
        """Run the callback once with temporary probes and frozen model parameters."""
        graph = getattr(self.scorer.pruner, "_fx_graph", None)
        try:
            with calibration_state(model), HookSession(graph) as session:
                self.session = session
                session.install(self.callbacks)
                forward_fn(model)
        finally:
            self.callbacks.clear()

    def finalize(self, measurements):
        """Average scores for measurements that requested a mean over observations."""
        scorer = self.scorer
        result = scorer.calibration_result
        for key, measurement in measurements.depth.items():
            if scorer.measurement_requirements(measurement).reduction == "mean":
                count = result.observation_counts.get(key, 0)
                if count:
                    result.scores[key] /= count

    def calibrate(self, model, forward_fn):
        """Replace old measurements and discard partial results if any pass fails."""
        scorer = self.scorer
        if scorer.pruner is None:
            raise RuntimeError("bind_pruner() must be called before calibrate")
        scorer.cleanup()
        scorer.pruner.invalidate_selections()
        try:
            self._measure(model, forward_fn)
        except BaseException:
            scorer.cleanup()
            scorer.pruner._addition_state.invalidate_width_plans()
            raise

    def _measure(self, model, forward_fn):
        scorer = self.scorer
        if scorer.fills_width_scorer:
            scorer.width_scorer.act_types = tuple(scorer.pruner.act_types)
        measurements = self.prepare_sites()
        if scorer.fills_width_scorer and measurements.width_sites:
            self.prepare_callbacks(measurements, accumulate_act=True, bypass=False, alignment=True)
            self.run_pass(model, forward_fn)
            scorer.width_scorer.note_unmeasured(measurements.width_sites)
            self.compute_bypass_plans()
            self.prepare_callbacks(measurements, accumulate_act=False, bypass=True)
            self.run_pass(model, forward_fn)
        else:
            self.compute_bypass_plans()
            self.prepare_callbacks(measurements, accumulate_act=True, bypass=True)
            self.run_pass(model, forward_fn)
        residual_keys = {key for key, site in measurements.depth.items()
                         if site.residual and key not in measurements.unsupported}
        if residual_keys and not residual_keys.intersection(self.observed_depth):
            raise RuntimeError("Calibration did not run the traced graph; calibrate pruner.model or a module that calls it")
        self.finalize(measurements)
        scorer.calibration_result.complete = True
        if scorer.fills_width_scorer:
            scorer.width_scorer.mark_calibrated(scorer.pruner)
