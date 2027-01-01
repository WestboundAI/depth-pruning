# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""Unit scorers: how a width edit in one width unit is measured and what it costs.

A :class:`~depth_pruning.pruning.width.units.WidthUnit` decides which
channels one width edit removes together. Its unit scorer decides how
calibration observes those channels and what removing them costs. The
pruner keeps one unit scorer per declared match, and a
:class:`ChannelScorer` for every cascade that no declared unit governs, so
calibration planning and the scorers ask the pruner for a unit scorer
instead of importing one.

The hooks of :class:`UnitScorer` behave like channels, and a unit scorer
overrides only the hooks whose rules differ. Each hook receives the pruner
and the match, which is ``None`` for a cascade that no declared unit
governs. A cost hook that returns ``None`` makes the depth scorer that
called it fail closed: the group scores ``inf``, with a reason that names
the edits (:meth:`UnitScorer.edits`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

from depth_pruning.pruning.calibration.planning import (
    plan_module_activation_site,
    resolve_width_activation_frontier,
)
from depth_pruning.pruning.importance.width_scorers.recorded_scores import (
    CONV_LINEAR_IN_FNS,
    activation_scores_for_group,
)
from depth_pruning.pruning.importance.width_scorers.terms import sum_importance_at_indices, transform_width_terms
from depth_pruning.pruning.roots.base import build_out_channel_cascade
from depth_pruning.pruning.width.alignment import addition_width_group, addition_width_plan_is_current
from depth_pruning.pruning.width.plans import (
    TransformWidthPlan,
    TransformWidthPlanType,
    UnitWidthPlan,
    WidthAlignmentPlan,
)

if TYPE_CHECKING:
    from torch import nn
    from torch_pruning.dependency import Group

    from depth_pruning.pruner import DepthPruner
    from depth_pruning.pruning.calibration.planning import ActivationSite
    from depth_pruning.pruning.calibration.results import CalibrationResult
    from depth_pruning.pruning.roots.base import RootSpec
    from depth_pruning.pruning.width.plans import WidthPlan
    from depth_pruning.pruning.width.units import UnitMatch


class UnitScorer:
    """Specify how to measure a width unit and include its cost in a group score.

    Calibration uses :meth:`measurement_sites`. For activation Taylor,
    :meth:`activation_scores` ranks channels and :meth:`activation_cost`
    contributes to the depth score. The aggregate weight scorer uses
    :meth:`weight_cost`. Override the row mapping methods for a unit whose
    members have different channel layouts.
    """

    def edits(self, plan: WidthPlan) -> str:
        """Name the unsupported edit in a diagnostic message."""
        return f"{type(plan).__name__} width plans"

    def measurement_sites(self, pruner: DepthPruner, match: UnitMatch | None,
                          cascade: Group) -> list[ActivationSite]:
        """Where calibration observes *cascade*'s channels: its activation frontier.

        Raises ``ValueError`` when the frontier has an incomplete or
        ambiguous channel mapping.
        """
        frontier = resolve_width_activation_frontier(cascade)
        if frontier is None:
            raise ValueError("Width frontier has incomplete or ambiguous channel mappings")
        return [plan_module_activation_site(pruner, site.module, site.kind) for site in frontier]

    def activation_scores(self, pruner: DepthPruner, match: UnitMatch | None, cascade: Group,
                          width_scorer: Any) -> torch.Tensor | None:
        """Activation scores of *cascade*'s channels, in its root's order, summed over its frontier.

        *width_scorer* is the activation width scorer that holds the
        recorded scores. ``None`` when a frontier measurement is missing.
        """
        return activation_scores_for_group(
            cascade, width_scorer.scores, n_out=len(cascade[0].idxs), scores_in=width_scorer.scores_in,
        )

    def reduces_rows(self, pruner: DepthPruner, match: UnitMatch) -> bool:
        """Whether the Torch-Pruning adapter lets this scorer place its members' cascade rows.

        Channels follow Torch-Pruning's own lineage.
        """
        return False

    def place_row(self, pruner: DepthPruner, match: UnitMatch, layer: nn.Module, prune_fn: Any,
                  idxs: list[int], root_idxs: list | None) -> Any:
        """How to add a member's cascade row to the reduced channel axis, or ``None`` to follow its lineage.

        The adapter asks only when :meth:`reduces_rows` holds. A placement's
        ``scatter(reduced, imp)`` adds the row's channel scores *imp* to
        *reduced*.
        """
        return None

    def reduced_width(self, pruner: DepthPruner, match: UnitMatch, layer: nn.Module) -> int | None:
        """The width of the reduced channel axis that a row of the member *layer* implies, or ``None``."""
        return None

    def activation_cost(
        self,
        pruner: DepthPruner,
        match: UnitMatch | None,
        plan: WidthPlan,
        result: CalibrationResult,
        rs: RootSpec,
        *,
        site: ActivationSite | None = None,
        act_types: tuple[type, ...] = (),
    ) -> float | None:
        """Activation cost of the channels that *plan* removes, from the stores in *result*.

        At *site* when the group measures one, else summed over the
        cascade's frontier. ``inf`` when a measurement is missing, and
        ``None`` for a plan this scorer cannot cost. *act_types* are the
        activation types an out-channel convention prefers; channels do
        not read them.
        """
        if site is not None:
            return activation_cost_at(result, site, plan)
        if isinstance(plan, WidthAlignmentPlan):
            if not addition_width_plan_is_current(rs, plan):
                return float("inf")
            full_group = addition_width_group(rs, plan.topology)
            sites = resolve_width_activation_frontier(full_group)
            if sites is None:
                return float("inf")
            return _frontier_cost(result, full_group, plan.topology.high, plan.root_indices,
                                  rs.width_input_overlap(sites))
        if isinstance(plan, (TransformWidthPlan, UnitWidthPlan)):
            helper, _, _ = rs._live_dim_state()
            # Dense input pruning stops at the root input. Its contribution
            # remains available for channel ranking, but bypassing the whole
            # root already accounts for replacing that computation. Filter
            # only this consumer edge, preserving every other frontier term.
            exclude = (
                frozenset({rs.get_module()})
                if helper.in_channels > helper.out_channels and helper.fn in CONV_LINEAR_IN_FNS
                else frozenset()
            )
            if isinstance(plan, TransformWidthPlan) and plan.plan_type is TransformWidthPlanType.ANCESTORS:
                return _ancestor_cost(pruner, result, plan, rs, exclude)
            return _frontier_cost(result, plan.full_group, plan.high, plan.root_indices, exclude)
        return None

    def weight_cost(self, pruner: DepthPruner, match: UnitMatch | None, plan: WidthPlan, scorer: Any,
                    rs: RootSpec) -> tuple[float, float] | None:
        """``imp(W)`` and ``imp(W ∩ D)`` of a root's *plan* under the Torch-Pruning *scorer*.

        A unit's plan costs what its channels cost. The aggregate depth
        scorer adds ``imp(D)`` between them. ``None`` for a plan this scorer
        cannot cost.
        """
        if not isinstance(plan, (TransformWidthPlan, UnitWidthPlan)):
            return None
        return transform_width_terms(plan, rs, scorer)


class ChannelScorer(UnitScorer):
    """Score individual channels when no declared unit controls the dependency group."""


def plan_unit_scorer(pruner: DepthPruner, plan: WidthPlan) -> tuple[UnitMatch | None, UnitScorer]:
    """The match that *plan* was made in, ``None`` for channels, and the unit scorer that costs it."""
    match = plan.match if isinstance(plan, UnitWidthPlan) else None
    return match, pruner.unit_scorer(match)


def activation_cost_at(result: CalibrationResult, site: ActivationSite, plan: WidthPlan) -> float:
    """Activation cost of *plan*'s channels where *site* consumes them, or ``inf`` when unmeasured.

    A site that no module stands for reads the scores kept under its node
    name.
    """
    if site.module is None:
        vec = result.value_channel_scores.get(site.node_name)
    else:
        vec = result.channel_scores_in.get(id(site.module))
        if vec is None:
            vec = result.channel_scores.get(id(site.module))
    if vec is None or vec.numel() != plan.high:
        return float("inf")
    return sum_importance_at_indices(vec, plan.root_indices)


def _frontier_cost(result: CalibrationResult, group: Group, high: int, indices: torch.Tensor,
                   exclude: frozenset[nn.Module]) -> float:
    """Activation cost of *indices* summed over *group*'s frontier, except the inputs of *exclude*."""
    per_channel = activation_scores_for_group(
        group, result.channel_scores, n_out=high, scores_in=result.channel_scores_in,
        exclude_input_modules=exclude,
    )
    if per_channel is None:
        return float("inf")
    return sum_importance_at_indices(per_channel, indices)


def _ancestor_cost(pruner: DepthPruner, result: CalibrationResult, plan: TransformWidthPlan, rs: RootSpec,
                   exclude: frozenset[nn.Module]) -> float:
    """Activation cost of a concatenation-ancestor plan: each ancestor's slice, then the root's overshoot."""
    total = 0.0
    for sl in plan.ancestor_slices:
        group = build_out_channel_cascade(pruner.dep_graph, sl.ancestor_module)
        if group is None:
            return float("inf")
        vec = activation_scores_for_group(
            group, result.channel_scores, n_out=len(group[0].idxs),
            scores_in=result.channel_scores_in, exclude_input_modules=exclude,
        )
        if vec is None:
            return float("inf")
        total += sum_importance_at_indices(vec, torch.tensor(sl.indices, dtype=torch.long))

    if plan.root_overshoot_indices:
        group = build_out_channel_cascade(pruner.dep_graph, rs.get_module())
        if group is None:
            return float("inf")
        vec = activation_scores_for_group(
            group, result.channel_scores, n_out=len(group[0].idxs),
            scores_in=result.channel_scores_in, exclude_input_modules=exclude,
        )
        if vec is None:
            return float("inf")
        total += sum_importance_at_indices(vec, torch.tensor(plan.root_overshoot_indices, dtype=torch.long))
    return total
