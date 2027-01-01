# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""Score the channels removed by a width edit, including their overlap with deleted layers.

For a partial bypass, the aggregate score is ``imp(W) + imp(D) − imp(W ∩ D)``.
``W`` contains the channel edits selected by the width plan. ``D`` contains
the modules removed outright. Apply the same indices to both width terms
so an overlapping parameter contributes exactly once.

:func:`plan_channel_scores` reuses selection scores when the same
scorer would produce them again.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
from torch_pruning.pruner import importance as tp_importance

from depth_pruning.graph.dependency import channel_scores, partition_items
from depth_pruning.pruning.importance.width_scorers.tp_adapter.wrap import base_scorer_class
from depth_pruning.pruning.width.plans import TransformWidthPlan, TransformWidthPlanType, UnitWidthPlan

if TYPE_CHECKING:
    from depth_pruning.pruning.roots.base import RootSpec


# Internal: safe scorer invocation helpers

def _safe_score_group(scorer: tp_importance.Importance, tp_group) -> torch.Tensor | None:
    """Leave unavailable evidence explicit and preserve unexpected exceptions."""
    return channel_scores(scorer, tp_group)


def _cascade_input_empty(group_or_items) -> bool:
    if group_or_items is None:
        return True
    try:
        return len(group_or_items) == 0
    except TypeError:
        # A single TP Group has no __len__; score it rather than treating as empty.
        return False


def _flatten_per_channel_scores(
    scores: torch.Tensor,
    high: int,
) -> torch.Tensor | None:
    flat = scores.detach().to(torch.float32).reshape(-1)
    if flat.numel() == 0:
        return None
    if high > 0 and flat.numel() > high:
        return flat[:high]
    return flat


def sum_importance_at_indices(
    full_scores: torch.Tensor,
    indices: torch.Tensor,
) -> float:
    """Sum per-channel scores at *indices* (all channels if *indices* spans the tensor)."""
    idx = indices.to(device=full_scores.device)
    if idx.numel() and (idx.min() < 0 or idx.max() >= full_scores.numel()):
        return float("inf")
    return float(full_scores.index_select(0, idx).sum().item())


# Per-channel cascade scoring (used by imp(W) and imp(W ∩ D))

def score_cascade_per_channel(
    scorer: tp_importance.Importance,
    group_or_items,
    high: int,
) -> torch.Tensor | None:
    """Score each of the first *high* channels of a dependency group with a Torch-Pruning scorer.

        Accepts a TP ``Group`` or a list of ``GroupItem``s (e.g. from
        :func:`~depth_pruning.graph.dependency.partition_items`).  Returns
        ``None`` for empty or degenerate input (not a zero tensor) so
        callers can short-circuit.

        Trailing positions beyond ``high`` are dropped when cat-merge
        cascades widen the reduced vector past the root prune dimension;
        those slots are structural zeros and would skew channel ranking.

        Example:

            ```python
            scores = score_cascade_per_channel(scorer, full_group, high=256)
            imp_W = sum_importance_at_indices(scores, root_indices)
            ```
    """
    if _cascade_input_empty(group_or_items):
        return None
    return _per_channel(_safe_score_group(scorer, group_or_items), high)


def _per_channel(raw: torch.Tensor | None, high: int) -> torch.Tensor | None:
    """*raw* as ``high`` float32 scores, or ``None`` when too short or not finite."""
    if raw is None or raw.numel() < high or not torch.isfinite(raw).all():
        return None
    return _flatten_per_channel_scores(raw, high)


#: Torch-Pruning scorers whose channel scores depend only on the group and
#: on the model's weights and gradients: no random draws and no state.
_DETERMINISTIC_SCORERS = (tp_importance.GroupMagnitudeImportance, tp_importance.GroupTaylorImportance)


def plan_channel_scores(plan, scorer: Any) -> torch.Tensor | None:
    """:func:`score_cascade_per_channel` of *plan*'s full cascade under *scorer*.

    The planner scored that cascade to choose the channels. When *scorer*
    would score it the same way, those scores are reused. The aggregate
    scorer evaluates each plan right after the planner makes it, so they
    describe the weights and gradients a second scoring would read.
    """
    chosen = plan.selection
    if chosen is None or not _scores_alike(chosen.scorer, scorer):
        return score_cascade_per_channel(scorer, plan.full_group, plan.high)
    return _per_channel(chosen.scores, plan.high)


def _scores_alike(a: Any, b: Any) -> bool:
    """Whether scorers *a* and *b* surely give every group the same channel scores.

    Both must be one deterministic Torch-Pruning scorer, or its
    pruning-aware wrapper, with the same settings. Any other scorer is
    called again, so its random draws and side effects stay as they were.
    """
    if base_scorer_class(a) not in _DETERMINISTIC_SCORERS:
        return False
    if a is b:
        return True
    if type(a) is not type(b):
        return False
    try:
        return bool(vars(a) == vars(b))
    except (RuntimeError, TypeError, ValueError):  # e.g. tensor-valued settings
        return False


# The width terms of the inclusion-exclusion imp(W) + imp(D) - imp(W ∩ D)


def transform_width_terms(
    plan: TransformWidthPlan | UnitWidthPlan,
    rs: RootSpec,
    scorer: Any,
) -> tuple[float, float]:
    """``imp(W)`` and ``imp(W ∩ D)`` of a channel or unit *plan* of a transform or custom root.

    A unit's plan is scored like the channels it removes. ``imp(W)`` is
    ``inf`` when the channel scores are missing, which makes the whole
    inclusion-exclusion ``inf``.
    """
    full_scores: torch.Tensor | None = None

    if isinstance(plan, TransformWidthPlan) and plan.plan_type is TransformWidthPlanType.ANCESTORS:
        imp_W = imp_w_from_ancestor_plan(plan)
    else:
        imp_W, full_scores = imp_w_from_cascade_plan(plan, scorer)
        if imp_W is None:
            return float("inf"), 0.0

    if full_scores is None:
        full_scores = score_cascade_per_channel(
            scorer, plan.full_group, plan.high,
        )
    if full_scores is None:
        return float("inf"), 0.0

    imp_overlap = imp_overlap_from_transform_plan(
        plan, rs, scorer, full_scores,
    )
    return imp_W, imp_overlap


def overlap_importance_at_indices(
    overlap_scores: torch.Tensor | None,
    full_scores: torch.Tensor,
    indices: torch.Tensor,
) -> float:
    """Sum overlap cascade scores at the same root indices as ``imp(W)``."""
    if overlap_scores is None:
        return 0.0
    ov_indices = indices
    if overlap_scores.numel() < full_scores.numel():
        ov_indices = ov_indices[ov_indices < overlap_scores.numel()]
        if ov_indices.numel() == 0:
            return 0.0
    return float(overlap_scores.index_select(0, ov_indices).sum().item())


def imp_w_from_ancestor_plan(
    plan: TransformWidthPlan,
) -> float:
    """Sum importance mass removed on ancestor slices (+ root overshoot)."""
    # The planner measured these channels while ranking the ancestors. Reusing
    # their sum preserves both the chosen indices and the scores that chose them.
    if plan.ancestor_importance is None:
        return float("inf")
    return plan.ancestor_importance


def imp_w_from_cascade_plan(
    plan: TransformWidthPlan,
    scorer: Any,
) -> tuple[float | None, torch.Tensor | None]:
    """``imp(W)`` and the high-dim per-channel scores used to compute it."""
    full_scores = plan_channel_scores(plan, scorer)
    if full_scores is None:
        return None, None
    imp_w = sum_importance_at_indices(full_scores, plan.root_indices)
    return imp_w, full_scores


def imp_overlap_from_transform_plan(
    plan: TransformWidthPlan,
    rs: RootSpec,
    scorer: Any,
    full_scores,
) -> float:
    """``imp(W ∩ D)`` on the high-dim cascade partition at planner indices.

    ``D`` is the root's :attr:`~RootSpec.depth_partition_root` and the
    operations its prune deletes.
    """
    overlap_items = partition_items(
        plan.full_group,
        rs.depth_partition_root,
        rs.op_subtree_names,
        rs.pruner.module_to_name,
    )
    overlap_scores = score_cascade_per_channel(
        scorer, overlap_items, plan.high,
    )
    indices = plan.root_indices.to(device=full_scores.device)
    return overlap_importance_at_indices(
        overlap_scores, full_scores, indices,
    )
