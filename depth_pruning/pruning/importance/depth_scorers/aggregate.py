# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""Aggregate depth importance: Torch-Pruning channel scores over what a prune removes.

:class:`AggregateDepthImportance` wraps a Torch-Pruning scorer and picks
each group's score term (:mod:`depth_pruning.pruning.importance.depth_scorers.weight_terms`)
from the live regime of its root.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from torch_pruning.pruner import importance as tp_importance

from depth_pruning.errors import MissingGradients, MissingMeasurements
from depth_pruning.graph.dependency import summing_scorer
from depth_pruning.pruning.importance.depth_scorers.weight_terms import (
    lacks_removal_gradients,
    parameter_mask_formula,
    parameter_removal_masks,
    score_d,
    score_parameter_masks,
    score_residual,
)
from depth_pruning.pruning.importance.interface import DepthImportance, unscorable, unscorable_regime
from depth_pruning.pruning.importance.width_scorers.tp_adapter.wrap import make_pruning_aware_importance
from depth_pruning.pruning.importance.width_scorers.unit_scorers import plan_unit_scorer
from depth_pruning.pruning.regime import PruneRegime

if TYPE_CHECKING:
    from depth_pruning.pruner import DepthPruner
    from depth_pruning.pruning.group import PruningGroup
    from depth_pruning.pruning.roots.base import RootSpec


class AggregateDepthImportance(DepthImportance):
    """Sum weight importance over the modules a group deletes and the channels a bypass or an addition trims.

    The default weight Taylor scorer needs a backward pass before ranking.
    To rank by magnitude without gradients, also set the pruner's width
    scorer to magnitude::

        import depth_pruning as dp
        import torch_pruning as tp

        magnitude = tp.importance.GroupMagnitudeImportance(
            p=2, group_reduction="sum", normalizer=None
        )
        pruner = dp.DepthPruner(
            model, x, excluded={"head"},
            depth_importance=dp.AggregateDepthImportance(scorer=magnitude),
            width_importance=magnitude,
        )

    Count each parameter once. For a partial bypass, add the scores for
    deleted modules and trimmed channels, then subtract their overlap.
    For an addition with unequal widths, combine the removal masks before
    scoring. A full branch counts only its own modules. A removal that
    trims whole attention heads scores ``inf`` with any *scorer*.
    ``DepthActivationImportance`` can score it.

    Args:
        scorer: Torch-Pruning channel scorer. A shallow copy uses
            ``group_reduction="sum"`` and ``normalizer=None`` to keep
            different group sizes comparable. A scorer without these
            attributes is used as it is, with a warning.
        pruner: Optional pruner to bind. ``DepthPruner`` binds its own scorer.
    """

    supports_addition_groups = True
    supports_addition_width = True

    def __init__(
        self,
        scorer: tp_importance.Importance | None = None,
        pruner: "DepthPruner | None" = None,
    ):
        if scorer is None:
            scorer = tp_importance.GroupTaylorImportance(
                group_reduction="sum",
                normalizer=None,
            )
        coerced = summing_scorer(scorer, warn_as="AggregateDepthImportance")
        # Bind after copying so the copy retains the pruner-specific handlers.
        self._base_scorer = coerced
        self._scorer: tp_importance.Importance = coerced
        if pruner is not None:
            self.bind_pruner(pruner)

    def bind_pruner(self, pruner: "DepthPruner") -> None:
        """Adapt the base scorer to the current pruner's width units and RMSNorm handlers."""
        self.pruner = pruner
        self._scorer = make_pruning_aware_importance(self._base_scorer, pruner)

    def score_group(self, group: "PruningGroup") -> float:
        """Return the weight score for this removal or report missing weight gradients."""
        score = self._removal_score(group)
        if math.isinf(score) and group.unsupported_reason is None and lacks_removal_gradients(self._scorer, group):
            raise MissingGradients("weight", "depth")
        return score

    def _removal_score(self, group: "PruningGroup") -> float:
        rs = group.root_spec
        scorer = self._scorer
        if not rs.regimes:
            return unscorable(group, self, f"{type(rs).__name__} roots")
        regime = rs.detect_regime()
        if regime not in rs.regimes:
            return unscorable_regime(group, scorer, regime)
        if regime is PruneRegime.ADDITION:
            return _score_addition(scorer, rs, group)
        if regime is PruneRegime.FULL_BRANCH or not rs.is_dimension_changing:
            return score_d(scorer, rs)
        plan = group.width_plan()
        if plan is None:
            return float("inf")
        match, unit_scorer = plan_unit_scorer(group.pruner, plan)
        terms = unit_scorer.weight_cost(group.pruner, match, plan, scorer, rs)
        if terms is None:
            return unscorable(group, self, unit_scorer.edits(plan))
        imp_W, imp_overlap = terms
        return imp_W + score_d(scorer, rs) - imp_overlap


def _score_addition(scorer: tp_importance.Importance, rs: RootSpec, group: PruningGroup) -> float:
    """Every parameter the addition deletes, or the channels it narrows to align widths."""
    if rs.is_dimension_changing:
        try:
            exponent, gradient = parameter_mask_formula(scorer)
            plan = group.width_plan()
            masks = parameter_removal_masks(
                rs.member_parameters(), plan.actions, rs.pruner.name_to_module,
                norm_predicate=rs.graph_context().is_norm,
            )
            return score_parameter_masks(masks, exponent=exponent, gradient=gradient)
        except MissingMeasurements:
            raise
        except ValueError as exc:
            group.unsupported_reason = str(exc)
            return float('inf')
    if not rs.member_parameters():
        group.unsupported_reason = "Parameter scorer cannot score an addition with no deleted parameters"
        return float("inf")
    return score_residual(scorer, rs)
