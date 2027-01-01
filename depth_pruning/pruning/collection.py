# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""Discover candidate groups, then rank copies with independent pruning decisions."""

from __future__ import annotations

import functools
import math
from copy import copy
from collections.abc import Callable, Iterable
from operator import attrgetter
from typing import TYPE_CHECKING, NamedTuple

from depth_pruning.errors import InvalidWidthPlan, MissingGradients, MissingMeasurements
from depth_pruning.graph.addition.state import addition_context
from depth_pruning.pruning.decision import PruningDecision
from depth_pruning.pruning.discovery import iter_root_specs
from depth_pruning.pruning.importance.interface import DepthImportance, cannot_rank
from depth_pruning.pruning.group import PruningGroup
from depth_pruning.pruning.regime import PruneRegime

if TYPE_CHECKING:
    from depth_pruning.pruner import DepthPruner


class ScoredGroup(NamedTuple):
    """A pruning group paired with its importance score."""
    importance: float
    group: PruningGroup


GroupScorer = DepthImportance | Callable[[PruningGroup], float]
"""Callable or :class:`DepthImportance` that maps a group to a scalar (lower = less important)."""


def discover_pruning_groups(pruner: DepthPruner) -> list[PruningGroup]:
    """List candidate groups without scoring them or selecting channels."""
    return [PruningGroup(pruner, root_spec=root_spec) for root_spec in iter_root_specs(pruner)]


class _UnsafeRewrite(Exception):
    """The group's graph rewrite would expose an in-place write."""


def score_pruning_groups(
    groups: Iterable[PruningGroup],
    scorer: GroupScorer,
) -> list[ScoredGroup]:
    """Rank copies of *groups* by increasing importance and record their channel selections.

    Pass a ``DepthImportance`` instance or a callable taking one group and
    returning a number. Unsupported edits rank last with infinite scores.

    Raises:
        TypeError: The depth scorer cannot handle addition groups.
        MissingMeasurements: A scorer requires gradients or calibration
            before ranking can proceed.
    """
    groups = list(groups)
    in_batch = False
    if isinstance(scorer, DepthImportance):
        if not scorer.supports_addition_groups and any(
            PruneRegime.ADDITION in g.root_spec.regimes for g in groups
        ):
            raise TypeError(f"{type(scorer).__name__} cannot score addition groups; build the DepthPruner with residual_groups=False.")
        importance_of = scorer.score_group
        in_batch = scorer.scores_in_batch
    else:
        importance_of = scorer

    if in_batch:
        scored = _score_in_batch(groups, scorer)
        scored.sort(key=attrgetter("importance"))
        return scored

    # Scoring leaves the graph alone, so one storage analysis per pruner
    # serves every rewrite check of this ranking.
    storage_context = functools.cache(addition_context)
    scored: list[ScoredGroup] = []
    missing: dict[PruningGroup, MissingGradients] = {}
    for discovered in groups:
        group = _ranking_copy(discovered, scorer)
        try:
            plan = group._scoring_width_plan = _scoring_plan(group, scorer, storage_context)
            importance = float(importance_of(group))
            if math.isfinite(importance):
                group._decision = PruningDecision.capture(group, plan, scorer)
            else:
                importance = float("inf")
                group.unsupported_reason = group.unsupported_reason or _NONFINITE
        except (InvalidWidthPlan, _UnsafeRewrite) as exc:
            importance = float("inf")
            group.unsupported_reason = str(exc)
        except MissingGradients as exc:  # Report all affected groups together.
            missing[group] = exc
            continue
        except MissingMeasurements as exc:
            raise MissingMeasurements(f"Cannot rank {group.label}: {exc}") from exc
        except Exception as exc:
            raise RuntimeError(f"Could not rank {group.label}: {exc}") from exc
        finally:
            group.__dict__.pop("_scoring_width_plan", None)
        scored.append(ScoredGroup(importance, group))

    if missing:
        raise cannot_rank(groups, missing)
    scored.sort(key=attrgetter("importance"))
    return scored


_NONFINITE = "Required importance measurements are missing or nonfinite"


def _ranking_copy(discovered: PruningGroup, scorer: GroupScorer) -> PruningGroup:
    """Keep each ranking's decision independent of earlier scores for the same candidate."""
    group = copy(discovered)
    group._decision = None
    group.unsupported_reason = None
    group._ranked = True
    group._score_source = scorer
    return group


def _scoring_plan(group: PruningGroup, scorer: GroupScorer, storage_context: Callable):
    """Check that *group* can be ranked and select the channels its score is taken at.

    Returns the width plan, or ``None`` for a group that selects no
    channels. Raises ``InvalidWidthPlan`` or :class:`_UnsafeRewrite` with
    the reason the group stays unscored.
    """
    rs = group.root_spec
    if not group.discovered_on_live_graph():
        raise InvalidWidthPlan("Stale discovery; rediscover groups before ranking")
    if PruneRegime.ADDITION in rs.regimes and rs.is_dimension_changing and not getattr(
            scorer, "supports_addition_width", False):
        raise InvalidWidthPlan("Scorer does not support width-aligned additions")
    unsafe = rs.rewrite_violation(storage_context)
    if unsafe:
        raise _UnsafeRewrite(unsafe)
    plan = None
    if rs.needs_width_selection(rs.detect_regime()):
        plan = scorer.width_plan_for(group) if isinstance(scorer, DepthImportance) else group.width_plan()
        if plan is None:
            raise InvalidWidthPlan("Required width measurements or channel plan are missing")
    return plan


def _score_in_batch(groups: list[PruningGroup], scorer: DepthImportance) -> list[ScoredGroup]:
    """Capture every group's decision, then let *scorer* score them all in one call.

    A scorer that tries a removal needs the decision before the score, and
    one whose scores depend on each other needs every group before any
    score. A group that scores non-finite loses its decision.
    """
    ranked = [_ranking_copy(discovered, scorer) for discovered in groups]
    importances = [float("inf")] * len(ranked)
    prepared: list[int] = []
    missing: dict[PruningGroup, MissingGradients] = {}
    # The checks leave the graph alone, so they share one storage analysis.
    # It ends with them: the scorer may try edits, and each replaces the graph.
    storage_context = functools.cache(addition_context)
    try:
        for index, group in enumerate(ranked):
            try:
                plan = group._scoring_width_plan = _scoring_plan(group, scorer, storage_context)
                group._decision = PruningDecision.capture(group, plan, scorer)
            except (InvalidWidthPlan, _UnsafeRewrite) as exc:
                group.unsupported_reason = str(exc)
            except MissingGradients as exc:
                missing[group] = exc
            except MissingMeasurements as exc:
                raise MissingMeasurements(f"Cannot rank {group.label}: {exc}") from exc
            except Exception as exc:
                raise RuntimeError(f"Could not rank {group.label}: {exc}") from exc
            else:
                prepared.append(index)
        storage_context.cache_clear()
        if missing:
            missing.update(scorer.missing_gradients([ranked[index] for index in prepared]))
            raise cannot_rank(ranked, missing)
        # An empty batch must also clear the scorer's previous trial results.
        scores = list(scorer.score_groups([ranked[index] for index in prepared]))
        if len(scores) != len(prepared):
            raise RuntimeError(f"{type(scorer).__name__}.score_groups returned {len(scores)} scores "
                               f"for {len(prepared)} groups")
        for index, score in zip(prepared, scores):
            if math.isfinite(score):
                importances[index] = float(score)
            else:
                group = ranked[index]
                group._decision = None
                group.unsupported_reason = group.unsupported_reason or _NONFINITE
    finally:
        for group in ranked:
            group.__dict__.pop("_scoring_width_plan", None)
    return [ScoredGroup(importance, group) for importance, group in zip(importances, ranked)]


def collect_pruning_groups(
    pruner: DepthPruner,
    *,
    depth_importance: DepthImportance,
) -> list[ScoredGroup]:
    """Discover and rank groups with the supplied depth scorer.

    Pass *depth_importance* by keyword. Use ``pruner.get_pruning_groups()``
    to rank with the pruner's configured scorer.
    """
    groups = discover_pruning_groups(pruner)
    return score_pruning_groups(groups, scorer=depth_importance)
