# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""Normalize a depth score by the resources a trial removal saves."""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING

from torch import nn

from depth_pruning.errors import InvalidWidthPlan, MissingGradients, MissingMeasurements
from depth_pruning.pruning.importance.interface import DepthImportance, cannot_rank, unscorable

if TYPE_CHECKING:
    from depth_pruning.pruning.group import PruningGroup


def _parameters(model: nn.Module) -> int:
    """The number of parameters, frozen ones included: a removal frees them all the same."""
    return sum(parameter.numel() for parameter in model.parameters())


class PerCostImportance(DepthImportance):
    """Divide a depth score by the reduction in parameters or another measured cost.

    The wrapped scorer chooses the channels, calibrates and scores the
    groups. For each finite score, a temporary removal measures the change
    in ``cost(model)``. By default this counts all parameters, including
    frozen ones. Use a MAC counter to rank by compute savings instead.

    The cost callback must preserve weights, devices and dtypes. A failed
    edit or nonpositive saving gives infinite importance. Exceptions from
    the callback propagate.
    """

    scores_in_batch = True

    def __init__(self, scorer: DepthImportance, cost: Callable[[nn.Module], float] | None = None):
        if not isinstance(scorer, DepthImportance):
            raise TypeError(f"PerCostImportance divides the score of a DepthImportance, not of a "
                            f"{type(scorer).__name__}; a width scorer becomes one in AggregateDepthImportance(scorer)")
        self.scorer = scorer
        self.cost = _parameters if cost is None else cost
        self.supports_addition_groups = scorer.supports_addition_groups
        self.supports_addition_width = scorer.supports_addition_width

    # What the pruner reads from the scorer it calibrates
    # A name that the inner scorer lacks is missing here too, so the pruner's defaults apply.

    @property
    def pruner(self):
        """The pruner that the inner scorer is bound to."""
        return self.scorer.pruner

    @property
    def calibration_revision(self) -> int:
        """Changes with every calibration of the inner scorer."""
        return self.scorer.calibration_revision

    @property
    def fills_width_scorer(self) -> bool:
        """Whether the inner scorer's calibration fills :attr:`width_scorer`."""
        return self.scorer.fills_width_scorer

    @property
    def width_scorer(self):
        """The width scorer that selects the channels the inner scores are taken at."""
        return self.scorer.width_scorer

    def bind_pruner(self, pruner) -> None:
        """Bind the wrapped scorer to the pruner that performs the trials."""
        self.scorer.bind_pruner(pruner)

    def calibrate(self, model: nn.Module, forward_fn: Callable, **kwargs) -> None:
        """Delegate calibration to the wrapped scorer."""
        self.scorer.calibrate(model, forward_fn, **kwargs)

    def cleanup(self) -> None:
        """Clear the wrapped scorer's measurements."""
        self.scorer.cleanup()

    def width_plan_for(self, group: PruningGroup):
        """Reuse the channel choices made by the wrapped scorer."""
        return self.scorer.width_plan_for(group)

    # Scores

    def _measure(self, model: nn.Module) -> float:
        return float(self.cost(model))

    def _undivided(self, groups: Sequence[PruningGroup]) -> tuple[list[float], dict[PruningGroup, MissingGradients]]:
        """The inner scorer's scores, and the groups that lack its gradients.

        A refused width plan stays on its group, as in a ranking of the
        inner scorer's own.
        """
        if self.scorer.scores_in_batch:
            return list(self.scorer.score_groups(groups)), {}
        scores, missing = [], {}
        for group in groups:
            score = math.inf
            try:
                score = float(self.scorer.score_group(group))
            except MissingGradients as exc:
                missing[group] = exc
            except MissingMeasurements as exc:
                raise MissingMeasurements(f"Cannot rank {group.label}: {exc}") from exc
            except InvalidWidthPlan as exc:
                group.unsupported_reason = str(exc)
            scores.append(score)
        return scores, missing

    def missing_gradients(self, groups: Sequence[PruningGroup]) -> Mapping[PruningGroup, MissingGradients]:
        """Report the gradients the wrapped scorer still needs."""
        return self.scorer.missing_gradients(groups) if self.scorer.scores_in_batch else self._undivided(groups)[1]

    def score_groups(self, groups: Sequence[PruningGroup]) -> list[float]:
        """Score all groups before running any trials, then divide by the measured savings."""
        # Every score comes before the first trial, because each trial replaces the graph.
        scores, missing = self._undivided(groups)
        if missing:
            raise cannot_rank(groups, missing)
        if any(map(math.isfinite, scores)):
            before = groups[0].pruner.measure(self._measure)
            scores = [self._divided(group, score, before) if math.isfinite(score) else score
                      for group, score in zip(groups, scores)]
        return scores

    def _divided(self, group: PruningGroup, score: float, before: float) -> float:
        after = group.trial(self._measure)
        if after is None:  # the edit failed, and the group says why
            return math.inf
        freed = before - after
        if not 0 < freed < math.inf:
            return unscorable(group, self, "a removal that frees nothing" if freed <= 0
                              else f"a removal that frees a cost of {freed}")
        return score / freed

    def score_group(self, group: PruningGroup) -> float:
        """Evaluate one group as a batch of size one."""
        return self.score_groups([group])[0]
