# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""Rank temporary removals by their measured effect on a task metric."""
from __future__ import annotations

import math
import weakref
from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from torch import nn

from depth_pruning.pruning.importance.interface import DepthImportance, unscorable

if TYPE_CHECKING:
    from depth_pruning.pruning.group import PruningGroup


@dataclass(frozen=True)
class Trial:
    """One group of the last ranking: what its removal left, what it freed and how it scored."""

    label: str
    root_key: Hashable
    before: float
    """The metric of the model as it was."""
    after: float | None
    """The metric with the group removed; ``None`` without a trial or when the edit failed."""
    freed: float | None
    """The cost that the removal frees, counted on the edited model: parameters, unless the scorer has another cost."""
    score: float
    safe: bool
    """Whether the removal leaves at least half of what the best removal leaves."""
    reason: str | None
    """Why the group has no finite score."""


def _parameters(model: nn.Module) -> int:
    """The number of parameters, frozen ones included: a removal frees them all the same."""
    return sum(parameter.numel() for parameter in model.parameters())


def _layers(group: PruningGroup) -> frozenset[str]:
    """The layers of *group*: each member's module path up to its first numeric component."""
    layers = set()
    for name in group.root_spec.member_names:
        parts = name.split(".")
        numbered = next((i for i, part in enumerate(parts) if part.isdigit()), None)
        layers.add(name if numbered is None else ".".join(parts[:numbered + 1]))
    return frozenset(layers)


def _edit(group: PruningGroup) -> Hashable:
    """What the prune of *group* removes: its region and its channels, as a value.

    The decision itself also carries the revisions it was captured at, and
    an addition's channel plan is planned anew after every trial, so
    neither compares equal from one ranking to the next.
    """
    decision = group.decision
    plan = decision.addition_plan
    return (decision.root, decision.regime, decision.region, decision.sources, decision.edits,
            None if plan is None else (plan.removed, plan.actions))


class TrialRemovalImportance(DepthImportance):
    """Measure the change in task quality by temporarily removing candidate groups.

    Use a deterministic, positive metric where higher is better, such
    as accuracy or ``exp(-loss)``, on data that the final evaluation never
    sees. The metric and cost callbacks run in evaluation mode without
    gradients and must preserve weights, devices and dtypes. Callback
    errors propagate.

    Args:
        metric: Callable returning quality before and after each removal.
        cost: Callable measuring model cost. Defaults to all parameters.
            Pass ``None`` to rank by quality alone.
        shortlist: After the first ranking, retry this many leading groups,
            new candidates and groups in layers affected by a removal.
            Pass ``None`` to try every candidate each time.

    The score is ``log(before / after)`` divided by the cost saved, or
    just the log ratio with ``cost=None``. Candidates retaining less than
    half the best post-removal metric rank behind the others in order of
    damage. Failed, skipped or unmeasurable trials score infinity. A
    removal must still save parameters when ``cost=None``.

    Inspect ``trials`` for the latest results. Repeated rankings reuse
    measurements for the same ``pruner.state_key``. After updating weights,
    call ``pruner.invalidate_selections()``. Supply any gradients or
    calibration required by the width scorer separately.
    """

    scores_in_batch = True
    supports_addition_groups = True
    supports_addition_width = True

    def __init__(self, metric: Callable[[nn.Module], float], cost: Callable[[nn.Module], float] | None = _parameters,
                 shortlist: int | None = 12):
        if shortlist is not None and (isinstance(shortlist, bool) or not isinstance(shortlist, int) or shortlist < 1):
            raise ValueError(f"shortlist is a positive number of groups or None, not {shortlist!r}")
        self.metric = metric
        self.cost = cost
        self.shortlist = shortlist
        #: The last ranking, one row per group that could be tried, in the order the groups were given.
        self.trials: list[Trial] = []
        self._pruner: weakref.ref | None = None
        self._state: Hashable = None
        self._baseline: tuple[float, float] | None = None  # the metric and the cost before, in this state
        self._measured: dict[Hashable, tuple[float, float] | str] = {}  # what each edit left in this state, or why not
        self._chosen: set[Hashable] = set()  # the root keys that the rankings of this state try
        self._order: list[Hashable] = []  # the measured root keys, in the order of the rankings so far
        self._layers: dict[Hashable, frozenset[str]] = {}  # the layers of every group of the last ranking

    def _measure(self, model: nn.Module) -> tuple[float, float]:
        # Without a cost the parameters still tell which removals free nothing.
        return float(self.metric(model)), float((self.cost or _parameters)(model))

    def _to_try(self, layers: dict[Hashable, frozenset[str]]) -> set[Hashable]:
        """The root keys that the rankings of a new state try, among the keys of *layers*."""
        if self.shortlist is None:
            return set(layers)
        placed = [key for key in self._order if key in layers]  # a group that is gone drops out
        lost = set().union(*(found for key, found in self._layers.items() if key not in layers))
        return set(placed[:self.shortlist]) | {
            key for key, found in layers.items() if key not in self._order or not lost.isdisjoint(found)}

    def score_groups(self, groups: Sequence[PruningGroup]) -> list[float]:
        """Run or reuse trials for the current selection and return scores in input order."""
        if not groups:
            self.trials = []
            return []
        pruner = groups[0].pruner
        keys = [group.root_key for group in groups]
        layers = {key: _layers(group) for key, group in zip(keys, groups)}
        if self._pruner is None or self._pruner() is not pruner:
            self._pruner, self._state = weakref.ref(pruner), None
            self._order, self._layers = [], {}
        if self._state is None or self._state != pruner.state_key:
            self._state, self._baseline, self._measured = pruner.state_key, None, {}
            self._chosen = self._to_try(layers)
        if self._baseline is None:
            self._baseline = pruner.measure(self._measure)
        before, cost_before = self._baseline

        # What each tried removal leaves: the metric and the cost. A failed edit leaves its reason on the group.
        left: dict[Hashable, tuple[float, float]] = {}
        nothing_to_rank = None
        if not (math.isfinite(before) and before > 0):
            nothing_to_rank = f"removals from a model whose metric is {before}: it must be positive and finite"
        else:
            placed = set(self._order)
            for key, group in zip(keys, groups):
                if key not in self._chosen and key in placed:
                    continue
                edit = _edit(group)
                if edit not in self._measured:
                    found = group.trial(self._measure)
                    self._measured[edit] = group.unsupported_reason if found is None else found
                found = self._measured[edit]
                if isinstance(found, str):
                    group.unsupported_reason = found
                else:
                    left[key] = found
            best = max((after for after, _ in left.values() if math.isfinite(after)), default=0.0)
            if not best > 0:
                nothing_to_rank = "removals of which none leaves a positive metric"

        # Safe groups first: the others are placed behind the highest safe score.
        scores: dict[Hashable, float] = {}
        freed = {key: cost_before - cost_after for key, (_, cost_after) in left.items()}
        safe: set[Hashable] = set()
        if nothing_to_rank is None:
            scorable = [key for key, (after, _) in left.items() if math.isfinite(after) and 0 < freed[key] < math.inf]
            safe = {key for key in scorable if left[key][0] >= best / 2}
            for key in safe:
                scores[key] = math.log(before / left[key][0]) / (1 if self.cost is None else freed[key])
            behind = max(scores.values(), default=0.0) + 1
            for key in scorable:
                if key not in safe:
                    scores[key] = behind + (1 - left[key][0] / best)

        self.trials = []
        for key, group in zip(keys, groups):
            after = left[key][0] if key in left else None
            if key in scores:
                score = scores[key]
            elif group.unsupported_reason is not None:  # its edit failed
                score = math.inf
            elif nothing_to_rank is not None:
                score = unscorable(group, self, nothing_to_rank)
            elif key not in left:
                score = unscorable(group, self, "a group it did not try in this ranking")
            elif not math.isfinite(after):
                score = unscorable(group, self, f"a removal that leaves a metric of {after}")
            else:
                score = unscorable(group, self, "a removal that frees nothing" if freed[key] <= 0
                                   else f"a removal that frees a cost of {freed[key]}")
            self.trials.append(Trial(group.label, key, before, after, freed.get(key), score, key in safe,
                                     group.unsupported_reason))

        # The measured groups by score, then the others in the places they had.
        ranked = sorted(left, key=lambda key: scores.get(key, math.inf))
        self._order = ranked + [key for key in self._order if key in layers and key not in left]
        self._layers = layers
        return [trial.score for trial in self.trials]

    def score_group(self, group: PruningGroup) -> float:
        """Look up the last trial score for this group if the pruner state still matches."""
        pruner = group.pruner
        if self._pruner is not None and self._pruner() is pruner and self._state == pruner.state_key:
            for trial in self.trials:
                if trial.root_key == group.root_key:
                    if trial.reason is not None:
                        group.unsupported_reason = trial.reason
                    return trial.score
        return unscorable(group, self, "a group on its own: rank the groups together")
