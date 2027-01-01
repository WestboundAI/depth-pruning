# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""Define the scoring interfaces and the measurements they require.

Use :func:`unscorable` for an unsupported edit. A missing calibration
or backward pass interrupts ranking so a candidate cannot silently
drop out of the comparison.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, ClassVar, Literal, Protocol

from torch import nn

from depth_pruning.errors import MissingGradients, MissingMeasurements
from depth_pruning.pruning.discovery import iter_root_specs
from depth_pruning.pruning.eligibility import names_to_exclude

if TYPE_CHECKING:
    import torch
    from torch_pruning.dependency import Group

    from depth_pruning.pruner import DepthPruner
    from depth_pruning.pruning.calibration.results import CalibrationResult
    from depth_pruning.pruning.group import PruningGroup
    from depth_pruning.pruning.regime import PruneRegime


class DepthImportance(ABC):
    """Base class for scorers that rank whole pruning groups.

    Implement :meth:`score_group` even when using batch scoring. Smaller
    scores are pruned first, so a score should cover all that the removal
    deletes, trimmed channels included.

    Set ``supports_addition_groups = True`` if the scorer handles addition
    groups. Otherwise construct the pruner with ``residual_groups=False``.
    """

    supports_addition_groups: ClassVar[bool] = False
    """Whether :meth:`score_group` can score an ``AdditionRootSpec`` group.

    ``DepthPruner(residual_groups=True)`` refuses a scorer that leaves
    this ``False``, instead of letting it rank addition groups with a
    meaningless score.
    """

    supports_addition_width: ClassVar[bool] = False
    """Whether addition scores cover both channel alignment and the bypass."""

    scores_in_batch: ClassVar[bool] = False
    """Whether a ranking hands every group to :meth:`score_groups` at once.

    For a scorer whose scores depend on each other, or that tries each
    group's edit (:meth:`PruningGroup.trial
    <depth_pruning.pruning.group.PruningGroup.trial>`). Other scorers
    are asked group by group through :meth:`score_group`.
    """

    @abstractmethod
    def score_group(self, group: PruningGroup) -> float:
        """Return a scalar score for *group* (lower = less important)."""

    def score_groups(self, groups: Sequence[PruningGroup]) -> Sequence[float]:
        """Return one score per group in input order.

        With ``scores_in_batch = True``, the pruner calls this method once,
        even for an empty selection. Each group already has the decision
        needed for a trial. A nonfinite score clears that decision. Set
        ``group.unsupported_reason`` to explain why.

        The default implementation calls :meth:`score_group` for each group.
        """
        return [self.score_group(group) for group in groups]

    def missing_gradients(self, groups: Sequence[PruningGroup]) -> Mapping[PruningGroup, MissingGradients]:
        """Report missing gradients before batch scoring starts.

        If channel selection already failed for some groups, the pruner asks
        the batch scorer about the others so it can report all failures at
        once. Leave the graph unchanged.
        """
        return {}

    def bind_pruner(self, pruner) -> None:
        """Optional binding after graph construction and width-scorer setup."""

    def width_plan_for(self, group):
        """Select the channel edit to accompany a finite ranking."""
        return group.width_plan()

    def calibrate(
        self,
        model: nn.Module,
        forward_fn: Callable,
        **kwargs,
    ) -> None:
        """Collect measurements with ``forward_fn(model)`` if required by the scorer."""

    def cleanup(self) -> None:
        """Discard cached measurements. The default implementation has no state."""


class WidthImportance(Protocol):
    """Interface for scoring the channels of a Torch-Pruning dependency group.

    Return one value per root channel or ``None`` if measurements are
    unavailable. Lower scores identify candidates for removal.
    """

    def __call__(self, group: Group) -> torch.Tensor | None:
        """One summed score per root channel of *group*, or ``None`` when it is unmeasured."""


@dataclass(frozen=True)
class MeasurementRequirements:
    """Activations and gradients needed to score one group during calibration.

    ``X`` enters the group and ``Y`` leaves it.
    """
    needs_gradient: bool = True
    """Whether the score reads the loss gradient, so that *forward_fn* must run a backward pass."""
    needs_x: bool = True
    """Whether the score reads ``X`` as well as ``Y``."""
    reduction: Literal["sum", "mean"] = "sum"
    """How the scores of the observations are combined."""
    unsupported_reason: str | None = None
    """Why the scorer cannot score this group, or ``None``."""
    input_only: bool = False
    """Whether ``X`` and its gradient are all the score reads."""


class CalibrationTarget(Protocol):
    """Interface the calibration runner expects from a depth scorer.

    :class:`~depth_pruning.pruning.importance.calibrated_base.BaseActivationDepthImportance`
    provides the standard implementation.
    """

    pruner: DepthPruner | None
    """The pruner whose model is measured; ``None`` until the scorer is bound."""

    width_scorer: WidthImportance | None
    """The width scorer that selects the channels the depth scores are taken at."""

    calibration_result: CalibrationResult
    """The store the run fills."""

    @property
    def fills_width_scorer(self) -> bool:
        """Whether to calibrate the width scorer before measuring depth."""

    def measurement_requirements(self, measurement) -> MeasurementRequirements:
        """Describe what to measure at a boundary or explain why it is unsupported."""

    def measure_depth(self, measurement, x, y, grad, alignment) -> float | None:
        """Score one boundary observation or return ``None`` for an invalid measurement."""

    def width_measurement_scorer(self) -> Any:
        """Return the channel evaluator for width measurements, or ``None`` if none are needed."""

    def cleanup(self) -> None:
        """Drop everything the last run recorded."""


def cannot_rank(groups: Sequence[PruningGroup],
                missing: Mapping[PruningGroup, MissingGradients]) -> MissingMeasurements:
    """Combine missing gradients into one error for the whole ranking.

    Include the required measurements and, when possible, the exclusions
    that let the caller rank the remaining groups.
    """
    readers: dict[str, set[str]] = {}
    for error in missing.values():
        readers.setdefault(error.source, set()).update(error.roles)
    reason = ". ".join(str(MissingGradients(source, *sorted(roles))) for source, roles in readers.items())
    names: list[str] = []
    if len(missing) < len(groups):
        pruner = groups[0].pruner
        lacking = {group.root_key for group in missing}
        kept = [root for root in iter_root_specs(pruner) if (type(root), root.key) not in lacking]
        names = names_to_exclude(pruner, [group.root_spec for group in missing], kept)
    if len(missing) == len(groups) > 1:
        which = f"any of the {len(groups)} groups"
    elif len(missing) > 1 and names:
        which = f"{len(missing)} of the {len(groups)} groups"
    else:
        which = ", ".join(group.label for group in missing)
    advice = f". To rank the others, add to excluded: {', '.join(names)}" if names else ""
    return MissingMeasurements(f"Cannot rank {which}: {reason}{advice}")


def unscorable(group, scorer, what: str) -> float:
    """Record why *scorer* cannot score *group* and return infinite importance."""
    group.unsupported_reason = f"{type(scorer).__name__} cannot score {what}"
    return float("inf")


def unscorable_regime(group, scorer, regime: PruneRegime) -> float:
    """Fail closed for a live regime outside the ones the group's root kind declares."""
    kind = group.root_spec.kind
    article = "an" if kind[:1] in "aeiou" else "a"
    return unscorable(group, scorer, f"{article} {kind} root in the {regime.value} regime")
