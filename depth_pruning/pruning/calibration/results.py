# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""What one calibration measured, and for which graph.

:class:`CalibrationResult` is the record an activation scorer scores from.
:class:`~depth_pruning.pruning.calibration.runner.CalibrationRunner` fills
it; the scorer reads it. :func:`unrecorded` finds the observed sites that
no gradient reached.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from depth_pruning.pruning.calibration.planning import ActivationMeasurementPlan

if TYPE_CHECKING:
    import torch

    from depth_pruning.pruning.calibration.planning import ActivationSite
    from depth_pruning.pruning.width.plans import WidthPlan


def unrecorded(sites: Iterable[ActivationSite], scores: Mapping[int, torch.Tensor],
               scores_in: Mapping[int, torch.Tensor],
               value_scores: Mapping[str, torch.Tensor] | None = None) -> set[ActivationSite]:
    """The observed *sites* without channel scores, because no gradient reached them."""
    def recorded(site: ActivationSite) -> bool:
        if site.module is None:
            return site.node_name in (value_scores or {})
        return id(site.module) in (scores_in if site.kind == "input" else scores)

    return {site for site in sites if not recorded(site)}


@dataclass(eq=False)
class CalibrationResult:
    """Aggregated measurements of one calibration, filled in place.

    A scorer owns one result for its lifetime. The runner writes into it and
    sets :attr:`complete` only after every pass succeeded; :meth:`reset`
    empties it again. The channel stores are the width scorer's own
    ``scores`` and ``scores_in`` dicts, which the pruner's width scorer and
    its shallow copies read as well, and which channel selection reads
    between the two passes. The pair costs are the width scorer's own dict
    too. Channel scores at an FX value that no module stands for, such as
    an attention block's output, are the result's own
    (:attr:`value_channel_scores`). So every dict here is cleared and
    refilled, never replaced. Only aggregated scores are kept: no activations,
    gradients or autograd graphs.
    """

    #: Planned boundaries, plus the reason each unsupported key is unscored.
    plan: ActivationMeasurementPlan = field(default_factory=ActivationMeasurementPlan)
    #: ``pruner.graph_version`` the plan was made for; ``None`` before planning.
    graph_version: int | None = None
    #: Depth score per measurement key.
    scores: dict[str, float] = field(default_factory=dict)
    #: Observations summed into each depth score.
    observation_counts: dict[str, int] = field(default_factory=dict)
    #: Width plan chosen for each measurement key that removes channels.
    width_plans: dict[str, WidthPlan] = field(default_factory=dict)
    #: ``(removed indices, low, high)`` bypass alignment per measurement key. ``low`` leaves out
    #: the output channels that a width plan removes as well.
    bypass_plans: dict[str, tuple[torch.Tensor, int, int]] = field(default_factory=dict)
    #: ``id(module) -> |h · ∇h|`` per output channel.
    channel_scores: dict[int, torch.Tensor] = field(default_factory=dict)
    #: ``id(module) -> |x · ∇x|`` per input channel, recorded at a consumer.
    channel_scores_in: dict[int, torch.Tensor] = field(default_factory=dict)
    #: ``node name -> |h · ∇h|`` per channel of an FX value that no module stands for.
    value_channel_scores: dict[str, torch.Tensor] = field(default_factory=dict)
    #: ``[C_x, C_y]`` pair costs per measurement key, where a width scorer chooses the kept set.
    pair_costs: dict[str, torch.Tensor] = field(default_factory=dict)
    #: Whether every pass succeeded; scorers score nothing until it is set.
    complete: bool = False

    def reset(self) -> None:
        """Forget every measurement, keeping the identity of each dict."""
        self.plan = ActivationMeasurementPlan()
        self.graph_version = None
        self.complete = False
        for store in (self.scores, self.observation_counts, self.width_plans,
                      self.bypass_plans, self.channel_scores, self.channel_scores_in,
                      self.value_channel_scores, self.pair_costs):
            store.clear()
