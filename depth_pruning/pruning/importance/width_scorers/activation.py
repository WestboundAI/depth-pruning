# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""Select channels using activation Taylor measurements and alignment costs."""
from __future__ import annotations

import torch
from torch import nn
from torch_pruning.pruner import importance as tp_importance

from depth_pruning.graph.dependency import governing_unit
from depth_pruning.pruning.importance import numerics
from depth_pruning.pruning.importance.calibrated_base import CalibratedWidthImportance
from depth_pruning.pruning.importance.width_scorers.recorded_scores import activation_scores_for_group
from depth_pruning.pruning.importance.width_scorers.unit_scorers import ChannelScorer
from depth_pruning.pruning.width import selection


class WidthActivationImportance(CalibratedWidthImportance):
    """Score channels using activations and their loss gradients over calibration data.

    For activation Taylor at both levels, share one scorer so that the
    depth measurements use the same channels as the edit::

        import depth_pruning as dp

        width = dp.WidthActivationImportance()
        pruner = dp.DepthPruner(
            model, x, excluded={"head"}, width_importance=width,
            depth_importance=dp.DepthActivationImportance(width_scorer=width),
        )
        pruner.calibrate(forward_fn)

    With an independent depth scorer, use ``pruner.calibrate_width(forward_fn)``.
    Repeat calibration after each edit. A missing channel measurement
    returns ``None``. A measured zero is a valid score.

    Args:
        scores: Optional store for output scores keyed by module identity.
        scores_in: Optional store for input scores keyed by module identity.
        multivariable: Sum ``activation * gradient`` over spatial or token
            positions before taking the absolute value per sample and
            channel. By default, sum the absolute values elementwise.
            A change takes effect at the next calibration.

    When bypassing a layer changes width, the position of each retained
    channel matters. For eligible boundaries, :meth:`choose_removed` weighs
    both the cost of replacing each position and the cost of dropping
    channels. Alignment always uses signed sums over positions. If pair
    costs are unavailable or the boundary exceeds ``selection.MAX_PAIR_COSTS``,
    the planner falls back to individual channel scores.
    """

    aligns_channels = True

    # Declare the reduction explicitly so summing_scorer can reuse this instance.
    group_reduction = "sum"
    normalizer = None

    def __init__(
        self,
        scores: dict[int, torch.Tensor] | None = None,
        scores_in: dict[int, torch.Tensor] | None = None,
        *,
        multivariable: bool = False,
    ):
        super().__init__(scores, scores_in)
        self.multivariable = multivariable
        #: TP-compatible attrs for :func:`make_pruning_aware_importance`
        #: (same defaults as ``GroupTaylorImportance``).
        self.target_types: tuple[type, ...] = (
            nn.modules.conv._ConvNd,
            nn.Linear,
            nn.modules.batchnorm._BatchNorm,
            nn.LayerNorm,
        )
        self.bias = False

    @staticmethod
    def _normalize(
        group_importance: torch.Tensor,
        normalizer: str | None,
    ) -> torch.Tensor:
        """Match TP magnitude scorers (``normalizer=None`` is the default)."""
        if normalizer is None:
            return group_importance
        return tp_importance.GroupMagnitudeImportance(
            normalizer=normalizer,
        )._normalize(group_importance, normalizer)

    def __call__(self, group) -> torch.Tensor | None:
        """Map recorded scores to root channels using the governing width unit."""
        if not len(group):
            return None
        pruner = self.bound.pruner
        if pruner is None:
            return ChannelScorer().activation_scores(None, None, group, self)
        governed = governing_unit(pruner, group)
        match = governed[0] if governed is not None else None
        return pruner.unit_scorer(match).activation_scores(pruner, match, group, self)

    def channel_taylor(self, activation, grad, channel_axis):
        """Reduce activation-gradient products to one score per channel."""
        return numerics.channel_taylor(activation, grad, channel_axis,
                                       multivariable=self.multivariable)

    def choose_removed(self, choice: selection.ChannelChoice) -> list[int] | None:
        """The channels outside the cheapest kept set of *choice*, or ``None`` where it is unmeasured.

        The pair costs are those of the root's depth boundary. The loss of
        dropping a channel is read on the choice's cascade, without the
        inputs of the modules that the root's removal deletes.
        """
        pruner = self.bound.pruner
        pairs = self.pair_costs.get(choice.root.measurement_key)
        if pruner is None or pairs is None:
            return None
        cost = selection.choice_costs(pairs, choice)
        if cost is None:
            return None
        modules = pruner.name_to_module
        deleted = frozenset(modules[name] for name in choice.root.member_names if name in modules)
        skip = activation_scores_for_group(
            choice.group, self.signed_scores, n_out=choice.width, scores_in=self.signed_scores_in,
            exclude_input_modules=deleted,
        )
        if skip is None:
            return None
        kept = set(selection.aligned_keep(cost, skip))
        return [index for index in range(choice.width) if index not in kept]
