# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""Channel selection shared by the width planners.

:func:`selection_scores` asks a width scorer for one finite score per
channel, :func:`lowest_k` picks the lowest-scoring channels, and
:func:`ancestor_channel_budgets` splits a removal across concatenated
ancestors. The planners call these through this module, so a test can
patch one name to watch every selection.

A width scorer that is a :class:`ChannelChooser` may choose the channels
of a :class:`ChannelChoice` as a set instead: the planners ask
:func:`chosen_removed` first. :func:`aligned_keep` is the exact choice
from what each channel costs in each place it could fill
(:func:`choice_costs`).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from depth_pruning.errors import InvalidWidthPlan, MissingGradients
from depth_pruning.graph.dependency import channel_scores, lacks_gradients

if TYPE_CHECKING:
    from torch_pruning.dependency import Group

    from depth_pruning.pruning.roots.base import RootSpec

#: The most pair costs calibration keeps for one boundary, ``C_x × C_y`` numbers.
#: A larger boundary is not measured, and its lowest-scoring channels go.
MAX_PAIR_COSTS = 1 << 20


@dataclass(frozen=True, eq=False)
class ChannelChoice:
    """One selection of a width planner: remove *n_to_remove* of the *width* channels of *group*.

    *root* is the root whose removal makes the selection, and *side* the
    side of it that is the wider: ``"in"`` for a root that narrows its
    input, ``"out"`` for one that widens it. An addition's input is the
    value it keeps, and its output the sum. *group* is the cascade whose
    channels are selected, in its root's order.

    For a module concatenated into the root's input, *arm* is ``(first
    channel, first place, repetitions)``: where the module's channels start
    on the root's input, where the kept ones start on its output, and how
    often the concatenation repeats them. A repeated module can give up
    more channels than the root needs; the root's output then loses the
    rest, and *places* lists the output channels that stay, in order.
    """

    root: RootSpec
    group: Group
    side: str
    width: int
    n_to_remove: int
    arm: tuple[int, int, int] | None = None
    places: tuple[int, ...] | None = None


class ChannelChooser:
    """A width scorer that may choose the channels a removal keeps as a set.

    A width scorer scores channels one by one, and a planner removes the
    lowest-scoring ones. A scorer that subclasses this is asked first, for
    each :class:`ChannelChoice` a planner offers.
    """

    def choose_removed(self, choice: ChannelChoice) -> Sequence[int] | None:
        """The positions, on the root of ``choice.group``, of the channels to remove.

        ``None`` leaves the choice to the channel scores.
        """
        return None


def chosen_removed(scorer: Any, choice: ChannelChoice) -> list[int] | None:
    """The channels *scorer* removes for *choice*, in ascending order, or ``None`` when it leaves the choice open.

    Raises ``InvalidWidthPlan`` when the scorer names other than
    ``choice.n_to_remove`` distinct channels of the cascade.
    """
    if not isinstance(scorer, ChannelChooser):
        return None
    removed = scorer.choose_removed(choice)
    if removed is None:
        return None
    removed = sorted(int(index) for index in removed)
    if (len(removed) != choice.n_to_remove or len(set(removed)) != len(removed)
            or (removed and not 0 <= removed[0] <= removed[-1] < choice.width)):
        raise InvalidWidthPlan(
            f"{type(scorer).__name__} chose {len(removed)} channels to remove, "
            f"not {choice.n_to_remove} of {choice.width}")
    return removed


def choice_costs(pairs: torch.Tensor, choice: ChannelChoice) -> torch.Tensor | None:
    """What each channel of *choice* costs in each place it could fill, from its root's pair costs.

    *pairs* is ``[C_x, C_y]`` for the root's input ``X`` and output ``Y``
    (:func:`~depth_pruning.pruning.importance.numerics.pair_taylor`). The
    result is ``[width, kept]``, the input of :func:`aligned_keep`:

    - a narrowing root keeps channels of ``X`` for the places of ``Y``;
    - a widening root keeps places of ``Y`` for the channels of ``X``, so
      the costs are transposed;
    - a concatenated module reads its block of the costs, summed over the
      repetitions of the concatenation, at the output channels that stay.

    ``None`` when the costs do not have the shape the choice needs or are
    not finite.
    """
    kept = choice.width - choice.n_to_remove
    if pairs.dim() != 2 or kept < 0:
        return None
    pairs = pairs.detach().to(dtype=torch.float64, device="cpu")
    if choice.places is not None:
        pairs = pairs[:, list(choice.places)]
    if choice.arm is None:
        cost = pairs if choice.side == "in" else pairs.T
    else:
        first, place, repeats = choice.arm
        blocks = [pairs[first + r * choice.width:first + (r + 1) * choice.width,
                        place + r * kept:place + (r + 1) * kept] for r in range(repeats)]
        if not blocks or any(block.shape != (choice.width, kept) for block in blocks):
            return None
        cost = torch.stack(blocks).sum(0)
    if cost.shape != (choice.width, kept) or not torch.isfinite(cost).all():
        return None
    return cost


def selection_scores(scorer, group, width):
    """One finite score per channel, or ``None`` when *scorer* has none for *group*.

    Raises ``InvalidWidthPlan`` for scores of another count or that are not
    finite, and ``MissingGradients`` when the scorer lacks the gradients it
    reads: those of the weights, or those that calibration records for a
    scorer that has a ``lacks_gradients`` of its own.
    """
    scores = channel_scores(scorer, group)
    if scores is None:
        if lacks_gradients(scorer, group):
            raise MissingGradients("weight", "width")
        unrecorded = getattr(scorer, "lacks_gradients", None)
        if unrecorded is not None and unrecorded(group):
            raise MissingGradients("activation", "width")
        return None
    if not isinstance(scores, torch.Tensor) or scores.numel() != width or not torch.isfinite(scores).all():
        raise InvalidWidthPlan(f"Expected {width} finite channel scores")
    return scores.detach().reshape(-1)


def lowest_k(scores: torch.Tensor, k: int) -> list[int]:
    """Return the *k* positions of the smallest values in *scores*.

    ``scores`` is the 1-D tensor returned by a
    ``torch_pruning.Importance`` instance applied to a TP dependency
    group; the indices returned are positional (i.e. into the channel
    list of that group).
    """
    n = int(scores.numel())
    if n == 0 or k <= 0:
        return []
    k = min(k, n)
    flat = scores.detach().to(torch.float32).reshape(-1)
    return torch.argsort(flat)[:k].tolist()


def aligned_keep(cost: Any, skip: Any) -> list[int]:
    """The channels ``i_0 < … < i_{k-1}`` to keep that minimise ``Σ_j cost[i_j, j] + Σ_{i not kept} skip[i]``.

    *cost* is ``[n, k]``: ``cost[i, j]`` is what it costs when channel ``i``
    stands in place ``j``. The kept channels fill the ``k`` places in
    order, as a bypass splices a wide tensor into a narrower one.
    ``skip[i]`` is what dropping channel ``i`` costs everywhere else.

    The minimum is exact: a dynamic programme over channels and places, in
    double precision. Among equal totals the later channel is kept.
    Raises ``ValueError`` when there are more places than channels or a
    value is not finite.
    """
    cost = np.asarray(cost, dtype=float)
    skip = np.asarray(skip, dtype=float).reshape(-1)
    if cost.ndim != 2 or cost.shape[0] != skip.shape[0] or cost.shape[1] > cost.shape[0]:
        raise ValueError(f"Expected [n, k] costs with k <= n and n skip losses, got {cost.shape} and {skip.shape}")
    if not (np.isfinite(cost).all() and np.isfinite(skip).all()):
        raise ValueError("Alignment costs must be finite")
    n, k = cost.shape
    gain = cost - skip[:, None]               # keeping channel i in place j costs cost[i, j] and saves skip[i]
    best = np.full((k + 1, n + 1), np.inf)    # best[j, m]: the first j places filled from the first m channels
    best[0] = 0.0
    take = np.zeros((k + 1, n + 1), dtype=bool)
    for j in range(1, k + 1):
        candidate = best[j - 1, :-1] + gain[:, j - 1]    # channel i fills place j - 1
        running = np.minimum.accumulate(candidate)
        best[j, 1:] = running
        take[j, 1:] = candidate <= running
    keep: list[int] = []
    i = n
    for j in range(k, 0, -1):
        while not take[j, i]:
            i -= 1
        keep.append(i - 1)
        i -= 1
    return keep[::-1]


def ancestor_channel_budgets(groups, total_to_remove: int) -> list[int]:
    """Per-ancestor channel counts whose multiplied total covers *total_to_remove*.

    Proportional ``round`` budgets can land short of the target (e.g. three
    64-channel cat slices for 64 channels gives ``3 x round(21.33) = 63``);
    the cat then keeps one extra channel and the rewired graph fails shape
    checks.  A reconcile loop nudges budgets until
    ``sum(b * mult) == total_to_remove`` whenever that is achievable:

    * overshoot -- decrement the ancestor with the **smallest**
      ``effective_multiplier`` among arms whose multiplier fits the
      remaining gap (prune less from the more direct arm);
    * undershoot -- increment the ancestor with the **largest**
      ``effective_multiplier`` among arms whose multiplier fits the
      remaining gap (add removal where each channel counts most).

    When no arm fits the gap, fall back to the same min-/max-multiplier
    rule over all legal moves.  Stops when exact, when no legal move
    exists, or when a budget state repeats (infeasible targets on the
    multiplier lattice).
    """
    total_cat_width = sum(
        g.effective_multiplier * g.ancestor_channels for g in groups
    )
    if total_cat_width <= 0:
        return [0] * len(groups)
    budgets: list[int] = []
    for g in groups:
        slice_ch = g.effective_multiplier * g.ancestor_channels
        budget = round(total_to_remove * slice_ch / total_cat_width)
        channels = min(
            math.ceil(budget / g.effective_multiplier),
            g.ancestor_channels - 1,
        )
        budgets.append(max(channels, 0))

    removed = sum(b * g.effective_multiplier for b, g in zip(budgets, groups))
    seen: set[tuple[int, ...]] = set()
    while removed != total_to_remove:
        state = tuple(budgets)
        if state in seen:
            break
        seen.add(state)

        if removed > total_to_remove:
            gap = removed - total_to_remove
            candidates = [
                i for i, (b, _g) in enumerate(zip(budgets, groups))
                if b > 0
            ]
            if not candidates:
                break
            tight = [
                i for i in candidates
                if groups[i].effective_multiplier <= gap
            ]
            pool = tight if tight else candidates
            i = min(pool, key=lambda j: groups[j].effective_multiplier)
            budgets[i] -= 1
            removed -= groups[i].effective_multiplier
        else:
            gap = total_to_remove - removed
            candidates = [
                i for i, (b, g) in enumerate(zip(budgets, groups))
                if b < g.ancestor_channels - 1
            ]
            if not candidates:
                break
            tight = [
                i for i in candidates
                if groups[i].effective_multiplier <= gap
            ]
            pool = tight if tight else candidates
            i = max(pool, key=lambda j: groups[j].effective_multiplier)
            budgets[i] += 1
            removed += groups[i].effective_multiplier
    return budgets


def importance_fn(pruner: Any, scorer: Any) -> Any:
    """Prefer the pruner's width scorer and fall back to the supplied scorer."""
    w = getattr(pruner, "width_importance", None)
    return w if w is not None else scorer
