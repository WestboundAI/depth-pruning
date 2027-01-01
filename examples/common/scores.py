"""The importance scores that the examples compare, by name.

A *score* ranks the groups, so it says which one goes. A *width scorer* chooses the channels where
a removal must also drop some. ``comparison.py`` runs them, and ``results.py`` labels its rows with them.
"""
from __future__ import annotations

import math
import random
import zlib
from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch_pruning as tp

import depth_pruning as dp
from depth_pruning.pruning.importance.depth_scorers.per_cost import PerCostImportance
from depth_pruning.pruning.importance.depth_scorers.trial import TrialRemovalImportance

# Measurements to refresh before each ranking.
ACTIVATIONS = "activations"  # Backpropagate through activations during calibration.
FORWARD = "forward"  # Collect activations without gradients.
GRADIENTS = "gradients"  # Accumulate gradients on the weights.

# The plots also use ACTIVATIONS as a color category.
TRIAL, WEIGHTS, NOTHING = "trial", "weights", "nothing"


def finite(ranked: list[dp.ScoredGroup]) -> list[dp.ScoredGroup]:
    """The groups with a measured score. A group that cannot be scored has ``inf``."""
    return [item for item in ranked if math.isfinite(item.importance)]


# Width scorers: which channels go


class OneByOne(dp.WidthActivationImportance):
    """Activation Taylor without alignment: the channels with the lowest scores go."""

    aligns_channels = False


class RandomChannels(tp.importance.Importance):
    """A random order of each layer's channels, the same whenever it is asked again."""

    def __init__(self, draw: int):
        self.draw = draw

    def __call__(self, group) -> torch.Tensor:
        dependency, channels = group[0]
        seed = zlib.crc32(f"{self.draw} {dependency.target.name} {len(channels)}".encode())
        return torch.rand(len(channels), generator=torch.Generator().manual_seed(seed))


@dataclass(frozen=True)
class WidthScorer:
    """How a removal that must also drop channels chooses them."""

    name: str
    label: str
    looks_at: str
    build: Callable[[], tp.importance.Importance]
    needs: str = ""


def weight_taylor():
    """Sum weight Taylor contributions without normalizing scores across channels."""
    return tp.importance.GroupTaylorImportance(group_reduction="sum", normalizer=None)


def weight_magnitude():
    """Sum squared weight magnitudes across each channel's dependencies."""
    return tp.importance.GroupMagnitudeImportance(p=2, group_reduction="sum", normalizer=None)


WIDTH_SCORERS = {scorer.name: scorer for scorer in (
    WidthScorer("aligned", "Activation Taylor, aligned", ACTIVATIONS, dp.WidthActivationImportance, needs=ACTIVATIONS),
    WidthScorer("one-by-one", "Activation Taylor, one by one", ACTIVATIONS, OneByOne, needs=ACTIVATIONS),
    WidthScorer("weight-taylor", "Weight Taylor", WEIGHTS, weight_taylor, needs=GRADIENTS),
    WidthScorer("weight-magnitude", "Weight magnitude", WEIGHTS, weight_magnitude),
    WidthScorer("random-1", "Random", NOTHING, lambda: RandomChannels(1)),
    WidthScorer("random-2", "Random", NOTHING, lambda: RandomChannels(2)),
    WidthScorer("random-3", "Random", NOTHING, lambda: RandomChannels(3)),
)}


# Depth scorers: which group goes


class RandomGroups(dp.DepthImportance):
    """A random order of the groups. The same *seed* gives the same order."""

    supports_addition_groups = True
    supports_addition_width = True

    def __init__(self, seed: int | str):
        self.random = random.Random(seed)

    def score_group(self, group) -> float:
        """Draw the next score from this baseline's seeded generator."""
        return self.random.random()


class LastLayerFirst(dp.DepthImportance):
    """The order of the network, from its end: the group whose last module runs last goes first."""

    supports_addition_groups = True
    supports_addition_width = True

    def score_group(self, group) -> float:
        """Negate the last member's graph position so later groups rank first."""
        members = group.root_spec.member_names
        return -float(max(position for position, node in enumerate(group.pruner.model.graph.nodes)
                          if node.op == "call_module" and node.target in members))


# Each function below takes the task and the width scorer, and returns the depth scorer.


def trial_per_parameter(task, width):
    """Rank trial removals by the loss of quality per parameter saved."""
    return TrialRemovalImportance(task.quality)


def trial_per_mac(task, width):
    """Rank trial removals by the loss of quality per MAC saved."""
    return TrialRemovalImportance(task.quality, cost=task.macs)


def trial(task, width):
    """Compare trial quality directly, regardless of the size reduction."""
    return TrialRemovalImportance(task.quality, cost=None)


def activation_taylor(task, width):
    """Share the channel scorer with activation Taylor for groups."""
    return dp.DepthActivationImportance(width_scorer=width)


def activation_taylor_per_parameter(task, width):
    """Normalize each activation Taylor score by the number of parameters saved."""
    return PerCostImportance(activation_taylor(task, width))


def angular(task, width):
    """Compare residual inputs and outputs using forward passes only."""
    return dp.DepthAngularImportance()


def sum_of_channel_scores(task, width):
    """Weight Taylor and weight magnitude add up the width scorer's scores of the weights that go.

    Torch-Pruning's weight Taylor has no score for a depthwise convolution and its batch norm, so a
    group of these two alone never goes.
    """
    return dp.AggregateDepthImportance(width)


def last_layer_first(task, width):
    """Use reverse execution order as a baseline without reading model weights."""
    return LastLayerFirst()


def random_order(draw: int) -> Callable:
    """Another order for every draw and every model."""
    return lambda task, width: RandomGroups(f"{draw} {task.name}")


@dataclass(frozen=True)
class Score:
    """One way to rank the groups. Runs with the same label are averaged in the tables."""

    name: str
    label: str
    looks_at: str
    build: Callable
    needs: str = ""
    """What the depth scorer itself needs. Without it, the width scorer says what is measured."""
    width: str = "aligned"
    """The width scorer, which chooses the channels."""
    categories: tuple[str, ...] = ("cnns", "yolo", "llms", "speech")
    dash: str = ""
    """The line in the figures: solid, or the lengths of its dashes and gaps."""
    optional: bool = False
    """Runs only when it is asked for by name: the results pages have no runs of it yet."""


SCORES = {score.name: score for score in (
    Score("trial-per-parameter", "Trial removal, per parameter", TRIAL, trial_per_parameter),
    Score("trial-per-mac", "Trial removal, per MAC", TRIAL, trial_per_mac, categories=("cnns", "yolo"), dash="6 4"),
    Score("trial", "Trial removal", TRIAL, trial, dash="2 3", optional=True),
    Score("activation-taylor", "Activation Taylor", ACTIVATIONS, activation_taylor, needs=ACTIVATIONS),
    Score("activation-taylor-per-parameter", "Activation Taylor, per parameter", ACTIVATIONS,
          activation_taylor_per_parameter, needs=ACTIVATIONS, dash="6 4"),
    Score("angular", "Angular distance", ACTIVATIONS, angular, needs=FORWARD, categories=("llms",), dash="2 3"),
    Score("weight-taylor", "Weight Taylor", WEIGHTS, sum_of_channel_scores, width="weight-taylor"),
    Score("weight-magnitude", "Weight magnitude", WEIGHTS, sum_of_channel_scores, width="weight-magnitude", dash="6 4"),
    Score("last-layer", "Last layer first", NOTHING, last_layer_first, dash="6 4"),
    Score("random-1", "Random", NOTHING, random_order(1)),
    Score("random-2", "Random", NOTHING, random_order(2)),
    Score("random-3", "Random", NOTHING, random_order(3)),
)}
