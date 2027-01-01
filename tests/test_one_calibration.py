"""Depth and width scorers share one calibration: one run, one result, no site observed twice for one purpose.

The depth scorer runs the calibration and owns its result. An activation
width scorer is filled by the same run: the result's channel stores are the
width scorer's own dicts. When channels must be chosen from those scores,
the run takes two passes: the width sites first, then the depth boundaries
at the channels that were chosen. The first pass also reads the boundary
of a group whose kept channels are chosen as a set, for its pair costs.
"""
from __future__ import annotations

import torch
import torch_pruning as tp
from torch import nn

import depth_pruning as dp
from depth_pruning.pruning.calibration import runner
from tests.helpers.pruners import BUILDERS


class Widening(nn.Module):
    """Removing ``body`` narrows ``head`` from 16 inputs to 8, so the kept channels must be chosen."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 8, 3, padding=1)
        self.body = nn.Conv2d(8, 16, 3, padding=1)
        self.head = nn.Conv2d(16, 4, 1)

    def forward(self, x):
        return self.head(self.body(self.stem(x)))


def _calibrate(width, builder, monkeypatch):
    """Calibrate once; return the depth scorer, the forward passes and the sites that each pass observed."""
    torch.manual_seed(0)
    x = torch.randn(2, 3, 8, 8)
    depth = dp.DepthActivationImportance(width_scorer=width)
    pruner = dp.DepthPruner(Widening().eval(), x, excluded={"stem", "head"}, graph_builder_cls=builder,
                            depth_importance=depth, width_importance=width)
    passes, observed = [], []

    def forward_fn(model):
        passes.append(model)
        model(x.clone().requires_grad_()).square().sum().backward()

    class Recording(runner.HookSession):
        def install(self, callbacks):
            observed.append({site: len(observers) for site, observers in callbacks.items()})
            return super().install(callbacks)

    forward_fn(pruner.model)  # weight gradients, which a Torch-Pruning width scorer reads
    passes.clear()
    monkeypatch.setattr(runner, "HookSession", Recording)
    result, revision = depth.calibration_result, depth.calibration_revision
    pruner.calibrate(forward_fn)
    assert depth.calibration_result is result and result.complete
    assert depth.calibration_revision == revision + 1
    return pruner, depth, passes, observed


@BUILDERS
def test_activation_depth_and_width_share_one_calibration(builder, monkeypatch):
    width = dp.WidthActivationImportance()
    pruner, depth, passes, observed = _calibrate(width, builder, monkeypatch)
    result = depth.calibration_result

    # One result: the width scorer reads the stores that the depth scorer's run filled.
    assert result.channel_scores is width.scores and result.channel_scores_in is width.scores_in
    assert width.scores_in and result.graph_version == pruner.graph_version

    # Both scorers say that they are calibrated for this graph, until an edit.
    (group,) = dp.discover_pruning_groups(pruner)
    assert depth.calibrated_for(group) and width.calibrated_for(pruner) and pruner.width_calibrated

    # Two passes. The first observes each width site and, for the pair costs of the one group that
    # chooses its channels, that group's boundary. The second observes the boundary for the depth score.
    (boundary,) = result.plan.depth.values()
    assert len(passes) == len(observed) == 2
    assert not result.plan.width_sites & {boundary.x, boundary.y}
    assert set(observed[0]) == result.plan.width_sites | {boundary.x, boundary.y}
    assert set(observed[1]) == {boundary.x, boundary.y}
    assert set(observed[0].values()) == set(observed[1].values()) == {1}
    assert set(result.pair_costs) == {boundary.key} and result.pair_costs is width.pair_costs
    assert set(width.signed_scores_in) == set(width.scores_in) and set(width.signed_scores) == set(width.scores)

    (ranked,) = pruner.get_pruning_groups()
    assert ranked.group.label == "body" and ranked.importance < float("inf")
    pruner.step()
    assert not depth.calibrated_for(group) and not width.calibrated_for(pruner) and not pruner.width_calibrated


@BUILDERS
def test_a_weight_width_scorer_needs_one_pass(builder, monkeypatch):
    width = tp.importance.GroupTaylorImportance(group_reduction="sum", normalizer=None)
    pruner, depth, passes, observed = _calibrate(width, builder, monkeypatch)
    result = depth.calibration_result

    (boundary,) = result.plan.depth.values()
    assert len(passes) == len(observed) == 1
    assert set(observed[0]) == result.plan.width_sites | {boundary.x, boundary.y}
    assert set(observed[0].values()) == {1}

    (ranked,) = pruner.get_pruning_groups()
    assert ranked.group.label == "body" and ranked.importance < float("inf")
