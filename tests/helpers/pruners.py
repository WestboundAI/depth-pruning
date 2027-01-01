"""Pruner builders and scorers shared by several test modules."""
from __future__ import annotations

import pytest
import torch
from torch import nn

import depth_pruning as dp
from tests.helpers.models import CNN_EXCLUDED, CNN_INPUT

BUILDERS = pytest.mark.parametrize("builder", [dp.GraphBuilder, dp.DynamoGraphBuilder],
                                   ids=["fx", "dynamo"])
"""Run a test once per tracer."""


def additions(pruner):
    return [g for g in dp.discover_pruning_groups(pruner)
            if isinstance(g.root_spec, dp.AdditionRootSpec)]


class FixedWidth:
    def __call__(self, group):
        n = len(group[0].idxs)
        # Noncontiguous removals catch incorrect slicing/order and re-selection.
        return torch.tensor([10. if i%2 == 0 else 1. for i in range(n)])


def make_width_pruner(model, x, **kwargs):
    return dp.DepthPruner(model.eval(),x,width_importance=kwargs.pop('width_importance', FixedWidth()),**kwargs)


def calibrated_activation_pruner(
    model: nn.Module,
) -> tuple[dp.DepthPruner, dp.WidthActivationImportance, dict]:
    """Pruner with shared activation width+depth scorers; no weight grads."""
    width = dp.WidthActivationImportance()
    depth = dp.DepthActivationImportance(width_scorer=width)
    pruner = dp.DepthPruner(
        model=model,
        example_inputs=CNN_INPUT,
        excluded=CNN_EXCLUDED,
        depth_importance=depth,
        width_importance=width,
        residual_groups=False,
    )
    calls = {"n": 0}

    def _calib(m: nn.Module) -> None:
        calls["n"] += 1
        for _ in range(2):
            x = CNN_INPUT.detach().requires_grad_(True)
            m.zero_grad(set_to_none=True)
            m(x).sum().backward()

    pruner.calibrate(forward_fn=_calib)
    return pruner, width, calls
