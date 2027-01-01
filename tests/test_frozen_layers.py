"""Freezing layers changes what trains, not the structure: their groups are found, ranked and pruned like all others.

Torch-Pruning reads the couplings from autograd, which records nothing of
the layers ahead of the first trainable parameter. The dependency graph
missed them, so a ranking failed at the first of them that is a group.
Trimming a layer replaces its parameters, and the new ones were trainable.
"""

from __future__ import annotations

import math

import pytest
import torch
import torch_pruning as tp
from torch import nn

import depth_pruning as dp
from depth_pruning.graph import dependency
from tests.helpers.pruners import BUILDERS

INPUT = torch.randn(2, 4, generator=torch.Generator().manual_seed(0))


class Layers(nn.Module):
    """Three groups. ``offset`` is a parameter that belongs to no layer."""

    def __init__(self):
        super().__init__()
        self.first, self.second = nn.Linear(4, 8), nn.Linear(8, 8)
        self.offset = nn.Parameter(torch.randn(8))
        self.narrow, self.head = nn.Linear(8, 6), nn.Linear(6, 2)

    def forward(self, x):
        x = self.second(self.first(x).relu()) + self.offset
        return self.head(self.narrow(x.relu()))


def _pruner(frozen: tuple[str, ...], builder=dp.GraphBuilder) -> dp.DepthPruner:
    torch.manual_seed(0)
    model = Layers().eval()
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(not name.startswith(frozen))
    magnitude = tp.importance.GroupMagnitudeImportance(p=2, group_reduction="sum", normalizer=None)
    return dp.DepthPruner(model, INPUT, excluded={"head"}, graph_builder_cls=builder, width_importance=magnitude,
                          depth_importance=dp.AggregateDepthImportance(magnitude))


def _scores(pruner: dp.DepthPruner) -> dict[str, float]:
    return {item.group.label: item.importance for item in pruner.get_pruning_groups()}


def _frozen(pruner: dp.DepthPruner) -> set[str]:
    return {name for name, parameter in pruner.model.named_parameters() if not parameter.requires_grad}


@BUILDERS
@pytest.mark.parametrize("frozen", [("first",), ("first", "second", "offset"), ("offset",), ("",)],
                         ids=["the first layer", "the first layers", "a parameter", "everything"])
def test_frozen_layers_are_ranked_and_pruned_like_all_others(builder, frozen):
    expected = _scores(_pruner((), builder))
    assert len(expected) == 3 and all(map(math.isfinite, expected.values()))
    for label in expected:
        pruner = _pruner(frozen, builder)
        before = _frozen(pruner)
        assert before
        assert _scores(pruner) == expected
        assert _frozen(pruner) == before   # only the trace needed the gradients
        pruner.step(groups=[item for item in pruner.get_pruning_groups() if item.group.label == label])
        assert label not in pruner.name_to_module and pruner.model(INPUT).shape == (2, 2)
        assert _frozen(pruner) == before & dict(pruner.model.named_parameters()).keys()


def test_a_trace_that_fails_leaves_the_layers_frozen(monkeypatch):
    def fail(self, model, **_):
        assert all(parameter.requires_grad for parameter in model.parameters())
        raise RuntimeError("no trace")

    monkeypatch.setattr(dependency.DependencyGraph, "build_dependency", fail)
    pruner = _pruner(("first",))
    with pytest.raises(RuntimeError, match="no trace"):
        pruner.dep_graph
    assert _frozen(pruner) == {"first.weight", "first.bias"}
