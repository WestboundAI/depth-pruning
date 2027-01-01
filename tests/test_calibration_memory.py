"""Recalibrating keeps nothing of the calibration before it, and the dependency trace keeps no activations.

``torch.fx.Graph`` remembers the nodes it erased, and a node keeps its
target. A probe that held its callbacks therefore kept each calibration
alive: the runner, its scorer, the width plans and that step's dependency
graph. The dependency graph in turn held the autograd graph of its trace,
and with it every activation of the example inputs.
"""
from __future__ import annotations

import contextlib
import gc
import weakref

import pytest
import torch
import torch_pruning as tp
from torch import nn
from torch_pruning.dependency import DependencyGraph

import depth_pruning as dp
from depth_pruning.pruning.calibration.results import CalibrationResult
from tests.helpers.pruners import BUILDERS

KEPT = (DependencyGraph, CalibrationResult)


class ResidualChain(nn.Module):
    """Additions that feed each other directly, so calibration observes graph values."""

    def __init__(self, blocks: int = 6, width: int = 8):
        super().__init__()
        self.stem = nn.Conv2d(3, width, 3, padding=1)
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.BatchNorm2d(width), nn.ReLU(), nn.Conv2d(width, width, 3, padding=1))
            for _ in range(blocks))
        self.head = nn.Linear(width, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        for block in self.blocks:
            x = x + block(x)
        return self.head(x.mean((2, 3)))


def _alive() -> list[object]:
    gc.collect()
    return [obj for obj in gc.get_objects() if type(obj) in KEPT]


def _scorers() -> tuple[dp.DepthActivationImportance, dp.WidthActivationImportance]:
    width = dp.WidthActivationImportance()
    return dp.DepthActivationImportance(width_scorer=width), width


@BUILDERS
@pytest.mark.parametrize("fresh_scorers", [False, True], ids=["same-scorers", "fresh-scorers"])
def test_recalibration_keeps_nothing_of_the_one_before(builder, fresh_scorers):
    torch.manual_seed(0)
    x = torch.randn(2, 3, 16, 16)

    def forward_fn(model: nn.Module) -> None:
        model(x.clone().requires_grad_()).square().sum().backward()

    older = weakref.WeakSet(_alive())  # what other tests left behind
    depth, width = _scorers()
    pruner = dp.DepthPruner(ResidualChain().eval(), x, depth_importance=depth, width_importance=width,
                            graph_builder_cls=builder)
    built = weakref.WeakSet()
    for _ in range(4):
        if fresh_scorers:
            depth, width = _scorers()
            pruner.set_importance(depth, width)
        pruner.calibrate(forward_fn)
        built.add(pruner.dep_graph)
        pruner.step()
    del depth, width

    kept = [obj for obj in _alive() if obj not in older]
    assert len(built) <= 1
    for kind in KEPT:
        assert sum(type(obj) is kind for obj in kept) <= 1, kind.__name__


def test_dependency_trace_keeps_no_activation():
    """The second conv's backward node would save its input, the first conv's output."""
    model = nn.Sequential(nn.Conv2d(3, 4, 3), nn.Conv2d(4, 4, 3)).eval()
    pruner = dp.DepthPruner(model, torch.randn(1, 3, 8, 8))
    outputs = []
    handle = pruner.model.get_submodule("0").register_forward_hook(
        lambda module, args, output: outputs.append(weakref.ref(output)))
    graph = pruner.dep_graph
    handle.remove()
    gc.collect()
    assert graph is not None and outputs
    assert all(output() is None for output in outputs)


def _magnitude() -> tp.importance.Importance:
    return tp.importance.GroupMagnitudeImportance(p=2, group_reduction="sum", normalizer=None)


def _tiny_yolov8n() -> dp.DepthPruner:
    pytest.importorskip("ultralytics")
    from ultralytics.nn.tasks import DetectionModel
    from Yolov.runner import build_pruner

    torch.manual_seed(0)
    model = DetectionModel("yolov8n.yaml", nc=2, verbose=False).eval()
    magnitude = _magnitude()
    return build_pruner(model, torch.rand(2, 3, 64, 64), width_scorer=magnitude,
                        depth_scorer=dp.AggregateDepthImportance(scorer=magnitude))


def _tiny_qwen3() -> dp.DepthPruner:
    pytest.importorskip("transformers")
    pytest.importorskip("depth_pruning.custom")
    from tests.helpers.qwen import make_qwen3_pruner, tiny_qwen3

    return make_qwen3_pruner(tiny_qwen3())


def _groups(graph: DependencyGraph) -> list[list[tuple[str, tuple[int, ...]]]]:
    return [[(str(dep), tuple(idxs)) for dep, idxs in group] for group in graph.get_all_groups()]


@pytest.mark.parametrize("make", [_tiny_yolov8n, _tiny_qwen3], ids=["yolov8n", "qwen3"])
def test_trace_without_activations_finds_the_same_groups(make, monkeypatch):
    pruner = make()
    lean = _groups(pruner.dep_graph)
    assert lean
    monkeypatch.setattr(torch.autograd.graph, "saved_tensors_hooks",
                        lambda pack, unpack: contextlib.nullcontext())
    pruner._graph_builder.build()
    assert _groups(pruner.dep_graph) == lean
