"""Bounds on the expensive calls that each public call makes.

The test counts calls to the operations whose repetition dominated
profiles (``tests/helpers/perf.py`` lists them) on the built-in scorers.

A count above its bound is a regression. A count below it fails until the
bound is lowered, so the bounds only tighten.
"""
from __future__ import annotations

from typing import Callable

import pytest
import torch
import torch_pruning as tp

import depth_pruning as dp
from tests.helpers.perf import CallCounter, assert_exact_counts
from tests.helpers.qwen import make_qwen3_pruner, tiny_qwen3

BOUNDS = {
    "resnet18": {
        "build": {"discover_rmsnorm_types": 3, "recompile": 2},
        "rank": {"build_dependency": 1, "channel_scores": 13, "DepGraphHelper": 52,
                 "analysis_signature": 1, "discover_transforms": 1},
        "step": {"DepGraphHelper": 1, "analysis_signature": 1, "recompile": 1},
    },
    "resnet18-additions": {
        "build": {"discover_rmsnorm_types": 3, "recompile": 2},
        "rank": {"discover_in_context": 1, "analysis_signature": 1,
                 "discover_transforms": 1},
        "step": {"discover_in_context": 2, "analysis_signature": 3, "recompile": 3},
    },
    "resnet50": {
        "build": {"discover_rmsnorm_types": 3, "recompile": 2},
        "rank": {"build_dependency": 1, "get_pruning_group": 62, "channel_scores": 108,
                 "DepGraphHelper": 244, "analysis_signature": 1,
                 "discover_transforms": 1},
        "step": {"DepGraphHelper": 1, "analysis_signature": 1, "recompile": 1},
    },
    "resnet18-activation": {
        "build": {"discover_rmsnorm_types": 2, "recompile": 2},
        "calibrate": {"build_dependency": 1, "DepGraphHelper": 13,
                      "discover_transforms": 1},
        "rank": {"DepGraphHelper": 39, "analysis_signature": 1},
        "step": {"DepGraphHelper": 1, "analysis_signature": 1, "recompile": 1},
    },
    "qwen3": {
        "build": {"discover_rmsnorm_types": 5, "export": 2, "unflatten": 1, "exported_module": 1,
                  "recompile": 4},
        "rank": {"build_dependency": 1, "get_pruning_group": 8, "channel_scores": 16,
                 "DepGraphHelper": 26, "analysis_signature": 2,
                 "discover_transforms": 1, "discover_custom": 1},
        "step": {"DepGraphHelper": 1, "analysis_signature": 1, "recompile": 1},
    },
    "qwen3-additions": {
        "build": {"discover_rmsnorm_types": 5, "export": 2, "unflatten": 1, "exported_module": 1,
                  "recompile": 4},
        "rank": {"discover_in_context": 1, "analysis_signature": 2,
                 "discover_transforms": 1, "discover_custom": 1},
        "step": {"discover_in_context": 1, "analysis_signature": 2, "recompile": 2},
    },
}
"""Calls per fixture and public call: construction, calibration, one ranking, and one step."""


def _magnitude() -> tp.importance.Importance:
    return tp.importance.GroupMagnitudeImportance(p=2, group_reduction="sum", normalizer=None)


def _resnet(arch: str, residual_groups: bool, size: int = 64) -> Callable[[], dp.DepthPruner]:
    models = pytest.importorskip("torchvision.models")
    torch.manual_seed(0)
    model = getattr(models, arch)(num_classes=10).eval()
    x = torch.rand(1, 3, size, size, generator=torch.Generator().manual_seed(2))
    magnitude = _magnitude()
    return lambda: dp.DepthPruner(
        model, x, excluded={"fc"}, residual_groups=residual_groups,
        depth_importance=dp.AggregateDepthImportance(scorer=magnitude), width_importance=magnitude,
    )


def _resnet18_activation() -> Callable[[], dp.DepthPruner]:
    models = pytest.importorskip("torchvision.models")
    torch.manual_seed(0)
    model = models.resnet18(num_classes=10).eval()
    x = torch.rand(2, 3, 64, 64, generator=torch.Generator().manual_seed(2))

    def build():
        width = dp.WidthActivationImportance()
        return dp.DepthPruner(model, x, excluded={"fc"}, residual_groups=False,
                              depth_importance=dp.DepthActivationImportance(width_scorer=width),
                              width_importance=width)
    return build


def _calibrate(pruner: dp.DepthPruner) -> None:
    x = pruner.example_inputs
    pruner.calibrate(lambda model: model(x.clone().requires_grad_()).sum().backward())


def _qwen3(residual_groups: bool) -> Callable[[], dp.DepthPruner]:
    model = tiny_qwen3(num_hidden_layers=2)
    ids = torch.randint(0, 100, (1, 8), generator=torch.Generator().manual_seed(2))
    return lambda: make_qwen3_pruner(model, ids, residual_groups=residual_groups)


FIXTURES = {
    "resnet18": (lambda: _resnet("resnet18", False), 1, None),
    "resnet18-additions": (lambda: _resnet("resnet18", True), 3, None),
    # Bottleneck blocks change width, so most groups score width plans.
    "resnet50": (lambda: _resnet("resnet50", False, size=32), 1, None),
    "resnet18-activation": (_resnet18_activation, 1, _calibrate),
    "qwen3": (lambda: _qwen3(False), 1, None),
    "qwen3-additions": (lambda: _qwen3(True), 2, None),
}
"""Each fixture's pruner factory, how many groups its step prunes at once, and its calibration."""


@pytest.mark.parametrize("name", list(FIXTURES))
def test_expensive_calls_per_public_call(name):
    factory, steps, calibrate = FIXTURES[name]
    build = factory()
    counts = {}
    with CallCounter() as counter:
        pruner = build()
    counts["build"] = dict(counter.counts)
    if calibrate is not None:
        with CallCounter() as counter:
            calibrate(pruner)
        counts["calibrate"] = dict(counter.counts)
    with CallCounter() as counter:
        ranked = pruner.get_pruning_groups()
    counts["rank"] = dict(counter.counts)
    with CallCounter() as counter:
        pruner.step(steps, groups=ranked)
    counts["step"] = dict(counter.counts)

    assert_exact_counts(counts, BOUNDS[name], f"BOUNDS[{name!r}]")


def test_a_head_prune_recompiles_once():
    pruner = _qwen3(False)()
    # The aggregate leaves head width edits unscored, so prune a discovered
    # o_proj group directly: it plans whole KV groups with the width scorer.
    o_proj = [g for g in dp.discover_pruning_groups(pruner) if g.label.endswith("self_attn.o_proj")]
    with CallCounter() as counter:
        o_proj[0].prune()
    # The head-count patch leaves its recompile to the rewire that follows.
    assert o_proj and counter.counts["recompile"] == 1


def test_refresh_code_recompiles_only_code_a_patch_left_stale():
    pruner = dp.DepthPruner(torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.ReLU()), torch.randn(2, 4))
    builder = pruner._graph_builder
    with CallCounter() as counter:
        builder.refresh_code()
        builder._stale_code = builder.fx_graph.code
        builder.refresh_code()
        builder.refresh_code()
        builder._stale_code = builder.fx_graph.code
        builder.fx_graph.recompile()
        builder.refresh_code()
    assert counter.counts == {"recompile": 2}
