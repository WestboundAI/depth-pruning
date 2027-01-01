"""Seeded models and pruners that the guard suites replay.

Each entry of :data:`FIXTURES` traces a seeded model and returns its pruner,
a forward call and, for a scorer that calibration fills, the calibration.
``tests/golden/`` holds one record per entry, so a change here moves them.
"""
from __future__ import annotations

from typing import Callable, NamedTuple

import pytest
import torch
import torch_pruning as tp
from torch import nn
from torch.nn import functional as F
from torch.utils._pytree import tree_leaves

import depth_pruning as dp
from tests.helpers.models import AdditionChain
from tests.helpers.qwen import make_qwen3_pruner, tiny_qwen3


class Setup(NamedTuple):
    pruner: dp.DepthPruner
    run: Callable[[nn.Module], object]
    calibrate: Callable[[dp.DepthPruner], None] | None = None


def _perturb(model: nn.Module, seed: int = 1) -> nn.Module:
    """Scale every parameter elementwise so that no two groups or channels tie."""
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.mul_(torch.empty(parameter.shape).uniform_(0.5, 1.5, generator=generator))
    return model


def _inputs(*shape: int, high: int | None = None) -> torch.Tensor:
    generator = torch.Generator().manual_seed(2)
    if high is not None:
        return torch.randint(0, high, shape, generator=generator)
    return torch.rand(*shape, generator=generator)


def _magnitude() -> tp.importance.Importance:
    return tp.importance.GroupMagnitudeImportance(p=2, group_reduction="sum", normalizer=None)


def _summed_outputs(x: torch.Tensor) -> Callable[[dp.DepthPruner], None]:
    """Calibrate on the sum of every output, for inputs that require gradients."""
    def forward_fn(m: nn.Module) -> None:
        outputs = tree_leaves(m(x.clone().requires_grad_()))
        sum(t.sum() for t in outputs if torch.is_tensor(t)).backward()

    return lambda pruner: pruner.calibrate(forward_fn)


def _resnet(arch: str, residual_groups: bool) -> Setup:
    models = pytest.importorskip("torchvision.models")
    torch.manual_seed(0)
    model = _perturb(getattr(models, arch)(num_classes=10).eval())
    x = _inputs(1, 3, 64, 64)
    magnitude = _magnitude()
    pruner = dp.DepthPruner(
        model, x, excluded={"fc"}, residual_groups=residual_groups,
        depth_importance=dp.AggregateDepthImportance(scorer=magnitude), width_importance=magnitude,
    )
    return Setup(pruner, lambda m: m(x))


def _resnet18_activation(residual_groups: bool) -> Setup:
    """The activation scorers at their library defaults, on a conv model."""
    models = pytest.importorskip("torchvision.models")
    torch.manual_seed(0)
    model = _perturb(models.resnet18(num_classes=10).eval())
    x = _inputs(2, 3, 64, 64)
    targets = _inputs(2, high=10)
    width = dp.WidthActivationImportance()
    pruner = dp.DepthPruner(
        model, x, excluded={"fc"}, residual_groups=residual_groups,
        depth_importance=dp.DepthActivationImportance(width_scorer=width), width_importance=width,
    )

    def forward_fn(m: nn.Module) -> None:
        F.cross_entropy(m(x.clone().requires_grad_()), targets).backward()

    return Setup(pruner, lambda m: m(x), lambda pruner: pruner.calibrate(forward_fn))


def _yolov8n(scorer: str) -> Setup:
    pytest.importorskip("ultralytics")
    from ultralytics.nn.tasks import DetectionModel
    from Yolov.runner import build_pruner

    torch.manual_seed(0)
    model = _perturb(DetectionModel("yolov8n.yaml", nc=2, verbose=False).eval())
    images = _inputs(2, 3, 64, 64)
    calibrate = None
    if scorer == "activation":
        width = dp.WidthActivationImportance()
        depth = dp.DepthActivationImportance(width_scorer=width)
        calibrate = _summed_outputs(images)
    else:
        width = _magnitude()
        depth = dp.AggregateDepthImportance(scorer=width)
    pruner = build_pruner(model, images, width_scorer=width, depth_scorer=depth)
    return Setup(pruner, lambda m: m(images), calibrate)


def _logits(model: nn.Module, ids: torch.Tensor) -> torch.Tensor:
    out = model(ids)
    return out.logits if hasattr(out, "logits") else out


def _qwen3(scorer: str, residual_groups: bool) -> Setup:
    model = _perturb(tiny_qwen3(num_hidden_layers=3))
    ids = _inputs(2, 8, high=model.config.vocab_size)
    overrides = {"residual_groups": residual_groups}
    calibrate = None
    if scorer == "activation":
        width = dp.WidthActivationImportance()
        overrides.update(width_importance=width,
                         depth_importance=dp.DepthActivationImportance(width_scorer=width))

        def forward_fn(m: nn.Module) -> None:
            m.get_submodule("model.embed_tokens").weight.requires_grad_(True)
            logits = _logits(m, ids)
            F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]),
                            ids[:, 1:].reshape(-1)).backward()

        def calibrate(pruner: dp.DepthPruner) -> None:
            pruner.calibrate(forward_fn)

    elif scorer == "angular":
        overrides.update(depth_importance=dp.DepthAngularImportance())

        def calibrate(pruner: dp.DepthPruner) -> None:
            pruner.calibrate(lambda m: _logits(m, ids))

    pruner = make_qwen3_pruner(model, ids, **overrides)
    return Setup(pruner, lambda m: _logits(m, ids), calibrate)


def _addition_chain(scorer: str) -> Setup:
    torch.manual_seed(0)
    model = _perturb(AdditionChain().eval())
    x = _inputs(4, 6)
    calibrate = None
    if scorer == "activation":
        width = dp.WidthActivationImportance()
        depth = dp.DepthActivationImportance(width_scorer=width)
        calibrate = _summed_outputs(x)
    else:
        width = _magnitude()
        depth = dp.AggregateDepthImportance(scorer=width)
    pruner = dp.DepthPruner(model, x, excluded={"stem", "tail"},
                            depth_importance=depth, width_importance=width)
    return Setup(pruner, lambda m: m(x), calibrate)


FIXTURES: dict[str, Callable[[], Setup]] = {
    "resnet18": lambda: _resnet("resnet18", residual_groups=False),
    "resnet18-additions": lambda: _resnet("resnet18", residual_groups=True),
    "resnet50": lambda: _resnet("resnet50", residual_groups=False),
    "yolov8n-additions": lambda: _yolov8n("aggregate"),
    "qwen3-aggregate": lambda: _qwen3("aggregate", residual_groups=False),
    "qwen3-aggregate-additions": lambda: _qwen3("aggregate", residual_groups=True),
    "qwen3-activation": lambda: _qwen3("activation", residual_groups=False),
    "qwen3-activation-additions": lambda: _qwen3("activation", residual_groups=True),
    "resnet18-activation": lambda: _resnet18_activation(residual_groups=False),
    "resnet18-activation-additions": lambda: _resnet18_activation(residual_groups=True),
    "yolov8n-activation": lambda: _yolov8n("activation"),
    "qwen3-angular-additions": lambda: _qwen3("angular", residual_groups=True),
    "chain-aligned-additions": lambda: _addition_chain("aggregate"),
    "chain-aligned-additions-activation": lambda: _addition_chain("activation"),
}
