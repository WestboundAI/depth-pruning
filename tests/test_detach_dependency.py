"""A layer that reads a tensor through ``detach`` stays coupled to that tensor, and is measured.

A detached tensor has no autograd history, so Torch-Pruning's trace ended
at it: the modules behind a detach missed every cascade that narrows the
tensor, and the pruned model failed at their input. No gradient reaches a
detached input either, so calibration left its channel scores unmeasured.
A detached tensor that no layer reads couples nothing.
"""
from __future__ import annotations

import math
import re

import pytest
import torch
import torch_pruning as tp
from torch import nn
from torch.nn import functional as F

import depth_pruning as dp
from depth_pruning.graph import graph_builder
from depth_pruning.graph.detach import find_layer_reads
from depth_pruning.pruning.calibration.hooks import HookSession
from depth_pruning.pruning.calibration.planning import ActivationSite
from tests.helpers.pruners import BUILDERS


class DetachedHead(nn.Module):
    """One conv feeds a head directly and a second head through a detach."""

    def __init__(self, form: str = "method", width: int = 8):
        super().__init__()
        self.form = form
        self.stem = nn.Conv2d(3, 8, 3, padding=1)
        self.body = nn.Conv2d(8, width, 3, padding=1)
        self.live = nn.Conv2d(width, 4, 1)
        self.aux = nn.Conv2d(width, 4, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.body(self.stem(x))
        detached = {"method": h.detach, "function": lambda: torch.detach(h), "keyword": lambda: torch.detach(input=h)}[self.form]()
        return self.live(h), self.aux(detached)


def _members(pruner: dp.DepthPruner, module: nn.Module, idxs: list[int]) -> set[str]:
    group = pruner.dep_graph.get_pruning_group(module, tp.prune_conv_out_channels, idxs)
    return {pruner.module_to_name[dep.target.module] for dep, _ in group
            if dep.target.module in pruner.module_to_name}


@BUILDERS
@pytest.mark.parametrize("form", ["method", "function", "keyword"])
def test_a_cascade_reaches_the_consumer_behind_a_detach(builder, form):
    torch.manual_seed(0)
    x = torch.randn(2, 3, 8, 8)
    pruner = dp.DepthPruner(DetachedHead(form).eval(), x, graph_builder_cls=builder)
    model = pruner.model
    before = [out.clone() for out in model(x)]
    body = model.get_submodule("body")

    assert {"body", "live", "aux"} <= _members(pruner, body, [0, 1])

    # Only the trace reads a copy of the tensor; the model still detaches.
    live, aux = model(x)
    assert torch.equal(live, before[0]) and torch.equal(aux, before[1])
    assert torch.autograd.grad(aux.sum(), body.weight, allow_unused=True)[0] is None
    assert torch.autograd.grad(live.sum(), body.weight, allow_unused=True)[0] is not None

    pruner.dep_graph.get_pruning_group(body, tp.prune_conv_out_channels, [0, 1]).prune()
    live, aux = model(x)
    assert model.get_submodule("aux").in_channels == model.get_submodule("live").in_channels == 6
    assert live.shape == aux.shape == (2, 4, 8, 8)


class SideUse(nn.Module):
    """``stem -> narrow -> head`` with a second use of the stem's 16 features, read through a detach."""

    def __init__(self, use, out: int = 16):
        super().__init__()
        self.use = use
        self.stem = nn.Conv2d(3, 16, 3, padding=1)
        self.narrow = nn.Conv2d(16, 8, 3, padding=1)
        self.head = nn.Conv2d(8, out, 3, padding=1)
        self.aux = nn.Conv2d(16, 4, 1)
        self.fc = nn.Linear(16, 4)
        self.fuse = nn.Conv2d(32, 4, 1)
        self.norm = nn.BatchNorm2d(16, affine=False)
        self.scale, self.spatial = nn.Parameter(torch.ones(1)), nn.Parameter(torch.ones(1, 1, 8, 8))
        self.slope, self.positions = nn.PReLU(), nn.Linear(64, 4)
        self.offset = nn.Parameter(torch.zeros(1, 16, 1, 1))
        self.left, self.right = nn.Conv2d(8, 4, 1), nn.Conv2d(8, 4, 1)

    def forward(self, x: torch.Tensor):
        f = torch.relu(self.stem(x))
        return self.use(self, torch.relu(self.head(torch.relu(self.narrow(f)))), f)


NOT_READ_BY_A_LAYER = {
    "returned": (lambda m, y, f: (y, f.detach()), 16),
    "returned in part": (lambda m, y, f: (y, f.detach()[:, :, :4]), 16),
    "returned as a chunk": (lambda m, y, f: (y, f.detach().chunk(2, dim=2)[0]), 16),
    "a constant": (lambda m, y, f: (y + f.detach().requires_grad_(False).mean(), y), 4),
    "a gate over the channels": (lambda m, y, f: (y * torch.sigmoid(f.detach().mean(1, keepdim=True)), y), 16),
    "a gate before a layer": (lambda m, y, f: (m.aux(y * torch.sigmoid(f.detach().mean(1, keepdim=True))), y), 16),
    "a learned scale": (lambda m, y, f: (y, f.detach() * m.scale), 16),
    "a learned mask over the positions": (lambda m, y, f: (y, (f.detach() * m.spatial).mean()), 16),
    "an activation with one weight": (lambda m, y, f: (y, m.slope(f.detach())), 16),
    "a layer over the positions": (lambda m, y, f: (y, m.positions(f.detach().flatten(2))), 16),
    "a layer over as many rows as channels": (lambda m, y, f: (y, m.fc(f.detach().repeat(1, 1, 2, 1).mean((1, 3)))), 16),
}


@BUILDERS
@pytest.mark.parametrize("use", NOT_READ_BY_A_LAYER)
def test_a_detached_tensor_that_no_layer_reads_couples_nothing(builder, use):
    """``narrow`` goes, so the stem loses 8 channels; the output of the head keeps its width."""
    side_use, out = NOT_READ_BY_A_LAYER[use]
    x = torch.randn(2, 3, 8, 8)
    for activation in (False, True):
        torch.manual_seed(0)
        width = dp.WidthActivationImportance() if activation else None
        depth = dp.DepthActivationImportance(width_scorer=width) if activation else None
        pruner = dp.DepthPruner(SideUse(side_use, out).eval(), x, graph_builder_cls=builder,
                                depth_importance=depth, width_importance=width)
        model = pruner.model
        loss = lambda m: m(x.clone().requires_grad_())[0].square().sum().backward()  # noqa: E731
        pruner.calibrate(loss) if activation else loss(model)

        assert find_layer_reads(model, pruner._graph_builder.example_call) == {}
        assert _members(pruner, model.get_submodule("stem"), [0, 1]) == {"stem", "narrow"}

        shape = model(x)[0].shape
        narrow = [group for group in dp.discover_pruning_groups(pruner) if group.label == "narrow"]
        [ranked] = dp.score_pruning_groups(narrow, pruner.depth_importance)  # the loss may not reach the other layers
        assert math.isfinite(ranked.importance), ranked.group.unsupported_reason
        pruner.step(groups=[ranked])
        assert model.get_submodule("stem").out_channels == 8
        assert model(x)[0].shape == shape


@BUILDERS
@pytest.mark.parametrize("lost, right", [([*range(4), *range(8, 12)], True), (range(8), False)],
                         ids=["4 of each half", "the first half"])
def test_a_half_of_a_detached_tensor_keeps_its_channels_or_the_group_stays(lost, right, builder):
    """The model returns the first 8 of the stem's 16 channels, and the stem loses 8 when ``narrow`` goes."""
    def width(group):
        return torch.tensor([1.0 if place in lost else 10.0 for place in range(len(group[0].idxs))])

    torch.manual_seed(0)
    x = torch.randn(2, 3, 8, 8)
    depth = dp.AggregateDepthImportance(tp.importance.GroupMagnitudeImportance(p=2))
    pruner = dp.DepthPruner(SideUse(lambda m, y, f: (y, f.detach().chunk(2, dim=1)[0])).eval(), x,
                            graph_builder_cls=builder, depth_importance=depth, width_importance=width)
    before = pruner.model(x)[1]
    [narrow] = [scored for scored in pruner.get_pruning_groups() if scored.group.label == "narrow"]
    if right:
        narrow.group.prune()
        torch.testing.assert_close(pruner.model(x)[1], before[:, 4:])
    else:
        assert re.search(r"the call chunk\w* would give other channels", narrow.group.unsupported_reason)


READ_BY_A_LAYER = {
    "after an activation": lambda m, y, f: (y, m.aux(torch.sigmoid(f.detach()))),
    "after pooling and a flatten": lambda m, y, f: (y, m.fc(F.adaptive_avg_pool2d(f.detach(), 1).flatten(1))),
    "after a mean over the positions": lambda m, y, f: (y, m.fc(f.detach().mean((2, 3)))),
    "after a softmax over the channels": lambda m, y, f: (y, m.aux(torch.softmax(f.detach(), dim=1))),
    "after padding": lambda m, y, f: (y, m.aux(F.pad(f.detach(), (1, 1, 1, 1)))),
    "after resizing": lambda m, y, f: (y, m.aux(F.interpolate(f.detach(), scale_factor=2))),
    "after a conversion": lambda m, y, f: (y, m.aux(f.detach().to(torch.float32))),
    "after requires_grad_(False)": lambda m, y, f: (y, m.aux(torch.relu(f.detach()).requires_grad_(False))),
    "after a maximum over each axis": lambda m, y, f: (y, m.fc(f.detach().amax(3).amax(2))),
    "after a mean of the flattened positions": lambda m, y, f: (y, m.fc(f.detach().flatten(2).mean(2))),
    "of the first image only": lambda m, y, f: (y, m.aux(f.detach()[0:1])),
    "in a concatenation": lambda m, y, f: (y, m.fuse(torch.cat([y, f.detach()], dim=1))),
    "in a sum": lambda m, y, f: (y, m.aux(y + f.detach())),
    "in a product": lambda m, y, f: (y, m.aux(y * f.detach())),
    "in a gate per channel": lambda m, y, f: (y, m.aux(y * f.detach().mean((2, 3), keepdim=True))),
    "by a norm without weights": lambda m, y, f: (y, m.norm(f.detach())),
    "through two detaches": lambda m, y, f: (y, m.aux(torch.relu(f.detach()).detach())),
    "behind a norm": lambda m, y, f: (y, m.aux(m.norm(f).detach())),
    "behind a learned offset": lambda m, y, f: (y, m.aux((f + m.offset).detach())),
}


@BUILDERS
@pytest.mark.parametrize("use", READ_BY_A_LAYER)
def test_a_layer_reads_a_detached_tensor_through_operations_that_keep_its_channels(builder, use):
    torch.manual_seed(0)
    x = torch.randn(2, 3, 8, 8)
    pruner = dp.DepthPruner(SideUse(READ_BY_A_LAYER[use]).eval(), x, graph_builder_cls=builder)
    model = pruner.model
    code, before = model.code, model(x)
    stem = model.get_submodule("stem")

    reader = next(name for name in ("aux", "fuse", "fc", "norm") if name in pruner.name_to_module)
    assert reader in _members(pruner, stem, [0, 1])
    assert model.code == code and all(torch.equal(a, b) for a, b in zip(model(x), before))

    pruner.dep_graph.get_pruning_group(stem, tp.prune_conv_out_channels, [0, 1]).prune()
    assert stem.out_channels == 14
    assert len(model(x)) == 2


@BUILDERS
@pytest.mark.parametrize("cut", [lambda d: d.chunk(2, dim=1), lambda d: d.split([8, 8], dim=1)], ids=["chunk", "split"])
def test_the_halves_of_a_detached_tensor_follow_it(builder, cut):
    torch.manual_seed(0)
    x = torch.randn(2, 3, 8, 8)

    def use(m, y, f):
        left, right = cut(f.detach())
        return y, m.left(left), m.right(right)

    pruner = dp.DepthPruner(SideUse(use).eval(), x, graph_builder_cls=builder)
    model = pruner.model
    stem, left, right = (model.get_submodule(name) for name in ("stem", "left", "right"))
    assert {"left", "right"} <= _members(pruner, stem, [0, 8])

    pruner.dep_graph.get_pruning_group(stem, tp.prune_conv_out_channels, [0, 8]).prune()
    assert (stem.out_channels, left.in_channels, right.in_channels) == (14, 7, 7)


@BUILDERS
def test_a_detached_mask_that_broadcasts_is_not_coupled_to_the_channels_it_gates(builder):
    """The product repeats the 1-channel mask, so the 16 channels that ``aux`` reads are the head's alone."""
    class Masked(SideUse):
        def __init__(self):
            super().__init__(lambda m, y, f: (m.aux(y * m.mask(f).detach()), m.mask(f)))
            self.mask = nn.Conv2d(16, 1, 1)

    torch.manual_seed(0)
    pruner = dp.DepthPruner(Masked().eval(), torch.randn(2, 3, 8, 8), graph_builder_cls=builder)

    assert find_layer_reads(pruner.model, pruner._graph_builder.example_call) == {}
    assert _members(pruner, pruner.model.get_submodule("head"), [0, 1]) == {"head", "aux"}


@BUILDERS
def test_only_the_layer_reads_an_attached_copy(builder):
    """One detached tensor feeds a layer and a gate over its channels: the gate still couples nothing."""
    torch.manual_seed(0)
    x = torch.randn(2, 3, 8, 8)

    def use(m, y, f):
        d = f.detach()
        return y * torch.sigmoid(d.mean(1, keepdim=True)), m.aux(d)

    pruner = dp.DepthPruner(SideUse(use).eval(), x, graph_builder_cls=builder)
    stem = pruner.model.get_submodule("stem")

    members = _members(pruner, stem, [0, 1])
    assert "aux" in members and "head" not in members

    pruner.dep_graph.get_pruning_group(stem, tp.prune_conv_out_channels, [0, 1]).prune()
    assert [tuple(out.shape) for out in pruner.model(x)] == [(2, 16, 8, 8), (2, 4, 8, 8)]


@BUILDERS
def test_the_layers_behind_a_detach_are_looked_for_once_per_graph(builder, monkeypatch):
    """A rollback drops the dependency graph, but what the search found holds for the restored graph."""
    searches = []
    search = graph_builder.find_layer_reads
    monkeypatch.setattr(graph_builder, "find_layer_reads", lambda *args: searches.append(args) or search(*args))
    torch.manual_seed(0)
    x = torch.randn(2, 3, 8, 8)
    pruner = dp.DepthPruner(DetachedHead(width=16).eval(), x, excluded={"stem", "live", "aux"},
                            graph_builder_cls=builder)
    sum(out.square().sum() for out in pruner.model(x)).backward()

    for _ in range(2):
        (item,) = pruner.get_pruning_groups()
        assert item.group.trial(lambda model: model.get_submodule("aux").in_channels) == 8
        assert {"live", "aux"} <= _members(pruner, pruner.model.get_submodule("body"), [0])
    assert len(searches) == 1

    pruner.step()
    assert {"live", "aux"} <= _members(pruner, pruner.model.get_submodule("stem"), [0])
    assert len(searches) == 2


def test_an_end_to_end_detection_head_follows_its_detached_features():
    pytest.importorskip("ultralytics")
    from ultralytics.nn.tasks import DetectionModel
    from Yolov.runner import build_pruner

    torch.manual_seed(0)
    model = DetectionModel("yolo26n.yaml", nc=2, verbose=False).eval()
    images = torch.rand(2, 3, 64, 64)
    magnitude = tp.importance.GroupMagnitudeImportance(p=2, group_reduction="sum", normalizer=None)
    pruner = build_pruner(model, images, width_scorer=magnitude,
                          depth_scorer=dp.AggregateDepthImportance(scorer=magnitude))
    head = f"model.{len(model.model) - 1}"
    feeder = pruner.model.get_submodule("model.16.cv2.conv")

    members = _members(pruner, feeder, [0])

    assert any(name.startswith(f"{head}.cv2.0.") for name in members)
    assert any(name.startswith(f"{head}.one2one_cv2.0.") for name in members)
    assert any(name.startswith(f"{head}.one2one_cv3.0.") for name in members)


@BUILDERS
def test_activation_width_measures_a_detached_input(builder):
    """Removing ``body`` narrows both heads from 16 to 8 inputs, so each head's input must be measured."""
    torch.manual_seed(0)
    x = torch.randn(2, 3, 8, 8)
    width = dp.WidthActivationImportance()
    pruner = dp.DepthPruner(
        DetachedHead(width=16).eval(), x, excluded={"stem", "live", "aux"}, graph_builder_cls=builder,
        depth_importance=dp.DepthActivationImportance(width_scorer=width), width_importance=width,
    )
    model = pruner.model

    def forward_fn(m: nn.Module) -> None:
        live, aux = m(x.clone().requires_grad_())
        (live.square().sum() + aux.square().sum()).backward()

    pruner.calibrate(forward_fn)

    # The detached head's own |x * dL/dx|: the gradient stops at its input, as it does in the model.
    aux = model.get_submodule("aux")
    h = model.get_submodule("body")(model.get_submodule("stem")(x)).detach().requires_grad_()
    aux(h).square().sum().backward()
    torch.testing.assert_close(width.scores_in[id(aux)], (h * h.grad).abs().sum((0, 2, 3)).detach())

    (ranked,) = pruner.get_pruning_groups()
    assert ranked.group.label == "body" and math.isfinite(ranked.importance)
    pruner.step(groups=[ranked])
    live, aux_out = model(x)
    assert aux.in_channels == model.get_submodule("live").in_channels == 8
    assert live.shape == aux_out.shape == (2, 4, 8, 8)


def _observed_input(module: nn.Module, value: torch.Tensor) -> torch.Tensor:
    seen = []
    with HookSession() as session:
        session.install({ActivationSite(module, "input"): [seen.append]})
        module(value)
    (edge,) = seen
    return edge


def test_an_input_probe_makes_only_a_gradient_free_float_input_differentiable():
    conv, x = nn.Conv2d(3, 4, 1), torch.randn(1, 3, 2, 2)

    edge = _observed_input(conv, x)
    assert edge.requires_grad and edge.is_leaf and not x.requires_grad

    tracked = _observed_input(conv, x.clone().requires_grad_() * 2)
    assert tracked.requires_grad and not tracked.is_leaf

    with torch.no_grad():
        assert not _observed_input(conv, x).requires_grad

    ids = _observed_input(nn.Embedding(5, 4), torch.tensor([[0, 3]]))
    assert ids.dtype == torch.int64 and not ids.requires_grad
