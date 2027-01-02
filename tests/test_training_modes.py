"""What a traced model computes in evaluation and in training mode, whichever mode it arrives in."""
from __future__ import annotations

import copy
import io

import pytest
import torch
from torch import nn
from torch.nn import functional as F

import depth_pruning as dp
from depth_pruning._types import is_training_only
from tests.helpers.models import DropPath
from tests.helpers.pruners import BUILDERS, additions

ARRIVES = pytest.mark.parametrize("training", [True, False], ids=["arrives-training", "arrives-eval"])
X = torch.randn(4, 3, 6, 6, generator=torch.Generator().manual_seed(0))


class Noise(nn.Module):
    """A layer that adds noise in training. A call can say how much."""

    def forward(self, x, scale=1.0):
        return x + scale * torch.randn_like(x) if self.training else x


class Block(nn.Module):
    """A convolution with a dropout layer and a dropout call."""

    def __init__(self):
        super().__init__()
        self.conv, self.dropout = nn.Conv2d(8, 8, 1), nn.Dropout(0.2)

    def forward(self, x):
        return F.dropout(self.dropout(self.conv(x)), 0.5, self.training)


class Weightless(nn.Module):
    """A residual step without weights. An export writes the size of its input down in the view."""

    def __init__(self):
        super().__init__()
        self.drop, self.drop_path = nn.Dropout(0.5), DropPath()

    def forward(self, x):
        return x + self.drop_path(self.drop(x).flatten(2).view(x.shape))


class Net(nn.Module):
    """Two convolutions with *between*, which reads the mode, in the middle."""

    def __init__(self, between):
        super().__init__()
        self.stem, self.block, self.head = nn.Conv2d(3, 8, 3), Block(), nn.Conv2d(8, 4, 1)
        self.norm, self.drop, self.drop_path = nn.BatchNorm2d(8), nn.Dropout(0.5), DropPath()
        self.noise, self.weightless = Noise(), Weightless()
        self.between = between

    def forward(self, x):
        return self.between(self, self.stem(x))


def written_in_place(m, h):
    y = h.abs()
    F.dropout(y, 0.5, m.training, inplace=True)
    return m.head(y)


FOLLOWS = {
    "batch norm": lambda m, h: m.head(m.norm(h)),
    "dropout": lambda m, h: m.head(m.drop(h)),
    "stochastic depth": lambda m, h: m.head(h + m.drop_path(h)),
    "one layer called twice": lambda m, h: m.head(m.drop_path(h) + m.drop_path(-h)),
    "F.dropout": lambda m, h: m.head(F.dropout(h, 0.5, m.training)),
    "F.dropout by keyword": lambda m, h: m.head(F.dropout(input=h, training=m.training)),
    "F.dropout in place": written_in_place,
    "F.dropout1d": lambda m, h: m.head(F.dropout1d(h.flatten(2), 0.5, m.training).view_as(h)),
    "F.dropout2d twice": lambda m, h: m.head(F.dropout2d(F.dropout2d(h, 0.5, m.training), 0.2, m.training)),
    "F.dropout3d": lambda m, h: m.head(F.dropout3d(h.unsqueeze(2), 0.5, m.training).squeeze(2)),
    "F.alpha_dropout": lambda m, h: m.head(F.alpha_dropout(h, 0.5, m.training)),
    "F.feature_alpha_dropout": lambda m, h: m.head(F.feature_alpha_dropout(h, 0.5, m.training)),
    "torch.dropout": lambda m, h: m.head(torch.dropout(h, 0.5, m.training)),
    "dropout beside its input": lambda m, h: m.head(h + m.drop(h)),
    "F.dropout beside its input": lambda m, h: m.head(h + F.dropout(h, 0.5, m.training)),
    "F.dropout2d beside its input": lambda m, h: m.head(h + F.dropout2d(input=h, training=m.training)),
    "F.dropout in another memory layout": lambda m, h: (
        m.head(F.dropout(h.mT, 0.5, m.training).contiguous().view(h.shape[0], 8, -1, 1))),
    "one block called twice": lambda m, h: m.head(m.block(m.block(h))),
    "one block called on two sizes": lambda m, h: (
        m.head(m.weightless(h)).mean((2, 3)) + m.head(m.weightless(h[..., :2])).mean((2, 3))),
}
"""What follows ``train()`` and ``eval()`` in the traced graph as in the model."""
EVALUATION_ONLY = {
    "batch norm call": lambda m, h: m.head(
        F.batch_norm(h, m.norm.running_mean, m.norm.running_var, training=m.training)),
    "extra output": lambda m, h: (m.head(h), h.mean()) if m.training else m.head(h),
}
"""What the graph has as in evaluation mode, whichever mode it is in."""


def traced(model, builder, x=X, **options):
    return dp.DepthPruner(model, x, graph_builder_cls=builder, **options)


@BUILDERS
@ARRIVES
@pytest.mark.parametrize("between", [*FOLLOWS, *EVALUATION_ONLY])
def test_evaluation_mode_computes_what_the_original_does(builder, training, between):
    torch.manual_seed(0)
    model = Net({**FOLLOWS, **EVALUATION_ONLY}[between])
    expected = copy.deepcopy(model).eval()(X)
    graph = traced(model.train(training), builder).model
    for _ in range(2):
        torch.testing.assert_close(graph.train().eval()(X), expected)


def seeded(network, x=X):
    """The output from one state of the random number generator."""
    torch.manual_seed(1)
    return network(x)


@BUILDERS
@ARRIVES
@pytest.mark.parametrize("between", FOLLOWS)
def test_training_mode_computes_what_the_original_does(builder, training, between):
    torch.manual_seed(0)
    model = Net(FOLLOWS[between])
    reference = copy.deepcopy(model)
    graph = traced(model.train(training), builder).model
    out = seeded(graph.train())
    torch.testing.assert_close(out, seeded(reference.train()))
    assert not torch.allclose(out, graph.eval()(X))


@BUILDERS
@ARRIVES
def test_a_dropout_call_that_ignores_the_mode_stays(builder, training):
    """It is on in both modes, as Monte Carlo dropout is, or its rate is zero."""
    model = Net(lambda m, h: m.head(F.dropout(F.dropout(h, 0.5, True), 0.0, m.training)))
    reference = copy.deepcopy(model)
    graph = traced(model.train(training), builder).model
    for mode in (False, True):
        torch.testing.assert_close(seeded(graph.train(mode)), seeded(reference.train(mode)))
    assert not torch.allclose(graph.eval()(X), graph(X))
    assert not any(isinstance(m, nn.Dropout) for m in graph.modules())


@pytest.mark.parametrize("builder, kept", [
    (dp.GraphBuilder, lambda m, h: m.head(m.noise(m.noise(h, 0.1)))),
    (dp.DynamoGraphBuilder, lambda m, h: m.head(m.noise(h))),
], ids=["fx", "dynamo"])
def test_an_export_keeps_a_layer_only_where_it_reads_its_input_alone(builder, kept):
    """A call in an exported graph passes only tensors, so a layer cannot be told how much noise to add."""
    model = Net(lambda m, h: m.head(m.noise(m.noise(h, 0.1))))
    reference = Net(kept)
    reference.load_state_dict(model.state_dict())
    graph = traced(model, builder).model
    for mode in (False, True):
        torch.testing.assert_close(seeded(graph.train(mode)), seeded(reference.train(mode)))
    assert not any("clone" in str(node.target) for node in graph.graph.nodes)


@BUILDERS
def test_tracing_leaves_the_modes_and_the_buffers_of_the_model(builder):
    """The traced graph shares the layers it calls, and ``pruner.model`` starts in evaluation mode."""
    model = Net(FOLLOWS["batch norm"]).train()
    model.drop_path.eval()
    modes, state = {m: m.training for m in model.modules()}, copy.deepcopy(model.state_dict())
    called = set(traced(model, builder).model.modules())
    assert model.norm in called and not any(m.training for m in called)
    rest = modes.keys() - called
    assert {m: m.training for m in rest} == {m: modes[m] for m in rest} and {True, False} == {modes[m] for m in rest}
    torch.testing.assert_close(model.state_dict(), state, rtol=0, atol=0)


@BUILDERS
def test_tracing_leaves_the_random_numbers_alone(builder):
    """A symbolic trace runs the example once, to see which operands a sum or product broadcasts."""
    model = Net(lambda m, h: m.head(h * torch.rand_like(h)))
    before = torch.get_rng_state()
    traced(model, builder)
    assert torch.equal(torch.get_rng_state(), before)


@BUILDERS
def test_tracing_leaves_the_example_alone(builder):
    """A symbolic trace runs the example once, and an export is compared with the model on it."""
    class Centered(Net):
        def forward(self, x):
            return super().forward(x.sub_(1))

    x = X.clone()
    traced(Centered(lambda m, h: m.head(h * h.mean((2, 3), keepdim=True))), builder, x)
    assert torch.equal(x, X)


def test_a_failed_trace_gives_the_modes_back():
    model = Net(lambda m, h: m.head(h) if h.sum() > 0 else h).train()
    with pytest.raises(dp.TracingError):
        dp.DepthPruner(model, X)
    assert all(m.training for m in model.modules())


@pytest.fixture
def efficientnet():
    """EfficientNet-B0 as torchvision returns it, in training mode, and its input."""
    models = pytest.importorskip("torchvision.models")
    torch.manual_seed(0)
    model, x = models.efficientnet_b0(num_classes=10), torch.randn(4, 3, 32, 32)
    # Batch statistics of x. Without them, the untrained network returns numbers around 1e-14.
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.momentum = 1.0
    model(x)
    return model, x


def test_an_efficientnet_as_torchvision_returns_it_gives_one_output_in_evaluation_mode(efficientnet):
    model, x = efficientnet
    expected = copy.deepcopy(model).eval()(x)
    graph = dp.DepthPruner(model, x).model.eval()
    for _ in range(2):
        torch.testing.assert_close(graph(x), expected)


class Clamp(nn.Module):
    """Reads the mode and works in both, on its input itself."""

    def forward(self, x):
        return x.clamp_(min=0 if self.training else -0.5)


class Scores(nn.Module):
    """Attention scores with dropout."""

    def forward(self, x):
        return F.dropout(x.softmax(-1), 0.5, self.training)


class Scaled(DropPath):
    """Stochastic depth with a parameter."""

    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(()))


@pytest.mark.parametrize("layer, expected", [
    *((layer, True) for layer in (DropPath(), Noise(), nn.Dropout())),
    *((layer, False) for layer in (Clamp(), Scores(), Scaled(), nn.Sequential(DropPath()), nn.Identity(),
                                   nn.RReLU(inplace=True), nn.BatchNorm1d(1))),
], ids=lambda value: type(value).__name__ if isinstance(value, nn.Module) else "")
def test_a_layer_is_training_only_by_what_it_does(layer, expected):
    assert is_training_only(layer.train()) is expected and layer.training
    assert is_training_only(layer.eval()) is expected and not layer.training


def test_the_training_only_layers_of_torchvision():
    ops = pytest.importorskip("torchvision.ops")
    layers = ops.StochasticDepth(0.2, "row"), ops.DropBlock2d(0.1, 3), ops.DropBlock3d(0.1, 3)
    assert all(map(is_training_only, layers))


class Residual(nn.Module):
    """``h + last(f2(f1(h)))`` between two layers. *without* leaves the branch out."""

    def __init__(self, last, without=False):
        super().__init__()
        self.stem, self.f1, self.f2, self.head = (nn.Conv2d(n, 8, 1) for n in (3, 8, 8, 8))
        self.drop, self.drop_path = nn.Dropout(0.5), DropPath()
        self.last, self.without = last, without

    def forward(self, x):
        h = self.stem(x)
        return self.head(h if self.without else h + self.last(self, self.f2(self.f1(h))))


BRANCH_ENDS = pytest.mark.parametrize("last", [
    lambda m, y: m.drop_path(y), lambda m, y: m.drop(y), lambda m, y: F.dropout(y, 0.5, m.training),
], ids=["stochastic depth", "dropout", "F.dropout"])


def without_the_branch(model):
    """*model* with the block replaced by its input."""
    reference = Residual(model.last, without=True)
    reference.load_state_dict(model.state_dict())
    return reference


@BUILDERS
@BRANCH_ENDS
def test_a_branch_that_ends_in_dropout_is_one_group(builder, last):
    model = Residual(last)
    reference = without_the_branch(model)
    pruner = traced(model, builder, excluded={"stem", "head"})
    [branch] = additions(pruner)
    branch.prune()
    for mode in (False, True):
        torch.testing.assert_close(seeded(pruner.model.train(mode)), reference(X))


@BUILDERS
@BRANCH_ENDS
@pytest.mark.parametrize("order", [("f1", "f2"), ("f2", "f1")], ids="-".join)
def test_a_branch_emptied_layer_by_layer_leaves_its_input(builder, last, order):
    """The dropout goes with the last layer of the branch, so the addition does not read the input twice."""
    model = Residual(last)
    reference = without_the_branch(model)
    pruner = traced(model, builder, excluded={"stem", "head"}, residual_groups=False)
    for name in order:
        [group] = [g for g in dp.discover_pruning_groups(pruner) if g.label == name]
        group.prune()
    for mode in (False, True):
        torch.testing.assert_close(seeded(pruner.model.train(mode)), reference(X))


def test_the_default_tracer_offers_the_residual_blocks_of_an_efficientnet(efficientnet):
    model, x = efficientnet
    reference = copy.deepcopy(model)
    blocks = [name for name, module in model.named_modules() if getattr(module, "use_res_connect", False)]
    pruner = dp.DepthPruner(model, x)
    branches = {g.label: g for g in additions(pruner)}
    assert len(branches) == len(blocks) == 9
    branches[f"addition[{blocks[0]}.block.3.0]"].prune()
    reference.set_submodule(blocks[0], nn.Identity())
    for mode in (False, True):
        torch.testing.assert_close(seeded(pruner.model.train(mode), x), seeded(reference.train(mode), x))


def test_a_saved_model_needs_only_the_classes_of_its_layers():
    """Not this library: a graph module names its tracer's class, and dropout calls become layers of PyTorch."""
    graph = traced(Net(lambda m, h: m.head(m.drop_path(m.block(h)))), dp.GraphBuilder).model
    torch.save(graph, saved := io.BytesIO())
    assert b"depth_pruning" not in saved.getvalue()
    saved.seek(0)
    loaded = torch.load(saved, weights_only=False)
    for mode in (False, True):
        torch.testing.assert_close(seeded(loaded.train(mode)), seeded(graph.train(mode)))
