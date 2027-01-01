"""Preserve Python forward calls throughout tracing and real residual pruning."""
import io
from dataclasses import dataclass

import pytest
import torch
import torch_pruning as tp
from torch import nn
from torch.nn import functional as F

import depth_pruning as dp


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.branch = nn.Linear(4, 4)

    def block(self, x):
        return x + self.branch(x)


class TwoInputs(Block):
    def forward(self, x, y):
        return self.block(x - y)


class PairInput(Block):
    def forward(self, pair):
        return self.block(pair[0] - pair[1])


class DictInput(Block):
    def forward(self, batch):
        return self.block(batch["x"] - batch["y"])


class MixedInputs(Block):
    def forward(self, x, *, mask):
        return self.block(x - mask)


@pytest.mark.parametrize("builder", [dp.GraphBuilder, dp.DynamoGraphBuilder])
@pytest.mark.parametrize("transform", [False, True])
@pytest.mark.parametrize("case", ["positional", "tuple", "dict", "mixed", "keywords"])
def test_prune_with_example_call(case, transform, builder):
    x, y = torch.randn(3, 4), torch.randn(3, 4)
    cases = {
        "positional": (TwoInputs, (x, y), {}),
        "tuple": (PairInput, ((x, y),), {}),
        "dict": (DictInput, ({"x": x, "y": y},), {}),
        "mixed": (MixedInputs, (x,), {"mask": y}),
        "keywords": (TwoInputs, (), {"y": y, "x": x}),
    }
    model_cls, args, kwargs = cases[case]
    model = model_cls().eval()
    pruner = dp.DepthPruner(model, args, example_kwargs=kwargs, graph_builder_cls=builder,
                            output_transform=(lambda z: z) if transform else None)
    assert pruner._fx_graph is not None
    torch.testing.assert_close(pruner.model(*args, **kwargs), model(*args, **kwargs))
    if case == "keywords":
        torch.testing.assert_close(pruner.model(x, y), model(x, y))
    assert pruner.model.branch in pruner.dep_graph.module2node
    group, = dp.discover_pruning_groups(pruner)
    group.prune()
    torch.testing.assert_close(pruner.model(*args, **kwargs), x - y)


def test_keyword_only_export_keeps_transform_and_dynamic_guards():
    class Model(Block):
        def forward(self, *, batch):
            result = self.block(batch["x"] - batch["y"])
            return {"logits": result, "other": result + 1}

    model = Model().eval()
    batch = {"x": torch.randn(3, 4), "y": torch.randn(3, 4)}
    batch_dim = torch.export.Dim("batch", min=2, max=8)
    shapes = {"batch": {k: {0: batch_dim} for k in batch}}
    pruner = dp.DepthPruner(model, example_kwargs={"batch": batch}, dynamic_shapes=shapes,
                            graph_builder_cls=dp.DynamoGraphBuilder,
                            output_transform=lambda out: out["logits"])
    assert pruner._fx_graph is not None
    for size in (2, 6):
        fresh = {k: torch.randn(size, 4) for k in batch}
        torch.testing.assert_close(pruner.model(batch=fresh), model(batch=fresh)["logits"])
    group, = dp.discover_pruning_groups(pruner)
    group.prune()
    torch.testing.assert_close(pruner.model(batch=fresh), fresh["x"] - fresh["y"])
    artifact = io.BytesIO()
    torch.save(pruner.model, artifact)
    artifact.seek(0)
    loaded = torch.load(artifact, weights_only=False)
    torch.testing.assert_close(loaded(batch=fresh), fresh["x"] - fresh["y"])
    with pytest.raises(RuntimeError, match="shape constraints"):
        loaded(batch={k: torch.randn(9, 4) for k in batch})


def test_automatic_fallback_passes_both_inputs():
    class NeedsExport(Block):
        def forward(self, x, y):
            if x.shape[-1] == 4:  # symbolic_trace cannot evaluate this condition
                return self.block(x - y)
            return x + y

    x, y = torch.randn(2, 4), torch.randn(2, 4)
    pruner = dp.DepthPruner(NeedsExport().eval(), {"y": y, "x": x})
    assert isinstance(pruner._graph_builder, dp.DynamoGraphBuilder)
    group, = dp.discover_pruning_groups(pruner)
    group.prune()
    torch.testing.assert_close(pruner.model(x=x, y=y), x - y)


def test_dynamic_shapes_follow_original_variadic_signature():
    class Model(Block):
        def forward(self, *features, **masks):
            return self.block(features[0] + features[1] - masks["mask"])

    x, y, m = torch.randn(3, 4), torch.randn(3, 4), torch.randn(3, 4)
    dim = {0: torch.export.Dim("batch", min=2, max=8)}
    model = Model().eval()
    pruner = dp.DepthPruner(model, (x, y), example_kwargs={"mask": m},
                            graph_builder_cls=dp.DynamoGraphBuilder, output_transform=lambda r: r,
                            dynamic_shapes={"features": (dim, dim), "masks": {"mask": dim}})
    assert pruner._fx_graph is not None
    torch.testing.assert_close(pruner.model(x[:2], y[:2], mask=m[:2]), model(x[:2], y[:2], mask=m[:2]))


def test_an_export_refuses_an_argument_that_was_none_in_the_example():
    class Gated(Block):
        def forward(self, x, gate=None, *, scale=2.0):
            x = self.block(x) * scale
            return x if gate is None else x * gate

    model, x = Gated().eval(), torch.randn(3, 4)
    pruner = dp.DepthPruner(model, x, example_kwargs={"gate": None, "scale": 2.0}, graph_builder_cls=dp.DynamoGraphBuilder)
    buffer = io.BytesIO()
    torch.save(pruner.model, buffer)
    buffer.seek(0)
    for traced in (pruner.model, torch.load(buffer, weights_only=False)):
        torch.testing.assert_close(traced(x, gate=None, scale=2.0), model(x))
        with pytest.raises(RuntimeError, match="Guard failed: gate is None"):
            traced(x, gate=torch.ones(4), scale=2.0)
        with pytest.raises(RuntimeError, match="Guard failed: scale == 2.0"):
            traced(x, gate=None, scale=3.0)


class PaddingMask(Block):
    """Masks the padding itself when the call brings no mask. An example without padding does not show it."""
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(9, 4)

    def forward(self, ids, mask=None):
        x = self.embedding(ids)
        if mask is None:
            mask = (ids != 0).unsqueeze(1)
        return self.block(F.scaled_dot_product_attention(x, x, x, attn_mask=mask))


class InnerCheck(Block):
    """Hands the argument on to a layer of its own, which looks at it."""
    class Shift(nn.Module):
        def forward(self, x, shift):
            return x if shift is None else x + shift

    def __init__(self):
        super().__init__()
        self.shift = self.Shift()

    def forward(self, x, shift=None):
        return self.block(self.shift(x, shift))


@pytest.mark.parametrize("model_cls", [PaddingMask, InnerCheck])
@pytest.mark.parametrize("kwargs", [{}, "given as None"], ids=["left out", "given as None"])
def test_forward_goes_the_way_of_an_argument_that_is_none(model_cls, kwargs):
    model = model_cls().eval()
    example, other = torch.randn(2, 4), torch.randn(2, 4)
    name = "shift"
    if model_cls is PaddingMask:
        example, name = torch.randint(1, 9, (2, 5)), "mask"
        other = example.clone()
        other[:, 3:] = 0  # padding
    kwargs = {name: None} if kwargs else {}
    pruner = dp.DepthPruner(model, example, example_kwargs=kwargs)
    assert isinstance(pruner._graph_builder, dp.DynamoGraphBuilder)
    for x in (example, other):
        torch.testing.assert_close(pruner.model(x, **kwargs), model(x))
    with pytest.raises(dp.TracingError, match=f"another way when '{name}' is None"):
        dp.DepthPruner(model, example, example_kwargs=kwargs, graph_builder_cls=dp.GraphBuilder)


class Unused(Block):
    def forward(self, x, targets=None):
        return self.block(x)


class HandedOn(Block):
    def forward(self, x, *, weight=None):
        return self.block(F.layer_norm(x, (4,), weight=weight))


class OwnTensors(Block):
    """The tensors that forward makes get a new name in every trace."""
    def forward(self, x, targets=None):
        return self.block(x + torch.arange(4.)) * torch.linspace(1, 2, 4)


@pytest.mark.parametrize("model_cls", [Unused, HandedOn, OwnTensors])
def test_an_argument_that_changes_nothing_keeps_the_symbolic_trace(model_cls):
    model, x = model_cls().eval(), torch.randn(3, 4)
    pruner = dp.DepthPruner(model, x)
    assert type(pruner._graph_builder) is dp.GraphBuilder
    torch.testing.assert_close(pruner.model(x), model(x))
    buffer = io.BytesIO()
    torch.save(pruner.model, buffer)
    buffer.seek(0)
    torch.testing.assert_close(torch.load(buffer, weights_only=False)(x), model(x))


class KeepsState(Block):
    """Fills its caches in the first call, and counts the calls."""
    def __init__(self):
        super().__init__()
        self.cache, self.tables, self.seen, self.calls = None, {}, [], 0
        self.register_buffer("offset", None, persistent=False)

    def forward(self, x, mask=None):
        self.calls += 1
        self.seen.append(x)
        if self.cache is None:
            self.cache = torch.ones_like(x[:1])
        if "table" not in self.tables:
            self.tables["table"] = torch.arange(4.)
        if self.offset is None:
            self.offset = torch.zeros_like(x[:1])
        return self.block(x * self.cache + self.tables["table"] + self.offset) * self.calls


@pytest.mark.parametrize("builder", [None, dp.GraphBuilder, dp.DynamoGraphBuilder])
def test_a_trace_leaves_nothing_on_the_model(builder):
    model, x = nn.Sequential(KeepsState(), nn.Linear(4, 4)).eval(), torch.randn(3, 4)
    pruner = dp.DepthPruner(model, x, graph_builder_cls=builder)
    assert type(pruner._graph_builder) is (builder or dp.GraphBuilder)
    inner = model[0]
    assert (inner.cache, inner.tables, inner.seen, inner.calls, inner.offset) == (None, {}, [], 0, None)
    torch.testing.assert_close(pruner.model(x), model(x))
    assert inner.calls == 1


@pytest.mark.parametrize("kind", [nn.Parameter, nn.Buffer])
def test_a_tensor_that_the_first_call_registers_is_shared_with_the_trace(kind):
    class Late(Block):
        def forward(self, x, mask=None):
            if not hasattr(self, "scale"):
                self.scale = kind(torch.randn(4))
            return self.block(x * self.scale)

    model, x = Late().eval(), torch.randn(3, 4)
    pruner = dp.DepthPruner(model, x)
    assert pruner.model.scale is model.scale
    torch.testing.assert_close(pruner.model(x), model(x))


@dataclass
class Result:
    """An output class that PyTorch does not look into."""
    value: torch.Tensor


class TypeCheck(Block):
    """Looks at a type, and gives ten thousand probabilities, which are too small for export's tolerance."""
    def __init__(self):
        super().__init__()
        self.head = nn.Linear(4, 10_000)

    def forward(self, x):
        x = self.block(x)
        if isinstance(x, torch.Tensor):
            x = torch.tanh(x)
        return self.head(x).softmax(-1)


class TypeCheckInResult(TypeCheck):
    def forward(self, x):
        return Result(super().forward(x))


class OwnNoise(Block):
    def forward(self, x):
        return self.block(x + torch.rand(4))


@pytest.mark.parametrize("model_cls", [TypeCheck, TypeCheckInResult, OwnNoise])
def test_a_trace_that_gives_another_output_does_not_count(model_cls):
    model, x = model_cls().eval(), torch.randn(3, 4)
    with pytest.raises(dp.TracingError, match="symbolic_trace: the traced graph does not reproduce the model"):
        dp.DepthPruner(model, x, graph_builder_cls=dp.GraphBuilder)
    value = (lambda out: out.value) if model_cls is TypeCheckInResult else (lambda out: out)
    pruner = dp.DepthPruner(model, x, output_transform=value)
    assert isinstance(pruner._graph_builder, dp.DynamoGraphBuilder)
    torch.manual_seed(0)
    out = pruner.model(x)
    torch.manual_seed(0)
    torch.testing.assert_close(out, value(model(x)))


def _slope(energy, x):
    return torch.autograd.grad(energy.sum(), x, create_graph=True)[0]


def _backward(energy):
    energy.sum().backward(retain_graph=True)
    return energy


@torch.fx.wrap
def _hidden_slope(energy, x):
    return _slope(energy, x)


@torch.fx.wrap
def _hidden_backward(energy):
    return _backward(energy)


class Force(Block):
    def __init__(self, hidden=False):
        super().__init__()
        self.slope = _hidden_slope if hidden else _slope

    def forward(self, x):
        return self.slope(self.block(x).pow(2), x)


@pytest.mark.parametrize("hidden", [False, True])
def test_a_forward_that_takes_gradients_keeps_the_symbolic_trace(hidden):
    """Also where one function hides the step: the graph then names that function alone."""
    model, x = Force(hidden).eval(), torch.randn(3, 4, requires_grad=True)
    pruner = dp.DepthPruner(model, x)
    assert type(pruner._graph_builder) is dp.GraphBuilder
    torch.testing.assert_close(pruner.model(x), model(x))


def test_an_export_of_a_forward_that_takes_gradients_is_refused():
    """It writes such a step as operations. Those of a layer would stay when the layer goes."""
    class Slope(Block):
        def forward(self, x):
            x = x.detach().requires_grad_()
            return self.block(_slope(x.pow(3), x))

    with pytest.raises(dp.TracingError, match="the model raised RuntimeError"):
        dp.DepthPruner(Slope().eval(), torch.randn(3, 4), graph_builder_cls=dp.DynamoGraphBuilder)


@pytest.mark.parametrize("hidden", [False, True])
@pytest.mark.parametrize("held", [None, 7.])
def test_a_forward_that_calls_backward_adds_nothing_to_the_gradients_at_hand(held, hidden):
    class Backward(Block):
        def forward(self, x):
            x = self.block(x)
            return _hidden_backward(x) if hidden else _backward(x)

    model, x = Backward().eval(), torch.randn(3, 4, requires_grad=True)
    tensors = [x, *model.parameters()]
    for tensor in tensors:
        tensor.grad = None if held is None else torch.full_like(tensor, held)
    grads = [tensor.grad for tensor in tensors]
    assert type(dp.DepthPruner(model, x)._graph_builder) is dp.GraphBuilder
    for tensor, grad in zip(tensors, grads, strict=True):
        assert tensor.grad is grad
        assert grad is None or torch.equal(grad, torch.full_like(tensor, held))


@pytest.mark.parametrize("hidden", [False, True])
def test_the_dependency_trace_adds_nothing_to_the_gradients_either(hidden):
    class WeightDecay(Block):
        def forward(self, x):
            _hidden_backward(self.branch.bias) if hidden else _backward(self.branch.bias)
            return self.block(x)

    model, x = WeightDecay().eval(), torch.randn(3, 4)
    model.branch.bias.grad = grad = torch.full((4,), 7.)
    pruner = dp.DepthPruner(model, x)
    assert pruner.dep_graph is not None
    assert model.branch.bias.grad is grad and torch.equal(grad, torch.full((4,), 7.))


def test_a_trace_that_leaves_out_the_backward_pass_of_forward_is_refused():
    """``torch.fx`` puts no stand-in for weights that ``forward`` lists, so the step runs while it traces."""
    class WeightDecay(Block):
        def forward(self, x):
            _backward(sum(weight.pow(2).sum() for weight in self.parameters()))
            return self.block(x)

    model, x = WeightDecay().eval(), torch.randn(3, 4)
    model.branch.bias.grad = grad = torch.full((4,), 7.)
    with pytest.raises(dp.TracingError, match="does not reproduce the model"):
        dp.DepthPruner(model, x, graph_builder_cls=dp.GraphBuilder)
    assert model.branch.bias.grad is grad and torch.equal(grad, torch.full((4,), 7.))


@pytest.mark.parametrize("builder", [dp.GraphBuilder, dp.DynamoGraphBuilder])
def test_no_run_of_the_example_leaves_a_trace(builder):
    """The runs for the rank of a cat, for the layers behind a detach and for the dependency graph."""
    class Busy(Block):
        def __init__(self):
            super().__init__()
            self.register_buffer("calls", torch.zeros(1))

        def forward(self, x):
            x.mul_(2)
            self.calls.add_(1)
            x = self.block(x + torch.rand_like(x))
            return torch.cat([x, x.detach()], -1)

    model, x = Busy().eval(), torch.ones(3, 4)
    state = torch.get_rng_state()
    pruner = dp.DepthPruner(model, x, graph_builder_cls=builder)
    assert pruner.dep_graph is not None
    assert torch.equal(x, torch.ones(3, 4))
    assert model.calls == 0 and all(buffer == 0 for buffer in pruner.model.buffers())
    assert torch.equal(torch.get_rng_state(), state)


def test_the_example_runs_in_evaluation_mode_while_the_model_trains():
    """A batch norm in training mode takes no batch of one."""
    model = nn.Sequential(nn.Linear(4, 8), nn.BatchNorm1d(8), nn.Linear(8, 6), nn.BatchNorm1d(6), nn.Linear(6, 2))
    pruner = dp.DepthPruner(model, torch.randn(1, 4), residual_groups=False,
                            width_importance=tp.importance.GroupMagnitudeImportance(p=2))
    pruner.model.train()
    next(group for group in dp.discover_pruning_groups(pruner) if group.label == "2").prune()
    assert pruner.model.get_submodule("0").out_features == 6
    assert all(module.training for module in pruner.model.modules())
