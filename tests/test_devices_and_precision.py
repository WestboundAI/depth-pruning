"""A traced model moves with ``.to(device)`` and runs under ``torch.autocast``, like the model it came from.

Where there is no GPU, the meta device stands for one. It has shapes but no
numbers. It refuses most tensors that a graph leaves on the CPU, and the
tests look for the rest in the graph (:func:`devices_named`).
"""
from __future__ import annotations

import copy
import io

import pytest
import torch
from torch import nn
from torch.fx import GraphModule
from torch.fx.node import map_aggregate
from torch.testing import assert_close

import depth_pruning as dp
from tests.helpers.pruners import BUILDERS
from tests.helpers.qwen import tiny_language_model

GPU = torch.accelerator.current_accelerator() if torch.accelerator.is_available() else None
needs_gpu = pytest.mark.skipif(GPU is None, reason="needs a GPU")
ELSEWHERE = pytest.mark.parametrize("where", [torch.device("meta"), pytest.param(GPU, marks=needs_gpu)],
                                    ids=["meta", "gpu"])
FAMILIES = pytest.mark.parametrize("family", ["Llama", "Qwen2", "Qwen3", "Qwen3_5"])

X, Y = (torch.randn(4, 6, generator=torch.Generator().manual_seed(seed)) for seed in (0, 1))
"""The example of every trace, and another input."""


class Net(nn.Module):
    """A layer, a residual branch that *step* computes, and a head."""

    def __init__(self, step):
        super().__init__()
        torch.manual_seed(0)
        self.stem, self.f, self.g, self.head = nn.Linear(6, 8), nn.Linear(8, 8), nn.Linear(8, 8), nn.Linear(8, 3)
        self.register_buffer("table", torch.arange(8.0))
        self.step = step

    def forward(self, x):
        h = self.stem(x)
        return self.head(h + self.step(self, h))


def traced(model, x=X, builder=dp.DynamoGraphBuilder, **options) -> GraphModule:
    """The graph of a copy of *model*, so that a move leaves *model* where it is."""
    return dp.DepthPruner(copy.deepcopy(model).eval(), x, graph_builder_cls=builder, **options).model


def traced_language_model(model, ids) -> GraphModule:
    return traced(model, ids, output_transform=lambda out: out.logits, excluded={"lm_head", "embed_tokens"})


def saved_and_loaded(net, **options) -> nn.Module:
    buffer = io.BytesIO()
    torch.save(net, buffer)
    buffer.seek(0)
    return torch.load(buffer, weights_only=False, **options)


def autocast(where=torch.device("cpu")):
    return torch.autocast(where.type, torch.bfloat16)


def gradients(net, where=torch.device("cpu")) -> dict[str, torch.Tensor]:
    """The gradient of every weight that gets one from the sum of squares of the outputs."""
    net.zero_grad()
    net(Y.to(where)).square().sum().backward()
    return {name: weight.grad.clone() for name, weight in net.named_parameters() if weight.grad is not None}


def devices_named(net: nn.Module) -> set[torch.device]:
    """Every device that a call of *net* names, also in its branches."""
    found: set[torch.device] = set()
    for graph in (module.graph for module in net.modules() if isinstance(module, GraphModule)):
        for node in graph.nodes:
            map_aggregate((node.args, node.kwargs),
                          lambda value: found.add(value) if isinstance(value, torch.device) else None)
    return found


# Another device -------------------------------------------------------------

NAMES_A_DEVICE = {
    "the input's": lambda m, h: m.f(h) + torch.arange(8, device=h.device),
    "a buffer's": lambda m, h: m.f(h) * torch.ones(8, device=m.table.device),
    "a weight's": lambda m, h: m.f(h) @ torch.eye(8, device=m.f.weight.device),
    "data moved to a buffer": lambda m, h: m.f(h.to(m.table.device)),
    "a table made first and moved then": lambda m, h: m.f(h) * torch.full((8,), 0.5).to(h.device),
}


@ELSEWHERE
@BUILDERS
@pytest.mark.parametrize("step", NAMES_A_DEVICE)
def test_a_traced_model_moves_although_its_calls_name_a_device(step, builder, where):
    model = Net(NAMES_A_DEVICE[step])
    net = traced(model, builder=builder)
    here = net(Y)
    assert_close(here, model(Y))
    assert not devices_named(net)
    there = net.to(where)(Y.to(where))
    assert there.device.type == where.type and there.shape == here.shape
    if where.type != "meta":
        assert_close(there.cpu(), here, rtol=0, atol=1e-5)
        assert torch.equal(net.to("cpu")(Y), here)


@needs_gpu
@BUILDERS
@pytest.mark.parametrize("step", NAMES_A_DEVICE)
def test_a_model_that_was_traced_on_the_gpu_moves_to_the_cpu(step, builder):
    model = Net(NAMES_A_DEVICE[step])
    net = traced(model.to(GPU), X.to(GPU), builder)
    assert_close(net.to("cpu")(Y), model.to("cpu")(Y))


def test_a_call_that_names_another_device_than_the_models_keeps_it():
    """The tensor is on the meta device because the model wants only its shape."""
    net = traced(Net(lambda m, h: m.f(h) * torch.empty_like(h, device=torch.device("meta")).shape[-1]),
                 builder=dp.GraphBuilder)
    assert devices_named(net) == {torch.device("meta")}


@ELSEWHERE
@BUILDERS
def test_a_list_of_lengths_can_stay_on_the_cpu(builder, where):
    """It comes first among the inputs, and still does not say where the model is."""
    class Padded(Net):
        def forward(self, lengths, x):
            h = self.stem(x).to(self.table.device)
            return self.head(h * (self.table < lengths.to(self.table.device)[:, None]))

    model, lengths = Padded(None), torch.tensor([8, 3, 5, 1])
    there = traced(model, (lengths, X), builder).to(where)(lengths, Y.to(where))
    assert there.device.type == where.type
    if where.type != "meta":
        assert_close(there.cpu(), model(lengths, Y), rtol=0, atol=1e-5)


@ELSEWHERE
@pytest.mark.parametrize("flag", [True, False])
def test_the_branches_of_a_cond_move_too(flag, where):
    """Each branch is a graph of its own and creates a tensor. The flag may stay on the CPU."""
    class Switch(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem, self.head = nn.Linear(6, 8), nn.Linear(8, 3)

        def forward(self, flag, x):
            return self.head(torch.cond(flag, lambda h: h + torch.arange(8, device=h.device),
                                        lambda h: h * torch.ones(8, device=h.device), (self.stem(x),)))

    model, flag = Switch(), torch.tensor(flag)
    net = traced(model, (torch.tensor(True), X))
    assert not devices_named(net)
    there = net.to(where)(flag, Y.to(where))
    assert there.device.type == where.type
    if where.type != "meta":
        assert_close(there.cpu(), model(flag, Y), rtol=0, atol=1e-5)


@ELSEWHERE
@FAMILIES
def test_a_language_model_moves_and_learns_there(family, where):
    """A backward pass on the other device reaches the weights that it reaches in the model itself."""
    ids = torch.randint(0, 64, (2, 16), generator=torch.Generator().manual_seed(0))
    model = tiny_language_model(family)
    net = traced_language_model(model, ids).to(where)
    there, here = net(ids.to(where)), model(ids).logits
    assert there.device.type == where.type
    if where.type != "meta":
        assert_close(there.detach().cpu(), here.detach(), rtol=0, atol=1e-5)
    there.square().sum().backward()
    here.square().sum().backward()
    learns = {name for name, weight in net.named_parameters() if weight.grad is not None}
    assert learns == {name for name, weight in model.named_parameters() if weight.grad is not None}


@ELSEWHERE
@BUILDERS
def test_a_saved_model_loads_on_another_device(builder, where):
    net = traced(Net(NAMES_A_DEVICE["data moved to a buffer"]), builder=builder)
    loaded = saved_and_loaded(net, map_location=where)
    there = loaded(Y.to(where))
    assert there.device.type == where.type
    if where.type != "meta":
        assert_close(there.cpu(), net(Y), rtol=0, atol=1e-5)


# Another precision ----------------------------------------------------------

@BUILDERS
@pytest.mark.parametrize("step", [
    lambda m, h: m.f(h).to(h.dtype),
    lambda m, h: m.f(h).float().softmax(-1).to(h.dtype),
    lambda m, h: m.f(h.type_as(m.table)),
], ids=["as another tensor", "up and back", "as a buffer"])
def test_a_conversion_takes_what_autocast_gives_it(step, builder):
    model = Net(step)
    net = traced(model, builder=builder)
    assert_close(net(Y), model(Y))
    with autocast():
        assert_close(net(Y).float(), model(Y).float(), rtol=0, atol=5e-3)
        expected = gradients(model)
        assert_close(gradients(net), expected, rtol=0.05, atol=0.05)
