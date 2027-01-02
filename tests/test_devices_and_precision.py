"""A traced model moves with ``.to(device)`` and runs under ``torch.autocast``, like the model it came from.

Where there is no GPU, the meta device stands for one. It has shapes but no
numbers. It refuses most tensors that a graph leaves on the CPU, and the
tests look for the rest in the graph (:func:`devices_named`).
"""
from __future__ import annotations

import copy
import io
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from threading import Barrier

import pytest
import torch
from torch import nn
from torch._subclasses.fake_tensor import FakeTensor
from torch.fx import GraphModule
from torch.fx.node import map_aggregate
from torch.testing import assert_close
from torch.utils._pytree import tree_leaves, tree_map_only

import depth_pruning as dp
from tests.helpers.fixtures import FIXTURES
from tests.helpers.models import AdditionChain
from tests.helpers.perf import CallCounter
from tests.helpers.pruners import BUILDERS, additions, make_width_pruner
from tests.helpers.qwen import tiny_language_model

GPU = torch.accelerator.current_accelerator() if torch.accelerator.is_available() else None
needs_gpu = pytest.mark.skipif(GPU is None, reason="needs a GPU")
CPU = torch.device("cpu")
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


class Bare(Net):
    """Returns what *step* computes, so that its device and its number format show."""

    def forward(self, x):
        return self.step(self, self.stem(x))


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
    sum(out.float().square().sum() for out in tree_leaves(net(Y.to(where)))).backward()
    return {name: weight.grad.clone() for name, weight in net.named_parameters() if weight.grad is not None}


def devices_named(net: nn.Module) -> set[torch.device]:
    """Every device that a call of *net* names, also in its ``with`` blocks and branches."""
    found: set[torch.device] = set()
    for graph in (module.graph for module in net.modules() if isinstance(module, GraphModule)):
        for node in graph.nodes:
            map_aggregate((node.args, node.kwargs),
                          lambda value: found.add(value) if isinstance(value, torch.device) else None)
    return found


# Another device -------------------------------------------------------------

def numbers_written_into_a_table(m, h):
    table = torch.ones(8, device=m.table.device)
    table[2:5] = 3
    return m.f(h) * table


NAMES_A_DEVICE = {
    "the input's": lambda m, h: m.f(h) + torch.arange(8, device=h.device),
    "a buffer's": lambda m, h: m.f(h) * torch.ones(8, device=m.table.device),
    "a weight's": lambda m, h: m.f(h) @ torch.eye(8, device=m.f.weight.device),
    "data moved to a buffer": lambda m, h: m.f(h.to(m.table.device)),
    "a table made first and moved then": lambda m, h: m.f(h) * torch.full((8,), 0.5).to(h.device),
    "a table with numbers written in": numbers_written_into_a_table,
    "data moved to a buffer that it meets": lambda m, h: m.f(h.to(m.table.device)) * m.table,
    "numbers in the code": lambda m, h: m.f(h) * torch.tensor([0.5, 1, 2, 3, 4, 5, 6, 7], device=h.device),
    "a conversion in another memory layout": lambda m, h: (
        m.f(h.view(-1, 2, 4).mT.to(h.dtype).contiguous().view(h.shape)) + torch.arange(8, device=h.device)),
}


@ELSEWHERE
@BUILDERS
@pytest.mark.parametrize("step", NAMES_A_DEVICE)
def test_a_traced_model_moves_although_its_calls_name_a_device(step, builder, where):
    model = Net(NAMES_A_DEVICE[step])
    net = traced(model, builder=builder)
    here = net(Y)
    assert_close(here, model(Y))
    # PyTorch makes the table on the CPU also for a model on a GPU, unless the model names a device.
    assert devices_named(net) <= ({CPU} if "made first" in step else set())
    for graph in (saved_and_loaded(net), net):
        there = graph.to(where)(Y.to(where))
        assert there.device.type == where.type and there.shape == here.shape
        if where.type != "meta":
            assert_close(there.cpu(), here, rtol=0, atol=1e-5)
            assert torch.equal(graph.to("cpu")(Y), here)


@needs_gpu
@BUILDERS
@pytest.mark.parametrize("step", NAMES_A_DEVICE)
def test_a_model_that_was_traced_on_the_gpu_moves_to_the_cpu(step, builder):
    model = Net(NAMES_A_DEVICE[step])
    net = traced(model.to(GPU), X.to(GPU), builder)
    for graph in (saved_and_loaded(net), net):
        assert_close(graph.to("cpu")(Y), model.to("cpu")(Y))


class Attends(Net):
    """Attention, called as *call* says. On the CPU its result has the layout that ``view`` needs, on a GPU it may not."""

    def __init__(self, call):
        super().__init__(None)
        self.attention, self.call = nn.MultiheadAttention(8, 2, batch_first=True), call

    def forward(self, x):
        h = self.f(self.stem(x))[None]
        return self.head(self.call(self, h) * torch.ones(8, device=h.device))


def attention_by_hand(m, h):
    q = h.view(1, -1, 2, 4).transpose(1, 2)
    return nn.functional.scaled_dot_product_attention(q, q, q).transpose(1, 2).contiguous().view(h.shape)


@ELSEWHERE
@pytest.mark.parametrize("call", [attention_by_hand, lambda m, h: m.attention(h, h, h, need_weights=False)[0]],
                         ids=["the model's", "PyTorch's"])
def test_a_graph_lays_a_tensor_out_anew_also_where_that_did_nothing_in_the_trace(call, where):
    """PyTorch leaves ``contiguous`` out of a trace if the layout fits on the device of the trace."""
    model = Attends(call)
    net = traced(model)
    assert [node.target for node in net.graph.nodes if "contiguous" in str(node.target)]
    assert_close(net(Y), model(Y), rtol=0, atol=0)
    there = net.to(where)(Y.to(where))
    assert there.device.type == where.type
    if where.type != "meta":
        assert_close(there.cpu(), model(Y), rtol=0, atol=1e-5)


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
@BUILDERS
def test_a_mask_with_more_axes_than_the_ids_can_stay_on_the_cpu(builder, where):
    """The model takes it to its own device. No shape of an input tells where that is, but a weight does."""
    class Masked(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed, self.head = nn.Embedding(8, 8), nn.Linear(8, 3)

        def forward(self, ids, mask):
            h = self.embed(ids)
            return self.head(h * mask.to(h.device))

    model, ids = Masked(), torch.arange(24).reshape(4, 6) % 8
    mask = torch.ones(4, 6, 1).tril()
    there = traced(model, (ids, mask), builder).to(where)(ids.to(where), mask)
    assert there.device.type == where.type
    if where.type != "meta":
        assert_close(there.cpu(), model(ids, mask), rtol=0, atol=1e-5)


@ELSEWHERE
@BUILDERS
def test_what_meets_a_list_on_the_cpu_is_made_there(builder, where):
    class Padded(Net):
        def forward(self, lengths, x):
            h = self.stem(x)
            mask = torch.arange(8, device=lengths.device) < lengths[:, None]
            return self.head(h * mask.to(h.device))

    model, lengths = Padded(None), torch.tensor([8, 3, 5, 1])
    there = traced(model, (lengths, X), builder).to(where)(lengths, Y.to(where))
    assert there.device.type == where.type
    if where.type != "meta":
        assert_close(there.cpu(), model(lengths, Y), rtol=0, atol=1e-5)


TO_THE_CPU = {
    "device": lambda m, h: m.f(h).to(torch.device("cpu")),
    "text": lambda m, h: m.f(h).to("cpu"),
    "method": lambda m, h: m.f(h).cpu(),
    "and something made there": lambda m, h: (lambda c: c * torch.ones(8, device=c.device))(m.f(h).to("cpu")),
    "and back": lambda m, h: m.f(h).to("cpu").sigmoid().to(h.device) * h,
}


@needs_gpu
@BUILDERS
@pytest.mark.parametrize("start", [CPU, GPU], ids=str)
@pytest.mark.parametrize("step", TO_THE_CPU)
def test_a_result_goes_to_the_cpu_where_the_model_says_so(step, start, builder):
    """A trace on the CPU writes the same device down for ``x.to("cpu")`` and for ``x.to(y.device)``."""
    model = Bare(TO_THE_CPU[step]).to(start)
    net = traced(model, X.to(start), builder)
    for where in (GPU, CPU):
        here, there = (each.to(where)(Y.to(where)) for each in (model, net))
        assert there.device == here.device
        assert_close(there, here, rtol=0, atol=1e-5)


@BUILDERS
def test_a_trace_tells_a_device_that_the_model_names_from_one_that_it_asks_for(builder):
    """Both are the CPU here. This needs no GPU."""
    assert devices_named(traced(Bare(TO_THE_CPU["device"]), builder=builder)) == {CPU}
    assert not devices_named(traced(Bare(lambda m, h: m.f(h).to(m.table.device)), builder=builder))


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

def scattered(m, h):
    """PyTorch stops if both tensors have other number formats."""
    return (h * 1).masked_scatter_(h > 0, (h + 1).float().softmax(-1).to(h.dtype))


def number_in_a_new_tensor(m, h):
    table = torch.zeros(8, dtype=h.dtype, device=h.device)
    table[m.table > 3] = 2.5
    return m.f(h) * table


def only_from_bfloat16(m, h):
    if h.dtype == torch.bfloat16:
        h = h.float()
    return h.softmax(-1) * m.f(h)


def only_from_float32(m, h):
    if h.dtype == torch.float32:
        h = h.to(torch.float32)
    return h * m.f(h)


def normed_and_moved(m, h):
    """Autocast leaves a layer norm in bfloat16 on the CPU and takes it to float32 on a GPU. ``h`` is in bfloat16 on both."""
    return (nn.functional.layer_norm(h, (8,)) * torch.ones(8, dtype=h.dtype, device=h.device)).to(h.device)


FORMATS = {
    "as another tensor": lambda m, h: m.f(h).to(h.dtype),
    "up and back": lambda m, h: m.f(h).float().softmax(-1).to(h.dtype),
    "as a buffer": lambda m, h: m.f(h).type_as(m.table),
    "a buffer as another tensor": lambda m, h: m.table.to(h) * m.f(h),
    "moved only": lambda m, h: m.f(h.to(h.device)) * 2,
    "moved only, after a question": normed_and_moved,
    "float16 after an empty call": lambda m, h: m.f(h).to().to(torch.float16),
    "scattered": scattered,
    "a new tensor": lambda m, h: m.f(h) * torch.ones(8, dtype=h.dtype, device=h.device),
    "numbers in the code": lambda m, h: h * torch.tensor([0.5, 1, 2, 3, 4, 5, 6, 7], dtype=h.dtype, device=h.device),
    "read again after a conversion": lambda m, h: (h.float().sigmoid(), h.mul(2), m.f(h)),
    "a result that is read again": lambda m, h: (lambda p: (p.to(h.dtype), m.f(h).to(p.dtype)))((h + 1).softmax(-1)),
    "bfloat16 in any case": lambda m, h: m.f(h).to(torch.bfloat16),
    "float32 in any case": lambda m, h: m.f(h).to(torch.float32),
}
ONLY_AN_EXPORT = {
    "the lowest number": lambda m, h: m.f(h).masked_fill(h < 0, torch.finfo(h.dtype).min).softmax(-1),
    "the smallest step": lambda m, h: h / (h.norm(dim=-1, keepdim=True) + torch.finfo(h.dtype).eps),
    "the lowest number in a tensor": lambda m, h: m.f(h).masked_fill(h < 0, torch.tensor(torch.finfo(h.dtype).min)).softmax(-1),
    "the highest number in a tensor as another": lambda m, h: torch.where(
        h > 0, m.f(h), torch.tensor([torch.finfo(h.dtype).max], dtype=h.dtype, device=h.device)).sigmoid(),
    "only from bfloat16": only_from_bfloat16,
    "only from float32": only_from_float32,
    "a number written into a new tensor": number_in_a_new_tensor,
}
"""A symbolic trace refuses these: Python needs the number format itself, or writes into a tensor."""


@pytest.mark.parametrize("where", [CPU, pytest.param(GPU, marks=needs_gpu)], ids=["cpu", "gpu"])
@pytest.mark.parametrize("step, builder", [
    *(pytest.param(step, builder, id=f"{name}-{builder.__name__}") for name, step in FORMATS.items()
      for builder in (dp.GraphBuilder, dp.DynamoGraphBuilder)),
    *(pytest.param(step, dp.DynamoGraphBuilder, id=name) for name, step in ONLY_AN_EXPORT.items())])
def test_every_result_has_the_number_format_that_it_has_in_the_model(step, builder, where):
    """With and without autocast, also after the graph was saved and loaded. It was traced in full precision."""
    model = Bare(step)
    net = traced(model, builder=builder)
    model, exact = model.to(where), dict(rtol=0, atol=0 if where == CPU else 1e-5)
    for graph in (net.to(where), saved_and_loaded(net)):
        for precision in (nullcontext(), autocast(where)):
            with precision:
                assert_close(graph(Y.to(where)), model(Y.to(where)), **exact)
                assert_close(gradients(graph, where), gradients(model, where), rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("move", [
    lambda m, x: x.to(m.table.device), lambda m, x: x.to(device=m.table.device, non_blocking=True),
    lambda m, x: x.to("cpu"), lambda m, x: x.cpu(),
], ids=["a buffer's", "by keyword", "text", "method"])
def test_a_move_keeps_the_number_format_that_a_tensor_has(move):
    """An export writes ``x.to(device)`` down with the format that ``x`` has in the trace, and here it gets another one."""
    class Moved(Net):
        def forward(self, x):
            return super().forward(move(self, x))

    model = Moved(lambda m, h: move(m, m.f(h)))
    net = traced(model)
    assert_close(net(Y), model(Y), rtol=0, atol=0)
    assert_close(net.double()(Y.double()), model.double()(Y.double()), rtol=0, atol=0)


def test_text_can_name_a_number_format_too():
    """It is the text of a move otherwise, and a move keeps the format."""
    model = Bare(lambda m, h: m.f(h).type("torch.HalfTensor"))
    net = traced(model)
    with autocast():
        assert_close(net(Y), model(Y), rtol=0, atol=0)


def test_a_model_that_was_traced_under_autocast_works_without_it():
    model = Bare(FORMATS["up and back"])
    with autocast():
        net = traced(model)
        assert_close(net(Y), model(Y), rtol=0, atol=0)
    assert_close(net(Y), model(Y), rtol=0, atol=0)


@pytest.mark.parametrize("where", [CPU, pytest.param(GPU, marks=needs_gpu)], ids=["cpu", "gpu"])
def test_fp16_distinguishes_a_dtype_limit_from_a_constant(where, caplog):
    """FP32 and BF16 agree on tiny. In FP16 their value rounds to zero."""
    def normalize(m, h):
        scale = h.abs().amax(dim=-1, keepdim=True)
        return (h / scale.clamp_min(torch.finfo(h.dtype).tiny), scale.clamp_min(torch.finfo(torch.float32).tiny),
                scale.maximum(torch.tensor(torch.finfo(h.dtype).tiny)), scale.maximum(torch.tensor(1e-8, dtype=h.dtype)),
                scale.maximum(torch.tensor(torch.finfo(torch.float32).tiny)))

    model = Bare(normalize).eval()
    with torch.no_grad():
        model.stem.bias.zero_()
    net = traced(model)
    assert "float16 autocast" not in caplog.text
    model.to(where)
    x = torch.zeros_like(X, device=where)
    for graph in (net, saved_and_loaded(net)):
        graph.to(where)
        for dtype in (torch.float16, torch.bfloat16):
            with torch.autocast(where.type, dtype):
                expected = model(x)
                assert torch.isfinite(expected[0]).all()
                assert_close(graph(x), expected, rtol=0, atol=0)


def number_in_a_kept_format(m, h):
    dtype = h.dtype
    return h * torch.tensor([0.5 if dtype == torch.float16 else 2.0], dtype=dtype)


@pytest.mark.parametrize("step", [
    lambda m, h: h.clamp(-1, 1) if h.dtype == torch.float16 else h,
    lambda m, h: h * torch.tensor([0.5 if h.dtype == torch.float16 else 2.0]),
    number_in_a_kept_format,
    only_from_bfloat16,
], ids=["fp16 clamp", "fp16 number", "fp16 number in a kept format", "bf16 conversion"])
def test_a_branch_that_differs_between_fp16_and_bfloat16_warns(step, caplog):
    model = Bare(step)
    net = traced(model)
    assert "float16 autocast" in caplog.text
    assert_close(net(Y), model(Y), rtol=0, atol=0)
    with autocast():
        assert_close(net(Y), model(Y), rtol=0, atol=0)


@pytest.mark.parametrize("step", [
    lambda m, h: h * torch.arange(8).to(h.dtype),
    lambda m, h: h * torch.ones(8, dtype=h.dtype),
    lambda m, h: torch.cat([torch.tensor([], dtype=h.dtype), h.flatten()]),
], ids=["conversion", "new tensor", "empty tensor, as in a new cache"])
def test_a_tensor_in_the_format_of_another_needs_no_fp16_trace(step):
    model = Bare(step)
    with CallCounter() as counter:
        net = traced(model)
    assert counter.counts["export"] == 2
    with autocast():
        assert_close(net(Y), model(Y), rtol=0, atol=0)


def test_tiny_in_a_tensor_follows_fp16_where_a_conversion_explains_the_format():
    """The format is asked for once, so only the number itself shows that FP16 has to be tried."""
    def step(m, h):
        dtype = h.dtype
        return (h * 0).maximum(torch.tensor(torch.finfo(dtype).tiny)) * torch.ones(8).to(dtype)

    model = Bare(step)
    net = traced(model)
    for dtype in (torch.float16, torch.bfloat16):
        with torch.autocast("cpu", dtype):
            assert model(Y).min() > 0
            assert_close(net(Y), model(Y), rtol=0, atol=0)


def test_an_autocast_only_copy_cannot_break_an_alias_in_full_precision(caplog):
    class Aliases(Net):
        def forward(self, x):
            h = x.clone()
            other = h.view_as(h)
            y = h.contiguous() if torch.is_autocast_enabled(h.device.type) else h
            y.add_(1)
            return self.stem(other + y)

    model = Aliases(None)
    net = traced(model)
    # On a contiguous example the copy would be invisible. Change just the strides.
    x = Y.T.contiguous().T
    assert not x.is_contiguous()
    assert_close(net(x), model(x), rtol=0, atol=0)
    assert "Under torch.autocast" in caplog.text


def doubled_unless_copied(h, copied):
    part = h.view(-1, 2, 4).mT
    (part.contiguous() if copied else part).mul_(2)  # Only one of them writes into h.
    return h


ONLY_UNDER_AUTOCAST = {
    "detach": lambda h, on: h.detach() if on else h,
    "clamp": lambda h, on: h.clamp(-1, 1) if on else h,
    "another number format": lambda h, on: h.double().float() if on else h,
    "a copy": doubled_unless_copied,
    "another number in a tensor": lambda h, on: h * torch.tensor([0.5 if on else 2.0]),
    "a limit among other numbers": lambda h, on: h.maximum(torch.tensor([torch.finfo(h.dtype).min, 0.0] * 4, dtype=h.dtype)),
}


@pytest.mark.parametrize("change", ONLY_UNDER_AUTOCAST)
def test_what_a_model_does_only_under_autocast_stays_out_of_the_graph(change, caplog):
    """The clamp changes nothing in the example, so no check of its output would find it. What moves still moves."""
    def step(m, h):
        h = ONLY_UNDER_AUTOCAST[change](h, torch.is_autocast_enabled(h.device.type))
        return m.f(h) * torch.ones(8, device=h.device)

    model, example = Net(step), X / 100
    assert model.stem(example).abs().max() < 1 < model.stem(Y).abs().max()
    net = traced(model, example)
    assert_close(net(Y), model(Y), rtol=0, atol=0)
    assert_close(gradients(net), gradients(model), rtol=0, atol=0)
    assert "Under torch.autocast" in caplog.text
    assert net.to("meta")(Y.to("meta")).device.type == "meta"


@FAMILIES
def test_a_language_model_is_as_precise_under_autocast_as_before(family):
    """A model computes its rotary positions outside of autocast, because they are coarse in bfloat16.

    The error shows in long texts, and only if attention depends on the
    positions, hence the larger weights. Without that step in the graph, it
    was 6 to 17 times as large. Qwen3.5 gets a shorter text, because an
    export writes its loop over the tokens out.
    """
    ids = torch.randint(0, 64, (1, 32 if family == "Qwen3_5" else 512), generator=torch.Generator().manual_seed(0))
    model = tiny_language_model(family)
    with torch.no_grad():
        for weight in model.parameters():
            weight.mul_(8 if weight.dim() > 1 else 1)
    net = traced_language_model(model, ids)
    with torch.no_grad():
        full = model(ids).logits
        assert_close(net(ids), full)
        with autocast():
            own, ours = ((out.float() - full).abs().max() for out in (model(ids).logits, net(ids)))
    assert 0 < ours <= 1.5 * own


# The ``with`` blocks of a model ----------------------------------------------

def without_gradients(m, h):
    with torch.no_grad():
        return m.f(h) * torch.arange(8, device=h.device)


def two_results(m, h):
    with torch.no_grad():
        a, b = m.f(h), m.g(h)
    return a * b


def no_layer_inside(m, h):
    with torch.no_grad():
        scale = h.abs().mean(-1, keepdim=True)
    return m.f(h) * scale


def gradients_on_again(m, h):
    with torch.no_grad():
        a = m.f(h)
        with torch.enable_grad():
            return a * m.g(h)


def full_precision(m, h):
    with torch.autocast(h.device.type, enabled=False):
        return m.f(h.float())


def full_precision_if_asked(m, h):
    if torch.is_autocast_enabled(h.device.type):
        return full_precision(m, h)
    return m.f(h)


def half_precision(m, h):
    with torch.autocast(h.device.type, torch.bfloat16):
        y = m.f(h)
    return y.float()


def both(m, h):
    with torch.no_grad():
        return full_precision(m, h) * m.g(h)


BLOCKS = pytest.mark.parametrize("step", [without_gradients, two_results, no_layer_inside, gradients_on_again,
                                          full_precision, full_precision_if_asked, half_precision, both],
                                 ids=lambda step: step.__name__)


@BLOCKS
def test_a_with_block_works_as_in_the_model(step):
    """Also after the graph was saved and loaded, which compiles its code again."""
    model = Net(step)
    net = traced(model)
    for graph in (net, saved_and_loaded(net)):
        assert_close(graph(Y), model(Y), rtol=0, atol=0)
        assert_close(gradients(graph), gradients(model), rtol=0, atol=0)
        with autocast():
            assert_close(graph(Y), model(Y), rtol=0, atol=0)


@BLOCKS
def test_a_model_with_a_block_goes_into_a_file_for_pytorch_alone(step):
    """``torch.export.load`` refused a block that switched gradients when it was made and again when it was entered."""
    net, file = traced(Net(step)), io.BytesIO()
    torch.export.save(torch.export.export(net, (X,)), file)
    file.seek(0)
    assert_close(torch.export.load(file).module()(Y), net(Y), rtol=0, atol=0)


@ELSEWHERE
@BLOCKS
def test_a_with_block_works_where_the_model_moved(step, where):
    model = Net(step)
    net = traced(model).to(where)
    assert not devices_named(net)
    there = net(Y.to(where))
    assert there.device.type == where.type
    if where.type != "meta":
        model = model.to(where)
        assert_close(there, model(Y.to(where)))
        assert gradients(net, where).keys() == gradients(model, where).keys()
        with autocast(where):
            assert_close(net(Y.to(where)), model(Y.to(where)), rtol=0, atol=1e-6)


@BLOCKS
@pytest.mark.parametrize("prepare, builder", [(saved_and_loaded, dp.GraphBuilder), (lambda net: net, dp.GraphBuilder),
                                              (lambda net: net, dp.DynamoGraphBuilder)],
                         ids=["loaded-fx", "fx", "dynamo"])
def test_a_graph_that_is_traced_again_keeps_its_blocks(step, prepare, builder):
    """A new export calls its blocks by names that the graph already has for those of the first."""
    model = Net(step)
    again = traced(prepare(traced(model)), builder=builder)
    assert_close(again(Y), model(Y))
    assert gradients(again).keys() == gradients(model).keys()
    with autocast():
        assert_close(again(Y), model(Y), rtol=0, atol=0)


def test_torch_compile_takes_a_block_as_a_part_of_the_graph():
    """With ``fullgraph=True`` it would raise an error where it has to leave the graph."""
    net = traced(Net(both))
    compiled = torch.compile(net, backend="eager", fullgraph=True)
    assert_close(compiled(Y), net(Y), rtol=0, atol=0)
    with autocast():
        assert_close(compiled(Y), net(Y), rtol=0, atol=0)


def test_a_call_that_fails_in_a_block_leaves_gradients_and_autocast_as_they_were():
    net = traced(Net(both))
    net.f.weight = nn.Parameter(torch.ones(8, 7))
    with pytest.raises(RuntimeError):
        net(Y)
    assert torch.is_grad_enabled() and not torch.is_autocast_enabled("cpu")


@pytest.mark.parametrize("fails", ["never", "under autocast", "always"])
@BUILDERS
def test_a_trace_leaves_pytorch_as_it_was(fails, builder):
    """A model is traced a second time under autocast, with tensors that call their device by another name."""
    def step(m, h):
        with torch.no_grad():
            if fails == "always" or (fails == "under autocast" and torch.is_autocast_enabled("cpu")):
                raise ValueError("This model cannot be traced.")
        return m.f(h) * torch.ones(8, device=m.table.device)

    def state():
        return (torch.is_autocast_enabled("cpu"), torch.get_autocast_dtype("cpu"), torch.is_grad_enabled(),
                dict(vars(torch.Tensor)), dict(vars(FakeTensor)))

    before = state()
    with pytest.raises(dp.TracingError) if fails == "always" else nullcontext():
        assert not devices_named(traced(Net(step), builder=builder))
    assert state() == before


@BUILDERS
def test_concurrent_traces_restore_tensor_methods(builder):
    """Both workers must see ordinary CPU tensors once their traces have finished."""
    models = [Bare(lambda m, h: h.to(torch.device("cpu"))).eval() for _ in range(2)]
    ready = Barrier(2, timeout=30)

    def run(model):
        ready.wait()
        net = dp.DepthPruner(model, X, graph_builder_cls=builder).model
        ready.wait()
        return net(Y).device

    before = dict(vars(torch.Tensor)), dict(vars(FakeTensor))
    with ThreadPoolExecutor(2) as workers:
        assert list(workers.map(run, models)) == [CPU, CPU]
    assert (dict(vars(torch.Tensor)), dict(vars(FakeTensor))) == before


def in_a_block(m, h, block):
    with block:
        return torch.cond(h.sum() > 0, lambda v: v * torch.ones(8, device=v.device),
                          lambda v: v + torch.ones(8, device=v.device), (h * 2,))


def in_a_branch(m, h, block):
    def true(v):
        with block:
            y = v.float() * torch.arange(8, device=v.device)
        return y.to(v.dtype)

    return torch.cond(h.sum() > 0, true, lambda v: v + 1, (h,))


@pytest.mark.parametrize("step", [in_a_block, in_a_branch], ids=lambda step: step.__name__)
@pytest.mark.parametrize("where", [CPU, pytest.param(GPU, marks=needs_gpu)], ids=["cpu", "gpu"])
def test_a_block_and_a_branch_of_a_cond_can_hold_each_other(step, where):
    """PyTorch has no cond under autocast on every GPU, so the GPU runs it in full precision."""
    model = Net(lambda m, h: step(m, h, torch.autocast(h.device.type, enabled=False)))
    net = traced(model)
    model, net = model.to(where), net.to(where)
    for precision in (nullcontext(), *([autocast()] if where == CPU else [])):
        with precision:
            assert_close(net(Y.to(where)), model(Y.to(where)), rtol=0, atol=0 if where == CPU else 1e-5)
            assert_close(gradients(net, where), gradients(model, where), rtol=1e-5, atol=1e-5)


def test_a_branch_of_a_cond_can_read_a_limit_in_a_tensor():
    """PyTorch runs the branches without data first, and numbers that stand in the code have some."""
    def lowest(v):
        return v.masked_fill(v < 0, torch.tensor(torch.finfo(v.dtype).min)).softmax(-1)

    model = Bare(lambda m, h: torch.cond(h.float().sum() > 0, lowest, lambda v: v * 2, (h,)))
    net = traced(model)
    for precision in (nullcontext(), autocast()):
        with precision:
            for x in (Y, -Y):
                assert_close(net(x), model(x), rtol=0, atol=0)


def test_an_ordinary_export_works_after_a_trace():
    """PyTorch keeps what it compiles for the branches of a cond, and finds none of the second trace."""
    def step(m, h):
        return torch.cond(h.sum() > 0, lambda v: v * torch.ones(8, device=v.device), lambda v: v + 1, (h,))

    for _ in range(2):
        traced(Net(step))
        program = torch.export.export(Net(step).eval(), (X,), strict=False)
        assert_close(program.module()(Y), Net(step)(Y))


def test_a_model_can_be_exported_twice_and_stays_as_it_was():
    """The steps of a block are a graph that the model itself does not have."""
    model = Net(two_results).eval()
    before = {name: {*vars(module), *dict(module.named_children())} for name, module in model.named_modules()}
    first, second = (dp.DepthPruner(model, X, graph_builder_cls=dp.DynamoGraphBuilder).model for _ in range(2))
    assert {name: {*vars(module), *dict(module.named_children())} for name, module in model.named_modules()} == before
    assert_close(first(Y), model(Y))
    assert_close(second(Y), model(Y))


# Pruning goes on --------------------------------------------------------------

class ByName(dp.DepthImportance):
    """Ranks the groups by their labels, so a ranking reads no numbers."""

    supports_addition_groups = supports_addition_width = True

    def score_group(self, group):
        return float(sum(group.label.encode()))


class Folded(AdditionChain):
    """Calls that could move channels stand between the additions, so each removal is tried on random numbers first."""

    def forward(self, x):
        h = self.stem(x)
        for f, g in zip(self.f, self.g):
            h = (f(h) + g(h)).unsqueeze(-1).squeeze(-1)
        return self.tail(h)


def shapes(net: nn.Module) -> dict[str, tuple[int, ...]]:
    return {name: tuple(weight.shape) for name, weight in net.named_parameters()}


@ELSEWHERE
@BUILDERS
@pytest.mark.parametrize("when", ["before the ranking", "before the step", "after the step"])
def test_a_model_is_pruned_where_it_moved_as_where_it_was(when, builder, where):
    """Each addition of the chain changes the width, so a removal cuts channels and runs the example."""
    torch.manual_seed(0)
    model, runs = Folded(), []
    for device in (torch.device("cpu"), where):
        pruner = make_width_pruner(copy.deepcopy(model), X, graph_builder_cls=builder, excluded={"stem", "tail"},
                                   depth_importance=ByName())
        rankings = []
        for _ in range(2):
            if when == "before the ranking":
                pruner.model.to(device)
            ranked = pruner.get_pruning_groups()
            rankings.append([(item.group.label, item.group.unsupported_reason) for item in ranked])
            if when == "before the step":
                pruner.model.to(device)
            pruner.step(groups=ranked)
            pruner.model.to(device)
        assert pruner.model(Y.to(device)).device.type == device.type
        runs.append((rankings, shapes(pruner.model)))
    assert runs[0] == runs[1]
    assert runs[0][1] != shapes(model)


class AsksTheHead(nn.Module):
    """Two branches and a head. The second branch, and what comes after both, ask the head where the model is.

    With *scaled*, the first branch has a weight that no layer has.
    """

    def __init__(self, scaled):
        super().__init__()
        torch.manual_seed(0)
        self.f, self.g, self.head = nn.Linear(6, 6), nn.Linear(6, 6), nn.Linear(6, 3)
        self.f_scale = nn.Parameter(torch.full((6,), 0.5)) if scaled else None

    def forward(self, x):
        return self.without("", x)

    def without(self, gone, x):
        h = x if "f" in gone else x + (self.f(x) if self.f_scale is None else self.f(x) * self.f_scale)
        h = h if "g" in gone else h + self.g(h.to(self.head.weight.device))
        return self.head(h * torch.ones(6, device=self.head.weight.device))


@ELSEWHERE
@BUILDERS
@pytest.mark.parametrize("scaled", [False, True], ids=["a layer's", "a scale"])
@pytest.mark.parametrize("order", ["fg", "gf"])
def test_the_weight_that_tells_where_the_model_is_can_be_pruned(order, scaled, builder, where):
    """The graph asks a weight of the first branch. That belongs to no branch that only asks it, and another follows it."""
    model = AsksTheHead(scaled)
    pruner = dp.DepthPruner(copy.deepcopy(model), X, graph_builder_cls=builder, excluded={"head"},
                            depth_importance=ByName())
    for gone in (order[:1], order):
        before = pruner.model.code, shapes(pruner.model)
        group = next(group for group in additions(pruner) if gone[-1] in group.label)
        tried = group.trial(lambda net: net(Y))
        assert_close(tried, model.without(gone, Y), rtol=0, atol=0)
        assert (pruner.model.code, shapes(pruner.model)) == before
        next(group for group in additions(pruner) if gone[-1] in group.label).prune()
        assert shapes(pruner.model) == {name: shape for name, shape in shapes(model).items() if name[0] not in gone}
        for net in (copy.deepcopy(pruner.model), saved_and_loaded(pruner.model)):
            assert_close(net(Y), tried, rtol=0, atol=0)
            there = net.to(where)(Y.to(where))
            assert there.device.type == where.type
            if where.type != "meta":
                assert_close(there.cpu(), tried, rtol=0, atol=1e-5)


def test_linear_layers_can_give_way_to_layers_without_a_weight():
    """Dynamic quantization does that. The graph asks another weight for its device then."""
    class WithNorm(Net):
        def __init__(self, step):
            super().__init__(step)
            self.norm = nn.LayerNorm(8)

    class Half(nn.Module):
        def forward(self, x):
            return x[:, [0, 1, 2, 3, 4, 5, 0, 1]] / 2

    model = WithNorm(lambda m, h: m.f(m.norm(h)) * torch.ones(8, device=h.device))
    net = traced(model)
    for each in (net, model):
        each.stem = each.f = Half()
    assert_close(net(Y), model(Y))


@ELSEWHERE
@BUILDERS
@pytest.mark.parametrize("has_table", [True, False], ids=["a buffer", "the input"])
def test_something_else_tells_it_once_no_weight_is_left(has_table, builder, where):
    class OneBranch(nn.Module):
        def __init__(self):
            super().__init__()
            self.f = nn.Linear(6, 6)
            self.register_buffer("table", torch.arange(6.0))

        def forward(self, x):
            h = self.f(x) + x
            h = h * self.table if has_table else h
            return h * torch.ones(6, device=self.f.weight.device)

    pruner = dp.DepthPruner(OneBranch(), X, graph_builder_cls=builder, depth_importance=ByName())
    (group,) = additions(pruner)
    group.prune()
    assert not shapes(pruner.model)
    expected = Y * torch.arange(6.0) if has_table else Y
    assert_close(pruner.model(Y), expected)
    assert pruner.model.to(where)(Y.to(where)).device.type == where.type


@needs_gpu
@pytest.mark.parametrize("name", ["resnet18", "qwen3-activation-additions", "chain-aligned-additions-activation"])
def test_the_scores_on_the_gpu_are_those_on_the_cpu(name):
    """The model moves after its first calibration, and is calibrated on the GPU from then on."""
    runs = []
    for device in (torch.device("cpu"), GPU):
        setup, scores = FIXTURES[name](), []
        pruner, calibrate = setup.pruner, setup.pruner.calibrate

        def anywhere(model):
            """*model* with its inputs taken to it, and its outputs back to the CPU."""
            def call(*args):
                home = next(model.parameters()).device
                out = model(*tree_map_only(torch.Tensor, lambda t: t.to(home), args))
                return tree_map_only(torch.Tensor, lambda t: t.cpu(), out)
            call.get_submodule = model.get_submodule
            return call

        pruner.calibrate = lambda forward_fn: calibrate(lambda model: forward_fn(anywhere(model)))
        for number in range(2):
            if setup.calibrate is not None:
                setup.calibrate(pruner)
            if number == 0:
                pruner.model.to(device)
            ranked = pruner.get_pruning_groups()
            scores.append({item.group.label: torch.tensor(float(item.importance)) for item in ranked})
            pruner.step(groups=ranked)
        with torch.no_grad():
            out = [leaf for leaf in tree_leaves(setup.run(anywhere(pruner.model))) if isinstance(leaf, torch.Tensor)]
        runs.append((scores, shapes(pruner.model), out))
    (scores, kept, out), (scores_there, kept_there, out_there) = runs
    assert [list(ranked) for ranked in scores_there] == [list(ranked) for ranked in scores]
    assert kept_there == kept
    assert_close(scores_there, scores, rtol=1e-4, atol=1e-6)
    assert_close(out_there, out, rtol=1e-4, atol=1e-4)


def test_an_addition_that_rests_on_the_word_of_the_export_outlives_a_move():
    """No rule gives the shape of a cumulative sum, so the analysis believes the export, which names the CPU."""
    class Running(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem, self.head = nn.Linear(6, 8), nn.Linear(8, 3)
            self.f = nn.ModuleList(nn.Linear(8, 8) for _ in range(3))

        def forward(self, x):
            h = self.stem(x)
            for f in self.f:
                h = h + f(h).cumsum(-1)
            return self.head(h)

    def labels(pruner):
        return {group.label for group in additions(pruner)}

    def pruner():
        return dp.DepthPruner(Running().eval(), X, graph_builder_cls=dp.DynamoGraphBuilder, excluded={"stem", "head"},
                              depth_importance=ByName())

    moved_first, edited_first = pruner(), pruner()
    found = labels(edited_first)
    assert len(found) == 3
    moved_first.model.to("meta")
    assert labels(moved_first) == found
    for each in (moved_first, edited_first):
        each.step()
    edited_first.model.to("meta")
    assert labels(moved_first) == labels(edited_first) and len(labels(moved_first)) == 2


def test_an_addition_can_go_with_the_numbers_that_follow_its_branch():
    """An export writes into the numbers once (``detach_``), and where the branch converts them, it writes into its own."""
    def step(m, h):
        y = m.f(h)
        y = y * torch.tensor([2.0], dtype=y.dtype)
        return y.masked_fill(y < 0, torch.tensor(torch.finfo(y.dtype).min)).softmax(-1)

    model = Net(step).eval()
    pruner = dp.DepthPruner(copy.deepcopy(model), X, graph_builder_cls=dp.DynamoGraphBuilder, excluded={"stem", "head"},
                            depth_importance=ByName())
    [group] = additions(pruner)
    group.prune()
    assert_close(pruner.model(Y), model.head(model.stem(Y)), rtol=0, atol=0)


# What a block does to the tensors that it reads ---------------------------------

def writes_the_branch(m, h, block):
    y = m.f(h)
    with block:
        y.mul_(2)
    return y


def writes_the_skip(m, h, block):
    y = m.f(h)
    with block:
        h.mul_(2)
    return y


def hands_out_a_view(m, h, block):
    """The branch ends in a write to ``h`` through the view that the block returned."""
    with block:
        view = h.view(-1, 2, 4)
    y = m.f(h)
    view.mul_(3)
    return y


def has_its_own_result(m, h, block):
    with block:
        scale = h.sigmoid()
    return m.f(h) * scale


@pytest.mark.parametrize("step", [writes_the_branch, writes_the_skip, hands_out_a_view, has_its_own_result],
                         ids=lambda step: step.__name__)
def test_an_addition_reads_a_block_as_the_steps_in_it(step):
    """With and without the block, the same additions are found, and their removal leaves the same model."""
    runs = []
    for block in (nullcontext, lambda: torch.autocast("cpu", enabled=False)):
        model = Net(lambda m, h: step(m, h, block())).eval()
        pruner = dp.DepthPruner(model, X, graph_builder_cls=dp.DynamoGraphBuilder, excluded={"stem", "head"},
                                depth_importance=ByName())
        found = additions(pruner)
        for group in found:
            group.prune()
        runs.append(([group.label for group in found], len(pruner.addition_diagnostics), pruner.model(Y)))
    assert runs[0][:2] == runs[1][:2]
    assert_close(runs[0][2], runs[1][2])
