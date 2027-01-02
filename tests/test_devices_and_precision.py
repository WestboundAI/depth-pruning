"""A traced model moves with ``.to(device)`` and runs under ``torch.autocast``, like the model it came from.

Where there is no GPU, the meta device stands for one. It has shapes but no
numbers. It refuses most tensors that a graph leaves on the CPU, and the
tests look for the rest in the graph (:func:`devices_named`).
"""
from __future__ import annotations

import copy
import io
from contextlib import nullcontext

import pytest
import torch
from torch import nn
from torch.fx import GraphModule
from torch.fx.node import map_aggregate
from torch.testing import assert_close
from torch.utils._pytree import tree_leaves, tree_map_only

import depth_pruning as dp
from tests.helpers.fixtures import FIXTURES
from tests.helpers.models import AdditionChain
from tests.helpers.pruners import BUILDERS, additions, make_width_pruner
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
    """Every device that a call of *net* names, also in its ``with`` blocks and branches."""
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


@pytest.mark.parametrize("fails", [False, True])
def test_a_trace_leaves_autocast_as_it_was(fails):
    """An export shows autocast to the model, so that it records what the model does then."""
    def step(m, h):
        if fails:
            raise ValueError("This model cannot be traced.")
        return full_precision_if_asked(m, h)

    before = torch.is_autocast_enabled("cpu"), torch.get_autocast_dtype("cpu"), torch.is_grad_enabled()
    try:
        traced(Net(step))
    except dp.TracingError:
        assert fails
    assert (torch.is_autocast_enabled("cpu"), torch.get_autocast_dtype("cpu"), torch.is_grad_enabled()) == before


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
