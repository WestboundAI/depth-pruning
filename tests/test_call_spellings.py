"""However ``forward`` spells its calls, a model offers the same groups and keeps its output when they go."""

from __future__ import annotations

import math
import sys

import pytest
import torch
import torch_pruning as tp
from torch import nn
from torch.nn import functional as F

import depth_pruning as dp
from depth_pruning.graph.addition.adapters import changes_in_place
from depth_pruning.graph.graph_builder import (
    drop_unread_results, merge_methods_to_operators, statements_to_results, tensors_to_positions,
)
from tests.helpers.pruners import additions, make_width_pruner

BUILDERS = [dp.GraphBuilder, dp.DynamoGraphBuilder]


class Net(nn.Module):
    """An addition, a concatenation and the layers around them. *spelled* gives some of the calls another form."""

    PLAIN = {
        "layer": lambda layer, x: layer(x),
        "act": lambda net, y: F.relu(y),
        "add": lambda x, y: x + y,
        "cat": lambda x, y: torch.cat([x, y], 1),
        "flatten": lambda x: torch.flatten(x, 1),
    }

    def __init__(self, **spelled):
        super().__init__()
        self.stem, self.f, self.g, self.h = (nn.Conv2d(i, 4, 3, padding=1) for i in (3, 4, 4, 4))
        self.relu, self.wide, self.head = nn.ReLU(inplace=True), nn.Conv2d(8, 4, 1), nn.Linear(64, 2)
        self.calls = {**self.PLAIN, **spelled}

    def forward(self, x):
        layer, act, add, cat, flatten = self.calls.values()
        x = self.stem(x)
        x = add(x, layer(self.g, act(self, layer(self.f, x))))
        x = cat(x, act(self, layer(self.h, x)))
        return self.head(flatten(layer(self.wide, x)))


def assert_pruned_alike(model: nn.Module, twin: nn.Module, x: torch.Tensor, builder: type, residual_groups=True) -> None:
    """Remove every group of both models in one order. They offer the same groups and give the same output each time."""
    twin.load_state_dict(model.state_dict())
    pruners = [
        dp.DepthPruner(net.eval(), x.clone(), excluded={"stem", "head"}, residual_groups=residual_groups, graph_builder_cls=builder,
                       depth_importance=dp.AggregateDepthImportance(tp.importance.GroupMagnitudeImportance(p=2)),
                       width_importance=tp.importance.GroupMagnitudeImportance(p=2))
        for net in (model, twin)
    ]
    for removed in range(20):
        ours, theirs = ({s.group.label: s.group for s in p.get_pruning_groups() if math.isfinite(s.importance)} for p in pruners)
        assert ours.keys() == theirs.keys()
        if not ours:
            break
        label = min(ours)
        ours[label].prune()
        theirs[label].prune()
        torch.testing.assert_close(pruners[0].model(x.clone()), pruners[1].model(x.clone()))
    assert removed


# The part of the network, its plain form, and the same call in other words.
CALLS = {
    "self.g(input=x)": ("layer", lambda layer, x: layer(x), lambda layer, x: layer(input=x)),
    "self.relu(input=y)": ("act", lambda net, y: net.relu(y), lambda net, y: net.relu(input=y)),
    "F.relu(input=y, inplace=True)": ("act", lambda net, y: F.relu(y, inplace=True), lambda net, y: F.relu(input=y, inplace=True)),
    "torch.relu_(input=y)": ("act", lambda net, y: torch.relu_(y), lambda net, y: torch.relu_(input=y)),
    "torch.add(input=x, other=y)": ("add", lambda x, y: torch.add(x, y), lambda x, y: torch.add(input=x, other=y)),
    "x.add(other=y)": ("add", lambda x, y: x.add(y), lambda x, y: x.add(other=y)),
    "torch.cat(tensors=z, dim=1)": ("cat", lambda x, y: torch.cat([x, y], 1), lambda x, y: torch.cat(tensors=[x, y], dim=1)),
    "torch.flatten(input=x, start_dim=1)": ("flatten", lambda x: torch.flatten(x, 1), lambda x: torch.flatten(input=x, start_dim=1)),
}


@pytest.mark.parametrize("builder", BUILDERS)
@pytest.mark.parametrize("call", CALLS)
def test_a_call_with_keywords_is_pruned_like_its_plain_form(call, builder):
    torch.manual_seed(0)
    part, plain, spelled = CALLS[call]
    assert_pruned_alike(Net(**{part: spelled}), Net(**{part: plain}), torch.randn(2, 3, 4, 4), builder)


def _blend(first, /, second, third):
    """A function of the user's own whose first argument has no keyword."""
    return first + 2 * second + 3 * third


torch.fx.wrap("_blend")
FORMS = {
    "attention": (lambda x, y, z: F.scaled_dot_product_attention(query=x, key=y, value=z, is_causal=True), "x, y, z", {"is_causal": True}),
    "where": (lambda x, y, z: torch.where(condition=z, input=x, other=y), "z, x, y", {}),
    "stack": (lambda x, y, z: torch.stack(tensors=[x, y], dim=1), "[x, y]", {"dim": 1}),
    "chunk": (lambda x, y, z: torch.chunk(input=x, chunks=2, dim=1), "x", {"chunks": 2, "dim": 1}),
    "add": (lambda x, y, z: torch.add(x, other=y, alpha=2), "x, y", {"alpha": 2}),
    "sub_": (lambda x, y, z: x.sub_(other=y), "x, y", {}),
    "clamp": (lambda x, y, z: torch.clamp(input=x, min=0.0, out=y), "x", {"min": 0.0, "out": "y"}),
    "baddbmm": (lambda x, y, z: torch.baddbmm(x, batch2=y, batch1=z), "x, z, y", {}),
    "a wrapped function": (lambda x, y, z: _blend(x, third=y, second=z), "x, z, y", {}),
}


@pytest.mark.parametrize("form", FORMS)
def test_tensors_go_by_position_and_options_stay(form):
    call, positions, keywords = FORMS[form]

    class Calls(nn.Module):
        def forward(self, x, y, z):
            return call(x, y, z)

    gm = torch.fx.symbolic_trace(Calls())
    tensors_to_positions(gm)
    [node] = [node for node in gm.graph.nodes if node.op.startswith("call")]
    assert ", ".join(map(str, node.args)) == positions
    assert {name: str(value) if name == "out" else value for name, value in node.kwargs.items()} == keywords
    x, y, z = torch.randn(2, 4, 4), torch.randn(2, 4, 4), torch.rand(2, 4, 4).round().bool() if form == "where" else torch.randn(2, 4, 4)
    torch.testing.assert_close(gm(x.clone(), y.clone(), z), call(x.clone(), y.clone(), z))


class Widening(nn.Module):
    """An addition that changes the width. Its first branch ends in *in_branch*, and *after* follows the sum."""

    def __init__(self, in_branch=lambda y: y, after=lambda y: y):
        super().__init__()
        self.stem, self.f, self.g, self.head = nn.Linear(6, 4), nn.Linear(4, 8), nn.Linear(4, 8), nn.Linear(8, 3)
        self.in_branch, self.after = in_branch, after

    def forward(self, x):
        x = self.stem(x)
        return self.head(self.after(self.in_branch(self.f(x)) + self.g(x)))


@pytest.mark.parametrize("builder", BUILDERS)
@pytest.mark.parametrize("name", ["relu_", "tanh_", "sigmoid_", "neg_"])
@pytest.mark.parametrize("place", ["in_branch", "after"])
def test_an_in_place_function_offers_the_addition_group_of_its_plain_form(place, name, builder):
    in_place, plain = (
        [group.label for group in additions(make_width_pruner(
            Widening(**{place: getattr(torch, spelled)}), torch.randn(2, 6), graph_builder_cls=builder))]
        for spelled in (name, name.removesuffix("_")))
    assert in_place == plain and len(plain) == 1


# -- In-place calls on a line of their own ----------------------------------------

STATEMENTS = {
    "self.relu(y)": lambda net, y: net.relu(y),
    "F.relu(y, inplace=True)": lambda net, y: F.relu(y, inplace=True),
    "torch.tanh_(y)": lambda net, y: torch.tanh_(y),
    "y.clamp_(-0.5, 0.5)": lambda net, y: y.clamp_(-0.5, 0.5),
    "y.mul_(2)": lambda net, y: y.mul_(2),
    "y.mul_(0.5).add_(1)": lambda net, y: y.mul_(0.5).add_(1),
}


@pytest.mark.parametrize("builder", BUILDERS)
@pytest.mark.parametrize("call", STATEMENTS.values(), ids=STATEMENTS)
def test_an_in_place_call_needs_no_assignment(call, builder):
    """``self.relu(y)`` on a line of its own is pruned like ``y = self.relu(y)``."""
    def statement(net, y):
        call(net, y)
        return y

    torch.manual_seed(0)
    assert_pruned_alike(Net(act=statement), Net(act=call), torch.randn(2, 3, 4, 4), builder)


def _assign(y):
    y[:, :3] = 0.5


# A symbolic trace cannot record the assignment to a slice.
CHANGES = [pytest.param(change, builder, id=f"{name}-{builder.__name__}") for name, change, builders in (
    ("y[:, :3].mul_(2)", lambda y: y[:, :3].mul_(2), BUILDERS),
    ("y.narrow(1, 0, 3).zero_()", lambda y: y.narrow(1, 0, 3).zero_(), BUILDERS),
    ("y.view(-1).clamp_(-0.5, 0.5)", lambda y: y.view(-1).clamp_(-0.5, 0.5), BUILDERS),
    ("y[:, :3].copy_(y[:, 3:6])", lambda y: y[:, :3].copy_(y[:, 3:6]), BUILDERS),
    ("y[:, :3] = 0.5", _assign, BUILDERS[1:]),
) for builder in builders]


class Changed(nn.Module):
    """``x + g(y)``, where *change* rewrites a part of ``y = f(x)`` on a line of its own."""

    def __init__(self, change):
        super().__init__()
        self.stem, self.f, self.g, self.head = nn.Linear(6, 8), nn.Linear(8, 8), nn.Linear(8, 8), nn.Linear(8, 3)
        self.change = change

    def changed(self, x):
        y = self.f(x)
        self.change(y)
        return y

    def forward(self, x):
        x = self.stem(x)
        return self.head(x + self.g(self.changed(x)))


@pytest.mark.parametrize("change, builder", CHANGES)
def test_a_change_of_a_part_stays_when_the_layer_that_reads_it_goes(change, builder):
    """Nobody reads what the call returns, and still it is no dead code."""
    torch.manual_seed(0)
    model, x = Changed(change).eval(), torch.randn(5, 6)
    stem, head = model.stem, model.head
    expected = head(stem(x) + model.changed(stem(x))).detach()
    pruner = dp.DepthPruner(model, x.clone(), excluded={"stem", "head"}, residual_groups=False, graph_builder_cls=builder,
                            depth_importance=dp.AggregateDepthImportance(tp.importance.GroupMagnitudeImportance(p=2)),
                            width_importance=tp.importance.GroupMagnitudeImportance(p=2))
    groups = {scored.group.label: scored for scored in pruner.get_pruning_groups()}
    assert groups["f"].importance == math.inf  # without f, the line would change x, which the sum reads as well
    assert "downstream mutation through an alias" in groups["f"].group.unsupported_reason
    groups["g"].group.prune()
    torch.testing.assert_close(pruner.model(x.clone()), expected)


class Remembers(nn.Module):
    """A line of its own keeps what ``g`` reads in a buffer."""

    def __init__(self):
        super().__init__()
        self.stem, self.f, self.g, self.head = nn.Linear(6, 8), nn.Linear(8, 8), nn.Linear(8, 8), nn.Linear(8, 3)
        self.register_buffer("last", torch.zeros(5, 8))

    def forward(self, x):
        x = self.stem(x)
        y = self.f(x)
        self.last.copy_(y.detach())
        return self.head(x + self.g(y))


@pytest.mark.parametrize("builder", BUILDERS)
def test_an_update_of_a_buffer_outlives_the_layer_after_it(builder):
    torch.manual_seed(0)
    model, x = Remembers().eval(), torch.randn(5, 6)
    expected = model.f(model.stem(x)).detach()
    pruner = make_width_pruner(model, torch.randn(5, 6), residual_groups=False, graph_builder_cls=builder)
    next(group for group in dp.discover_pruning_groups(pruner) if group.label == "g").prune()
    pruner.model(x)
    torch.testing.assert_close(pruner.model.last, expected)


class Copies(nn.Module):
    """A part of ``y`` replaces the same part of ``z``, by assignment or on a line of its own."""

    def __init__(self, assigned=False):
        super().__init__()
        self.stem = nn.ModuleList([nn.Linear(6, 8), nn.Linear(6, 8)])
        self.f, self.h, self.head = nn.Linear(8, 8), nn.Linear(8, 8), nn.Linear(8, 3)
        self.assigned = assigned

    def forward(self, x):
        x, z = self.stem[0](x), self.stem[1](x)
        y = self.f(x)
        if self.assigned:
            z = torch.cat([y[:, :3], z[:, 3:]], 1)
        else:
            z[:, :3].copy_(y[:, :3])
        return self.head(self.h(x + y) + z)


@pytest.mark.parametrize("builder", BUILDERS)
def test_a_copy_into_another_tensor_reads_the_first(builder):
    """So ``f`` has two readers. The sum alone cannot do without it, and it is bypassed."""
    torch.manual_seed(0)
    assert_pruned_alike(Copies(), Copies(assigned=True), torch.randn(5, 6), builder, residual_groups=False)


def _traced(forward):
    """The graph of *forward*, a method of a module with a layer and an activation in place."""
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer, self.act = nn.Linear(4, 4), nn.ReLU(inplace=True)

    Model.forward = forward
    return torch.fx.symbolic_trace(Model())


def _reads(gm):
    return {node.name: [value.name for value in node.all_input_nodes] for node in gm.graph.nodes if node.all_input_nodes}


def test_later_lines_read_the_result_of_an_in_place_call():
    def forward(self, x):
        y = self.layer(x)
        before = y.sum()
        y.add_(1)
        y[:, :2].mul_(2)
        self.act(y)
        return before, y

    gm = _traced(forward)
    x = torch.randn(3, 4)
    expected = gm(x)
    statements_to_results(gm)
    assert _reads(gm) == {"layer": ["x"], "sum_1": ["layer"], "add_": ["layer"], "getitem": ["add_"], "mul_": ["getitem"],
                          "act": ["add_"], "output": ["sum_1", "act"]}
    torch.testing.assert_close(gm(x), expected)


def _copy_twice(y, z):
    part = y[:, 2:]
    y[:, :2].copy_(part)
    z[:, :2].copy_(part)


@pytest.mark.parametrize("lines, changes", [
    (lambda y, z: y[:, :2].mul_(2), {"mul_": {"getitem"}, "getitem": {"layer"}}),
    (lambda y, z: y.view(-1)[:3].mul_(2), {"mul_": {"getitem"}, "getitem": {"view"}, "view": {"layer"}}),
    (lambda y, z: y[:, :2].copy_(y[:, 2:]), {"copy_": {"getitem", "getitem_1"}, "getitem": {"layer"}, "getitem_1": {"layer"}}),
    (lambda y, z: y[:, :2].copy_(z.relu()), {"copy_": {"getitem"}, "getitem": {"layer"}}),
    (_copy_twice, {"copy_": {"getitem", "getitem_1"}, "getitem_1": {"layer"}, "copy__1": {"getitem_2"}, "getitem_2": {"z"}}),
    (lambda y, z: torch.broadcast_tensors(z, y)[1].mul_(2),
     {"mul_": {"getitem"}, "getitem": {"broadcast_tensors"}, "broadcast_tensors": {"layer"}}),
    (lambda y, z: y[:, :2].sum(), {}),
], ids=["a part", "a part of a view", "by another part", "by another tensor", "by a part that z reads", "one view of two", "no change"])
def test_what_only_changes_a_tensor_is_told_from_what_reads_it(lines, changes):
    def forward(self, x, z):
        y = self.layer(x)
        lines(y, z)
        return y

    assert changes_in_place(_traced(forward)) == changes


def test_a_long_chain_of_views_needs_no_recursion():
    def forward(self, x):
        part = y = self.layer(x)
        for _ in range(2 * sys.getrecursionlimit()):
            part = part[:]
        part.mul_(2)
        return y

    assert len(changes_in_place(_traced(forward))) == 2 * sys.getrecursionlimit() + 1


class Tokens(nn.Module):
    """``x + g(f(x))`` on (batch, tokens, channels). The branch reads all sizes, or the two that it needs."""

    def __init__(self, all_sizes=False):
        super().__init__()
        self.stem, self.f, self.g, self.head = nn.Linear(6, 8), nn.Linear(8, 8), nn.Linear(8, 8), nn.Linear(8, 3)
        self.all_sizes = all_sizes

    def forward(self, x):
        x = self.stem(x)
        y = self.f(x)
        if self.all_sizes:
            rows, tokens, channels = y.shape
            channels // 2
        else:
            rows, tokens = y.shape[:2]
        return self.head(x + self.g(y.reshape(rows, tokens, 8)))


@pytest.mark.parametrize("builder", BUILDERS)
def test_a_size_that_nobody_reads_does_not_hold_a_branch(builder):
    torch.manual_seed(0)
    assert_pruned_alike(Tokens(all_sizes=True), Tokens(), torch.randn(2, 5, 6), builder)


def test_only_what_computes_and_changes_nothing_is_dropped():
    def forward(self, x):
        y = self.layer(x)
        rows, _ = y.shape
        rows * 2                      # these four go
        y.size(0)
        y[:, :2]
        y.view(-1).add_(x.view(-1))   # a change, although it is read as +=
        self.act(y + 1)               # a layer
        _blend(y, y, y)               # a function of the user's own
        return y

    gm = _traced(forward)
    merge_methods_to_operators(gm)
    drop_unread_results(gm)
    assert list(_reads(gm)) == ["layer", "view", "view_1", "add_", "add", "act", "_blend", "output"]
