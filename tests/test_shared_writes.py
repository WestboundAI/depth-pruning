"""In-place calls after an edit: none writes a tensor that an earlier operation saved for the backward pass."""
from __future__ import annotations

import copy
import operator

import pytest
import torch
import torch_pruning as tp
from torch import nn
from torch.nn import functional as F

import depth_pruning as dp
from depth_pruning._types import TORCH_ACTIVATIONS
from depth_pruning.graph.addition.state import addition_context
from depth_pruning.graph.addition.validation import effects_in_rewrite_reach, rewrite_violation
from depth_pruning.graph.ops import fresh_target
from depth_pruning.graph.rewrite.delete import copy_graph, module_purity, rewire_graph
from tests.helpers.models import DropPath
from tests.helpers.pruners import BUILDERS

RESIDUAL = pytest.mark.parametrize("residual", [True, False], ids=["residual", "transform"])


def make_pruner(model, x, builder, *, excluded=("stem", "side", "head"), **options):
    magnitude = tp.importance.GroupMagnitudeImportance(p=2, group_reduction="sum", normalizer=None)
    return dp.DepthPruner(model.eval(), x, **{
        "graph_builder_cls": builder, "excluded": set(excluded), "residual_groups": False,
        "depth_importance": dp.AggregateDepthImportance(scorer=magnitude), "width_importance": magnitude, **options})


def backward(model, x):
    """The output, and the gradient of every parameter."""
    model.zero_grad(set_to_none=True)
    out = model(x)
    out.square().sum().backward()
    return out.detach(), {name: p.grad for name, p in model.named_parameters()}


def in_place_modules(model):
    return {name for name, module in model.named_modules() if getattr(module, "inplace", False)}


@BUILDERS
@pytest.mark.parametrize("order", [("conv1", "conv2"), ("conv2", "conv1")], ids="-".join)
def test_an_emptied_resnet_block_still_trains(builder, order):
    models = pytest.importorskip("torchvision.models")
    torch.manual_seed(0)
    x = torch.randn(2, 3, 32, 32)
    pruner = make_pruner(models.resnet18(num_classes=10), x, builder, excluded={"fc"})
    writing = in_place_modules(pruner.model)
    for conv in order:
        backward(pruner.model, x)
        assert in_place_modules(pruner.model) == writing & pruner.name_to_module.keys()
        [entry] = [g for g in pruner.get_pruning_groups() if g.group.label == f"layer1.1.{conv}"]
        pruner.step(groups=[entry])

    # The block's last ReLU now follows the ReLU of the block before, which has saved its output.
    assert in_place_modules(pruner.model) == writing - {"layer1.1.relu", "layer1.1.relu_call1"}
    apart = copy.deepcopy(pruner.model)
    for module in apart.modules():
        if hasattr(module, "inplace"):
            module.inplace = False
    out, grads = backward(pruner.model, x)
    expected, expected_grads = backward(apart, x)
    torch.testing.assert_close(out, expected)
    torch.testing.assert_close(grads, expected_grads)


class Residual(nn.Module):
    """``h + f(h)`` for a ``h`` that a sigmoid saves, and *rest*, which writes that sum."""

    def __init__(self, rest):
        super().__init__()
        self.stem, self.f, self.side, self.head = (nn.Linear(4, 4) for _ in range(4))
        self.act = nn.LeakyReLU(inplace=True)
        self.same, self.drop, self.drop_path, self.flat = nn.Identity(), nn.Dropout(), DropPath(), nn.Flatten()
        self.rest = rest

    def forward(self, x):
        h = torch.sigmoid(self.stem(x))
        return self.rest(self, h + self.f(h))


def read_by_the_old_name(m, y):
    z = y.mul_(2)
    return m.head(z) + m.side(y)


HANDS_ON = {
    "an identity": lambda m, y: m.same(y),
    "dropout": lambda m, y: m.drop(y),
    "a dropout call": lambda m, y: F.dropout(y, 0.5, m.training),
    "a dropout call with rate zero": lambda m, y: F.dropout(y, 0.0, m.training),
    "stochastic depth": lambda m, y: m.drop_path(y),
    "nn.Flatten": lambda m, y: m.flat(y),
}
"""What returns its input itself in evaluation mode."""

WRITES = {
    "module": lambda m, y: m.head(m.act(y)),
    "keyword": lambda m, y: m.head(F.relu(y, inplace=True)),
    "function": lambda m, y: m.head(torch.sigmoid_(y)),
    "functional": lambda m, y: m.head(F.leaky_relu_(y, 0.2)),
    "method": lambda m, y: m.head(y.clamp_(max=0.5)),
    "operator": lambda m, y: m.head(operator.imul(y, 3)),
    "through a view": lambda m, y: m.head(m.act(y.view(-1, 2)).view(-1, 4)),
    "twice": lambda m, y: m.head(m.act(y.add_(1)).mul(y)),
    "read by the old name": read_by_the_old_name,
    "before a view of two": lambda m, y: m.head(torch.broadcast_tensors(m.act(y), y.new_ones(3, 4))[0]),
    **{f"after {name}": lambda m, y, layer=layer: m.head(m.act(layer(m, y))) for name, layer in HANDS_ON.items()},
}


@BUILDERS
@RESIDUAL
@pytest.mark.parametrize("write", WRITES)
def test_a_write_after_a_removed_layer_returns_a_new_tensor(builder, residual, write):
    torch.manual_seed(0)
    model, x = Residual(WRITES[write]).eval(), torch.randn(3, 4)
    reference = copy.deepcopy(model)
    pruner = make_pruner(model, x, builder, residual_groups=residual)
    [group] = dp.discover_pruning_groups(pruner)
    group.prune()
    out, grads = backward(pruner.model, x)

    expected = reference.rest(reference, torch.sigmoid(reference.stem(x)).clone())
    expected.square().sum().backward()
    torch.testing.assert_close(out, expected.detach())
    torch.testing.assert_close(grads, {name: reference.get_parameter(name).grad for name in grads})


class Block(nn.Module):
    """A residual block that *add* sums and *end* finishes."""

    def __init__(self, add, end):
        super().__init__()
        self.f, self.act = nn.Linear(4, 4), nn.ReLU(inplace=True)
        self.same, self.drop, self.drop_path, self.flat = nn.Identity(), nn.Dropout(), DropPath(), nn.Flatten()
        self.add, self.end = add, end

    def forward(self, x):
        return self.end(self, self.add(self.f(x), x))


SUMS = {"y + x": operator.add, "y += x": operator.iadd, "y.add_(x)": lambda y, x: y.add_(x)}
ENDS = {
    **HANDS_ON,
    "a ReLU, then dropout": lambda m, y: m.drop(m.act(y)),
    "dropout, then a ReLU": lambda m, y: m.act(m.drop(y)),
}


@BUILDERS
@pytest.mark.parametrize("add", SUMS)
@pytest.mark.parametrize("end", ENDS)
def test_a_block_that_writes_its_sum_is_one_branch(builder, add, end):
    """What reads the block's output reads the written sum too, but only through that output."""
    torch.manual_seed(0)
    x = torch.randn(3, 4)
    model = nn.Sequential(nn.Linear(4, 4), nn.Sigmoid(), *(Block(SUMS[add], ENDS[end]) for _ in range(2)),
                          nn.Linear(4, 4)).eval()
    reference = copy.deepcopy(model)
    pruner = make_pruner(model, x, builder, excluded={"0", "4"}, residual_groups=True)
    groups = dp.discover_pruning_groups(pruner)
    assert [group.label for group in groups] == ["addition[2.f]", "addition[3.f]"]

    groups[0].prune()
    reference[2] = nn.Identity()
    out, grads = backward(pruner.model, x)
    expected, expected_grads = backward(reference, x)
    torch.testing.assert_close(out, expected)
    torch.testing.assert_close(grads, expected_grads)


@BUILDERS
def test_a_new_reader_before_a_write_counts_too(builder):
    """``side`` reads and saves ``h`` once ``f`` is gone. The write after it is where it was before."""
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem, self.f, self.side, self.head = (nn.Linear(4, 4) for _ in range(4))

        def forward(self, x):
            h = self.stem(x)
            y = self.side(self.f(x) + h)
            return self.head(y + torch.relu_(h))

    torch.manual_seed(0)
    x = torch.randn(3, 4)
    pruner = make_pruner(Model(), x, builder)
    backward(pruner.model, x)
    [group] = dp.discover_pruning_groups(pruner)
    group.prune()
    backward(pruner.model, x)


@BUILDERS
@pytest.mark.parametrize("layer", [lambda m, y: y, *HANDS_ON.values()], ids=["nothing", *HANDS_ON])
def test_a_write_that_a_later_read_would_see_is_refused(builder, layer):
    """Without ``f``, the write behind *layer* would change what ``side`` reads."""
    class Model(Residual):
        def forward(self, x):
            h = torch.sigmoid(self.stem(x))
            return self.head(layer(self, h + self.f(h)).mul_(2)) + self.side(h)

    pruner = make_pruner(Model(None), torch.randn(3, 4), builder)
    [group] = dp.discover_pruning_groups(pruner)
    with pytest.raises(ValueError, match="observable downstream mutation through an alias"):
        group.prune()


@BUILDERS
@pytest.mark.parametrize("read_later", [True, False], ids=["read-later", "not-read-later"])
def test_layers_that_go_together_are_checked_together(builder, read_later):
    """The view between ``f`` and its activation stays. Without both of them, it connects ``h`` to the write."""
    class Model(Residual):
        def forward(self, x):
            h = torch.sigmoid(self.stem(x))
            y = self.act(self.f(h).view(-1, 2)).view(-1, 4)
            return self.head(y.mul_(2)) + self.side(h if read_later else x)

    torch.manual_seed(0)
    model, x = Model(None), torch.randn(3, 4)
    model.act = nn.LeakyReLU()
    reference = copy.deepcopy(model)
    pruner = make_pruner(model, x, builder)
    [group] = dp.discover_pruning_groups(pruner)
    if read_later:
        with pytest.raises(ValueError, match="observable downstream mutation through an alias"):
            group.prune()
        return
    group.prune()
    out, grads = backward(pruner.model, x)
    expected = reference.head(2 * torch.sigmoid(reference.stem(x))) + reference.side(x)
    expected.square().sum().backward()
    torch.testing.assert_close(out, expected.detach())
    torch.testing.assert_close(grads, {name: reference.get_parameter(name).grad for name in grads})


def list_read_after_the_write(m, h):
    pair = torch.broadcast_tensors(m.side(h), h.new_ones(3, 4))
    return m.head(m.f(h).mul_(2)) + torch.stack(pair).sum(0)


EDITS = {
    "read after the write": (
        "f", False, lambda m, h: m.head(m.f(h).mul_(2)) + torch.tanh(m.side(h))),
    "handed on after the write": (
        "f side", False, lambda m, h: m.head(m.f(h).mul_(2)) + torch.tanh(m.side(h))),
    "handed on in a list with another": ("f side", False, list_read_after_the_write),
    "handed on before the write": (
        "f side", True, lambda m, h: torch.tanh(m.side(h)) + m.head(m.f(h).mul_(2))),
    "the result of the write handed on": (
        "f head", True, lambda m, h: torch.tanh(m.side(h)) + m.head(m.f(h).mul_(2))),
    "another write goes too": (
        "f act side", True, lambda m, h: torch.tanh(m.side(h)) + m.head(m.act(m.f(h)).mul_(2))),
    "an identity goes, its tensor stays": (
        "f same side", True, lambda m, h: torch.tanh(m.side(h)) + m.head(m.same(torch.relu(m.f(h))).mul_(2))),
    "only a shape is read after the write": (
        "f side", True, lambda m, h: (torch.tanh(m.side(h)) + m.head(m.f(h).mul_(2))).view(h.shape)),
    "a concatenation loses an operand": (
        "f side head", True, lambda m, h: torch.cat([m.head(h), torch.tanh(m.side(h)), m.f(h).mul_(2)], 1)),
}
"""Layers that one edit removes, whether the write then reaches the same readers as before, and the model."""


@BUILDERS
@pytest.mark.parametrize("layers, safe, rest", EDITS.values(), ids=EDITS)
def test_an_edit_is_safe_if_every_node_sees_the_same_writes(builder, layers, safe, rest):
    """Without ``f``, the write behind it reaches ``h``."""
    class Model(Residual):
        def forward(self, x):
            return rest(self, torch.sigmoid(self.stem(x)))

    pruner = make_pruner(Model(None), torch.randn(3, 4), builder)
    storage, edited = addition_context(pruner), copy_graph(pruner.model.graph)
    rewire_graph(edited, layers.split(), is_impure_node=module_purity(pruner.model))
    assert (rewrite_violation(storage, edited) == "") is safe
    assert storage.operations.keys() <= set(pruner.model.graph.nodes)   # nothing keeps the copy alive


@pytest.mark.parametrize("read, in_reach", [
    (lambda m, y: torch.tanh(y), False),
    (lambda m, y: m.same(y), True),
    (lambda m, y: torch.cat(torch.broadcast_tensors(y, y.new_ones(1)), 1), True),
], ids=["a function", "a layer", "a merge that reads it in a list"])
def test_a_write_is_checked_if_a_layer_or_merge_read_its_tensor_before(read, in_reach):
    """Removing a layer or a merge replaces only what a layer or a merge has read."""
    class Model(Residual):
        def forward(self, x):
            y = torch.tanh(x)
            return self.head(torch.tanh(x)), read(self, y), y.mul_(2)

    storage = addition_context(make_pruner(Model(None), torch.randn(3, 4), dp.GraphBuilder))
    assert effects_in_rewrite_reach(storage) is in_reach


class Gain(nn.Module):
    """An activation with a weight, so that all its calls share one module."""

    def __init__(self):
        super().__init__()
        self.gain, self.inplace = nn.Parameter(torch.tensor(2.0)), True

    def forward(self, x):
        return x.mul_(self.gain) if self.inplace else x * self.gain


def view_of_the_sum(m, y):
    v = y.view(-1, 2)
    return m.head(y.mul_(2)) + m.side(v.view(-1, 4))


def list_with_the_sum(m, y):
    pair = torch.broadcast_tensors(y, y.new_ones(3, 4))
    return m.head(y.mul_(2)) + m.side(torch.stack(pair).sum(0))


def view_at_another_call(m, y):
    z = m.side(m.act(y))
    v = z.view(-1, 2)
    return m.head(m.act(z)) + v.view(-1, 4)


@BUILDERS
@pytest.mark.parametrize("rest", [view_of_the_sum, list_with_the_sum, view_at_another_call])
def test_a_write_that_another_view_shows_stays_in_place(builder, rest):
    torch.manual_seed(0)
    model, x = Residual(rest), torch.randn(3, 4)
    model.act = Gain()
    reference = copy.deepcopy(model)
    pruner = make_pruner(model, x, builder, act_types=TORCH_ACTIVATIONS | {Gain})
    [group] = dp.discover_pruning_groups(pruner)
    group.prune()
    with torch.no_grad():
        torch.testing.assert_close(pruner.model(x), rest(reference, torch.sigmoid(reference.stem(x))))


def test_a_write_without_a_variant_stays_in_place():
    torch.manual_seed(0)
    model, x = Residual(lambda m, y: m.head(torch.cat([2 * y], out=y))), torch.randn(3, 4)
    pruner = make_pruner(model, x, dp.GraphBuilder, residual_groups=True)
    [group] = dp.discover_pruning_groups(pruner)
    group.prune()
    with torch.no_grad():
        torch.testing.assert_close(pruner.model(x), model.head(2 * torch.sigmoid(model.stem(x))))


def test_an_update_of_a_buffer_stays_in_place():
    """Only ``torch.export`` keeps such an update: a symbolic trace runs it once, while it traces."""
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.f, self.side, self.head = (nn.Linear(4, 4) for _ in range(3))
            self.register_buffer("state", torch.ones(3, 4))

        def forward(self, x):
            y = self.side(self.f(self.state))
            return self.head(x + y + self.state.mul_(2))

    torch.manual_seed(0)
    x = torch.randn(3, 4)
    pruner = make_pruner(Model(), x, dp.DynamoGraphBuilder, excluded=("side", "head"))
    [group] = dp.discover_pruning_groups(pruner)
    group.prune()   # now side reads the buffer, before the update
    before = pruner.model.state.clone()
    with torch.no_grad():
        pruner.model(x)
    torch.testing.assert_close(pruner.model.state, 2 * before)


@BUILDERS
@pytest.mark.parametrize("write", ["module", "method"])
def test_a_trial_puts_the_write_back(builder, write):
    torch.manual_seed(0)
    x = torch.randn(3, 4)
    pruner = make_pruner(Residual(WRITES[write]), x, builder)
    writing, code = in_place_modules(pruner.model), pruner.model.code
    [group] = dp.discover_pruning_groups(pruner)
    during = group.trial(lambda model: (in_place_modules(model), model.code))
    assert during[0] == (writing - {"act"} if write == "module" else writing) and during[1] != code
    assert (in_place_modules(pruner.model), pruner.model.code) == (writing, code)


def test_fresh_target_pairs_only_calls_with_the_same_result():
    def relu_(x):
        return x

    aten = torch.ops.aten
    pairs = {"relu_": "relu", torch.relu_: torch.relu, F.elu_: F.elu, operator.iadd: operator.add,
             aten.relu_.default: aten.relu.default, aten.add_.Tensor: aten.add.Tensor}
    # aten.pow.Scalar raises a number to a tensor, and bernoulli reads probabilities from its input.
    alone = [aten.pow_.Scalar, "bernoulli_", torch.bernoulli, aten.bernoulli_.float, "requires_grad_", "copy_",
             operator.setitem, relu_, "relu", torch.relu, operator.add, aten.relu.default]
    assert {target: fresh_target(target) for target in pairs} == pairs
    assert [fresh_target(target) for target in alone] == [None] * len(alone)
