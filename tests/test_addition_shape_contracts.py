"""Width-changing additions behind pooling, upsampling and unflatten.

Such a removal narrows the layers around the addition, then analyses the model
again before it splices the branch out. Every shape has to be proven anew
there: by the operation's contract, or by export's record of it while what it
reads is as it was. What will not be proven is refused before the cut.
"""
from __future__ import annotations

import itertools
import math

import pytest
import sympy as sp
import torch
import torch_pruning as tp
from torch import nn
from torch.fx import Graph, GraphModule, Tracer, wrap

import depth_pruning as dp
from depth_pruning.graph.addition.adapters import Operation
from depth_pruning.graph.addition.context import GraphContext
from depth_pruning.graph.addition.state import addition_context
from depth_pruning.pruning.roots import addition as addition_root
from tests.helpers.pruners import BUILDERS, additions

F = nn.functional
IMAGE = torch.randn(2, 3, 8, 8, generator=torch.Generator().manual_seed(0))
DYNAMIC = {"graph_builder_cls": dp.DynamoGraphBuilder,
           "dynamic_shapes": (dict.fromkeys((0, 2, 3), torch.export.Dim.AUTO),)}

OPERATIONS = {
    "max_pool2d": lambda x: F.max_pool2d(x, 2),
    "max_pool2d, ceil": lambda x: F.max_pool2d(x, 3, 2, ceil_mode=True),
    "avg_pool2d": lambda x: F.avg_pool2d(x, 3, 1, 1),
    "adaptive_avg_pool2d": lambda x: F.adaptive_avg_pool2d(x, 6),
    "MaxPool2d": nn.MaxPool2d(3, 1, 1),
    "interpolate, scale": lambda x: F.interpolate(x, scale_factor=2),
    "interpolate, size": lambda x: F.interpolate(x, size=(9, 10), mode="bilinear"),
    "Upsample": nn.Upsample(scale_factor=2.0),
    "unflatten": lambda x: x.flatten(2).unflatten(2, (8, 8)),
    "Unflatten": nn.Sequential(nn.Flatten(2), nn.Unflatten(2, (8, 8))),
    "pad": lambda x: F.pad(x, (1, 1, 1, 1)),  # no contract: only export's record proves its shape
}


class Siblings(nn.Module):
    """``f(x) + g(x)`` changes the width. *operation* makes x, or stands *above* the layer that does."""

    def __init__(self, operation, where, before, after):
        super().__init__()
        self.operation, self.where = operation, where
        self.stem = nn.Conv2d(3, before, 3, padding=1)
        self.neck = nn.Conv2d(before, before, 3, padding=1)
        self.f, self.g = nn.Conv2d(before, after, 1), nn.Conv2d(before, after, 1)
        self.head = nn.Conv2d(after, 4, 1)

    def forward(self, image):
        x = self.stem(image).relu()
        x = self.neck(self.operation(x) if self.where == "above" else x).relu()
        x = self.operation(x) if self.where == "next" else x
        return self.head((self.f(x) + self.g(x)).relu()).mean((2, 3))


def _pruner(model, x=IMAGE, builder=dp.DynamoGraphBuilder, **kwargs) -> dp.DepthPruner:
    """A pruner that ranks layers and channels by the magnitude of their weights."""
    magnitude = tp.importance.GroupMagnitudeImportance(group_reduction="sum", normalizer=None)
    kwargs.setdefault("graph_builder_cls", builder)
    kwargs.setdefault("width_importance", magnitude)
    return dp.DepthPruner(model.eval(), x, depth_importance=dp.AggregateDepthImportance(scorer=magnitude), **kwargs)


def _scored(pruner) -> dict[str, dp.ScoredGroup]:
    return {item.group.label: item for item in pruner.get_pruning_groups()}


def _prune_as_tried(pruner, item, x=IMAGE) -> None:
    """Remove a ranked group, and check that the model then gives what its trial measured."""
    assert math.isfinite(item.importance), item.group.unsupported_reason
    trial = item.group.trial(lambda model: model(x).clone())
    assert trial is not None, item.group.unsupported_reason
    item.group.prune()
    assert torch.equal(pruner.model(x), trial)


# -- Each operation before an addition --------------------------------------------

WIDTHS = pytest.mark.parametrize("before, after", [(12, 8), (8, 12)], ids=["narrow", "widen"])
PLACES = pytest.mark.parametrize("where", ["above", "next"])


def _refusal(name, where, before, after, builder) -> str | None:
    """Why a case has to be refused, or None when the addition has to be removable."""
    if builder is dp.GraphBuilder and name in ("max_pool2d, ceil", "pad"):
        return "unknown replacement tensor contract"  # a symbolic trace knows no sizes, and has no record
    if where == "next" and before > after and name in ("unflatten", "Unflatten", "pad"):
        return "Unsupported width propagation through"  # nothing says that these keep the channels apart
    return None


@BUILDERS
@WIDTHS
@PLACES
@pytest.mark.parametrize("name", OPERATIONS)
def test_an_addition_is_removed_as_its_trial_measured_or_not_offered(name, where, before, after, builder):
    torch.manual_seed(0)
    pruner = _pruner(Siblings(OPERATIONS[name], where, before, after), builder=builder)
    ranked = _scored(pruner)
    refusal = _refusal(name, where, before, after, builder)
    if refusal is None:
        _prune_as_tried(pruner, ranked["addition[g]"])
    else:
        assert "addition[g]" not in ranked and {"f", "g"} <= ranked.keys()  # its layers stay available
        assert [refusal in rejection.reason for rejection in pruner.addition_diagnostics] == [True]


@pytest.mark.parametrize("name", ["max_pool2d", "interpolate, scale", "unflatten", "pad"])
def test_a_step_removes_the_addition_that_ranks_first(name):
    torch.manual_seed(0)
    model = Siblings(OPERATIONS[name], "above", 12, 8)
    with torch.no_grad():
        for layer in (model.f, model.g):
            layer.weight.mul_(1e-3)
    pruner = _pruner(model, excluded={"stem", "head"})
    assert pruner.get_pruning_groups()[0].group.label == "addition[g]"
    pruner.step(1)
    assert not hasattr(pruner.model, "f") and pruner.model.neck.out_channels == 8


def test_removals_follow_each_other_behind_an_operation_on_record():
    class Chain(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem, self.neck = nn.Conv2d(3, 8, 1), nn.Conv2d(8, 8, 1)
            self.a, self.b = nn.Conv2d(8, 12, 1), nn.Conv2d(8, 12, 1)
            self.c, self.d = nn.Conv2d(12, 6, 1), nn.Conv2d(12, 6, 1)
            self.head = nn.Conv2d(6, 4, 1)

        def forward(self, image):
            x = self.neck(F.pad(self.stem(image), (1, 1, 1, 1))).relu()
            x = (self.a(x) + self.b(x)).relu()
            return self.head((self.c(x) + self.d(x)).relu())

    torch.manual_seed(0)
    pruner = _pruner(Chain())
    for label in ("addition[b]", "addition[d]"):
        _prune_as_tried(pruner, _scored(pruner)[label])


@pytest.mark.parametrize("shrink", [
    lambda x: F.max_pool2d(F.max_pool2d(x, 2), 2),
    lambda x: F.max_pool2d(x, 3, 2, ceil_mode=True),
    lambda x: x[:, :, ::2, ::2],
], ids=["pool twice", "pool, ceil", "slice"])
def test_dynamic_sizes_compare_equal_as_export_writes_them(shrink):
    """Export simplifies the sizes that the branch is resized to, so its own record of *x* has to be used beside them."""
    class Resized(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem, self.f, self.head = nn.Conv2d(3, 8, 1), nn.Conv2d(8, 8, 1), nn.Conv2d(8, 4, 1)

        def forward(self, image):
            x = shrink(self.stem(image).relu())
            return self.head((x + F.interpolate(self.f(F.avg_pool2d(x, 2)), size=x.shape[2:])).relu()).mean((2, 3))

    torch.manual_seed(0)
    pruner = _pruner(Resized(), **DYNAMIC)
    _prune_as_tried(pruner, _scored(pruner)["addition[f]"])


# -- The contracts against PyTorch --------------------------------------------------

class BufferTracer(Tracer):
    """Records what is done to a buffer, instead of doing it."""

    proxy_buffer_attributes = True


class Call(nn.Module):
    """*call* on the input, whose sizes the analysis knows only as symbols, or on a buffer of known sizes."""

    def __init__(self, call, x, known):
        super().__init__()
        self.call, self.known = call, known
        self.register_buffer("x", x)

    def forward(self, x):
        return self.call(self.x if self.known else x)


def _contract(call, x, known, policy=dp.AdditionPolicy.standard()):
    """The shape that the analysis gives ``call(x)``, with the sizes of *x* put in; None when it gives none."""
    model = Call(call, x, known)
    graph = BufferTracer().trace(model)
    ctx = GraphContext(GraphModule(model, graph), policy, example_inputs=x)
    [result] = next(node for node in ctx.graph.nodes if node.op == "output").all_input_nodes
    assert result.op.startswith("call")
    contract = ctx.contract(result)
    given = next(node for node in ctx.graph.nodes if node.op == "placeholder")
    sizes = dict(zip(ctx.contract(given).shape, x.shape))
    return None if contract is None else tuple(int(sp.sympify(size).subs(sizes)) for size in contract.shape)


def _check(call, x, *, symbolic=True):
    """The analysis agrees with PyTorch on known sizes, and on symbolic ones when they can be *symbolic*."""
    expected = tuple(call(x).shape)
    assert _contract(call, x, known=True) == expected
    assert _contract(call, x, known=False) == (expected if symbolic else None)


@pytest.mark.parametrize("ceil", [False, True])
@pytest.mark.parametrize("pool", [F.max_pool2d, F.avg_pool2d])
def test_pooling_contracts_match_pytorch(pool, ceil):
    checked = 0
    for size, kernel, stride, padding in itertools.product((5, 6, 9), (1, 2, 3), (None, 1, 2, 4), (0, 1)):
        if 2 * padding > kernel:
            continue
        x = torch.zeros(1, 2, size, size + 1)
        _check(lambda x: pool(x, kernel, stride, padding, ceil_mode=ceil), x, symbolic=not ceil)
        checked += 1
    assert checked == 60


@pytest.mark.parametrize("call, shape", [
    (lambda x: F.max_pool2d(x, 2, dilation=2), (1, 2, 9, 8)),
    (lambda x: F.max_pool2d(x, (3, 2), (2, 1), (1, 0)), (1, 2, 9, 8)),
    (lambda x: F.max_pool2d(x, [3], [2]), (1, 2, 9, 8)),
    (lambda x: F.max_pool1d(x, 2), (1, 2, 9)),
    (lambda x: F.avg_pool1d(x, 3, 2), (1, 2, 9)),
    (lambda x: F.avg_pool3d(x, 2), (1, 2, 5, 6, 7)),
    (lambda x: F.max_pool2d(x, 2), (2, 9, 8)),  # one image without a batch axis
    (lambda x: F.adaptive_avg_pool2d(x, 3), (1, 2, 9, 8)),
    (lambda x: F.adaptive_avg_pool2d(x, (None, 3)), (1, 2, 9, 8)),
    (lambda x: torch.avg_pool1d(x, 2), (1, 2, 9)),
    (lambda x: F.interpolate(x, 5), (1, 2, 9, 8)),
    (lambda x: F.interpolate(x, size=(5, 6), mode="bicubic"), (1, 2, 9, 8)),
    (lambda x: F.interpolate(x, size=x.shape[2:]), (1, 2, 9, 8)),
    (lambda x: F.interpolate(x, scale_factor=(2, 3), mode="bilinear"), (1, 2, 9, 8)),
    (lambda x: F.interpolate(x, scale_factor=2), (1, 2, 9)),
    (lambda x: F.interpolate(x, scale_factor=2, mode="trilinear"), (1, 2, 5, 6, 7)),
    (lambda x: x.unflatten(1, (2, 3)), (1, 6, 4)),
    (lambda x: x.unflatten(dim=-2, sizes=(-1, 3)), (1, 6, 4)),
    (lambda x: torch.unflatten(x, 1, (3, -1, 1)), (1, 6, 4)),
])
def test_contracts_match_pytorch(call, shape):
    _check(call, torch.zeros(shape))


@pytest.mark.parametrize("module", [
    nn.MaxPool2d(3, 2, 1), nn.MaxPool2d(2, dilation=2), nn.AvgPool2d(2), nn.AdaptiveAvgPool2d((None, 3)),
    nn.Upsample(scale_factor=2), nn.Upsample(size=(5, 6), mode="bilinear"), nn.UpsamplingNearest2d(scale_factor=3),
    nn.Unflatten(1, (2, 3)), nn.Unflatten(1, torch.Size((3, -1))),
], ids=repr)
def test_module_contracts_match_pytorch(module):
    _check(module, torch.zeros(1, 6, 9, 8))


@pytest.mark.parametrize("scale", [0.5, 1.3, 0.7, 1.1])
def test_a_fractional_scale_needs_a_known_size(scale):
    for size in range(4, 24):  # 0.7 * 10 is 7 as a float, though the float 0.7 is below 7/10
        _check(lambda x: F.interpolate(x, scale_factor=scale), torch.zeros(1, 2, size, 10), symbolic=False)


@pytest.mark.parametrize("item", [0, 1])
def test_pooling_that_also_returns_indices_gives_a_pair(item):
    class Item(nn.Module):
        def __init__(self):
            super().__init__()
            self.pool = nn.MaxPool2d(2, return_indices=True)

        def forward(self, x):
            return self.pool(x)[item]

    _check(Item(), torch.zeros(1, 2, 8, 6))


@wrap
def interpolate(x, size):
    """A user's own function, under a name that PyTorch uses too."""
    return x.sum((2, 3))


@wrap
def opaque_stride(x):
    return 1


def test_what_the_analysis_cannot_read_has_no_contract():
    x = torch.zeros(1, 2, 8, 6)
    known_kind = dp.AdditionPolicy.standard().with_operation(
        lambda node, ctx: Operation("pool") if node.target is interpolate else None)
    for policy in (dp.AdditionPolicy.standard(), known_kind):
        assert _contract(lambda x: interpolate(x, 4), x, known=True, policy=policy) is None
    # A stride computed in the graph is unknown. Left out, it would be the kernel's size.
    assert _contract(lambda x: F.max_pool2d(x, 2, opaque_stride(x)), x, known=True) is None
    assert _contract(lambda x: F.max_pool2d(x, 2, None), x, known=True) == (1, 2, 4, 3)
    # An adapter that declares its own contract decides alone.
    unproven = dp.AdditionPolicy.standard().with_operation(
        lambda node, ctx: Operation(contract=lambda node, ctx: None) if node.target is F.interpolate else None)
    assert _contract(lambda x: F.interpolate(x, 4), x, known=True) == (1, 2, 4, 4)
    assert _contract(lambda x: F.interpolate(x, 4), x, known=True, policy=unproven) is None


@pytest.mark.parametrize("sizes", [(2, 4), (4, -1)])
def test_an_unflatten_that_cannot_hold_its_axis_has_no_contract(sizes):
    graph = Graph()
    x = graph.get_attr("x")
    node = graph.call_method("unflatten", (x, 1, sizes))
    graph.output(node)
    root = nn.Module()
    for width, expected in ((8, (1, *sizes[:1], 8 // sizes[0], 5)), (6, None)):
        root.register_buffer("x", torch.zeros(1, width, 5))
        contract = GraphContext(GraphModule(root, graph), dp.AdditionPolicy.standard()).contract(node)
        assert (contract and contract.shape) == expected


@pytest.mark.parametrize("call", [nn.Unflatten(1, (8, 1)), lambda x: x.unflatten(1, (8, 1))], ids=["module", "method"])
def test_a_write_through_an_unflatten_reaches_its_input(call):
    class Written(nn.Module):
        """``x + f(y)``, where y is a view of x that an in-place ReLU rectifies."""

        def __init__(self):
            super().__init__()
            self.call = call
            self.stem, self.f, self.head = nn.Linear(6, 8), nn.Linear(1, 1), nn.Linear(8, 3)
            self.act = nn.ReLU(inplace=True)

        def forward(self, x):
            x = self.stem(x)
            return self.head(x + self.f(self.act(self.call(x))).flatten(1))

    pruner = _pruner(Written(), torch.randn(4, 6), dp.GraphBuilder, excluded={"head"})
    assert not additions(pruner)
    assert [rejection.reason for rejection in pruner.addition_diagnostics] == [
        "act writes storage outside the removable region"]


# -- What the cut will leave unproven -------------------------------------------------

@BUILDERS
@WIDTHS
@PLACES
@pytest.mark.parametrize("name", ["max_pool2d", "Upsample"])
def test_the_analysis_after_the_cut_is_the_one_foreseen(name, where, before, after, builder, monkeypatch):
    torch.manual_seed(0)
    pruner = _pruner(Siblings(OPERATIONS[name], where, before, after), builder=builder)
    [group] = additions(pruner)
    plan = group.root_spec.plan_width(pruner.width_importance)
    ctx, end = addition_context(pruner), group.root_spec.spec.end_node
    foreseen = ctx.after_width_edit({(a.module, a.direction): a.indices for a in plan.actions}, ctx.by_name[end])
    foreseen = {name: foreseen.contract(node) for name, node in foreseen.by_name.items()}
    known = {name: ctx.contract(node) for name, node in ctx.by_name.items()}
    live = []
    validate = addition_root.validate

    def observed(proposal, ctx, **kwargs):
        live.append({name: ctx.contract(node) for name, node in ctx.by_name.items()})
        return validate(proposal, ctx, **kwargs)

    monkeypatch.setattr(addition_root, "validate", observed)
    group.prune()
    upto = list(known).index(end) + 1
    shapes = [[contract and contract.shape for contract in list(contracts.values())[:upto]]
              for contracts in (known, foreseen, live[0], live[-1])]
    assert shapes[0] == shapes[2] and shapes[1] == shapes[3] and shapes[0] != shapes[1]


def test_a_shape_that_the_cut_would_lose_is_refused_before_it():
    """In ceil mode a pool's size is proven only for a known input, and export's record only for the old width."""
    torch.manual_seed(0)
    pruner = _pruner(Siblings(OPERATIONS["max_pool2d, ceil"], "next", 12, 8), **DYNAMIC)
    assert {"f", "g"} <= _scored(pruner).keys()
    assert [rejection.reason for rejection in pruner.addition_diagnostics] == [
        "No valid addition width alignment: Unproven tensor shape after the width edit: max_pool2d_default"]
    torch.manual_seed(0)
    pruner = _pruner(Siblings(OPERATIONS["max_pool2d, ceil"], "above", 12, 8), **DYNAMIC)
    _prune_as_tried(pruner, _scored(pruner)["addition[g]"])  # the cut does not reach the pool


class TwoArms(nn.Module):
    """``f(x) + g(x)`` behind a concat of a plain arm and an arm that is pooled in ceil mode."""

    def __init__(self):
        super().__init__()
        self.plain, self.pooled = nn.Conv2d(3, 8, 1), nn.Conv2d(3, 8, 1)
        self.f, self.g = nn.Conv2d(16, 12, 1), nn.Conv2d(16, 12, 1)
        self.head = nn.Conv2d(12, 4, 1)

    def forward(self, image):
        pooled = F.max_pool2d(self.pooled(image), 3, 2, 1, ceil_mode=True)
        x = torch.cat([F.interpolate(self.plain(image), size=pooled.shape[2:]), pooled], 1)
        return self.head((self.f(x) + self.g(x)).relu()).mean((2, 3))


class Quiet:
    """Width scores that are lowest on *channels*."""

    def __init__(self, channels):
        self.channels = channels

    def __call__(self, group):
        scores = torch.ones(len(group[0].idxs))
        scores[self.channels] = 0.1
        return scores


def test_channels_that_reach_an_unprovable_shape_score_inf():
    torch.manual_seed(0)
    model = TwoArms()
    pruner = _pruner(model, width_importance=Quiet(slice(12, 16)), **DYNAMIC)
    before = {name: value.clone() for name, value in pruner.model.state_dict().items()}
    item = _scored(pruner)["addition[g]"]
    assert item.importance == math.inf
    assert item.group.unsupported_reason == "Unproven tensor shape after the width edit: max_pool2d_default"
    for group in (item.group, *additions(pruner)):  # ranked, and never ranked
        with pytest.raises(ValueError, match="max_pool2d_default"):
            group.prune()
    assert all(torch.equal(value, before[name]) for name, value in pruner.model.state_dict().items())
    pruner.width_importance = Quiet(slice(0, 4))  # channels of the plain arm
    pruner.invalidate_selections()
    _prune_as_tried(pruner, _scored(pruner)["addition[g]"])
    assert (pruner.model.plain.out_channels, pruner.model.pooled.out_channels) == (4, 8)


# -- What the model's metadata keeps ---------------------------------------------------

def test_ranks_outlive_the_cut_in_an_exported_graph():
    """A dense branch on the last axis is found by its rank, which an export has only on record."""
    class Tokens(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem = nn.Linear(6, 12)
            self.f, self.g = nn.Linear(12, 8), nn.Linear(12, 8)
            self.a, self.b = nn.Linear(8, 5), nn.Linear(8, 7)
            self.join, self.tail = nn.Linear(12, 9), nn.Linear(9, 3)

        def forward(self, tokens):
            x = self.stem(tokens).relu()
            x = (self.f(x) + self.g(x)).relu()
            return self.tail(self.join(torch.cat([self.a(x), self.b(x)], dim=2)).relu())

    torch.manual_seed(0)
    x = torch.randn(2, 4, 6)
    pruner = _pruner(Tokens(), x, excluded={"tail"})
    for label in ("addition[g]", "a"):
        _prune_as_tried(pruner, _scored(pruner)[label], x)


@BUILDERS
def test_recorded_sizes_do_not_outlive_the_cut(builder):
    """The cut leaves *stem* as the layer that a view splits into heads, which the old sizes would hide."""
    class Heads(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem, self.query = nn.Linear(6, 12), nn.Linear(6, 8)
            self.f, self.g = nn.Linear(12, 8), nn.Linear(12, 8)
            self.tail, self.readout = nn.Linear(8, 3), nn.Linear(8, 3)

        def forward(self, tokens):
            b, s, _ = tokens.shape
            q = self.query(tokens).view(b, s, 2, 4).softmax(-1).reshape(b, s, 8)
            x = self.stem(tokens)
            x = (self.f(x) + self.g(x)).view(b, s, 2, 4).softmax(-1).reshape(b, s, 8)
            return self.tail(x) + self.readout(q)

    torch.manual_seed(0)
    x = torch.randn(2, 5, 6)
    pruner = _pruner(Heads(), x, builder, excluded={"tail", "readout"})
    ranked = _scored(pruner)
    assert math.isfinite(ranked["stem"].importance)
    _prune_as_tried(pruner, ranked["addition[g]"], x)
    stem = _scored(pruner)["stem"]
    assert stem.importance == math.inf and "splits into 2 × 4" in stem.group.unsupported_reason
