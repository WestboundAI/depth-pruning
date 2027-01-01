"""After a width edit every layer reads the channels that it read before, or the edit is refused.

The layer g narrows the 12 channels of f by 4. Once g is gone, f loses the 4
that a fixed scorer rates lowest. A side layer reads f as well, behind calls
that take, move or mix channels. Where the removal is offered, the result
must be that of the full model with zeros in place of the lost channels.
Where the side layer would read other channels, or lose the weights of
others, the removal is refused, because no error would tell.
"""

from __future__ import annotations

import copy
import re

import pytest
import torch
import torch_pruning as tp
from torch import nn
from torch.nn import functional as F

import depth_pruning as dp
from depth_pruning.graph import channel_check, graph_builder
from tests.helpers.pruners import BUILDERS, make_width_pruner

LOST = [1, 3, 5, 7]
ROWS, SEQUENCE, IMAGE = (5, 6), (2, 3, 6), (2, 6, 4, 4)
"""Shapes of an input with 6 channels: the last axis, or the second one of images."""


class Counted(nn.Tanh):
    """An export keeps it as a layer. It counts its calls, and in training it gives something else."""

    def __init__(self):
        super().__init__()
        self.register_buffer("calls", torch.zeros(()))

    def forward(self, x):
        self.calls.add_(1)
        return x * x[:, :3].sum(1, keepdim=True) if self.training else torch.tanh(x)


class Limited(nn.Hardtanh):
    """An export keeps it as a layer, too."""

    def forward(self, x):
        return _limited(x[:, :3], x)


class Sided(nn.Module):
    """f gives 12 channels to g, which narrows them to 8, and to the layer *side* behind *way*."""

    def __init__(self, way, shape=ROWS, side=None):
        super().__init__()
        torch.manual_seed(0)
        self.image = len(shape) == 4
        layer = self.layer if self.image else nn.Linear
        self.stem, self.f, self.g, self.head = layer(6, 8), layer(8, 12), layer(12, 8), layer(8, 3)
        self.scale, self.other = nn.Parameter(torch.rand(12, *[1] * 2 * self.image)), layer(12, 12)
        self.norm = nn.BatchNorm2d(12) if self.image else nn.LayerNorm(12)
        self.drop, self.glu, self.pool, self.counted = nn.Dropout(), nn.GLU(1), nn.MaxPool1d(3, 1, 1), Counted()
        self.limited = Limited()
        self.register_buffer("mask", torch.arange(12.0))
        self.register_buffer("order", torch.tensor([2]))
        self.register_buffer("total", torch.ones(()))
        self.way = way
        given = way(self.eval(), self.f(self.stem(torch.zeros(shape))))
        self.side = side() if side is not None else (
            self.layer(given.shape[1], 5) if given.dim() == 4 else nn.Linear(given.shape[-1], 5))

    @staticmethod
    def layer(given, made):
        return nn.Conv2d(given, made, 1)

    def forward(self, x):
        y = self.f(self.stem(x))
        return self.head(torch.sin(self.g(y))) + self.side(self.way(self, y)).sum()

    def without_g(self, x, lost=LOST):
        """What is right once g is gone. No call in :data:`RIGHT` makes something of a channel of zeros."""
        y, axis = self.f(self.stem(x)), 1 if self.image else -1
        zeroed, kept = y.index_fill(axis, torch.tensor(lost), 0), [place for place in range(12) if place not in lost]
        return self.head(torch.sin(y.index_select(axis, torch.tensor(kept)))) + self.side(self.way(self, zeroed)).sum()


def _bypass_of(model, x, builder=dp.GraphBuilder, lost=LOST):
    """The pruner of *model* and the ranked removal of g, which costs f its channels *lost*."""
    def width(group):
        return torch.tensor([1.0 if place in lost else 10.0 for place in range(len(group[0].idxs))])

    depth = dp.AggregateDepthImportance(tp.importance.GroupMagnitudeImportance(p=2))
    pruner = make_width_pruner(model, x, residual_groups=False, graph_builder_cls=builder,
                               depth_importance=depth, width_importance=width)
    return pruner, _ranked(pruner)["g"]


def _ranked(pruner):
    return {scored.group.label: scored for scored in dp.score_pruning_groups(
        dp.discover_pruning_groups(pruner), pruner.depth_importance)}


def _reason(way, shape, lost):
    """What the check says of *way* when its input in this *shape* loses the last axis' places *lost*.

    Torch-Pruning has no part in it. It never returns for some of these calls.
    """
    class Made(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = nn.Identity()

        def forward(self, x):
            return way(self.layer(x))

    gm = torch.fx.symbolic_trace(Made())
    [layer] = [node for node in gm.graph.nodes if node.op == "call_module"]
    return channel_check.misread(
        gm, dict(gm.named_modules()), {layer: channel_check.Cut(-1, shape[-1], tuple(lost), ())},
        lambda: dict.fromkeys(gm.graph.nodes, torch.empty(shape)))


def _halved(part, y):
    """*y* after half of *part*, a view of it, is taken away."""
    part.mul_(0.5)
    return y


def _moved_on(y, stops=(None,)):
    """*y* with each step in place of the one before it.

    With two *stops*, only the channels up to the first one move so. Those
    up to the second one move the other way, and the others stay.
    """
    made = torch.zeros_like(y)
    made[:, :-1, :stops[0]].copy_(y[:, 1:, :stops[0]])
    if len(stops) > 1:
        made[:, 1:, stops[0]:stops[1]].copy_(y[:, :-1, stops[0]:stops[1]])
        made[:, :, stops[1]:].copy_(y[:, :, stops[1]:])
    return made


def _halves_written(y):
    """*y*, one half after the other."""
    made = torch.empty_like(y)
    for half in (slice(None, 6), slice(6, None)):
        made[:, half].copy_(y[:, half])
    return made


def _in_buffer(m, value):
    """What a buffer holds once *value* is written into it."""
    m.total.copy_(value)
    return m.total


def _in_view(m, value):
    """The same, where the value goes through a view of the buffer."""
    m.total.view(1).copy_(value)
    return m.total


def _filled(made, value):
    """*made* itself, with *value* in it."""
    made.copy_(value)
    return made


def _limited(part, y, most=10.0):
    """*y* after no number of *part*, a view of it, lies further from 0 than *most*."""
    part.clamp_(-most, most)
    return y


def _held(y, *_):
    """*y*, once the other arguments are made."""
    return y


def _loss(y):
    """The loss of each number by itself. PyTorch calculates it only between 0 and 1."""
    return F.binary_cross_entropy(torch.sigmoid(y), torch.full_like(y, 0.5), reduction="none")


def _aside(call, *args):
    """What *call* gives in a block without gradients. An export keeps it as a graph of its own."""
    with torch.no_grad():
        return call(*args)


def _above_10(y):
    """How many of channels 0 to 2 are above 10, for each row."""
    return (y[:, :3] > 10).sum(1, keepdim=True)


def _put_last(made, y):
    """*made* with the first channel of *y* in place of its last one."""
    made[:, -1:].copy_(y[:, :1])
    return made


def _with_zeros(y):
    """*y* after its first row is set to 0."""
    y[:1].zero_()
    return y


RIGHT = {
    "nothing between": (lambda m, y: y,),
    "channel 0": (lambda m, y: y * y[:, :1],),
    "channel 0 by number": (lambda m, y: y * y[:, 0, None],),
    "channel 0 of the first row": (lambda m, y: y * y[0][0],),
    "all of them": (lambda m, y: y[:, :12],),
    "the last 3 backwards": (lambda m, y: y * y.flip(1)[:, :3].sum(1, keepdim=True),),
    "a copy of the rows": (lambda m, y: y[:, None].expand(-1, 3, -1)[:, 1],),
    "a change of channel 0": (lambda m, y: _halved(y[:, :1], y),),
    "a change of the last four": (lambda m, y: _halved(y[:, -4:], y),),
    "a change of the first row": (lambda m, y: _halved(y[:1], y),),
    "each step moved on": (lambda m, y: _moved_on(y), SEQUENCE),
    "halves put back": (lambda m, y: torch.cat(y.chunk(2, 1), 1),),
    "halves put back, last axis": (lambda m, y: torch.cat(y.chunk(2, 2), 2), SEQUENCE),
    "a limit for all": (lambda m, y: _limited(y, y),),
    "a loss for each": (lambda m, y: y * _loss(y),),
    "a block without gradients": (lambda m, y: y * _aside(torch.cos, m.mask[:1]),),
    "in front of others": (lambda m, y: torch.cat([y, y.new_ones(y.shape[0], 4)], 1),),
    "in front of others, last axis": (lambda m, y: torch.cat([y, y.new_ones(2, 3, 4)], -1), SEQUENCE),
    "padded behind": (lambda m, y: F.pad(y, (0, 4), value=-1.0),),
    "padded with steps": (lambda m, y: F.pad(y, (0, 0, 1, 1)), SEQUENCE),
    "twice": (lambda m, y: torch.cat([y, torch.tanh(y)], 1),),
    "twice, last axis": (lambda m, y: torch.cat([y, torch.tanh(y)], 2), SEQUENCE),
    "each twice": (lambda m, y: y.repeat_interleave(2, 1),),
    "stacked": (lambda m, y: torch.stack([y, y], 2).flatten(1),),
    "times a parameter": (lambda m, y: y * m.scale,),
    "times a parameter, pooled": (lambda m, y: F.max_pool2d(y * m.scale, 3, 1, 1), IMAGE),
    "a norm, pooled": (lambda m, y: F.max_pool2d(m.norm(y), 3, 1, 1), IMAGE),
    "times their sum in a buffer": (lambda m, y: y * _in_buffer(m, y.sum()),),
    "dropout": (lambda m, y: m.drop(y).flatten(1),),
    "detached": (lambda m, y: y.detach()[:, :1] * y,),
    "a batch of steps": (lambda m, y: y.flatten(0, 1), SEQUENCE),
    "attention": (lambda m, y: (y @ y.transpose(1, 2)) @ y, SEQUENCE),
    "a layer between channels": (
        lambda m, y: ((m.other(y.mT @ y) @ y.mT) * y.mT).transpose(1, 2), SEQUENCE),
    "einsum": (lambda m, y: torch.einsum("nsc,ntc->nst", y, y) @ y, SEQUENCE),
    "the products of all pairs, summed": (lambda m, y: (y.mT @ y).sum(1), SEQUENCE),
    "summed over steps": (lambda m, y: y.sum(1), SEQUENCE),
    "sorted over steps": (lambda m, y: y.sort(1)[0], SEQUENCE),
    "in the order of the values over steps": (lambda m, y: y.gather(1, y.argsort(1)), SEQUENCE),
    "the highest 3": (lambda m, y: y * torch.relu(y).topk(3, 1)[0].sum(1, keepdim=True),),
    "frequencies over space": (lambda m, y: torch.fft.ifft2(torch.fft.fft2(y) * 2).real, IMAGE),
    "flattened with space": (lambda m, y: y.flatten(1), IMAGE),
    "parts of the height put back": (lambda m, y: torch.cat(torch.split(y, [1, 3], 2), 2), IMAGE),
    "channels last": (lambda m, y: y.permute(0, 2, 3, 1), IMAGE, lambda: nn.Linear(12, 5)),
    "pooled": (lambda m, y: F.relu(F.max_pool2d(y, 2)), IMAGE),
    "two sizes": (lambda m, y: torch.cat([F.interpolate(F.avg_pool2d(y, 2), scale_factor=2.0), y], 1), IMAGE),
    "pooled over steps": (lambda m, y: F.max_pool2d(y, (3, 1), 1, (1, 0)), SEQUENCE),
    "a filter of one place": (lambda m, y: y * F.conv1d(y[:, None], torch.ones(1, 1, 1))[:, 0],),
    "the highest by pooling": (lambda m, y: y * F.adaptive_max_pool1d(torch.relu(y)[:, None], 1)[:, 0],),
}
"""What lies between f and the side layer, the shape of the input, and the side layer where it is a special one."""

CALL = r"the call \w+ would give other channels once these are gone"
FAILS = r"the call \w+ would fail once these are gone"
LAYER = "the layer side would not lose the weights of just these channels"
MORE = "others would have to go with them"

OTHERS = {
    "channels 0 to 2": (CALL, lambda m, y: y[:, :3]),
    "channel 2": (CALL, lambda m, y: y * y[:, 2, None]),
    "channel 11": (FAILS, lambda m, y: y * y[:, 11, None]),
    "channel 2 in a list": (CALL, lambda m, y: y * y[:, [2]]),
    "channel 2 in a buffer": (CALL, lambda m, y: y * y[:, m.order]),
    "channel 2 of the first row": (CALL, lambda m, y: y * y[0][2]),
    "the last half": (CALL, lambda m, y: y[:, -6:]),
    "the first half of the shape": (CALL, lambda m, y: y[:, :y.shape[1] // 2]),
    "rows of the transpose": (CALL, lambda m, y: y.transpose(0, 1)[:3].transpose(0, 1)),
    "narrow": (CALL, lambda m, y: y.narrow(1, 0, 3)),
    "narrow to all of them": (FAILS, lambda m, y: y.narrow(1, 0, 12)),
    "every channel by a list": (FAILS, lambda m, y: y[:, list(range(11, -1, -1))]),
    "sizes of a split": (FAILS, lambda m, y: torch.cat(y.split([4, 8], 1), 1)),
    "select": (CALL, lambda m, y: y * y.select(1, 2).unsqueeze(1)),
    "index_select": (CALL, lambda m, y: y * y.index_select(1, torch.tensor([2]))),
    "unbind": (CALL, lambda m, y: y * y.unbind(1)[2][:, None]),
    "chunk": (CALL, lambda m, y: y.chunk(2, 1)[1]),
    "split": (CALL, lambda m, y: y.split(6, 1)[1]),
    "swapped halves": (CALL, lambda m, y: torch.cat(y.chunk(2, 1)[::-1], 1)),
    "gated halves": (CALL, lambda m, y: y * F.glu(y, 1).sum(1, keepdim=True)),
    "halves gated by a module": (CALL, lambda m, y: y * m.glu(y).sum(1, keepdim=True)),
    "behind a sum": (CALL, lambda m, y: (lambda h: h * h[:, 2, None])(torch.relu(y) + 1)),
    "behind a norm": (CALL, lambda m, y: y * torch.relu(m.norm(y))[:, 2, None]),
    "behind a norm that alone reads them": (LAYER, lambda m, y: torch.relu(m.norm(y)).flip(1), IMAGE),
    "behind copies of the rows": (CALL, lambda m, y: y[:, None].expand(-1, 3, -1)[:, 1, :3]),
    "behind an empty tensor": (CALL, lambda m, y: torch.cat([y[:0], y])[:, :3]),
    "channel 2 in a buffer's memory": (CALL, lambda m, y: y * _in_buffer(m, y.select(1, 2).mean())),
    "channel 2 through a view of it": (CALL, lambda m, y: y * _in_view(m, y.select(1, 2).mean())),
    "behind a concatenation": (CALL, lambda m, y: torch.cat([y, y.new_ones(y.shape[0], 4)], 1)[:, :12]),
    "the last of a concatenation": (CALL, lambda m, y: y * torch.cat([y, y.new_ones(y.shape[0], 1)], 1)[:, 12:].sum()),
    "the last of one, written into": (
        CALL, lambda m, y: y * torch.cat([y, _with_zeros(y.new_ones(5, 4))], 1)[:, 12:].sum()),
    "some moved on, some back": (CALL, lambda m, y: _moved_on(y, (4, 8)), SEQUENCE),
    "halves added": (MORE, lambda m, y: sum(y.chunk(2, 1)[place] for place in (0, 1))),
    "unsafe_chunk": (MORE, lambda m, y: y * y.unsafe_chunk(2, 1)[1].sum(1, keepdim=True)),
    "behind a product of matrices": (CALL, lambda m, y: ((y @ y.transpose(1, 2)) @ y)[:, :, :3], SEQUENCE),
    "a change of channels 0 to 2": (CALL, lambda m, y: _halved(y[:, :3], y)),
    "a change from channel 6 on": (CALL, lambda m, y: _halved(y[:, 6:], y)),
    "a change through narrow": (CALL, lambda m, y: _halved(y.narrow(1, 0, 3), y)),
    "a limit for channels 0 to 2": (CALL, lambda m, y: _limited(y[:, :3], y)),
    "a limit in a layer": (CALL, lambda m, y: m.limited(y + 0)),
    "how many of 0 to 2 are above 10": (CALL, lambda m, y: y * (1 + _above_10(y))),
    "what 0 to 2 have above 10": (CALL, lambda m, y: y + torch.relu(y[:, :3] - 10).sum(1, keepdim=True)),
    "what channel 2 has above 8": (CALL, lambda m, y: y * torch.relu(y - 8)[:, 2, None]),
    "whether channel 2 is above 8": (CALL, lambda m, y: y * (y > 8)[:, 2, None]),
    "the same in a block without gradients": (CALL, lambda m, y: y * (1 + _aside(_above_10, y))),
    "the loss of channel 2": (CALL, lambda m, y: y * _loss(y)[:, 2, None]),
    "with noise": (CALL, lambda m, y: (y + torch.rand_like(y))[:, :3]),
    "with its mirror image": (CALL, lambda m, y: y + y.flip(1)),
    "minus its neighbour": (CALL, lambda m, y: y - y.roll(1, 1)),
    "mirrored in a product of matrices": (CALL, lambda m, y: (y @ y.flip(-1).transpose(1, 2)) @ y, SEQUENCE),
    "a parameter for its mirror image": (CALL, lambda m, y: y.flip(1) * m.scale),
    "shuffled": (CALL, lambda m, y: F.channel_shuffle(y, 2), IMAGE),
    "behind frequencies": (CALL, lambda m, y: y * torch.fft.ifft2(torch.fft.fft2(y)).real[:, 2, None], IMAGE),
    "behind complex numbers": (
        CALL, lambda m, y: y * torch.view_as_complex(torch.stack([y, y], -1)).conj().abs()[:, 2, None]),
    "narrow_copy": (CALL, lambda m, y: y * y.narrow_copy(1, 0, 3).sum()),
    "a place in memory": (CALL, lambda m, y: y * y.unsqueeze(0).as_strided((2, 3), (12, 1)).sum()),
    "one more added to channel 2": (CALL, lambda m, y: y.index_add(1, torch.tensor([2]), y[:, :1])),
    "pooled with its neighbours": (CALL, lambda m, y: y * F.avg_pool1d(y[:, None], 3, 1, 1)[:, 0]),
    "pooled with its neighbours, last axis": (CALL, lambda m, y: F.max_pool2d(y, (1, 3), 1, (0, 1)), SEQUENCE),
    "pooled with its neighbours by a module": (CALL, lambda m, y: m.pool(y), SEQUENCE),
    "every second one": (CALL, lambda m, y: y * F.max_pool1d(y[:, None], 1, 2)[:, 0].sum(1, keepdim=True)),
    "filtered with its neighbours": (CALL, lambda m, y: y * F.conv1d(y[:, None], torch.ones(1, 1, 3), padding=1)[:, 0]),
    "every second one by resizing": (
        CALL, lambda m, y: y * F.interpolate(y[:, None], scale_factor=0.5)[:, 0].sum(1, keepdim=True)),
    "a mask of all": (FAILS, lambda m, y: y * m.mask),
    "behind a layer between channels": (
        CALL, lambda m, y: y * m.other(y.mT @ y)[:, :3].sum((1, 2), keepdim=True), SEQUENCE),
    "all pairs, read by two layers": (FAILS, lambda m, y: m.other(y.mT @ y).mT, SEQUENCE),
    "beside another layer": (CALL, lambda m, y: torch.cat([y, torch.relu(m.other(y))], 1)[:, 4:]),
    "a layer over the steps": (LAYER, lambda m, y: y.transpose(1, 2), (2, 12, 6)),
    "a fixed shape": (FAILS, lambda m, y: y.view(5, 12)),
    "a product with a fixed matrix": (FAILS, lambda m, y: y @ m.mask.diag()),
    "sorted": (CALL, lambda m, y: y.sort(1)[0]),
    "those above 0": (CALL, lambda m, y: y * y[y > 0].sum()),
    "attention between two orders": (
        CALL, lambda m, y: F.scaled_dot_product_attention(y.mT, y.flip(-1).mT, y.flip(-1).mT).mT, SEQUENCE),
    "in the order of the values": (CALL, lambda m, y: y.gather(1, y.argsort(1))),
    "frequencies": (CALL, lambda m, y: torch.fft.fft(y, dim=1).real),
    "frequencies of complex numbers": (CALL, lambda m, y: torch.fft.fft(torch.complex(y, y), dim=1).real),
    "their mean": (LAYER, lambda m, y: y.mean(1, keepdim=True).expand(-1, 12)),
    "turned": (LAYER, lambda m, y: y.rot90(2, (0, 1))),
    "mirrored": (LAYER, lambda m, y: y.flip(1)),
    "rolled": (LAYER, lambda m, y: y.roll(1, 1)),
    "padded in front": (LAYER, lambda m, y: F.pad(y, (2, 2))),
    "behind others": (LAYER, lambda m, y: torch.cat([y.new_ones(y.shape[0], 4), y], 1)),
    "behind others, last axis": (LAYER, lambda m, y: torch.cat([y.new_ones(2, 3, 4), y], -1), SEQUENCE),
    "repeated": (LAYER, lambda m, y: y.repeat(1, 2)),
    "stacked, copies first": (LAYER, lambda m, y: torch.stack([y, y], 1).flatten(1)),
    "two rows as one": (LAYER, lambda m, y: y.reshape(1, -1), (2, 6)),
    "flattened, channels last": (LAYER, lambda m, y: y.permute(0, 2, 3, 1).flatten(1), IMAGE),
    "each pixel a channel": (LAYER, lambda m, y: F.pixel_unshuffle(y, 2), IMAGE),
    "ones in its shape": (FAILS, lambda m, y: torch.ones_like(y)),
}
"""The reason of the refusal, and what :data:`RIGHT` holds."""


@BUILDERS
@pytest.mark.parametrize("case", RIGHT.values(), ids=RIGHT)
def test_a_removal_is_right_where_every_reader_keeps_its_channels(case, builder):
    model = Sided(*case).eval()
    x = torch.randn(case[1] if case[1:] else ROWS)
    expected = model.without_g(x)
    pruner, g = _bypass_of(model, x, builder)
    assert g.importance < float("inf"), g.group.unsupported_reason
    g.group.prune()
    assert pruner.name_to_module["f"].weight.shape[0] == 8
    torch.testing.assert_close(pruner.model(x), expected)


@BUILDERS
@pytest.mark.parametrize("case", OTHERS.values(), ids=OTHERS)
def test_a_removal_that_gives_a_reader_other_channels_is_refused(case, builder):
    reason, *case = case
    pruner, g = _bypass_of(Sided(*case), torch.randn(case[1] if case[1:] else ROWS), builder)
    before = {name: value.clone() for name, value in pruner.model.state_dict().items()}
    assert g.importance == float("inf")
    assert re.fullmatch(f"Cannot remove single channels at g: {reason}", g.group.unsupported_reason)
    unranked = next(group for group in dp.discover_pruning_groups(pruner) if group.label == "g")
    with pytest.raises(dp.InvalidWidthPlan, match=reason):
        unranked.prune()
    after = pruner.model.state_dict()
    assert before.keys() == after.keys() and all(torch.equal(before[name], after[name]) for name in before)


@pytest.mark.parametrize("reason, way", [
    (CALL, lambda m, y: y * torch.arange(y.shape[1])),
    (CALL, lambda m, y: y * 2.0 ** torch.arange(y.shape[1])),
    (CALL, lambda m, y: y.topk(y.shape[1], 1)[0]),
    (CALL, lambda m, y: F.local_response_norm(y[:, :, None], 3)[:, :, 0]),
    (CALL, lambda m, y: y * torch.narrow(m.mask, 0, 0, y.shape[1]).sum()),
    (CALL, lambda m, y: y * _filled(torch.zeros(y.shape[1]), y[0])[2]),
    (CALL, lambda m, y: y * _filled(torch.zeros(y.shape[1]), y[0].flip(0))),
    (CALL, lambda m, y: torch.minimum(y, torch.arange(y.shape[1]) + 10)),
], ids=["numbered", "powers of two", "the highest first", "a norm over neighbours", "the first of a table", "written",
        "written backwards", "limits of their own"])
def test_as_many_numbers_as_channels_are_still_others(reason, way):
    """Only ``torch.fx`` computes the sizes again. An export has them as numbers, and the call would fail."""
    _, g = _bypass_of(Sided(way), torch.randn(ROWS))
    assert re.search(reason, g.group.unsupported_reason)


@pytest.mark.parametrize("make", [torch.zeros, torch.ones, torch.empty, lambda *sizes: torch.full(sizes, 2.0)],
                         ids=["zeros", "ones", "empty", "full"])
def test_a_new_tensor_shows_what_is_written_into_it(make):
    """An export makes the tensor in the graph."""
    _, g = _bypass_of(Sided(lambda m, y: y * make(5, 1).copy_(y[:, 2, None])), torch.randn(ROWS), dp.DynamoGraphBuilder)
    assert re.search(CALL, g.group.unsupported_reason)


@pytest.mark.parametrize("way", [
    lambda m, y: torch.ones_like(y) * y.mean(1, keepdim=True),
    lambda m, y: (lambda h: h - h.mean(1, keepdim=True))(y - y.mean(1, keepdim=True)),
    lambda m, y: y.softmax(1),
    lambda m, y: F.layer_norm(y, (y.shape[1],)),
    lambda m, y: y * (torch.ones(y.shape[1]) / y.shape[1]),
    lambda m, y: (y + 0).div_(torch.full([], y.shape[1] ** 0.5)),
    lambda m, y: y * m.counted(torch.ones(y.shape[1])),
], ids=["their mean at each", "centred twice", "softmax", "a norm over all", "even weights", "their number",
        "an activation of ones"])
def test_a_mix_that_treats_all_channels_alike_loses_those_that_go(way):
    """It gives other numbers than before, as every mean over fewer channels does."""
    pruner, g = _bypass_of(Sided(way), torch.randn(ROWS))
    g.group.prune()
    assert pruner.name_to_module["side"].weight.shape[1] == 8


def test_channels_that_moved_can_only_be_moved_back():
    """A call that calculates with them is refused, even if it does the same to both halves here."""
    def halves(change):
        return lambda y: torch.cat([change(y[:, :6]), change(y[:, 6:])], 1)

    for way in (halves(lambda half: half), halves(lambda half: half[:, None].flatten(1)), _halves_written):
        assert _reason(way, ROWS[:1] + (12,), LOST) is None
    for change in (torch.relu, lambda half: half.clamp(-10, 10), lambda half: half + 1, lambda half: half.cumsum(0)):
        assert re.fullmatch(CALL, _reason(halves(change), ROWS[:1] + (12,), LOST))


@pytest.mark.parametrize("way", [
    lambda y: torch.cat([y * 1e7, y[:, :1]], 1), lambda y: beside(y * 1e7, y),
    lambda y: _put_last(y * 1e7, y)], ids=["put behind", "in one call", "written into"])
def test_small_numbers_beside_large_ones_hide_no_channel(way):
    """Next to 10 million, the difference between two channels looks like rounding."""
    assert re.fullmatch(CALL, _reason(way, ROWS[:1] + (12,), [0]))
    assert _reason(way, ROWS[:1] + (12,), [5]) is None


@pytest.mark.parametrize("way", [
    lambda y: mirrored_below(y * 1e7, y), lambda y: (1e4 + torch.sigmoid(y) / 100).cummax(1)[0]],
    ids=["small ones, mirrored", "large ones that hardly differ"])
def test_a_large_number_hides_no_small_difference(way):
    assert re.fullmatch(CALL, _reason(way, ROWS[:1] + (12,), LOST))


@pytest.mark.parametrize("way", [
    lambda y: y * (y > 0).flip(1).flip(1),
    lambda y: (lambda mirrored: mirrored.flip(1).view(mirrored.shape[0], mirrored.shape[1]))(y.flip(1)),
    lambda y: torch.stack(y.unbind(1), 1),
    lambda y: torch.cat([y[:0], torch.tanh(y)]),
    lambda y: torch.tanh(y.detach().requires_grad_()),
    lambda y: (-1 - y.abs()).log(),
    lambda y: y[:1].log(),
    lambda y: y * y.softmax(1).long(),
    lambda y: y * (1 + (y > 0).long().flip(1).flip(1)),
    lambda y: y.view(y[:, 2:].shape[0], y.shape[1])],
    ids=["a mask, mirrored twice", "in the shape of its mirror image", "taken apart", "behind an empty tensor",
         "with gradients of its own", "nothing but undefined numbers", "some undefined numbers", "nothing but zeros",
         "zeros and ones, mirrored twice", "the number of rows of a part"])
@pytest.mark.parametrize("lost", [LOST, [11]], ids=["some", "the last"])
def test_a_rare_call_can_be_right(way, lost):
    assert _reason(way, ROWS[:1] + (12,), lost) is None


@pytest.mark.parametrize("way", [
    lambda y: y.log()[:, :3],
    lambda y: (lambda whole: _limited(whole[:, :3], whole, 1000))((y * 10).long()),
    lambda y: _held(y, torch._foreach_clamp_max_([y[:, :3]], 10)),
    lambda y: y + F.softshrink(_filled(torch.zeros(y.shape[1]), y[0].flip(0)), 10),
    lambda y: torch.cat([y, _filled(torch.zeros(5, 3), y[:, :3])], 1),
    lambda y: y[:, :2].squeeze(1)],
    ids=["undefined numbers", "a limit for whole numbers", "a call that gives nothing back", "written into zeros",
         "written into a tensor of the model", "one axis less"])
def test_a_rare_call_hides_no_channel(way):
    assert re.fullmatch(CALL, _reason(way, ROWS[:1] + (12,), LOST))


def test_what_depends_on_the_number_of_channels_alone_can_fail():
    """Without the last channel, the tensors in the list are the same as before, only fewer."""
    assert re.fullmatch(CALL, _reason(lambda y: y * y.unbind(1)[-1][:, None], ROWS[:1] + (12,), [11]))
    for name, way, lost in (("stack", lambda y: torch.stack(y.unbind(1), 1), range(12)),
                            ("matmul", lambda y: (y, torch.ones(y.shape[1]) @ torch.ones(12, 3)), LOST)):
        assert _reason(way, ROWS[:1] + (12,), lost) == f"the call {name} would fail once these are gone"


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_rounding_is_no_change_of_a_channel(dtype):
    """Out of many numbers, some come out near 0 and lose most of their digits."""
    def centred(y):
        y = y.to(dtype)
        return y - y.mean(1, keepdim=True)

    assert _reason(centred, (50000, 12), LOST) is None


@pytest.mark.parametrize("width", range(3, 7))
def test_few_channels_that_only_turn_round_have_moved(width):
    """One order of few channels can leave each with the neighbour that it had."""
    assert re.fullmatch(CALL, _reason(lambda y: y - y.roll(1, 1), ROWS[:1] + (width,), [width - 1]))
    assert _reason(lambda y: y - y.mean(1, keepdim=True), ROWS[:1] + (width,), [width - 1]) is None


@pytest.mark.parametrize("shape, lost", [((3, 6), [0, 1]), ((1, 12), [0, 3, 6, 9, 10, 11]), ((2, 12), [0])])
def test_few_rows_hide_no_order(shape, lost):
    assert re.fullmatch(CALL, _reason(lambda y: y.sort(1)[0], shape, lost))
    assert _reason(lambda y: y.gather(0, y.argsort(0)), shape, lost) is None
    assert _reason(lambda y: (y * (y > 0)).logsumexp(1, keepdim=True), shape, lost) is None


class Weighed(nn.Module):
    """*way* reads the 12 channels of a layer, and a weight in this *shape*."""

    def __init__(self, way, shape):
        super().__init__()
        self.layer, self.weight, self.way = nn.Identity(), nn.Parameter(torch.rand(shape)), way

    def forward(self, x):
        return self.way(self.layer(x), self.weight)


@pytest.mark.parametrize("way, shape, axis, lost, fine", [
    (torch.matmul, (12, 4), -2, LOST, True), (torch.matmul, (12, 4), -2, [0, 2, 4, 6], False),
    (lambda y, weight: F.conv1d(y[:, None], weight, padding=1), (8, 1, 3), -3, [1, 4], False)],
    ids=["the same", "others", "filters over neighbours"])
def test_weights_go_at_the_places_of_the_channels_that_they_meet(way, shape, axis, lost, fine):
    gm = torch.fx.symbolic_trace(Weighed(way, shape))
    layer, weight = (next(node for node in gm.graph.nodes if node.target == name) for name in ("layer", "weight"))
    cuts = {layer: channel_check.Cut(-1, 12, tuple(LOST), ()),
            weight: channel_check.Cut(axis, shape[axis], tuple(lost), ())}
    reason = channel_check.misread(gm, dict(gm.named_modules()), cuts, lambda: {
        layer: torch.empty(5, 12), weight: torch.empty(shape)})
    assert reason is None if fine else re.fullmatch(CALL, reason)


def test_a_layer_can_read_what_loses_nothing():
    """It loses some of its own channels, because they are added to others."""
    class Twice(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer, self.second = nn.Identity(), nn.Linear(1, 12)

        def forward(self, x):
            y = self.layer(x)
            return y + self.second(y.mean(1, keepdim=True))

    gm = torch.fx.symbolic_trace(Twice())
    cut = channel_check.Cut(-1, 12, tuple(LOST), ())
    assert channel_check.misread(
        gm, dict(gm.named_modules()), {node: cut for node in gm.graph.nodes if node.op == "call_module"},
        lambda: dict.fromkeys(gm.graph.nodes, torch.empty(5, 12))) is None


def test_each_axis_loses_its_own_channels():
    """Every second column of all pairs changes where a row goes, whether its own channel goes or not."""
    pairs = lambda y: y.mT @ y
    assert re.fullmatch(CALL, _reason(lambda y: pairs(y)[..., ::2], (2, 5, 12), [1, 3, 5, 6]))
    assert _reason(lambda y: torch.relu(pairs(y)).flatten(0, 1), (2, 5, 12), [1, 3, 5, 6]) is None


@pytest.mark.parametrize("place", range(1, 12))
def test_an_activation_hides_no_channel(place):
    """A single number can be 0 behind it, whatever its channel holds, or none at all, like the root of -1."""
    assert re.fullmatch(CALL, _reason(lambda y: torch.relu(y)[:, place - 1, None], (1, 12), [0]))
    assert re.fullmatch(CALL, _reason(lambda y: shown_part(y, place), (1, 12), [0]))
    assert re.fullmatch(CALL, _reason(lambda y: highest_part(y, place), (1, 12), [0]))
    assert re.fullmatch(CALL, _reason(lambda y: _limited(y[:, place - 1, None], y, 1000), (1, 12), [0]))
    assert re.fullmatch(CALL, _reason(lambda y: y * ((y * 10).long() % 2)[:, place - 1, None], (1, 12), [0]))
    assert _reason(lambda y: torch.relu(y).sqrt().flatten(1), (1, 12), [place]) is None
    assert _reason(lambda y: y.log().nan_to_num().flatten(1), (1, 12), [place]) is None


def test_parts_that_go_are_missed():
    """The first two parts are the same without them."""
    assert re.fullmatch(FAILS, _reason(lambda y: y * y.split(4, 1)[2].sum(1, keepdim=True), (5, 12), range(8, 12)))
    assert re.fullmatch(FAILS, _reason(lambda y: y * y.split(11, 1)[1], (5, 12), [11]))
    assert re.fullmatch(FAILS, _reason(lambda y: (y.mT @ y)[..., 2], (2, 5, 12), range(12)))
    assert re.fullmatch(CALL, _reason(lambda y: y + y.mean(1, keepdim=True), (5, 12), range(12)))
    assert _reason(lambda y: torch.relu(y.mT @ y).flatten(1), (2, 5, 12), range(12)) is None


def test_a_parameter_of_zeros_hides_no_channel():
    """Training makes other numbers of it."""
    model = Sided(lambda m, y: (y * m.scale)[:, :3])
    nn.init.zeros_(model.scale)
    assert re.search(CALL, _bypass_of(model, torch.randn(ROWS))[1].group.unsupported_reason)


def test_a_part_of_a_tensor_shows_what_is_written_into_the_whole():
    """An export makes a tensor of its own from each part."""
    whole = torch.zeros(5, 6)

    def beside(part):
        def way(y):
            whole[:, 4:5].copy_(y[:, 2:3])
            return torch.cat([y, part], 1)

        return _reason(way, ROWS[:1] + (12,), LOST)

    assert re.fullmatch(CALL, beside(whole[:, 3:]))
    assert beside(whole[:, :3]) is None


def test_half_precision_hides_no_channel():
    """Its rounding is as large as what another channel adds here. The rounding of a call for itself is no change."""
    _, g = _bypass_of(Sided(lambda m, y: y + 0.01 * y.flip(1)).half(), torch.randn(ROWS).half())
    assert re.search(CALL, g.group.unsupported_reason)
    model = Sided(lambda m, y: (torch.ones(5, 5, dtype=y.dtype) @ y)[:, :3]).half()
    _, g = _bypass_of(model, torch.randn(ROWS).half(), dp.DynamoGraphBuilder)
    assert re.search(CALL, g.group.unsupported_reason)
    assert _reason(lambda y: y.half().softmax(1).float(), ROWS[:1] + (12,), LOST) is None


@pytest.mark.parametrize("setting", [torch.inference_mode, lambda: torch.device("meta")], ids=["inference", "a device"])
def test_a_setting_of_the_caller_changes_no_verdict(setting):
    """Such as a default device. The check makes all its numbers on the CPU."""
    with setting():
        assert re.fullmatch(CALL, _reason(lambda y: y * y[:, 2, None], ROWS[:1] + (12,), LOST))
        assert re.fullmatch(CALL, _reason(lambda y: y * torch.arange(y.shape[1]), ROWS[:1] + (12,), LOST))
        assert _reason(lambda y: y * y.mean(1, keepdim=True), ROWS[:1] + (12,), LOST) is None


@BUILDERS
def test_the_reason_names_the_call_that_goes_wrong(builder):
    """Here it is the slice, and neither the layer that gives the channels nor the change that shows in them."""
    _, g = _bypass_of(Sided(lambda m, y: _halved(y[:, :3], y)), torch.randn(ROWS), builder)
    assert re.search(r"the call (getitem|slice)\w* would give", g.group.unsupported_reason)


@pytest.mark.parametrize("name, way", [
    ("arange would give", lambda y: y * torch.arange(y.shape[1])),
    ("getitem_1 would give", lambda y: (y * torch.ones(y.shape[1]))[:, :3]),
    ("getitem_1 would fail", lambda y: y * torch.ones(y.shape[1])[11]),
    ("put_in_order would give", lambda y: (put_in_order(y), y)[1] + 1)],
    ids=["numbers of their own", "as many ones", "a place past the end", "a change that gives nothing back"])
def test_what_only_depends_on_the_number_of_channels_is_named_where_it_goes_wrong(name, way):
    assert f"the call {name}" in _reason(way, ROWS[:1] + (12,), LOST)


@BUILDERS
@pytest.mark.parametrize("name, sizes, fine, mixed, same", [
    ("side", (12, 6), [1, 3, 7, 9], [1, 3, 6, 8], "channels"),
    ("f", (8, 12), [1, 3, 6, 8], [1, 3, 5, 7], "number of channels")], ids=["reads them", "gives them"])
def test_the_groups_of_a_convolution_stay_apart(name, sizes, fine, mixed, same, builder):
    model, x = Sided(lambda m, y: y, IMAGE).eval(), torch.randn(IMAGE)
    setattr(model, name, nn.Conv2d(*sizes, 1, groups=2))
    _, g = _bypass_of(copy.deepcopy(model), x, builder, lost=mixed)
    assert g.group.unsupported_reason == (
        f"Cannot remove single channels at g: the 2 groups of {name} would not lose the same {same}")
    expected = model.without_g(x, fine)
    pruner, g = _bypass_of(model, x, builder, lost=fine)
    g.group.prune()
    torch.testing.assert_close(pruner.model(x), expected)


@BUILDERS
@pytest.mark.parametrize("name, sizes", [("side", (12, 6)), ("f", (8, 12))], ids=["reads them", "gives them"])
def test_a_transposed_convolution_in_groups_keeps_its_channels(name, sizes, builder):
    """Torch-Pruning finds no such places in its weights, whichever channels go."""
    model = Sided(lambda m, y: y, IMAGE)
    setattr(model, name, nn.ConvTranspose2d(*sizes, 1, groups=2))
    pruner = make_width_pruner(model, torch.randn(IMAGE), residual_groups=False, graph_builder_cls=builder)
    [g] = [group for group in dp.discover_pruning_groups(pruner) if group.label == "g"]
    with pytest.raises(dp.InvalidWidthPlan, match=f"cannot cut {name}, a transposed convolution in groups"):
        g.prune()


@pytest.mark.parametrize("block", [lambda: nn.MultiheadAttention(12, 2, batch_first=True),
                                   lambda: nn.TransformerEncoderLayer(12, 2, 24, batch_first=True)],
                         ids=["attention", "transformer block"])
def test_the_heads_of_a_block_stay_apart(block):
    """PyTorch calls the block as a whole. Its output has the channels of its input."""
    def way(m, y):
        given = m.block(y, y, y)[0] if isinstance(m.block, nn.MultiheadAttention) else m.block(y)
        return given if m.whole else y * given[:, :, 2, None]

    def removal(lost, whole=True):
        model = Sided(lambda m, y: y, SEQUENCE)
        model.block, model.whole, model.way = block(), whole, way
        return _bypass_of(model, torch.randn(SEQUENCE), lost=lost)

    pruner, g = removal([1, 3, 6, 8])
    g.group.prune()
    assert pruner.model(torch.randn(SEQUENCE)).shape == (2, 3, 3)
    assert "the 2 heads of block" in removal([1, 3, 5, 7])[1].group.unsupported_reason
    assert re.search(CALL, removal([1, 3, 6, 8], whole=False)[1].group.unsupported_reason)


class CalledNorm(nn.GroupNorm):
    """``torch.fx`` looks into it and finds a call that reads the weights."""

    def forward(self, x):
        return F.group_norm(x, self.num_groups, self.weight, self.bias)


@BUILDERS
@pytest.mark.parametrize("norm", [nn.GroupNorm, CalledNorm], ids=["as a layer", "as a call"])
def test_what_a_layer_does_with_its_channels_is_not_judged(norm, builder):
    """The groups of this norm get other members. Each channel keeps its own weights."""
    model, x = Sided(lambda m, y: y, IMAGE), torch.randn(IMAGE)
    model.extra, model.way = norm(4, 12), lambda m, y: m.extra(y)
    scale = nn.init.normal_(model.extra.weight).detach().clone()
    pruner, g = _bypass_of(model, x, builder)
    g.group.prune()
    left = pruner.model.state_dict()["extra.weight"]
    assert torch.equal(left, scale[[place for place in range(12) if place not in LOST]])
    assert pruner.model(x).shape == (2, 3, 4, 4)


class Gated(nn.Module):
    """g narrows what *way* makes of the 12 channels of f."""

    def __init__(self, way, width):
        super().__init__()
        torch.manual_seed(0)
        self.stem, self.f, self.g, self.head = (nn.Linear(*sizes) for sizes in (
            (6, 8), (8, 12), (width, width - 4), (width - 4, 3)))
        self.way = way

    def forward(self, x):
        return self.head(torch.sin(self.g(self.way(self.f(self.stem(x))))))


def test_bounds_computed_from_the_shape_follow_the_cut():
    """The two halves of a gate lose the same channels, so the middle is right again."""
    def gate(y):
        middle = y.shape[1] // 2
        return y[:, :middle] * torch.sigmoid(y[:, middle:])

    model, x = Gated(gate, 6).eval(), torch.randn(ROWS)
    expected = model.head(torch.sin(gate(model.f(model.stem(x)))[:, [0, 2]]))
    pruner, g = _bypass_of(model, x, lost=[1, 3, 4, 5])
    g.group.prune()
    torch.testing.assert_close(pruner.model(x), expected)


def test_a_filter_for_each_channel_follows_the_cut():
    """PyTorch takes the number of groups from the shape, so it has to be known what fewer channels give."""
    def blurred(m, y):
        return F.conv2d(y, y.new_ones(y.shape[1], 1, 3, 3), groups=y.shape[1])

    model, x = Sided(blurred, IMAGE).eval(), torch.randn(IMAGE)
    expected = model.without_g(x)
    pruner, g = _bypass_of(model, x)
    g.group.prune()
    torch.testing.assert_close(pruner.model(x), expected)


def test_a_tensor_with_one_axis_is_followed():
    _, g = _bypass_of(Sided(lambda m, y: y * y.flatten()[2]), torch.randn(ROWS), dp.DynamoGraphBuilder)
    assert re.search(CALL, g.group.unsupported_reason)


class Arms(nn.Module):
    """c reads 4 pooled channels of a and then 8 of b, behind *way*."""

    def __init__(self, way):
        super().__init__()
        torch.manual_seed(0)
        self.stem, self.a, self.b = nn.Conv2d(3, 8, 1), nn.Conv2d(8, 4, 1), nn.Conv2d(8, 8, 1)
        self.way = way
        self.c = nn.Conv2d(way(torch.zeros(1, 12, 4, 4)).shape[1], 5, 1)

    def forward(self, x):
        x = self.stem(x)
        return self.c(self.way(torch.cat([F.max_pool2d(self.a(x), 3, 1, 1), self.b(x)], 1)))


@BUILDERS
@pytest.mark.parametrize("way", [lambda y: y.flatten(2).unflatten(2, (4, 4)), lambda y: y[:, :4]],
                         ids=["both read", "the first read"])
def test_a_branch_can_go_as_a_whole(way, builder):
    """Nothing is left of its channels then, and a slice of the others is right."""
    model, x = Arms(way).eval(), torch.randn(2, 3, 4, 4)
    pruner = make_width_pruner(copy.deepcopy(model), x, residual_groups=False, graph_builder_cls=builder)
    [b] = [group for group in dp.discover_pruning_groups(pruner) if group.label == "b"]
    b.prune()
    nn.init.zeros_(model.b.weight), nn.init.zeros_(model.b.bias)
    torch.testing.assert_close(pruner.model(x), model(x))


class Parts(nn.Module):
    """b reads the first 4 of 12 channels behind *way*, a the others in part number *last*, and c what both give."""

    def __init__(self, way, last=1):
        super().__init__()
        torch.manual_seed(0)
        self.way, self.last = way, last
        self.stem, self.c = nn.Conv2d(3, 12, 1), nn.Conv2d(8, 5, 1)
        self.b, self.a = nn.Conv2d(4, 4, 1), nn.Conv2d(8, 4, 1)

    def forward(self, x):
        parts = torch.split(self.stem(x), [4, 8], 1)
        return self.c(torch.cat([self.a(parts[self.last]), self.b(self.way(parts[0]))], 1))


class Halves(nn.Module):
    """a reads the first half of the 12 channels of f, and b the second one, in this *order*."""

    def __init__(self, order):
        super().__init__()
        torch.manual_seed(0)
        self.f, self.g, self.head = nn.Linear(6, 12), nn.Linear(12, 8), nn.Linear(8, 3)
        self.a, self.b, self.order = nn.Linear(6, 5), nn.Linear(6, 5), order

    def halves(self, y):
        first, last = y.chunk(2, 1)
        read = [lambda: self.a(first).sum(), lambda: self.b(torch.tanh(last)).sum()]
        return sum(half() for half in read[::self.order])

    def forward(self, x):
        y = self.f(x)
        return self.head(torch.sin(self.g(y))) + self.halves(y)


@BUILDERS
@pytest.mark.parametrize("order", [1, -1], ids=["the first one first", "the last one first"])
def test_layers_that_read_the_halves_lose_their_own_channels(order, builder):
    model, x = Halves(order).eval(), torch.randn(ROWS)
    y, lost = model.f(x), [1, 3, 8, 10]
    kept = [place for place in range(12) if place not in lost]
    expected = model.head(torch.sin(y[:, kept])) + model.halves(y.index_fill(1, torch.tensor(lost), 0))
    pruner, g = _bypass_of(model, x, builder, lost)
    g.group.prune()
    torch.testing.assert_close(pruner.model(x), expected)


@BUILDERS
def test_channels_of_halves_that_are_added_go_in_pairs(builder):
    model, x, lost = Sided(OTHERS["halves added"][1]).eval(), torch.randn(ROWS), [0, 1, 6, 7]
    expected = model.without_g(x, lost)
    pruner, g = _bypass_of(model, x, builder, lost)
    g.group.prune()
    torch.testing.assert_close(pruner.model(x), expected)


@BUILDERS
@pytest.mark.parametrize("way", [
    lambda m, y: torch.cat(torch.split(y, [4, 8], 1), 1), lambda m, y: torch.split(y, [4, 8], 1)[1],
    lambda m, y: (lambda parts: torch.cat([torch.relu(parts[0]), parts[1]], 1))(torch.split(y, [4, 8], 1))],
    ids=["read together", "not read", "read one by one"])
def test_a_split_keeps_the_size_of_a_part_whose_readers_stay(way, builder):
    """So the call would fail without the channels of the part."""
    _, g = _bypass_of(Sided(way), torch.randn(ROWS), builder, lost=[0, 1, 2, 3])
    assert re.fullmatch(f"Cannot remove single channels at g: {FAILS}", g.group.unsupported_reason)


def test_an_output_of_halves_gated_by_a_module_is_refused():
    """The module is an activation, and no other call asks for a look."""
    class Halved(Sided):
        def forward(self, x):
            y = self.f(self.stem(x))
            return self.head(torch.sin(self.g(y))), self.glu(y)

    _, g = _bypass_of(Halved(lambda m, y: y), torch.randn(ROWS))
    assert re.search(CALL, g.group.unsupported_reason)


@pytest.mark.parametrize("way", [lambda part: part, nn.Identity()], ids=["directly", "behind a layer that goes, too"])
def test_a_split_loses_a_part_that_goes_with_its_reader(way):
    model, x = Parts(way).eval(), torch.randn(2, 3, 4, 4)
    pruner = make_width_pruner(copy.deepcopy(model), x, residual_groups=False)
    [b] = [group for group in dp.discover_pruning_groups(pruner) if group.label == "b"]
    b.prune()
    assert pruner.name_to_module["stem"].weight.shape[0] == 8
    nn.init.zeros_(model.b.weight), nn.init.zeros_(model.b.bias)
    torch.testing.assert_close(pruner.model(x), model(x))


def test_a_split_keeps_its_sizes_where_the_edit_cannot_change_them():
    """It does not follow a part that is counted from the end."""
    pruner = make_width_pruner(Parts(nn.Identity(), last=-1), torch.randn(2, 3, 4, 4), residual_groups=False)
    [b] = [group for group in dp.discover_pruning_groups(pruner) if group.label == "b"]
    with pytest.raises(dp.InvalidWidthPlan, match="would fail once these are gone"):
        b.prune()


def test_a_split_keeps_the_size_of_a_part_that_stays_beside_others():
    """The layer behind both goes on reading, so the call that joins them stays as well."""
    def way(y):
        first = y.split([4, 8], 1)[0]
        return F.linear(torch.cat([first, y.new_ones(5, 4)], 1), torch.ones(3, 8))

    assert re.fullmatch(FAILS, _reason(way, ROWS[:1] + (12,), range(4)))


def test_whole_numbers_of_the_example_stay():
    """They can be places, and any others could lie outside."""
    class Chosen(Sided):
        def forward(self, x, rows):
            y = self.f(self.stem(x))
            return self.head(torch.sin(self.g(y))) + self.side(y[rows]).sum()

    _, g = _bypass_of(Chosen(lambda m, y: y), (torch.randn(ROWS), torch.tensor([4, 1])))
    assert g.importance < float("inf")


def test_new_memory_holds_no_channel():
    """What was in it before could look like one."""
    with channel_check._OnCPU():
        assert torch.equal(torch.empty(3), torch.ones(3)) and torch.equal(torch.rand(3), torch.ones(3))


@BUILDERS
@pytest.mark.parametrize("name", ["narrow", "select"])
def test_what_follows_the_next_layer_is_no_concern_of_the_cut(name, builder):
    """A layer is no slice, whatever its name, and the channels that it gives are its own."""
    class Next(Sided):
        def forward(self, x):
            return super().forward(x) + self.get_submodule(name)(self.f(self.stem(x)))[:, :3]

    model = Next(lambda m, y: y)
    model.add_module(name, nn.Linear(12, 12))
    assert _bypass_of(model, torch.randn(ROWS), builder)[1].importance < float("inf")


@pytest.mark.parametrize("way, builder", [
    (lambda m, y: m.drop(y * torch.rand(y.shape[1])), dp.GraphBuilder),
    (lambda m, y: m.drop(y) * m.mask.mul_(2)[:1] + torch.rand_like(y), dp.DynamoGraphBuilder),
    (lambda m, y: m.counted(y).flatten(1), dp.DynamoGraphBuilder)],
    ids=["random numbers", "a buffer", "a layer that counts"])
def test_the_check_leaves_no_trace(way, builder):
    """Neither in the random numbers nor in a mode, a buffer or a weight. Random numbers belong to no channel."""
    pruner, _ = _bypass_of(Sided(way), torch.randn(ROWS), builder)
    pruner.model.train()
    state, before = torch.get_rng_state(), copy.deepcopy(pruner.model.state_dict())
    assert _ranked(pruner)["g"].importance < float("inf")
    assert torch.equal(torch.get_rng_state(), state) and all(module.training for module in pruner.model.modules())
    assert all(torch.equal(value, before[name]) for name, value in pruner.model.state_dict().items())


@pytest.mark.parametrize("way, shape, once", [
    (lambda m, y: torch.relu(y), ROWS, 0), (lambda m, y: (y * m.scale).add_(torch.tanh(y)), IMAGE, 0),
    (lambda m, y: y * m.mask[:1], ROWS, 1), (lambda m, y: y * y[:, :1], ROWS, 1)],
    ids=["an activation", "a sum in place", "a value from elsewhere", "a slice"])
def test_the_example_runs_once_for_a_graph_and_only_if_channels_could_move(way, shape, once, monkeypatch):
    pruner, g = _bypass_of(Sided(way, shape), torch.randn(shape))
    runs, record = [], graph_builder._record_example
    monkeypatch.setattr(graph_builder, "_record_example", lambda *call: runs.append(1) or record(*call))
    _ranked(pruner)
    assert not runs
    g.group.trial(lambda model: 0.0)  # The graph that a rollback puts back is another one.
    for _ in range(2):
        _ranked(pruner)
    assert len(runs) == once


def test_a_graph_is_checked_as_it_is_now():
    """After a trial that was taken back, and with the channels that are left after a removal.

    Of 12 channels the last four are none of the lost ones. Of the 8 that
    are left, they are.
    """
    class Twice(Sided):
        def __init__(self, way):
            super().__init__(way)
            self.g2 = nn.Linear(12, 4)
            self.head2 = nn.Linear(4, 3)

        def forward(self, x):
            return super().forward(x) + self.head2(torch.sin(self.g2(self.f(self.stem(x)))))

    pruner, g = _bypass_of(Twice(lambda m, y: _halved(y[:, -4:], y)), torch.randn(ROWS))
    g.group.trial(lambda model: 0.0)
    ranked = _ranked(pruner)
    assert ranked["g"].importance < float("inf")
    ranked["g"].group.prune()
    assert re.search(CALL, _ranked(pruner)["g2"].group.unsupported_reason)


@torch.fx.wrap
def other_mix(y):
    """A call that ``torch.fx`` does not look into, with a way of its own for fewer channels."""
    return y.softmax(1) if y.shape[1] > 8 else y.cumsum(1)


@torch.fx.wrap
def noisy_part(y, size):
    return y[:, :size] + torch.rand(size)


@torch.fx.wrap
def scaled(y, scale):
    return y * scale * y[:, 2, None]


@torch.fx.wrap
def narrow_rows(y):
    """What it does depends on the number of axes."""
    return y[:, :3] if y.dim() > 1 else y + 1


@torch.fx.wrap
def shown_part(y, place):
    """An activation and a slice in one call."""
    return y * torch.relu(y)[:, place - 1, None]


@torch.fx.wrap
def highest_part(y, size):
    return y * y[:, :size].amax(1, keepdim=True)


@torch.fx.wrap
def put_in_order(y):
    y.copy_(y.sort(1)[0])


@torch.fx.wrap
def beside(large, y):
    """It only moves numbers."""
    return torch.cat([large, y[:, :1]], 1)


@torch.fx.wrap
def summed_in(y, total):
    """It keeps the sum of all channels for itself."""
    total.add_(y.sum(1, keepdim=True))
    return y * total


@torch.fx.wrap
def limited_part(y, where, least, most):
    """Only numbers beyond the limits show them."""
    y[:, where].clamp_(least, most)
    return y


@torch.fx.wrap
def mirrored_below(large, y):
    """It only moves numbers, and the small ones to other channels."""
    return torch.cat([large, y.flip(1)])


@torch.fx.wrap
def limit_part(part):
    """It gives nothing back. No model has numbers as large as this limit."""
    part.clamp_(max=1e12)


@torch.fx.wrap
def above_20(y):
    if y.min() < 20:
        raise ValueError("too small")
    return y - 20


@torch.fx.wrap
def counted_part(y, where, limit):
    """How many numbers are above the limit decides about all of them."""
    return y * (1 + (y[:, where] > limit).sum(1, keepdim=True))


@torch.fx.wrap
def picky_part(y):
    """It takes only what ``tanh`` gives."""
    if y.abs().max() > 1:
        raise ValueError("too large\nfor this call")
    return y[:, :3]


FIRST = slice(3)


@pytest.mark.parametrize("way, fine", [
    (lambda m, y: other_mix(y), False), (lambda m, y: noisy_part(y, 3), False),
    (lambda m, y: noisy_part(y, y.shape[1]), True), (lambda m, y: scaled(y, m.scale), False),
    (lambda m, y: narrow_rows(y), False), (lambda m, y: limited_part(y, FIRST, -10, 10), False),
    (lambda m, y: limited_part(y, FIRST, -1e6, 1e6), False),
    (lambda m, y: limited_part(y, slice(None), -10, 10), True),
    (lambda m, y: _held(y, limit_part(y[:, :3])), False), (lambda m, y: _held(y, limit_part(y)), True),
    (lambda m, y: above_20(20 + y.abs()), True), (lambda m, y: above_20(40 + y * 0), True),
    (lambda m, y: summed_in(y, y.new_zeros(y.shape[0], 1)), True),
    (lambda m, y: picky_part(torch.tanh(y)), False)],
    ids=["another mix", "noise on some", "noise on all", "with weights", "another call for rows", "a limit for some",
         "a high limit for some", "a limit for all", "a limit in place for some", "a limit in place for all",
         "only large numbers", "the same number everywhere", "a sum of its own", "only small numbers"])
def test_a_function_from_outside_pytorch_is_tried_like_any_other(way, fine):
    _, g = _bypass_of(Sided(way), torch.randn(ROWS))
    assert g.importance < float("inf") if fine else re.search(CALL, g.group.unsupported_reason)


@pytest.mark.parametrize("share", [0.01, 0.1, 0.5, 0.9, 0.99])
@pytest.mark.parametrize("front, largest", [
    (torch.relu, 9), (torch.sigmoid, 1), (torch.square, 81), (lambda y: -y.abs(), -9)],
    ids=["relu", "sigmoid", "square", "below 0"])
def test_numbers_of_one_sign_hide_no_limit(front, largest, share):
    """They come in all sizes, from 0 to the largest. So a limit shows, even where only channels that stay meet it."""
    for limits in ((None, share * largest), (share * largest, None)):
        assert re.fullmatch(CALL, _reason(lambda y: limited_part(front(y), slice(1, 2), *limits), (16, 12), [0]))
        assert _reason(lambda y: limited_part(front(y), slice(None), *limits), (16, 12), [0]) is None


@pytest.mark.parametrize("limit", [1e-2, 1, 1e3, 1e5, 1e7])
@pytest.mark.parametrize("front, sign", [(torch.neg, 1), (torch.relu, 1), (torch.square, 1), (lambda y: -y.abs(), -1)],
                         ids=["both signs", "relu", "square", "below 0"])
def test_a_function_can_set_a_limit_of_any_size(front, sign, limit):
    for where, lost in ((slice(1, 2), [0]), (slice(3), [1]), (slice(2, 5), [3, 7])):
        for rows in (1, 16):
            assert re.fullmatch(CALL, _reason(lambda y: counted_part(front(y), where, sign * limit), (rows, 12), lost))


@pytest.mark.parametrize("limit", [1, 5, 30, 1e3, 1e5])
@pytest.mark.parametrize("front", [torch.neg, torch.relu, torch.square])
def test_a_limit_shows_where_few_channels_stay(front, limit):
    lost = [1, *range(3, 11)]
    for limits in ((limit, None), (None, limit)):
        assert re.fullmatch(CALL, _reason(lambda y: limited_part(front(y), slice(4), *limits), (8, 12), lost))


def test_channels_stay_in_front_of_a_call_that_cannot_be_tried():
    """Nothing is known of what it would give. The removal fails here, and could go wrong without an error elsewhere."""
    pruner, g = _bypass_of(Sided(lambda m, y: picky_part(y / 5)), torch.randn(ROWS))
    reason = "Cannot remove single channels at g: the call picky_part cannot be tried: ValueError: too large"
    assert g.group.unsupported_reason == reason
    [unranked] = [group for group in dp.discover_pruning_groups(pruner) if group.label == "g"]
    with pytest.raises(dp.InvalidWidthPlan, match=reason):
        unranked.prune()


@pytest.mark.parametrize("rows", [1, 2, 64])
@pytest.mark.parametrize("way", [
    lambda y: y * y[0, 2].item(), lambda y: y * y[0].tolist()[2], lambda y: y * (y > 0)[:, 2, None],
    lambda y: y * (y > 8)[:, 2, None], lambda y: y * (y > 20)[:, 2, None],
    lambda y: y * (y / 100).long()[:, 2, None], lambda y: y * (1 + (y.argmax(1, keepdim=True) > 5))],
    ids=["a number", "a list of numbers", "its sign", "whether it is above 8", "whether it is above 20",
         "how many hundreds it has", "where the highest is"])
def test_no_channel_hides_whatever_the_number_of_rows(way, rows):
    """Two channels have the same sign in every second row. While all numbers are small, none is above 20."""
    for lost in ([0], [2], [0, 5], [1, 11]):
        assert re.fullmatch(CALL, _reason(way, (rows, 12), lost))
    assert _reason(lambda y: y * (y > 20).any(1, keepdim=True) * y.sum().item(), (rows, 12), [0]) is None
