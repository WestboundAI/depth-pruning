"""What the library makes up for in Torch-Pruning 1.5.2, the release it depends on.

- Its magnitude score leaves out the kernels of depthwise convolutions.
- It fails to trim a batch norm that keeps no running statistics.
- Its Taylor score has no row for a depthwise convolution or a batch
  norm, and the scorer that adds RMSNorm must not wait for one.
- All parameters outside of layers share one record of the axis that
  holds the channels, that of the one asked for last.
- It numbers the parts of a split in the order in which it meets their
  readers, and a part with two readers counts as two.
- It takes the second axis for the channels of every split and concat.
- It follows a channel that its layer does not have, on and on.

The models of the first three points hold 16 channels between two dense
layers. Removing the second one trims them to 8, with every layer between. A
score is checked against what that takes from the weights: the sum over all
of them before the prune, minus the sum after it.
"""
from __future__ import annotations

from functools import partial
from itertools import count

import pytest
import torch
import torch_pruning as tp
from torch import nn
from torch_pruning.dependency import Group

import depth_pruning as dp
from depth_pruning.graph.dependency import dependency_group
from tests.helpers.pruners import BUILDERS
from tests.helpers.qwen import tiny_qwen3

IMAGES = torch.randn(2, 3, 6, 6, generator=torch.Generator().manual_seed(1))


def _magnitude() -> tp.importance.Importance:
    return tp.importance.GroupMagnitudeImportance(p=2, group_reduction="sum", normalizer=None)


def _taylor() -> tp.importance.Importance:
    return tp.importance.GroupTaylorImportance(group_reduction="sum", normalizer=None)


def _depthwise() -> nn.Module:
    return nn.Conv2d(16, 16, 3, padding=1, groups=16)


def _transposed_depthwise() -> nn.Module:
    return nn.ConvTranspose2d(16, 16, 3, padding=1, groups=16)


class _ChannelRMSNorm(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.RMSNorm(16)

    def forward(self, x):
        return self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


def _narrowing(scorer, *between: nn.Module) -> tuple[dp.DepthPruner, dp.PruningGroup]:
    """A pruner of a model with the layers *between* on its 16 channels, and the group whose removal trims them."""
    torch.manual_seed(0)
    model = nn.Sequential(nn.Conv2d(3, 8, 1), nn.Conv2d(8, 16, 1), *between, nn.Conv2d(16, 8, 1),
                          nn.Conv2d(8, 4, 1)).eval()
    pruner = dp.DepthPruner(model, IMAGES, depth_importance=dp.AggregateDepthImportance(scorer=scorer()),
                            width_importance=scorer())
    pruner.model(IMAGES).square().mean().backward()
    label = str(2 + len(between))
    return pruner, next(ranked for ranked in pruner.get_pruning_groups() if ranked.group.label == label)


def _total(model: nn.Module, scorer, unread: nn.Module | None = None) -> float:
    """The score of all weights together, without the layer that the scorer leaves *unread* and without biases."""
    value = (lambda w: w.square()) if scorer is _magnitude else (lambda w: (w * w.grad).abs())
    return sum(float(value(layer.weight).detach().sum()) for layer in model.modules()
               if getattr(layer, "weight", None) is not None and layer is not unread)


@pytest.mark.parametrize("depthwise", [_depthwise, _transposed_depthwise])
def test_weight_magnitude_counts_the_depthwise_kernels_that_a_removal_deletes(depthwise):
    pruner, ranked = _narrowing(_magnitude, depthwise())
    before = _total(pruner.model, _magnitude)

    ranked.group.prune()

    assert len(pruner.name_to_module["2"].weight) == 8
    assert ranked.importance == pytest.approx(before - _total(pruner.model, _magnitude), rel=1e-5)


@pytest.mark.parametrize("tracked", [True, False])
def test_a_batch_norm_is_trimmed_with_or_without_running_statistics(tracked):
    pruner, ranked = _narrowing(_magnitude, nn.BatchNorm2d(16, track_running_stats=tracked))

    def widths():
        layer = pruner.name_to_module["2"]
        return (layer.num_features, len(layer.weight),
                *(None if kind is None else len(kind) for kind in (layer.running_mean, layer.running_var)))

    before, output = widths(), pruner.model(IMAGES)
    assert ranked.group.trial(lambda edited: tuple(edited(IMAGES).shape)) == (2, 4, 6, 6)
    assert widths() == before and torch.equal(pruner.model(IMAGES), output)

    ranked.group.prune()

    assert widths() == ((8, 8, 8, 8) if tracked else (8, 8, None, None))
    assert pruner.model(IMAGES).shape == (2, 4, 6, 6)


@pytest.mark.parametrize("layer", [_depthwise, lambda: nn.BatchNorm2d(16)], ids=["depthwise", "batch norm"])
@pytest.mark.parametrize("scorer", [_magnitude, _taylor])
def test_rmsnorm_is_scored_beside_a_depthwise_or_batch_norm_layer(scorer, layer):
    pruner, ranked = _narrowing(scorer, layer(), _ChannelRMSNorm())
    unread = pruner.name_to_module["2"] if scorer is _taylor else None
    before = _total(pruner.model, scorer, unread)

    ranked.group.prune()

    assert len(pruner.name_to_module["3.norm"].weight) == 8
    assert ranked.importance == pytest.approx(before - _total(pruner.model, scorer, unread), rel=1e-5)


class _Embedded(nn.Module):
    """A position embedding with its channels on the last of three axes, and a scale that has only one."""

    def __init__(self):
        super().__init__()
        self.stem, self.up, self.down, self.head = (
            nn.Linear(6, 8), nn.Linear(8, 12), nn.Linear(12, 10), nn.Linear(10, 3))
        self.places, self.scale = nn.Parameter(torch.randn(1, 5, 12)), nn.Parameter(torch.randn(10))

    def forward(self, x):
        x = torch.relu(self.up(self.stem(x)) * self.places)
        return self.head(torch.tanh(self.down(x)) * self.scale)


@BUILDERS
def test_every_parameter_is_cut_on_its_own_axis(builder):
    torch.manual_seed(0)
    x = torch.randn(2, 5, 6)
    pruner = dp.DepthPruner(_Embedded().eval(), x, residual_groups=False, graph_builder_cls=builder,
                            depth_importance=dp.AggregateDepthImportance(scorer=_magnitude()),
                            width_importance=_magnitude())
    for _ in range(2):  # The first ranking leaves the axis of the parameter that it asked for last.
        ranked = {scored.group.label: scored for scored in pruner.get_pruning_groups()}
        assert ranked.keys() == {"stem", "up", "down", "head"}
        assert all(scored.importance < float("inf") for scored in ranked.values())
    ranked["down"].group.prune()
    assert [p.shape for p in (pruner.model.places, pruner.model.scale)] == [(1, 5, 10), (10,)]
    assert pruner.model(x).shape == (2, 5, 3)


class _Parted(nn.Module):
    """The layers a, b and c read one part each of the 12 channels that the stem gives, and *whole* can read all."""

    def __init__(self, sizes, split, use):
        super().__init__()
        self.stem = nn.Conv2d(3, 12, 1)
        self.a, self.b, self.c = (nn.Conv2d(size, 4, 1) for size in sizes)
        self.whole = nn.Conv2d(12, 4, 1)
        self.split, self.use = split, use

    def forward(self, x):
        parts = self.split(torch.relu(self.stem(x)))
        return self.use(self, parts[0], parts[1], parts[2])


def _split_behind_space(y):
    """The channels are the last axis there."""
    parts = y.permute(0, 2, 3, 1).split(5, -1)
    return [parts[number].permute(0, 3, 1, 2) for number in range(3)]


SPLITS = {
    "split into sizes": ((5, 3, 4), lambda y: y.split([5, 3, 4], 1)),
    "split by a size": ((5, 5, 2), lambda y: torch.split(y, 5, dim=1)),
    "chunk": ((4, 4, 4), lambda y: y.chunk(3, 1)),
    "chunk, from the end": ((4, 4, 4), lambda y: y.chunk(3, -3)),
    "unsafe_chunk": ((4, 4, 4), lambda y: y.unsafe_chunk(3, 1)),
    "split by a size, last axis": ((5, 5, 2), _split_behind_space),
}
USES = {
    "joined": lambda m, a, b, c: torch.cat([m.a(a), m.b(b), m.c(c)], 1),
    "joined, last one first": lambda m, a, b, c: torch.cat([m.c(c), m.b(b), m.a(a)], 1),
    "added": lambda m, a, b, c: m.b(b) + m.c(c) + m.a(a),
    "one read twice": lambda m, a, b, c: torch.cat([a, m.a(torch.relu(a)), m.b(b), m.c(c)], 1),
    "one not read": lambda m, a, b, c: torch.cat([m.a(a), m.c(c)], 1),
    "one layer reads all, last one first": lambda m, a, b, c: m.whole(torch.cat([c, b, a], 1)),
}


def _reached(pruner, name, side, place):
    """Every layer with a channel that has to go once the one at *place* of the layer *name* does."""
    graph, layer = pruner.dep_graph, pruner.name_to_module[name]
    cut = getattr(graph.get_pruner_of_module(layer), f"prune_{side}_channels")
    return {(pruner.module_to_name.get(dep.target.module), int(i))
            for dep, idxs in dependency_group(graph, layer, cut, [place]) for i in idxs}


@BUILDERS
@pytest.mark.parametrize("use", USES.values(), ids=USES)
@pytest.mark.parametrize("split", SPLITS.values(), ids=SPLITS)
def test_each_part_of_a_split_has_its_own_channels(split, use, builder):
    pruner = dp.DepthPruner(_Parted(*split, use).eval(), IMAGES, residual_groups=False, graph_builder_cls=builder)
    layers, reached = pruner.name_to_module, partial(_reached, pruner)
    start = 0
    for name, size in zip("abc", split[0]):
        if name in layers:
            assert {place for layer, place in reached(name, "in", size - 1) if layer == "stem"} == {start + size - 1}
            assert {row for row in reached("stem", "out", start) if row[0] in ("a", "b", "c")} == {(name, 0)}
        start += size
    if "whole" in layers:
        a, b, c = torch.arange(12).split(split[0])
        for place, channel in enumerate(torch.cat([c, b, a]).tolist()):
            assert {i for layer, i in reached("stem", "out", channel) if layer == "whole"} == {place}


class _Joined(nn.Module):
    """The layer *side* reads what the stem gives, and behind it the last quarter of its *axis* once more.

    *way* comes in front of that, and *back* behind it.
    """

    def __init__(self, layer, axis, width, way=lambda m, y: torch.relu(y), back=lambda y: y):
        super().__init__()
        self.stem, self.side, self.axis = layer(6, 12), layer(width, 4), axis
        self.scale = nn.Parameter(torch.ones(1, 12, 1, 1))
        self.way, self.back = way, back

    def forward(self, x):
        y = self.way(self, self.stem(x))
        half = y.chunk(2, self.axis)[1]
        return self.side(self.back(torch.cat([y, half.chunk(2, self.axis)[1]], self.axis)))


def _read_places(model, x, builder):
    """The places at which *side* reads the stem's channels 2 and 10."""
    pruner = dp.DepthPruner(model, x, residual_groups=False, graph_builder_cls=builder)
    return [{place for name, place in _reached(pruner, "stem", "out", channel) if name == "side"}
            for channel in (2, 10)]


@BUILDERS
@pytest.mark.parametrize("from_end", [False, True], ids=["from the start", "from the end"])
@pytest.mark.parametrize("layer, shape, axis, along_channels", [
    (nn.Linear, (2, 8, 6), 2, True), (nn.Linear, (2, 8, 6), 1, False),
    (nn.Linear, (2, 4, 8, 6), 3, True), (nn.Linear, (2, 4, 8, 6), 1, False),
    (nn.Conv1d, (2, 6, 8), 1, True), (nn.Conv1d, (2, 6, 8), 2, False),
    (nn.Conv2d, (2, 6, 4, 8), 1, True), (nn.Conv2d, (2, 6, 4, 8), 3, False),
    # Another axis is as long as the 12 channels.
    (nn.Linear, (2, 12, 6), 2, True), (nn.Linear, (2, 12, 6), 1, False),
    (nn.Linear, (2, 12, 12, 6), 3, True), (nn.Linear, (2, 12, 12, 6), 2, False),
    (nn.Conv1d, (2, 6, 12), 1, True), (nn.Conv1d, (2, 6, 12), 2, False),
    (nn.Conv2d, (2, 6, 12, 12), 1, True), (nn.Conv2d, (2, 6, 12, 12), 3, False)])
def test_the_layers_in_front_tell_which_axis_holds_the_channels(layer, shape, axis, along_channels, from_end, builder):
    layer = layer if layer is nn.Linear else partial(layer, kernel_size=1)
    model = _Joined(layer, axis - from_end * len(shape), 15 if along_channels else 12)
    assert _read_places(model, torch.randn(shape), builder) == [{2}, {10, 13} if along_channels else {10}]


@BUILDERS
@pytest.mark.parametrize("shape, axis, along_channels", [
    ((2, 6, 5, 8), -1, True), ((2, 6, 5, 12), 3, True), ((2, 6, 11, 5), 1, False), ((2, 6, 22, 5), 1, False)],
    ids=["the channels", "beside an axis as long", "the rows", "many rows"])
def test_channels_that_moved_are_found_by_their_number(shape, axis, along_channels, builder):
    """They are the last axis there, and the layer in front has them as its second one."""
    model = _Joined(partial(nn.Conv2d, kernel_size=1), axis, 15 if along_channels else 12,
                    way=lambda m, y: y.permute(0, 2, 3, 1), back=lambda y: y.permute(0, 3, 1, 2))
    assert _read_places(model, torch.randn(shape), builder) == [{2}, {10, 13} if along_channels else {10}]


@BUILDERS
def test_a_scale_does_not_tell_where_the_channels_are(builder):
    """The images are as wide as they have channels."""
    model = _Joined(partial(nn.Conv2d, kernel_size=1), 1, 15, way=lambda m, y: m.scale * y)
    assert _read_places(model, torch.randn(2, 6, 5, 12), builder) == [{2}, {10, 13}]


@BUILDERS
def test_a_split_divides_channels_that_are_one_axis_with_others(builder):
    """No axis is as long as the layer in front has channels."""
    model = _Parted((144, 144, 144), lambda y: y.flatten(1).chunk(3, 1), USES["added"])
    model.a, model.b, model.c = (nn.Linear(144, 4) for _ in range(3))
    pruner = dp.DepthPruner(model, IMAGES, residual_groups=False, graph_builder_cls=builder)
    read = {row for row in _reached(pruner, "stem", "out", 6) if row[0] in ("a", "b", "c")}
    assert read == {("b", place) for place in range(72, 108)}


class _Turned(nn.Module):
    """The two halves of each head change places, as in a rotary embedding."""

    def __init__(self, heads):
        super().__init__()
        self.stem, self.side, self.heads = nn.Linear(6, 12), nn.Linear(12, 4), heads

    def forward(self, x):
        size = 12 // self.heads
        y = self.stem(x).view(2, 5, self.heads, size).transpose(1, 2)
        turned = torch.cat([-y[..., size // 2:], y[..., :size // 2]], -1)
        return self.side(turned.transpose(1, 2).reshape(2, 5, 12))


@BUILDERS
@pytest.mark.parametrize("heads", [3, 1])
def test_a_concat_within_a_head_puts_no_channels_behind_others(heads, builder):
    """If Torch-Pruning follows one in attention, it never returns."""
    assert _read_places(_Turned(heads), torch.randn(2, 5, 6), builder) == [{2}, {10}]


def test_a_language_model_ranks_its_layers_without_addition_groups():
    """Only a unit that removes whole heads could take channels from q_proj and o_proj."""
    pruner = dp.DepthPruner(
        tiny_qwen3(), torch.randint(0, 100, (2, 12)), residual_groups=False, width_importance=_magnitude(),
        depth_importance=dp.AggregateDepthImportance(_magnitude()), graph_builder_cls=dp.DynamoGraphBuilder,
        output_transform=lambda out: out.logits)
    scores = {scored.group.label.rpartition(".")[2]: scored.importance for scored in dp.score_pruning_groups(
        dp.discover_pruning_groups(pruner), pruner.depth_importance)}
    assert {name for name, score in scores.items() if score == float("inf")} == {"q_proj", "o_proj"}
    assert len(scores) == 8


@BUILDERS
def test_the_search_for_the_layer_in_front_takes_each_way_once(builder):
    """There are 2 ** 40 of them."""
    def sums(m, y):
        for _ in range(40):
            y = y + torch.relu(y)
        return y

    assert _read_places(_Joined(partial(nn.Conv2d, kernel_size=1), 1, 15, way=sums), torch.randn(2, 6, 2, 2), builder)


class _Recurrent(nn.Module):
    def __init__(self):
        super().__init__()
        self.first, self.lstm, self.last = nn.Linear(4, 8), nn.LSTM(8, 6, batch_first=True), nn.Linear(6, 3)

    def forward(self, x):
        return self.last(self.lstm(self.first(x))[0])


@pytest.mark.parametrize("label", ["first", "last"])
def test_the_search_ends_at_a_channel_that_its_layer_does_not_have(label, monkeypatch):
    """PyTorch computes an LSTM as sums and splits, one after the other for each place of the sequence."""
    monkeypatch.setattr(torch.backends.mkldnn, "enabled", False)  # With it, as on Linux, an LSTM is a single step.
    pruner = dp.DepthPruner(_Recurrent().eval(), torch.randn(2, 10, 4), graph_builder_cls=dp.DynamoGraphBuilder,
                            depth_importance=dp.AggregateDepthImportance(_magnitude()),
                            width_importance=_magnitude(), residual_groups=False)
    steps, add_dep = count(1), Group.add_dep

    def counted(group, dep, idxs):
        assert next(steps) < 1000
        add_dep(group, dep, idxs)

    monkeypatch.setattr(Group, "add_dep", counted)
    [group] = [group for group in dp.discover_pruning_groups(pruner) if group.label == label]
    [scored] = dp.score_pruning_groups([group], pruner.depth_importance)
    assert scored.importance == float("inf")
    assert "does not map channels one to one" in scored.group.unsupported_reason
    edges = [dep for node in pruner.dep_graph.module2node.values() for dep in node.dependencies]
    assert {len(dep.index_mapping) for dep in edges} == {2}  # As Torch-Pruning made them.


def test_a_pruner_of_your_own_may_leave_the_width_open():
    class Own(tp.function.LinearPruner):
        def get_in_channels(self, layer):
            return None

    own = Own()
    pruner = dp.DepthPruner(nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2)), torch.randn(2, 4),
                            customized_pruners={nn.Linear: own})
    first, last = (pruner.model.get_submodule(name) for name in "02")
    group = dependency_group(pruner.dep_graph, first, own.prune_out_channels, [0, 1])
    assert [dep.target.module for dep, _ in group if dep.target.module in (first, last)] == [first, last]


def test_a_search_starts_at_a_channel_that_the_layer_has():
    """No layer follows the last one, so the search takes no step at which it could notice."""
    pruner = dp.DepthPruner(nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2)), torch.randn(2, 4))
    last = pruner.model.get_submodule("2")
    assert len(dependency_group(pruner.dep_graph, last, tp.prune_linear_out_channels, [0, 1])) == 1
    with pytest.raises(dp.InvalidWidthPlan, match="index 2 of 2 .*, which has 2 channels"):
        dependency_group(pruner.dep_graph, last, tp.prune_linear_out_channels, [0, 2])
