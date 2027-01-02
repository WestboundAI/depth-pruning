# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""Does a cut leave every layer the channels that it reads? Try it on random numbers.

A width edit takes channels out of some layers. Out of the layers that read
them it takes the weights at the places that Torch-Pruning names. The calls
in between can then give other channels than before, and nothing fails: once
channel 1 of ``y`` is gone, ``y[:, :3]`` takes channel 3 as well, and behind
``y.flip(1)`` the weights of other channels go.

:func:`misread` makes these calls on random numbers, with every channel and
without those that go. A layer has to find the same numbers both times,
apart from those at the places where it loses its weights.

A call that mixes channels, such as a mean or attention, gives other numbers
once some channels are gone. That is right as long as it treats all channels
alike: if they come in another order, the result has to stay the same, or to
come in that order too. Sorting them does not pass, nor does a filter over
neighbours. The next call then reads new random numbers.

Channels that a call has moved can only be moved back. No call may calculate
with them or write into them, even if the result looks right:
``y[:, :3].clamp_(-10, 10)`` changes no number of the trial, and larger ones
in the model.

What a layer does with its channels is not judged. The same goes for a call
that reads weights of its own, such as a group norm, if these go at the same
places. It is a layer, written in another way.

No operation is known by its name. It makes no difference what a model does
to its channels, or how it spells that. A call that fails on random numbers
tells nothing, so the channels in front of it stay.
"""

from __future__ import annotations

import math
import operator
from collections.abc import Callable, Iterable, Mapping
from contextlib import suppress
from dataclasses import dataclass
from functools import lru_cache, partial
from itertools import count
from typing import Any, NamedTuple

import torch
from torch import nn
from torch.func import functional_call
from torch.fx import GraphModule, Node, map_arg
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten, tree_leaves, tree_map, tree_map_only, tree_unflatten

from depth_pruning._types import TORCH_ACTIVATIONS, hands_input_on
from depth_pruning.graph.ops import SPLIT_TARGETS, data_inputs, is_foreign, reads_type
from depth_pruning.utils.example_run import rng_restore_point, state_devices, train_modes_kept

Places = tuple[int, tuple[int, ...]]
"""The length of an axis, and the places on it that go."""

Found = list[dict[int, Places] | None]
"""For each tensor the places that go, by axis from the last one, or ``None`` if it would hold other numbers."""

_FULL_PRECISION = {torch.float16: torch.float32, torch.bfloat16: torch.float32}
"""What a CPU calculates faster, and with less rounding to tell from other channels."""

_NUMBERS = (torch.Tensor, float, complex, bool)
"""What can show a channel in the result of a call. A whole number is a size or a place."""


class _Refusal(Exception):
    """Says why the channels cannot go."""


@dataclass(frozen=True)
class Cut:
    """What a layer or a parameter loses: channels *made*, of the *width* that it gives, and channels *read*.

    *axis* is the one of its output that holds the channels, counted from
    the last one. It is ``None`` for a layer that leaves the channels of its
    input in place, like a norm.
    """

    axis: int | None
    width: int
    made: tuple[int, ...]
    read: tuple[int, ...]


class _Numbers(NamedTuple):
    """What a node gives with every channel, with *other* numbers in those that go, and with those that are *left*."""

    full: Any
    other: Any
    left: Any


_NOTHING = _Numbers((), (), ())


def places_gone(places: Iterable[int], size: int) -> torch.Tensor:
    """Which of *size* places are among *places*."""
    gone = torch.zeros(size, dtype=torch.bool)
    gone[list(places)] = True
    return gone


def _without(tensor: torch.Tensor, lost: Mapping[int, Places]) -> torch.Tensor:
    """*tensor* without the places *lost* on each axis."""
    for axis, (size, places) in lost.items():
        tensor = tensor.index_select(axis, (~places_gone(places, size)).nonzero()[:, 0])
    return tensor


def _is_whole(tensor: torch.Tensor) -> bool:
    return not (tensor.is_floating_point() or tensor.is_complex() or tensor.dtype is torch.bool)


def _writable(tensor: torch.Tensor) -> torch.Tensor:
    """*tensor*, or a copy of it if several of its places share a number."""
    repeats = any(size > 1 and step == 0 for size, step in zip(tensor.shape, tensor.stride()))
    return tensor.clone(memory_format=torch.contiguous_format) if repeats else tensor


def _same(one: Any, two: Any) -> bool:
    """Whether *one* and *two* are the same to the last bit."""
    return torch.equal(one, two) if isinstance(one, torch.Tensor) else one == two


def _alike(one: torch.Tensor, two: torch.Tensor) -> bool:
    """Whether *one* and *two* hold the same numbers, up to rounding."""
    if one.shape != two.shape or not (one.is_floating_point() or one.is_complex()):
        return False
    most = float(two.abs().nan_to_num(0, 0, 0).max())
    return torch.allclose(one, two, rtol=1e-5, atol=1e-5 * most, equal_nan=True)


def _lost(full: torch.Tensor, other: torch.Tensor, left: torch.Tensor) -> dict[int, Places] | None:
    """The places of *full* that are gone in *left*, by axis, or ``None`` if *left* holds other numbers than the rest.

    Axes count from the last one. Every place that goes holds other numbers
    in *other*.
    """
    if full.shape != other.shape:
        return None
    changed, lost = full != other, {}
    for axis, (size, rest) in enumerate(zip(full.shape, left.shape), -full.dim()):
        if rest < size:
            most, places = changed.movedim(axis, 0).reshape(size, -1).sum(1).topk(size - rest)
            if not most.all():
                return None
            lost[axis] = size, tuple(sorted(places.tolist()))
    for axis, (size, places) in lost.items() if len(lost) > 1 else ():  # Also where the other axes lose nothing?
        still = _without(changed, {each: lost[each] for each in lost if each != axis}).movedim(axis, 0)
        if still.numel() and not still.reshape(size, -1).any(1)[list(places)].all():
            return None
    return lost if _same(_without(full, lost), left) and _same(_without(other, lost), left) else None


_FACTORS = torch.tensor([2.0 ** 60, -2.0 ** 60, 2.0 ** -60, -2.0 ** -60], device="cpu")


def _exchanged(turn: int, tensor: torch.Tensor) -> torch.Tensor:
    """Another number for each number of *tensor*, the same one wherever it stands.

    It is very large or very small, and has the same sign or the other one.
    Which of the four depends on the number, and changes with each *turn*.
    Whole and complex numbers all go far up.
    """
    if not tensor.is_floating_point():
        return tensor + 2 ** 20
    return tensor * _FACTORS[((tensor.frexp().mantissa.double().abs() * 1e6).long() + turn) % 4]


_EXCHANGES = [partial(_exchanged, turn) for turn in range(4)]


def _reach(*tensors: torch.Tensor) -> tuple[float, float] | None:
    """The lowest and the highest number in *tensors*, or ``None`` if some are infinite.

    Where they hardly differ, it is three quarters of theirs and themselves,
    or 0 and 1 for zeros.
    """
    if any(tensor.is_complex() or tensor.dtype is torch.bool or not tensor.numel() for tensor in tensors):
        return None
    ends = [end.item() for tensor in tensors for end in tensor.aminmax()]
    if not all(map(math.isfinite, ends)):
        return None
    low, high, most = min(ends), max(ends), max(ends, key=abs)
    if high - low <= abs(most) / 8 and not _is_whole(tensors[0]):
        low, high = sorted((most * 3 / 4, most)) if most else (0.0, 1.0)
    return low, high


def _is_even(numbers: _Numbers, agree: Callable[[torch.Tensor, torch.Tensor], bool]) -> bool:
    """Whether all places hold the same on every axis that is shorter in what is left."""
    axes = [axis for axis, (size, rest) in enumerate(zip(numbers.full.shape, numbers.left.shape)) if size != rest]
    return all(
        agree(_in_order(tensor, {axis: torch.zeros(tensor.shape[axis], dtype=torch.long)}), tensor)
        for tensor in numbers for axis in axes)


# Calls that need no trial


class _Tags(TorchDispatchMode):
    """Collects the tags that PyTorch gives to each operation that runs."""

    def __init__(self):
        super().__init__()
        self.found: list[list[torch.Tag]] = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.found.append(func.tags)
        return func(*args, **(kwargs or {}))


def _is_pointwise(run: Callable[..., Any], *args: Any, **kwargs: Any) -> bool:
    """Whether *run* makes each number from those at the same place, as PyTorch tags its operations."""
    try:
        with _Tags() as tags:
            run(*args, **kwargs)
    except Exception:  # It needs another shape, like a softmax over the channels of an image.
        return False
    return all(torch.Tag.pointwise in found for found in tags.found)


_TENSOR = object()
"""Stands for a tensor in the arguments of a call."""


@lru_cache(maxsize=1024)
def _is_elementwise(target: Any, args: tuple[Any, ...], kwargs: tuple[tuple[str, Any], ...]) -> bool:
    """Whether a function or method of PyTorch makes each number from those at the same place."""
    args, kwargs = tree_map(lambda arg: torch.zeros(2) if arg is _TENSOR else arg, (args, dict(kwargs)))
    return _is_pointwise(target if callable(target) else getattr(torch.Tensor, target), *args, **kwargs)


def _stand_in(value: Node) -> Any:
    """What takes the place of *value* in the arguments of a call: a tensor, or what a tensor answers."""
    return value.target(torch.zeros(2), value.args[1]) if reads_type(value) else _TENSOR


def _keeps_places(node: Node, modules: Mapping[str, nn.Module]) -> bool:
    """Whether the call *node* hands its input on, or changes each number by itself."""
    if node.op == "call_module":
        layer = modules[node.target]
        if type(layer) not in TORCH_ACTIVATIONS:
            return hands_input_on(layer)
        return _is_pointwise(layer, torch.zeros(2))
    if is_foreign(node):
        return False
    args, kwargs = map_arg((node.args, node.kwargs), _stand_in)
    try:
        return _is_elementwise(node.target, tuple(args), tuple(kwargs.items()))
    except TypeError:  # It takes a list.
        return False


def _to_try(modules: Mapping[str, nn.Module], cuts: Mapping[Node, Cut]) -> set[Node]:
    """The layers and calls whose numbers can tell something.

    Layers divide the graph into parts. A channel stays in its place in every
    part whose calls all keep the places. A value from elsewhere can be too
    long for fewer channels, though, and its part needs a trial.
    """
    nodes = [node for node, cut in cuts.items() if cut.made]
    reached = set(nodes)
    for node in nodes:  # The list grows by what reads them.
        new = [user for user in node.users
               if user not in cuts and user.op != "output" and user not in reached and not reads_type(user)]
        nodes += new
        reached.update(new)
    parts: dict[Node, list[Node]] = {}
    for start in nodes:
        if start in parts:
            continue
        part = parts[start] = [start]
        for node in part:  # It grows by what its calls read, and by the calls that read it.
            near = [user for user in node.users if user not in cuts] + ([] if node in cuts else data_inputs(node))
            for other in near:
                if other in reached and other not in parts:
                    parts[other] = part
                    part.append(other)
    nodes = [node for node in nodes if node not in cuts and not (
        reached.issuperset(data_inputs(node)) and _keeps_places(node, modules))]
    asked: set[Node] = set()
    for node in nodes:  # A norm has its channels on the axis on which it reads them.
        if node not in asked:
            asked.update(parts[node])
            nodes += [arg for norm in parts[node] if norm in cuts and cuts[norm].axis is None
                      for arg in norm.all_input_nodes if arg in parts]
    return asked


# The trial


class _OnCPU(TorchDispatchMode):
    """Keeps all numbers on the CPU, in full precision.

    One that is drawn at random belongs to no channel and is a 1. The same
    goes for memory that nothing was written into yet.
    """

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        args, kwargs = tree_map_only((torch.device, torch.dtype), self.instead, (args, kwargs or {}))
        result = func(*args, **kwargs)
        if torch.Tag.nondeterministic_seeded in func.tags or "empty" in func._schema.name:
            tree_map_only(torch.Tensor, lambda tensor: tensor.fill_(1), result)
        return result

    @staticmethod
    def instead(of: torch.device | torch.dtype) -> torch.device | torch.dtype:
        return torch.device("cpu") if isinstance(of, torch.device) else _FULL_PRECISION.get(of, of)


class _Trial:
    """Runs the calls among the nodes *asked* on random numbers.

    The channels that go have the highest numbers of all, or the lowest, so
    that they would go to one end in a sorted list. One run is enough as
    long as PyTorch makes all the calls and none gives whole numbers. Of
    further ones, every second mirrors the numbers, and two of four take
    very large ones: they show the limits that other functions set.
    """

    def __init__(self, gm: GraphModule, modules: Mapping[str, nn.Module], cuts: Mapping[Node, Cut],
                 example: Callable[[], Mapping[Node, Any]], asked: set[Node], run: int):
        self.gm, self.modules, self.cuts, self.example, self.asked = gm, modules, cuts, example, asked
        self.random, self.sign = torch.Generator().manual_seed(run // 2), (-1) ** run
        self.reach, self.power = ((-9e8, 9e8), 20) if run // 2 % 2 else ((-9.0, 9.0), 2)
        self.values: dict[Node, _Numbers] = {}
        self.memory: dict[tuple[int, torch.dtype], _Numbers] = {}  # What attributes of the model lie in.
        self.known: dict[Node, tuple[list[int] | None, Found]] = {}  # Each with the versions of its tensors.
        self.counts: set[Node] = set()  # What depends on the number of channels and on none of them.
        self.moved: list[Node] = []  # The calls that give other channels, the first one first.
        self.rows = 32  # The fewest numbers of a channel in one tensor, as far as it matters.
        self.whole = False  # Whether some are whole, or only yes and no, so that two channels can have the same.
        self.own_code = False  # Whether some function is no part of PyTorch.

    def run(self) -> None:
        """Visit the nodes in the order of the graph, up to the first one with a reason against the cuts."""
        visited: set[Node] = set()
        for node in self.gm.graph.nodes:
            if node not in self.cuts and not any(map(self.is_changed, node.all_input_nodes)):
                continue
            self.visit(node)
            visited.add(node)
            for arg in node.all_input_nodes:
                if visited.issuperset(arg.users):
                    self.forget(arg)

    def runs(self) -> int:
        """How many runs it takes until no change can have stayed hidden.

        Two channels of signs, or of other whole numbers, can be the same in
        every second row, or in all of them as long as the numbers are small.
        """
        if not (self.whole or self.own_code):
            return 1
        return max(28 // self.rows * (4 if self.own_code else 1), 8)

    # What is known of a node

    def tensors(self, node: Node) -> list[_Numbers]:
        """The tensors that *node* gives, and as such each number that is no whole one, and so no size."""
        leaves = zip(*map(tree_leaves, self.values.get(node, _NOTHING)))
        return [_Numbers(*map(torch.as_tensor, numbers)) for numbers in leaves if isinstance(numbers[0], _NUMBERS)]

    def know(self, node: Node, found: Found) -> None:
        """Keep what is lost in each tensor of *node* as it is now."""
        self.known[node] = [tensor._version for numbers in self.tensors(node) for tensor in numbers], found
        for numbers, lost in zip(self.tensors(node), found):
            for size, _ in (lost or {}).values():
                self.rows = min(self.rows, max(numbers.full.numel() // size, 1))
                self.whole |= not (numbers.full.is_floating_point() or numbers.full.is_complex())

    def agree(self, made_by: Node, one: torch.Tensor, two: torch.Tensor) -> bool:
        """Whether *one* and *two* hold the same numbers, up to the rounding of the call that they were *made_by*.

        A call that only moves numbers does not round. A difference in small
        ones, beside much larger ones, looks like rounding and is a channel
        that moved.
        """
        return _same(one, two) or _alike(one, two) and not self.only_moves(made_by)

    def lost_in(self, node: Node) -> Found:
        """What :func:`_lost` finds in each tensor that *node* gives, now that later calls may have written into it.

        If there are fewer of them, all have moved: the last one is another.
        """
        versions = [tensor._version for numbers in self.tensors(node) for tensor in numbers]
        if node not in self.known or self.known[node][0] not in (None, versions):
            self.counts.discard(node)
            found = [_lost(*numbers) for numbers in self.tensors(node)]
            full, _, left = (len(tree_leaves(value)) for value in self.values.get(node, _NOTHING))
            self.know(node, found if full == left else [None] * max(len(found), 1))
        return self.known[node][1]

    def forget(self, node: Node) -> None:
        """Free the numbers of *node*, which nothing reads any more, and keep what is lost in them."""
        self.known[node] = None, self.lost_in(node)
        self.values[node] = _NOTHING

    def is_changed(self, node: Node) -> bool:
        """Whether the cut changes what *node* gives, as far as the run has come."""
        if node not in self.values:
            return False
        full, _, left = map(tree_leaves, self.values[node])
        return any(self.lost_in(node)) or None in self.lost_in(node) or any(
            one != two for one, two in zip(full, left) if not isinstance(one, torch.Tensor))

    def is_moved(self, node: Node) -> bool:
        """Whether *node* gives other channels without those that go."""
        return None in self.lost_in(node) and node not in self.counts

    def refuse_moved(self, node: Node) -> None:
        """Let *node* read no channels that moved. The reason names the first call that moved some."""
        read = [arg for arg in node.all_input_nodes if self.is_moved(arg)]
        if read:
            raise _Refusal(f"the call {(self.moved or read)[0].name} would give other channels once these are gone")

    def only_moves(self, node: Node) -> bool:
        """Whether the call *node* makes no number from those that it reads: it hands them on, whatever their size.

        What it leaves in its arguments counts as well. Half or twice a number
        passes, and the opposite one: no size and no sign can hide that.
        """
        def after(change: Callable[[torch.Tensor], torch.Tensor]) -> list[Any]:
            read = {arg: tree_map_only(torch.Tensor, change, self.values[arg].full) for arg in node.all_input_nodes}
            return tree_leaves((self.call(node, read.__getitem__), list(read.values())))

        with suppress(Exception):  # Not if it takes only some numbers.
            return all(
                all(_same(one, other) for other in others)
                or all(_same(change(one), other) for change, other in zip(_EXCHANGES, others))
                for one, *others in zip(*map(after, (torch.clone, *_EXCHANGES)), strict=True))
        return False

    # Numbers

    def make(self, node: Node, lost: Mapping[int, Places]) -> None:
        """Give *node* random numbers in the shapes of the example run, of which the places *lost* go."""
        made = []
        leaves, spec = tree_flatten(self.example()[node])
        for leaf in leaves:
            if isinstance(leaf, torch.Tensor):
                here = {axis: gone for axis, gone in lost.items()
                        if leaf.dim() >= -axis and leaf.shape[axis] == gone[0]}
                made.append(self.around(_without(self.drawn(leaf), here), here))
            else:
                made.append((leaf,) * 3)
        self.values[node] = _Numbers(*(tree_unflatten([numbers[way] for numbers in made], spec) for way in range(3)))

    def attribute(self, name: str) -> _Numbers:
        """Random numbers for the tensor *name* of the model. Two names for the same memory share them."""
        tensor = operator.attrgetter(name)(self.gm)
        if not isinstance(tensor, torch.Tensor):  # An export keeps a block without gradients as a graph of its own.
            return _Numbers(tensor, tensor, tensor)
        tensor = tensor.detach()
        key = tensor.untyped_storage().data_ptr(), tensor.dtype
        if key not in self.memory:
            self.memory[key] = self.around(self.drawn(tensor.new_empty(0).set_(tensor.untyped_storage())), {})
        return _Numbers(*(numbers.as_strided(tensor.shape, tensor.stride(), tensor.storage_offset())
                          for numbers in self.memory[key]))

    def drawn(self, like: torch.Tensor, reach: tuple[float, float] | None = None) -> torch.Tensor:
        """Random numbers of all sizes in the shape of *like*, within *reach* (:func:`_reach`).

        Most are near 0, or near the end of *reach* that is next to it. In a
        run that mirrors them, most are near the other end. Whole ones stay,
        because they can be places.
        """
        if _is_whole(like):
            return like.cpu()
        low, high = reach or self.reach
        start, half = min(max(low, 0), high), (high - low) / 2  # It starts at 0, or at the end next to it.
        numbers = torch.rand((*like.shape, 1 + like.is_complex()), generator=self.random) * 2 - 1
        away = half * (numbers + 1 - (start - low) / half) * numbers ** self.power
        numbers = start + away if self.sign > 0 else low + high - start - away
        numbers = torch.view_as_complex(numbers) if like.is_complex() else numbers[..., 0]
        return numbers > 0 if like.dtype is torch.bool else numbers.to(_FULL_PRECISION.get(like.dtype, like.dtype))

    def around(self, left: torch.Tensor, lost: Mapping[int, Places],
               reach: tuple[float, float] | None = None) -> _Numbers:
        """*left*, and twice with the places *lost* in it. They get numbers at one end of *reach*, then at the other.

        So close to the end, there are hardly any others.
        """
        (low, high), ways = reach or self.reach, [left, left]
        for axis, (size, places) in lost.items():
            shape = list(ways[0].shape)
            shape[axis] = len(places)
            order = places_gone(places, size).to(torch.uint8).argsort(stable=True).argsort()
            for way, kept in enumerate(ways):
                inwards = (high - low) / 1000 * torch.rand(shape, generator=self.random)
                more = high - inwards if (-1) ** way == self.sign else low + inwards
                more = more > 0 if kept.dtype is torch.bool else more.round() if _is_whole(kept) else more
                more = more.to(kept.dtype)
                ways[way] = torch.cat([kept, more], axis).index_select(axis, order)
        return _Numbers(*(tensor.clone() for tensor in (*ways, left)))

    # Nodes

    def visit(self, node: Node) -> None:
        try:
            if node.op == "output" or node in self.cuts:
                self.visit_layer(node, self.cuts.get(node))
            else:
                self.visit_call(node)
        except _Refusal:
            raise
        except Exception as error:
            why = str(error).partition("\n")[0]
            raise _Refusal(f"the call {node.name} cannot be tried: {type(error).__name__}: {why}") from error

    def visit_layer(self, node: Node, cut: Cut | None) -> None:
        """Compare what the layer *node* no longer reads with what is gone, and give it new numbers."""
        self.refuse_moved(node)
        if cut is None:
            return  # The output takes any number of channels.
        read = [lost for arg in node.all_input_nodes for lost in self.lost_in(arg) if lost is not None]
        own = cut.axis if cut.axis is not None else next((axis for lost in read for axis in lost), None)
        gone = {lost[own] for lost in read if own in lost}
        known = any(arg in self.asked or arg in self.values for arg in node.all_input_nodes)
        if known and ({places for _, places in gone} or {()}) != {cut.read}:
            raise _Refusal(f"the layer {node.target} would not lose the weights of just these channels")
        passed = {axis: places for lost in read for axis, places in lost.items() if axis != own}
        if node in self.asked and own is not None:
            width = cut.width if cut.axis is not None else next(iter(gone))[0]
            self.make(node, {**passed, own: (width, cut.made)})
        elif passed:
            self.make(node, passed)

    def visit_call(self, node: Node) -> None:
        """Make the call *node* with every channel, with other numbers in those that go, and without them.

        The next call gets new numbers, as low and as high as those that this
        one gave. An activation can have made many of them the same, and a
        loss can take none above 1.
        """
        for arg in node.all_input_nodes:
            if arg not in self.values:  # The cut does not reach it.
                if arg.op == "get_attr":
                    self.values[arg] = self.attribute(arg.target)
                elif arg.op in ("placeholder", "call_module"):
                    self.make(arg, {})
                else:
                    self.visit(arg)
        if any(map(self.is_moved, node.all_input_nodes)) and not self.only_moves(node):
            self.refuse_moved(node)
        lost = {arg: self.lost_in(arg) for arg in node.all_input_nodes}
        self.own_code |= self.has_own_code(node)
        full, other = (self.call(node, lambda arg: self.values[arg][way]) for way in range(2))
        try:
            left = self.call(node, lambda arg: self.values[arg].left, self.args_left(node))
        except Exception as error:
            raise _Refusal(f"the call {node.name} would fail once these are gone") from error
        self.values[node] = _Numbers(*tree_map_only(torch.Tensor, _writable, (full, other, left)))
        found = self.lost_in(node)
        fair = self.settle(node, lost) if None in found else found
        for numbers, gone in zip(self.tensors(node), fair):
            if gone is not None:
                reach = _reach(numbers.full, numbers.other)
                for tensor, new in zip(numbers, self.around(self.drawn(numbers.left, reach), gone, reach)):
                    tensor.copy_(new)
        self.know(node, fair)
        if any(map(self.is_moved, (node, *node.all_input_nodes))):  # It can write into what it reads.
            self.moved.append(node)

    def call(self, node: Node, value: Callable[[Node], Any], args: tuple[Any, ...] | None = None) -> Any:
        """Make the call *node* with the *value* of each argument, or of each of *args*."""
        args, kwargs = map_arg((node.args if args is None else args, node.kwargs), value)
        with _OnCPU():
            if node.op == "call_method":
                return getattr(args[0], node.target)(*args[1:], **kwargs)
            if node.op != "call_module":
                return node.target(*args, **kwargs)
            layer = self.modules[node.target]
            state = {name: tensor.detach().to("cpu", _FULL_PRECISION.get(tensor.dtype, tensor.dtype), copy=True)
                     for tensors in (layer.named_parameters, layer.named_buffers) for name, tensor in tensors()}
            with train_modes_kept(layer):
                return functional_call(layer.eval(), state, args, kwargs)

    def has_own_code(self, node: Node) -> bool:
        """Whether the call *node* is no single operation of PyTorch. It can do something else with large numbers."""
        if node.op == "call_module":
            return type(self.modules[node.target]).__module__.partition(".")[0] != "torch"
        return is_foreign(node) or any(isinstance(self.values[arg].full, nn.Module) for arg in node.all_input_nodes)

    def args_left(self, node: Node) -> tuple[Any, ...]:
        """The arguments of the call *node* after the edit.

        A split loses the size of a part if all that reads the part can go
        (:func:`~depth_pruning.graph.rewrite.merges.update_split_args`).
        """
        sizes = node.args[1] if node.op == "call_function" and node.target in SPLIT_TARGETS and node.args[1:] else None
        parts = {user: user.args[1] if user.target is operator.getitem else None for user in node.users}
        if not isinstance(sizes, (list, tuple)) or any(type(size) is not int for size in sizes) or any(
                type(part) is not int or part < 0 for part in parts.values()):
            return node.args
        stay = {part for user, part in parts.items() if not self.goes(user)}
        return node.args[0], [0 if part in parts.values() and part not in stay else size
                              for part, size in enumerate(sizes)], *node.args[2:]

    def goes(self, node: Node) -> bool:
        """Whether only cut layers read *node*, directly or behind other layers. They go with it."""
        return all(user in self.cuts or user.op == "call_module" and self.goes(user) for user in node.users)

    def settle(self, node: Node, lost: Mapping[Node, Found]) -> Found:
        """What the call *node* loses, for each tensor that would hold other numbers, if it treats all channels alike.

        A call that is a layer, by the weights that it reads, loses the same places as these.
        """
        found = list(self.lost_in(node))
        read = [each for arg, given in lost.items() if arg not in self.counts for each in given]
        moved = {index: numbers for index, numbers in enumerate(self.tensors(node)) if found[index] is None}
        sets = {gone for each in read if each for gone in each.values()}
        by_sizes = {(size, size - len(places)): (size, places) for size, places in sets}
        agree = partial(self.agree, node)
        if None not in read and not sets and all(_is_even(numbers, agree) for numbers in moved.values()):
            self.counts.add(node)
        if None in read or not sets or len(by_sizes) < len(sets) or not all(rest for _, rest in by_sizes):
            return found
        is_layer = len(sets) == 1 and not is_foreign(node) and any(
            arg.op == "get_attr" and arg in self.cuts for arg in node.all_input_nodes)
        tries = []
        for way in () if is_layer else (0, 1):
            orders = [dict(zip(sets, each)) for each in zip(*(
                self.orders((size, size - len(places))[way]) for size, places in sets))]
            first, *turned = (self.turned(node, 2 * way, lost, order) for order in orders)
            tries += [(order, first, each) for order, each in zip(orders[1:], turned)]
        for index, numbers in moved.items():
            sizes = zip(numbers.full.shape, numbers.left.shape) if numbers.full.dim() == numbers.left.dim() else [None]
            axes = {axis: by_sizes.get(pair) for axis, pair in enumerate(sizes, -numbers.full.dim())
                    if pair is None or pair[0] != pair[1]}
            if None not in axes.values() and all(
                    agree(turned[index], _in_order(first[index], {axis: order[gone] for axis, gone in axes.items()}))
                    for order, first, turned in tries):
                found[index] = axes
        return found

    def orders(self, size: int) -> list[torch.Tensor]:
        """*size* places in their order, and in two others that make up all orders.

        In one, each place goes to the next one of a random round. In the
        other, two neighbours of this round change places.
        """
        places, round_ = torch.arange(size), torch.randperm(size, generator=self.random)
        swap = places.clone()
        swap[round_[[0, -1]]] = round_[[-1, 0]]
        return [places, round_.roll(1)[round_.argsort()], swap]

    def turned(self, node: Node, way: int, lost: Mapping[Node, Found],
               orders: Mapping[Places, torch.Tensor]) -> list[torch.Tensor]:
        """The tensors that the call *node* gives if its channels come in other *orders*."""
        def value(arg: Node) -> Any:
            each = iter(lost[arg])
            return tree_map_only(torch.Tensor, lambda tensor: _in_order(tensor, {
                axis: orders[gone] for axis, gone in (next(each) or {}).items()}).clone(), self.values[arg][way])

        return [torch.as_tensor(leaf) for leaf in tree_leaves(self.call(node, value)) if isinstance(leaf, _NUMBERS)]


def _in_order(tensor: torch.Tensor, orders: Mapping[int, torch.Tensor]) -> torch.Tensor:
    """*tensor* with the places on each axis in another order."""
    for axis, order in orders.items():
        tensor = tensor.index_select(axis, order)
    return tensor


def misread(gm: GraphModule, modules: Mapping[str, nn.Module], cuts: Mapping[Node, Cut],
            example: Callable[[], Mapping[Node, Any]]) -> str | None:
    """Why *cuts* would leave a layer or the output of *gm* other channels than it reads now, or ``None``.

    *cuts* names what each call of a layer and each parameter loses, and
    *modules* the modules of *gm*. *example* returns what the inputs and the
    layers give on the example call, where only whole numbers need data. It
    is called only if one of the calls in between could move channels.
    """
    asked = _to_try(modules, cuts)
    if not asked:
        return None
    restore_rng = rng_restore_point(state_devices(gm, ()))
    try:
        with torch.inference_mode(False), torch.no_grad(), torch.device("cpu"):  # The first one turns gradients on.
            for run in count():
                trial = _Trial(gm, modules, cuts, example, asked, run)
                trial.run()
                if run + 1 >= trial.runs():
                    return None
    except _Refusal as refusal:
        return str(refusal)
    finally:
        restore_rng()


__all__ = ["Cut", "misread", "places_gone"]
