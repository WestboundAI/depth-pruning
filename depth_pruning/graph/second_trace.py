# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""Find out what in a trace follows a tensor, and let it go on following.

A model names a device or a number format itself, as in ``x.to("cpu")``, or
reads it from a tensor, as in ``mask.to(h.device)``. A trace can write down
the same value for both. So the model is traced a second time, under autocast
and with every tensor calling its device by another name (:class:`Way`). What
is another value there follows a tensor.

The first trace stays the graph. The second one only explains it, and only if
it takes the same steps (:func:`explains`). So what :func:`follow` then
changes has no effect where the model was traced: a tensor that is asked there
has the device and the number format that were written down.
"""

from __future__ import annotations

import logging
import operator
import sys
import threading
import warnings
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from contextlib import AbstractContextManager, ExitStack, contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from functools import partial, wraps
from typing import Any

import torch
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode
from torch.fx import Graph, GraphModule, Node
from torch.overrides import BaseTorchFunctionMode

from depth_pruning.graph.devices import DeviceFinder, names
from depth_pruning.graph.dropout import whole_view
from depth_pruning.graph.ops import CONVERSION_METHODS, data_inputs, leaves, limit, nearest, rewrite, target_name
from depth_pruning.graph.with_blocks import BLOCKS_META_KEY, Block

logger = logging.getLogger(__name__)

# Both tracers temporarily change classes shared by every thread. Hold the
# lock from before reading the original methods until all are restored.
TRACE_LOCK = threading.RLock()

SEEN_META_KEY = "depth_pruning_seen"
"""``node.meta`` key of a step in a fresh trace, for what the second trace shows of it (:class:`Seen`)."""
_LIMITS = ("min", "max", "eps", "tiny")
_CHECK = torch.ops.aten._assert_tensor_metadata.default
_MOVE = torch.ops.aten.to.dtype_layout
"""What an export writes for ``x.to(device)``. It keeps the number format of ``x`` if it gets none."""


# Tracing a second time


@dataclass(frozen=True)
class Way:
    """What is different while a model is traced a second time. ``None`` leaves it as it is.

    Attributes:
        home: The device of the model and its number format.
        other: The name that tensors on this device give it.
        lower: The number format that autocast gives to layers.
    """

    home: tuple[torch.device, torch.dtype]
    other: torch.device | None
    lower: torch.dtype | None

    @contextmanager
    def taken(self) -> Iterator[None]:
        """Trace the model in this block."""
        with record_layout(), ExitStack() as block:
            if self.lower is not None:
                block.enter_context(torch.autocast(self.home[0].type, self.lower))
                block.enter_context(_told(torch.Tensor, "dtype", partial(_note_asked, self.lower)))
            if self.other is not None:
                block.enter_context(_called(self.home[0], self.other))
            for name in CONVERSION_METHODS:
                block.enter_context(_run_here(name, _shown))
            yield


@contextmanager
def record_layout() -> Iterator[None]:
    """Keep ``contiguous()`` in both exports, even if the example needs no copy."""
    with TRACE_LOCK, _run_here("contiguous", _shown):
        yield


def _shown(own: Callable[..., Any], tensor: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
    """Call *own*, a conversion or ``contiguous``, so that an export shows it also where it changes nothing.

    Both return their input itself then. All later steps read the conversion
    in its place, and ``contiguous`` is no step at all, although another
    device may have another layout. With a view of its input, which
    :func:`~depth_pruning.graph.dropout.erase_views` takes out again, each
    is the step that stands in the model.
    """
    if isinstance(tensor, FakeTensor):
        if own.__name__ in ("to", "cpu", "cuda"):
            _note_format(tensor, (*args, *kwargs.values()), moves=own.__name__ != "to")
        tensor = whole_view(tensor)
        if own.__name__ == "contiguous":
            own = torch.ops.aten.contiguous.default
    return own(tensor, *args, **kwargs)


def _note_format(tensor: torch.Tensor, given: tuple, moves: bool) -> None:
    """Leave a step in the trace if a conversion of *tensor* gets no number format itself.

    ``x.to(device)`` keeps the one of ``x``, and ``x.to(y)`` takes the one of
    ``y``. An export writes both down, as if the model named them.
    """
    formats = [value for value in given if isinstance(value, (torch.dtype, torch.Tensor))]
    if not formats and (moves or any(type(value) in (torch.device, str, int) for value in given)):
        torch._assert_tensor_metadata(tensor)
    elif formats and isinstance(formats[0], torch.Tensor):
        formats[0].dtype  # This asks it, as the model could do itself.


def another_name(device: torch.device) -> torch.device:
    """What else *device* can be called. PyTorch takes ``cpu`` and ``cpu:0`` for two, and ``cuda`` is the GPU in use."""
    return torch.device(device.type, 0) if device.index is None else torch.device(device.type)


def ways(home: tuple[torch.device, torch.dtype]) -> Iterator[Way]:
    """The ways to trace a model a second time, the one that shows most first."""
    other, lower = another_name(home[0]), _lower_format(*home)
    if lower is not None:
        yield Way(home, other, lower)
    yield Way(home, other, None)
    if lower is not None:
        yield Way(home, None, lower)


def _lower_format(device: torch.device, dtype: torch.dtype) -> torch.dtype | None:
    """A number format that autocast can give on *device*, and that a model in *dtype* has only from there."""
    if not torch.amp.is_autocast_available(device.type):
        return None
    for lower in (torch.bfloat16, torch.float16):
        if lower in _formats(device, dtype):
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                with torch.autocast(device.type, lower):
                    if torch.is_autocast_enabled(device.type):
                        return lower
            except RuntimeError:  # an older GPU has no bfloat16
                continue
    return None


def _formats(device: torch.device, dtype: torch.dtype) -> set[torch.dtype]:
    """The number formats that an ordinary trace of a model in *dtype* gives to layers."""
    return {dtype, torch.get_autocast_dtype(device.type)} if torch.is_autocast_enabled(device.type) else {dtype}


@contextmanager
def _replaced(owner: type, attribute: str, new: Any) -> Iterator[None]:
    """Let the class *owner* have *new* as its *attribute*."""
    before = vars(owner).get(attribute)
    setattr(owner, attribute, new)
    try:
        yield
    finally:
        if before is None:
            delattr(owner, attribute)
        else:
            setattr(owner, attribute, before)


def _run_here(name: str, new: Callable[..., Any]) -> AbstractContextManager[None]:
    """Let this thread run *new* where it calls the tensor method *name*, which *new* gets first.

    A function mode would not see the calls inside of PyTorch's own functions, such as attention.
    """
    here, own = threading.get_ident(), getattr(torch.Tensor, name)

    @wraps(own)
    def method(*args: Any, **kwargs: Any) -> Any:
        return new(own, *args, **kwargs) if threading.get_ident() == here else own(*args, **kwargs)

    return _replaced(torch.Tensor, name, method)


def _told(owner: type, attribute: str, answer: Callable[[torch.Tensor, Any], Any]) -> AbstractContextManager[None]:
    """Let *answer* say what this thread reads as *attribute* of a tensor of the class *owner*, from what it has."""
    here, reading, found = threading.get_ident(), False, getattr(owner, attribute, None)

    def get(tensor: torch.Tensor) -> Any:
        nonlocal reading
        if reading or threading.get_ident() != here:
            return own(tensor)
        reading = True  # PyTorch lets every mode that is on ask again.
        try:
            value = own(tensor)
        finally:
            reading = False
        return answer(tensor, value)

    def own(tensor: torch.Tensor) -> Any:
        return vars(tensor)[attribute] if found is None else found.__get__(tensor, type(tensor))

    def put(tensor: torch.Tensor, value: Any) -> None:
        if found is None:
            vars(tensor)[attribute] = value
        else:
            found.__set__(tensor, value)

    return _replaced(owner, attribute, property(get, put))


@contextmanager
def _called(device: torch.device, other: torch.device) -> Iterator[None]:
    """Let every tensor on *device* call it *other*, also where PyTorch itself asks.

    The mode that is on does nothing, but PyTorch keeps what it compiles for
    the branches of ``torch.cond`` by the modes that are on. Without this one,
    an export would find the branches of another one, which are compiled for
    a device of another name, and stop with an error.
    """
    name = other

    def renamed(_tensor: torch.Tensor, own: torch.device) -> torch.device:
        return name if own in (device, other) else own

    def assign(own: Callable[..., None], *args: Any) -> None:
        # ``x[1:] = 2`` makes a tensor of the number. An export shows no step for that on "cpu", but one on "cpu:0".
        nonlocal name
        name = device if device.type == "cpu" else other
        try:
            own(*args)
        finally:
            name = other

    in_use = nullcontext() if device.index is None else torch.accelerator.device_index(device.index)
    FakeTensorMode.cache_clear()  # It keeps what tensors gave by the name of their device.
    try:
        # An export runs on tensors without data, which note where they would be.
        with (_told(torch.Tensor, "device", renamed), _told(FakeTensor, "fake_device", renamed), in_use,
              _run_here("__setitem__", assign), BaseTorchFunctionMode()):
            yield
    finally:
        FakeTensorMode.cache_clear()


def _note_asked(lower: torch.dtype, tensor: torch.Tensor, own: torch.dtype) -> torch.dtype:
    """Leave a step in the trace where the code of the model asks *tensor* for its number format, if that is *lower*."""
    asker = sys._getframe(2).f_globals.get("__name__", "").split(".")
    if own == lower and isinstance(tensor, FakeTensor) and (asker[0] != "torch" or asker[1:2] == ["nn"]):
        torch._assert_tensor_metadata(tensor, dtype=own)
    return own


def explain(first: GraphModule, tries: Iterable[Way], again: Callable[[Way], GraphModule]) -> bool:
    """Trace the model *again* in one way after the other, until one explains its *first* trace.

    A warning names what stays as it was where the model was traced.
    """
    tries = list(tries)
    home, shown = tries[0].home[0], Way(tries[0].home, None, None)
    for way in tries:
        try:
            second = again(way)
        except Exception as exc:
            logger.info("the second trace failed: %s: %s", type(exc).__name__, exc)
            continue
        if explains(first, second, way, again):
            shown = way
            break
    if shown.other is None and names(first, home):
        logger.warning(
            "The traced model works on %s wherever the model names a device, so it may stop after a move. The model "
            "could not be traced in the same steps with another name for this device.", home)
    if shown.lower is None and tries[0].lower is not None:
        logger.warning(
            "Under torch.autocast, the traced model takes the steps that the model takes without it, and keeps the "
            "number formats of its conversions. The model could not be traced in the same steps under autocast.")
    return shown.other is not None or shown.lower is not None


# Comparing both traces


@dataclass(frozen=True)
class Seen:
    """What the second trace shows of a step, where the first one does not show it.

    A value that the step gets goes by its number in :func:`~depth_pruning.graph.ops.leaves`.

    Attributes:
        cast: Whether the result had the number format of autocast.
        asked: When the model asked the result for that format: the numbers of these questions.
        since: How many questions came before the step.
        follows: The values that follow a tensor, and how: its ``"device"``,
            its ``"dtype"``, or the name of a limit of its number format.
            Numbers that stand in the code as a tensor are its value 0.
        back: The values that the model itself reads from further up, and how
            far. A conversion that changes nothing returns its input itself,
            and an export then lets all later steps read the conversion. That
            matters if the conversion can change something elsewhere.
        added: Whether only the second trace has the step.
    """

    cast: bool = False
    asked: tuple[int, ...] = ()
    since: int = 0
    follows: dict[int, str] = field(default_factory=dict)
    back: dict[int, int] = field(default_factory=dict)
    added: bool = False


def explains(first: GraphModule, second: GraphModule, way: Way, again: Callable[[Way], GraphModule]) -> bool:
    """Whether *second*, the trace in this *way*, takes the same steps as *first*. If so, note on those what it shows.

    The second trace may add conversions that do nothing in the first one
    and take steps out of autocast. Layout changes must appear in both
    because ``contiguous()`` can break an alias on the next input.
    """
    comparison = _Comparison(way)
    if comparison.same_steps(first, second) and comparison.same_blocks():
        comparison.write()
        if comparison.needs_fp16() and not comparison.check_fp16(first, replace(way, lower=torch.float16), again):
            logger.warning(
                "The trace could not verify the model's steps under torch.float16 autocast. "
                "Compare the traced model with the original before using FP16.")
        return True
    comparison.undo()
    return False


class _Comparison:
    """Two traces of one model, side by side."""

    def __init__(self, way: Way):
        self.device, self.other, self.lower = way.home[0], way.other, way.lower
        self.formats = _formats(*way.home)
        self.first: dict[Node, Node] = {}  # a step of the second trace -> the same step of the first
        self.second: dict[Node, Node] = {}
        self.seen: dict[Node, Seen] = {}
        self.reads: list[tuple[Node, list[Any]]] = []
        self.asked: list[Node] = []
        self.has_tiny = False
        self.keeps_format = False  # whether the step at hand is a conversion that got no number format
        self.blocks: dict[Node, tuple[Block, ...]] = {}

    def same_steps(self, first: GraphModule, second: GraphModule) -> bool:
        waiting, kept = deque(first.graph.nodes), None
        for step in second.graph.nodes:
            if step.target is _CHECK:
                if len(step.args) == 1 and not step.kwargs:
                    kept = step.args[0]
                elif "device" not in step.kwargs:  # An export writes checks with a device.
                    self.asked.append(self.first[step.args[0]])
                continue
            self.keeps_format = kept is not None and step.target is _MOVE and step.args[0] is kept
            kept = None
            while not (waiting and self._same(waiting[0], step, first, second)):
                if self._add(step, waiting, first.graph):
                    break
                if not waiting or _handed_on(waiting[0]) is None:
                    return False
                waiting.popleft()  # It changes nothing, and where it would, nobody reads it.
            else:
                waiting.popleft()
        return not waiting

    def _same(self, mine: Node, other: Node, first: GraphModule, second: GraphModule) -> bool:
        """Whether both steps do the same with the same values, apart from what follows a tensor."""
        if mine.op != other.op:
            return False
        own, there = _held(mine, first), _held(other, second)
        follows: dict[int, str] = {}
        if isinstance(own, GraphModule):  # a branch of torch.cond
            if not isinstance(there, GraphModule) or not self.same_steps(own, there):
                return False
        elif mine.op != "placeholder" and mine.target != other.target:
            return False
        elif own is not there and isinstance(own, torch.Tensor):  # Its numbers stand in the code.
            if not isinstance(there, torch.Tensor):
                return False
            what = self._filled_with(own, there)
            if what is not None and all(_copies_numbers(reader) for reader in mine.users):
                follows[0] = what
            elif not _same_numbers(own, there):
                return False
            self.has_tiny |= bool((own == torch.finfo(torch.float32).tiny).any())
        return self._note(mine, other, leaves(mine), follows)

    def _filled_with(self, own: torch.Tensor, there: torch.Tensor) -> str | None:
        """The limit that is every number of both tensors, if each has the one of another number format."""
        values = [tensor.unique() if tensor.is_floating_point() else () for tensor in (own, there)]
        if own.shape != there.shape or [len(value) for value in values] != [1, 1]:
            return None
        mine, other = (value.item() for value in values)
        return None if mine == other else self._followed(mine, other)

    def _note(self, mine: Node, other: Node, own: list[Any], follows: dict[int, str], added: bool = False) -> bool:
        """Note what *other* shows of *mine*, which gets the values *own*, if those are the same in both.

        *follows* has what is known already, for numbers that stand in the code.
        """
        values = leaves(other)
        if len(own) != len(values):
            return False
        back: dict[int, int] = {}
        reads = list(own)
        for number, (value, there) in enumerate(zip(own, values)):
            if self.keeps_format and isinstance(there, torch.dtype):
                reads[number] = None
            elif isinstance(there, Node):
                there = source = self.first[there]
                while self.seen[source].added:  # It changes nothing here.
                    source = source.args[0]
                passed = _passed(value, source)
                if passed is None:
                    return False
                if there is not source:
                    reads[number] = there
                elif any(map(self._can_change, passed)):
                    back[number] = len(passed)
            elif type(value) is not type(there) or repr(value) != repr(there):
                follows[number] = self._followed(value, there)
                if follows[number] is None:
                    return False
            elif isinstance(value, float) and value == torch.finfo(torch.float32).tiny:
                self.has_tiny = True
            elif value == self.device and _places_numbers(mine):
                follows[number] = "device"
        self.first[other], self.second[mine] = mine, other
        cast = self.lower is not None and _dtype(other) == self.lower != _dtype(mine)
        self.seen[mine] = Seen(cast, since=len(self.asked), follows=follows, back=back, added=added)
        if reads != own:
            self.reads.append((mine, reads))
        return True

    def needs_fp16(self) -> bool:
        """FP32 and BF16 share ``tiny``. An unused dtype read may also guard an FP16-only branch."""
        if self.lower != torch.bfloat16 or torch.float16 in self.formats:
            return False
        # A conversion, a limit or an empty tensor explains the most recent dtype read. Numbers may depend on it, too.
        used = {seen.since for node, seen in self.seen.items() if seen.since and (
            any(what != "device" for what in seen.follows.values())
            or seen.cast and _copies_numbers(node) and not node.meta["val"].numel())}
        return self.has_tiny or len(used) < len(self.asked)

    def check_fp16(self, first: GraphModule, way: Way, again: Callable[[Way], GraphModule]) -> bool:
        """Use FP16 to distinguish a literal from ``finfo(h.dtype).tiny``. Keep the BF16 trace's conversions."""
        try:
            half = again(way)
        except Exception as exc:
            logger.info("the FP16 trace failed: %s: %s", type(exc).__name__, exc)
            return False
        check = _Comparison(way)
        try:
            if not check.same_steps(first, half) or not check.same_blocks():
                return False
            if any(seen.added for seen in check.seen.values()):
                return False
            if any(seen.added and node not in check.seen for node, seen in self.seen.items()):
                return False
            for node, seen in check.seen.items():
                for index, what in seen.follows.items():
                    if what == "tiny":
                        node.meta[SEEN_META_KEY].follows[index] = what
            return True
        finally:
            check.undo()

    def _can_change(self, conversion: Node) -> bool:
        """Whether *conversion* changes something in the second trace or can on another device. In the first it does not."""
        there = self.second.get(conversion)
        return there is None or _handed_on(there) is None or bool(self.seen[conversion].follows)

    def _followed(self, own: Any, other: Any) -> str | None:
        """What *own* is of a tensor, if it is *other* in the second trace."""
        if isinstance(own, torch.device):
            return "device" if (own, other) == (self.device, self.other) else None
        if isinstance(own, torch.dtype):
            return "dtype" if own in self.formats and other == self.lower else None
        if isinstance(own, float) and self.lower is not None:
            lower = torch.finfo(self.lower)
            return next((name for name in _LIMITS for dtype in self.formats
                         if (own, other) == (getattr(torch.finfo(dtype), name), getattr(lower, name))), None)
        return None

    def _add(self, step: Node, waiting: deque[Node], graph: Graph) -> bool:
        """Give the first trace the conversion *step* if it changes nothing there."""
        source = self.first.get(step.args[0]) if _is_conversion(step) else None
        here = None if source is None else source.meta.get("val")
        if not isinstance(here, torch.Tensor) or not waiting:
            return False
        own = [source if value is step.args[0] else here.dtype if isinstance(value, torch.dtype)
               else here.device if isinstance(value, torch.device) else value for value in leaves(step)]
        with graph.inserting_before(waiting[0]):
            added = graph.call_function(step.target, step.args, step.kwargs)
        rewrite(added, own)
        added.meta = {**step.meta, "val": here}
        if not self._note(added, step, own, {}, added=True):
            graph.erase_node(added)
            return False
        return True

    def same_blocks(self) -> bool:
        """Whether the steps are in the same ``with`` blocks, apart from those that only take them out of autocast."""
        known: dict[Block, Block] = {}  # a block of the second trace -> the same one of the first, or itself
        for mine, seen in sorted(self.seen.items(), key=lambda item: item[1].added):
            own = deque(() if seen.added else mine.meta.get(BLOCKS_META_KEY, ()))
            for block in self.second[mine].meta.get(BLOCKS_META_KEY, ()):
                if block not in known:
                    same = own and own[0] not in known.values() and own[0].switches() == block.switches()
                    if not same and not block.only_ends_autocast():
                        return False
                    known[block] = own[0] if same else block
                if known[block] is not block and not seen.added and (not own or own.popleft() is not known[block]):
                    return False
            if own:
                return False
            self.blocks[mine] = tuple(known[block] for block in self.second[mine].meta.get(BLOCKS_META_KEY, ()))
        return True

    def write(self) -> None:
        for node, values in self.reads:
            rewrite(node, values)
        asked: dict[Node, list[int]] = {}
        for number, node in enumerate(self.asked):
            asked.setdefault(node, []).append(number)
        for node, seen in self.seen.items():
            node.meta[SEEN_META_KEY] = replace(seen, asked=tuple(asked.get(node, ())))
            node.meta[BLOCKS_META_KEY] = self.blocks[node]
            if self.blocks[node]:  # Its steps belong to the module that has the block.
                node.meta["nn_module_stack"] = self.second[node].meta.get("nn_module_stack")

    def undo(self) -> None:
        for node in reversed([node for node, seen in self.seen.items() if seen.added]):
            node.graph.erase_node(node)


def _held(node: Node, gm: GraphModule) -> Any:
    """The graph or the tensor that *node* gives, if *gm* keeps it. For an input, that is a tensor of numbers in the code."""
    if node.op == "get_attr":
        return operator.attrgetter(node.target)(gm)
    return getattr(node.meta.get("val"), "constant", None) if node.op == "placeholder" else None


def _same_numbers(own: torch.Tensor, there: torch.Tensor) -> bool:
    """Whether *own* has the numbers of *there* once it has that number format, which may round them."""
    if own.shape != there.shape or not (own.is_floating_point() and there.is_floating_point()):
        return own.dtype == there.dtype and torch.equal(own, there)
    return torch.allclose(own.to(there), there, rtol=torch.finfo(there.dtype).eps, atol=0, equal_nan=True)


def _dtype(node: Node) -> torch.dtype | None:
    """The number format of what *node* gives, as an export shows it, if that is a tensor."""
    return getattr(node.meta.get("val"), "dtype", None)


def _is_conversion(node: Node) -> bool:
    """Whether *node* returns its input itself if that has the number format and the device already."""
    if not isinstance(node.target, torch._ops.OpOverload) or target_name(node) not in CONVERSION_METHODS:
        return False
    given = {**dict(zip((argument.name for argument in node.target._schema.arguments), node.args)), **node.kwargs}
    return not given.get("copy") and given.get("memory_format") in (None, torch.preserve_format)


def _handed_on(node: Node) -> Node | None:
    """What *node* returns itself, if it is a conversion that changes nothing."""
    if not _is_conversion(node):
        return None
    before, after = (value.meta.get("val") for value in (node.args[0], node))
    both = isinstance(before, torch.Tensor) and isinstance(after, torch.Tensor)
    return node.args[0] if both and (before.dtype, before.device) == (after.dtype, after.device) else None


def _passed(node: Any, value: Node) -> list[Node] | None:
    """The conversions from *node* up to *value*, if all of them change nothing, so that both are one tensor."""
    found: list[Node] = []
    if not isinstance(node, Node):
        return None
    while node is not None and node is not value:
        found.append(node)
        node = _handed_on(node)
    return None if node is None else found


def _copies_numbers(node: Any) -> bool:
    """Whether *node* makes a new tensor of numbers that stand in the code, as each call of ``torch.tensor`` does."""
    return getattr(node, "target", None) is torch.ops.aten.lift_fresh_copy.default


def _places_numbers(node: Node) -> bool:
    """Whether *node* puts numbers that stand in the code on a GPU, as ``torch.tensor([1, 2], device=x.device)`` does.

    An export gives this device its full name, whatever the model calls it.
    On the CPU the same numbers become a tensor of the model and move along.
    """
    return target_name(node) == "to" and _copies_numbers(node.args[0])


# Changing the first trace


def seen_of_layer(steps: Graph) -> Seen:
    """What the second trace shows of a layer with one input, whose *steps* become one call.

    A layer that only writes into its input has no result.
    """
    [given] = steps.find_nodes(op="placeholder")
    back = {step.meta[SEEN_META_KEY].back.get(number, 0) for step in given.users if SEEN_META_KEY in step.meta
            for number, value in enumerate(leaves(step)) if value is given}
    results = steps.output_node().all_input_nodes
    seen = results[0].meta.get(SEEN_META_KEY, Seen()) if results else Seen()
    return Seen(seen.cast, seen.asked, seen.since, back={0: back.pop()} if len(back) == 1 else {})


def follow(gm: GraphModule, place: DeviceFinder) -> None:
    """Let the steps of *gm* ask a tensor for what the second trace has shown to follow one.

    *place* tells from which tensor a step reads its device. The caller recompiles *gm*.
    """
    seen = {node: node.meta.pop(SEEN_META_KEY) for node in gm.graph.nodes if SEEN_META_KEY in node.meta}
    _read_further_up(gm.graph, seen)
    following = [node for node in gm.graph.nodes if node in seen and seen[node].follows and node.op != "get_attr"]
    for node in following:
        if "device" in seen[node].follows.values():
            place.named.pop(node)
    order = {node: index for index, node in enumerate(gm.graph.nodes)}
    for node in gm.graph.find_nodes(op="get_attr"):
        if node in seen and node.users and (seen[node].cast or seen[node].follows):
            _convert_numbers(gm, node, seen, order)
    for node in following:
        values = leaves(node)
        for number, what in seen[node].follows.items():
            values[number] = place(node) if what == "device" else _asked(node, what, values[number], seen, order)
        rewrite(node, values)


def _convert_numbers(gm: GraphModule, numbers: Node, seen: dict[Node, Seen], order: dict[Node, int]) -> None:
    """Give *numbers* that stand in the code, which *gm* keeps as a tensor, the format and the limit that they follow.

    The model reads copies of them, and a limit goes into those: PyTorch runs
    a branch of ``torch.cond`` without data first, and the numbers have some.
    """
    graph, copies = numbers.graph, sorted(numbers.users, key=order.__getitem__)
    if seen[numbers].cast:
        dtype = _asked(copies[0], "dtype", _dtype(numbers), seen, order)
        with graph.inserting_before(copies[0]):
            converted = graph.call_function(torch.ops.aten.to.dtype, (numbers, dtype))
        converted.meta = {**_around(copies[0]), "val": numbers.meta["val"]}
        for copy in copies:
            copy.replace_input_with(numbers, converted)
    for what in seen[numbers].follows.values():
        own = operator.attrgetter(numbers.target)(gm).unique().item()
        for copy in copies:
            readers, value = list(copy.users), _asked(copy, what, own, seen, order)
            with graph.inserting_after(copy):
                filled = graph.call_function(torch.ops.aten.full_like.default, (copy, value))
            filled.meta = {**_around(copy), "val": copy.meta["val"]}
            for reader in readers:
                reader.replace_input_with(copy, filled)


def _asked(node: Node, what: str, value: Any, seen: dict[Node, Seen], order: dict[Node, int]) -> Any:
    """What *node* reads in place of *value*: the same of the tensor that it follows, or *value* if none is found."""
    source = _source(node, what, value, seen, order)
    if source is None:
        return value
    with node.graph.inserting_before(node):
        asked = node.graph.call_function(limit if what in _LIMITS else getattr, (source, what))
    asked.meta = _around(node)
    return asked


def _around(node: Node) -> dict[str, Any]:
    """The module and the ``with`` blocks that have *node*, as its ``meta`` notes them."""
    return {key: node.meta[key] for key in ("nn_module_stack", BLOCKS_META_KEY) if key in node.meta}


def _read_further_up(graph: Graph, seen: dict[Node, Seen]) -> None:
    """Let each step read the value that the model reads, where a conversion is in between that autocast turns on."""
    changed: dict[Node, list[Any]] = {}
    passed: set[Node] = set()
    for node, note in seen.items():
        for number, steps in note.back.items():
            values = changed.setdefault(node, leaves(node))
            for _ in range(steps):
                if not _is_conversion(values[number]):  # It is in a layer, which takes the way of the model itself.
                    break
                passed.add(values[number])
                values[number] = values[number].args[0]
    for node, values in changed.items():
        rewrite(node, values)
    for node in reversed(list(graph.nodes)):
        if node in passed and not node.users:
            graph.erase_node(node)
            seen.pop(node, None)


def _source(node: Node, what: str, value: Any, seen: dict[Node, Seen], order: dict[Node, int]) -> Node | None:
    """The tensor that had the number format behind *value* and that *node* follows.

    That is the one that the model asked last before *node*. Where it asked
    none, because a layer of PyTorch or a branch of ``torch.cond`` did, it is
    the nearest one. One further up comes first then, because it stays as
    long as what *node* reads.
    """
    def fits(other: Node) -> bool:
        if other.op == "get_attr" or not (other in seen and seen[other].cast and order[other] < order[node]):
            return False
        return value == (_dtype(other) if what == "dtype" else getattr(torch.finfo(_dtype(other)), what))

    asked = {number: other for other in seen for number in seen[other].asked if number < seen[node].since and fits(other)}
    if asked:
        return asked[max(asked)]
    return nearest(node, data_inputs, fits) or nearest(node, lambda n: [*data_inputs(n), *n.users], fits)
