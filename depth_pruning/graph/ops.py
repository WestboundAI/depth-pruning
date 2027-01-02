# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""What the library knows about FX call targets and node metadata.

A node's ``target`` is a Python callable (``operator.add``, ``torch.cat``),
an ATen overload when ``torch.export`` produced the graph, or a method
name for a ``call_method`` node. Modules that ask what a node does read the
sets and predicates here, so supporting another operation starts with an
entry in this module, plus a
:class:`~depth_pruning.graph.merge_handlers.MergeOpHandler` when the
operation merges branches.
"""

from __future__ import annotations

import operator
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from typing import Any

import torch
from torch.fx import Graph, GraphModule, Node
from torch.fx.node import map_aggregate, map_arg
from torch.overrides import handle_torch_function, has_torch_function_unary

# Merges and splits

ADDITION_TARGETS = frozenset({operator.add, torch.add, operator.iadd})
SUBTRACTION_TARGETS = frozenset({operator.sub, torch.sub, operator.isub})
MULTIPLICATION_TARGETS = frozenset({operator.mul, torch.mul, operator.imul})
CAT_TARGETS = frozenset({torch.cat, torch.concat, torch.concatenate})
CHUNK_TARGETS = frozenset({torch.chunk, torch.Tensor.chunk})
SPLIT_TARGETS = frozenset({torch.split, torch.Tensor.split}) | CHUNK_TARGETS

MERGE_METHODS = {
    "add": operator.add, "add_": operator.iadd, "sub": operator.sub, "sub_": operator.isub,
    "mul": operator.mul, "mul_": operator.imul,
}
"""The operator that does the same as each tensor method that merges two branches."""

ADDITION_NAMES = frozenset({"add", "add_", "iadd", "__add__"})
"""What :func:`target_name` calls an addition, in either kind of graph."""
MULTIPLICATION_NAMES = frozenset({"mul", "mul_", "imul", "__mul__"})
"""What :func:`target_name` calls a multiplication, in either kind of graph."""

CAT_NAMES = frozenset({"cat", "concat", "concatenate"})


def cat_dim_slot(node: Node) -> tuple[str | int, Any]:
    """Return where a ``cat`` node keeps its dim, and the dim itself."""
    for key in ("dim", "axis"):
        if key in node.kwargs:
            return key, node.kwargs[key]
    if len(node.args) > 1:
        return 1, node.args[1]
    return "dim", 0


def cat_dim(node: Node) -> Any:
    """The dim a ``cat`` node concatenates along, as the graph spells it."""
    return cat_dim_slot(node)[1]


RANK_META_KEY = "depth_pruning_rank"
"""``node.meta`` key holding a tensor rank recorded when tracing left none."""


def tensor_rank(node: Any) -> int | None:
    """Rank of the tensor an FX *node* produces, or ``None`` when unknown.

    Export metadata (``meta["val"]``) comes first; a symbolic trace has
    none, so the graph builder records the rank of nodes that need it
    under :data:`RANK_META_KEY`.  A rank never changes with width edits.
    """
    value = node.meta.get("val")
    if isinstance(value, torch.Tensor):
        return value.dim()
    rank = node.meta.get(RANK_META_KEY)
    return rank if type(rank) is int else None


# Shapes and reshapes

SHAPE_META_KEY = "depth_pruning_shape"
"""``node.meta`` key holding a tensor shape recorded when tracing left none."""


BROADCAST_META_KEY = "depth_pruning_broadcast"
"""``node.meta`` key of a sum or product of two values: :func:`broadcast_axes` of the first and of the second."""


def broadcast_axes(merge: Node, operand: Node) -> frozenset[int] | None:
    """The axes along which the sum or product *merge* repeats *operand*, counted from the last one.

    ``None`` for a number, which has no axes. Empty when *operand* has the
    shape of the result, or when no shapes are known.
    """
    axes = merge.meta.get(BROADCAST_META_KEY)
    return frozenset() if axes is None else axes[merge.args.index(operand)]


RESHAPE_NAMES = frozenset({"view", "reshape", "_unsafe_view", "unflatten", "view_as", "reshape_as"})
"""Operations, by :func:`target_name`, that lay their input's elements out in a new shape."""

LAYOUT_NAMES = RESHAPE_NAMES | frozenset({
    "transpose", "permute", "movedim", "moveaxis", "swapaxes", "swapdims", "t",
    "squeeze", "unsqueeze", "flatten", "ravel",
})
"""Operations, by :func:`target_name`, that return all elements of their input, at most in another place."""


def _size_hint(size: Any) -> int | None:
    """*size* as an int: a symbolic size reads as the size it had in the traced example."""
    if type(size) is int:
        return size
    hint = getattr(getattr(size, "node", None), "hint", None)
    return hint if type(hint) is int else None


def tensor_shape(node: Any) -> tuple[int, ...] | None:
    """Shape of the tensor an FX *node* produces, or ``None`` when unknown.

    Export metadata (``meta["val"]``) comes first, and a size it knows only
    symbolically reads as the size it had in the traced example. A
    symbolic trace has none, so the graph builder records the shapes a
    check needs under :data:`SHAPE_META_KEY`. A width edit changes sizes but
    not which axes a reshape splits, so a recorded shape stays good for
    :func:`splits_axis`.
    """
    value = node.meta.get("val")
    if isinstance(value, torch.Tensor):
        sizes = tuple(_size_hint(size) for size in value.shape)
        return None if None in sizes else sizes
    shape = node.meta.get(SHAPE_META_KEY)
    return shape if isinstance(shape, tuple) else None


def forget_shapes(graph: Graph) -> None:
    """Drop the shapes that *graph*'s operations have on record, because an edit made some of them wrong.

    A rank stays, since no edit changes one. A check that needs a shape
    afterwards has the graph builder record it again
    (:meth:`~depth_pruning.graph.graph_builder.GraphBuilder.record_shapes`).
    """
    for node in graph.nodes:
        if node.op in ("placeholder", "get_attr"):
            continue
        rank = tensor_rank(node)
        if rank is not None:
            node.meta[RANK_META_KEY] = rank
        for key in ("val", SHAPE_META_KEY):
            node.meta.pop(key, None)


def is_reshape(node: Node) -> bool:
    """A ``view``, ``reshape`` or ``unflatten`` call, in either kind of graph."""
    return node.op in ("call_function", "call_method") and target_name(node) in RESHAPE_NAMES


def splits_axis(in_shape: tuple[int, ...], out_shape: tuple[int, ...], axis: int) -> tuple[int, ...] | None:
    """The sizes into which a reshape from *in_shape* to *out_shape* splits input *axis*.

    Input and output axes pair into the shortest runs whose sizes multiply
    to the same number. *axis* is split when its run has two or more output
    axes larger than 1, and those sizes are returned. ``None`` when the
    reshape keeps the axis whole or merges it with others into one axis, or
    when the shapes do not pair.
    """
    if not in_shape or 0 in in_shape or 0 in out_shape:
        return None
    axis %= len(in_shape)
    i = j = 0
    while i < len(in_shape) and j < len(out_shape):
        ins, outs = [i], [j]
        size_in, size_out = in_shape[i], out_shape[j]
        i, j = i + 1, j + 1
        while size_in != size_out:
            if size_in < size_out and i < len(in_shape):
                size_in *= in_shape[i]
                ins.append(i)
                i += 1
            elif size_in > size_out and j < len(out_shape):
                size_out *= out_shape[j]
                outs.append(j)
                j += 1
            else:
                return None
        if axis in ins:
            sizes = tuple(out_shape[k] for k in outs if out_shape[k] > 1)
            return sizes if len(sizes) > 1 else None
    return None


# Structural pass-through targets


_STRUCTURAL_PASSTHROUGH_FUNCS: frozenset = frozenset({
    torch.Tensor.view,
    torch.Tensor.reshape,
    torch.Tensor.transpose,
    torch.Tensor.permute,
    torch.Tensor.contiguous,
    torch.Tensor.squeeze,
    torch.Tensor.unsqueeze,
    torch.Tensor.flatten,
    torch.flatten,
})
"""``torch.Tensor`` methods / ``torch.*`` functions treated as transparent."""


_STRUCTURAL_PASSTHROUGH_ATEN: frozenset = frozenset({
    torch.ops.aten.view.default,
    torch.ops.aten.reshape.default,
    torch.ops.aten.transpose.int,
    torch.ops.aten.permute.default,
    torch.ops.aten.contiguous.default,
    torch.ops.aten.squeeze.default,
    torch.ops.aten.unsqueeze.default,
    torch.ops.aten.flatten.using_ints,
    torch.ops.aten._unsafe_view.default,
})
"""``torch.ops.aten`` variants of the shape-only ops (post ``torch.export``)."""


STRUCTURAL_PASSTHROUGH_TARGETS: frozenset = (
    _STRUCTURAL_PASSTHROUGH_FUNCS | _STRUCTURAL_PASSTHROUGH_ATEN
)


def is_structural_passthrough_target(target: Any) -> bool:
    """Return *True* when *target* is a shape-only tensor op."""
    return target in STRUCTURAL_PASSTHROUGH_TARGETS


UPSAMPLING_NAMES = frozenset({
    'interpolate', 'upsample_nearest2d', '_upsample_nearest_exact2d', 'upsample_bilinear2d',
    'upsample_bicubic2d', '_upsample_bilinear2d_aa', '_upsample_bicubic2d_aa',
})
"""Functions, by :func:`target_name`, that resize each channel of a batch to another size."""


CHANNEL_PRESERVING_NAMES = UPSAMPLING_NAMES | frozenset({
    'relu', 'relu6', 'silu', 'gelu', 'sigmoid', 'tanh', 'clone',
    'contiguous', 'detach', 'dropout', 'hardswish', 'hardsigmoid', 'leaky_relu',
    'max_pool2d', 'avg_pool2d', 'adaptive_avg_pool2d', 'neg',
})
"""Functions, by :func:`target_name`, whose output keeps the input's channels."""


# Storage effects

INPLACE_OPERATORS = {
    operator.iadd: operator.add, operator.isub: operator.sub, operator.imul: operator.mul,
    operator.itruediv: operator.truediv, operator.ifloordiv: operator.floordiv, operator.imod: operator.mod,
    operator.ipow: operator.pow, operator.imatmul: operator.matmul, operator.iand: operator.and_,
    operator.ior: operator.or_, operator.ixor: operator.xor, operator.ilshift: operator.lshift,
    operator.irshift: operator.rshift,
}
"""Each in-place Python operator with the one that returns a new value."""
LIST_VIEW_METHODS = frozenset({
    "split", "split_with_sizes", "tensor_split", "chunk", "unbind", "hsplit", "vsplit", "dsplit",
    "unsafe_split", "unsafe_split_with_sizes", "unsafe_chunk",
})
CONVERSION_METHODS = frozenset({
    "to", "type", "type_as", "float", "double", "half", "bfloat16", "int", "long", "short",
    "char", "byte", "bool", "cfloat", "cdouble", "cpu", "cuda",
})
"""Conversions that return their input itself when it already has the target type."""
VIEW_METHODS = LIST_VIEW_METHODS | CONVERSION_METHODS | frozenset({
    "view", "view_as", "reshape", "reshape_as", "transpose", "permute", "unsqueeze",
    "squeeze", "expand", "expand_as", "broadcast_to", "narrow", "select", "flatten", "ravel", "unflatten",
    "movedim", "moveaxis", "swapaxes", "swapdims", "diagonal", "unfold", "as_strided", "contiguous",
    "detach", "data", "t", "T", "mT", "H", "mH", "adjoint", "positive",
    "real", "imag", "conj", "resolve_conj", "resolve_neg", "view_as_real", "view_as_complex",
    "sum_to_size", "to_dense", "dequantize", "conj_physical",
})
"""Methods and attributes whose result may alias their input, including conversions."""
VIEWS_OF_EACH = frozenset({"atleast_1d", "atleast_2d", "atleast_3d", "broadcast_tensors", "meshgrid"})
"""Functions, by :func:`target_name`, that hand back each of their tensors in turn, or a view of it."""
VIEWS_OF_ONE = frozenset({"cartesian_prod", "chain_matmul", "einsum"})
"""Functions, by :func:`target_name`, that may hand back a tensor given alone, or a view of it, and combine several."""


def _view_functions(names) -> frozenset:
    """``torch.flatten``, ``torch.Tensor.view`` and the other callables behind *names*."""
    found = set()
    for owner in (torch, torch.Tensor):
        for name in names:
            candidate = getattr(owner, name, None)
            if callable(candidate) and not isinstance(candidate, torch.dtype):
                found.add(candidate)
    return frozenset(found)


VIEW_FUNCTIONS = _view_functions(VIEW_METHODS) | {torch.linalg.diagonal}

EFFECTS_META_KEY = "depth_pruning_effects"
"""``node.meta`` key of a call that :func:`is_foreign`: what the example run showed it do to its :func:`operands`.

A pair with the numbers of those it wrote in place, and of those whose
storage its result holds.
"""


def is_foreign(node: Node) -> bool:
    """Whether *node* calls a function from outside PyTorch, which a trace keeps as one call after ``torch.fx.wrap``."""
    home = getattr(node.target, "__module__", None) or "torch"
    return node.op == "call_function" and node.target is not limit and (
        home.partition(".")[0] not in ("torch", "_operator", "builtins", "math"))


def operands(node: Node) -> list[Node]:
    """The values that *node* reads, in order and as often as it reads them."""
    found: list[Node] = []
    map_arg((node.args, node.kwargs), found.append)
    return found


def leaves(node: Node) -> list[Any]:
    """Everything that *node* gets, in order: values of the graph, and what the trace wrote down."""
    found: list[Any] = []
    map_aggregate((node.args, node.kwargs), found.append)
    return found


def rewrite(node: Node, values: Iterable[Any]) -> None:
    """Give *node* other *values*, in the order of :func:`leaves`."""
    values = iter(values)
    node.args, node.kwargs = map_aggregate((node.args, node.kwargs), lambda _: next(values))


def every_graph(gm: GraphModule) -> Iterator[GraphModule]:
    """The graphs that *gm* hands to its calls, such as the branches of ``torch.cond``, and after them *gm* itself."""
    held = (operator.attrgetter(node.target)(gm) for node in gm.graph.find_nodes(op="get_attr"))
    for inner in dict.fromkeys(value for value in held if isinstance(value, GraphModule)):
        yield from every_graph(inner)
    yield gm


def fresh_target(target: Any) -> Any:
    """Find an out-of-place equivalent of *target*, or return ``None``.

    Removing the trailing underscore works for pairs such as ``relu_`` and
    ``relu`` only if their arguments and behavior agree. For example,
    ``bernoulli`` reads probabilities from its input while ``bernoulli_``
    ignores those values. Some ATen overloads also take different arguments.
    """
    if target in INPLACE_OPERATORS:
        return INPLACE_OPERATORS[target]
    if isinstance(target, torch._ops.OpOverload):
        packet = getattr(torch.ops.aten, target._schema.name.split("::")[-1][:-1], None)
        fresh = getattr(packet, target._overloadname, None)
        return fresh if fresh is not None and _argument_types(fresh) == _argument_types(target) else None
    name = target if isinstance(target, str) else getattr(target, "__name__", "")
    if not name.endswith("_") or name == "bernoulli_":
        return None
    if isinstance(target, str):
        return name[:-1] if callable(getattr(torch.Tensor, name[:-1], None)) else None
    return next((getattr(owner, name[:-1], None) for owner in (torch, torch.nn.functional)
                 if getattr(owner, name, None) is target), None)


def _argument_types(overload: torch._ops.OpOverload) -> list[str]:
    return [str(argument.type) for argument in overload._schema.arguments]


# Runtime checks and shape queries

_SHAPE_METHODS = frozenset({"size", "dim", "numel", "stride"})
_SHAPE_ATTRS = frozenset({"shape", "dtype", "device", "ndim"})
_ASSERTION_OPS = ("_assert_tensor_metadata", "_assert_scalar", "_assert_async")


def _aten_shape_queries() -> frozenset:
    targets = set()
    for name in ("sym_size", "sym_numel", "sym_stride", "sym_storage_offset"):
        packet = getattr(torch.ops.aten, name, None)
        if packet is None:
            continue
        for overload in packet.overloads():
            targets.add(getattr(packet, overload))
    return frozenset(targets)


_ATEN_SHAPE_QUERIES = _aten_shape_queries()


def target_name(node):
    """Get the operation name from an ATen overload, method name or callable."""
    if isinstance(node.target, torch._ops.OpOverload):
        return node.target._schema.name.split('::')[-1]
    return node.target if isinstance(node.target, str) else getattr(node.target, '__name__', '')


def is_runtime_assertion(node: Node) -> bool:
    """A side-effect-only runtime check with no users (``aten._assert_*``)."""
    if node.op != "call_function" or node.users:
        return False
    if node.target is torch._assert:
        return True
    name = str(node.target)
    return any(op in name for op in _ASSERTION_OPS)


def is_shape_query(node: Node) -> bool:
    """Identify nodes that read tensor dimensions or shape metadata."""
    if node.op == "call_method":
        return node.target in _SHAPE_METHODS
    if node.op != "call_function":
        return False
    if node.target is getattr:
        return len(node.args) > 1 and node.args[1] in _SHAPE_ATTRS
    return node.target is limit or node.target in _ATEN_SHAPE_QUERIES


def limit(tensor: torch.Tensor, name: str) -> float:
    """The limit *name* of the number format of *tensor*, such as ``min``, the lowest number that it has.

    A graph calls this where the model reads ``torch.finfo(x.dtype)``, which takes no stand-in for a tensor.
    """
    if has_torch_function_unary(tensor):
        return handle_torch_function(limit, (tensor,), tensor, name)
    return getattr(torch.finfo(tensor.dtype), name)


def reads_type(node: Node) -> bool:
    """Whether *node* asks a tensor for its device, its number format or a limit of that, and so for none of its data."""
    return node.op == "call_function" and (
        node.target is limit or node.target is getattr and tuple(node.args[1:2]) in (("device",), ("dtype",)))


def reads_device(node: Node) -> bool:
    """Whether *node* asks a tensor where it is, as ``x.device`` does. Its answer is a place and no data."""
    return node.op == "call_function" and node.target is getattr and tuple(node.args[1:2]) == ("device",)


def tells_place(node: Node) -> bool:
    """Whether *node* is a tensor of the model that is only asked where it is. Any other one could answer as well."""
    return node.op == "get_attr" and bool(node.users) and all(map(reads_device, node.users))


def data_inputs(node: Node) -> list[Node]:
    """What *node* reads, each value once, without what only tells a device or a number format."""
    return [] if reads_type(node) else [value for value in node.all_input_nodes if not reads_type(value)]


def nearest(start: Node, neighbours: Callable[[Node], Iterable[Node]], fits: Callable[[Node], bool]) -> Node | None:
    """The first node that *fits* on the shortest way from *start* over its *neighbours*, or ``None``."""
    queue, seen = deque([start]), {start}
    while queue:
        node = queue.popleft()
        if node is not start and fits(node):
            return node
        new = [other for other in neighbours(node) if other not in seen]
        seen.update(new)
        queue.extend(new)
    return None
