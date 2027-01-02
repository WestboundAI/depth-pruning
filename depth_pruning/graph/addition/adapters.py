# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""Operation contracts. Unknown operations fail closed and can be registered."""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
import operator
from numbers import Real

import sympy as sp
import torch
from torch import nn
from torch.fx import GraphModule, Node

from depth_pruning._types import hands_input_on, is_forward_conv, is_linear, is_torch_norm
from depth_pruning.graph.ops import (
    ADDITION_TARGETS, EFFECTS_META_KEY, INPLACE_OPERATORS, LIST_VIEW_METHODS, MULTIPLICATION_NAMES,
    UPSAMPLING_NAMES, VIEW_FUNCTIONS, VIEW_METHODS, VIEWS_OF_EACH, VIEWS_OF_ONE, is_foreign, limit, operands,
    reads_device, target_name,
)
from depth_pruning.graph.with_blocks import WithBlock

from .spec import TensorContract, promote_dtypes


# Storage effects


@dataclass(frozen=True)
class StorageEffects:
    """What a node does to the storage of its inputs.

    ``alias_list`` marks a list result whose elements alias the inputs
    (``split``); the walk follows such a list only through ``getitem``.
    ``one_each`` marks a list whose element ``i`` aliases ``aliases[i]``
    alone (``broadcast_tensors``). If that is the node itself, the element
    has storage of its own.
    """

    writes: tuple[Node, ...] = ()
    aliases: tuple[Node, ...] = ()
    unsupported: str | None = None
    alias_list: bool = False
    one_each: bool = False


_NO_EFFECTS = StorageEffects()
_DROPOUTS = frozenset({"dropout", "dropout1d", "dropout2d", "dropout3d", "feature_dropout", "alpha_dropout",
                       "feature_alpha_dropout"})


def _tensor_nodes(value: object) -> list[Node] | None:
    """The nodes in a tensor argument; ``None`` when it holds anything else."""
    if value is None:
        return []
    if isinstance(value, Node):
        return [value]
    if isinstance(value, (list, tuple)) and all(v is None or isinstance(v, Node) for v in value):
        return [v for v in value if isinstance(v, Node)]
    return None


def _first_arg_effects(node: Node, *, write: bool) -> StorageEffects:
    """Effects of an op that aliases, and when *write* also writes, its first argument.

    The first argument may be a container (``getitem`` on a ``split``
    result); only a write needs it to be a tensor, since an in-place
    operator on a Python number creates a new value.
    """
    first = node.args[0] if node.args else None
    if not isinstance(first, Node):
        return _NO_EFFECTS
    if write:
        val = first.meta.get("val")
        if val is not None and not isinstance(val, torch.Tensor):
            return _NO_EFFECTS
    return StorageEffects(writes=(first,) if write else (), aliases=(first,))


def _view_effects(node: Node, name: str) -> StorageEffects:
    """Effects of the view *name*: its result, or each element of its list, may alias its first argument."""
    aliases = _first_arg_effects(node, write=False).aliases
    return StorageEffects(aliases=aliases, alias_list=bool(aliases) and name in LIST_VIEW_METHODS)


def _several_views(node: Node, name: str) -> StorageEffects:
    """Effects of the function *name* on one tensor or on several, given one by one or as a list."""
    tensors = operands(node)
    if len(tensors) > 1 and name in VIEWS_OF_ONE:
        return _NO_EFFECTS
    return StorageEffects(aliases=tuple(tensors), one_each=len(tensors) > 1)


def _shown_effects(node: Node) -> StorageEffects:
    """Effects of a function from outside PyTorch, as the example run showed them."""
    if EFFECTS_META_KEY not in node.meta:
        return StorageEffects(unsupported="the example run did not show what it does to its inputs")
    values = operands(node)
    written, held = (tuple(values[number] for number in numbers) for numbers in node.meta[EFFECTS_META_KEY])
    return StorageEffects(writes=written, aliases=held)


def _schema_effects(node: Node, schema: torch.FunctionSchema) -> StorageEffects:
    """Writes and aliases declared by an ATen schema.

    Arguments are bound by position, then by name.  A return aliases
    every argument whose alias set intersects its own, and an argument
    whose after-set is the wildcard (``split``, ``unbind``) may be
    aliased by any output.  Possible aliases count: ``reshape`` and
    ``to`` may return a copy, but an extra edge can only reject a
    branch, never accept an unsafe one.
    """
    returned = [r.alias_info for r in schema.returns if r.alias_info is not None]
    returns_list = bool(schema.returns) and isinstance(schema.returns[0].type, torch._C.ListType)
    writes: list[Node] = []
    aliases: list[Node] = []
    alias_list = False
    for index, arg in enumerate(schema.arguments):
        info = arg.alias_info
        if info is None:
            continue
        if not arg.kwarg_only and index < len(node.args):
            value = node.args[index]
        elif arg.name in node.kwargs:
            value = node.kwargs[arg.name]
        elif info.is_write:
            return StorageEffects(unsupported=f"its written argument {arg.name!r} is not bound")
        else:
            continue
        nodes = _tensor_nodes(value)
        if nodes is None:
            return StorageEffects(unsupported=f"its argument {arg.name!r} is not a node or a list of nodes")
        if info.is_write:
            writes.extend(nodes)
        if "*" in info.after_set or any(info.before_set & r.before_set for r in returned):
            aliases.extend(nodes)
            alias_list = alias_list or (returns_list and "*" in info.after_set)
    return StorageEffects(writes=tuple(writes), aliases=tuple(aliases), alias_list=alias_list)


def _effects(node: Node) -> StorageEffects:
    """Inputs *node* writes in place and inputs its result may alias.

    ATen ops follow their schema.
    :func:`~depth_pruning.graph.export.patches.remap_aten_merge_targets`
    turns ``aten.add_`` into ``operator.iadd`` and drops that schema, so the
    Python in-place operators are listed here.  Views called as functions
    (``torch.flatten(x)``) alias like their method form, and an ``out=``
    argument is written.  Some aliases are in no schema: a dropout call
    returns its input itself while it is off, ``type_as`` and
    ``atleast_3d`` do so when nothing is to change, and an ``einsum`` of
    one tensor may only permute it.  Other schema-less calls are treated as
    fresh storage.  PyTorch's sample inputs for its own operations show no
    other alias, except the bin edges that ``histogramdd`` hands back.
    What any other function does, the example run shows.
    """
    target = node.target
    if is_foreign(node):
        return _shown_effects(node)
    if node.op == "call_function":
        if target_name(node) in _DROPOUTS and _is_native(node):
            return _first_arg_effects(node, write=node.kwargs.get("inplace") is True)
        if target_name(node) in VIEWS_OF_EACH | VIEWS_OF_ONE:
            return _several_views(node, target_name(node))
        if isinstance(target, torch._ops.OpOverload):
            effects = _schema_effects(node, target._schema)
            if effects == _NO_EFFECTS and target_name(node) in VIEW_METHODS:
                return _view_effects(node, target_name(node))
            return effects
        if "out" in node.kwargs:
            written = _tensor_nodes(node.kwargs["out"])
            if written is None:
                return StorageEffects(unsupported="its 'out' argument is not a node or a list of nodes")
            return StorageEffects(writes=tuple(written), aliases=tuple(written))
        if target in INPLACE_OPERATORS:
            return _first_arg_effects(node, write=True)
        if target is operator.setitem:
            effects = _first_arg_effects(node, write=True)
            return StorageEffects(writes=effects.writes)
        if target in (operator.getitem, operator.pos) or target is getattr and node.args[1] in VIEW_METHODS:
            return _first_arg_effects(node, write=False)
        if target in VIEW_FUNCTIONS:
            return _view_effects(node, target.__name__)
        name = getattr(target, "__name__", "")
        if (name.endswith("_") and not name.endswith("__")) or node.kwargs.get("inplace") is True:
            return _first_arg_effects(node, write=True)
    elif node.op == "call_method" and isinstance(target, str):
        if target.endswith("_") and not target.endswith("__"):
            return _first_arg_effects(node, write=True)
        if target in VIEW_METHODS:
            return _view_effects(node, target)
    return _NO_EFFECTS


def _block_effects(node: Node, body: GraphModule) -> StorageEffects:
    """Effects of a ``with`` block: what its steps in *body* write, and what each of its results holds."""
    inputs = (step for step in body.graph.nodes if step.op == 'placeholder')
    given = {step: value for step, value in zip(inputs, node.args) if isinstance(value, Node)}
    held: dict[Node, tuple[Node, ...]] = {}
    written: list[Node] = []
    for step in body.graph.nodes:
        if step.op == 'output':
            continue
        effects = call_effects(step, body)
        held[step] = held_tensors(step, effects, held)
        if effects.unsupported or not held[step]:
            return StorageEffects(unsupported=effects.unsupported or 'a step of it may alias more than one tensor')
        written += [given[tensor] for value in effects.writes for tensor in held[value] if tensor in given]
    [results] = next(iter(reversed(body.graph.nodes))).args
    aliases = [given.get(tensor, node) for result in results for tensor in held[result]]
    return StorageEffects(tuple(dict.fromkeys(written)), tuple(aliases) if {*aliases} - {node} else (), one_each=True)


def call_effects(node: Node, model: nn.Module) -> StorageEffects:
    """The effects of the call *node* in *model*, without the adapters that an addition policy adds."""
    module = model.get_submodule(node.target) if node.op == 'call_module' else None
    if isinstance(module, WithBlock):
        return _block_effects(node, module.body)
    if getattr(module, 'inplace', False):
        return _first_arg_effects(node, write=True)
    return _effects(node)


def held_tensors(node: Node, effects: StorageEffects, held: dict[Node, tuple[Node, ...]]) -> tuple[Node, ...]:
    """The tensors whose storage the result of *node* holds: *node* itself if that is new, else what it read.

    One tensor, or one per element of a list whose elements have different
    ones. Empty if the result may hold either of several. *held* has the
    answer for every earlier node.
    """
    if not effects.aliases:
        return (node,)
    tensors = tuple(tensor for alias in effects.aliases for tensor in held.get(alias, (alias,)))
    if len(set(tensors)) == 1:
        return tensors[:1]
    if effects.one_each:
        return tensors
    if node.target is operator.getitem and type(node.args[1]) is int:
        return (tensors[node.args[1]],)
    return ()


def changes_in_place(traced: GraphModule) -> dict[str, set[str]]:
    """The inputs that a node only changes in place, by name.

    ``y[:, :3].mul_(2)`` on a line of its own shows only in what later lines
    read of ``y``. So its view is no reader of ``y``, and its product none of
    the view. ``z[:, :3].copy_(y)`` changes ``z`` and reads ``y``.
    """
    held: dict[Node, tuple[Node, ...]] = {}
    changed: dict[Node, Node] = {}
    for node in traced.graph.nodes:
        effects = call_effects(node, traced)
        held[node] = held_tensors(node, effects, held) or (node,)
        if effects.writes and not node.users:
            changed[node] = held[effects.writes[0]][0]
    for node in reversed(traced.graph.nodes):
        tensors = {changed.get(user) for user in node.users}
        if len(tensors) == 1 and (tensor := tensors.pop()) is not None:
            changed[node] = tensor
    only_changed = {node.name: {value.name for value in node.all_input_nodes if tensor in held[value]}
                    for node, tensor in changed.items()}
    return {name: values for name, values in only_changed.items() if values}


@dataclass(frozen=True)
class Addition:
    """Two operands and their scale factors.

    *inplace* is only a note. Declare a write with ``Operation.effects``,
    so that validation can see it.
    """
    operands: tuple[Node, Node]
    coefficients: tuple[float, float] = (1, 1)
    inplace: bool = False


@dataclass(frozen=True)
class Operation:
    """Describe an operation for addition discovery and validation.

    ``contract(node, context)`` supplies a tensor contract when known.
    ``effects(node, context)`` returns ``StorageEffects`` with its aliases
    and writes. Omit it to use the built-in analysis. Both must hold for
    every supported input.
    """
    kind: str = "structural"
    contract: object = None
    effects: object = None
    tail: bool = False
    atomic: bool = False


def bind_add(node, context=None):
    """Resolve a two-tensor sum using a registered adapter or a built-in addition rule."""
    if context is not None:
        matches = [result for adapter in context.policy.addition_adapters
                   if (result := adapter(node, context)) is not None]
        if len(matches) > 1:
            raise ValueError(f"Ambiguous addition adapters at {node.name}")
        if matches:
            return matches[0]
    name = target_name(node)
    supported = (node.op == 'call_function' and (
        node.target in ADDITION_TARGETS or
        isinstance(node.target, torch._ops.OpOverload) and name in ('add', 'add_')
    )) or (node.op == 'call_method' and name in ('add', 'add_', '__add__', '__iadd__'))
    if not supported or node.kwargs.get('out') is not None:
        return None
    a = node.args[0] if node.args else node.kwargs.get('input', node.kwargs.get('self'))
    b = node.args[1] if len(node.args) > 1 else node.kwargs.get('other')
    alpha = node.kwargs.get('alpha', node.args[2] if len(node.args) > 2 else 1)
    if not isinstance(a, Node) or not isinstance(b, Node) or not isinstance(alpha, Real) or not math.isfinite(alpha):
        return None
    return Addition((a, b), (1, alpha), name in ('add_', '__iadd__', 'iadd'))


#: Pooling and upsampling modules, each with the function it calls.
_POOLS = {nn.MaxPool1d: 'max_pool1d', nn.MaxPool2d: 'max_pool2d', nn.MaxPool3d: 'max_pool3d',
          nn.AvgPool1d: 'avg_pool1d', nn.AvgPool2d: 'avg_pool2d', nn.AvgPool3d: 'avg_pool3d',
          nn.AdaptiveAvgPool1d: 'adaptive_avg_pool1d', nn.AdaptiveAvgPool2d: 'adaptive_avg_pool2d',
          nn.AdaptiveAvgPool3d: 'adaptive_avg_pool3d', nn.Upsample: 'interpolate'}
_ACTS = (nn.ReLU, nn.ReLU6, nn.SiLU, nn.GELU, nn.Sigmoid, nn.Tanh,
         nn.LeakyReLU, nn.ELU, nn.Hardswish, nn.Hardsigmoid, nn.Softmax,
         nn.PReLU, nn.Identity, nn.Dropout, nn.Dropout2d, nn.Dropout3d)
_UNARY = {'relu', 'relu6', 'silu', 'gelu', 'sigmoid', 'tanh', 'hardswish',
          'hardsigmoid', 'leaky_relu', 'dropout', 'softmax', 'clone', 'contiguous',
          'detach', 'neg', 'abs', 'sqrt', 'rsqrt', 'pow'}
_NORM_NAMES = {'layer_norm', 'rms_norm', 'group_norm', 'batch_norm', 'instance_norm'}


def _is_native(node):
    """Whether *node* calls a method, an ATen operation or a function of PyTorch or ``operator``.

    Arbitrary Python functions are not recognized merely by their spelling.
    """
    return node.op == 'call_method' or isinstance(node.target, torch._ops.OpOverload) or (
        node.op == 'call_function' and getattr(node.target, '__module__', '').startswith(('torch', '_operator')))


def builtin_operation(node, ctx):
    """Classify an FX operation for addition discovery, returning ``None`` if unsupported."""
    if node.op == 'call_module':
        module = ctx.module(node.target)
        if is_linear(module) or is_forward_conv(module):
            return Operation('transform')
        if is_torch_norm(module) or ctx.is_norm(node.target):
            return Operation('norm', tail=True, atomic=True)
        if isinstance(module, _ACTS) or (ctx.classifier and ctx.classifier.is_coupled_fqn(node.target)):
            return Operation('activation', tail=True)
        if isinstance(module, tuple(_POOLS)):
            return Operation('pool')
        if isinstance(module, (nn.Flatten, nn.Unflatten)):
            return Operation(effects=lambda node, ctx: StorageEffects(aliases=tuple(node.all_input_nodes)))
        if isinstance(module, WithBlock):
            return Operation(effects=lambda node, ctx: call_effects(node, ctx.model))
        if isinstance(module, nn.Embedding):
            return Operation()
        # Existing registered transforms may have custom implementations. Their
        # tensor contracts still need export evidence or an explicit adapter.
        if ctx.is_transform(node.target):
            return Operation('transform')
        return None
    name = target_name(node)
    if not _is_native(node):
        return None
    if name in ('linear', 'conv1d', 'conv2d', 'conv3d', 'convolution'):
        return Operation('transform')
    if name in _NORM_NAMES:
        return Operation('norm', tail=True, atomic=True)
    if (plain := name.removesuffix('_')) in _UNARY:  # tanh_ as tanh
        return Operation('activation', tail=plain not in {'clone', 'detach', 'contiguous', 'pow', 'neg', 'abs', 'sqrt', 'rsqrt'})
    if name in MULTIPLICATION_NAMES:
        return Operation('scale')
    # ATen has explicit alias schemas even for operations whose shape is opaque.
    return Operation()


def operation_effects(node, ctx):
    """Resolve which inputs an operation aliases or writes, including custom adapter rules."""
    op = ctx.operation(node)
    if op is not None and op.effects is not None:
        return op.effects(node, ctx)
    if node.op == 'call_module':
        module = ctx.module(node.target)
        if getattr(module, 'inplace', False):
            return _first_arg_effects(node, write=True)
        if hands_input_on(module):
            return _first_arg_effects(node, write=False)
        if op is None and not str(node.target).startswith('_depth_pruning_input_constraints'):
            return StorageEffects(unsupported='unregistered opaque module effects')
    return _effects(node)


def _tuple(value, n):
    """An option for *n* axes, given once for all of them or once for each."""
    values = (value,) if isinstance(value, (Real, sp.Basic)) else tuple(value)
    return values * n if len(values) == 1 else values


def _broadcast(a, b, ctx):
    out = []
    for x, y in zip((1,) * max(0, len(b)-len(a)) + a,
                    (1,) * max(0, len(a)-len(b)) + b):
        x, y = ctx.resolve(x), ctx.resolve(y)
        if x == y or y == 1:
            out.append(x)
        elif x == 1:
            out.append(y)
        else:
            # The add may enforce equality OR broadcast at execution. Neither
            # possibility alone proves the result equal to one operand.
            out.append(sp.Max(x, y))
    return tuple(out)


_CASTS = {'float': torch.float32, 'half': torch.float16, 'bfloat16': torch.bfloat16}
_CONVERSION_KEYWORDS = frozenset({'input', 'self', 'dtype', 'device', 'layout', 'non_blocking', 'copy',
                                  'memory_format', 'pin_memory'})


def _converted(node, name, x, args, kw):
    """The contract after a dtype or device conversion, or None if its target is unknown.

    ``to`` takes a dtype, a device, both, or another tensor whose dtype
    and device it adopts, as ``type_as`` adopts the other tensor's type.
    A target computed in the graph, which the analysis cannot read, and a
    non-strided layout leave the result unknown.
    """
    if any(key not in _CONVERSION_KEYWORDS for key in kw) or kw.get('layout') not in (None, torch.strided):
        return None
    dtype, device = _CASTS.get(name), None
    targets = [*zip(node.args[1:], args[1:]),
               *((node.kwargs[key], kw[key]) for key in ('dtype', 'device') if key in kw)]
    for raw, value in targets:
        if isinstance(value, TensorContract) and name in ('to', 'type_as'):
            dtype, device = value.dtype, value.device
        elif isinstance(raw, Node) and not isinstance(value, torch.dtype):
            if value is None or not reads_device(raw):
                return None
            device = value
        elif isinstance(value, torch.dtype):
            dtype = value
        elif isinstance(value, (str, torch.device)):
            device = torch.device(value)
        elif not (value is None or isinstance(value, (bool, torch.memory_format))):
            return None
    if name == 'type_as' and dtype is None:
        return None
    return replace(x, dtype=x.dtype if dtype is None else dtype, device=x.device if device is None else device)


def _pooled_size(size, kernel, stride, padding, dilation, ceil_mode):
    """How many pooling windows fit along an axis, or None when that is not proven.

    In ceil mode a window may reach past the input, but it must start inside
    the input or the padding before it. Which of the two ends the row depends
    on the size, so a symbolic size proves nothing.
    """
    room = size + 2*padding - dilation*(kernel-1) - 1
    if not ceil_mode:
        return sp.floor(room/stride) + 1
    if not sp.sympify(size).is_Integer:
        return None
    return min(-(-room // stride) + 1, -(-(size+padding) // stride))


def _upsampled_size(size, scale):
    """*size* times *scale* without its fraction, or None when that is not proven.

    The product is a rounded float, so on a symbolic size only a whole
    scale is exact.
    """
    if sp.sympify(size).is_Integer:
        return int(float(size) * scale)
    return size * int(scale) if float(scale).is_integer() else None


def _resampled(shape, name, options):
    """*shape* after the pooling or upsampling function *name*, or None when a size is not proven."""
    n = len(shape) - 2 if name in UPSAMPLING_NAMES else int(name[-2])
    if n < 1 or len(shape) not in (n+1, n+2):
        return None
    kept, sizes = shape[:-n], shape[-n:]
    asked = options.get('size', options.get('output_size'))
    if asked is not None:
        sizes = tuple(a if b is None else b for a, b in zip(sizes, _tuple(asked, n)))
    elif name in UPSAMPLING_NAMES:
        scales = options.get('scale_factor', options.get('scale_factors'))
        sizes = tuple(map(_upsampled_size, sizes, _tuple(scales, n)))
    else:
        kernel = options.get('kernel_size')
        windows = (kernel, options.get('stride') or kernel, options.get('padding', 0), options.get('dilation', 1))
        sizes = tuple(_pooled_size(*axis, options.get('ceil_mode', False))
                      for axis in zip(sizes, *(_tuple(option, n) for option in windows)))
    return None if len(sizes) != n or None in sizes else kept + sizes


def _unflattened(shape, options):
    """*shape* with one axis laid out in several, or None when their sizes cannot hold it."""
    dim, sizes = options.get('dim'), tuple(options.get('sizes', options.get('unflattened_size')))
    if not isinstance(dim, int) or sizes.count(-1) > 1:
        return None
    dim %= len(shape)
    rest = sp.simplify(sp.sympify(shape[dim]) / sp.prod(size for size in sizes if size != -1))
    if rest.is_integer is False or (-1 not in sizes and rest.is_number and rest != 1):
        return None
    return shape[:dim] + tuple(rest if size == -1 else size for size in sizes) + shape[dim+1:]


#: The arguments of each pooling, upsampling and unflatten function that set its
#: output's shape, in call order after the input. An ATen call goes by its schema.
_SHAPE_OPTIONS = {
    **{f'max_pool{n}d': ('kernel_size', 'stride', 'padding', 'dilation', 'ceil_mode') for n in (1, 2, 3)},
    **{f'avg_pool{n}d': ('kernel_size', 'stride', 'padding', 'ceil_mode') for n in (1, 2, 3)},
    **{f'adaptive_avg_pool{n}d': ('output_size',) for n in (1, 2, 3)},
    **dict.fromkeys(UPSAMPLING_NAMES, ('size', 'scale_factor')),
    'unflatten': ('dim', 'sizes'),
}
#: The modules that call one, with their options under the names of its arguments.
_SHAPE_MODULES = {**_POOLS, nn.Unflatten: 'unflatten'}


def _shape_function(node, ctx):
    """The function of :data:`_SHAPE_OPTIONS` that *node* calls, itself or through a module, or ''."""
    if node.op == 'call_module':
        module = ctx.module(node.target)
        return next((name for kind, name in _SHAPE_MODULES.items() if isinstance(module, kind)), '')
    name = target_name(node)
    return name if name in _SHAPE_OPTIONS and _is_native(node) else ''


def infer_from_options(node, ctx):
    """The contract of a pooling, upsampling or unflatten call, or None when its options do not prove one."""
    name, op = _shape_function(node, ctx), ctx.operation(node)
    if not name or op.contract is not None:
        return None   # another call, or one whose adapter has decided
    if any(ctx.values.get(n) is None for n in node.all_input_nodes):
        return None   # an option computed in the graph is unknown, which is not the same as left out
    args = torch.fx.map_arg(node.args, ctx.values.get)
    kw = torch.fx.map_arg(dict(node.kwargs), ctx.values.get)
    x = args[0] if args else kw.get('input', kw.get('self'))
    if node.op == 'call_module':
        options = vars(ctx.module(node.target))
    else:
        aten = isinstance(node.target, torch._ops.OpOverload)
        names = [a.name for a in node.target._schema.arguments[1:]] if aten else _SHAPE_OPTIONS[name]
        options = {**dict(zip(names, args[1:])), **kw}
    shape = _unflattened(x.shape, options) if name == 'unflatten' else _resampled(x.shape, name, options)
    if shape is None:
        return None
    value = replace(x, shape=shape, provenance='structural')
    return (value, replace(value, dtype=torch.int64)) if options.get('return_indices') else value


def infer_contract(node, ctx):
    """Infer the output contract from symbolic shapes without assuming calibration sizes are fixed."""
    op = ctx.operation(node)
    if op is not None and op.contract is not None:
        return op.contract(node, ctx)
    args = torch.fx.map_arg(node.args, lambda n: ctx.values.get(n))
    kw = torch.fx.map_arg(dict(node.kwargs), lambda n: ctx.values.get(n))
    name = target_name(node)
    x = args[0] if args else kw.get('input', kw.get('self'))
    module = ctx.module(node.target) if node.op == 'call_module' else None
    if node.target is getattr and len(args) == 2 and isinstance(x, TensorContract):
        return {'shape': x.shape, 'dtype': x.dtype, 'device': x.device}.get(args[1])
    if node.target is limit and isinstance(x, TensorContract):
        return limit(x, args[1])
    if node.target is operator.getitem and not isinstance(x, TensorContract):
        try:
            return x[args[1]]
        except (TypeError, IndexError, KeyError):
            return None
    if name in ('size', 'dim', 'numel') and isinstance(x, TensorContract):
        if name == 'dim':
            return len(x.shape)
        if name == 'numel':
            return sp.prod(x.shape)
        return x.shape[args[1]] if len(args) > 1 else x.shape
    if name in ('mul', 'add', 'sub', 'floordiv') and len(args) >= 2 and all(isinstance(a, (Real, sp.Basic)) for a in args[:2]):
        return {'mul': operator.mul, 'add': operator.add, 'sub': operator.sub, 'floordiv': operator.floordiv}[name](*args[:2])
    if name in ('cat', 'concat') and isinstance(x,(tuple,list)) and x and all(isinstance(t,TensorContract) for t in x):
        dim=args[1] if len(args)>1 else kw.get('dim',0)
        shape=list(x[0].shape)
        shape[dim]=sum(t.shape[dim] for t in x)
        return replace(x[0],shape=tuple(shape))
    if isinstance(module,nn.Embedding) and isinstance(x,TensorContract):
        return TensorContract(x.shape+(module.embedding_dim,),module.weight.dtype,module.weight.device)
    # Export lowers Embedding to a function. Reconstruct its contract from live
    # inputs/weights when width pruning discards the original export metadata.
    if node.op == 'call_function' and node.target in (torch.embedding, torch.ops.aten.embedding.default,
                                                     torch.nn.functional.embedding):
        if node.target is torch.nn.functional.embedding:
            indices, weight = x, args[1] if len(args) > 1 else kw.get('weight')
        else:
            weight = args[0] if args else kw.get('weight')
            indices = args[1] if len(args) > 1 else kw.get('indices')
        if isinstance(indices,TensorContract) and isinstance(weight,TensorContract) and len(weight.shape)==2:
            return TensorContract(indices.shape+(weight.shape[1],),weight.dtype,weight.device)
        return None
    if not isinstance(x, TensorContract):
        return None
    shape = x.shape
    result = lambda s: replace(x, shape=tuple(s), provenance='structural')
    addition = bind_add(node, ctx)
    if addition is not None or name in MULTIPLICATION_NAMES | {'sub', 'div', 'truediv'}:
        y = args[1] if len(args) > 1 else kw.get('other')
        if isinstance(y, TensorContract):
            dtype = promote_dtypes(x.dtype, y.dtype)
            device=x.device
            if shape and y.shape:
                ctx.constrain_type(x.device,y.device)
                ctx.constrain_type(y.device,x.device)
            elif not shape:
                device=y.device
            return replace(result(_broadcast(shape, y.shape, ctx)),dtype=dtype,device=device)
        return x if isinstance(y, Real) else None
    if is_linear(module) or name == 'linear':
        weight = args[1] if len(args) > 1 else kw.get('weight')
        dims = (module.out_features, module.in_features) if is_linear(module) else getattr(weight, 'shape', ())
        if len(dims) != 2 or not shape:
            return None
        ctx.constrain(shape[-1], dims[1])
        dtype=module.weight.dtype if module is not None else weight.dtype
        device=module.weight.device if module is not None else weight.device
        ctx.constrain_type(x.dtype,dtype)
        ctx.constrain_type(x.device,device)
        return replace(result(shape[:-1]+(dims[0],)),dtype=dtype,device=device)
    if is_forward_conv(module) or name in ('conv1d', 'conv2d', 'conv3d', 'convolution'):
        if module is not None:
            n = len(module.kernel_size)
            cin, cout, kernel = module.in_channels, module.out_channels, module.kernel_size
            stride, padding, dilation = module.stride, module.padding, module.dilation
        else:
            weight = args[1] if len(args) > 1 else kw.get('weight')
            if not isinstance(weight, TensorContract):
                return None
            cout, cin, *kernel = weight.shape
            n = len(kernel)
            def get(i, k, default):
                return args[i] if len(args) > i else kw.get(k, default)
            stride, padding, dilation = get(3, 'stride', 1), get(4, 'padding', 0), get(5, 'dilation', 1)
            if name == 'convolution':
                if get(6, 'transposed', False):
                    return None
                groups = get(8, 'groups', 1)
            else:
                groups = get(6, 'groups', 1)
            cin *= groups
        if len(shape) not in (n+1, n+2):
            return None
        axis = len(shape)-n-1
        ctx.constrain(shape[axis], cin)
        if padding == 'same':
            spatial = shape[-n:]
        else:
            if padding == 'valid':
                padding = 0
            spatial = tuple(sp.floor((s + 2*p - d*(k-1)-1)/t)+1 for s,p,d,k,t in
                            zip(shape[-n:], _tuple(padding,n), _tuple(dilation,n), kernel, _tuple(stride,n)))
        dtype=module.weight.dtype if module is not None else weight.dtype
        device=module.weight.device if module is not None else weight.device
        ctx.constrain_type(x.dtype,dtype)
        ctx.constrain_type(x.device,device)
        return replace(result(shape[:axis]+(cout,)+spatial),dtype=dtype,device=device)
    if is_torch_norm(module) or (op is not None and op.kind == 'norm'):
        if isinstance(module, nn.LayerNorm):
            for a,b in zip(shape[-len(module.normalized_shape):], module.normalized_shape):
                ctx.constrain(a,b)
        return x
    if isinstance(module, _ACTS) or name.removesuffix('_') in _UNARY or (module is not None and op is not None and op.kind=='activation'):
        return x
    if isinstance(module, tuple(_SHAPE_MODULES)):
        return infer_from_options(node, ctx)
    if node.target is operator.getitem:
        indices=args[1] if isinstance(args[1],tuple) else (args[1],)
        ellipsis_count=sum(i is Ellipsis for i in indices)
        if ellipsis_count:
            fill=len(shape)-sum(i is not None and i is not Ellipsis for i in indices)
            indices=tuple(j for i in indices for j in ((slice(None),)*fill if i is Ellipsis else (i,)))
        out=[]
        axis=0
        for index in indices:
            if index is None:
                out.append(1)
                continue
            if axis>=len(shape):
                return None
            dim=shape[axis]
            axis+=1
            if isinstance(index,(int,sp.Basic)):
                continue
            if not isinstance(index,slice):
                return None
            if index.start is None and index.stop is None and index.step is None:
                out.append(dim)
            else:
                start=index.start or 0
                stop=dim if index.stop is None else index.stop
                if isinstance(stop,int) and stop<0:
                    stop=dim+stop
                if isinstance(start,int) and start<0:
                    start=dim+start
                out.append(sp.ceiling((stop-start)/(index.step or 1)))
        return result(tuple(out)+shape[axis:])
    if name=='scaled_dot_product_attention' and len(args)>2 and isinstance(args[2],TensorContract):
        return result(shape[:-1]+(args[2].shape[-1],))
    if name in ('matmul','bmm') and len(args)>1 and isinstance(args[1],TensorContract):
        other=args[1].shape
        if len(shape)<2 or len(other)<2:
            return None
        return result(_broadcast(shape[:-2],other[:-2],ctx)+(shape[-2],other[-1]))
    if name in ('to', '_to_copy', 'type_as', *_CASTS):
        return _converted(node, name, x, args, kw)
    if name in ('mean', 'sum'):
        dims = args[1] if len(args)>1 else kw.get('dim')
        keep = args[2] if len(args)>2 else kw.get('keepdim',False)
        dims = range(len(shape)) if dims is None else ((dims,) if isinstance(dims,int) else dims)
        dims = {d % len(shape) for d in dims}
        return result(tuple(1 if i in dims else s for i,s in enumerate(shape)) if keep else tuple(s for i,s in enumerate(shape) if i not in dims))
    if name in ('transpose', 'swapaxes'):
        s = list(shape)
        a,b=args[1:3]
        s[a],s[b]=s[b],s[a]
        return result(s)
    if name == 'permute':
        dims = args[1] if len(args)==2 else args[1:]
        return result(tuple(shape[i] for i in dims))
    if name == 'unsqueeze':
        dim=args[1] % (len(shape)+1)
        return result(shape[:dim]+(1,)+shape[dim:])
    if name in ('view','reshape','expand','repeat'):
        dims = args[1] if len(args)==2 and isinstance(args[1],(tuple,list)) else args[1:]
        if not all(isinstance(d,(int,sp.Basic)) for d in dims):
            return None
        if name in ('expand','repeat'):
            if len(dims)<len(shape):
                return None
            aligned=(1,)*(len(dims)-len(shape))+shape
            return result(tuple(a*b if name=='repeat' else a if b==-1 else b for a,b in zip(aligned,dims)))
        if sum(d==-1 for d in dims)>1:
            return None
        total=sp.prod(shape)
        known=sp.prod(d for d in dims if d!=-1)
        return result(tuple(sp.simplify(total/known) if d==-1 else d for d in dims))
    if name == 'flatten' or isinstance(module,nn.Flatten):
        start=module.start_dim if module else (args[1] if len(args)>1 else kw.get('start_dim',0))
        end=module.end_dim if module else (args[2] if len(args)>2 else kw.get('end_dim',-1))
        start%=len(shape)
        end%=len(shape)
        return result(shape[:start]+(sp.prod(shape[start:end+1]),)+shape[end+1:])
    return None
