# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""Maintain the traced FX graph and the channel dependencies of its current version.

Override :meth:`GraphBuilder.try_build_fx_graph` to provide another
tracing strategy while reusing the graph analysis and rewrite logic.
"""

from __future__ import annotations

import copy
import inspect
import logging
from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Callable

import torch
from torch.fx import Graph, GraphModule, Interpreter, Node, Tracer
from torch.fx.node import map_arg
from torch.fx.operator_schemas import get_signature_for_torch_op
from torch.fx.proxy import TraceError
from torch.nn import Module
from torch.utils._pytree import tree_leaves, tree_map_only

from depth_pruning._types import TORCH_POOLING, TORCH_RESHAPE, discover_dropout_types
from depth_pruning.graph.addition.adapters import call_effects, changes_in_place
from depth_pruning.graph.dependency import trace_dependency_graph
from depth_pruning.graph.detach import attach_layer_reads, find_layer_reads
from depth_pruning.graph.devices import DeviceFinder, names
from depth_pruning.graph.dropout import dropout_calls_to_layers
from depth_pruning.graph.fx_grouping import FxGroupBuilder
from depth_pruning.graph.merge_handlers import ElementWiseHandler
from depth_pruning.graph.rewrite.delete import fx_rewire_and_delete, module_purity, rewire_graph
from depth_pruning.graph.ops import (
    BROADCAST_META_KEY,
    CAT_TARGETS,
    EFFECTS_META_KEY,
    MERGE_METHODS,
    RANK_META_KEY,
    SHAPE_META_KEY,
    cat_dim,
    cat_dim_slot,
    data_inputs,
    is_foreign,
    is_shape_query,
    operands,
    tensor_rank,
    tensor_shape,
)
from depth_pruning.graph.second_trace import Way, another_name, explain, follow
from depth_pruning.graph.taps import tap_nodes
from depth_pruning.graph.with_blocks import WithBlock
from depth_pruning.utils.example_run import (
    example_call, example_run, home, interpret_example, moved_along, restore_point, state_devices, train_modes_kept,
)

if TYPE_CHECKING:
    from torch_pruning.dependency import DependencyGraph

logger = logging.getLogger(__name__)


def _call_with_example(model, call):
    args, kwargs = call
    return model(*args, **kwargs)


# Post-trace normalisation (shared by every builder)


def _holds_state(module: Module) -> bool:
    return (
        next(module.parameters(), None) is not None
        or next(module.buffers(), None) is not None
    )


def unshare_stateless_calls(gm: GraphModule) -> dict[str, str]:
    """Give each extra call of a parameter- and buffer-free module its own copy.

    One module object serving several call sites breaks two assumptions:
    Torch-Pruning keys dependency nodes by module object, so it couples
    the channels of unrelated sites, and the rewiring erases every call
    of a pruned target.  A module without parameters or buffers computes
    the same result from a copy, so every call after the first gets one.
    A call through another attribute path to the same object rebinds
    that path to a copy; a path called again gets a sibling attribute
    ``<leaf>_call<i>`` and its node is retargeted.  Modules with
    parameters or buffers (tied weights) stay shared, and group discovery
    refuses to remove them at a single call site.

    Returns ``{copy_path: source_path}`` for every copy made.
    """
    calls = [
        (node, gm.get_submodule(node.target))
        for node in gm.graph.nodes
        if node.op == "call_module" and isinstance(node.target, str)
    ]
    first_path: dict[int, str] = {}
    taken: set[str] = set()
    copies: dict[str, str] = {}
    retargeted = False
    for node, module in calls:
        key = id(module)
        if key not in first_path:
            first_path[key] = node.target
            taken.add(node.target)
            continue
        if _holds_state(module):
            continue
        parent, _, leaf = node.target.rpartition(".")
        owner = gm.get_submodule(parent)
        if node.target in taken:
            index = 1
            while hasattr(owner, f"{leaf}_call{index}"):
                index += 1
            path = f"{parent}.{leaf}_call{index}" if parent else f"{leaf}_call{index}"
            gm.add_submodule(path, copy.deepcopy(module))
            node.target = path
            retargeted = True
        else:
            setattr(owner, leaf, copy.deepcopy(module))
            path = node.target
        taken.add(path)
        copies[path] = first_path[key]
    if retargeted:
        gm.recompile()
    return copies


def tensors_to_positions(gm: GraphModule) -> None:
    """Write the tensors that a call gets by keyword as positional arguments, where every later step looks for them.

    ``self.act(input=y)`` becomes ``self.act(y)``, and
    ``torch.add(input=x, other=y, alpha=2)`` becomes
    ``torch.add(x, y, alpha=2)``.
    """
    changed = False
    for node in gm.graph.nodes:
        if not any(map(_holds_node, node.kwargs.values())):
            continue
        args, kwargs = list(node.args), dict(node.kwargs)
        for name in _positional_names(node, gm)[len(args):]:
            if not _holds_node(kwargs.get(name)):
                break
            args.append(kwargs.pop(name))
        if len(args) != len(node.args):
            node.args, node.kwargs, changed = tuple(args), kwargs, True
    if changed:
        gm.recompile()


def statements_to_results(gm: GraphModule) -> None:
    """Let the lines after an in-place call read its result.

    ``self.act(y)`` on a line of its own changes ``y`` for every later
    line. A symbolic trace lets those lines read ``y`` from before the
    call, as if the call did nothing. It returns ``y`` itself, so its
    result can stand in, as in the graphs of ``torch.export``.
    """
    order = {node: index for index, node in enumerate(gm.graph.nodes)}
    changed = False
    for node in order:
        effects = call_effects(node, gm)
        if len(effects.writes) == 1 and effects.aliases == effects.writes and not effects.one_each:  # it returns these
            [written] = effects.writes
            changed |= bool(written.replace_all_uses_with(node, delete_user_cb=lambda user: order[user] > order[node]))
    if changed:
        gm.recompile()


def drop_unread_results(gm: GraphModule) -> None:
    """Erase the sizes, parts and sums that nobody reads, such as the last size of ``b, n, _ = x.shape``.

    An addition gives up a branch only if nothing outside it reads one of
    its results, and an unread size would count as such a reader. A graph
    of ``torch.export`` has none.
    """
    impure = module_purity(gm)

    def stays(node: Node) -> bool:
        only_computes = is_shape_query(node) or getattr(node.target, "__module__", "") == "_operator"
        return not only_computes or impure(node)

    if gm.graph.eliminate_dead_code(is_impure_node=stays):
        gm.recompile()


def _holds_node(value: object) -> bool:
    found: list[Node] = []
    map_arg(value, found.append)
    return bool(found)


def _positional_names(node: Node, gm: GraphModule) -> list[str]:
    """The names of the arguments that the call *node* can take by position, in order; empty if nothing tells them."""
    if node.op == "call_module":
        call = gm.get_submodule(node.target).forward
    elif node.op == "call_method":  # torch.add tells the names for x.add and x.add_
        call = getattr(torch, node.target.removesuffix("_"), None)
    else:
        call = node.target
    try:
        signatures = [inspect.signature(call)]
    except (TypeError, ValueError):  # a function written in C++
        signatures = get_signature_for_torch_op(call) or []
    for signature in signatures:
        try:
            signature.bind(*node.args, **node.kwargs)
        except TypeError:
            continue
        return [name for name, parameter in signature.parameters.items()
                if parameter.kind in (parameter.POSITIONAL_ONLY, parameter.POSITIONAL_OR_KEYWORD)]
    return []


def merge_methods_to_operators(gm: GraphModule) -> None:
    """Write ``x.add(y)`` as ``x + y``, so that every plain sum and product of two branches has one form.

    A call with a number or an option such as ``alpha`` stays.
    """
    calls = [
        node for node in gm.graph.nodes
        if node.op == "call_method" and node.target in MERGE_METHODS
        and len(node.args) == 2 and isinstance(node.args[1], Node) and not node.kwargs
    ]
    for node in calls:
        node.op, node.target = "call_function", MERGE_METHODS[node.target]
    if calls:
        gm.recompile()


def prepare_cat_dims(gm: GraphModule, call: tuple[tuple, dict]) -> int:
    """Record the rank of every ``cat`` whose dim depends on it, and write a
    negative dim that names axis 1 as ``dim=1``.

    Torch-Pruning maps channel indices through a concatenation only when
    its saved dim equals 1, and autograd saves a negative dim as an
    unsigned wrap, so ``cat(..., dim=-3)`` on NCHW looked like a
    non-channel concat.  Other dims keep their spelling; their rank, kept
    under :data:`~depth_pruning.graph.ops.RANK_META_KEY` when export
    metadata is missing, lets later passes tell the last axis of a Linear
    concat from any other.  A symbolically traced graph has no metadata,
    so it is run once on *call*, in eval mode without gradients, and only
    when such a ``cat`` exists.

    Returns how many dims were rewritten.
    """
    candidates = [
        node for node in gm.graph.nodes
        if node.op == "call_function" and node.target in CAT_TARGETS
        and type(cat_dim(node)) is int and cat_dim(node) not in (0, 1)
    ]
    missing = [node for node in candidates if tensor_rank(node) is None]
    if missing:
        def recorder(node):
            def record(value):
                if isinstance(value, torch.Tensor):
                    node.meta[RANK_META_KEY] = value.dim()
            return [record]

        with example_run(gm, call) as (args, kwargs), torch.no_grad(), \
                tap_nodes(gm, {n.name: recorder(n) for n in missing}):
            gm(*args, **kwargs)
    rewritten = 0
    for node in candidates:
        rank = tensor_rank(node)
        where, dim = cat_dim_slot(node)
        if rank is None or dim >= 0 or dim + rank != 1:
            continue
        if isinstance(where, int):
            node.args = (*node.args[:where], 1, *node.args[where + 1:])
        else:
            node.kwargs = {**node.kwargs, where: 1}
        rewritten += 1
    if rewritten:
        gm.recompile()
    return rewritten


class _Recorder(Interpreter):
    """Run a graph and record what it does not show: tensor shapes, and what foreign functions do to their operands.

    ``shown`` gets what the inputs, the layers and the tensors of the model give, without data.
    """

    def __init__(self, gm: GraphModule):
        super().__init__(gm)
        self.shown: dict[Node, Any] = {}

    def run_node(self, node):
        run = super().run_node
        if is_foreign(node):
            value, node.meta[EFFECTS_META_KEY] = _watch(run, node, [self.env[operand] for operand in operands(node)])
        else:
            value = run(node)
        if isinstance(value, torch.Tensor) and tensor_shape(node) is None:
            node.meta[SHAPE_META_KEY] = tuple(value.shape)
        if node.op in ("placeholder", "get_attr", "call_module"):
            self.shown[node] = tree_map_only(torch.Tensor, _outline, value)
        return value


def _outline(tensor: torch.Tensor) -> torch.Tensor:
    """The shape and type of *tensor*, with its numbers only if these are whole ones, which can be places."""
    if tensor.is_floating_point() or tensor.is_complex() or tensor.dtype is torch.bool:
        return torch.empty(tensor.shape, dtype=tensor.dtype, device="meta")
    return tensor.detach().to("cpu", copy=True)


def _watch(run: Callable[[Node], Any], node: Node, given: Sequence[Any]) -> tuple[Any, tuple[tuple[int, ...], ...]]:
    """The result of *run*, and which of the values *given* to it, by number, it wrote and which its result holds."""
    def tensors(value: Any) -> list[torch.Tensor]:
        return [leaf for leaf in tree_leaves(value) if isinstance(leaf, torch.Tensor) and leaf.layout is torch.strided]

    def storages(value: Any) -> set[int]:
        return {tensor.untyped_storage()._cdata for tensor in tensors(value)}

    versions = [[tensor._version for tensor in tensors(value)] for value in given]
    result = run(node)
    written = (number for number, value in enumerate(given) if versions[number] != [t._version for t in tensors(value)])
    held = (number for number, value in enumerate(given) if storages(value) & storages(result))
    return result, (tuple(written), tuple(held))


def _record_example(gm: GraphModule, call: tuple[tuple, dict]) -> dict[Node, Any]:
    """Run *gm* once on *call* and record what it does not show (:class:`_Recorder`). A run that fails records nothing.

    Returns what the inputs, the layers and the tensors of the model gave up to there, without data.
    """
    recorder = _Recorder(gm)
    try:
        interpret_example(recorder, call)
    except Exception as exc:
        logger.warning("Could not record tensor shapes on the example call: %s", exc)
    return recorder.shown


def _none_arguments(model: Module, call: tuple[tuple, dict]) -> dict[str, None]:
    """The arguments of ``model.forward`` that are ``None`` in *call*, given so or left out."""
    args, kwargs = call
    try:
        bound = inspect.signature(model.forward).bind(*args, **kwargs)
    except (TypeError, ValueError):
        return {}
    bound.apply_defaults()
    return {name: None for name, value in bound.arguments.items() if value is None}


def _steps(graph: Graph, absent: Iterable[str]) -> list[tuple]:
    """Each call of *graph* with what it reads, in order. An argument of *absent* reads as ``None``.

    ``concrete_args`` calls the placeholder of such an argument ``mask_1``
    and adds a check of its value, which is no step of ``forward``.
    """
    absent = {name + suffix for name in absent for suffix in ("", "_1")}
    values: dict[Node, str | None] = {}
    steps: list[tuple] = []
    for node in graph.nodes:
        if node.op == "placeholder":
            values[node] = None if node.target in absent else f"%{node.target}"
        elif getattr(node.target, "__name__", None) != "_assert_is_none":
            values[node] = f"%{len(steps)}"
            steps.append((node.op, node.target, map_arg((node.args, node.kwargs), values.get)))
    return steps


def note_broadcasts(gm: GraphModule, call: tuple[tuple, dict]) -> None:
    """Note on every sum and product of two values along which axes it repeats each of them.

    An operand that it repeats is too small to take the place of the result
    once the other one is gone (:mod:`~depth_pruning.graph.rewrite.lone_operands`).
    The note (:func:`~depth_pruning.graph.ops.broadcast_axes`) holds for
    every later edit, as a removal changes channel counts only. A symbolic
    trace shows no shapes, so a graph with a sum or product of two values
    runs once on *call*, in eval mode without gradients. So does one with a
    function from outside PyTorch, to see what that does to its operands.

    An axis of size 1 in both can be an example batch of one. A value that
    no input reaches, such as a parameter, is repeated there too, because
    only the result grows with the batch.
    """
    merges = [
        node for node in gm.graph.nodes
        if node.op == "call_function" and node.target in ElementWiseHandler.targets
        and len(node.args) == 2 and all(isinstance(arg, Node) for arg in node.args)
    ]
    if any(tensor_shape(node) is None and "val" not in node.meta for merge in merges for node in (merge, *merge.args)) \
            or any(is_foreign(node) and EFFECTS_META_KEY not in node.meta for node in gm.graph.nodes):
        _record_example(gm, call)
    constants: set[Node] = set()
    for node in gm.graph.nodes:
        if node.op != "placeholder" and constants.issuperset(data_inputs(node)):
            constants.add(node)
    for merge in merges:
        shape = tensor_shape(merge)
        if shape is not None:
            merge.meta[RANK_META_KEY] = len(shape)
            merge.meta[BROADCAST_META_KEY] = tuple(
                _repeated_axes(tensor_shape(arg), shape, arg in constants) for arg in merge.args)


def _repeated_axes(shape: tuple[int, ...] | None, result: tuple[int, ...], constant: bool) -> frozenset[int] | None:
    """The axes of *result*, counted from the last one, that *shape* lacks, has another size in, or can only be 1 in."""
    if shape is None:
        return None
    return frozenset(axis for axis in range(-len(result), 0) if axis < -len(shape) or shape[axis] != result[axis]
                     or (constant and shape[axis] == 1))


class GraphBuilder:
    """Trace with ``torch.fx.symbolic_trace`` and maintain the graph across pruning steps.

    :meth:`try_build_fx_graph` sets ``fx_graph`` and ``group_builder`` on
    success, or records the error in ``trace_failures``. :meth:`build`
    refreshes module lookups and increments ``version``. Torch-Pruning's
    dependency graph is built on first access after each rebuild, because
    removing additions of equal width never needs it.

    Args:
        model: Module to trace.
        example_inputs: Inputs for the example forward pass.
        example_kwargs: Explicit keyword arguments for that pass.
        dep_graph_args: Options for Torch-Pruning's dependency graph.
        transform_types: Layer types that can start a transform group.
        act_types: Activations to group with a transform.
        norm_types: Normalizations to group with a transform.
    """

    def __init__(
        self,
        model: Module,
        example_inputs: Any,
        *,
        example_kwargs: dict[str, Any] | None = None,
        dep_graph_args: dict[str, Any],
        transform_types: set[type],
        act_types: set[type],
        norm_types: set[type],
    ):
        self.model = model
        self.example_inputs = example_inputs
        self.example_call = example_call(example_inputs, example_kwargs)
        #: The device and the number format that the model has while it is traced.
        self.traced_home = home(model, self.example_call)

        self._dep_graph_args = dict(dep_graph_args)
        if self._dep_graph_args.get("forward_fn") is None:
            self._dep_graph_args.update(example_inputs=self.example_call, forward_fn=_call_with_example)
        self._transform_types = transform_types
        self._act_types = act_types
        self._norm_types = norm_types
        self._dropout_types = discover_dropout_types(model)

        self._dep_graph: DependencyGraph | None = None
        # ``(version, layers that read through a detach)`` of the last search.
        self._layer_reads: tuple[int, dict[str, tuple[str, ...]]] | None = None
        # ``(version and rollbacks, what the layers give)`` of the last example run.
        self._example_tensors: tuple[tuple[int, int], Mapping[Node, Any]] | None = None
        self._built = False
        self.version = 0
        # Edits that were rolled back. A rollback swaps in a copy of the graph
        # and puts ``version`` back, so only the two together name one graph.
        self.rollbacks = 0
        # The generated code a graph patch left stale (see refresh_code).
        self._stale_code = None

        self.fx_graph: torch.fx.GraphModule | None = None
        self.group_builder: FxGroupBuilder | None = None
        self.trace_failures: list[str] = []
        # ``{copy_path: source_path}`` for each per-call copy made by tracing.
        self.call_copies: dict[str, str] = {}

        self.module_to_name: dict[Module, str] = {}
        self.name_to_module: dict[str, Module] = {}
        self.model_modules: set[Module] = set()

    def moved(self, inputs: Any) -> Any:
        """*inputs* that were given for the trace, as the traced model takes them on the device where it is now."""
        return moved_along(inputs, self.traced_home, home(self.fx_graph or self.model, inputs))

    # Dependency-graph building

    @property
    def dep_graph(self) -> DependencyGraph | None:
        """Torch-Pruning dependency graph of the current traced model.

        Built on first access after :meth:`build`, from the FX graph when
        available and the original model otherwise, then reused until the
        next :meth:`build`.  A layer that reads the FX graph's tensor
        through a ``detach`` stays coupled to it
        (:func:`~depth_pruning.graph.detach.attach_layer_reads`).  Such
        layers are looked for once per version: a rollback drops this
        graph, but restores the version and the names.  Both run the model
        on the example, and leave no trace of the run.
        """
        if self._dep_graph is None and self._built:
            fx = self.fx_graph
            if fx is not None:
                if self._layer_reads is None or self._layer_reads[0] != self.version:
                    self._layer_reads = (self.version, find_layer_reads(fx, self.moved(self.example_call)))
                traced, forward = attach_layer_reads(fx, self._layer_reads[1]), self._dep_graph_args["forward_fn"]
                dep_args = {**self._dep_graph_args, "model": fx,
                            "forward_fn": lambda _model, inputs: forward(traced, inputs)}
            else:
                dep_args = self._dep_graph_args
            model, inputs = dep_args["model"], self.moved(dep_args["example_inputs"])
            with example_run(model, inputs) as copied:
                self._dep_graph = trace_dependency_graph(**{**dep_args, "example_inputs": copied})
        return self._dep_graph

    @property
    def customized_pruners(self) -> dict[Any, Any]:
        """Customized pruners the dependency graph is (or will be) built with."""
        return self._dep_graph_args.get("customized_pruners") or {}

    def build(self) -> None:
        """Refresh module introspection caches and invalidate the dependency graph."""
        self._dep_graph = None
        self._built = True
        self.version += 1

        model = self.fx_graph
        # Keep the initial mode independent of when the dependency graph is first read.
        model.eval()
        self.module_to_name = {}
        for name, module in model.named_modules():
            self.module_to_name[module] = name
        self.name_to_module = {v: k for k, v in self.module_to_name.items()}
        self.model_modules = set(model.modules())

    # FX tracing

    def try_build_fx_graph(self) -> None:
        """Attempt to symbolically trace the model and create an ``FxGroupBuilder``.

        When tracing fails (e.g. dynamic control flow in LLMs) ``fx_graph``
        stays ``None`` and the reason joins ``trace_failures``.  Override
        this method in a subclass to plug in an alternative tracing
        strategy.
        """
        try:
            self.fx_graph = self._symbolic_trace()
            self.normalize_traced_graph(self.fx_graph)

            self.model = self.fx_graph

            self.group_builder = self._make_group_builder(self.fx_graph)
        except Exception as exc:
            logger.info("symbolic_trace failed: %s: %s", type(exc).__name__, exc)
            self.trace_failures.append(f"symbolic_trace: {type(exc).__name__}: {exc}")
            self.fx_graph = None
            self.group_builder = None

    def _symbolic_trace(self) -> GraphModule:
        """``torch.fx.symbolic_trace``, which here also keeps every dropout type as a call.

        ``torch.fx`` hands every argument a stand-in, also one that is
        ``None`` in the example call, and ``if mask is None`` then takes the
        other way without a word. The example's output can hide that, for
        instance when the example has no padding to mask. So ``forward`` is
        traced with the ``None`` as well, and both ways must be the same.
        """
        absent = _none_arguments(self.model, self.example_call)
        # A trace leaves its stand-ins in every attribute that forward sets, such as a cache.
        restore = restore_point(self.model, state_devices(self.model, self.example_call))
        try:
            if absent:
                expected = _steps(self._trace_forward(absent), absent)
                restore()
            graph = self._trace_forward()
            if absent and _steps(graph, absent) != expected:
                raise TraceError(
                    f"forward takes another way when {' or '.join(map(repr, absent))} is None, as in the example call; "
                    "a symbolic trace takes the way of an argument that is given")
            traced = GraphModule(self.model, graph, type(self.model).__name__)
            if names(traced, self.traced_home[0]):
                self._follow_devices(traced, restore)
            return traced
        finally:
            restore()

    def _follow_devices(self, traced: GraphModule, restore: Callable[[], None]) -> None:
        """Let the calls of *traced* read their device where ``forward`` asks a tensor of the model for it.

        A symbolic trace writes such a device down. What ``forward`` asks an input or a result stays a question.
        """
        def again(way: Way) -> GraphModule:
            restore()
            with way.taken():
                return GraphModule(self.model, self._trace_forward())

        device = self.traced_home[0]
        if explain(traced, [Way(self.traced_home, another_name(device), None)], again):
            args, kwargs = self.example_call
            follow(traced, DeviceFinder(traced, device, inspect.signature(traced.forward).bind(*args, **kwargs).arguments))
            traced.recompile()

    def _trace_forward(self, concrete_args: dict[str, None] | None = None) -> Graph:
        """The symbolic trace of ``forward``, in which dropout and the blocks of an exported model stay one call each.

        A graph module names the class of its tracer, and a saved one needs
        that class to load. So these rules go on a plain ``Tracer``.
        """
        tracer, whole = Tracer(), (*self._dropout_types, WithBlock)
        is_leaf = tracer.is_leaf_module
        tracer.is_leaf_module = lambda module, name: type(module) in whole or is_leaf(module, name)
        return tracer.trace(self.model, concrete_args)

    def normalize_traced_graph(self, gm: GraphModule) -> None:
        """Prepare a fresh trace before any analysis reads it.

        Writes tensors given by keyword as positional arguments and sums and
        products in method form as operators, turns dropout calls into
        layers, lets later lines read the results of in-place calls, drops
        sizes and parts that nobody reads, gives each call of a stateless
        module its own copy, records the rank of concatenations whose dim
        depends on it, writes channel concatenations as ``dim=1``, and
        notes which operands a sum or product broadcasts.
        Edits never add ``cat`` nodes or reuse modules, so this runs once
        per trace.
        """
        tensors_to_positions(gm)
        merge_methods_to_operators(gm)
        dropout_calls_to_layers(gm)
        statements_to_results(gm)
        drop_unread_results(gm)
        self.call_copies = unshare_stateless_calls(gm)
        prepare_cat_dims(gm, self.example_call)
        note_broadcasts(gm, self.example_call)

    # FX rewiring

    def fx_rewire_and_delete(
        self,
        module_names: list[str],
        *,
        extra_scope_fqns: set[str] | None = None,
    ) -> dict[str, str]:
        """Rewire the FX graph around *module_names*, then rebuild state.

        Parameters
        ----------
        module_names:
            Explicitly pruned submodule FQNs to ``delattr`` after the
            rewrite.
        extra_scope_fqns:
            Optional set of inlined coupled scope FQNs (e.g.
            ``torch.export``-flattened ``Qwen3RMSNorm``) whose nodes
            became orphan during the caller's prior splice or
            dead-branch cleanup.  These are unioned into the
            ``delattr`` pass so the corresponding ``nn.Module``
            instances are removed from the hierarchy.
        """
        traced = self.fx_graph
        with train_modes_kept(traced):
            bypassed = fx_rewire_and_delete(
                traced,
                module_names,
                classifier=self.group_builder.classifier,
                extra_scope_fqns=extra_scope_fqns or (),
            )
            self.model = traced
            self.fx_graph = traced
            self.build()

        self.group_builder = self._make_group_builder(traced)
        return bypassed

    def rewire_copy(self, graph: torch.fx.Graph, module_names: list[str]) -> None:
        """Apply the graph steps of :meth:`fx_rewire_and_delete` to an unowned copy.

        The copy comes from :func:`~depth_pruning.graph.rewrite.delete.copy_graph`;
        the model and its modules are unchanged.
        """
        rewire_graph(graph, module_names, classifier=self.group_builder.classifier,
                     is_impure_node=module_purity(self.fx_graph))

    def patch_graph(self, patch: Callable[[torch.fx.Graph], bool]) -> bool:
        """Apply *patch*, which edits the graph in place and returns whether it changed it.

        A width unit repairs through this the literals that its edit leaves
        stale, such as head counts that ``torch.export`` baked into the
        graph. A patch edits the graph without recompiling it: the rewire
        that follows the edit recompiles anyway, and :meth:`refresh_code`
        recompiles before the edited model runs if nothing else did.
        """
        if not patch(self.fx_graph.graph):
            return False
        self._stale_code = self.fx_graph.code
        return True

    def record_shapes(self, nodes: Iterable[Node]) -> None:
        """Record the output shape of each of *nodes* whose shape the graph does not show.

        Export metadata shows every shape, so this runs for a symbolic trace,
        or for a node added after export. The graph then runs once on the
        example call, in eval mode without gradients, through an FX
        interpreter, so its code is not recompiled. Every tensor shape the
        run produces and the graph lacks is recorded
        (:data:`~depth_pruning.graph.ops.SHAPE_META_KEY`), so a later call
        runs again only for nodes added since. A run that fails records
        nothing, and its shapes stay unknown to the checks that asked.
        """
        if not all(tensor_shape(node) is not None for node in tuple(nodes)):
            self._run_example()

    def example_tensors(self) -> Mapping[Node, Any]:
        """What the inputs, the layers and the tensors of the model give on the example call, without data.

        A recorded shape can be from before a width edit. These are of the
        graph as it is, so the example runs once per graph version, when
        they are first asked for. A run that fails shows the nodes up to there.
        """
        if self._example_tensors is None or self._example_tensors[0] != (self.version, self.rollbacks):
            self._run_example()
        return self._example_tensors[1]

    def _run_example(self) -> None:
        call = self.moved(self.example_call)
        self._example_tensors = (self.version, self.rollbacks), _record_example(self.fx_graph, call)

    def refresh_code(self) -> None:
        """Recompile the model if a graph patch left its code stale.

        A recompile since the patch replaced the code object, so the
        identity check skips the second one that a head prune used to make.
        """
        stale, self._stale_code = self._stale_code, None
        if stale is not None and self.fx_graph.code is stale:
            self.fx_graph.recompile()

    # Internal helpers

    def _make_group_builder(
        self, fx_graph: torch.fx.GraphModule,
    ) -> FxGroupBuilder:
        coupled_types = self._act_types | self._norm_types | self._dropout_types
        boundary_types = TORCH_POOLING | TORCH_RESHAPE
        return FxGroupBuilder(
            fx_graph=fx_graph,
            model=self.model,
            transform_types=self._transform_types,
            coupled_types=coupled_types,
            boundary_types=boundary_types,
            dropout_types=self._dropout_types,
            extra_type_sources=self._extra_type_sources(),
            changes=changes_in_place(fx_graph),
        )

    def _extra_type_sources(self) -> tuple[Module, ...]:
        """Return extra ``nn.Module`` roots for type-dict enrichment.

        Subclasses that expose an additional pre-export view of the
        module hierarchy (e.g. :class:`DynamoGraphBuilder`'s
        ``_original_model``) may return it here so the group builder
        can recover types for FQNs that the traced graph flattened
        into placeholder :class:`torch.nn.Module` instances.
        """
        return ()
