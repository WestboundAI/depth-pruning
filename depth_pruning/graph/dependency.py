# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""The boundary to Torch-Pruning's dependency graph.

Channel cascades, channel counts and the pruning direction of a module
all come from Torch-Pruning; this module is where the library asks for
them.
"""

from __future__ import annotations

import copy
import warnings
from collections import defaultdict
from collections.abc import Callable
from enum import Enum
from functools import partial
from itertools import accumulate
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import torch
from torch.nn import Module
from torch_pruning import _helpers, ops
from torch_pruning.dependency import Dependency, DependencyGraph, Node
from torch_pruning.pruner import function
from torch_pruning.pruner import importance as tp_importance
from torch_pruning.pruner.importance import GroupMagnitudeImportance, GroupTaylorImportance

from depth_pruning._types import is_conv
from depth_pruning.errors import InvalidWidthPlan

if TYPE_CHECKING:
    from torch_pruning.dependency import Group

    from depth_pruning.pruner import DepthPruner
    from depth_pruning.pruning.width.units import UnitMatch, WidthUnit


def _axis(call: Any) -> int:
    """The axis of a split or a concat, as the call names it. Autograd records -1 as 2 ** 64 - 1."""
    return (call._saved_dim + 2 ** 63) % 2 ** 64 - 2 ** 63


def _part_sizes(split: Any) -> list[int]:
    """The size of each part of a split, as autograd recorded the call."""
    if hasattr(split, "_saved_split_sizes"):
        return list(split._saved_split_sizes)
    whole = split._saved_self_sym_sizes[_axis(split)]
    return [min(split._saved_split_size, whole - start) for start in range(0, whole, split._saved_split_size)]


class _PartMapping:
    """Counts the channels *start* to *end* of a split from the start of the part that holds them, or *back*."""

    def __init__(self, start: int, end: int, back: bool):
        self.shift = start if back else -start
        self.held = range(end - start) if back else range(start, end)

    def __call__(self, idxs: list) -> list:
        return [_helpers._HybridIndex(idx=i.idx + self.shift, root_idx=i.root_idx) for i in idxs if i.idx in self.held]


class _NumberedParts(DependencyGraph):
    """Torch-Pruning's graph, in which each part of a split has its own channels.

    Torch-Pruning takes the first reader of a split for its first part, the
    second one for its second part, and so on, in the order in which it
    meets them on its way back from the outputs. Behind a concat that order
    is reversed, and a part with two readers counts as two. Here a node of
    its own stands for each part, between the split and what reads it.

    Torch-Pruning also takes the second axis for the one of the channels, and
    so misses those of a sequence or of images that have them last. Here the
    layers in front of a split or a concat tell which axis it is.

    Torch-Pruning also goes on from a channel that a layer does not have,
    which can take minutes or never end. Here the search stops there.
    """

    def build_dependency(self, *args: Any, **kwargs: Any) -> DependencyGraph:
        super().build_dependency(*args, **kwargs)
        self._into_layers = [(dep, partial(self.within, dep)) for node in self.module2node.values()
                             for dep in node.dependencies if _mixes_channels(dep.target.module)]
        return self

    def get_pruning_group(self, module: Module, pruning_fn: Any, idxs: list[int]) -> Group:
        """The cascade from *module*, whose search asks :meth:`within` at each step into a layer."""
        for dep, within in self._into_layers:
            dep.index_mapping.append(within)
        try:
            return super().get_pruning_group(module, pruning_fn, idxs)
        finally:
            for dep, _ in self._into_layers:
                dep.index_mapping.pop()

    def within(self, dep: Dependency, idxs: list) -> list:
        """*idxs*, or :class:`InvalidWidthPlan` if the layer that *dep* prunes has fewer channels."""
        # The graph knows on which axis a parameter has its channels. The rules
        # that parameters share only know the axis of the one asked for last.
        channels = self.get_out_channels if self.is_out_channel_pruning_fn(dep.handler) else self.get_in_channels
        width, largest = channels(dep.target), max(_helpers.to_plain_idxs(idxs), default=-1)
        if width is not None and largest >= width:
            name = dep.target.name or type(dep.target.module).__name__
            raise InvalidWidthPlan(
                f"The channel cascade reaches index {largest} of {name}, which has "
                f"{width} channels: the dependency graph does not map channels one "
                "to one on the way there."
            )
        return idxs

    def _trace_computational_graph(self, module2node, grad_fn_root, gradfn2module, reused, visited) -> None:
        super()._trace_computational_graph(module2node, grad_fn_root, gradfn2module, reused, visited)
        self._functions = gradfn2module, visited

    def _trace(self, *args: Any, **kwargs: Any) -> dict[Any, Node]:
        module2node = super()._trace(*args, **kwargs)
        module_of, visited = self._functions
        del self._functions
        splits = {node.grad_fn: node for node in module2node.values() if node.type == ops.OPTYPE.SPLIT}
        numbers = defaultdict(list)  # Which parts a reader takes, in the order of its inputs.
        for function in visited if splits else ():
            for source, number in getattr(function, "next_functions", ()):
                if source in splits:
                    numbers[splits[source], module2node[module_of[function]]].append(number)
        for split in splits.values():
            parts = []
            for _ in _part_sizes(split.grad_fn):
                part = Node(ops._ElementWiseOp(self._op_id, "part of a split"), split.grad_fn)
                self._op_id += 1
                part.add_input(split)
                module2node[part.module] = part
                parts.append(part)
            for reader in split.outputs:
                read = iter(numbers[split, reader])
                for place, source in enumerate(reader.inputs):
                    if source is split:
                        reader.inputs[place] = part = parts[next(read)]
                        part.add_output(reader)
            split.outputs = parts
        return module2node

    def _init_shape_information(self) -> None:
        nodes = [node for node in self.module2node.values() if node.type in (ops.OPTYPE.SPLIT, ops.OPTYPE.CONCAT)]
        for node in sorted(nodes, key=lambda node: node.grad_fn._sequence_nr()):  # Each needs those in front of it.
            along_channels = self._is_along_channels(node)
            if node.type == ops.OPTYPE.CONCAT:
                node.grad_fn = SimpleNamespace(_saved_dim=int(along_channels))  # Torch-Pruning follows only axis 1.
            elif along_channels:
                node.module.split_sizes = _part_sizes(node.grad_fn)
                node.module.offsets = [0, *accumulate(node.module.split_sizes)]

    def _is_along_channels(self, node: Node) -> bool:
        """Whether a split divides the channels, or a concat puts some behind others.

        The channels are where the next layer in front has them. If they have
        moved since, only another axis is as long as the layers in front say.
        One that is shorter holds a part of them, such as those of a head.
        """
        call = node.grad_fn
        shape = call._saved_self_sym_sizes if node.type == ops.OPTYPE.SPLIT else call._input_metadata[0].shape
        axis = _axis(call) % len(shape)
        front = self._axis_in_front(node) % len(shape)
        widths = [self.infer_channels_between(source, node) or 0 for source in node.inputs]
        fitting = [place for place, size in enumerate(shape)
                   if {size} == ({sum(widths)} if place == axis else set(widths))]
        if fitting and front not in fitting:
            return axis in fitting
        return axis == front and shape[axis] >= sum(widths)

    def _axis_in_front(self, node: Node) -> int:
        """Where the next layer in front of *node* has its channels, counted from the last axis."""
        front = [*node.inputs]
        for source in front:
            if isinstance(source.module, Module) and _mixes_channels(source.module):
                return out_channel_axis(source.module)
            front += [other for other in source.inputs if other not in front]
        return -1

    def _infer_out_channels_recursively(self, node: Node, recursive_depth: list) -> int | None:
        if node.type == ops.OPTYPE.CONCAT and node.grad_fn._saved_dim == 0:
            node = node.inputs[0]  # Along another axis, each input has all the channels.
        return super()._infer_out_channels_recursively(node, recursive_depth)

    def _update_split_index_mapping(self, split: Node) -> None:
        if split.module.offsets is None or not split.enable_index_mapping:
            return
        for part, start, end in zip(split.outputs, split.module.offsets, split.module.offsets[1:]):
            for node, other in ((split, part), (part, split)):
                for dep in node.dependencies:
                    if dep.target is other:
                        dep.index_mapping[0] = _PartMapping(start, end, back=other is split)


def trace_dependency_graph(**dep_args: Any) -> DependencyGraph:
    """Build Torch-Pruning's dependency graph from one forward pass.

    Torch-Pruning follows the autograd graph of that pass and keeps it for
    as long as the dependency graph lives.  It reads the graph's links and
    sizes and never runs it backward, so the tensors that each backward
    node would save are dropped as they are saved.

    Frozen parameters take part like all others, because freezing a layer
    does not change what it is coupled to.  Without them, autograd would
    record nothing of the layers ahead of the first trainable one.
    """
    keep_nothing = torch.autograd.graph.saved_tensors_hooks(lambda tensor: None, lambda nothing: nothing)
    frozen = [parameter for parameter in dep_args["model"].parameters()
              if not parameter.requires_grad and parameter.is_floating_point()]
    try:
        for parameter in frozen:
            parameter.requires_grad_(True)
        with keep_nothing:
            return _NumberedParts().build_dependency(
                **dep_args, ignored_params=dep_args.get("ignored_params", []),
            )
    finally:
        for parameter in frozen:
            parameter.requires_grad_(False)


_ROUTING_OPS = frozenset({ops.OPTYPE.CONCAT, ops.OPTYPE.SPLIT, ops.OPTYPE.SLICE, ops.OPTYPE.UNBIND})


def routing_restore_point(dep_graph: DependencyGraph | None) -> Callable[[], None]:
    """Save the channel routing of *dep_graph*, and return the call that puts it back.

    The node that Torch-Pruning adds for a concat, a split or a slice keeps
    the channel counts of what it routes.  A prune lowers them in place,
    and the next group query renews the index mappings of the edges from
    them.  A width plan that a calibration keeps reads the mappings of the
    graph it was planned on, so an edit that is rolled back must leave
    both as they were.
    """
    if dep_graph is None:
        return lambda: None
    nodes = list(dep_graph.module2node.values())
    counts = [(vars(node.module), {name: list(value) if isinstance(value, list) else value
                                   for name, value in vars(node.module).items()})
              for node in nodes if node.type in _ROUTING_OPS]
    mappings = [(dep.index_mapping, list(dep.index_mapping)) for node in nodes for dep in node.dependencies]

    def restore() -> None:
        for attributes, saved in counts:
            attributes.update(saved)
        for mapping, saved in mappings:
            mapping[:] = saved

    return restore


def _mixes_channels(target: Module | torch.Tensor) -> bool:
    """Whether *target* holds a weight matrix or kernel, not only vectors."""
    params = [target] if isinstance(target, torch.Tensor) else target.parameters()
    return any(p.dim() > 1 for p in params)


def dependency_group(
    dep_graph: DependencyGraph,
    module: Module,
    pruning_fn: Any,
    idxs: list[int],
) -> Group:
    """``dep_graph.get_pruning_group`` that refuses out-of-range channel indices.

    Torch-Pruning maps any module it does not know one to one, so a
    cascade through a module that changes the channel count (``nn.GLU``
    halves it), or through a concat along a non-channel axis, can carry
    an index past the width of a later module.  Each step to a module that
    mixes channels (a weight matrix or kernel) is checked against its
    channel count in its direction, and the group is refused with
    :class:`InvalidWidthPlan` before anything indexes a weight with it.

    Modules whose parameters are all vectors (norms, per-channel scales)
    are not checked on the way.  After a reshape into groups of channels
    one of them can serve every group, so Torch-Pruning reaches it with
    indices past its width.  Their pruners keep the channels below their
    width, and the width unit that plans such an edit filters them.
    """
    group = dep_graph.get_pruning_group(module, pruning_fn, idxs)
    dep_graph.within(*group[0])  # Where the search started.
    return group


def get_out_channels(
    dep_graph: DependencyGraph | None,
    mod: Module,
) -> int | None:
    """Return the output channel count for *mod*, or ``None``.

    Delegates to the Torch-Pruning dep graph's pruner for *mod*, which
    handles all registered module types (Conv, Linear, custom pruners
    like RMSNormPruner).  Falls back to attribute inspection for modules
    not in the dep graph.
    """
    if dep_graph is not None:
        try:
            pruner_fn = dep_graph.get_pruner_of_module(mod)
            return pruner_fn.get_out_channels(mod)
        except (KeyError, AttributeError):
            pass
    for attr in ("out_channels", "out_features"):
        val = getattr(mod, attr, None)
        if val is not None:
            return val
    return None


def out_channel_axis(mod: Module) -> int:
    """The axis of a layer's output that holds its channels, counted from the last one."""
    return -1 - len(mod.kernel_size) if is_conv(mod) else -1


def _governed_rows(pruner: DepthPruner, cascade: Group):
    """Yield ``(match, unit, member name)`` for each row of *cascade* on a side that a declared unit governs."""
    for dep, _ in cascade:
        name = pruner.module_to_name.get(dep.target.module)
        entry = pruner.member_unit(name) if name is not None else None
        if entry is None:
            continue
        match, unit = entry
        side = "out" if pruner.dep_graph.is_out_channel_pruning_fn(dep.handler) else "in"
        if unit.governs(pruner, match, name, side):
            yield match, unit, name


def governing_unit(pruner: DepthPruner, cascade: Group) -> tuple[UnitMatch, WidthUnit] | None:
    """The declared width unit, with its match, whose governed channels *cascade* reaches.

    Each module of the cascade is looked up among the pruner's declared
    matches (``pruner.member_unit``), and its unit says whether it governs
    the side, input or output channels, that the cascade cuts. ``None``
    when no declared unit governs the cascade, which then plans in
    channels. A cascade may reach several matches; this is the first, and
    :func:`governing_units` lists them all.
    """
    row = next(_governed_rows(pruner, cascade), None)
    return None if row is None else row[:2]


def governing_units(pruner: DepthPruner, cascade: Group) -> list[tuple[UnitMatch, WidthUnit, str]]:
    """Each declared match whose governed channels *cascade* reaches, with its unit and the first member reached.

    One entry per match, in the order the cascade reaches them.
    """
    found: dict[UnitMatch, tuple[UnitMatch, WidthUnit, str]] = {}
    for match, unit, name in _governed_rows(pruner, cascade):
        found.setdefault(match, (match, unit, name))
    return list(found.values())


def lacks_gradients(scorer, group) -> bool:
    """Check whether any weight needed by the Taylor scorer has no gradient."""
    if not isinstance(scorer, GroupTaylorImportance):
        return False
    for dep, indices in group:
        layer = dep.target.module
        if not indices or not isinstance(layer, tuple(scorer.target_types)):
            continue
        weight = getattr(layer, "weight", None)
        if weight is not None and weight.grad is None:
            return True
        bias = getattr(layer, "bias", None)
        if scorer.bias and bias is not None and bias.grad is None and (
            getattr(dep.handler, "__name__", "") != "prune_in_channels"
        ):
            return True
    return False


_DEPTHWISE_CUTS = (function.prune_depthwise_conv_out_channels, function.prune_depthwise_conv_in_channels)

_OTHER_RULES = tuple(
    scorer for scorer in vars(tp_importance).values()
    if isinstance(scorer, type) and issubclass(scorer, GroupMagnitudeImportance)
    and scorer is not GroupMagnitudeImportance and "__call__" in vars(scorer)
)
"""The subclasses of Torch-Pruning's magnitude scorer that do not score by magnitude, such as Taylor."""


def _with_depthwise_kernels(group):
    """*group*, with the cut of each depthwise convolution described as the cut of a plain one.

    A cut of a depthwise convolution deletes the kernel of each channel it
    removes. Torch-Pruning's magnitude rule has no case for that cut, so
    the kernels would be missing from the score. Its case for the outputs
    of a plain convolution reads the same slices of the weight, and its
    case for the inputs does so for a transposed convolution.
    """
    if not any(dep.handler in _DEPTHWISE_CUTS for dep, _ in group):
        return group
    items = []
    for item in group:
        dep = item.dep
        if dep.handler in _DEPTHWISE_CUTS:
            plain = (function.prune_conv_in_channels if dep.target.module.transposed
                     else function.prune_conv_out_channels)
            described = item._replace(dep=Dependency(dep.trigger, plain, dep.source, dep.target))
            described.root_idxs = item.root_idxs
            item = described
        items.append(item)
    return items


def channel_scores(scorer, group):
    """Return unavailable for missing Taylor evidence and preserve scorer errors."""
    if lacks_gradients(scorer, group):
        return None
    if isinstance(scorer, GroupMagnitudeImportance) and not isinstance(scorer, _OTHER_RULES):
        group = _with_depthwise_kernels(group)
    return scorer(group)


def summing_scorer(scorer: Any, *, keep_normalizer: bool = False, warn_as: str | None = None) -> Any:
    """*scorer*, or a shallow copy of it that reduces dependency groups by sum.

    Depth scores add channel scores over a whole cascade, so a
    Torch-Pruning scorer must use ``group_reduction="sum"`` and, unless
    *keep_normalizer*, ``normalizer=None``. A scorer that already does
    comes back unchanged, and so does one without these attributes
    (custom scorers, ``RandomImportance``). Otherwise the settings change
    on a shallow copy, so the caller's instance stays as it was and a
    wrapped scorer keeps its class. With *warn_as*, a warning that names
    that caller reports the copy, or a scorer it could not check.
    """
    has_reduction = hasattr(scorer, "group_reduction")
    has_normalizer = hasattr(scorer, "normalizer") and not keep_normalizer
    reduction = getattr(scorer, "group_reduction", None)
    normalizer = getattr(scorer, "normalizer", None)
    if reduction == "sum" and (keep_normalizer or normalizer is None):
        return scorer
    if not has_reduction and not has_normalizer:
        if warn_as:
            warnings.warn(
                f"{warn_as}: scorer of type {type(scorer).__name__} has no "
                "`group_reduction`/`normalizer` attributes; cannot ensure sum "
                "reduction for inter-group ranking.  Aggregate scores may be biased.",
                stacklevel=2,
            )
        return scorer
    out = copy.copy(scorer)
    if has_reduction:
        out.group_reduction = "sum"
    if has_normalizer:
        out.normalizer = None
    if warn_as:
        change = f"group_reduction={reduction!r} -> 'sum'"
        if not keep_normalizer:
            change += f" and normalizer={normalizer!r} -> None"
        warnings.warn(
            f"{warn_as}: coercing scorer {change} on a shallow copy for faithful "
            "inter-group ranking.  The supplied scorer instance is unchanged.",
            stacklevel=2,
        )
    return out


def partition_items(
    group: Group,
    root_module: Module,
    op_subtree_names: list[str],
    module_to_name: dict[Module, str],
) -> list:
    """Pure filter: keep cascade items whose target is the root or
    whose module name is in ``op_subtree_names``.

    Membership-based predicate, **not** module-type-based: a
    Conv/Linear that itself lives in ``op_subtree_names`` (fused
    MLP, coupled depthwise) lands in this set so its at-indices
    contribution is subtracted exactly once between
    ``imp(W) / imp(W cap D)`` and ``imp(D)``.  A type-based rule
    (e.g. ``isinstance(target_mod, transform_types) -> deps``)
    only coincides with the semantic predicate when no Conv/Linear
    ever appears in ``op_subtree_names``; as soon as one does, the
    type rule wrongly puts it in the dep set and the
    inclusion-exclusion subtraction misses its at-indices mass.

    Returns a Python list of ``GroupItem``s with ``root_idxs``
    preserved so the result is directly consumable by TP's scorer
    (``Group.__getitem__`` returns a list for slice accesses;
    iteration plus ``append`` retains the same structure).

    At most one item per ``dep.target.module`` (first wins).  The
    forward cascade can list the same root or op-subtree module more
    than once; without this guard ``imp(D)`` would double-count.
    """
    op_subtree_set = set(op_subtree_names)
    out: list = []
    seen_modules: set[Module] = set()
    for item in group:
        target_mod = item.dep.target.module
        if target_mod in seen_modules:
            continue
        if target_mod is root_module:
            out.append(item)
            seen_modules.add(target_mod)
            continue
        name = module_to_name.get(target_mod)
        if name is not None and name in op_subtree_set:
            out.append(item)
            seen_modules.add(target_mod)
    return out


class DependencyDirection(Enum):
    """Where a layer's channels are followed in the dependency graph: after its output or before its input."""
    FORWARD = 'forward'
    BACKWARD = 'backward'
    NOT_APPLICABLE = 'not_needed'


class DepGraphHelper:
    """The widths of one layer, and which side a removal narrows so that input and output match.

    :attr:`direction` is backward when the input is the wider side, forward
    when the output is, and not applicable for equal widths. :attr:`fn` is
    Torch-Pruning's function that cuts that side.
    """

    def __init__(self, pruner: DepthPruner, module: Module):
        tp_module_pruner = pruner.dep_graph.get_pruner_of_module(module)
        self.in_channels = tp_module_pruner.get_in_channels(module)
        self.out_channels = tp_module_pruner.get_out_channels(module)

        if self.in_channels > self.out_channels:
            self.direction = DependencyDirection.BACKWARD
            self.fn = tp_module_pruner.prune_in_channels
        elif self.in_channels < self.out_channels:
            self.direction = DependencyDirection.FORWARD
            self.fn = tp_module_pruner.prune_out_channels
        else:
            self.direction = DependencyDirection.NOT_APPLICABLE
            self.fn = tp_module_pruner.prune_out_channels
