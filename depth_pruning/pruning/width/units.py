# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""Width units: the smallest set of channels that a width edit removes together.

A :class:`WidthUnit` holds the rules for cutting the modules of one
declaration match (a :class:`UnitMatch`). Channels are the default unit
(:class:`ChannelUnit`): Torch-Pruning's dependency graph maps them onto every
coupled tensor. Any other unit comes with a declaration and brings its rules
through the hooks of :class:`WidthUnit`, which behave like channels unless a
unit overrides them.

:func:`plan_cascade_width` plans a cascade's width edit in the unit that
governs it (:func:`~depth_pruning.graph.dependency.governing_unit`), or in
channels when none does. Channels are refused where they cannot be removed
one at a time: when a reshape splits a producer's output channels into
groups, such as attention heads, that no declared unit governs
(:func:`cascade_split`), and when the cascade reaches two declared matches.
Freezing asks :func:`channel_edit_refusal` for every channel edit, whichever
planner made it. It knows the channels that go, and so it also refuses a cut
after which a layer would read other channels than before.
:func:`output_split` finds the reshape that splits one module's output
channels, which a unit can read when the pruner is built.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
from torch_pruning.dependency import Group

from depth_pruning._types import TORCH_MHA, is_conv, is_linear
from depth_pruning.errors import InvalidWidthPlan
from depth_pruning.graph.chain_walk import channel_split_after, first_data_predecessor, reshapes_after
from depth_pruning.graph.channel_check import Cut, misread, places_gone
from depth_pruning.graph.dependency import dependency_group, governing_units, out_channel_axis
from depth_pruning.graph.ops import tells_place
from depth_pruning.pruning.width import selection
from depth_pruning.pruning.width.plans import (
    ChannelSelection,
    TransformWidthPlan,
    TransformWidthPlanType,
    UnitWidthPlan,
)

if TYPE_CHECKING:
    from torch.fx import Node
    from torch.nn import Module

    from depth_pruning.pruner import DepthPruner
    from depth_pruning.pruning.roots.base import RootSpec
    from depth_pruning.pruning.width.edits import ChannelSeed


@dataclass(frozen=True)
class UnitMatch:
    """The modules of one declaration match, which one width unit cuts together.

    ``members`` are the fully qualified names of the matched modules under
    ``parent``, and ``name`` is the declaration's. ``data`` holds what the
    unit read from the graph when the pruner was built, one entry per member;
    a head unit records each member's head width.
    """

    name: str
    parent: str
    members: tuple[str, ...]
    data: tuple = ()


class WidthUnit:
    """Define which channels must be removed together in a declared group.

    By default a unit governs the output channels of its members. Override
    :meth:`governs` to change which dependencies it handles and :meth:`select`
    to constrain the selection.
    """

    name = "unit"
    default_scorer: Any = None
    """The unit scorer a declaration uses when it names none."""

    def check(self, pruner: DepthPruner, match: UnitMatch) -> tuple:
        """Validate a match when the pruner is built and return its ``data``, or raise ``ValueError``."""
        return ()

    def representative(self, pruner: DepthPruner, match: UnitMatch) -> str:
        """The member whose output channels seed the width cascade of the match's group: the first declared member."""
        return match.members[0]

    def governs(self, pruner: DepthPruner, match: UnitMatch, module: str, side: str) -> bool:
        """Whether a cascade that reaches *module*'s *side* (``"in"`` or ``"out"``) channels is planned here."""
        return side == "out" and module in match.members

    def select(self, pruner: DepthPruner, match: UnitMatch, scores: torch.Tensor,
               n: int) -> tuple[int, ...] | None:
        """The positions in *scores* of the *n* channels to remove, or ``None`` to refuse the plan."""
        return tuple(selection.lowest_k(scores, n))

    def layout(self, pruner: DepthPruner, match: UnitMatch) -> tuple:
        """Return the layout that must still match when a saved edit is applied."""
        return ()

    def cascade(self, pruner: DepthPruner, match: UnitMatch, seed: ChannelSeed) -> Group:
        """The Torch-Pruning cascade that removes *seed*'s channels."""
        dg = pruner.dep_graph
        module = pruner.name_to_module[seed.module]
        handler = getattr(dg.get_pruner_of_module(module), f"prune_{seed.direction}_channels")
        return dependency_group(dg, module, handler, list(seed.indices))

    def after_edit(self, pruner: DepthPruner, match: UnitMatch, seed: ChannelSeed) -> None:
        """Update any metadata affected by a cut. Single-channel edits need no extra work."""


class ChannelUnit(WidthUnit):
    """Remove individual channels using Torch-Pruning's dependency graph."""

    name = "channel"

    def governs(self, pruner: DepthPruner, match: UnitMatch, module: str, side: str) -> bool:
        """Return ``False`` so ordinary channel cuts use the default dependency mapping."""
        return False


def match_label(match: UnitMatch) -> str:
    """How a reason names *match*: its declaration name and parent module."""
    return f"{match.name}[{match.parent or 'the model'}]"


def _channel_axis(module: Module) -> int | None:
    """The axis of a producer's output that holds its channels: the last of a Linear's, 1 of a convolution's."""
    if is_linear(module):
        return -1
    if is_conv(module):
        return 1
    return None


def output_split(pruner: DepthPruner, name: str) -> tuple[Node, tuple[int, ...] | None] | None:
    """The first reshape that splits the output channels of the Linear or convolution *name*, with its sizes.

    A reshape splits the channels when it lays them out over two or more
    axes larger than 1 (:func:`~depth_pruning.graph.chain_walk.channel_split_after`):
    a view of a projection's output as heads × head width does. A symbolic
    trace records the shapes it reads on the example call the first time
    (:meth:`~depth_pruning.graph.graph_builder.GraphBuilder.record_shapes`).
    The sizes are ``None`` when the graph does not show the reshape's
    shapes. ``None`` when no reshape splits the module's output channels,
    or *name* is not a Linear or a convolution.
    """
    module = pruner.name_to_module.get(name)
    axis = None if module is None else _channel_axis(module)
    if axis is None:
        return None
    gm = pruner._fx_graph
    for call in pruner.group_builder.call_sites(name):
        reshapes = reshapes_after(gm, call)
        if not reshapes:
            continue
        pruner._graph_builder.record_shapes([*reshapes, *map(first_data_predecessor, reshapes)])
        split = channel_split_after(gm, call, axis)
        if split is not None:
            return split
    return None


def cascade_split(pruner: DepthPruner, cascade: Group) -> tuple[str, tuple[int, ...] | None] | None:
    """The first producer whose output channels *cascade* cuts and a reshape splits, with the split's sizes.

    A producer is a Linear or a convolution (:func:`output_split`). The
    check reads graph operations and shapes, never module names. The sizes
    are ``None`` when the graph does not show the reshape's shapes. ``None``
    when no reshape splits a producer's channels.
    """
    dg = pruner.dep_graph
    seen: set[str] = set()
    for dep, _ in cascade:
        name = pruner.module_to_name.get(dep.target.module)
        if name is None or name in seen or not dg.is_out_channel_pruning_fn(dep.handler):
            continue
        seen.add(name)
        split = output_split(pruner, name)
        if split is not None:
            return name, split[1]
    return None


def _split_reason(producer: str, sizes: tuple[int, ...] | None) -> str:
    if sizes is None:
        return (f"its cascade reaches {producer}, whose output channels a view may split: "
                "the graph does not show its shapes")
    return f"its cascade reaches {producer}, whose output channels a view splits into {' × '.join(map(str, sizes))}"


def _cuts(pruner: DepthPruner, cascade: Group) -> dict[Node, Cut]:
    """What each call of a layer and each parameter loses when the channels of *cascade* go."""
    dg, calls = pruner.dep_graph, pruner.group_builder.call_sites
    places: dict[Any, tuple[set[int], set[int]]] = {}
    for dep, positions in cascade:
        made, read = places.setdefault(dep.target.module, (set(), set()))
        (made if dg.is_out_channel_pruning_fn(dep.handler) else read).update(map(int, positions))
    cuts: dict[Node, Cut] = {}
    for target, (made, read) in places.items():
        rules, axis = dg.get_pruner_of_module(target), None
        width = dg.get_out_channels(target)
        if width is None:
            continue  # An activation has no width of its own.
        if isinstance(target, torch.nn.Parameter):
            name = dg._param_to_name[target]
            nodes = [node for node in pruner._fx_graph.graph.find_nodes(op="get_attr", target=name)
                     if not tells_place(node)]
            axis = dg.module2node[target].pruning_dim % target.dim() - target.dim()
        elif target in pruner.module_to_name:
            name = pruner.module_to_name[target]
            nodes = calls(name)
            if not nodes:  # A part of a layer that PyTorch calls as a whole, such as a transformer block.
                while name and not nodes:
                    name = name.rpartition(".")[0]
                    nodes = calls(name)
                made = read = made.union(read, *(cuts[node].made for node in nodes if node in cuts))
            elif rules.prune_in_channels == rules.prune_out_channels:
                read = made  # A norm or a depthwise convolution leaves each channel in its place.
            else:
                axis = out_channel_axis(target)
        else:
            continue  # Synthetic routing operations have no model storage.
        cut = Cut(axis, width, tuple(sorted(made)), tuple(sorted(read)))
        cuts.update(dict.fromkeys(nodes, cut))
    return cuts


def _uneven_groups(pruner: DepthPruner, cascade: Group) -> str | None:
    """Why a convolution in groups, or attention with heads, cannot lose the channels of *cascade*, or ``None``.

    Channels stay in their group only while every group is as long as the
    next. Torch-Pruning also keeps the input channels of a convolution's
    first group in all of them, so these have to be the same ones in each.
    It cannot cut a transposed convolution in groups at all. A depthwise
    convolution has no such rule.
    """
    dg = pruner.dep_graph
    for dep, positions in cascade:
        layer, rules = dep.target.module, dg.get_pruner_of_module(dep.target.module)
        name = pruner.module_to_name.get(layer)
        if TORCH_MHA is not None and isinstance(layer, TORCH_MHA):
            groups, width, parts, alike = layer.num_heads, layer.embed_dim, "heads", False
        elif is_conv(layer) and layer.groups > 1 and rules.prune_in_channels != rules.prune_out_channels:
            if layer.transposed:
                return f"Torch-Pruning cannot cut {name}, a transposed convolution in groups"
            alike = not dg.is_out_channel_pruning_fn(dep.handler)
            groups, width, parts = layer.groups, layer.in_channels if alike else layer.out_channels, "groups"
        else:
            continue
        gone = places_gone(positions, width).view(groups, -1)
        if (gone != gone[0]).any() if alike else (gone.sum(1) != gone[0].sum()).any():
            return (f"the {groups} {parts} of {name} would not lose the same "
                    f"{'channels' if alike else 'number of channels'}")
    return None


def channel_edit_refusal(pruner: DepthPruner, cascade: Group) -> str | None:
    """Why the channels of *cascade* cannot be removed one at a time, or ``None`` when they can.

    They cannot when the cascade reaches channels that a declared width unit
    governs, or the output channels of a producer that a reshape splits into
    groups (:func:`cascade_split`). Nor can they when channels would change
    from one group of a convolution to another, or when a layer would read
    other channels than before, or lose the weights of others than those
    that go (:func:`~depth_pruning.graph.channel_check.misread`). Last, the
    cascade can come back to its first layer with more channels than it
    started from, as it does where two halves of a tensor are added.
    """
    governed = governing_units(pruner, cascade)
    if governed:
        match, unit, member = governed[0]
        return f"its cascade reaches {member}, whose channels the {unit.name} unit of {match_label(match)} cuts"
    split = cascade_split(pruner, cascade)
    if split is not None:
        return _split_reason(*split)
    reason = _uneven_groups(pruner, cascade) or misread(
        pruner._fx_graph, pruner.name_to_module, _cuts(pruner, cascade), pruner._graph_builder.example_tensors)
    if reason is None and set(cascade[0].idxs) != set(cascade[0].root_idxs):
        return "others would have to go with them"
    return reason


def plan_cascade_width(
    pruner: DepthPruner,
    cascade_root: Module,
    full_group: Group | None,
    high: int,
    n_to_prune: int,
    scorer: Any,
    *,
    root_spec: RootSpec | None = None,
    side: str | None = None,
) -> TransformWidthPlan | UnitWidthPlan | None:
    """Plan the removal of *n_to_prune* of the *high* channels of a cascade.

    The unit that governs *full_group*, the cascade seeded at
    *cascade_root*, selects the channels to remove, and the plan names its
    match; without one, the lowest-scoring channels go. The pruner's width
    scorer, or *scorer* when it has none, scores every channel. ``None``
    when the scores are missing or the unit refuses.

    A planner that passes *root_spec*, the root whose removal makes the
    selection, and its wider *side* offers the scorer the choice of the
    kept set (:class:`~depth_pruning.pruning.width.selection.ChannelChoice`)
    when no declared unit governs the cascade.

    Raises ``InvalidWidthPlan`` before scoring when the cascade reaches the
    members of two declared matches, or, with no declared unit, when a
    reshape splits the channels it cuts into groups (:func:`cascade_split`).
    The message names the root and says what to declare or exclude.
    """
    if n_to_prune <= 0 or full_group is None:
        return None
    root = pruner.module_to_name.get(cascade_root, "the root")
    governed = governing_units(pruner, full_group)
    if len(governed) > 1:
        first, second = governed[0][0], governed[1][0]
        raise InvalidWidthPlan(
            f"{root}: its channels cannot be removed in one width unit. Its cascade reaches the members "
            f"of {match_label(first)} and of {match_label(second)}, which are cut separately. "
            f"Exclude {root}.")
    if not governed:
        split = cascade_split(pruner, full_group)
        if split is not None:
            reason = _split_reason(*split)
            raise InvalidWidthPlan(
                f"{root}: its channels cannot be removed one at a time. {reason[0].upper()}{reason[1:]}. "
                f"Declare these modules in a custom root with a width unit that removes whole groups, "
                f"or exclude {root}.")
    imp_fn = selection.importance_fn(pruner, scorer)
    scores = selection.selection_scores(imp_fn, full_group, high)
    if scores is None:
        return None
    if not governed:
        removed = None
        if root_spec is not None:
            removed = selection.chosen_removed(
                imp_fn, selection.ChannelChoice(root_spec, full_group, side, high, n_to_prune))
        if removed is None:
            removed = selection.lowest_k(scores, n_to_prune)
        return TransformWidthPlan(
            plan_type=TransformWidthPlanType.DIRECT,
            full_group=full_group,
            high=high,
            n_to_prune=n_to_prune,
            root_indices=torch.tensor(removed, dtype=torch.long),
            selection=ChannelSelection(scores, imp_fn),
        )
    match, unit, _ = governed[0]
    indices = unit.select(pruner, match, scores, n_to_prune)
    if indices is None:
        return None
    return UnitWidthPlan(
        full_group=full_group,
        high=high,
        n_to_prune=n_to_prune,
        root_indices=torch.tensor(indices, dtype=torch.long),
        match=match,
        cascade_root=cascade_root,
        selection=ChannelSelection(scores, imp_fn),
    )
