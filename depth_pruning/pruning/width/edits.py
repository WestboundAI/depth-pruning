# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""Width edits: the channels a prune removes, frozen, checked and applied.

A :class:`WidthEdit` pairs a :class:`ChannelSeed`, the channels removed at
one module, with the :class:`ChannelAction` of every tensor its
Torch-Pruning cascade edits. A seed planned in a declared width unit
carries a :class:`UnitSeed`, and that unit builds, checks and repairs its
cascade. Each root kind yields its own seeds (``RootSpec.width_seeds``);
:func:`full_branch_seeds` gives those of a full-branch removal.
:func:`freeze_width_edits` resolves the seeds when a decision is captured,
:func:`check_width_edits` resolves them again before pruning and refuses
any mapping that moved, and :func:`apply_width_edits` applies them.
"""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING

import torch
from torch import nn

from depth_pruning.errors import InvalidWidthPlan, StalePruningDecision
from depth_pruning.graph.dependency import dependency_group
from depth_pruning.graph.ops import CAT_TARGETS, cat_dim, tensor_rank
from depth_pruning.graph.rewrite.branches import needs_merge_width, needs_split_width
from depth_pruning.pruning.regime import PruneRegime
from depth_pruning.pruning.width.alignment import addition_width_plan_is_current
from depth_pruning.pruning.width.plans import UnitWidthPlan, WidthAlignmentPlan
from depth_pruning.pruning.width.units import channel_edit_refusal

if TYPE_CHECKING:
    from depth_pruning.pruning.width.units import UnitMatch


@dataclass(frozen=True)
class UnitSeed:
    """The declared match whose width unit cuts a seed's channels, and the layout the edit assumes."""

    match: UnitMatch
    layout: tuple


@dataclass(frozen=True)
class ChannelSeed:
    """Initial channel cut from which the dependency graph derives the other edits.

    With ``terminal_input``, only this one layer's input is cut.
    """
    module: str
    direction: str
    indices: tuple[int, ...]
    # Set when a declared width unit cuts these channels; it checks its layout first.
    unit: UnitSeed | None = None
    terminal_input: bool = False

    def cascade(self, pruner):
        """Build the dependency group for this cut using the declared width unit when present."""
        if self.unit is not None:
            unit = pruner.width_unit(self.unit.match)
            if unit is None:
                raise InvalidWidthPlan(f"No declared width unit cuts {self.module}")
            return unit.cascade(pruner, self.unit.match, self)
        dg = pruner.dep_graph
        module = pruner.name_to_module[self.module]
        handler = getattr(dg.get_pruner_of_module(module), f"prune_{self.direction}_channels")
        return dependency_group(dg, module, handler, list(self.indices))


@dataclass(frozen=True)
class ChannelAction:
    """Local channel indices in the named resource's pre-edit coordinate system."""
    module: str
    direction: str
    width: int | None
    indices: tuple[int, ...]

    def after(self, previous):
        """Shift indices past earlier removals and reject overlapping cuts."""
        if not previous:
            return self
        if not previous.isdisjoint(self.indices):
            raise InvalidWidthPlan(f"Overlapping width edits on {self.module}")
        removed = sorted(previous)
        return replace(self, width=None if self.width is None else self.width - len(removed),
                       indices=tuple(i - bisect_left(removed, i) for i in self.indices))


@dataclass(frozen=True)
class WidthEdit:
    """A channel cut and the concrete edits it requires across the model."""
    seed: ChannelSeed
    actions: tuple[ChannelAction, ...]


def _material_actions(rs, cascade, *, allow_empty):
    p = rs.pruner
    dg = p.dep_graph
    actions = []
    for dep, indices in cascade:
        mod = dep.target.module
        name = p.module_to_name.get(mod)
        if name is None and isinstance(mod, nn.Parameter):
            name = dg._param_to_name[mod]
        if name is None or not indices:
            continue  # Synthetic routing operations have no model storage.
        out = dg.is_out_channel_pruning_fn(dep.handler)
        width = dg.get_out_channels(mod) if out else dg.get_in_channels(mod)
        positions = tuple(sorted(set(map(int, indices))))
        if positions[0] < 0 or (width is not None and (
                positions[-1] >= width or (len(positions) == width and name not in allow_empty))):
            raise InvalidWidthPlan(f"Invalid channel mapping for {name} with width {width}")
        actions.append(ChannelAction(name, "out" if out else "in", width, positions))
    return tuple(sorted(actions, key=lambda a: (a.module, a.direction)))


def _linear_concat_inputs(rs, name):
    """Prove the removed column interval for a last-axis concat feeding dense layers.

    TP treats a concat outside axis 1 as an elementwise dependency. A Linear
    consumes the last axis on both NC and BSC inputs. Only use a local slice
    when all producers, widths and retained consumers are visible in FX.
    The last axis may be spelled ``-1`` or, on a tensor of known rank above
    2, by its positive index; on a 2-D tensor it is axis 1, which TP maps.
    """
    p = rs.pruner
    last = p.group_builder.get_node(rs.op_subtree_names[-1] if rs.op_subtree_names else name)
    if last is None or len(last.users) != 1:
        return None
    cat = next(iter(last.users))
    if cat.target not in CAT_TARGETS:
        return None
    dim = cat_dim(cat)
    rank = tensor_rank(cat)
    if type(dim) is int and rank is not None and rank > 2 and dim == rank - 1:
        dim = -1
    if dim != -1:
        return None
    arms = cat.args[0] if cat.args else cat.kwargs.get("tensors", ())
    removed = []
    width = 0
    for arm in arms:
        layer = p.name_to_module.get(arm.target) if arm.op == "call_module" else None
        if type(layer) is not nn.Linear:
            raise InvalidWidthPlan("Cannot prove all last-axis concat widths")
        if arm is last:
            removed.extend(range(width, width + layer.out_features))
        width += layer.out_features
    seeds = []
    for user in cat.users:
        layer = p.name_to_module.get(user.target)
        if (user.op != "call_module" or type(layer) is not nn.Linear or layer.in_features != width
                or len(p.group_builder.call_sites(user.target)) != 1):
            raise InvalidWidthPlan("Cannot prove the retained consumers of the last-axis concat")
        if sum(param is layer.weight for _, param in p.model.named_parameters(remove_duplicate=False)) != 1:
            raise InvalidWidthPlan("Shared concat consumer weights cannot be sliced independently")
        seeds.append(ChannelSeed(user.target, "in", tuple(removed), terminal_input=True))
    return seeds


def _resolve_seed(rs, seed, allow_empty, *, refuse=False):
    """The storage actions of *seed* and the call that applies them.

    With *refuse*, a seed that no declared unit cuts is refused when its
    cascade reaches channels that cannot be removed one at a time
    (:func:`~depth_pruning.pruning.width.units.channel_edit_refusal`).
    """
    p = rs.pruner
    for name in (seed.module, *(seed.unit.match.members if seed.unit is not None else ())):
        if name not in p.name_to_module:
            raise InvalidWidthPlan(f"Width dependency {name} no longer exists")
    if seed.terminal_input:
        module = p.name_to_module[seed.module]
        action = ChannelAction(seed.module, "in", module.in_features, seed.indices)
        if (not seed.indices or seed.indices[-1] >= action.width or len(seed.indices) >= action.width):
            raise InvalidWidthPlan(f"Invalid concat input slice for {seed.module}")
        prune = p.dep_graph.get_pruner_of_module(module).prune_in_channels
        return (action,), partial(prune, module, list(seed.indices))
    cascade = seed.cascade(rs.pruner)
    if refuse and seed.unit is None:
        reason = channel_edit_refusal(p, cascade)
        if reason is not None:
            raise InvalidWidthPlan(f"Cannot remove single channels at {seed.module}: {reason}")
    return _material_actions(rs, cascade, allow_empty=allow_empty), cascade.prune


def unit_seed(pruner, plan: UnitWidthPlan, direction: str) -> ChannelSeed:
    """Seed a unit's plan at its cascade root, with the layout the unit assumes."""
    unit = pruner.width_unit(plan.match)
    if unit is None:
        raise InvalidWidthPlan(f"No declared width unit for {plan.match.parent or 'the model'}")
    return ChannelSeed(pruner.module_to_name[plan.cascade_root], direction, tuple(plan.root_indices.tolist()),
                       UnitSeed(plan.match, unit.layout(pruner, plan.match)))


def full_branch_seeds(rs) -> Iterator[ChannelSeed]:
    """Cut the widths that a full-branch removal of *rs* leaves at a merge or a split.

    A merge after the branch loses the root's output channels, or only the
    columns of a last-axis concat that :func:`_linear_concat_inputs` can
    prove. A split before the branch loses the root's input channels.
    """
    p = rs.pruner
    name = p.module_to_name.get(rs.get_module())
    gb = p.group_builder
    if needs_merge_width(gb, name, rs.op_subtree_names):
        terminals = _linear_concat_inputs(rs, name)
        if terminals is None:
            yield ChannelSeed(name, "out", tuple(range(p.dep_graph.get_out_channels(rs.get_module()))))
        else:
            yield from terminals
    if needs_split_width(gb, name):
        yield ChannelSeed(name, "in", tuple(range(p.dep_graph.get_in_channels(rs.get_module()))))


def freeze_width_edits(rs, plan, regime=None):
    """Resolve the width seeds of *rs* for *plan* to the storage edits each one makes.

    Whichever planner made *plan*, a seed in channels is refused when its
    cascade reaches channels that a declared unit governs or that a reshape
    splits into groups, or when a layer would then read other channels, with
    ``InvalidWidthPlan``.
    """
    if regime is None:
        regime = rs.detect_regime()
    allow_empty = rs.member_names if regime is PruneRegime.FULL_BRANCH else ()
    return tuple(WidthEdit(seed, _resolve_seed(rs, seed, allow_empty, refuse=True)[0])
                 for seed in rs.width_seeds(plan, regime))


def check_width_edits(rs, edits, *, apply=False, regime=None):
    """Compare concrete mapped indices. During replay account for prior cat-arm cuts."""
    if not edits:
        return
    p = rs.pruner
    allow_empty = rs.member_names if regime is PruneRegime.FULL_BRANCH else ()
    removed = {}
    for edit in edits:
        seed = edit.seed
        current, prune = _resolve_seed(rs, seed, allow_empty)
        expected = tuple(a.after(removed.get((a.module, a.direction))) for a in edit.actions)
        if current != expected:
            raise InvalidWidthPlan(f"Width mapping changed at {seed.module}; rank this group again")
        if apply:
            prune()
            for a in edit.actions:
                removed.setdefault((a.module, a.direction), set()).update(a.indices)
            if seed.unit is not None:
                p.width_unit(seed.unit.match).after_edit(p, seed.unit.match, seed)


@contextmanager
def _running_statistics(rs, edits):
    """Lend running statistics to the batch norms that *edits* trim and that keep none.

    Torch-Pruning 1.5.2 cuts the running mean and variance of every batch
    norm, and fails where there is none.
    """
    modules = rs.pruner.name_to_module
    bare = [norm for norm in {modules.get(action.module) for edit in edits for action in edit.actions}
            if isinstance(norm, nn.modules.batchnorm._BatchNorm) and norm.running_mean is None]
    try:
        for norm in bare:
            norm.running_mean = norm.running_var = torch.zeros(norm.num_features)
        yield
    finally:
        for norm in bare:
            norm.running_mean = norm.running_var = None


def apply_width_edits(rs, edits, *, regime=None):
    """Check *edits* against the live graph and apply them in order.

    An edit replaces the parameters that it trims by trainable ones, so
    those that were frozen are frozen again.
    """
    if edits:
        model = rs.pruner.model
        frozen = [name for name, parameter in model.named_parameters(remove_duplicate=False)
                  if not parameter.requires_grad]
        rs.pruner._addition_state.invalidate_analysis()
        with _running_statistics(rs, edits):
            check_width_edits(rs, edits, apply=True, regime=regime)
        for name in frozen:
            model.get_parameter(name).requires_grad_(False)


def _execute_width_plan(rs, plan) -> None:
    """Apply a selected width plan without consulting an importance scorer."""
    if isinstance(plan, WidthAlignmentPlan) and not addition_width_plan_is_current(rs, plan):
        raise StalePruningDecision("Stale addition width plan; rediscover and recalibrate")
    apply_width_edits(rs, freeze_width_edits(rs, plan))
    rs.pruner._graph_builder.refresh_code()
