# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""Width plans for transform roots, directly or through concatenated ancestors.

:func:`plan_transform_width_prune` removes the root's lowest-scoring
channels directly or from the modules concatenated into its input. A width
scorer that chooses kept sets is offered each of those selections first
(:class:`~depth_pruning.pruning.width.selection.ChannelChoice`). When the
root's cascade reaches the members of a declared width unit, such as attention
projections cut in whole KV groups, that unit plans the edit through
:func:`~depth_pruning.pruning.width.units.plan_cascade_width`. The bypass
helpers give the channel indices a plan removes on the root's wide side,
and those its output loses as well, so the spliced tensors line up.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
from torch_pruning.dependency import Group

from depth_pruning.graph.cat_ancestors import CatAncestorGroup, analyze_cat_predecessor
from depth_pruning.graph.dependency import DependencyDirection, dependency_group, governing_unit
from depth_pruning.pruning.width import selection
from depth_pruning.pruning.width.plans import (
    AncestorWidthSlice,
    TransformWidthPlan,
    TransformWidthPlanType,
    UnitWidthPlan,
    WidthAlignmentPlan,
    WidthPlan,
)
from depth_pruning.pruning.width.units import plan_cascade_width

if TYPE_CHECKING:
    from depth_pruning.pruning.roots.transform import TransformRootSpec


def uses_ancestor_width_groups(
    groups: list[CatAncestorGroup] | None,
) -> bool:
    """True when width pruning should redirect through cat ancestors."""
    return groups is not None and (
        any(g.effective_multiplier > 1 for g in groups) or len(groups) > 1
    )


def _plan_ancestor_width(
    rs: TransformRootSpec,
    helper,
    high: int,
    n_to_prune: int,
    scorer: Any,
    groups: list[CatAncestorGroup],
) -> TransformWidthPlan | None:
    """Select all cat-ancestor edits before scoring or mutating any widths."""
    pruner = rs.pruner
    root_module = rs.get_module()
    vdg = pruner.dep_graph
    imp_fn = selection.importance_fn(pruner, scorer)

    budgets = selection.ancestor_channel_budgets(groups, n_to_prune)
    overshoot = sum(n * g.effective_multiplier for n, g in zip(budgets, groups)) - n_to_prune
    if overshoot < 0:
        return None
    ancestor_slices: list[AncestorWidthSlice] = []
    selected_mass = 0.0

    # A repeated ancestor can give up more channels than the root needs. The root's output
    # loses the rest, and the channels kept on its input then stand in the places that stay.
    root_overshoot: list[int] | None = None
    places: tuple[int, ...] | None = None
    if overshoot > 0:
        pruner_fn = vdg.get_pruner_of_module(root_module)
        out_ch = pruner_fn.get_out_channels(root_module)
        if out_ch is None or out_ch <= overshoot:
            return None
        root_group = dependency_group(
            vdg, root_module,
            pruner_fn.prune_out_channels,
            list(range(out_ch)),
        )
        scores = selection.selection_scores(imp_fn, root_group, out_ch)
        if scores is None:
            return None
        root_overshoot = selection.lowest_k(scores, overshoot)
        selected_mass += float(scores[root_overshoot].float().sum().item())
        places = tuple(sorted(set(range(out_ch)) - set(root_overshoot)))

    first = place = 0   # where this ancestor's channels start on the root's input, and its kept ones on its output
    for group, channels_to_prune in zip(groups, budgets):
        arm = (first, place, group.effective_multiplier)
        first += group.ancestor_channels * group.effective_multiplier
        place += (group.ancestor_channels - channels_to_prune) * group.effective_multiplier
        if channels_to_prune <= 0:
            continue

        pruner_fn = vdg.get_pruner_of_module(group.ancestor_module)
        pruning_group = dependency_group(
            vdg, group.ancestor_module,
            pruner_fn.prune_out_channels,
            list(range(group.ancestor_channels)),
        )
        scores = selection.selection_scores(imp_fn, pruning_group, group.ancestor_channels)
        if scores is None:
            return None
        idxs = selection.chosen_removed(imp_fn, selection.ChannelChoice(
            rs, pruning_group, "in", group.ancestor_channels, channels_to_prune, arm, places))
        if idxs is None:
            idxs = selection.lowest_k(scores, channels_to_prune)
        selected_mass += float(scores[idxs].float().sum().item())
        ancestor_slices.append(
            AncestorWidthSlice(
                ancestor_module=group.ancestor_module,
                channels_to_prune=channels_to_prune,
                indices=idxs,
            )
        )

    full_group = rs.build_full_cascade_for_prune(helper)
    if full_group is None:
        return None

    if root_overshoot is not None:
        root_indices = torch.tensor(root_overshoot, dtype=torch.long)
    else:
        root_indices = torch.tensor([], dtype=torch.long)

    return TransformWidthPlan(
        plan_type=TransformWidthPlanType.ANCESTORS,
        full_group=full_group,
        high=high,
        n_to_prune=n_to_prune,
        root_indices=root_indices,
        ancestor_slices=ancestor_slices,
        root_overshoot_indices=root_overshoot,
        cat_ancestor_groups=list(groups),
        ancestor_importance=selected_mass,
    )


def cat_input_remove_indices_from_ancestor_slices(
    groups: list[CatAncestorGroup],
    ancestor_slices: list[AncestorWidthSlice],
) -> torch.Tensor:
    """Map cat-ancestor width slices to HIGH-dim indices on the root input.

    Used by activation bypass alignment when
    :class:`TransformWidthPlan` is ``ANCESTORS`` (``root_indices`` empty but
    channel removals live on cat-arm producers).
    """
    slice_by_id = {id(sl.ancestor_module): sl for sl in ancestor_slices}
    remove: list[int] = []
    offset = 0
    for g in groups:
        sl = slice_by_id.get(id(g.ancestor_module))
        arm_ch = g.ancestor_channels
        mult = g.effective_multiplier
        if sl is not None:
            if mult == 1:
                for idx in sl.indices:
                    remove.append(offset + int(idx))
            else:
                for rep in range(mult):
                    base = offset + rep * arm_ch
                    for idx in sl.indices:
                        remove.append(base + int(idx))
        offset += arm_ch * mult
    if not remove:
        return torch.tensor([], dtype=torch.long)
    return torch.tensor(sorted(set(remove)), dtype=torch.long)


def bypass_remove_indices_for_transform_plan(
    plan: TransformWidthPlan,
) -> torch.Tensor:
    """HIGH-dim channel indices removed by *plan* (for bypass tensor alignment)."""
    if plan.plan_type == TransformWidthPlanType.DIRECT:
        return plan.root_indices.detach().cpu().to(dtype=torch.long)

    if not plan.ancestor_slices or not plan.cat_ancestor_groups:
        return plan.root_indices.detach().cpu().to(dtype=torch.long)

    return cat_input_remove_indices_from_ancestor_slices(
        plan.cat_ancestor_groups, plan.ancestor_slices,
    )


def bypass_remove_indices_for_width_plan(
    plan: WidthPlan,
) -> torch.Tensor:
    """Channel indices removed by a width plan (for bypass tensor alignment)."""
    if isinstance(plan, (UnitWidthPlan, WidthAlignmentPlan)):
        return plan.root_indices.detach().cpu().to(dtype=torch.long)
    if isinstance(plan, TransformWidthPlan):
        return bypass_remove_indices_for_transform_plan(plan)
    return torch.tensor([], dtype=torch.long)


def output_channels_lost(plan: WidthPlan | None) -> list[int]:
    """The root's output channels that *plan* removes because its ancestors give up more than the root needs.

    The channels left on the root's input then stand in the places of the
    output channels that stay, so a comparison of the two leaves these out.
    """
    return list(plan.root_overshoot_indices or ()) if isinstance(plan, TransformWidthPlan) else []


def transform_measurement_groups(rs: TransformRootSpec) -> tuple[Group, ...]:
    """Every cascade whose scores the transform root's width selection needs.

    Includes positive-budget cat ancestors and potential overshoot, without
    calling the scorer or choosing any channel indices.
    """
    helper, low, high = rs._live_dim_state()
    full = rs.build_full_cascade_for_prune(helper)
    if full is None:
        raise ValueError("Missing transform width cascade")
    pruner = rs.pruner
    if governing_unit(pruner, full) is not None or helper.direction != DependencyDirection.BACKWARD:
        return (full,)
    ancestors = analyze_cat_predecessor(pruner.group_builder, pruner.name_to_module, pruner.dep_graph,
                                        pruner.module_to_name[rs.get_module()])
    if not uses_ancestor_width_groups(ancestors):
        return (full,)
    budgets = selection.ancestor_channel_budgets(ancestors, high - low)
    groups = []
    total = 0
    for ancestor, budget in zip(ancestors, budgets):
        if budget <= 0:
            continue
        module = ancestor.ancestor_module
        fn = pruner.dep_graph.get_pruner_of_module(module).prune_out_channels
        groups.append(dependency_group(
            pruner.dep_graph, module, fn, list(range(ancestor.ancestor_channels)),
        ))
        total += budget * ancestor.effective_multiplier
    if total < high - low:
        raise ValueError("Incomplete ancestor width budget")
    if total > high - low:
        module = rs.get_module()
        fn = pruner.dep_graph.get_pruner_of_module(module)
        count = fn.get_out_channels(module)
        if count is None or count <= total - (high - low):
            raise ValueError("Invalid ancestor overshoot")
        groups.append(dependency_group(
            pruner.dep_graph, module, fn.prune_out_channels, list(range(count)),
        ))
    return tuple(groups)


def plan_transform_width_prune(
    rs: TransformRootSpec,
    scorer: Any,
) -> WidthPlan | None:
    """Select the direct, concatenation-ancestor, or declared-unit channel edit."""
    helper, low, high = rs._live_dim_state()
    n_to_prune = high - low
    if n_to_prune <= 0:
        return None

    full_group = rs.build_full_cascade_for_prune(helper)
    if full_group is None:
        return None

    pruner = rs.pruner
    root_module = rs.get_module()
    if helper.direction == DependencyDirection.BACKWARD and governing_unit(pruner, full_group) is None:
        root_name = pruner.module_to_name[root_module]
        groups = analyze_cat_predecessor(pruner.group_builder, pruner.name_to_module, pruner.dep_graph, root_name)
        if uses_ancestor_width_groups(groups):
            return _plan_ancestor_width(
                rs, helper, high, n_to_prune, scorer, groups,
            )
    side = "in" if helper.direction == DependencyDirection.BACKWARD else "out"
    return plan_cascade_width(pruner, root_module, full_group, high, n_to_prune, scorer, root_spec=rs, side=side)
