# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""Width plans for width-aligned additions, and their replay.

A dimension-changing addition can be spliced once a width edit makes both
sides equally wide. :func:`resolve_addition_width_topology` finds a
Torch-Pruning cascade that makes the edit and checks it against the
addition; :func:`plan_addition_width_prune` selects its channels, as the
set that the width scorer chooses or in inseparable bundles by score;
:func:`bind_addition_width` proves saved indices against the live graph
without scoring again. :func:`width_model_signature`
detects edits made after a plan was chosen. The graph proofs live in
:mod:`depth_pruning.graph.addition.validation`.
"""

from __future__ import annotations

import torch
from torch import nn

from depth_pruning._types import is_conv
from depth_pruning.errors import InvalidWidthPlan
from depth_pruning.graph.addition.state import addition_context
from depth_pruning.graph.addition.validation import validate_channel_alignment
from depth_pruning.graph.dependency import dependency_group
from depth_pruning.pruning.calibration.planning import resolve_width_activation_frontier
from depth_pruning.pruning.width import selection
from depth_pruning.pruning.width.plans import WidthAction, WidthAlignmentPlan, WidthTopology


def width_model_signature(pruner):
    """Detect structural edits and changed/replaced parameters, including external edits."""
    modules = []
    for name, module in pruner._fx_graph.named_modules():
        tensors = tuple((key, id(t), tuple(t.shape), t._version)
                        for key, t in list(module.named_parameters(recurse=False)) +
                        list(module.named_buffers(recurse=False)))
        dims = tuple((key, repr(getattr(module, key))) for key in
                     ('in_channels', 'out_channels', 'in_features', 'out_features',
                      'num_features', 'normalized_shape', 'num_groups', 'groups')
                     if hasattr(module, key))
        modules.append((name, type(module), tensors, dims))
    return (pruner.graph_version, str(pruner._fx_graph.graph), tuple(modules))


def selected_width_actions(actions, indices):
    """Filter local edits to the selected root channels, preserving their index mappings."""
    chosen = set(indices)
    return tuple(WidthAction(a.module, a.direction,
                             tuple(i for i, r in zip(a.indices, a.roots) if r in chosen),
                             tuple(r for r in a.roots if r in chosen))
                 for a in actions if any(r in chosen for r in a.roots))


def _select_constrained_channels(topology, scores, legal):
    """Rank inseparable channel bundles; never round the requested budget."""
    if not isinstance(scores, torch.Tensor):
        raise InvalidWidthPlan('Missing width channel scores')
    scores = scores.detach().float().cpu().reshape(-1)
    if scores.numel() != topology.high or not torch.isfinite(scores).all() or (scores < 0).any():
        raise InvalidWidthPlan('Invalid width channel scores')
    budget = topology.high - topology.low
    ranked = sorted(topology.bundles, key=lambda b: (float(scores[list(b)].sum()), b))
    selected = set()
    for bundle in ranked:
        trial = selected | set(bundle)
        if len(trial) <= budget and legal(trial):
            selected = trial
        if len(selected) == budget:
            return tuple(sorted(selected))
    raise InvalidWidthPlan('No legal exact channel budget for width alignment')


def build_width_cascade(pruner, seed, direction, indices):
    """Trace how pruning the named input or output channels affects other modules."""
    module = pruner.name_to_module[seed]
    dg = pruner.dep_graph
    handler = getattr(dg.get_pruner_of_module(module), f'prune_{direction}_channels')
    return dependency_group(dg, module, handler, list(indices))


def width_actions(pruner, group):
    """Convert a dependency group to module edits with local and root indices."""
    dg = pruner.dep_graph
    result = []
    for item in group:
        module = item.dep.target.module
        if module not in pruner.module_to_name:
            # Synthetic routing ops are reflected by the mapped material actions.
            if isinstance(module, nn.Parameter):
                raise ValueError('Unwrapped parameter width mapping is unsupported')
            continue
        direction = 'out' if dg.is_out_channel_pruning_fn(item.dep.handler) else 'in'
        roots = getattr(item, 'root_idxs', None)
        if roots is None or len(roots) != len(item.idxs) or any(r is None for r in roots):
            raise ValueError('Incomplete width channel mapping')
        result.append(WidthAction(pruner.module_to_name[module], direction,
                                  tuple(map(int, item.idxs)), tuple(map(int, roots))))
    return tuple(sorted(result, key=lambda a: (a.module, a.direction)))


def _width_channel_bundles(pruner, actions, high):
    parent = list(range(high))
    def find(i):
        while parent[i] != i:
            i = parent[i]
        return i
    def join(a, b):
        parent[find(a)] = find(b)
    for action in actions:
        module = pruner.name_to_module[action.module]
        groups = getattr(module, 'groups', 1)
        if isinstance(module, nn.GroupNorm):
            groups = module.num_groups
        if groups <= 1 or (is_conv(module) and
                           module.groups == module.in_channels == module.out_channels):
            continue
        width = (module.num_channels if isinstance(module, nn.GroupNorm) else
                 getattr(module, 'in_channels' if action.direction == 'in' else 'out_channels'))
        local_roots = dict(zip(action.indices, action.roots))
        step = width // groups
        for offset in range(step):
            roots = [local_roots.get(offset + g * step) for g in range(groups)]
            if any(r is None for r in roots):
                raise ValueError('Incomplete grouped-channel dependency mapping')
            for root in roots[1:]:
                join(roots[0], root)
    groups = {}
    for i in range(high):
        groups.setdefault(find(i), []).append(i)
    return tuple(tuple(v) for v in groups.values())


def _legal_width_counts(pruner, actions, indices):
    for action in selected_width_actions(actions, indices):
        module = pruner.name_to_module[action.module]
        handler = pruner.dep_graph.get_pruner_of_module(module)
        count = getattr(handler, f'get_{action.direction}_channels')(module)
        if count is not None and len(set(action.indices)) >= count:
            return False
    return True


def resolve_addition_width_topology(pruner, spec, ctx=None):
    """Check that a channel cut can align this sum without changing the model interface."""
    ctx = ctx or addition_context(pruner)
    alignment = spec.alignment
    boundary = ctx.by_name[spec.end_node if alignment.expanding else spec.common_input]
    if alignment.expanding and any(u.op == 'output' for u in boundary.users):
        raise ValueError('Width alignment would change a public output shape')
    if not alignment.expanding and boundary.op == 'placeholder':
        raise ValueError('Width alignment would change a public input shape')
    seeds = []
    for node in ctx.graph.nodes:
        if node.op != 'call_module' or not isinstance(ctx.module(node.target), (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d)):
            continue
        module = ctx.module(node.target)
        if (node.all_input_nodes and ctx.channel_path(boundary, node.all_input_nodes[0])
                and getattr(module, 'in_features', getattr(module, 'in_channels', None)) == alignment.high):
            seeds.append((str(node.target), 'in'))
        if ctx.channel_count(node) == alignment.high and ctx.channel_path(node, boundary):
            seeds.append((str(node.target), 'out'))
    if not seeds:
        raise ValueError('No supported width seed at the addition boundary')
    reasons = []
    for seed, direction in seeds:
        try:
            group = build_width_cascade(pruner, seed, direction, range(alignment.high))
            actions = width_actions(pruner, group)
            topology = WidthTopology(seed, direction, alignment.high, alignment.low,
                actions, _width_channel_bundles(pruner, actions, alignment.high), width_model_signature(pruner))
            indices = _select_constrained_channels(topology, torch.arange(alignment.high).float(),
                lambda ids: _legal_width_counts(pruner, actions, ids))
            validate_channel_alignment(spec, ctx,
                {(a.module, a.direction): a.indices for a in selected_width_actions(actions, indices)}, indices)
            frontier = resolve_width_activation_frontier(group)
            if frontier is None:
                raise ValueError('Incomplete width activation frontier')
            # Current activation stores are module-keyed. Reject ambiguity instead
            # of dropping a retained invocation's contribution by module name.
            if any(len(ctx.call_sites.get(pruner.module_to_name[s.module], ())) != 1 for s in frontier):
                raise ValueError('Reused width frontier module is unsupported')
            return topology
        except (ValueError, RuntimeError, KeyError, IndexError, TypeError, AttributeError) as exc:
            reasons.append(str(exc))
    raise ValueError('No valid addition width alignment: ' + reasons[0])


def resolve_addition_width(pruner, spec, ctx):
    """Cache a valid alignment and return an empty string, or explain why it failed."""
    try:
        topology = resolve_addition_width_topology(pruner, spec, ctx)
    except (ValueError, RuntimeError, IndexError, KeyError, TypeError, AttributeError) as exc:
        return str(exc)
    pruner._addition_state.width_topologies[(pruner.graph_version, spec.add_node)] = topology
    return ''


def addition_width_topology(rs):
    """Reuse the cached alignment only while the model signature matches."""
    cached = rs.pruner._addition_state.width_topologies.get((rs.pruner.graph_version, rs.spec.add_node))
    if cached is not None and cached.signature == width_model_signature(rs.pruner):
        return cached
    try:
        return resolve_addition_width_topology(rs.pruner, rs.spec)
    except ValueError as exc:
        raise InvalidWidthPlan(str(exc)) from exc


def addition_width_group(rs, topology=None):
    """Trace all channels on the wider side before selecting which ones to remove."""
    topology = topology or addition_width_topology(rs)
    return build_width_cascade(rs.pruner, topology.seed, topology.direction, range(topology.high))


def _chosen_channels(rs, topology, group, scorer):
    """The channels that *scorer* removes as a set, or ``None`` where the lowest-scoring bundles go.

    The scorer is asked only where every channel can go on its own: a
    grouped layer ties channels together. A set that would leave a layer
    without channels is not taken.
    """
    if any(len(bundle) > 1 for bundle in topology.bundles):
        return None
    removed = selection.chosen_removed(scorer, selection.ChannelChoice(
        rs, group, 'out' if rs.spec.alignment.expanding else 'in', topology.high, topology.high - topology.low))
    if removed is None or not _legal_width_counts(rs.pruner, topology.actions, removed):
        return None
    return tuple(removed)


def plan_addition_width_prune(rs, scorer, *, refresh=False):
    """Choose the channels that make both sides of *rs*'s addition equally wide, and prove them on the graph.

    The channels that stay on the wider side stand in the places of the
    narrower one, in order, so a scorer that chooses kept sets is asked
    first (:class:`~depth_pruning.pruning.width.selection.ChannelChoice`).
    Where it leaves the choice open, the lowest-scoring channels go. A plan
    of this ranking is returned as it is unless *refresh* is set.
    """
    pruner = rs.pruner
    if rs.spec.graph_version != pruner.graph_version:
        raise InvalidWidthPlan('Stale addition group; rediscover and recalibrate')
    old = pruner._addition_state.width_plans.get(rs.spec.add_node)
    if old is not None and not refresh:
        if old.topology.signature != width_model_signature(pruner) or old.graph_version != pruner.graph_version:
            raise InvalidWidthPlan('Stale addition width plan; rediscover and recalibrate')
        return old
    topology = addition_width_topology(rs)
    group = addition_width_group(rs, topology)
    scores = selection.selection_scores(scorer, group, topology.high)
    if scores is None:
        raise InvalidWidthPlan('Width channel scores unavailable')
    removed = _chosen_channels(rs, topology, group, scorer)
    if removed is None:
        removed = _select_constrained_channels(topology, scores,
            lambda ids: _legal_width_counts(pruner, topology.actions, ids))
    return bind_addition_width(rs, topology, removed)


def bind_addition_width(rs, topology, removed, *, cache=True):
    """Prove the saved indices against the live addition without scoring again."""
    pruner = rs.pruner
    actions = selected_width_actions(topology.actions, removed)
    try:
        validate_channel_alignment(rs.spec, addition_context(pruner),
            {(a.module, a.direction): a.indices for a in actions}, removed)
    except ValueError as exc:
        raise InvalidWidthPlan(str(exc)) from exc
    group = build_width_cascade(pruner, topology.seed, topology.direction, removed)
    if not pruner.dep_graph.check_pruning_group(group) or width_actions(pruner, group) != actions:
        raise InvalidWidthPlan('Selected dependency mapping differs from the scored width plan')
    plan = WidthAlignmentPlan(rs.spec.add_node, pruner.graph_version, topology, removed, actions,
        pruner._addition_state.selection_revision)
    if cache:
        pruner._addition_state.width_plans[rs.spec.add_node] = plan
    return plan


def addition_width_plan_is_current(rs, plan):
    """Check both the model signature and the selection saved for this sum."""
    return (plan.topology.signature == width_model_signature(rs.pruner) and
            rs.pruner._addition_state.width_plans.get(rs.spec.add_node) == plan)
