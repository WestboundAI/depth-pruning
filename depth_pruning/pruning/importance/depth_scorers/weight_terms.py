# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""Depth terms on Torch-Pruning weight scores, for :class:`AggregateDepthImportance`.

``D = {root} ∪ op_subtree`` is the layer set that ``prune_payload``
deletes. The width terms that join it in a score, ``imp(W)`` and
``imp(W ∩ D)``, live in :mod:`depth_pruning.pruning.importance.width_scorers.terms`.

* :func:`score_d` -- ``imp(D)``: the forward cascade, filtered through
  :func:`~depth_pruning.graph.dependency.partition_items`, scored and
  summed. Every root kind with a depth cascade uses it, whatever modules
  it removes.
* :func:`score_residual` -- every parameter an addition group deletes
  (the ``ADDITION`` regime), via :func:`score_params`.
* :func:`parameter_removal_masks`, :func:`parameter_mask_formula` and
  :func:`score_parameter_masks` -- the same closed forms over the entries
  that a width-aligned addition removes.

Limitation: TP's scorer skips modules whose type is not in
``scorer.target_types`` (default Conv / Linear / BN / LayerNorm), so
``RMSNorm`` registered via ``RMSNormPruner`` is excluded from
``imp(D)`` by default.  Extend ``target_types`` on the wrapped scorer
to bring custom norms back in.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import nn
from torch_pruning.dependency import Dependency, Group
from torch_pruning.pruner import importance as tp_importance

from depth_pruning._types import is_conv, is_forward_conv, is_linear
from depth_pruning.errors import MissingGradients
from depth_pruning.graph.dependency import lacks_gradients, partition_items
from depth_pruning.pruning.importance.width_scorers.terms import _safe_score_group
from depth_pruning.pruning.importance.width_scorers.tp_adapter.wrap import base_scorer_class, scores_rows_itself

if TYPE_CHECKING:
    from depth_pruning.pruning.group import PruningGroup
    from depth_pruning.pruning.roots.addition import AdditionRootSpec
    from depth_pruning.pruning.roots.base import RootSpec


def _sum_scores(scores: torch.Tensor | None) -> float:
    if scores is None:
        return 0.0
    return float(scores.detach().to(torch.float32).sum().item())


# imp(D): forward cascade filtered to root + op_subtree

def _direct_depth_group(rs, scorer):
    """Build the score-only part of a TP group when its channel map is identity.

    For a whole deletion of :meth:`~RootSpec.direct_depth_members` (a
    transform root and its operations) the scorer reads only those
    modules. Follow their actual TP edges if each scored module is
    called once and directly consumes another member without remapping. Any
    other topology, custom scorer or custom pruning rule uses the full cascade.
    A pruning-aware wrapper of either TP scorer takes this path unless it
    scores a member's rows itself (a declared unit's members, handled RMSNorm).
    """
    names = rs.direct_depth_members()
    if (names is None
            or base_scorer_class(scorer) not in (tp_importance.GroupMagnitudeImportance,
                                                 tp_importance.GroupTaylorImportance)
            or scorer.group_reduction != "sum"):
        return None
    p, root = rs.pruner, rs.depth_partition_root
    gb, dg = p.group_builder, p.dep_graph
    if gb is None or root not in dg.module2node:
        return None
    width = dg.get_out_channels(root)
    if width is None or width <= 0:
        return None

    indices = list(range(width))
    root_node = dg.module2node[root]
    out_fn = dg.get_pruner_of_module(root).prune_out_channels
    group = Group()
    by_call = {}
    for name in names:
        layer = p.name_to_module.get(name)
        if layer is None or scores_rows_itself(scorer, layer, dg.get_pruner_of_module):
            return None
        if layer is not root and not isinstance(layer, tuple(scorer.target_types)):
            continue
        sites = gb.call_sites(name)
        if len(sites) != 1 or type(layer) in dg.CUSTOMIZED_PRUNERS or layer in dg.CUSTOMIZED_PRUNERS:
            return None
        call = sites[0]
        if layer is root:
            dep = Dependency(out_fn, out_fn, root_node, root_node)
        else:
            if len(call.args) != 1 or call.kwargs or not isinstance(call.args[0], torch.fx.Node):
                return None
            parent = by_call.get(call.args[0])
            if parent is None:
                return None
            dep = next((edge for edge in parent.target.dependencies if edge.target.module is layer
                        and edge.is_triggered_by(parent.handler)), None)
            if dep is None or any(dep.index_mapping) or dg.get_in_channels(layer) != width:
                return None
        by_call[call] = dep
        group.add_dep(dep, indices)
        group[-1].root_idxs = indices
    return group


def score_d(
    scorer: tp_importance.Importance,
    rs: RootSpec,
) -> float:
    """Score the weights deleted with a root and its coupled operations, ``imp(D)``.

    Use a local group for direct dependencies with an identity channel
    mapping. Otherwise restrict the forward dependency group to the
    modules being removed. For a root with several members, one module
    seeds the group so that each member contributes once.

    Return infinity if no usable group or score exists. Torch-Pruning
    skips layer types outside the scorer's ``target_types``.
    """
    group = _direct_depth_group(rs, scorer)
    if group is None:
        group = rs.build_d_cascade()
    if group is None or len(group) == 0:
        return float("inf")

    items = partition_items(
        group,
        rs.depth_partition_root,
        rs.op_subtree_names,
        rs.pruner.module_to_name,
    )
    if not items:
        return float("inf")

    scores = _safe_score_group(scorer, items)
    if scores is None or scores.numel() != len(group[0].idxs) or not torch.isfinite(scores).all():
        return float("inf")
    return _sum_scores(scores)


def score_residual(
    scorer: tp_importance.Importance,
    rs: AdditionRootSpec,
) -> float:
    """Score deleted addition parameters (retaining the historical helper name).

    Covers the member modules, inlined member scopes, and branch-only
    ``get_attr`` tensors, with the formula matched to *scorer* (see
    :func:`score_params`).  :func:`score_d` does not fit here: seeded
    at one linear it walks forward, so from ``o_proj`` it never reaches
    Q/K/V.
    """
    return score_params(scorer, rs.member_parameters())


def score_params(
    scorer: tp_importance.Importance,
    params,
) -> float:
    """Sum a per-parameter score over *params*, each counted once.

    * ``GroupTaylorImportance`` / ``GroupHessianImportance`` ->
      ``sum |w * grad|`` (requires gradients on the removed parameters).
    * Otherwise ``sum |w|^p`` with ``p`` from ``scorer.p`` (default 2).
    """
    p, requires_grad = _formula_params_from_scorer(scorer)
    seen: set[int] = set()
    total = 0.0
    for param in params:
        if id(param) in seen:
            continue
        seen.add(id(param))
        w = param.data.detach().to(torch.float32)
        if requires_grad:
            if param.grad is None:
                return float("inf")
            term = (w * param.grad.detach().to(torch.float32)).abs().sum().item()
        else:
            term = w.abs().pow(p).sum().item()
        total += float(term)
    return total


def _formula_params_from_scorer(
    scorer: tp_importance.Importance,
) -> tuple[float, bool]:
    """Return ``(p, requires_grad)`` controlling the op-subtree formula.

    * ``requires_grad=True`` selects the ``|w * grad|`` formula
      (Taylor / Hessian).
    * Otherwise the ``|w|^p`` magnitude formula is used; ``p`` is read
      from ``scorer.p`` if present, falling back to ``2``.
    """
    if isinstance(
        scorer,
        (
            tp_importance.GroupTaylorImportance,
            tp_importance.GroupHessianImportance,
        ),
    ):
        return 2.0, True
    p = float(getattr(scorer, "p", 2))
    return p, False


def lacks_removal_gradients(scorer: tp_importance.Importance, group: PruningGroup) -> bool:
    """Check whether the scorer needs a missing gradient for a weight this group deletes or trims."""
    if not _formula_params_from_scorer(scorer)[1]:
        return False
    rs = group.root_spec
    modules = rs.pruner.name_to_module
    if any(parameter.grad is None for name in rs.member_names if name in modules
           for parameter in modules[name].parameters()):
        return True
    plan = group.width_plan() if rs.needs_width_selection(rs.detect_regime()) else None
    cascade = getattr(plan, "full_group", None)
    return cascade is not None and lacks_gradients(scorer, cascade)


def parameter_removal_masks(deleted_parameters, actions, modules, *, norm_predicate=None):
    """Union of whole-branch deletions and retained-resource width slices."""
    masks = {p: torch.ones_like(p, dtype=torch.bool) for p in deleted_parameters}
    for action in actions:
        module = modules[action.module]
        for name, parameter in module.named_parameters(recurse=False):
            if parameter in masks and bool(masks[parameter].all()):
                continue
            if is_linear(module) or is_forward_conv(module):
                if name == 'bias':
                    if action.direction == 'in':
                        continue
                    axis, indices = 0, action.indices
                elif name == 'weight':
                    axis = 0 if action.direction == 'out' else 1
                    indices = action.indices
                    if is_conv(module) and module.groups > 1 and axis == 1:
                        indices = tuple(sorted({i % parameter.shape[1] for i in indices}))
                else:
                    raise ValueError(f'Unsupported width parameter: {action.module}.{name}')
            elif isinstance(module, (nn.modules.batchnorm._BatchNorm,
                                     nn.modules.instancenorm._InstanceNorm, nn.GroupNorm, nn.LayerNorm)) or (norm_predicate is not None and norm_predicate(action.module)):
                if parameter.ndim != 1:
                    raise ValueError('Unsupported multidimensional norm parameter cost')
                axis, indices = 0, action.indices
            else:
                raise ValueError(f'Unsupported width parameter cost: {action.module}')
            mask = masks.setdefault(parameter, torch.zeros_like(parameter, dtype=torch.bool))
            index = torch.tensor(indices, device=parameter.device, dtype=torch.long)
            mask.index_fill_(axis, index, True)
    return masks


def parameter_mask_formula(scorer):
    """Validate slice-cost support before requesting a width selection."""
    if not isinstance(scorer, (tp_importance.GroupMagnitudeImportance, tp_importance.GroupTaylorImportance,
                               tp_importance.GroupHessianImportance)):
        raise ValueError('Parameter scorer has no addition width slice-cost contract')
    return _formula_params_from_scorer(scorer)


def score_parameter_masks(masks, *, exponent, gradient):
    """Reduce the union of deleted parameter elements using a supported formula."""
    total = 0.0
    for parameter, mask in masks.items():
        value = parameter.detach().float()
        if gradient:
            if parameter.grad is None:
                raise MissingGradients("weight", "depth")
            value = (value * parameter.grad.detach().float()).abs()
        else:
            value = value.abs().pow(exponent)
        total += float(value[mask].sum())
    return total
