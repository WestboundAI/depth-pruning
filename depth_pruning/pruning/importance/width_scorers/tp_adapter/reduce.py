# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""Cascade analysis and the custom reduce of pruning-aware scorers.

:func:`_build_cascade_plan` reads one Torch-Pruning dependency group and
records, row by row, how each importance tensor reaches the reduced axis:

* **Declared units** -- a row of a declared member whose unit scorer
  reduces rows is placed by that scorer
  (:meth:`~depth_pruning.pruning.importance.width_scorers.unit_scorers.UnitScorer.place_row`)
  when it has a placement, where stock TP would follow the row's lineage
  or skip it. The scorer also names the width of the reduced axis.
* **RMSNorm** -- each norm weight is scored once. If the reduced axis is
  wider than the norm (a norm shared by every head of a projection), the
  mass is split by the number of copies so ``reduced.sum()`` counts the
  module once. If the widths match (a ``hidden_size`` norm), the scatter
  is 1:1.

:func:`_reduce_base_rows` then consumes the base scorer's tensors in the
order it produced them, always summing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable

import torch
from torch_pruning.pruner import function
from torch_pruning.pruner import importance as tp_importance

if TYPE_CHECKING:
    from torch.nn import Module

    from depth_pruning.pruner import DepthPruner
    from depth_pruning.pruning.importance.width_scorers.tp_adapter.wrap import AdapterBinding, HandlerRegistry
    from depth_pruning.pruning.importance.width_scorers.unit_scorers import UnitScorer
    from depth_pruning.pruning.width.units import UnitMatch


def _dep_prune_fn(dep: Any) -> Callable:
    return getattr(dep, "handler", None) or dep.pruning_fn


def _is_rmsnorm_handler(fn: Callable | None, handlers: HandlerRegistry) -> bool:
    ref = handlers.rmsnorm_out
    if ref is None or fn is None:
        return False
    if fn is ref:
        return True
    return getattr(fn, "__func__", fn) is getattr(ref, "__func__", ref)


def _layer_from_dep(dep: Any) -> "Module":
    target = getattr(dep, "target", None)
    if target is not None and hasattr(target, "module"):
        return target.module
    return dep.layer


def _layer_for_target_check(
    scorer: tp_importance.Importance, dep: Any
) -> "Module":
    if isinstance(scorer, tp_importance.GroupTaylorImportance):
        return _layer_from_dep(dep)
    return dep.layer


def _unit_entry(units: DepthPruner | None, layer: Module) -> tuple[UnitMatch, UnitScorer] | None:
    """The declared match of *layer* and its unit scorer, when that scorer reduces the match's rows."""
    if units is None:
        return None
    entry = units.member_scorer(layer)
    if entry is None or not entry[1].reduces_rows(units, entry[0]):
        return None
    return entry


def _placement(units: DepthPruner | None, dep: Any, idxs: list[int], root_idxs: list | None) -> Any:
    """How a declared unit's scorer places a cascade row, or ``None`` to follow the row's lineage."""
    layer = _layer_from_dep(dep)
    entry = _unit_entry(units, layer)
    if entry is None:
        return None
    match, unit_scorer = entry
    return unit_scorer.place_row(units, match, layer, _dep_prune_fn(dep), idxs, root_idxs)


def _needs_custom_path(group: Any, binding: AdapterBinding) -> bool:
    """Whether a unit scorer places a row of *group*, or the adapter scores a handled RMSNorm row."""
    if binding.units is not None:
        for i in range(len(group)):
            dep, idxs = group[i]
            if _placement(binding.units, dep, idxs, group[i].root_idxs) is not None:
                return True
    if binding.rmsnorm and binding.handlers.rmsnorm_out:
        for i in range(len(group)):
            if _is_rmsnorm_handler(_dep_prune_fn(group[i].dep), binding.handlers):
                return True
    return False


@dataclass
class _RmsnormContribution:
    """One score per RMSNorm weight (``head_dim`` = ``layer.weight.size(0)``)."""

    per_weight_imp: torch.Tensor
    head_dim: int


@dataclass
class _BaseCascadeRow:
    """Cascade item handled by the base scorer loop.

    ``n_tensors`` must match how many times the stock TP ``__call__`` appends
    to ``group_imp`` for this dep (weight, optional bias). ``placement`` is
    a unit scorer's placement of the row, or ``None`` to follow its lineage.
    """

    dep: Any
    phys_idxs: list[int]
    n_tensors: int
    placement: Any = None


@dataclass
class _CascadePlan:
    base_rows: list[_BaseCascadeRow] = field(default_factory=list)
    rmsnorm: list[_RmsnormContribution] = field(default_factory=list)


def _base_row_tensor_count(scorer: tp_importance.Importance, dep: Any) -> int:
    """How many ``group_imp`` entries stock TP ``__call__`` adds for *dep*.

    Zero for a depthwise convolution: its kernels reach the magnitude
    scorer as those of a plain one
    (:func:`~depth_pruning.graph.dependency.channel_scores`), and Taylor
    has no rule for them. Zero for a batch norm under Taylor, which looks
    for a group norm in its place.
    """
    layer = _layer_for_target_check(scorer, dep)
    if not isinstance(layer, tuple(scorer.target_types)):
        return 0
    prune_fn = _dep_prune_fn(dep)
    bias = getattr(scorer, "bias", False)

    if prune_fn in (
        function.prune_conv_out_channels,
        function.prune_linear_out_channels,
    ):
        return 1 + int(bias and getattr(layer, "bias", None) is not None)
    if prune_fn in (
        function.prune_conv_in_channels,
        function.prune_linear_in_channels,
    ):
        return 1
    if prune_fn == function.prune_batchnorm_out_channels:
        if not getattr(layer, "affine", False) or isinstance(scorer, tp_importance.GroupTaylorImportance):
            return 0
        return 1 + int(bias and getattr(layer, "bias", None) is not None)
    if prune_fn in (
        function.prune_layernorm_out_channels,
        function.prune_groupnorm_out_channels,
    ):
        affine = getattr(
            layer, "elementwise_affine", getattr(layer, "affine", False)
        )
        if not affine:
            return 0
        return 1 + int(bias and getattr(layer, "bias", None) is not None)
    return 0


def _build_cascade_plan(
    scorer: tp_importance.Importance,
    group: Any,
    binding: AdapterBinding,
) -> _CascadePlan:
    plan = _CascadePlan()
    for i in range(len(group)):
        dep, idxs = group[i]
        if isinstance(scorer, tp_importance.GroupTaylorImportance):
            idxs.sort()
        phys_idxs = list(idxs)
        layer = _layer_from_dep(dep)
        root_idxs = group[i].root_idxs
        prune_fn = _dep_prune_fn(dep)

        if _is_rmsnorm_handler(prune_fn, binding.handlers):
            per_w = _rmsnorm_per_weight_imp(scorer, layer)
            if per_w is not None:
                plan.rmsnorm.append(
                    _RmsnormContribution(
                        per_weight_imp=per_w,
                        head_dim=layer.weight.size(0),
                    )
                )
            continue

        if not isinstance(
            _layer_for_target_check(scorer, dep), tuple(scorer.target_types)
        ):
            continue

        plan.base_rows.append(
            _BaseCascadeRow(
                dep=dep,
                phys_idxs=phys_idxs,
                n_tensors=_base_row_tensor_count(scorer, dep),
                placement=_placement(binding.units, dep, phys_idxs, root_idxs),
            )
        )
    return plan


def _rmsnorm_per_weight_imp(
    scorer: tp_importance.Importance, layer: "Module"
) -> torch.Tensor | None:
    """Score each RMSNorm scalar once (``head_dim`` weights, not per cascade row).

    Qwen3 ``q_norm`` / ``k_norm`` share one weight vector across all Q heads;
    cascade ``phys_idxs`` often repeats indices (e.g. ``[0,0,1,1,...]``) and must
    not be scored once per duplicate entry.  A norm without a weight
    removes no parameters, so it contributes nothing (``None``).
    """
    weight = getattr(layer, "weight", None)
    if weight is None or weight.size(0) == 0:
        return None
    if isinstance(scorer, tp_importance.GroupTaylorImportance):
        g = weight.grad
        if g is None:
            return None
        w, dw = weight.data.float(), g.float()
        return (w * dw).abs()
    p = getattr(scorer, "p", 2)
    return weight.data.float().abs().pow(p)


def _infer_axis_size(group: Any, units: DepthPruner | None) -> int:
    """The width of the reduced axis: what unit scorers name for their members, or the widest lineage."""
    n = 0
    for i in range(len(group)):
        layer = _layer_from_dep(group[i].dep)
        entry = _unit_entry(units, layer)
        if entry is not None:
            width = entry[1].reduced_width(units, entry[0], layer)
            if width:
                n = max(n, width)
        ri = group[i].root_idxs
        if ri:
            for r in ri:
                if r is not None:
                    n = max(n, r + 1)
    return max(n, 1)


def _scatter_std(reduced: torch.Tensor, imp: torch.Tensor, root_idxs: list | None) -> None:
    """Scatter using TP lineage indices (skip when lineage has ``None``)."""
    if root_idxs is None or any(r is None for r in root_idxs):
        return
    imp = imp.to(reduced.device, dtype=reduced.dtype)
    idx_t = torch.tensor(root_idxs, device=reduced.device)
    reduced.scatter_add_(0, idx_t, imp)


def _scatter_rmsnorm(reduced: torch.Tensor, row: _RmsnormContribution) -> None:
    """Map per-weight RMSNorm scores onto the reduced Q (or hidden) axis.

    * ``n_q == weight_dim`` — Llama-style: one norm scalar per channel (1:1).
    * ``n_q == copies * weight_dim`` — Qwen-style: the same ``weight[c]`` on
      every head; use ``imp[c] / copies`` at ``h * weight_dim + c`` so a
      full-vector sum does not multiply by the number of copies.
    """
    w = row.head_dim
    n_q = reduced.numel()
    if w <= 0 or n_q <= 0:
        return
    imp = row.per_weight_imp.to(reduced.device, dtype=reduced.dtype).reshape(-1)
    if imp.numel() != w:
        raise RuntimeError(
            f"RMSNorm per_weight_imp length {imp.numel()} != weight dim {w}"
        )

    if n_q <= w:
        reduced[:n_q] += imp[:n_q]
        return

    if n_q % w == 0:
        n_heads = n_q // w
        share = imp / n_heads
        expanded = share.unsqueeze(0).expand(n_heads, w).reshape(-1)
        reduced[:n_q] += expanded
        return

    for c in range(w):
        imp_c = imp[c]
        q = c
        while q < n_q:
            reduced[q] += imp_c
            q += w


def _reduce_base_rows(
    group_imp: list[torch.Tensor],
    group_idxs: list[list],
    plan: _CascadePlan,
    group: Any,
    units: DepthPruner | None,
) -> torch.Tensor:
    """Consume ``group_imp`` in the same order the base ``__call__`` produced it."""
    if not group_imp:
        return torch.zeros(1)

    n = _infer_axis_size(group, units)
    reduced = torch.zeros(n, dtype=torch.float32)
    imp_i = 0

    for row in plan.base_rows:
        for _ in range(row.n_tensors):
            if imp_i >= len(group_imp):
                raise RuntimeError(
                    "cascade plan consumed fewer base rows than group_imp tensors"
                )
            imp, root_idxs = group_imp[imp_i], group_idxs[imp_i]
            if row.placement is not None:
                row.placement.scatter(reduced, imp)
            else:
                _scatter_std(reduced, imp, root_idxs)
            imp_i += 1

    if imp_i != len(group_imp):
        raise RuntimeError(
            f"cascade plan expected {imp_i} base tensors, "
            f"group_imp has {len(group_imp)}"
        )
    return reduced


def _merge_rmsnorm(
    reduced: torch.Tensor,
    rmsnorm: list[_RmsnormContribution],
) -> torch.Tensor:
    for row in rmsnorm:
        _scatter_rmsnorm(reduced, row)
    return reduced
