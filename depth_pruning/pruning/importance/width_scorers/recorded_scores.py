# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""The scores that calibration recorded, read for one width cascade in its root's channel order.

Calibration records ``|h · ∇h|`` per channel at module outputs
(``scores``) and consumer inputs (``scores_in``).
:func:`activation_scores_for_group` sums them over the cascade's
measured frontier. A unit scorer whose convention reads the cascade's
out-channel rows instead finds them with :func:`group_out_handlers` and
:func:`gather_group_scores`.
"""

from __future__ import annotations

import torch
from torch import nn
from torch_pruning.pruner import function as tp_fn

from depth_pruning.pruning.calibration.planning import resolve_width_activation_frontier


_CONV_LINEAR_OUT_FNS = frozenset({
    tp_fn.prune_conv_out_channels,
    tp_fn.prune_linear_out_channels,
})


_NORM_OUT_FNS = frozenset({
    tp_fn.prune_batchnorm_out_channels,
    tp_fn.prune_groupnorm_out_channels,
    tp_fn.prune_layernorm_out_channels,
})


CONV_LINEAR_IN_FNS = frozenset({
    tp_fn.prune_conv_in_channels,
    tp_fn.prune_linear_in_channels,
})


def _activation_handlers_in_group(group, act_types: tuple[type, ...]) -> frozenset:
    """``OperationPruner`` out-channel handlers for coupled activations in *group*."""
    if not act_types:
        return frozenset()
    handlers: set = set()
    for dep, _ in group:
        mod = dep.target.module
        if isinstance(mod, act_types):
            handlers.add(dep.handler)
    return frozenset(handlers)


def _group_has_activation_scores(
    group,
    act_types: tuple[type, ...],
    scores: dict[int, torch.Tensor],
) -> bool:
    if not act_types:
        return False
    for dep, _ in group:
        mod = dep.target.module
        if isinstance(mod, act_types) and id(mod) in scores:
            return True
    return False


def group_out_handlers(
    group,
    *,
    act_types: tuple[type, ...] | None = None,
    scores: dict[int, torch.Tensor] | None = None,
) -> frozenset:
    """Prune handlers whose output maps to per-channel activation width scores.

    When *act_types* and a calibrated *scores* store are provided, prefer
    terminal coupled activations (ReLU / SiLU / …) over BN/GN/LN outputs —
    the same terminal sites used by the bypass planner. Falls back to
    post-norm, then raw conv/linear out-channel handlers.
    """
    act_t = act_types or ()
    if scores is not None and _group_has_activation_scores(group, act_t, scores):
        act_handlers = _activation_handlers_in_group(group, act_t)
        if act_handlers:
            return act_handlers
    if any(dep.handler in _NORM_OUT_FNS for dep, _ in group):
        return _NORM_OUT_FNS
    return _CONV_LINEAR_OUT_FNS


def _select_channels(scores: torch.Tensor, idxs: list[int]) -> torch.Tensor:
    idx = torch.tensor(idxs, dtype=torch.long, device=scores.device)
    return scores.index_select(0, idx)


def gather_group_scores(
    group,
    allowed: frozenset,
    scores: dict[int, torch.Tensor],
) -> tuple[list[torch.Tensor], list[list[int]]]:
    """The recorded scores of *group*'s rows whose handler is in *allowed*, with each row's root lineage.

    A row whose module has no vector in *scores*, or whose indices exceed
    it, is skipped.
    """
    imp_list: list[torch.Tensor] = []
    idx_list: list[list[int]] = []
    for i, (dep, idxs) in enumerate(group):
        if dep.handler not in allowed:
            continue
        vec = scores.get(id(dep.target.module))
        if vec is None:
            continue
        idx_l = list(idxs)
        if idx_l and max(idx_l) >= vec.numel():
            continue
        imp_list.append(_select_channels(vec, idx_l).float())
        idx_list.append(list(group[i].root_idxs))
    return imp_list, idx_list


def _score_recorded_frontier(
    sites, root_indices, scores_out, scores_in, *,
    exclude_input_modules: frozenset[nn.Module] = frozenset(),
) -> torch.Tensor | None:
    """Sum frontier measurements in the root entry's channel order.

    Depth scoring can exclude input contributions already covered by its
    bypass. Still validate every measurement; excluding all contributions
    yields measured zeros, while missing or invalid data remains unscored.
    Width channel selection leaves ``exclude_input_modules`` empty.
    """
    if not sites:
        return None
    root_positions = {int(root): i for i, root in enumerate(root_indices)}
    result = torch.zeros(len(root_positions), dtype=torch.float32)
    for site in sites:
        store = scores_in if site.kind == "input" else scores_out
        vec = store.get(id(site.module))
        if vec is None or vec.ndim != 1 or max(site.local_idxs) >= vec.numel():
            return None
        if site.channel_count is not None and vec.numel() != site.channel_count:
            return None
        local = torch.tensor(site.local_idxs, dtype=torch.long, device=vec.device)
        values = vec.detach().index_select(0, local).float().cpu()
        if not torch.isfinite(values).all() or (values < 0).any():
            return None
        if site.kind == "input" and site.module in exclude_input_modules:
            continue
        roots = torch.tensor([root_positions[r] for r in site.root_idxs], dtype=torch.long)
        result.scatter_add_(0, roots, values)
    return result if torch.isfinite(result).all() else None


def score_activation_frontier(group, scores_out, scores_in, *, dg=None,
                              exclude_input_modules=frozenset()):
    """Resolve the existing frontier and reduce recorded scores in root order."""
    sites = resolve_width_activation_frontier(group, dg)
    if not sites:
        return None
    return _score_recorded_frontier(
        sites, group[0].idxs,
        scores_out, scores_in, exclude_input_modules=exclude_input_modules,
    )


def activation_scores_for_group(
    group,
    scores: dict[int, torch.Tensor],
    *,
    n_out: int,
    group_reduction: str = "sum",
    scores_in: dict[int, torch.Tensor] | None = None,
    exclude_input_modules: frozenset[nn.Module] = frozenset(),
) -> torch.Tensor | None:
    """Sum terminal consumer-input Taylor scores in root-channel coordinates.

    Handler aliases propagate through channel-coupled modules; ordinary dense
    input operations stop independently of their output operations. Material
    outputs are used only for routes without an input boundary. Every selected
    site must be measured; module families do not choose the frontier.
    """
    if group_reduction != "sum":
        raise ValueError("Activation frontiers require group_reduction='sum'")
    values = score_activation_frontier(
        group, scores, scores_in or {}, exclude_input_modules=exclude_input_modules,
    )
    if values is None or values.numel() != n_out:
        return None
    return values
