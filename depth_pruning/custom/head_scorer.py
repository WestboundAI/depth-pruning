# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""How whole KV groups are measured and what removing them costs.

:class:`HeadScorer` is the default unit scorer of
:class:`~depth_pruning.custom.head_unit.HeadUnit`. It reads each member's
live head count from the unit, so a head edit leaves nothing to update.

Grouped-query attention repeats each key/value head for the query heads
that share it. Torch-Pruning's lineage cannot follow that repeat back to
the query channels, so its stock reduce skips the key/value rows. The
scorer places them on the query channels they serve instead
(:class:`_KvScatter`), each channel's mass split by the repeat.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable

import torch
from torch_pruning.pruner import function

from depth_pruning.pruning.calibration.planning import plan_module_activation_site
from depth_pruning.pruning.importance.width_scorers.recorded_scores import (
    CONV_LINEAR_IN_FNS,
    gather_group_scores,
    group_out_handlers,
)
from depth_pruning.pruning.importance.width_scorers.terms import sum_importance_at_indices
from depth_pruning.pruning.importance.width_scorers.unit_scorers import UnitScorer, activation_cost_at

if TYPE_CHECKING:
    from torch.nn import Module
    from torch_pruning.dependency import Group

    from depth_pruning.pruner import DepthPruner
    from depth_pruning.pruning.calibration.planning import ActivationSite
    from depth_pruning.pruning.calibration.results import CalibrationResult
    from depth_pruning.pruning.roots.base import RootSpec
    from depth_pruning.pruning.width.plans import WidthPlan
    from depth_pruning.pruning.width.units import UnitMatch


def _kv_channel_to_q_channels(c_kv: int, head_dim: int, repeat: int) -> list[int]:
    """The query channels that key/value channel *c_kv* is repeated into."""
    kv_head, c_in_head = divmod(c_kv, head_dim)
    base = kv_head * head_dim * repeat
    return [base + r * head_dim + c_in_head for r in range(repeat)]


def _build_block_max_heads(
    num_heads_map: dict, module_to_name: dict
) -> dict["Module", int]:
    by_block: dict[str, list[tuple["Module", int]]] = {}
    for mod, n in num_heads_map.items():
        name = module_to_name.get(mod, "")
        parent = name.rsplit(".", 1)[0] if "." in name else ""
        by_block.setdefault(parent, []).append((mod, n))
    out: dict["Module", int] = {}
    for mods in by_block.values():
        n_max = max(n for _, n in mods)
        for mod, _ in mods:
            out[mod] = n_max
    return out


def _kv_geometry(
    mod: "Module",
    num_heads_map: dict,
    block_max_heads: dict,
) -> tuple[int, int] | None:
    n_mod = num_heads_map.get(mod)
    if n_mod is None:
        return None
    n_max = block_max_heads.get(mod)
    if n_max is None or n_mod >= n_max:
        return None
    repeat = n_max // n_mod
    out_features = getattr(mod, "out_features", None)
    if not out_features:
        return None
    head_dim = out_features // n_mod
    return (head_dim, repeat) if head_dim > 0 else None


def _is_kv_out_channel_prune(prune_fn: Callable) -> bool:
    return prune_fn in (
        function.prune_conv_out_channels,
        function.prune_linear_out_channels,
        function.prune_depthwise_conv_out_channels,
    )


@dataclass
class _KvScatter:
    """How to place K/V ``local_imp`` onto the Q-axis buffer.

    * ``q_axis_direct=False`` — ``phys_idxs`` are K/V **output** channels
      ``c_kv``; fan out with :func:`_kv_channel_to_q_channels`, splitting each
      channel's mass by ``repeat`` so the Q axis does not over-count.
    * ``q_axis_direct=True`` — ``phys_idxs`` are already **Q-axis** slots
      (e.g. ``prune_in_channels`` rows when expand mapping is broken).
    """

    phys_idxs: list[int]
    head_dim: int
    repeat: int
    q_axis_direct: bool = False

    def scatter(self, reduced: torch.Tensor, imp: torch.Tensor) -> None:
        _scatter_kv(reduced, imp, self)


def _accumulate_kv_imp(
    by_key: dict[int, torch.Tensor],
    key: int,
    val: torch.Tensor,
) -> None:
    """One mass per key; cascade may repeat the same index (GQA expand)."""
    if key in by_key:
        return
    by_key[key] = val.reshape(()).to(dtype=torch.float32).clone()


def _scatter_kv(reduced: torch.Tensor, imp: torch.Tensor, kv: _KvScatter) -> None:
    """Place K/V row mass on the Q axis (stock TP skips ``None`` ``root_idxs``)."""
    imp = imp.to(reduced.device, dtype=reduced.dtype)
    n = min(len(kv.phys_idxs), imp.numel())
    if n == 0:
        return

    if kv.q_axis_direct:
        by_q: dict[int, torch.Tensor] = {}
        for j in range(n):
            _accumulate_kv_imp(by_q, kv.phys_idxs[j], imp[j])
        if not by_q:
            return
        qs = torch.tensor(list(by_q.keys()), device=reduced.device, dtype=torch.long)
        vals = torch.stack([by_q[int(q)] for q in qs.tolist()])
        reduced.scatter_add_(0, qs, vals)
        return

    by_c_kv: dict[int, torch.Tensor] = {}
    for j in range(n):
        _accumulate_kv_imp(by_c_kv, kv.phys_idxs[j], imp[j])

    qs: list[int] = []
    vals: list[torch.Tensor] = []
    for c_kv, val in by_c_kv.items():
        q_list = _kv_channel_to_q_channels(c_kv, kv.head_dim, kv.repeat)
        if not q_list:
            continue
        # GQA repeats each c_kv on ``repeat`` Q slots; split so reduced.sum()
        # counts each K/V channel once, as a shared RMSNorm weight is.
        share = val / len(q_list)
        for q in q_list:
            qs.append(q)
            vals.append(share)
    if not qs:
        return
    idx_t = torch.tensor(qs, device=reduced.device, dtype=torch.long)
    val_t = torch.stack(vals).to(reduced.device, dtype=reduced.dtype)
    reduced.scatter_add_(0, idx_t, val_t)


def _out_channel_scores(
    group: Group,
    scores: dict[int, torch.Tensor],
    scores_in: dict[int, torch.Tensor] | None,
    act_types: tuple[type, ...] | None,
    n_out: int,
) -> tuple[torch.Tensor, bool]:
    """Recorded activation scores of *group*'s out-channel rows on its first *n_out* root channels.

    Terminal activations are read when *act_types* are recorded, else
    norm outputs, else projection outputs; without any of them, consumer
    inputs from *scores_in*. Rows whose lineage has ``None``, which
    grouped key/value rows are, are skipped. Also says whether any row
    landed.
    """
    imp_list, idx_list = gather_group_scores(
        group, group_out_handlers(group, act_types=act_types, scores=scores), scores,
    )
    if not imp_list and scores_in is not None:
        imp_list, idx_list = gather_group_scores(group, CONV_LINEAR_IN_FNS, scores_in)
    reduced = torch.zeros(n_out, dtype=torch.float32)
    found = False
    for imp, root_idxs in zip(imp_list, idx_list, strict=True):
        if any(r is None for r in root_idxs):
            continue
        idx_t = torch.tensor(root_idxs, dtype=torch.long)
        in_range = idx_t < n_out
        if not bool(in_range.all()):
            idx_t = idx_t[in_range]
            imp = imp[in_range]
        if idx_t.numel() == 0:
            continue
        reduced.scatter_add_(0, idx_t, imp.cpu())
        found = True
    return reduced, found


class HeadScorer(UnitScorer):
    """The scorer of whole KV groups, the edits of :class:`~depth_pruning.custom.head_unit.HeadUnit`.

    * Calibration observes every module output and input that the cascade
      cuts.
    * Activation scores follow the out-channel convention of
      :func:`_out_channel_scores`, which skips grouped key/value rows.
    * Torch-Pruning scorers place grouped key/value rows on the query
      channels they serve, and the query projection names the width of
      the reduced axis.
    * The aggregate depth scorer does not score head width edits.
    """

    def edits(self, plan: WidthPlan) -> str:
        """Name the whole-head edit in diagnostics from unsupported scorers."""
        return "head width edits"

    @staticmethod
    def _counts(pruner: DepthPruner, match: UnitMatch) -> tuple[dict[Module, int], dict[Module, int]]:
        """Each member's live head count, and the most heads of any member, by module."""
        counts = pruner.width_unit(match).head_counts(pruner, match)
        return counts, _build_block_max_heads(counts, pruner.module_to_name)

    def measurement_sites(self, pruner: DepthPruner, match: UnitMatch | None,
                          cascade: Group) -> list[ActivationSite]:
        """The output and input of every transform, norm and activation module that the cascade cuts."""
        types = tuple(pruner.transform_types | pruner.norm_types | pruner.act_types)
        sites = []
        for dep, _ in cascade:
            module = dep.target.module
            if not isinstance(module, types):
                continue
            if pruner.dep_graph.is_out_channel_pruning_fn(dep.handler):
                sites.append(plan_module_activation_site(pruner, module, "output"))
            if pruner.dep_graph.is_in_channel_pruning_fn(dep.handler):
                sites.append(plan_module_activation_site(pruner, module, "input"))
        return sites

    def activation_scores(self, pruner: DepthPruner, match: UnitMatch | None, cascade: Group,
                          width_scorer: Any) -> torch.Tensor | None:
        """The out-channel convention on the cascade's root channels; ``None`` when no row was recorded."""
        n_out = len(cascade[0].idxs)
        if n_out == 0:
            return None
        reduced, found = _out_channel_scores(
            cascade, width_scorer.scores, width_scorer.scores_in, width_scorer.act_types, n_out,
        )
        return reduced if found else None

    def reduces_rows(self, pruner: DepthPruner, match: UnitMatch) -> bool:
        """Whether the match's members have different head counts, as under grouped-query attention."""
        counts, _ = self._counts(pruner, match)
        return bool(counts) and len(set(counts.values())) > 1

    def place_row(self, pruner: DepthPruner, match: UnitMatch, layer: Module, prune_fn: Any,
                  idxs: list[int], root_idxs: list | None) -> _KvScatter | None:
        """Place a grouped key/value row whose lineage has ``None`` on the query channels it serves."""
        if root_idxs is not None and not any(r is None for r in root_idxs):
            return None
        geometry = _kv_geometry(layer, *self._counts(pruner, match))
        if geometry is None:
            return None
        head_dim, repeat = geometry
        return _KvScatter(list(idxs), head_dim, repeat, q_axis_direct=not _is_kv_out_channel_prune(prune_fn))

    def reduced_width(self, pruner: DepthPruner, match: UnitMatch, layer: Module) -> int | None:
        """The output width of a member with the most heads: the query channels every row lands on."""
        counts, block_max = self._counts(pruner, match)
        n_mod, n_max = counts.get(layer), block_max.get(layer)
        if n_mod is None or n_max is None or n_mod < n_max:
            return None
        return getattr(layer, "out_features", None) or None

    def activation_cost(
        self,
        pruner: DepthPruner,
        match: UnitMatch | None,
        plan: WidthPlan,
        result: CalibrationResult,
        rs: RootSpec,
        *,
        site: ActivationSite | None = None,
        act_types: tuple[type, ...] = (),
    ) -> float | None:
        """At *site* when the group measures one, else the out-channel convention over the plan's cascade.

        ``inf`` when nothing the convention reads was measured.
        """
        if site is not None:
            return activation_cost_at(result, site, plan)
        reduced, found = _out_channel_scores(
            plan.full_group, result.channel_scores, result.channel_scores_in, act_types, plan.high,
        )
        return sum_importance_at_indices(reduced, plan.root_indices) if found else float("inf")

    def weight_cost(self, pruner: DepthPruner, match: UnitMatch | None, plan: WidthPlan, scorer: Any,
                    rs: RootSpec) -> tuple[float, float] | None:
        """None: the aggregate depth scorer does not score head width edits."""
        return None
