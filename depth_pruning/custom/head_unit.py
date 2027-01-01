# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""Attention heads as a width unit.

:class:`HeadUnit` removes whole KV groups: one key/value head and the query
heads that share it, which is one head under multi-head attention. When the
pruner is built, the unit reads each member's head width from the view that
splits its output channels into heads, or derives it from a declared head
count, and the match keeps it. A live head count is the member's live width
divided by its head width, so a head edit leaves no count to update.

The unit folds channel scores into one score per KV group
(:func:`kv_imp_from_merged_imp`), builds the cascade that removes the
chosen groups with the norms every head shares kept and the GQA key/value
indices rebuilt (:func:`_attention_channel_cascade`), and repairs the head
counts that ``torch.export`` bakes into the graph
(:func:`patch_gqa_expand_reshape`). Its default scorer is
:class:`~depth_pruning.custom.head_scorer.HeadScorer`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any, NamedTuple

import torch
from torch.fx import Graph, Node
from torch.nn import Module
from torch_pruning.dependency import DependencyGraph, Group

from depth_pruning.custom.head_scorer import HeadScorer
from depth_pruning.errors import InvalidWidthPlan
from depth_pruning.graph.dependency import dependency_group, get_out_channels
from depth_pruning.pruning.width.units import UnitMatch, WidthUnit, match_label, output_split

if TYPE_CHECKING:
    from depth_pruning.pruner import DepthPruner
    from depth_pruning.pruning.width.edits import ChannelSeed


class HeadGeometry(NamedTuple):
    """Head counts and head width shared by one attention block's projections."""

    num_heads: int
    num_kv_heads: int
    head_dim: int
    heads_per_kv: int


def head_geometry(qkv_layers: list[Module], num_heads: dict[Module, int]) -> HeadGeometry | None:
    """The :class:`HeadGeometry` of the Q, K and V *qkv_layers*.

    *num_heads* holds each projection's head count. ``None`` when a
    projection has no head count, the projections' heads differ in width,
    or the query heads do not divide evenly among the key/value heads.
    """
    counts = [num_heads.get(layer, 0) for layer in qkv_layers]
    if not counts or min(counts) <= 0:
        return None
    pairs = list(zip(qkv_layers, counts))
    if any(layer.out_features % count for layer, count in pairs):
        return None
    head_dims = {layer.out_features // count for layer, count in pairs}
    if len(head_dims) != 1 or 0 in head_dims:
        return None
    most, fewest = max(counts), min(counts)
    if most % fewest:
        return None
    return HeadGeometry(most, fewest, head_dims.pop(), most // fewest)


def kv_imp_from_merged_imp(imp: torch.Tensor, geometry: HeadGeometry) -> torch.Tensor:
    """Per-KV-group importance from merged per-Q-channel ``imp``.

    MHA uses ``head_imp.mean`` then ``kv_imp.mean``.  GQA uses **sum**
    over each KV-group's channel slice (after pruning-aware scorer
    places K/V mass once per ``c_kv`` on the Q axis).
    """
    num_heads, num_kv_heads, head_dim, heads_per_kv = geometry
    if heads_per_kv == 1:
        head_imp = imp.view(num_heads, head_dim).mean(dim=1)
        return head_imp.view(num_kv_heads, heads_per_kv).mean(dim=1)

    ch_per_group = heads_per_kv * head_dim
    return torch.stack([
        imp[g * ch_per_group : (g + 1) * ch_per_group].sum()
        for g in range(num_kv_heads)
    ])


def _filter_shared_head_params(
    group: Group,
    head_dim: int,
    vdg: DependencyGraph,
) -> None:
    """Zero indices for modules whose parameters are shared across heads.

    A module is "shared" when its prunable channel count equals
    *head_dim* -- the same weight vector is broadcast to every head
    (e.g. Qwen3's ``q_norm`` / ``k_norm`` with shape ``[head_dim]``).
    Per-head modules (channels == ``N * head_dim``, ``N > 1``) and
    projections are left untouched.

    Modifies *group* **in-place**.
    """
    for i in range(len(group)):
        dep, idxs = group[i]
        if not idxs:
            continue
        mod = dep.target.module
        if vdg.is_out_channel_pruning_fn(dep.handler):
            ch = vdg.get_out_channels(mod)
        else:
            ch = vdg.get_in_channels(mod)
        if ch is not None and ch == head_dim:
            group[i] = (dep, [])


def _attention_channel_cascade(
    root_module: Module,
    pruning_fn,
    qkv_layers: list[Module],
    num_heads_dict: dict[Module, int],
    vdg: DependencyGraph,
    root_indices: tuple[int, ...],
) -> Group:
    """Build the cascade for planned whole-KV groups, preserving shared norms and GQA mappings.

    Q-space cascade indices can over-prune K/V under export, so their
    terminal indices are rebuilt explicitly.
    """
    geometry = head_geometry(qkv_layers, num_heads_dict)
    if geometry is None:
        raise InvalidWidthPlan("Attention head geometry changed")
    _, num_kv_heads, head_dim, heads_per_kv = geometry

    q_idxs = list(root_indices)

    prune_group = dependency_group(vdg, root_module, pruning_fn, q_idxs)
    _filter_shared_head_params(prune_group, head_dim, vdg)

    # For GQA, the cascade-derived K/V indices are wrong (Q-channels
    # propagate verbatim through ``aten.expand`` and over-prune K/V).
    # Compute kv_idxs explicitly and override the K/V terminal entries.
    # For MHA (heads_per_kv == 1) the cascade is already correct and
    # kv_idxs would equal q_idxs per head, so we skip the work entirely.
    if heads_per_kv > 1:
        head_indices = sorted(set(c // head_dim for c in q_idxs))
        selected = sorted(set(h // heads_per_kv for h in head_indices))
        kv_idxs = [
            c for g in selected
            for c in range(g * head_dim, (g + 1) * head_dim)
        ]
        for i in range(len(prune_group)):
            dep, _ = prune_group[i]
            mod = dep.target.module
            if (
                mod in num_heads_dict
                and num_heads_dict[mod] == num_kv_heads
                and vdg.is_out_channel_pruning_fn(dep.handler)
            ):
                prune_group[i] = (dep, kv_idxs)

    return prune_group


def _is_stale_head_literal(v: Any) -> bool:
    """Return True for int literals that might be stale head counts.

    Only bare ``int`` literals -- not ``SymInt``, ``float``, ``-1``,
    or ``1`` -- are considered stale.  ``-1`` and ``1`` are the
    export-time "infer" / "singleton" sentinels that are unaffected
    by head pruning.
    """
    return isinstance(v, int) and not isinstance(v, bool) and v not in (-1, 1)


def _has_literal_neg_one(items) -> bool:
    """Return True when *items* already contains a literal ``-1``."""
    return any(isinstance(x, int) and x == -1 for x in items)


def _same_size(a: Any, b: Any) -> bool:
    """Whether two shape entries can name one size; ``-1`` and symbolic sizes match any."""
    if isinstance(a, int) and isinstance(b, int) and -1 not in (a, b):
        return a == b
    return True


def _merges_repeat_dims(view: Node, expanded: list) -> bool:
    """Whether a 4-D *view* of a 5-D expand merges dimensions 1 and 2, as ``repeat_kv`` does."""
    merged = list(view.args[1])
    heads, repeats = expanded[1:3]
    if all(isinstance(v, int) and v != -1 for v in (merged[1], heads, repeats)) \
            and merged[1] != heads * repeats:
        return False
    return _same_size(merged[0], expanded[0]) and all(map(_same_size, merged[2:], expanded[3:]))


def patch_gqa_expand_reshape(graph: Graph) -> bool:
    """Patch the ``repeat_kv`` literals that attention head pruning makes stale.

    Hugging Face's ``repeat_kv`` exports as a 5-D ``aten.expand.default``
    whose result a 4-D ``aten.reshape.default`` / ``aten.view.default``
    merges on dimensions 1 and 2::

        expand(x, [batch, num_kv_heads, n_rep, seq, head_dim])
        reshape(expanded, [batch, num_kv_heads * n_rep, seq, head_dim])

    Both ``shape[1]`` entries are head counts baked in at export time.  The
    expand's becomes ``-1`` (keep the input size).  The reshape's becomes
    ``-1`` too, unless another entry is already ``-1`` (common with
    ``Dim.AUTO`` specialized batches): two ``-1`` entries are invalid, so the
    node becomes ``aten.flatten.using_ints(expanded, 1, 2)``, which merges
    the same dimensions without literals.

    Only these pairs are patched.  Every other view keeps its literals: in
    the ``[batch, seq, -1, head_dim]`` projection views of a static export,
    index 1 is the sequence length, not a head count.  A symbolic trace
    has no ATen nodes, so it is never patched.

    Returns True if any node was patched.
    """
    patched = False
    try:
        expand_target = torch.ops.aten.expand.default
        reshape_targets = (
            torch.ops.aten.reshape.default,
            torch.ops.aten.view.default,
        )
        flatten_target = torch.ops.aten.flatten.using_ints
    except AttributeError:
        return False

    def shape_of(node: Node, rank: int) -> list | None:
        args = node.args
        if node.op == "call_function" and len(args) >= 2 \
                and isinstance(args[1], (list, tuple)) and len(args[1]) == rank:
            return list(args[1])
        return None

    for expand in graph.nodes:
        shape = shape_of(expand, 5) if expand.target is expand_target else None
        if shape is None:
            continue
        views = [user for user in expand.users
                 if user.target in reshape_targets and user.args[0] is expand
                 and shape_of(user, 4) is not None and _merges_repeat_dims(user, shape)]
        if not views:
            continue
        if _is_stale_head_literal(shape[1]):
            shape[1] = -1
            expand.args = (expand.args[0], shape)
            patched = True
        for view in views:
            merged = shape_of(view, 4)
            if not _is_stale_head_literal(merged[1]):
                continue
            if _has_literal_neg_one(merged[2:]):
                view.target = flatten_target
                view.args = (expand, 1, 2)
            else:
                merged[1] = -1
                view.args = (expand, merged)
            patched = True

    return patched


def _sizes(sizes: tuple[int, ...]) -> str:
    return " × ".join(map(str, sizes))


class HeadUnit(WidthUnit):
    """Whole KV groups: a key/value head and the query heads that share it.

    A match's ``data`` holds each member's head width, which :meth:`check`
    reads from the graph when the pruner is built. *num_heads* declares
    head counts by member name, as the declaration names its members, or
    as a callable that returns them for the matched parent module. A
    declared count serves a member whose split into heads the graph does
    not show, and must agree with the split where the graph shows one. A
    member as wide as the head width its siblings show has one head, whose
    view (1 × head width) splits nothing.
    The unit governs its members' output channels, as every unit does by
    default, so a cascade that reaches Q/K/V, such as the output
    projection's, is planned in KV groups.
    """

    name = "heads"
    default_scorer = HeadScorer()

    def __init__(self, num_heads: Mapping[str, int] | Callable[[Module], Mapping[str, int]] | None = None):
        self.num_heads = num_heads

    def _declared_counts(self, pruner: DepthPruner, match: UnitMatch) -> dict[str, int]:
        """The declared head counts of *match*'s members, by full name."""
        counts = self.num_heads
        if counts is None:
            return {}
        if callable(counts):
            counts = counts(pruner.name_to_module[match.parent]) or {}
        prefix = f"{match.parent}." if match.parent else ""
        full = {name[len(prefix):]: name for name in match.members}
        unknown = sorted(set(counts) - set(full))
        if unknown:
            raise ValueError(f"{match_label(match)}: HeadUnit(num_heads=...) counts the heads of "
                             f"{', '.join(unknown)}, which are not its members")
        return {full[member]: count for member, count in counts.items()}

    def check(self, pruner: DepthPruner, match: UnitMatch) -> tuple[int, ...]:
        """Each member's head width: the last size of the view that splits its output channels in two.

        A member without such a view needs a declared count, unless it is as
        wide as the one head width the other members show: a single
        key/value head is viewed as 1 × head width, which splits nothing. A
        declared count must give the width the view shows. Raises
        ``ValueError`` when neither gives a width, when they disagree, when
        a view splits a member's channels into more than heads of one width,
        when the members' heads differ in width, or when the query heads are
        not a multiple of the key/value heads.
        """
        label = match_label(match)
        declared = self._declared_counts(pruner, match)
        widths: list[int | None] = []
        for name in match.members:
            width = get_out_channels(None, pruner.name_to_module[name])
            count = declared.get(name)
            split = output_split(pruner, name)
            sizes = None if split is None else split[1]
            if sizes is not None and len(sizes) != 2:
                raise ValueError(f"{label}: a view splits the output channels of {name} into {_sizes(sizes)}, "
                                 "not into heads of one width")
            if count is not None:
                if count <= 0 or not width or width % count:
                    raise ValueError(f"{label}: {count} heads do not divide the {width} output channels of {name}")
                head_width = width // count
                if sizes is not None and sizes[1] != head_width:
                    raise ValueError(f"{label}: {name} is declared with {count} heads of {head_width} channels, "
                                     f"but a view splits its output channels into {_sizes(sizes)}")
            elif split is None:
                head_width = None
            elif sizes is None:
                raise ValueError(f"{label}: the graph does not show the shapes of the view after {name}; "
                                 "declare its head count with HeadUnit(num_heads=...)")
            else:
                head_width = sizes[1]
            widths.append(head_width)
        shown = set(widths) - {None}
        for i, name in enumerate(match.members):
            if widths[i] is None:
                width = get_out_channels(None, pruner.name_to_module[name])
                if shown != {width}:
                    raise ValueError(f"{label}: no view splits the output channels of {name} into heads; "
                                     "declare its head count with HeadUnit(num_heads=...)")
                widths[i] = width
        if len(set(widths)) != 1:
            raise ValueError(f"{label}: the heads of its members differ in width ("
                             + ", ".join(f"{name}: {w}" for name, w in zip(match.members, widths)) + ")")
        counts = [get_out_channels(None, pruner.name_to_module[name]) // w for name, w in zip(match.members, widths)]
        if max(counts) % min(counts):
            raise ValueError(f"{label}: its {max(counts)} query heads are not a multiple of its "
                             f"{min(counts)} key/value heads")
        return tuple(widths)

    def representative(self, pruner: DepthPruner, match: UnitMatch) -> str:
        """The member with the most live heads, then the widest, then the first declared: the query projection."""
        rows = self._members(pruner, match)
        if not rows:
            return match.members[0]
        return max(rows, key=lambda row: (row[3], row[2]))[0]

    @staticmethod
    def _members(pruner: DepthPruner, match: UnitMatch) -> list[tuple[str, Module, int, int]]:
        """Each live member's name, module, live width and live head count.

        The count is the width over the member's head width, or 0 when that
        does not divide. A member that a prune deleted is left out, so a
        deleted block has no members.
        """
        rows = []
        for name, head_width in zip(match.members, match.data):
            module = pruner.name_to_module.get(name)
            if module is None:
                continue
            width = get_out_channels(None, module)
            count = width // head_width if head_width and width and width % head_width == 0 else 0
            rows.append((name, module, width, count))
        return rows

    def head_counts(self, pruner: DepthPruner, match: UnitMatch) -> dict[Module, int]:
        """Each member's live head count, by module."""
        return {module: count for _, module, _, count in self._members(pruner, match)}

    def geometry(self, pruner: DepthPruner, match: UnitMatch) -> HeadGeometry | None:
        """The live :class:`HeadGeometry` of the match, or ``None`` when its heads are inconsistent."""
        counts = self.head_counts(pruner, match)
        return head_geometry(list(counts), counts)

    def select(self, pruner: DepthPruner, match: UnitMatch, scores: torch.Tensor,
               n: int) -> tuple[int, ...] | None:
        """The query channels of the lowest-scoring whole KV groups.

        ``None`` when the heads are inconsistent, or *n* is not a whole
        number of KV groups below their count.
        """
        geometry = self.geometry(pruner, match)
        if geometry is None or n <= 0:
            return None
        group_width = geometry.heads_per_kv * geometry.head_dim
        n_kv_groups, remainder = divmod(n, group_width)
        if remainder or n_kv_groups >= geometry.num_kv_heads:
            return None
        width = geometry.num_heads * geometry.head_dim
        if scores.numel() != width:
            raise InvalidWidthPlan(f"Expected {width} finite channel scores")
        kv_imp = kv_imp_from_merged_imp(scores, geometry)
        _, kv_group_indices = torch.topk(kv_imp, n_kv_groups, largest=False)
        # A KV group's query heads, and so its query channels, are contiguous.
        return tuple(
            c for g in sorted(kv_group_indices.tolist())
            for c in range(g * group_width, (g + 1) * group_width)
        )

    def layout(self, pruner: DepthPruner, match: UnitMatch) -> tuple:
        """Each member's name, live head count and width."""
        return tuple((name, count, width) for name, _, width, count in self._members(pruner, match))

    def cascade(self, pruner: DepthPruner, match: UnitMatch, seed: ChannelSeed) -> Group:
        """The cascade that removes the seed's KV groups, keeping shared norms and GQA key/value indices."""
        if seed.unit.layout != self.layout(pruner, match):
            raise InvalidWidthPlan("Attention head geometry changed")
        dg = pruner.dep_graph
        module = pruner.name_to_module[seed.module]
        handler = getattr(dg.get_pruner_of_module(module), f"prune_{seed.direction}_channels")
        counts = self.head_counts(pruner, match)
        return _attention_channel_cascade(module, handler, list(counts), counts, dg, seed.indices)

    def after_edit(self, pruner: DepthPruner, match: UnitMatch, seed: ChannelSeed) -> None:
        """Repair the head counts that export baked into the graph."""
        pruner._graph_builder.patch_graph(patch_gqa_expand_reshape)
