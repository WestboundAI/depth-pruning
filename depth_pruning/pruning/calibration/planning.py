# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""Measurement planning: where calibration observes activations.

Before calibration runs, these planners choose the module inputs and
outputs to observe, without installing hooks or reading importance.
:func:`resolve_width_activation_frontier` finds where a width cascade's
channels can be observed, :func:`plan_module_activation_site` resolves a
module's observable boundary, and :class:`ActivationMeasurementPlan`
collects every group's depth boundaries (:class:`DepthMeasurementPlan`)
and width sites (:class:`ActivationSite`).
:func:`plan_activation_measurements` builds that plan from the
measurements each root plans for itself, and refuses groups that can
prune in the addition regime unless the scorer supports them.
:func:`plan_width_sites` plans the width sites alone, for a calibration
that fills a width scorer without a depth scorer.
:func:`channel_choice_boundary` says at which depth boundaries a width
scorer that chooses kept sets is measured too.
"""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Iterable
from dataclasses import dataclass, field
from numbers import Integral
from typing import TYPE_CHECKING, Any, Literal

from torch import nn
from torch.nn import Module
from torch_pruning import _helpers
from torch_pruning.dependency import Group

from depth_pruning.graph.chain_walk import innermost_stack_fqn
from depth_pruning.graph.dependency import governing_unit
from depth_pruning.graph.merge_handlers import is_merge_target
from depth_pruning.graph.ops import MULTIPLICATION_TARGETS, data_inputs
from depth_pruning.graph.rewrite.branches import readers_of
from depth_pruning.pruning.regime import PruneRegime

if TYPE_CHECKING:
    from depth_pruning.errors import MissingMeasurements
    from depth_pruning.pruning.roots.base import RootSpec


def merge_target_after_chain(
    group_builder,
    root_name: str,
    op_names: list[str],
) -> Any | None:
    """Return the FX merge op consuming the pruned chain terminal, if any.

    What only hands the terminal's values on, such as an identity layer, may lie between.
    A branch may feed several merges. A product is returned only when they
    all multiply by the branch: another merge drops it or reads it as zero,
    and the two disagree about what the removal leaves.
    """
    last_name = op_names[-1] if op_names else root_name
    node = group_builder.get_node(last_name)
    if node is None:
        return None
    merges = [user.target for user, _ in readers_of(node, group_builder.classifier)
              if user.op == "call_function" and is_merge_target(user.target)]
    return next((target for target in merges if target not in MULTIPLICATION_TARGETS), next(iter(merges), None))


@dataclass(frozen=True)
class ChainHookSites:
    """Forward-hook locations for one pruning group bypass chain."""

    group_key: str
    root_module: nn.Module
    x_module: nn.Module
    y_module: nn.Module
    is_full_branch: bool


@dataclass(frozen=True)
class WidthFrontierSite:
    """An observation site mapping local input or output channels to root indices."""
    group_entry: int
    module: nn.Module
    kind: Literal["input", "output"]
    local_idxs: tuple[int, ...]
    root_idxs: tuple[int, ...]
    channel_count: int | None


def resolve_width_activation_frontier(group, dg=None) -> tuple[WidthFrontierSite, ...] | None:
    """Find terminal input operations, with material-output fallback.

    Vertices preserve pruning-operation identity: aliased input/output handlers
    propagate through BN and elementwise ops, while dense Conv/Linear input
    operations stay separate from output operations. The sites define an
    additive width heuristic, not necessarily disjoint numerical effects.

    Each edge carries a local index and its root lineage. Backward structural
    dependencies are never followed forward through an unrelated operation.
    Every terminal route must have one unambiguous observable boundary. Missing
    mappings, cycles, or an output fallback overlapping a selected downstream
    measurement return ``None`` rather than an incomplete frontier.

    ``group`` must be a TP Group with a dependency graph (or pass ``dg``).
    Partial root domains are supported; scores follow the root entry's order.
    Synthetic terminal merges without an observable merged boundary may be
    unresolvable. TP versions that omit model-output uses cannot identify an
    additional returned use of a tensor that also has internal consumers.
    """
    dg = dg if dg is not None else getattr(group, "_DG", None)
    if dg is None or len(group) == 0:
        return None
    roots = tuple(group[0].idxs)
    if not roots or any(not isinstance(r, Integral) or r < 0 for r in roots):
        return None
    if len(set(roots)) != len(roots):
        return None
    root_set = set(roots)
    # Use the model's modules, not synthetic TP modules or raw parameters.
    material = set(dg.model.modules())
    operations = {}
    atoms = set()
    by_entry = defaultdict(set)
    input_sites = set()
    output_sites = set()
    for i, item in enumerate(group):
        op = (item.dep.target, item.dep.handler)
        if op in operations:
            return None  # TP normally merges these; don't guess at lineage.
        operations[op] = i
        lineage = getattr(item, "root_idxs", None)
        if lineage is None or len(lineage) != len(item.idxs):
            return None
        local_roots = {}
        for local, root in zip(item.idxs, lineage):
            if (not isinstance(local, Integral) or local < 0
                    or not isinstance(root, Integral) or root not in root_set):
                return None
            if local in local_roots and local_roots[local] != root:
                return None
            local_roots[local] = root
            atom = (i, int(local), int(root))
            atoms.add(atom)
            by_entry[i].add(atom)
        node, handler = op
        if node.module not in material:
            continue
        if dg.is_in_channel_pruning_fn(handler):
            count = dg.get_in_channels(node)
            if count is not None:
                if any(local >= count for local in item.idxs):
                    return None
                input_sites.update(by_entry[i])
        if dg.is_out_channel_pruning_fn(handler):
            count = dg.get_out_channels(node)
            if count is not None and any(local >= count for local in item.idxs):
                return None
            output_sites.update(by_entry[i])

    forward, backward = defaultdict(set), defaultdict(set)
    for (node, handler), i in operations.items():
        for dep in node.dependencies:
            child_op = (dep.target, dep.handler)
            if (dep.target is node or dep.target not in node.outputs
                    or not dep.is_triggered_by(handler) or child_op not in operations):
                continue
            child_entry = operations[child_op]
            for atom in by_entry[i]:
                mapped = [_helpers._HybridIndex(idx=atom[1], root_idx=atom[2])]
                for mapping in dep.index_mapping:
                    if mapping is not None:
                        mapped = mapping(mapped)
                for index in mapped:
                    child = (child_entry, index.idx, index.root_idx)
                    if child not in atoms:
                        return None
                    forward[atom].add(child)
                    backward[child].add(atom)

    # A module reused at several execution sites can make TP's module graph
    # cyclic. Do not silently choose an arbitrary boundary in such a graph.
    degree = {atom: len(backward[atom]) for atom in atoms}
    ready = deque(atom for atom, n in degree.items() if n == 0)
    order = []
    while ready:
        atom = ready.popleft()
        order.append(atom)
        for child in forward[atom]:
            degree[child] -= 1
            if degree[child] == 0:
                ready.append(child)
    if len(order) != len(atoms):
        return None

    # Carry the most recent input candidate along each route; if there is no
    # input candidate, carry the most recent material output as fallback.
    nearest_in, nearest_out = {}, {}
    for atom in order:
        parents = backward[atom]
        nearest_in[atom] = ({atom} if atom in input_sites else
                            set().union(*(nearest_in[p] for p in parents)))
        nearest_out[atom] = ({atom} if atom in output_sites else
                             set().union(*(nearest_out[p] for p in parents)))

    chosen = {}
    for atom in order:
        if forward[atom]:
            continue
        candidates = nearest_in[atom] or nearest_out[atom]
        if len(candidates) != 1:
            return None
        site = next(iter(candidates))
        chosen[site] = "input" if nearest_in[atom] else "output"
    if {a[2] for a in chosen} != root_set:
        return None

    # A fallback for an unobservable side branch must not reuse a boundary
    # whose gradient already includes another selected downstream boundary.
    ancestors = {}
    for atom in order:
        ancestors[atom] = set().union(*(ancestors[p] for p in backward[atom]))
        if atom in chosen:
            if ancestors[atom]:
                return None
            ancestors[atom].add(atom)

    grouped = defaultdict(list)
    for (i, local, root), kind in sorted(chosen.items()):
        grouped[i, kind].append((local, root))
    return tuple(
        WidthFrontierSite(i, group[i].dep.target.module, kind,
                          tuple(p[0] for p in pairs), tuple(p[1] for p in pairs),
                          (dg.get_in_channels(group[i].dep.target) if kind == "input"
                           else dg.get_out_channels(group[i].dep.target)))
        for (i, kind), pairs in grouped.items()
    )


@dataclass(frozen=True)
class ActivationSite:
    """One physical observation boundary, shared across candidate plans.

    A module site uses its input/output hook. An FX site observes ``node_name``;
    ``consumers`` makes it an input edge restricted to those execution sites.
    ``module`` also identifies the channel-score store for an inlined module;
    a site without one keeps its width channel scores under ``node_name``.
    """

    module: Module | None
    kind: Literal["input", "output"]
    node_name: str | None = None
    consumers: tuple[str, ...] = ()


@dataclass(frozen=True)
class DepthMeasurementPlan:
    """Observation sites for estimating the effect of removing one group.

    ``x`` and ``y`` bound the computation to remove or bypass. The regime
    is ``None`` for a residual boundary. A width edit can use channel costs
    from a single ``width_cost_site`` or from the root's width cascade.
    """

    key: str
    root_spec: Any
    x: ActivationSite
    y: ActivationSite
    needs_width: bool
    full_branch: bool = False
    merge_target: Any = None
    residual: bool = False
    replacement: Any = None
    regime: PruneRegime | None = None
    width_cost_site: ActivationSite | None = None


@dataclass
class ActivationMeasurementPlan:
    """Depth and width sites discovered from graph structure before scoring."""

    depth: dict[str, DepthMeasurementPlan] = field(default_factory=dict)
    width_sites: set[ActivationSite] = field(default_factory=set)
    width_groups: dict[str, tuple[Group, ...]] = field(default_factory=dict)
    unsupported: dict[str, str] = field(default_factory=dict)
    #: The error of each unsupported group that only lacks gradients or a calibration of the width scorer.
    missing: dict[str, MissingMeasurements] = field(default_factory=dict)

    @property
    def sites(self) -> set[ActivationSite]:
        """Union of width/depth boundaries for supported candidates."""
        result = set(self.width_sites)
        for key, depth in self.depth.items():
            if key not in self.unsupported:
                result.update((depth.x, depth.y))
        return result


def plan_module_activation_site(pruner, module: Module, kind: str) -> ActivationSite:
    """Resolve a module hook or an observable boundary of its inlined FX scope.

    Reject ambiguous module reuse and multi-input/output scopes rather than
    attaching a hook to a module whose forward never executes.
    """
    gm = pruner._fx_graph
    name = pruner.module_to_name[module]
    calls = pruner.group_builder.call_sites(name)
    if len(calls) == 1:
        return ActivationSite(module, kind)
    if len(calls) > 1:
        raise ValueError(f"Module {name!r} has multiple execution sites")
    scope = {n for n in gm.graph.nodes if innermost_stack_fqn(n) == name}
    if not scope:
        raise ValueError(f"No executable boundary for module {name!r}")
    if kind == "output":
        terminals = [n for n in scope if any(u not in scope for u in n.users)]
        if len(terminals) != 1:
            raise ValueError(f"Ambiguous output boundary for inlined module {name!r}")
        return ActivationSite(module, kind, terminals[0].name)
    inputs = {p for n in scope for p in data_inputs(n)
              if p not in scope and p.op != "get_attr"}
    if len(inputs) != 1:
        raise ValueError(f"Ambiguous input boundary for inlined module {name!r}")
    source = next(iter(inputs))
    consumers = tuple(n.name for n in gm.graph.nodes if n in scope and source in n.all_input_nodes)
    return ActivationSite(module, kind, source.name, consumers)


def fx_activation_site(pruner, name: str) -> ActivationSite:
    """Choose a module hook for a unique call or an FX probe for a specific value."""
    node = pruner.group_builder.node_named(name)
    if node is None:
        raise ValueError(f"Missing FX measurement node {name!r}")
    if node.op == "call_module":
        module = pruner._fx_graph.get_submodule(node.target)
        if len(pruner.group_builder.call_sites(node.target)) == 1:
            return ActivationSite(module, "output")
        # The FX name identifies the exact invocation of a reused module.
        return ActivationSite(module, "output", name)
    return ActivationSite(None, "output", name)


def plan_width_measurements(pruner, groups) -> set[ActivationSite]:
    """Resolve and deduplicate required width sites before calibration.

    The unit scorer of each cascade's governing unit, or the pruner's
    channel scorer when no declared unit governs it, says where its
    channels are observed.
    """
    result = set()
    for group in groups:
        governed = governing_unit(pruner, group)
        match = governed[0] if governed is not None else None
        result.update(pruner.unit_scorer(match).measurement_sites(pruner, match, group))
    return result


def plan_chain_measurement(rs, chain: ChainHookSites | None) -> DepthMeasurementPlan:
    """Depth boundaries of a chain root, from its X and Y hook sites.

    Width is measured too when the root changes dimensions and its regime
    keeps the chain's path. Raises ``ValueError`` when *chain* is ``None``.
    """
    if chain is None:
        raise ValueError("No unambiguous depth boundary")
    pruner = rs.pruner
    regime = rs.detect_regime()
    needs_width = rs.is_dimension_changing and regime is not PruneRegime.FULL_BRANCH
    merge = None
    if chain.is_full_branch:
        merge = merge_target_after_chain(
            pruner.group_builder, chain.group_key, getattr(rs, "op_subtree_names", []),
        )
    return DepthMeasurementPlan(
        chain.group_key, rs,
        plan_module_activation_site(pruner, chain.x_module, "input"),
        plan_module_activation_site(pruner, chain.y_module, "output"),
        needs_width, chain.is_full_branch, merge, regime=regime,
    )


def root_width_sites(pruner, rs: RootSpec) -> tuple[tuple[Group, ...], set[ActivationSite]]:
    """The cascades that the width selection of *rs* reads, and where calibration observes their channels.

    Raises ``ValueError`` with the reason when a cascade cannot be built
    or observed.
    """
    try:
        cascades = rs.width_measurement_groups()
        sites = plan_width_measurements(pruner, cascades)
    except ValueError:
        raise
    except Exception as exc:
        # Torch-Pruning cannot map every graph, e.g. a slice without
        # a start index; such a group is unsupported, not fatal.
        raise ValueError(
            f"Torch-Pruning cannot build the width cascade: "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    return cascades, sites


def _addition_refusal(scorer, rs: RootSpec) -> str | None:
    """Why the depth scorer *scorer* ranks no prune of *rs* in the addition regime, or ``None``."""
    if PruneRegime.ADDITION not in rs.regimes:
        return None
    if not getattr(scorer, "supports_addition_groups", False):
        return "Scorer does not support generalized addition groups"
    if rs.is_dimension_changing and not getattr(scorer, "supports_addition_width", False):
        return "Scorer does not support width-aligned additions"
    return None


def channel_choice_boundary(depth: DepthMeasurementPlan | None) -> bool:
    """Check whether the width scorer can choose the retained channels as a set.

    The retained channels on the wider side align with the narrower side
    in order. Whole-branch removal bypasses this selection.
    """
    return (depth is not None and depth.needs_width and not depth.full_branch
            and depth.root_spec.offers_channel_choice)


def plan_activation_measurements(pruner, roots: Iterable[RootSpec], scorer=None) -> ActivationMeasurementPlan:
    """Plan depth and width observations across *roots* without installing hooks.

    Use the pruner's depth scorer by default. Skip measurements for
    addition groups the scorer rejects.
    """
    scorer = pruner.depth_importance if scorer is None else scorer
    plan = ActivationMeasurementPlan()
    for rs in roots:
        key = rs.measurement_key
        try:
            refusal = _addition_refusal(scorer, rs)
            if refusal:
                raise ValueError(refusal)
            depth = rs.depth_measurement()
            if depth is None:
                continue
            key = depth.key
            plan.depth[key] = depth
            if depth.needs_width:
                cascades, sites = root_width_sites(pruner, depth.root_spec)
                if depth.width_cost_site is not None:
                    sites.add(depth.width_cost_site)
                plan.width_groups[key] = cascades
                plan.width_sites.update(sites)
        except ValueError as exc:
            plan.unsupported[key] = str(exc)
    return plan


def plan_width_sites(
    pruner, roots: Iterable[RootSpec], scorer=None,
) -> tuple[set[ActivationSite], dict[str, str], dict[str, DepthMeasurementPlan]]:
    """Plan a width-only calibration: the width sites of every root whose prune selects channels.

    Returns the sites, then by measurement key the reason a root's sites
    cannot be planned, then by measurement key the boundaries where a
    width scorer may choose the kept set
    (:func:`channel_choice_boundary`). A root that *scorer*, by default
    the pruner's depth scorer, refuses in the addition regime is among the
    unplanned: no ranking selects its channels. No depth score is planned.
    """
    scorer = pruner.depth_importance if scorer is None else scorer
    sites: set[ActivationSite] = set()
    unsupported: dict[str, str] = {}
    boundaries: dict[str, DepthMeasurementPlan] = {}
    for rs in roots:
        try:
            refusal = _addition_refusal(scorer, rs)
            if refusal:
                raise ValueError(refusal)
            if not rs.needs_width_selection(rs.detect_regime()):
                continue
            sites.update(root_width_sites(pruner, rs)[1])
        except ValueError as exc:
            unsupported[rs.measurement_key] = str(exc)
            continue
        if rs.offers_channel_choice:
            try:
                depth = rs.depth_measurement()
            except ValueError:
                continue   # no boundary to measure: the root's lowest-scoring channels go
            if channel_choice_boundary(depth):
                boundaries[depth.key] = depth
    return sites, unsupported, boundaries
