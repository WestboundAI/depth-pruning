# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""Custom roots: declared modules pruned as one group, through the region they span.

A :class:`CustomRootSpec` is one match of a custom-root declaration
(:class:`depth_pruning.custom.declaration.CustomRoot`). Discovery finds the
region that the match's members span
(:func:`depth_pruning.custom.region.find_module_region`), and rejects the
match, with a reason in ``pruner.custom_root_diagnostics``, when they span
none or a module of it is excluded.

The prune replaces the region's exit by its entry (``WIDTH_PARTIAL``),
after a width edit that narrows the members to the entry's width when they
are wider: the match's width unit plans that edit. Once the exit feeds
nothing but one addition, as after the output projection's own prune, the
addition loses it instead (``FULL_BRANCH``). These are the regimes of
transform roots, so every scorer that knows them scores a custom root.
Calibration measures the bypass at the region's own entry and exit, and a
full branch at its addition.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING

from torch.fx import Node
from torch.nn import Module
from torch_pruning.dependency import Group

from depth_pruning.custom.region import ModuleRegion, find_module_region
from depth_pruning.errors import InvalidWidthPlan
from depth_pruning.graph.dependency import get_out_channels
from depth_pruning.graph.merge_handlers import ElementWiseHandler, get_handler_for_target
from depth_pruning.graph.ops import ADDITION_TARGETS, broadcast_axes, is_runtime_assertion
from depth_pruning.graph.rewrite import delete
from depth_pruning.pruning.calibration.planning import DepthMeasurementPlan, fx_activation_site
from depth_pruning.pruning.eligibility import contains_excluded_keyword
from depth_pruning.pruning.regime import PruneRegime
from depth_pruning.pruning.roots.base import (
    CustomRootRejection, RootSpec, _flags, _listing, _member_region, _rewrite_violation,
    build_out_channel_cascade, graph_discovery_key,
)
from depth_pruning.pruning.width.edits import ChannelSeed, unit_seed
from depth_pruning.pruning.width.plans import TransformWidthPlan, TransformWidthPlanType, UnitWidthPlan
from depth_pruning.pruning.width.units import UnitMatch, WidthUnit, match_label, plan_cascade_width

if TYPE_CHECKING:
    from collections.abc import Hashable, Iterator

    from depth_pruning.pruner import DepthPruner
    from depth_pruning.pruning.width.plans import WidthPlan


def _in_channels(module: Module | None) -> int | None:
    """A Linear's or a convolution's input width, or ``None`` for any other module."""
    for attr in ("in_channels", "in_features"):
        value = getattr(module, attr, None)
        if value is not None:
            return value
    return None


def _merge_after(exit_node: Node) -> tuple[Node, Node, ElementWiseHandler] | None:
    """The one addition that *exit_node* feeds, when nothing else reads it and the addition can lose it.

    An addition that broadcasts its other operand keeps the region's path: a
    shift per channel is no shortcut around the region.
    """
    users = [user for user in exit_node.users if not is_runtime_assertion(user)]
    if len(users) != 1:
        return None
    (merge,) = users
    if merge.op != "call_function" or merge.target not in ADDITION_TARGETS:
        return None
    handler = get_handler_for_target(merge.target)
    if not isinstance(handler, ElementWiseHandler) or not handler.can_detach_input(merge, exit_node):
        return None
    if any(broadcast_axes(merge, operand) for operand in merge.args if operand is not exit_node):
        return None
    return merge, exit_node, handler


def _excluded(pruner: DepthPruner, match: UnitMatch, region: ModuleRegion) -> str | None:
    """Why a member, or a module the region removes with them, is excluded, or ``None``."""
    for name in (*match.members, *region.coupled, *region.scopes):
        module = pruner.name_to_module.get(name)
        if (module is not None and module in pruner.excluded_modules) or contains_excluded_keyword(pruner, name):
            return f"{name} is excluded"
    return None


class CustomRootSpec(RootSpec):
    """One match of a custom-root declaration: its members, the unit that cuts them, and their region.

    The member that the width unit names its representative stands for the
    group: its output channels seed the width and depth cascades, and its
    output width against the entry's says whether the bypass changes width.
    """

    kind = "custom"
    regimes = frozenset({PruneRegime.FULL_BRANCH, PruneRegime.WIDTH_PARTIAL})
    claims_members = True
    validate_forward = True

    def __init__(self, pruner: DepthPruner, match: UnitMatch, unit: WidthUnit, module_region: ModuleRegion):
        self.pruner = pruner
        self.match = match
        self.unit = unit
        self.module_region = module_region
        self.representative = unit.representative(pruner, match)
        self.op_subtree_names: list[str] = [
            *(name for name in match.members if name != self.representative), *module_region.coupled]
        self.coupled_scope_fqns: frozenset[str] = frozenset(module_region.scopes)

    # Discovery

    @classmethod
    def _bindings(cls, pruner: DepthPruner) -> list:
        return [binding for binding in pruner.custom_root_bindings if binding.kind is cls]

    @classmethod
    def discovery_key(cls, pruner: DepthPruner, claimed: frozenset[str]) -> Hashable:
        """Cache matches only while the graph and earlier group claims are unchanged."""
        return graph_discovery_key(pruner, claimed)

    @classmethod
    def discover(cls, pruner: DepthPruner, *, claimed: frozenset[str] = frozenset()) -> list[RootSpec]:
        """One root per declared match whose members span a region.

        A match is skipped when a prune deleted its members or a coarser
        group, such as an addition, claimed one of them. It is rejected, with
        a :class:`~depth_pruning.pruning.roots.base.CustomRootRejection` in
        ``pruner.custom_root_diagnostics``, when its members span no region
        or a module the region removes is excluded. Either way its members
        never become transform roots, and its unit still governs them.
        """
        gm = pruner._fx_graph
        classifier = pruner.group_builder.classifier

        def scope_nodes(fqn: str):
            return classifier.scope_nodes(gm.graph, fqn)

        roots: list[RootSpec] = []
        rejected: list[CustomRootRejection] = []
        names: set[str] = set()
        for binding in cls._bindings(pruner):
            names.add(binding.name)
            for match, unit, _ in binding.units:
                if not any(name in pruner.name_to_module for name in match.members):
                    continue
                if not claimed.isdisjoint(match.members):
                    continue
                region = find_module_region(gm, match.members, classifier.is_transform_fqn, scope_nodes=scope_nodes)
                reason = region if isinstance(region, str) else _excluded(pruner, match, region)
                if reason is not None:
                    rejected.append(CustomRootRejection(match.name, match.members, f"{match_label(match)}: {reason}"))
                    continue
                roots.append(cls(pruner, match, unit, region))
        pruner.custom_root_diagnostics = [
            *(entry for entry in pruner.custom_root_diagnostics if entry.name not in names), *rejected]
        return roots

    # RootSpec interface

    def get_module(self) -> Module:
        """Look up the representative member on the current model."""
        return self.pruner.name_to_module[self.representative]

    @property
    def member_names(self) -> frozenset[str]:
        """Return the declared members, coupled modules and inlined scopes as a set."""
        return frozenset((self.representative, *self.op_subtree_names, *self.coupled_scope_fqns))

    @property
    def label(self) -> str:
        """Identify the declaration and its parent module for diagnostics."""
        return match_label(self.match)

    @property
    def key(self) -> Hashable:
        """Identify a match by its member paths, independent of declaration order."""
        return tuple(sorted(self.match.members))

    @property
    def depth_partition_root(self) -> Module:
        """Use the representative's output channels to seed depth scoring."""
        return self.get_module()

    def build_d_cascade(self) -> Group | None:
        """The representative's out-channel cascade, or ``None`` when it does not reach every member."""
        cascade = build_out_channel_cascade(self.pruner.dep_graph, self.get_module())
        if cascade is None:
            return None
        reached = {self.pruner.module_to_name.get(dep.target.module) for dep, _ in cascade}
        return cascade if reached.issuperset(self.match.members) else None

    def _entry_width(self) -> int | None:
        """The width of the value the members read: the input width of a member that reads it."""
        entry = self.module_region.entry
        for call in self.module_region.calls:
            if entry in call.all_input_nodes:
                width = _in_channels(self.pruner.name_to_module.get(call.target))
                if width is not None:
                    return width
        return None

    def _widths(self) -> tuple[int | None, int | None]:
        """The representative's live output width and the entry's width."""
        return get_out_channels(None, self.get_module()), self._entry_width()

    @property
    def is_dimension_changing(self) -> bool:
        """Whether the known entry and representative output widths differ."""
        out, entry = self._widths()
        return out is not None and entry is not None and out != entry

    def width_bounds(self) -> tuple[int, int]:
        """Return the entry width followed by the representative output width."""
        out, entry = self._widths()
        return entry, out

    @property
    def offers_channel_choice(self) -> bool:
        """Whether the width scorer can choose a set of channels independently of the declared unit."""
        return not self.unit.governs(self.pruner, self.match, self.representative, "out")

    def plan_width(self, scorer, *, refresh=False) -> WidthPlan | None:
        """Narrow the representative to the entry's width, in the match's width unit.

        The entry's channels take the places of the kept ones, in order. So
        where single channels are cut, the width scorer is offered the choice
        of the kept set. Raises ``InvalidWidthPlan`` when the representative
        is the narrower: a bypass cannot widen it.
        """
        out, entry = self._widths()
        if out is None or entry is None or out == entry:
            return None
        if out < entry:
            raise InvalidWidthPlan(f"{self.label}: {self.representative} has {out} output channels, fewer than "
                                   f"the {entry} its region reads, and a bypass cannot widen it")
        module = self.get_module()
        cascade = build_out_channel_cascade(self.pruner.dep_graph, module)
        return plan_cascade_width(self.pruner, module, cascade, out, out - entry, scorer, root_spec=self, side="out")

    def width_measurement_groups(self) -> tuple[Group, ...]:
        """Return the dependency group seeded at the representative's output."""
        cascade = build_out_channel_cascade(self.pruner.dep_graph, self.get_module())
        if cascade is None:
            raise ValueError(f"No width cascade for {self.label}")
        return (cascade,)

    def width_seeds(self, plan: WidthPlan | None, regime: PruneRegime) -> Iterator[ChannelSeed]:
        """Yield the representative output channels affected by a width plan. Full branches need no seed."""
        if regime is PruneRegime.FULL_BRANCH or plan is None:
            return
        if isinstance(plan, UnitWidthPlan):
            yield unit_seed(self.pruner, plan, "out")
        elif isinstance(plan, TransformWidthPlan) and plan.plan_type is TransformWidthPlanType.DIRECT:
            yield ChannelSeed(self.representative, "out", tuple(plan.root_indices.tolist()))
        else:
            raise TypeError(f"Unsupported width plan for {type(self).__name__}: {type(plan).__name__}")

    def region(self) -> tuple[tuple, tuple[str, ...]]:
        """The members, their widths and unit layout, the region's entry and exit, and the exit's users."""
        p, r = self.pruner, self.module_region
        widths = tuple((name, _in_channels(module), get_out_channels(None, module))
                       for name in self.match.members if (module := p.name_to_module.get(name)) is not None)
        dimensions = (r.entry.name, r.exit.name, widths, self.unit.layout(p, self.match))
        return _member_region(self, dimensions, tuple(user.name for user in r.exit.users))

    def describe(self, decision=None) -> list[str]:
        """Describe the match, width unit, region boundaries and consumers."""
        r = self.module_region
        scorer = self.pruner.unit_scorer(self.match)
        return [f"Custom Root: {self.label}  ({self.unit.name} unit, {type(scorer).__name__}{_flags(self)})",
                _listing("Members", self.match.members),
                _listing("Coupled", [*r.coupled, *r.scopes]),
                f"Region: {r.entry.name} → {r.exit.name}",
                _listing("Consumers", [user.name for user in r.exit.users])]

    # Regime and measurement

    def detect_regime(self) -> PruneRegime:
        """``FULL_BRANCH`` once the exit feeds nothing but an addition that can lose it, else ``WIDTH_PARTIAL``."""
        if _merge_after(self.module_region.exit) is not None:
            return PruneRegime.FULL_BRANCH
        return PruneRegime.WIDTH_PARTIAL

    @property
    def splice_nodes(self) -> tuple[str, str] | None:
        """The addition's other operand and the addition, when the region is a full branch into it."""
        found = _merge_after(self.module_region.exit)
        if found is None:
            return None
        merge, exit_node, _ = found
        first, second = merge.args
        return (second if first is exit_node else first).name, merge.name

    def depth_measurement(self) -> DepthMeasurementPlan:
        """Measure a full branch at its sum or a bypass from region entry to exit.

        For a width edit, measure channel costs at the exit.
        """
        if self.splice_nodes is not None:
            return super().depth_measurement()
        p, r = self.pruner, self.module_region
        x, y = fx_activation_site(p, r.entry.name), fx_activation_site(p, r.exit.name)
        needs_width = self.is_dimension_changing
        return DepthMeasurementPlan(self.measurement_key, self, x, y, needs_width,
                                    regime=PruneRegime.WIDTH_PARTIAL,
                                    width_cost_site=y if needs_width else None)

    # Prune

    def _splice(self, traced) -> set[str]:
        """Remove the region from *traced*'s graph, finding its nodes by name; return the scopes it emptied.

        A full branch leaves its addition; otherwise the entry takes over
        the exit's uses, after the exit's runtime checks go with it.
        """
        graph = traced.graph
        nodes = {node.name: node for node in graph.nodes}
        exit_node, entry = nodes[self.module_region.exit.name], nodes[self.module_region.entry.name]
        found = _merge_after(exit_node)
        if found is not None:
            return delete.splice_merges(traced, [found])[1]
        for check in [user for user in exit_node.users if is_runtime_assertion(user) and not user.users]:
            graph.erase_node(check)
        return delete.fx_splice_addition(traced, exit_node, entry)[1]

    def rewrite_violation(self, context=None) -> str | None:
        """Check whether redirecting all exit users exposes a write to the entry tensor."""
        return _rewrite_violation(self.pruner, lambda graph: self._splice(SimpleNamespace(graph=graph)), context,
                                  every_write=True)

    def prune_payload(self, group) -> None:
        """Apply the width edit, remove the region, then delete the members and the modules coupled to them."""
        pruner = group.pruner
        group._apply_width()
        traced = pruner._fx_graph
        scopes = self._splice(traced)
        if any(node.op == "call_module" and node.target in self.match.members for node in traced.graph.nodes):
            raise RuntimeError(f"{self.label}: removing its region left a member called")
        delete.delete_unused_attrs(traced, self.module_region.attrs)
        pruner._delete_modules([*self.match.members, *self.module_region.coupled],
                               extra_scope_fqns=set(scopes) | self.coupled_scope_fqns)


__all__ = ["CustomRootSpec"]
