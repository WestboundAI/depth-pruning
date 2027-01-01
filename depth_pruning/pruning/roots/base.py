# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""The root interface, regime detection, and helpers every root kind shares.

:class:`RootSpec` is the base of every root kind, and :func:`detect_regime`
reads a group's live pruning path from its root.
:func:`build_out_channel_cascade` seeds a Torch-Pruning cascade at a
module's output channels. :func:`_member_region` records what a decision
must find unchanged before it prunes. :func:`_rewrite_violation` checks a
root's graph rewrite against the storage analysis of the live graph.

A custom-root declaration reaches the core only through the
:class:`CustomRootBinding` its ``bind(pruner)`` returns, and a match that
discovery rejects leaves a :class:`CustomRootRejection`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

from torch.nn import Module
from torch_pruning.dependency import DependencyGraph, Group

from depth_pruning.graph.addition import validation
from depth_pruning.graph.addition.state import addition_context
from depth_pruning.graph.dependency import dependency_group
from depth_pruning.graph.rewrite import delete
from depth_pruning.pruning.calibration.planning import DepthMeasurementPlan, fx_activation_site
from depth_pruning.pruning.regime import PruneRegime
from depth_pruning.pruning.width.edits import full_branch_seeds
from depth_pruning.pruning.width.plans import WidthPlan

if TYPE_CHECKING:
    from collections.abc import Hashable, Iterator

    from depth_pruning.pruner import DepthPruner
    from depth_pruning.pruning.group import PruningGroup
    from depth_pruning.pruning.width.edits import ChannelSeed
    from depth_pruning.pruning.width.units import UnitMatch, WidthUnit


def detect_regime(group: PruningGroup) -> PruneRegime:
    """Return the removal strategy for *group* on the current graph.

    A neighboring edit can change the strategy. Recheck before pruning.
    """
    return group.root_spec.detect_regime()


def build_out_channel_cascade(
    vdg: DependencyGraph,
    module: Module,
) -> Group | None:
    """FORWARD TP cascade seeded at *module*'s out-channels.

    Roots build their depth cascades with it
    (:meth:`RootSpec.build_d_cascade`), and channel scorers the cascades
    they score.
    """
    if module not in vdg.module2node:
        return None
    out_ch = vdg.get_out_channels(module)
    if out_ch is None or out_ch <= 0:
        return None
    pruner_fn = vdg.get_pruner_of_module(module)
    if pruner_fn is None:
        return None
    out_fn = getattr(pruner_fn, "prune_out_channels", None)
    if out_fn is None:
        return None
    return dependency_group(vdg, module, out_fn, list(range(out_ch)))


class RootSpec(ABC):
    """Define how to discover, score and remove one kind of pruning group.

    Each instance describes one candidate on a particular pruner. A
    subclass defines discovery, the representative module and the graph
    edit, and sets ``op_subtree_names``, the names of the modules coupled
    to the root. Its declared regimes tell scorers which edits to expect.
    """

    claims_members: ClassVar[bool] = False
    """Whether finer discoverers must skip this group's modules.

    ``discover_pruning_groups`` runs coarse root kinds first; the member
    names of a claiming group are passed as ``claimed`` to every later
    discoverer.
    """

    separates_own_claims: ClassVar[bool] = False
    """Whether :meth:`discover` already keeps this claiming kind's groups apart.

    Its groups are then checked only against the claims of coarser kinds,
    so two of them may claim a module when each removes a different call.
    """

    resolve_before_prune: ClassVar[bool] = False
    """Whether pruning always finds this root again by :attr:`key`.

    Such a root is resolved on the live graph before every prune, so an
    unranked group of it survives other edits unless it changes width.
    Other roots must be rediscovered after an edit.
    """

    kind: ClassVar[str] = "user"
    """The root kind's name in messages and in ``str(group)``.

    A hand-written kind is a ``"user"`` root unless it names itself.
    """

    validate_forward: ClassVar[bool] = False
    """Whether a prune of this kind runs the edited model on the example inputs even without width edits.

    A kind whose rewrite alone can change a shape sets it, so a bad edit
    fails inside the prune's transaction and is rolled back.
    """

    regimes: ClassVar[frozenset[PruneRegime]] = frozenset()
    """The regimes a prune of this root kind can run in.

    :meth:`detect_regime` picks the live one. Scorers and capability
    checks read this set instead of the root's class: a kind that can
    prune in :attr:`PruneRegime.ADDITION` needs a scorer declaring
    ``supports_addition_groups``, and ``supports_addition_width`` as well
    when it changes width. The built-in scorers score a kind that
    declares no regimes, or a live regime outside the set, as ``inf``.
    """

    offers_channel_choice: ClassVar[bool] = False
    """Whether this kind's width planner offers the width scorer the choice of the kept set.

    A kind whose roots differ answers for each root with a property.
    A planner offers it by asking
    :func:`~depth_pruning.pruning.width.selection.chosen_removed` before it
    takes the lowest scores;
    :func:`~depth_pruning.pruning.width.units.plan_cascade_width` does so
    for a planner that passes its root. Calibration then measures what such
    a choice reads at the root's depth boundary. Other kinds remove their
    lowest-scoring channels.
    """

    @classmethod
    @abstractmethod
    def discover(
        cls, pruner: DepthPruner, *, claimed: frozenset[str] = frozenset(),
    ) -> list[RootSpec]:
        """Return all root specs of this kind found in *pruner*'s model.

        Each concrete subclass implements its own discovery strategy
        (FX graph traversal, module iteration, etc.) and applies any
        relevant exclusion filters internally.  Roots whose modules are
        in *claimed* belong to a coarser group and must be skipped.
        """
        ...

    @classmethod
    def discovery_key(cls, pruner: DepthPruner, claimed: frozenset[str]) -> Hashable | None:
        """A value that changes with everything :meth:`discover` reads, or ``None``.

        Root discovery reuses this kind's last roots while the key stays
        equal. The default ``None`` discovers again on every walk, and so
        does a subclass that overrides :meth:`discover` but not this key.
        """
        return None

    @abstractmethod
    def get_module(self) -> Module | None:
        """Return the primary module that represents this root."""
        ...

    @property
    def member_names(self) -> frozenset[str]:
        """Module FQNs this group deletes when pruned."""
        names = set(getattr(self, "op_subtree_names", ()))
        root_name = self.pruner.module_to_name.get(self.get_module())
        if root_name is not None:
            names.add(root_name)
        return frozenset(names)

    @property
    def claimed_names(self) -> frozenset[str]:
        """Resources reserved against finer discovery, including retained paths."""
        return self.member_names

    @property
    def label(self) -> str:
        """Short human-readable name for logs and rankings."""
        return self.pruner.module_to_name.get(self.get_module(), "?")

    @property
    def key(self) -> Hashable:
        """This root's identity within its kind.

        :meth:`PruningGroup.prune` finds the live root again by kind and key.
        """
        return self.pruner.module_to_name.get(self.get_module(), self.label)

    def describe(self, decision: Any = None) -> list[str]:
        """The entries ``str(group)`` numbers: the root, then what its prune removes.

        *decision* is the group's frozen decision, if it has one.
        """
        module = self.get_module()
        name = self.pruner.module_to_name.get(module, repr(module))
        return [f"{self.kind.capitalize()} Root: {name}  ({type(module).__name__}{_flags(self)}) ",
                _listing("Operations", getattr(self, "op_subtree_names", ()))]

    @property
    def depth_partition_root(self) -> Module | None:
        """The module whose output channels seed :meth:`build_d_cascade`.

        ``imp(D)`` keeps the cascade entries of this module and the
        operations the prune deletes. ``None`` when the kind has no depth
        cascade.
        """
        return None

    def build_d_cascade(self) -> Group | None:
        """The forward Torch-Pruning cascade a whole deletion of this root removes.

        ``None`` when the kind has none; ``imp(D)`` is then ``inf``.
        """
        return None

    def direct_depth_members(self) -> tuple[str, ...] | None:
        """FQNs whose direct Torch-Pruning edges give ``imp(D)``, the seed first.

        ``None`` (the default) scores ``imp(D)`` over the full cascade of
        :meth:`build_d_cascade`; a kind returns names only when a whole
        deletion removes exactly those modules.
        """
        return None

    @property
    def splice_nodes(self) -> tuple[str, str] | None:
        """FX names of the node the prune keeps and the node it replaces.

        ``None`` when the prune is not a splice, such as a transform
        root's bypass.
        """
        return None

    @property
    def measurement_pair(self) -> tuple[str, str] | None:
        """FX names of the kept and replaced values whose activations bound the depth effect.

        A splice is measured between its :attr:`splice_nodes`. ``None``
        means the group is measured along a module chain instead.
        """
        return self.splice_nodes

    @property
    def measurement_key(self) -> str:
        """The key of this group's depth measurement and calibration results.

        The replaced value of :attr:`measurement_pair`, otherwise
        :attr:`label`. :meth:`depth_measurement` plans under this key.
        """
        pair = self.measurement_pair
        return pair[1] if pair is not None else self.label

    @abstractmethod
    def prune_payload(self, group) -> None:
        """Execute root-specific pruning against the live graph."""
        ...

    def detect_regime(self) -> PruneRegime:
        """Read-only classification; preserve the partial default for custom roots."""
        return PruneRegime.WIDTH_PARTIAL

    def rewrite_violation(self, context=None) -> str | None:
        """Why the graph rewrite of :meth:`prune_payload` is unsafe, or ``None``.

        Roots that rewire the FX graph check it like an addition splice,
        so an in-place write cannot start reaching other storage.
        *context* maps the pruner to its storage analysis; a ranking
        passes one that analyses the graph once for all its groups.
        """
        return None

    @property
    def is_dimension_changing(self) -> bool:
        """Whether the root has mismatched input/output dimensions."""
        return False

    def width_bounds(self) -> tuple[int, int]:
        """Boundary widths ``(low, high)`` used by calibration, without choosing channels."""
        raise TypeError(f'Unsupported width root: {type(self).__name__}')

    def depth_measurement(self) -> DepthMeasurementPlan | None:
        """Where calibration observes this group's depth effect.

        A root that splices is measured between its two splice nodes. Other
        kinds plan no depth measurement by default (``None``). Raises
        ``ValueError`` when the boundary is ambiguous.
        """
        if self.splice_nodes is None:
            return None
        x_name, z_name = self.splice_nodes
        return DepthMeasurementPlan(
            z_name, self, fx_activation_site(self.pruner, x_name),
            fx_activation_site(self.pruner, z_name), False, residual=True,
        )

    def width_measurement_groups(self) -> tuple[Group, ...]:
        """Every cascade whose channel scores this root's width selection needs.

        Read before calibration, without calling a scorer. A root kind
        without a width planner raises ``ValueError``.
        """
        raise ValueError(f"No width cascade for {type(self).__name__}")

    def plan_width(self, scorer: Any, *, refresh: bool = False) -> WidthPlan | None:
        """Select this root's width edit without editing model tensors.

        ``None`` means the prune needs no width edit. *refresh* selects
        again instead of returning a selection the root keeps. A root kind
        without a width planner raises ``TypeError``.
        """
        raise TypeError(f'Unsupported width root: {type(self).__name__}')

    def live_width_plan(self, plan: WidthPlan) -> WidthPlan:
        """*plan*, which a calibration on this graph chose, as a ranking can use it now.

        The default is *plan* itself. A root kind that proves its plans on
        the graph proves one again that a rollback dropped, with the same
        channels.
        """
        return plan

    def needs_width_selection(self, regime: PruneRegime) -> bool:
        """Whether a prune in *regime* must select channels before it edits the graph.

        A full-branch removal selects none. Otherwise the default follows
        :attr:`is_dimension_changing`.
        """
        if regime is PruneRegime.FULL_BRANCH:
            return False
        return self.is_dimension_changing

    def width_seeds(self, plan: WidthPlan | None, regime: PruneRegime) -> Iterator[ChannelSeed]:
        """The channels each width edit of this prune removes, in the order they apply.

        A full-branch removal cuts the widths it leaves at a merge or a
        split (:func:`~depth_pruning.pruning.width.edits.full_branch_seeds`).
        Otherwise the seeds come from *plan*: a root kind that plans width
        edits yields its own, and the default raises ``TypeError`` for any
        plan.
        """
        if regime is PruneRegime.FULL_BRANCH:
            yield from full_branch_seeds(self)
        elif plan is not None:
            raise TypeError(f"Unsupported width plan for {type(self).__name__}: {type(plan).__name__}")

    def region(self) -> tuple[tuple, tuple[str, ...]]:
        """What a pruning decision must find unchanged, and the FX values that enter it.

        A decision captures ``(region, sources)`` when it is scored and
        compares both before it prunes. The default records the members
        and their call sites; root kinds add the widths and the retained
        modules their prune depends on.
        """
        return _member_region(self)

    def replay_width(self, removed: Any) -> WidthPlan | None:
        """Bind a recorded channel selection to the live graph without scoring again.

        *removed* comes from a
        :meth:`~depth_pruning.pruning.decision.PruningDecision.to_record`
        record. ``None`` means this root's decisions have no record or
        *removed* cannot be one; ``InvalidWidthPlan`` means the live graph
        cannot make the edit. The default returns ``None``.
        """
        return None


@dataclass(frozen=True)
class CustomRootBinding:
    """A custom-root declaration bound to one pruner: all that the core reads from it.

    A declaration is any object whose ``bind(pruner)`` returns one of these,
    so the core depends on no declaration class. ``kind`` is the
    :class:`RootSpec` subclass that discovers the declaration's groups,
    after the addition kind and before the transform kind. ``key`` changes
    with everything the declaration read when it was bound and joins the
    kind's discovery key. ``units`` holds one ``(match, width unit, unit
    scorer)`` triple per match; a ``None`` scorer means the unit's
    ``default_scorer``. The pruner keeps each match's unit and scorer and
    never makes a member a transform root.
    """

    name: str
    kind: type[RootSpec]
    key: Hashable
    units: tuple[tuple[UnitMatch, WidthUnit, Any], ...] = ()

    @property
    def members(self) -> frozenset[str]:
        """The full name of every member of every match."""
        return frozenset(name for match, _, _ in self.units for name in match.members)


@dataclass(frozen=True)
class CustomRootRejection:
    """A declared match that discovery could not turn into a group: its declaration, members and the reason."""

    name: str
    members: tuple[str, ...]
    reason: str


def graph_discovery_key(pruner: DepthPruner, claimed: frozenset[str]) -> Hashable:
    """The discovery key of transform and custom roots: graph, claims and settings.

    Every build bumps the graph version. Width edits, rollbacks and new
    selections end the addition analysis generation, so module widths are
    covered as well. The settings are the ones the exclusion filters read,
    and the custom-root bindings, whose members are never transform roots.
    """
    return (pruner.graph_version, pruner._addition_state.analysis_generation, claimed,
            frozenset(pruner.excluded_modules),
            frozenset(pruner.excluded_keywords), frozenset(pruner.transform_types),
            tuple(binding.key for binding in pruner.custom_root_bindings))


def _flags(rs) -> str:
    return ", dim-changing" if rs.is_dimension_changing else ""


def _listing(title: str, names) -> str:
    """A ``str(group)`` entry that lists *names* under *title*."""
    return f"{title} ({len(names)}):" + "".join(f"\n     {name}" for name in names)


def _member_region(rs, dimensions: tuple = (), retained: tuple = ()) -> tuple[tuple, tuple[str, ...]]:
    """Capture a root's removal sites and the FX values crossing the retained boundary.

    *dimensions* and *retained* are the channel widths and the kept
    modules that the root kind's prune depends on.
    """
    p = rs.pruner
    members = rs.member_names
    calls = [n for name in sorted(members) for n in p.group_builder.call_sites(name)]
    owned = set(calls)
    sources = tuple(inp.name for node in calls for inp in node.all_input_nodes if inp not in owned)
    return (members, tuple(n.name for n in calls), dimensions, retained, rs.splice_nodes), sources


def _rewrite_violation(pruner, rewrite, context=None, *, every_write: bool = False) -> str | None:
    """Apply *rewrite* to a copy of the live graph and check its storage effects.

    The check is skipped when no in-place write can be exposed. By default
    :func:`~depth_pruning.graph.addition.validation.effects_in_rewrite_reach`
    decides that, for rewrites that replace only modules, merges and the
    values they read. A rewrite that hands a value's uses to another
    value, whatever reads it, passes *every_write*: then only a graph
    without in-place writes or unknown effects skips the check.
    """
    ctx = (context or addition_context)(pruner)
    if every_write:
        if not ctx.written and not ctx.unsupported:
            return None
    elif not validation.effects_in_rewrite_reach(ctx):
        return None
    graph = delete.copy_graph(pruner._fx_graph.graph)
    try:
        rewrite(graph)
    except Exception as exc:
        return f"Cannot check the graph rewrite: {exc}"
    reason = validation.rewrite_violation(ctx, graph)
    return f"Unsafe graph rewrite: {reason}" if reason else None
