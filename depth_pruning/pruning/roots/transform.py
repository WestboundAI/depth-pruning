# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""Transform roots: one Conv or Linear module and the ops coupled to it.

:class:`TransformRootSpec` removes a single transform module and its
coupled ops. The group's width edit runs first. When the chain is a whole
branch into a merge, the merge then loses that operand (``FULL_BRANCH``);
otherwise the chain is bypassed (``WIDTH_PARTIAL``). An attention block's
output projection is a transform root too.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from torch.nn import Module
from torch_pruning.dependency import Group

from depth_pruning.graph.dependency import DepGraphHelper, DependencyDirection, dependency_group
from depth_pruning.graph.rewrite.branches import is_tree_full_branch_removal, needs_split_width
from depth_pruning.graph.rewrite.lone_operands import repeat_lone_operands
from depth_pruning.pruning.calibration.planning import (
    ChainHookSites, DepthMeasurementPlan, plan_chain_measurement,
)
from depth_pruning.pruning.eligibility import is_transform_type, meets_exclusion_criteria
from depth_pruning.pruning.regime import PruneRegime
from depth_pruning.pruning.roots.base import (
    RootSpec, _listing, _member_region, _rewrite_violation, build_out_channel_cascade,
    graph_discovery_key,
)
from depth_pruning.pruning.width.edits import ChannelSeed, unit_seed
from depth_pruning.pruning.width.plans import TransformWidthPlanType, UnitWidthPlan
from depth_pruning.pruning.width.transform import plan_transform_width_prune, transform_measurement_groups

if TYPE_CHECKING:
    from collections.abc import Collection, Hashable, Iterator

    from torch.fx import Graph

    from depth_pruning.pruner import DepthPruner
    from depth_pruning.pruning.width.plans import WidthPlan


class TransformRootSpec(RootSpec):
    """A transform layer and the operations coupled to it, such as a following normalization.

    By default, convolutions and linear layers can start transform groups.
    The live graph determines whether to drop a whole branch or bypass the
    layer and reconcile any change in width.
    """

    kind = "transform"
    regimes = frozenset({PruneRegime.FULL_BRANCH, PruneRegime.WIDTH_PARTIAL})
    offers_channel_choice = True

    def __init__(
        self,
        pruner: DepthPruner,
        root_module: Module,
        coupled_op_names: list[str] | None = None,
        coupled_scope_fqns: set[str] | None = None,
    ):
        self.pruner = pruner
        self._root_module = root_module
        self.dg_helper = DepGraphHelper(pruner, root_module)
        self.root_dim_low, self.root_dim_high = self._get_module_dims()

        # Export can inline a module without a call node. Track its scope
        # separately so deletion also removes the module's parameters.
        self.coupled_scope_fqns: set[str] = set(coupled_scope_fqns or ())

        if coupled_op_names is None:
            coupled_op_names, scopes = pruner.group_builder.get_coupled_ops(pruner.module_to_name[root_module])
            self.coupled_scope_fqns |= scopes
        self.op_subtree_names: list[str] = coupled_op_names

    # Discovery

    @classmethod
    def discovery_key(cls, pruner: DepthPruner, claimed: frozenset[str]) -> Hashable:
        """Include the current graph and claims from coarser groups in the cache key."""
        return graph_discovery_key(pruner, claimed)

    @classmethod
    def discover(
        cls, pruner: DepthPruner, *, claimed: frozenset[str] = frozenset(),
    ) -> list[RootSpec]:
        """Discover all transform roots (Conv/Linear) in the model.

        ``FxGroupBuilder`` finds each root and its coupled ops.  Exclusion
        filters are applied here so callers don't need to.  Roots in
        *claimed* are skipped before any spec is built.
        """
        roots: list[RootSpec] = []

        gb = pruner.group_builder
        for root_name in gb.get_transform_roots():
            if root_name in claimed:
                continue
            module = pruner.name_to_module.get(root_name)
            if module is None:
                continue
            if meets_exclusion_criteria(pruner, module, root_name):
                continue
            coupled_op_names, coupled_scope_fqns = gb.get_coupled_ops(root_name)
            if claimed:
                # The forward walk can reach into a claimed residual
                # branch (a transform feeding the next block's
                # pre-norm); those ops belong to the residual group.
                coupled_op_names = [n for n in coupled_op_names if n not in claimed]
                coupled_scope_fqns = coupled_scope_fqns - claimed
            roots.append(
                cls(
                    pruner,
                    root_module=module,
                    coupled_op_names=coupled_op_names,
                    coupled_scope_fqns=coupled_scope_fqns,
                )
            )

        return roots

    # RootSpec interface

    def get_module(self) -> Module:
        """Return the transform layer at the start of this group."""
        return self._root_module

    @property
    def member_names(self) -> frozenset[str]:
        """Include inlined scopes as well as modules called directly by the graph."""
        return super().member_names | self.coupled_scope_fqns

    @property
    def depth_partition_root(self) -> Module:
        """Seed depth scoring at the transform layer's output channels."""
        return self._root_module

    def direct_depth_members(self) -> tuple[str, ...] | None:
        """The root and its operations, unless the deletion also removes coupled scopes."""
        if self.coupled_scope_fqns:
            return None
        return (self.pruner.module_to_name[self._root_module], *self.op_subtree_names)

    @property
    def is_dimension_changing(self) -> bool:
        """Whether the transform had different input and output widths at discovery."""
        return self.root_dim_low != self.root_dim_high

    def width_bounds(self) -> tuple[int, int]:
        """Return the smaller and larger widths on the current graph."""
        _, low, high = self._live_dim_state()
        return low, high

    def plan_width(self, scorer, *, refresh=False) -> WidthPlan | None:
        """Select the channels to trim when bypassing this transform."""
        return plan_transform_width_prune(self, scorer)

    def needs_width_selection(self, regime: PruneRegime) -> bool:
        """Check live widths for a bypass. Dropping a whole branch needs no selection."""
        if regime is PruneRegime.FULL_BRANCH:
            return False
        # The live widths: an earlier width edit can change them after discovery.
        _, low, high = self._live_dim_state()
        return low != high

    def width_seeds(self, plan: WidthPlan | None, regime: PruneRegime) -> Iterator[ChannelSeed]:
        """Yield cuts at the root, a declared unit or the producers of a concatenation."""
        if regime is PruneRegime.FULL_BRANCH or plan is None:
            yield from super().width_seeds(plan, regime)
            return
        p = self.pruner
        name = p.module_to_name.get(self.get_module())
        if isinstance(plan, UnitWidthPlan):
            yield unit_seed(p, plan, self._width_direction())
        elif plan.plan_type is TransformWidthPlanType.DIRECT:
            yield ChannelSeed(name, self._width_direction(), tuple(plan.root_indices.tolist()))
        else:
            for arm in plan.ancestor_slices:
                yield ChannelSeed(p.module_to_name[arm.ancestor_module], "out", tuple(arm.indices))
            if plan.root_overshoot_indices:
                yield ChannelSeed(name, "out", tuple(plan.root_overshoot_indices))

    def region(self) -> tuple[tuple, tuple[str, ...]]:
        """Capture the group membership and live widths for decision validation."""
        helper, _, _ = self._live_dim_state()
        return _member_region(self, (helper.in_channels, helper.out_channels))

    def describe(self, decision=None) -> list[str]:
        """Include the modules affected by a width change in the group description."""
        entries = super().describe(decision)
        deps = self.get_dep_modules()
        if deps:
            names = self.pruner.module_to_name
            entries.append(_listing("Dimension dependencies", [names.get(m, repr(m)) for m in deps]))
        return entries

    # Measurement

    def chain_sites(self) -> ChainHookSites | None:
        """Resolve input (X) and output (Y) hook modules for this chain."""
        pruner = self.pruner
        root_module = self.get_module()
        root_name = pruner.module_to_name.get(root_module)
        if root_name is None:
            return None

        is_full = self.detect_regime() is PruneRegime.FULL_BRANCH

        y_module = self._chain_y_module()
        if y_module is None:
            y_module = root_module

        return ChainHookSites(
            group_key=root_name,
            root_module=root_module,
            x_module=root_module,
            y_module=y_module,
            is_full_branch=is_full,
        )

    def _chain_y_module(self) -> Module | None:
        """Last op-subtree output before merge / consumer (bypass Y hook).

        Prefer the terminal coupled activation (ReLU / SiLU / …) when the
        chain is Conv → BN → Act, since that tensor is what merge nodes
        consume.  Fall back to the last norm when there is no activation
        after BN (BN-only chains).
        """
        name_to_module = self.pruner.name_to_module
        norm_types = tuple(self.pruner.norm_types)
        act_types = tuple(self.pruner.act_types)

        if self.op_subtree_names:
            last_name = self.op_subtree_names[-1]
            last_mod = name_to_module.get(last_name)
            if last_mod is not None and isinstance(last_mod, act_types):
                return last_mod
            for name in reversed(self.op_subtree_names):
                mod = name_to_module.get(name)
                if mod is not None and isinstance(mod, norm_types):
                    return mod
            if last_mod is not None:
                return last_mod
            return name_to_module.get(last_name)

        root_name = self.pruner.module_to_name.get(self.get_module())
        return name_to_module.get(root_name) if root_name else self.get_module()

    def depth_measurement(self) -> DepthMeasurementPlan:
        """Plan activation measurements at the ends of the transform chain."""
        return plan_chain_measurement(self, self.chain_sites())

    def width_measurement_groups(self) -> tuple[Group, ...]:
        """Return the channel dependencies needed to score a bypass."""
        return transform_measurement_groups(self)

    def _full_branch_removal(self) -> tuple[bool, set[str]]:
        """Shared live branch check for classification and execution."""
        root_name = self.pruner.module_to_name.get(self.get_module())
        if root_name is None:
            return False, set()
        return is_tree_full_branch_removal(self.pruner.group_builder, root_name, self.op_subtree_names)

    def detect_regime(self) -> PruneRegime:
        """Distinguish a removable merge operand from a bypass inside a branch."""
        is_full, _ = self._full_branch_removal()
        return PruneRegime.FULL_BRANCH if is_full else PruneRegime.WIDTH_PARTIAL

    def rewrite_violation(self, context=None) -> str | None:
        """Return a reason if rewiring would expose an in-place write, otherwise ``None``."""
        names = [self.pruner.module_to_name[self.get_module()], *self.op_subtree_names]
        return _rewrite_violation(
            self.pruner, lambda graph: self.pruner._graph_builder.rewire_copy(graph, names), context)

    def prune_payload(self, group) -> None:
        """Prune this transform root from the model.

        Checks full-branch removal first (the group's modules form a
        complete branch to a merge node).  Falls back to width pruning
        + rewire for partial removals.
        """
        pruner = group.pruner
        root_module = self.get_module()
        root_name = pruner.module_to_name[root_module]

        is_full_removal, admitted_scope_fqns = self._full_branch_removal()

        if is_full_removal:
            repeated = pruner._graph_builder.patch_graph(
                lambda graph: self._repeat_lone_operands(graph, admitted_scope_fqns))
            group._apply_width()
            pruner._delete_modules(
                [root_name, *self.op_subtree_names],
                extra_scope_fqns=admitted_scope_fqns | self.coupled_scope_fqns,
            )
            if repeated:
                pruner._validate_edited_forward()
        else:
            group._apply_width()
            pruner._delete_modules([root_name, *self.op_subtree_names])

    def _repeat_lone_operands(self, graph: Graph, norms: Collection[str]) -> bool:
        """Repeat what stays beside this branch and is too small, such as a gate with one value per channel."""
        builder, root = self.pruner.group_builder, self.get_module()
        name = self.pruner.module_to_name[root]

        def before(node):
            return builder.classifier.predecessor_past(node, norms)

        branch = [node for name in (name, *self.op_subtree_names) if (node := builder.get_node(name)) is not None]
        source = before(branch[0])
        if needs_split_width(builder, name):
            source = source.args[0].args[0]  # The chunk goes too. What it is cut from has its other sizes.
        return repeat_lone_operands(graph, branch, root, source, before)

    # Dimension helpers

    def _get_module_dims(self) -> tuple[int, int]:
        low = int(np.min([self.dg_helper.in_channels, self.dg_helper.out_channels]))
        high = int(np.max([self.dg_helper.in_channels, self.dg_helper.out_channels]))
        return low, high

    def _live_dim_state(self) -> tuple[DepGraphHelper, int, int]:
        """Return ``(helper, low, high)`` computed against the live dep graph.

        Both scoring and width pruning need a fresh helper + live dim
        readout when an earlier step in the same call may have shrunk
        coupled widths.  Centralised here so callers query the dep
        graph at most once per consumption site.
        """
        helper = DepGraphHelper(self.pruner, self._root_module)
        low = min(helper.in_channels, helper.out_channels)
        high = max(helper.in_channels, helper.out_channels)
        return helper, low, high

    def _width_direction(self) -> str:
        """The side a width plan prunes: the root's wider one."""
        helper, _, _ = self._live_dim_state()
        return "out" if helper.out_channels > helper.in_channels else "in"

    def build_full_cascade_for_prune(
        self, helper: DepGraphHelper | None = None,
    ) -> Group | None:
        """Live high-dim TP cascade.

        Single live-query owner for the high-dim (width) cascade.
        Consumed by:

        * Width planning evaluates the channels on this cascade before
          the executor binds the selected indices to concrete module edits.
        * :meth:`get_dep_modules` -- enumerates dependency modules for
          ``PruningGroup.__str__``.
        * The scoring path (``imp(W)`` and ``imp(W cap D)``) -- runs
          the TP scorer over this cascade and partitions it through
          :func:`~depth_pruning.graph.dependency.partition_items`.

        Returns ``None`` for ``NOT_APPLICABLE`` direction (square
        in/out dims) so that callers can short-circuit gracefully.
        ``helper`` may be passed in to avoid a redundant
        ``DepGraphHelper`` construction when the caller already has
        one (e.g. width prune just queried ``_live_dim_state()``).
        """
        if helper is None:
            helper, _, _ = self._live_dim_state()
        if helper.direction == DependencyDirection.NOT_APPLICABLE:
            return None
        high = max(helper.in_channels, helper.out_channels)
        return dependency_group(
            self.pruner.dep_graph, self._root_module, helper.fn, list(range(high)),
        )

    def build_d_cascade(self) -> Group | None:
        """Live FORWARD-direction TP cascade seeded at the root.

        Always queries the out-channel pruning fn so the cascade walks
        the op_subtree side (BN, Relu, downstream coupled layers and
        the next layer's in-channels) regardless of which direction
        is high-dim.  Consumed by :func:`score_d` to compute imp(D)
        via TP's scorer rather than a manual ``|w|^p`` / ``|w * grad|``
        loop -- the FORWARD cascade is the union of cascade entries
        that contain the root and every op_subtree module.

        Returns ``None`` when the root has no out-channel pruning fn
        registered (e.g. terminal heads); imp(D) falls back to ``0.0``
        in that case.
        """
        return build_out_channel_cascade(
            self.pruner.dep_graph, self._root_module,
        )

    def get_dep_modules(self) -> list[Module]:
        """The convolutions and linear layers that this root's width edit reaches, the root included."""
        modules = []
        deps = self.build_full_cascade_for_prune()
        if deps:
            for item in deps:
                item_module = item.dep.target.module
                if is_transform_type(self.pruner, type(item_module)):
                    modules.append(item_module)
        return modules
