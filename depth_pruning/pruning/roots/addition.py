# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""Addition roots: one accepted addition region, removed by a splice.

:class:`AdditionRootSpec` wraps a specification from the addition engine
(:mod:`depth_pruning.graph.addition`), such as an identity residual, a
transformed shortcut or a supported sibling sum. It claims its members, so
finer root kinds skip them. :func:`_addition_specs` runs addition discovery
on the pruner's cached storage analysis.
"""

from __future__ import annotations

from torch.nn import Module

from depth_pruning.errors import StalePruningDecision
from depth_pruning.graph.addition.discovery import discover_in_context
from depth_pruning.graph.addition.spec import Proposal
from depth_pruning.graph.addition.state import addition_context
from depth_pruning.graph.addition.validation import validate, validate_channel_alignment
from depth_pruning.graph.ops import forget_shapes, tells_place
from depth_pruning.graph.rewrite import delete
from depth_pruning.pruning.calibration.planning import DepthMeasurementPlan, fx_activation_site
from depth_pruning.pruning.regime import PruneRegime
from depth_pruning.pruning.roots.base import RootSpec, _listing
from depth_pruning.pruning.width.alignment import (
    addition_width_group,
    addition_width_plan_is_current,
    addition_width_topology,
    bind_addition_width,
    plan_addition_width_prune,
    resolve_addition_width,
)
from depth_pruning.pruning.width.edits import ChannelSeed
from depth_pruning.pruning.width.plans import WidthAlignmentPlan


class AdditionRootSpec(RootSpec):
    """A validated sum whose removable region can be replaced by a retained input.

    The region may include operations immediately following the sum.
    ``spec`` records its boundaries, the replacement coefficient and any
    channel alignment needed to reconnect the graph.
    """
    claims_members = True
    separates_own_claims = True
    resolve_before_prune = True
    offers_channel_choice = True
    kind = "addition"
    regimes = frozenset({PruneRegime.ADDITION})

    def __init__(self, pruner, spec):
        self.pruner = pruner
        self._set_spec(spec)

    def _set_spec(self, spec):
        self.spec = spec
        self.add_node_name = spec.add_node
        self.representative_name = spec.representative
        self.op_subtree_names = list(dict.fromkeys(spec.member_modules + spec.member_scopes))

    @classmethod
    def discover(cls, pruner, *, claimed=frozenset()):
        """Return validated additions that do not overlap previously claimed modules."""
        if not pruner.residual_groups:
            return []
        specs = _addition_specs(pruner)
        return [cls(pruner, spec) for spec in specs
                if claimed.isdisjoint(spec.claimed_names)]

    def get_module(self) -> Module | None:
        """Look up the representative module, if the addition has one."""
        return self.pruner.name_to_module.get(self.representative_name)

    @property
    def member_names(self):
        """Names of the modules and inlined scopes that only the removable region uses."""
        return frozenset(self.op_subtree_names)

    @property
    def claimed_names(self):
        """Names reserved for this addition during discovery of smaller groups."""
        return self.spec.claimed_names

    @property
    def label(self):
        """Display the representative module or fall back to the FX addition node."""
        return f"addition[{self.representative_name or self.spec.add_node}]"

    @property
    def key(self):
        """Identity of this addition within the graph."""
        return self.spec.identity

    @property
    def measurement_pair(self):
        """The kept input and the addition's end, whatever the replacement's coefficient."""
        return self.spec.replacement.node, self.spec.end_node

    @property
    def splice_nodes(self):
        """Return the replacement and end nodes, or ``None`` if the replacement is scaled."""
        if self.spec.replacement.coefficient == 1:
            return self.spec.replacement.node, self.spec.end_node
        return None

    def detect_regime(self):
        """Use the addition regime for both direct and width-aligned replacements."""
        return PruneRegime.ADDITION

    @property
    def is_dimension_changing(self):
        """Whether the retained input and replaced output need channel alignment."""
        return self.spec.alignment is not None

    def width_bounds(self):
        """Return the narrower and wider channel counts for a width-changing sum."""
        return self.spec.alignment.low, self.spec.alignment.high

    def plan_width(self, scorer, *, refresh=False):
        """Choose channels to align the sum, or return ``None`` if widths already match."""
        return plan_addition_width_prune(self, scorer, refresh=refresh) if self.is_dimension_changing else None

    def live_width_plan(self, plan):
        """Recover the saved selection on the current graph after a rollback."""
        state = self.pruner._addition_state
        held = state.width_plans.get(self.spec.add_node)
        if held is None and plan.selection_revision == state.selection_revision:   # a rollback dropped it
            return bind_addition_width(self, addition_width_topology(self), plan.removed)
        return held if held is not None and held.removed == plan.removed else plan

    def depth_measurement(self):
        """Measure the replacement input and the last output of the removable region."""
        pruner = self.pruner
        return DepthMeasurementPlan(self.measurement_key, self,
            fx_activation_site(pruner, self.spec.replacement.node),
            fx_activation_site(pruner, self.spec.end_node), self.is_dimension_changing,
            residual=True, replacement=self.spec.replacement)

    def width_measurement_groups(self):
        """Return the dependency group spanning the wider side of the addition."""
        return (addition_width_group(self),)

    def width_seeds(self, plan, regime):
        """Yield the initial channel cuts for the chosen alignment."""
        if isinstance(plan, WidthAlignmentPlan):
            yield ChannelSeed(plan.topology.seed, plan.topology.direction, plan.removed)
        else:
            yield from super().width_seeds(plan, regime)

    def region(self):
        """Describe the operations and boundaries a saved decision must still match."""
        s = self.spec
        return ((s.add_node, s.end_node, s.rule, s.replacement.coefficient, s.removable_nodes,
                 s.retained_nodes, s.member_modules, s.member_scopes, s.member_attrs,
                 s.assertion_nodes, s.mutation_nodes, s.alignment),
                (s.common_input, s.replacement.node))

    def describe(self, decision=None):
        """List the retained input, planned channel edits and removed operations."""
        s = self.spec
        entries = [f"Addition Root: {s.add_node} ({s.rule}, keep={s.replacement.node})"]
        a = s.alignment
        if a is not None:
            side = 'output' if a.expanding else 'input'
            entries.append(f"Width alignment: {a.input_channels} -> {a.output_channels}; narrow {side} to {a.low}")
            plan = (decision.addition_plan if decision is not None else
                    self.pruner._addition_state.width_plans.get(s.add_node))
            if plan is not None and plan.graph_version == self.pruner.graph_version:
                external = sorted({action.module for action in plan.actions
                                   if action.module not in self.member_names})
                entries.append(f"Retained channels: {list(plan.kept)}; external width edits: {external}")
        entries.append(_listing("Removed FX operations", s.removable_nodes))
        return entries

    def replay_width(self, removed):
        """Validate the recorded channel indices and bind them to the live graph."""
        alignment = self.spec.alignment
        if (alignment is None or not isinstance(removed, list) or len(removed) != alignment.high - alignment.low
                or any(type(i) is not int or not 0 <= i < alignment.high for i in removed)
                or len(set(removed)) != len(removed)):
            return None
        plan = self.pruner._addition_state.width_plans.get(self.spec.add_node)
        if plan is None or plan.removed != tuple(removed) or not addition_width_plan_is_current(self, plan):
            plan = bind_addition_width(self, addition_width_topology(self), tuple(removed), cache=False)
        return plan

    def member_parameters(self):
        """Only parameters actually removed; shared retained uses are excluded."""
        pruner = self.pruner
        candidates = {}
        for name in self.op_subtree_names:
            module = pruner.name_to_module.get(name)
            if module is not None:
                candidates.update((id(p), p) for p in module.parameters())
        for name in self.spec.member_attrs:
            try:
                p = pruner.model.get_parameter(name)
                candidates[id(p)] = p
            except AttributeError:
                pass
        removable, attrs = self.spec.removable_nodes, self.spec.member_attrs
        users = _parameter_users(pruner)
        # A retained call keeps a parameter, and so does a retained read of
        # it under a name the addition does not delete.
        return [p for key, p in candidates.items()
                if not any(node not in removable and (op == 'call_module' or target not in attrs)
                           for node, op, target in users.get(key, ()))]

    def prune_payload(self, group):
        """Replace the addition region, aligning widths first when required."""
        if self.spec.alignment is not None:
            return self._prune_width_aligned(group)
        self._splice_spec(self.spec)

    def graph_context(self):
        """The storage and shape analysis of the pruner's graph, which all its addition roots share."""
        return addition_context(self.pruner)

    def width_input_overlap(self, sites):
        """Deleted input invocations already accounted for by the bypass."""
        removed = set(self.spec.removable_nodes)
        calls = self.graph_context().call_sites
        # Width validation requires unique calls, so this exclusion is exact.
        return frozenset(site.module for site in sites if site.kind == 'input' and
            all(n.name in removed for n in calls[self.pruner.module_to_name[site.module]]))

    def _splice_spec(self, spec):
        pruner = self.pruner
        pruner._addition_state.invalidate_analysis()
        traced = pruner._fx_graph
        nodes = {n.name:n for n in traced.graph.nodes}
        replacement = spec.replacement.materialize(traced.graph,nodes,nodes[spec.end_node])
        _, scopes = delete.fx_splice_addition(traced,nodes[spec.end_node],replacement,
            sink_nodes=[nodes[n] for n in spec.assertion_nodes+spec.mutation_nodes])
        if any(n.op=='call_module' and n.target in spec.member_modules for n in traced.graph.nodes):
            raise RuntimeError("Addition splice left removable modules live")
        delete.delete_unused_attrs(traced,spec.member_attrs)
        pruner._delete_modules(list(spec.member_modules),extra_scope_fqns=scopes)
        if spec.replacement.coefficient == 1:
            pruner._addition_state.bypassed_nodes[spec.end_node] = spec.replacement.node


    def _prune_width_aligned(self, group):
        pruner = self.pruner
        if self.spec.graph_version != pruner.graph_version:
            raise StalePruningDecision('Stale addition group; rediscover and recalibrate before pruning')
        def proposal_for(spec, ctx):
            return Proposal(ctx.by_name[spec.add_node], ctx.by_name[spec.common_input],
                spec.replacement, frozenset(ctx.by_name[n] for n in spec.region_nodes
                if n != spec.add_node), frozenset(), spec.rule)
        try:
            plan = group._alignment_plan
            current = addition_context(pruner)
            checked, reason = validate(proposal_for(self.spec, current), current, allow_alignment=True)
            if checked != self.spec:
                raise ValueError('Addition membership or policy changed; rediscover: ' + reason)
            validate_channel_alignment(self.spec, current,
                {(a.module, a.direction): a.indices for a in plan.actions}, plan.removed)
        except ValueError as exc:
            raise RuntimeError(str(exc)) from exc
        group._apply_width()
        # The shapes on record are those of the old widths. Without them the new
        # analysis takes export's word for an operation only where the evidence
        # still matches what that operation reads.
        forget_shapes(pruner._fx_graph.graph)
        ctx = addition_context(pruner)
        original = self.spec
        proposal = proposal_for(original, ctx)
        aligned, reason = validate(proposal, ctx)
        if aligned is None or set(aligned.removable_nodes) != set(original.removable_nodes):
            raise RuntimeError('Post-width addition validation failed: ' + reason)
        self._splice_spec(aligned)
        pruner._addition_state.invalidate_width_plans()


    def __str__(self):
        return f"AdditionRoot({self.spec.add_node}: {self.spec.rule}, keep={self.spec.replacement})"


def _parameter_users(pruner):
    """``id(parameter) -> [(node, op, target)]`` for the calls and reads that use it.

    Built once per graph version and analysis generation. Every edit and
    width change ends one, and a rollback restores the state it held.
    """
    state = pruner._addition_state
    key = (pruner.graph_version, state.analysis_generation)
    if state.parameter_users is None or state.parameter_users[0] != key:
        users = {}
        for node in pruner._fx_graph.graph.nodes:
            if node.op == 'call_module':
                module = pruner.name_to_module.get(node.target)
                parameters = () if module is None else module.parameters()
            elif node.op == 'get_attr' and not tells_place(node):
                try:
                    parameters = (pruner.model.get_parameter(node.target),)
                except AttributeError:
                    parameters = ()
            else:
                continue
            for p in parameters:
                users.setdefault(id(p), []).append((node.name, node.op, node.target))
        state.parameter_users = (key, users)
    return state.parameter_users[1]


def _addition_specs(pruner):
    """Accepted addition specs, discovered once per storage analysis.

    Discovery reads only the analysis context, which
    :func:`~depth_pruning.graph.addition.state.addition_context` replaces
    whenever the graph, the policy or an analysis option changes. A repeat
    returns the same specs and restores their diagnostics.
    """
    state = pruner._addition_state
    ctx = addition_context(pruner)
    if state.discovery is not None and state.discovery[0] is ctx:
        pruner.addition_diagnostics = list(state.discovery[2])
        return state.discovery[1]
    pruner.addition_diagnostics = []
    specs = tuple(discover_in_context(ctx, diagnostics=pruner.addition_diagnostics,
        width_resolver=lambda spec, ctx: resolve_addition_width(pruner, spec, ctx)))
    state.discovery = (ctx, specs, tuple(pruner.addition_diagnostics))
    return specs
