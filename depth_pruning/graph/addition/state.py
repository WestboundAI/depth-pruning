# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""Cache graph analysis and channel selections for one pruner."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

from .context import GraphContext, Provenance, analysis_signature


@dataclass(eq=False)
class AdditionState:
    """A pruner's addition bookkeeping, shared by discovery, ranking and edits.

    The pruning transaction snapshots it and restores it in place.
    """

    #: Where each traced module came from, for exclusions and replacements.
    provenance: Provenance
    #: Width alignment chosen for each addition node in the current selection.
    width_plans: dict[str, Any] = field(default_factory=dict)
    #: Width topology per ``(graph_version, addition node)``.
    width_topologies: dict[tuple[int, str], Any] = field(default_factory=dict)
    #: Bumped whenever the ranked channel selections stop being valid.
    selection_revision: int = 0
    #: Node an identity splice removed -> the node that replaced it.
    bypassed_nodes: dict[str, str] = field(default_factory=dict)
    #: ``(signature, GraphContext)`` of the cached storage analysis.
    analysis: tuple[Any, GraphContext] | None = None
    #: Bumped whenever a cached analysis ends.
    analysis_generation: int = 0
    #: ``(GraphContext, specs, diagnostics)`` of the last addition discovery.
    discovery: tuple[GraphContext, tuple, tuple] | None = None
    #: ``((graph version, analysis generation), {id(parameter): users})``.
    parameter_users: tuple[tuple[int, int], dict[int, list]] | None = None
    #: The public call in progress, and the call that last proved :attr:`analysis`.
    call: object | None = None
    proved_in: object | None = None

    @contextmanager
    def public_call(self) -> Iterator[None]:
        """Check the graph for external edits at most once per public call.

        Nested calls share this check. Pruner edits invalidate the analysis
        immediately. A structural edit made by a callback may therefore go
        undetected until the next public call.
        """
        if self.call is not None:
            yield
            return
        self.call = object()
        try:
            yield
        finally:
            self.call = None

    def invalidate_analysis(self) -> None:
        """End the analysis generation before edits and after rollback restores."""
        self.analysis = None
        self.discovery = None
        self.parameter_users = None
        self.analysis_generation += 1

    def invalidate_width_plans(self, *, new_selection: bool = False) -> None:
        """Forget coordinated selections after graph edits or a new calibration."""
        self.width_plans = {}
        self.width_topologies = {}
        self.invalidate_analysis()
        if new_selection:
            self.selection_revision += 1

    def live_replacement(self, node: str) -> str:
        """Follow identity splices committed since an adjacent group was ranked."""
        while node in self.bypassed_nodes:
            node = self.bypassed_nodes[node]
        return node


def addition_context(pruner):
    """Reuse the graph analysis while its inputs match, checking once per outer public call."""
    state = pruner._addition_state
    cached = state.analysis
    if (cached is not None and state.call is not None and state.proved_in is state.call
            and cached[1].version == pruner.graph_version):
        return cached[1]
    options = dict(
        version=pruner.graph_version, classifier=pruner.group_builder.classifier,
        example_inputs=pruner.example_inputs, example_kwargs=pruner.example_kwargs,
        provenance=state.provenance,
        excluded_keywords=pruner.excluded_keywords, excluded_modules=pruner.excluded_modules,
        norm_types=pruner.norm_types)
    model, policy = pruner._fx_graph, pruner.addition_policy
    signature = analysis_signature(model, policy, **options)
    if cached is not None and cached[0] == signature:
        state.proved_in = state.call
        return cached[1]
    state.invalidate_analysis()
    ctx = GraphContext(model, policy, generation=state.analysis_generation,
                       traced_on=pruner._graph_builder.traced_home[0], **options)
    # Initial export analysis can record evidence in node metadata, which
    # the signature reads; nothing else in a build changes it.
    if ctx.recorded_evidence:
        signature = analysis_signature(model, policy, **options)
    state.analysis = (signature, ctx)
    state.proved_in = state.call
    return ctx
