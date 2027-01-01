# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""Unified pruning group: the atomic unit of depth pruning."""

from __future__ import annotations

import gc
from collections.abc import Callable
from copy import copy
from typing import TYPE_CHECKING, Any

from torch.nn import Module

from depth_pruning.errors import InvalidWidthPlan, MissingMeasurements, StalePruningDecision
from depth_pruning.graph.addition.state import addition_context
from depth_pruning.graph.rewrite.writes import replace_shared_writes
from depth_pruning.pruning.discovery import resolve_root_spec
from depth_pruning.pruning.decision import PruningDecision
from depth_pruning.pruning.roots.base import RootSpec
from depth_pruning.pruning.transaction import pruning_transaction
from depth_pruning.pruning.width.edits import apply_width_edits

if TYPE_CHECKING:
    from depth_pruning.pruner import DepthPruner


class PruningGroup:
    """A set of operations removed together in a single transaction.

    The root describes the graph region and how to reconnect it. Ranking
    records the channel choices in :attr:`decision`. If a group cannot
    be ranked, :attr:`unsupported_reason` describes the problem.

    Inspect :attr:`label` before calling :meth:`prune`. Use :meth:`trial`
    to measure an edit and restore the model.
    """

    def __init__(
        self,
        pruner: DepthPruner,
        root_spec: RootSpec,
    ):
        self.pruner = pruner
        self.root_spec = root_spec
        self._discovery_version = getattr(pruner, "graph_version", None)
        self._discovery_rollbacks = getattr(pruner, "graph_rollbacks", 0)
        self._ranked = False
        self._decision = None
        self._score_source = None
        self.unsupported_reason = None

        self.op_subtree_names = root_spec.op_subtree_names

    # Public interface

    def get_root_module(self) -> Module | None:
        """Return the primary module that represents this group's root."""
        return self.root_spec.get_module()

    @property
    def label(self) -> str:
        """Short human-readable name for logs and rankings."""
        return self.root_spec.label

    @property
    def root_key(self):
        """The group's identity: its kind, and its key within that kind."""
        return type(self.root_spec), self.root_spec.key

    @property
    def decision(self) -> PruningDecision | None:
        """Removal decision captured during scoring, or ``None`` if none was recorded."""
        return self._decision

    def discovered_on_live_graph(self) -> bool:
        """Check that no edit or rollback has replaced the graph since discovery."""
        p = self.pruner
        return self._discovery_version == p.graph_version and self._discovery_rollbacks == p.graph_rollbacks

    def width_plan(self):
        """The transient plan used to evaluate this score, or a fresh direct selection.

        Raises ``MissingMeasurements`` instead of selecting channels from
        scores that a calibration recorded on another graph.
        """
        if hasattr(self, "_scoring_width_plan"):
            return self._scoring_width_plan
        pruner = self.pruner
        if not pruner.width_calibrated:
            call = "calibrate" if pruner.width_importance.filled_by(pruner.depth_importance) else "calibrate_width"
            raise MissingMeasurements(
                f"The width scorer is not calibrated for this graph; call pruner.{call}(forward_fn)")
        return self.root_spec.plan_width(pruner.width_importance)

    def _prepare(self):
        p = self.pruner
        if getattr(self.root_spec, "pruner", p) is not p:
            raise ValueError("Selected pruning root belongs to another pruner")
        if self._ranked and self._decision is None:
            raise ValueError(f"Cannot prune an unscored group: {self.unsupported_reason}")
        decision = self._decision
        live = copy(self)
        if decision is None:
            if not self.discovered_on_live_graph() and (
                    not self.root_spec.resolve_before_prune or self.is_dimension_changing):
                raise StalePruningDecision(f"Stale {self.root_spec.kind} group; rediscover before pruning")
            plan = None
            if self.root_spec.needs_width_selection(self.root_spec.detect_regime()):
                try:
                    plan = self.width_plan()
                except (InvalidWidthPlan, MissingMeasurements):
                    raise
                except Exception as exc:
                    raise RuntimeError(f"Could not plan {self.label}: {exc}") from exc
            decision = PruningDecision.capture(self, plan, None)
        if decision.graph_version < p._last_replacement_version:
            raise StalePruningDecision(f"Stale group after module replacement: {self.label}")
        # After an edit or a rollback the root is found again by its key, and
        # the decision is proved on the graph as it is now.
        current = decision.on_live_graph(p)
        if not current or self.root_spec.resolve_before_prune:
            root_spec = resolve_root_spec(p, decision.root)
            if root_spec is None:
                raise StalePruningDecision(f"Pruning root {decision.root[1]!r} no longer matches the graph; rediscover")
            live = PruningGroup(p, root_spec=root_spec)
        unsafe = live.root_spec.rewrite_violation()
        if unsafe:
            if not current:
                raise StalePruningDecision(f"{self.label}: {unsafe}")
            raise ValueError(f"Cannot prune {self.label}: {unsafe}")
        live._decision = decision
        live._score_source = self._score_source
        try:
            live._alignment_plan = decision.validate(live, self._score_source)
        except InvalidWidthPlan as exc:
            if current:
                raise
            raise StalePruningDecision(str(exc)) from exc
        return live

    def _apply_width(self):
        decision = self._decision
        apply_width_edits(self.root_spec, decision.edits, regime=decision.regime)

    def _commit(self, on_edited_model: Callable[[], Any] | None = None):
        """Make the edit in one transaction.

        In-place calls that the edit gave a tensor still in use then return
        new tensors, so that the edited model can be trained.

        With *on_edited_model*, the edited model always runs the example
        inputs; then the callback's result is returned and the edit undone.
        """
        edits = self._decision.edits
        affected = {a.module for edit in edits for a in edit.actions}
        trial = on_edited_model is not None
        storage = addition_context(self.pruner)
        with pruning_transaction(self.pruner, affected, keep=not trial):
            self.root_spec.prune_payload(self)
            patched = self.pruner._graph_builder.patch_graph(lambda graph: replace_shared_writes(graph, storage))
            if patched or edits or trial or self.root_spec.validate_forward:
                self.pruner._validate_edited_forward()
            if trial:
                return on_edited_model()

    def prune(self) -> None:
        """Remove this group as it was ranked, or undo the edit if it fails."""
        with self.pruner._addition_state.public_call():
            self._prepare()._commit()

    def trial(self, measure: Callable[[Module], Any]) -> Any:
        """Measure the model with this group removed, then restore it.

        Apply the same checks and channel edits as :meth:`prune`. After the
        example forward pass succeeds, return ``measure(model)`` in evaluation
        mode without gradients. The callback must preserve weights, devices
        and dtypes: of the parameters, only those the edit narrows are saved.

        If the edit fails, return ``None`` and set ``unsupported_reason``.
        A group that its ranking could not score is not tried.
        If the callback raises, propagate its error after restoring the model.
        A trial preserves earlier decisions. Scorers that run trials during
        ranking need ``scores_in_batch = True`` so decisions exist beforehand.
        """
        pruner = self.pruner
        if self._ranked and self._decision is None:
            if self.unsupported_reason is None:  # asked while this group is scored on its own
                self.unsupported_reason = ("A trial needs the group's decision; "
                                           "a scorer that tries edits while ranking sets scores_in_batch")
            return None
        edited = False

        def on_edited_model():
            nonlocal edited
            edited = True
            return pruner.measure(measure)

        try:
            with pruner._addition_state.public_call():
                return self._prepare()._commit(on_edited_model)
        except Exception as exc:
            if edited:
                raise
            self.unsupported_reason = f"Trial edit failed: {exc}"
            return None
        finally:
            # The abandoned graph and its dependency graph are reference cycles.
            gc.collect()

    def replay(self, record: dict) -> None:
        """Adopt a saved :meth:`PruningDecision.to_record` as this group's decision.

        The record may come from another process that traced the same
        model. It is accepted only if the recorded channels give the same
        region, sources and width edits on the live graph; :meth:`prune`
        or :meth:`DepthPruner.step` then applies them without selecting
        channels again. Otherwise ``ValueError`` asks for a fresh ranking.
        """
        rs, pruner = self.root_spec, self.pruner
        message = f"Width edit for {self.label} cannot be replayed; generate a fresh ranking"
        if not isinstance(record, dict):
            raise ValueError(message)
        with pruner._addition_state.public_call():
            try:
                plan = rs.replay_width(record.get("removed"))
                decision = None if plan is None else PruningDecision.capture(self, plan, pruner.depth_importance)
            except InvalidWidthPlan as exc:
                raise ValueError(f"{message}: {exc}") from exc
            sources = record.get("sources")
            if (decision is None or not isinstance(sources, list) or not all(isinstance(s, str) for s in sources)
                    or tuple(pruner._addition_state.live_replacement(s) for s in sources) != decision.sources
                    or record.get("signature") != decision.to_record()["signature"]):
                raise ValueError(message)
        pruner._addition_state.width_plans[plan.group] = plan
        self._decision, self._score_source = decision, pruner.depth_importance

    # Convenience properties (used by importance estimators)

    @property
    def is_dimension_changing(self) -> bool:
        """Whether the group's input and output differ in width, so that its removal trims channels."""
        return self.root_spec.is_dimension_changing

    # Presentation

    def __str__(self):
        sep = "-" * 64
        entries = self.root_spec.describe(self._decision)
        return "\n".join(["", sep, " " * 10 + "Pruning Group", sep,
                          *(f"[{i}] {entry}" for i, entry in enumerate(entries)), sep])
