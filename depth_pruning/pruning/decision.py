# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""Value-only pruning decisions: captured when scored, checked before pruning.

A :class:`PruningDecision` freezes the regime, region and width edits of
one scored group. :meth:`PruningDecision.validate` proves them again on the
live graph, and :meth:`PruningDecision.to_record` saves a width-aligned
addition's channels for :meth:`~depth_pruning.pruning.group.PruningGroup.replay`.
The width edits live in :mod:`depth_pruning.pruning.width.edits`.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass

from depth_pruning.errors import InvalidWidthPlan, StalePruningDecision
from depth_pruning.pruning.regime import PruneRegime
from depth_pruning.pruning.width.alignment import (
    addition_width_plan_is_current,
    addition_width_topology,
    bind_addition_width,
)
from depth_pruning.pruning.width.edits import WidthEdit, check_width_edits, freeze_width_edits
from depth_pruning.pruning.width.plans import WidthAlignmentPlan


@dataclass(frozen=True)
class PruningDecision:
    """A ranked edit with its root, graph region, channel choices and calibration revision.

    Before applying the edit, the pruner checks that the current graph
    still supports the saved decision. A mismatch can raise
    :class:`~depth_pruning.errors.StalePruningDecision`.
    """
    owner: int
    root: tuple
    graph_version: int
    graph_rollbacks: int
    calibration_revision: int
    regime: PruneRegime
    region: tuple
    sources: tuple[str, ...]
    edits: tuple[WidthEdit, ...]
    selection_revision: int | None
    addition_plan: WidthAlignmentPlan | None

    @classmethod
    def capture(cls, group, plan, scorer):
        """The decision of *group* on the graph as it is, with the channels that *plan* selects.

        Raises :class:`~depth_pruning.errors.InvalidWidthPlan` when the prune
        needs channels and *plan* is ``None``.
        """
        rs, p = group.root_spec, group.pruner
        regime = rs.detect_regime()
        if rs.needs_width_selection(regime) and plan is None:
            raise InvalidWidthPlan("Required width measurements or channel plan are missing")
        region, sources = rs.region()
        return cls(id(p), group.root_key, group._discovery_version, group._discovery_rollbacks,
                   getattr(scorer, "calibration_revision", 0),
                   regime, region, sources, freeze_width_edits(rs, plan, regime),
                   p._addition_state.selection_revision if plan is not None else None,
                   plan if isinstance(plan, WidthAlignmentPlan) else None)

    def on_live_graph(self, pruner) -> bool:
        """Check that no edit or rollback has replaced the graph since this decision was recorded."""
        return self.graph_version == pruner.graph_version and self.graph_rollbacks == pruner.graph_rollbacks

    def validate(self, group, scorer):
        """Check on the live graph that *group*'s prune still makes this edit, and return its addition plan.

        Raises :class:`~depth_pruning.errors.StalePruningDecision` after a
        calibration, or an edit that changed the group's boundary or widths,
        and :class:`~depth_pruning.errors.InvalidWidthPlan` when a width edit
        would now reach other channels.
        """
        p, rs = group.pruner, group.root_spec
        if self.owner != id(p) or self.root != group.root_key:
            raise ValueError("Pruning decision belongs to a different pruner or root")
        if self.calibration_revision != getattr(scorer, "calibration_revision", 0) or (
                self.selection_revision is not None and self.selection_revision != p._addition_state.selection_revision):
            raise StalePruningDecision(f"Stale calibration for {group.label}; rank this group again")
        region, sources = rs.region()
        if self.regime != rs.detect_regime() or self.region != region or (
                tuple(p._addition_state.live_replacement(n) for n in self.sources) != sources):
            raise StalePruningDecision(f"Pruning boundary or channel dimensions changed for {group.label}; rediscover")
        if self.regime is PruneRegime.FULL_BRANCH and (
                tuple(rs.width_seeds(None, self.regime)) != tuple(edit.seed for edit in self.edits)):
            raise InvalidWidthPlan(f"Full-branch width dependencies changed for {group.label}")
        check_width_edits(rs, self.edits, regime=self.regime)
        plan = self.addition_plan
        if plan is not None:
            if self.on_live_graph(p):
                if not addition_width_plan_is_current(rs, plan):
                    raise StalePruningDecision("Stale addition width plan; rediscover and recalibrate")
            else:
                topology = addition_width_topology(rs)
                if (topology.seed, topology.direction, topology.high, topology.low) != (
                        plan.topology.seed, plan.topology.direction, plan.topology.high, plan.topology.low):
                    raise InvalidWidthPlan("Addition width boundary changed")
                plan = bind_addition_width(rs, topology, plan.removed, cache=False)
                if plan.actions != self.addition_plan.actions:
                    raise InvalidWidthPlan("Addition width actions changed")
                p._addition_state.width_plans[plan.group] = plan
        return plan

    def to_record(self) -> dict:
        """Serialize a width-aligned addition's channel choices for :meth:`PruningGroup.replay`.

        The record contains removed indices, source values and a signature
        of the affected region and channel edits. Other decisions raise
        ``ValueError``.
        """
        plan = self.addition_plan
        if plan is None:
            raise ValueError("Only a width-aligned addition group's decision can be recorded")
        geometry = json.dumps((self.region, self.edits, plan.actions), default=asdict,
                              sort_keys=True, separators=(",", ":"))
        return {"removed": list(plan.removed), "sources": list(self.sources),
                "signature": hashlib.sha256(geometry.encode()).hexdigest()}
