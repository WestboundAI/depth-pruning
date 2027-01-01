# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""Exceptions raised during tracing, ranking and pruning."""

from __future__ import annotations


class TracingError(RuntimeError):
    """No tracer produced a usable FX graph of the model.

    ``failures`` holds the reason each attempt gave, in order.
    """

    def __init__(self, failures):
        self.failures = tuple(failures) or ("no tracer gave a reason",)
        super().__init__("Cannot trace the model to an FX graph:\n"
                         + "\n".join(f"- {failure}" for failure in self.failures))


class InvalidWidthPlan(ValueError):
    """The required channel edit cannot be selected or executed safely.

    In a ranking, the group scores ``inf`` instead and keeps the message as
    its ``unsupported_reason``.
    """


class MissingMeasurements(ValueError):
    """A scorer needs gradients or calibration before it can rank the groups.

    Ranking stops because omitting a candidate could change the order.
    The error identifies the missing measurements and how to obtain them.
    """


class MissingGradients(MissingMeasurements):
    """Layers that a removal deletes or trims have no gradient where a scorer reads one.

    *source* says where it is read: at the ``"weight"``, or at the
    ``"activation"``, which calibration records. *roles* are the scorers
    that read it, ``"depth"``, ``"width"`` or both. Often only some groups
    hold such layers, so a ranking collects the error of every group before
    it stops.
    """

    _SUPPLY = {
        "weight": "run a backward pass through pruner.model before ranking. "
                  "A layer that is frozen, or that the loss does not reach, gets none",
        "activation": "run a backward pass through pruner.model in forward_fn and calibrate again. "
                      "A layer that the loss does not reach gets none",
    }

    def __init__(self, source: str, *roles: str):
        super().__init__(source, *roles)
        self.source = source
        self.roles = roles

    def __str__(self) -> str:
        readers = "Both scorers read" if len(self.roles) > 1 else f"The {self.roles[0]} scorer reads"
        return f"{readers} {self.source} gradients, and some are missing; {self._SUPPLY[self.source]}"


class StalePruningDecision(RuntimeError):
    """A previously ranked edit no longer applies to the current graph or calibration.

    Nothing was edited. Rank the groups again.
    """


class PruningBatchError(RuntimeError):
    """A later edit failed after one or more groups were removed.

    ``failed_root`` identifies the failed edit. The groups listed in
    ``committed_roots`` remain removed.
    """

    def __init__(self, failed_root, committed, cause):
        self.failed_root = failed_root
        self.committed_roots = tuple(committed)
        super().__init__(f"Pruning {failed_root} failed after committing {', '.join(committed)}: {cause}")
