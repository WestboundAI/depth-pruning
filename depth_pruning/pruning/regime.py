# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""The structural edit a pruning group makes.

:class:`PruneRegime` lets planners, decisions and scorers agree on a
group's edit without importing the roots, which alone classify a group
(:func:`~depth_pruning.pruning.roots.base.detect_regime`).
"""

from __future__ import annotations

from enum import Enum


class PruneRegime(Enum):
    """How a group leaves the graph: as a full branch, through a bypass, or with its addition.

    Execution, planners and scorers share it. A regime describes the
    operation, not its importance, nor whether pruning will succeed. Width
    adjustment within a partial path is needed only when dimensions differ.
    """

    FULL_BRANCH = "full_branch"
    """Remove a transform branch; merge/split neighbours absorb its width."""

    WIDTH_PARTIAL = "width_partial"
    """Align dimensions if needed, then bypass the transform and coupled ops."""

    ADDITION = "addition"
    """Replace an addition region with its validated retained expression."""
