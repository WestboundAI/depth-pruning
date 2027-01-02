# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""The ``with torch.no_grad():`` and ``with torch.autocast(...):`` blocks of an exported model.

``torch.export`` keeps the code of such a block as a graph of its own, and
calls it through an operator of PyTorch. The operator holds the device type
of the trace, and it is gone once the graph was saved and loaded. So each
block becomes a layer, :class:`WithBlock`, that switches gradients or
autocast where the model runs now (:mod:`~depth_pruning.graph.export.blocks`).
"""

from __future__ import annotations

from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
from torch.fx import GraphModule

BLOCKS_META_KEY = "depth_pruning_blocks"
"""``node.meta`` key of a step in a fresh export, for the :class:`Block` of each block around it, the outermost first."""


@dataclass(frozen=True, eq=False)
class Block:
    """One ``with`` block of a model. Two blocks that switch the same are still two.

    Attributes:
        gradients: Whether the block records gradients, or ``None`` if it switches autocast.
        autocast: What ``torch.autocast`` gets: device type, number format,
            whether it is on, and whether it caches. A device type of ``None``
            stands for the one on which the model runs.
    """

    gradients: bool | None = None
    autocast: tuple[str | None, torch.dtype | None, bool, bool | None] | None = None

    def switches(self) -> tuple:
        """What the block does, to compare it with another one."""
        return self.gradients, self.autocast

    def only_ends_autocast(self) -> bool:
        """Whether the block changes nothing where autocast is off."""
        return self.autocast is not None and not self.autocast[2]


class WithBlock(nn.Module):
    """The steps of a :class:`Block`, and what it switches while they run.

    Args:
        body: The steps.
        gradients: As in :class:`Block`.
        autocast: As in :class:`Block`.
    """

    def __init__(self, body: GraphModule, *, gradients: bool | None = None,
                 autocast: tuple[str | None, torch.dtype | None, bool, bool | None] | None = None):
        super().__init__()
        self.body = body
        self.gradients = gradients
        self.autocast = autocast

    @property
    def code(self) -> str:
        """The code of the steps, by which the analysis of additions knows the block."""
        return self.body.code

    def forward(self, *args: Any, device: torch.device | None = None) -> Any:
        """Run the steps on *args*. *device* is where the model runs, for a block that has to know it."""
        with self._switched(device):
            return self.body(*args)

    def _switched(self, device: torch.device | None) -> AbstractContextManager:
        if self.autocast is None:  # ``set_grad_enabled`` switches twice, and an export of that cannot be loaded again.
            return torch.enable_grad() if self.gradients else torch.no_grad()
        kind, dtype, enabled, cache_enabled = self.autocast
        kind = kind or device.type
        if kind == "meta":  # It has no autocast, and no numbers to cast.
            return nullcontext()
        return torch.autocast(kind, dtype if enabled else None, enabled, cache_enabled)

    def extra_repr(self) -> str:
        """What the block switches."""
        return f"gradients={self.gradients}" if self.autocast is None else f"autocast={self.autocast}"
