# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""The ``with torch.no_grad():`` and ``with torch.autocast(...):`` blocks of an exported model.

``torch.export`` keeps the code of such a block as a graph of its own, and
calls it through an operator of PyTorch. The operator holds the device type
of the trace, and it is gone once the graph was saved and loaded. So each
block becomes a layer, :class:`WithBlock`, that switches gradients or
autocast where the model runs now (:mod:`~depth_pruning.graph.export.blocks`).

A model may ask whether autocast is on, and switch it off for a step only
then. :func:`autocast_on_paper` lets an export record that step, although
the trace itself runs in the number format of the weights.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
from torch.fx import GraphModule
from torch.overrides import TorchFunctionMode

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


def _nesting() -> int:
    """How many ``with torch.autocast(...):`` blocks the running code is in."""
    torch.autocast_increment_nesting()
    return torch.autocast_decrement_nesting()


class _CastsNothing(TorchFunctionMode):
    """Keeps each call of PyTorch out of an autocast that is only on paper.

    The blocks that the model itself opens work as written.
    """

    def __init__(self, kind: str):
        super().__init__()
        self.kind, self.outside = kind, _nesting()

    def __torch_function__(self, call, types, args=(), kwargs=None):
        if _nesting() > self.outside or not torch.is_autocast_enabled(self.kind):
            return call(*args, **(kwargs or {}))
        torch.set_autocast_enabled(self.kind, False)
        try:
            return call(*args, **(kwargs or {}))
        finally:
            torch.set_autocast_enabled(self.kind, True)


@contextmanager
def autocast_on_paper(device: torch.device, dtype: torch.dtype) -> Iterator[None]:
    """Let the model find autocast switched on for *device*, while no call casts anything.

    Autocast that casts to *dtype*, the number format of the weights,
    changes nothing either, so the model's own code for autocast gives the
    numbers that it gives without. An autocast that is on already stays.
    """
    kind = device.type
    if not torch.amp.is_autocast_available(kind) or torch.is_autocast_enabled(kind):
        yield
        return
    before = torch.get_autocast_dtype(kind)
    torch.set_autocast_enabled(kind, True)
    torch.set_autocast_dtype(kind, dtype)
    try:
        with _CastsNothing(kind):
            yield
    finally:
        torch.set_autocast_enabled(kind, False)
        torch.set_autocast_dtype(kind, before)
