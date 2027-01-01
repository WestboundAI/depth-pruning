# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""Match named submodules under a common parent and validate their width unit."""

from __future__ import annotations

import fnmatch
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from torch.nn import Module

from depth_pruning.custom.root import CustomRootSpec
from depth_pruning.pruning.roots.base import CustomRootBinding
from depth_pruning.pruning.width.units import ChannelUnit, UnitMatch, WidthUnit

if TYPE_CHECKING:
    from depth_pruning.pruner import DepthPruner


@dataclass(frozen=True)
class CustomRoot:
    """Declare modules to prune together and the unit to use for width edits.

    Args:
        name: Name of the declaration. Each matching parent gives one
            group, labelled ``name[parent]``.
        members: Module names or dotted paths relative to a common parent.
        width_unit: Unit of removal. The default is one channel.
        unit_scorer: Optional scorer for a non-channel unit. Otherwise
            use the unit's default scorer.
        where: Restrict matches by parent path with a glob such as
            ``"*.mlp"`` or a predicate ``(name, module) -> bool``.

    A match becomes a group only if its members form a valid region, no
    module of that region is excluded and no coarser group has claimed them.
    """

    name: str
    members: Sequence[str]
    width_unit: WidthUnit | None = None
    unit_scorer: Any = None
    where: str | Callable[[str, Module], bool] | None = None

    def __post_init__(self) -> None:
        members = (self.members,) if isinstance(self.members, str) else tuple(self.members)
        object.__setattr__(self, "members", members)
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("A custom root needs a name")
        if not members:
            raise ValueError(f"Custom root {self.name!r} declares no members")
        if len(set(members)) != len(members):
            raise ValueError(f"Custom root {self.name!r} declares a member twice")
        if self.width_unit is not None and not isinstance(self.width_unit, WidthUnit):
            raise TypeError(f"Custom root {self.name!r}: width_unit must be a WidthUnit")
        if self.unit_scorer is not None and (self.width_unit is None or isinstance(self.width_unit, ChannelUnit)):
            raise ValueError(f"Custom root {self.name!r}: unit_scorer needs a width_unit other than channels; "
                             "channel edits are scored by the pruner's width scorer")
        if self.where is not None and not (isinstance(self.where, str) or callable(self.where)):
            raise TypeError(f"Custom root {self.name!r}: where must be a glob or a callable")

    def _selects(self, parent: str, module: Module) -> bool:
        if self.where is None:
            return True
        if isinstance(self.where, str):
            return fnmatch.fnmatchcase(parent, self.where)
        return bool(self.where(parent, module))

    def matches(self, pruner: DepthPruner) -> list[tuple[str, tuple[str, ...]]]:
        """Return matching parent names and the full module paths of their members."""
        found = []
        for parent, module in pruner.name_to_module.items():
            names = tuple(f"{parent}.{member}" if parent else member for member in self.members)
            if all(name in pruner.name_to_module for name in names) and self._selects(parent, module):
                found.append((parent, names))
        return found

    def bind(self, pruner: DepthPruner) -> CustomRootBinding:
        """Validate each match with the width unit and bind the declaration to the pruner.

        Raise ``ValueError`` if the graph does not confirm a match.
        """
        unit = self.width_unit if self.width_unit is not None else ChannelUnit()
        units = []
        for parent, members in self.matches(pruner):
            draft = UnitMatch(self.name, parent, members)
            units.append((replace(draft, data=tuple(unit.check(pruner, draft))), unit, self.unit_scorer))
        key = (self.name, tuple(match for match, _, _ in units))
        return CustomRootBinding(self.name, CustomRootSpec, key, tuple(units))


__all__ = ["CustomRoot"]
