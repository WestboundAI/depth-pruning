# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""Value objects shared by addition discovery, measurement and editing."""
from __future__ import annotations

from dataclasses import dataclass
import functools
import operator

import torch


@dataclass(frozen=True)
class Replacement:
    """A retained node, optionally multiplied by the sum's coefficient.

    Keeping this expression deliberately small makes evaluation and graph
    materialization agree, including for reversed/weighted additions.
    """
    node: str
    coefficient: float = 1

    def evaluate(self, value):
        """Apply the retained coefficient to a measured activation."""
        return value if self.coefficient == 1 else value * self.coefficient

    def materialize(self, graph, nodes, before):
        """Reuse the source node or insert its scaled value before the given graph node."""
        source = nodes[self.node]
        if self.coefficient == 1:
            return source
        with graph.inserting_before(before):
            return graph.call_function(operator.mul, (source, self.coefficient))


def promote_dtypes(*dtypes):
    """The dtype that arithmetic on tensors of ``dtypes`` produces.

    Known dtypes reduce with :func:`torch.promote_types`. A symbolic one,
    such as an input's dtype, leaves ``('promote', *operands)``. Promotion
    is commutative and associative over the types arithmetic promotes
    between, so the operands form a set: nested promotions flatten,
    duplicates merge, known dtypes reduce to one, and the rest sort by
    ``repr``. Equal promotions then compare equal, and a dtype stays as
    small as the set of inputs it mixes instead of nesting once per block.
    """
    parts = set()
    for dtype in dtypes:
        nested = isinstance(dtype, tuple) and dtype and dtype[0] == 'promote'
        parts.update(dtype[1:] if nested else (dtype,))
    known = sorted((part for part in parts if isinstance(part, torch.dtype)), key=repr)
    if known:
        parts.difference_update(known)
        parts.add(functools.reduce(torch.promote_types, known))
    return parts.pop() if len(parts) == 1 else ('promote', *sorted(parts, key=repr))


@dataclass(frozen=True)
class TensorContract:
    """Inferred tensor shape, dtype and device with the source of that evidence."""
    shape: tuple
    dtype: object
    device: object
    provenance: str = "structural"


@dataclass(frozen=True)
class ChannelAlignment:
    """A width mismatch that can be resolved only by a validated channel edit."""
    axis: int
    input_channels: int
    output_channels: int

    @property
    def low(self):
        """Target width after alignment."""
        return min(self.input_channels, self.output_channels)

    @property
    def high(self):
        """Original width of the side that must lose channels."""
        return max(self.input_channels, self.output_channels)

    @property
    def expanding(self):
        """Whether the output is wider than the input."""
        return self.input_channels < self.output_channels


@dataclass(frozen=True)
class AdditionGroupSpec:
    """A validated addition group with the operations to remove and the value to retain.

    The replacement takes over every use of ``end_node``. The optional
    alignment describes the widths to reconcile before the splice.
    """
    add_node: str
    end_node: str
    common_input: str
    replacement: Replacement
    region_nodes: tuple[str, ...]
    removable_nodes: tuple[str, ...]
    retained_nodes: tuple[str, ...]
    member_modules: tuple[str, ...]
    member_scopes: tuple[str, ...]
    member_attrs: tuple[str, ...]
    claimed_names: frozenset[str]
    rule: str
    graph_version: int
    contract: TensorContract | None = None
    representative: str | None = None
    assertion_nodes: tuple[str, ...] = ()
    mutation_nodes: tuple[str, ...] = ()
    alignment: ChannelAlignment | None = None

    @property
    def identity(self):
        """The name of the addition, which names the group too."""
        return self.add_node


@dataclass(frozen=True)
class Proposal:
    """Candidate replacement for a sum, pending shape, storage and ownership checks."""
    add: object
    source: object
    replacement: Replacement
    nodes: frozenset
    internal: frozenset
    rule: str


@dataclass(frozen=True)
class Rejection:
    """Name of the rejected addition node and the reason it failed validation."""
    node: str
    reason: str
