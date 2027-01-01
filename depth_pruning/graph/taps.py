# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""Temporary observation points on a traced graph.

:func:`tap_nodes` lets calibration read FX node values that module hooks
cannot reach (an ``add``, a placeholder) while the model keeps running
its own generated ``forward``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import Any

from torch.fx import GraphModule, Node


@contextmanager
def tap_nodes(
    gm: GraphModule,
    taps: Mapping[str, Sequence[Callable[[Any], None]]],
) -> Iterator[None]:
    """Call ``taps[name]`` with each named node's value while the block runs.

    One user-less ``call_function`` is inserted after each named node and
    *gm* is recompiled, so keyword calls and wrapper modules behave as
    before.  On exit the inserted nodes are erased and *gm* is recompiled
    again, leaving node names and code unchanged.

    The graph remembers an erased node, and with it the node's target.
    Each target therefore reads its callbacks from a list that is emptied
    on exit, so nothing the callbacks hold outlives the block.
    """
    nodes = {n.name: n for n in gm.graph.nodes}
    inserted: list[Node] = []
    held: list[list[Callable[[Any], None]]] = []
    try:
        for name, callbacks in taps.items():
            node = nodes[name]
            held.append(list(callbacks))
            with gm.graph.inserting_after(node):
                inserted.append(gm.graph.call_function(_fx_tap(held[-1]), (node,)))
        gm.recompile()
        yield
    finally:
        for node in inserted:
            gm.graph.erase_node(node)
        for callbacks in held:
            callbacks.clear()
        gm.recompile()


def _fx_tap(callbacks: list[Callable[[Any], None]]) -> Callable[[Any], None]:
    # FX codegen names a call_function target from its ``__name__``, which
    # a partial lacks, so each tap is a named function.
    def fx_tap(value: Any) -> None:
        for callback in callbacks:
            callback(value)

    return fx_tap


__all__ = ["tap_nodes"]
