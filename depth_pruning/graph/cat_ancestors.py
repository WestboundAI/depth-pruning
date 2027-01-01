# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""Cat-ancestor analysis for width-pruning channel management.

When a transform root's FX predecessor is a ``torch.cat``, pruning the
root's input channels requires tracing backward through the cat to find
the channel-producing ancestors.  The functions here perform that
analysis and report the results as :class:`CatAncestorGroup` entries,
each carrying the ancestor module, its effective multiplier, and its
channel count.

The effective multiplier captures how many root input channels disappear
when one channel is pruned from the ancestor -- accounting for branching
at **all** intermediate ``cat`` nodes between the ancestor and the root.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from torch.fx import Node
from torch.nn import Module
from torch_pruning.dependency import DependencyGraph

from depth_pruning.graph.fx_grouping import FxGroupBuilder
from depth_pruning.graph.dependency import get_out_channels
from depth_pruning.graph.merge_handlers import get_handler_for_target

@dataclass
class CatAncestorGroup:
    """One group of ``cat`` inputs that share a common ancestor module.

    Used by :func:`analyze_cat_predecessor` to report the branch
    structure so that width-pruning can prune the ancestor instead of
    cascading incorrectly through the cat.

    ``effective_multiplier`` captures the total number of root input
    channels removed when one channel is pruned from this ancestor.  It
    accounts for branching at **all** intermediate ``cat`` nodes between
    the ancestor and the root -- not just the outermost one.
    """

    ancestor_name: str
    ancestor_module: Module
    effective_multiplier: int
    ancestor_channels: int


def walk_to_ancestors(
    name_to_module: dict[str, Module],
    dep_graph: DependencyGraph | None,
    node: Node,
) -> dict[str, int]:
    """BFS backward from *node*, collecting parameterised ancestors
    and the multiplier that each carries through intermediate cats.

    Returns a dict mapping ancestor module name to its **inner
    multiplier**: the number of channels removed from *node*'s output
    when one channel is pruned from that ancestor.  For straight-line
    paths the multiplier is 1.  When the walk crosses an intermediate
    ``cat`` (see below), the multiplier equals the number of cat
    inputs fed by that ancestor.

    ``torch.cat`` nodes are treated as barriers by default.  If no
    parameterised ancestors are found before them (e.g. the path is
    only pass-through modules like AvgPool), the deferred cat nodes
    are expanded so callers can still resolve ancestors behind them.
    """
    ancestors: dict[str, int] = {}
    visited: set[Node] = set()
    deferred_cats: list[tuple[Node, int]] = []
    queue: deque[tuple[Node, int]] = deque([(node, 1)])

    while queue:
        current, mult = queue.popleft()
        if current in visited:
            if current.op == "call_module":
                mod = name_to_module.get(current.target)
                if mod is not None and get_out_channels(dep_graph, mod) is not None:
                    ancestors[current.target] = ancestors.get(current.target, 0) + mult
            continue
        visited.add(current)

        if current.op == "call_module":
            mod = name_to_module.get(current.target)
            if mod is not None and get_out_channels(dep_graph, mod) is not None:
                ancestors[current.target] = ancestors.get(current.target, 0) + mult
                continue
            for arg in current.args:
                if isinstance(arg, Node):
                    queue.append((arg, mult))

        elif current.op == "call_function":
            handler = get_handler_for_target(current.target)
            if handler is not None and handler.needs_successor_dim_adjustment:
                deferred_cats.append((current, mult))
                continue
            # Walk only the first Node arg (trunk/skip path) of
            # element-wise ops so we trace to the highest-level
            # ancestor and skip TP-coupled lower-level ones.
            first = next(
                (a for a in current.args if isinstance(a, Node)), None,
            )
            if first is not None:
                queue.append((first, mult))

    if ancestors or not deferred_cats:
        return ancestors

    # Second pass: expand deferred cat nodes with multipliers.
    for cat_node, cat_mult in deferred_cats:
        if not cat_node.args or not isinstance(cat_node.args[0], (list, tuple)):
            continue
        input_list = [a for a in cat_node.args[0] if isinstance(a, Node)]
        counts: dict[int, int] = {}
        for arg in input_list:
            counts[id(arg)] = counts.get(id(arg), 0) + 1
        seen: set[int] = set()
        for arg in input_list:
            if id(arg) not in seen:
                seen.add(id(arg))
                queue.append((arg, cat_mult * counts[id(arg)]))

    while queue:
        current, mult = queue.popleft()
        if current in visited:
            if current.op == "call_module":
                mod = name_to_module.get(current.target)
                if mod is not None and get_out_channels(dep_graph, mod) is not None:
                    ancestors[current.target] = ancestors.get(current.target, 0) + mult
            continue
        visited.add(current)

        if current.op == "call_module":
            mod = name_to_module.get(current.target)
            if mod is not None and get_out_channels(dep_graph, mod) is not None:
                ancestors[current.target] = ancestors.get(current.target, 0) + mult
                continue
            for arg in current.args:
                if isinstance(arg, Node):
                    queue.append((arg, mult))

        elif current.op == "call_function":
            handler = get_handler_for_target(current.target)
            if handler is not None and handler.needs_successor_dim_adjustment:
                continue
            first = next(
                (a for a in current.args if isinstance(a, Node)), None,
            )
            if first is not None:
                queue.append((first, mult))

    return ancestors


def _cat_input_live_channels(
    node: Node,
    dep_graph: DependencyGraph | None,
    name_to_module: dict[str, Module],
) -> int:
    """Live channel width of the tensor feeding one ``cat`` input arm."""
    current: Node | None = node
    visited: set[Node] = set()
    while current is not None and current not in visited:
        visited.add(current)
        if current.op == "call_module":
            mod = name_to_module.get(current.target)
            if mod is not None:
                ch = get_out_channels(dep_graph, mod)
                if ch is not None and ch > 0:
                    return int(ch)
            if current.args and isinstance(current.args[0], Node):
                current = current.args[0]
                continue
            break
        if current.op == "call_function":
            first = next(
                (a for a in current.args if isinstance(a, Node)), None,
            )
            if first is not None:
                current = first
                continue
        break
    return 0


def _cat_arm_channels(
    node: Node,
    rep: str,
    dep_graph: DependencyGraph | None,
    name_to_module: dict[str, Module],
) -> int:
    """Live channel width of one ``cat`` input arm."""
    arm_ch = _cat_input_live_channels(node, dep_graph, name_to_module)
    if arm_ch > 0:
        return arm_ch
    anc_module = name_to_module.get(rep)
    if anc_module is None:
        return 0
    fallback = get_out_channels(dep_graph, anc_module)
    return int(fallback) if fallback is not None and fallback > 0 else 0


def resolve_representative(ancestor_names: frozenset[str]) -> str:
    """Pick a single representative from a non-empty set of ancestor names.

    For element-wise ops (add/mul) whose inputs have multiple
    parameterised ancestors, Torch-Pruning's dependency graph couples
    them so pruning one cascades to the others.  A deterministic choice
    (sorted first) is therefore sufficient.
    """
    if len(ancestor_names) == 1:
        return next(iter(ancestor_names))
    return sorted(ancestor_names)[0]


def analyze_cat_predecessor(
    group_builder: FxGroupBuilder,
    name_to_module: dict[str, Module],
    dep_graph: DependencyGraph | None,
    root_name: str,
) -> list[CatAncestorGroup] | None:
    """Return ancestor groups if *root_name*'s FX predecessor is a cat.

    Walks backward from the root through parameter-free ops to find a
    ``torch.cat`` node.  Each cat input is traced to its channel-
    producing ancestor module, then inputs are grouped by ancestor.

    Returns ``None`` when the predecessor is not a cat or any input's
    ancestor cannot be determined.
    """
    root_node = group_builder.get_node(root_name)
    if root_node is None:
        return None

    cat_node: Node | None = None
    current = root_node
    visited: set[Node] = set()
    while current not in visited:
        visited.add(current)
        if not current.args or not isinstance(current.args[0], Node):
            return None
        pred = current.args[0]
        if pred.op == "call_function":
            handler = get_handler_for_target(pred.target)
            if handler is not None and handler.needs_successor_dim_adjustment:
                cat_node = pred
                break
        if pred.op == "call_module":
            mod = name_to_module.get(pred.target)
            if mod is not None and get_out_channels(dep_graph, mod) is not None:
                return None
            current = pred
            continue
        return None

    if cat_node is None or not isinstance(cat_node.args[0], (list, tuple)):
        return None

    inputs = [a for a in cat_node.args[0] if isinstance(a, Node)]
    if len(inputs) < 2:
        return None

    walk_cache: dict[int, dict[str, int]] = {}
    live_width_by_ancestor: dict[str, int] = {}
    for inp in inputs:
        key = id(inp)
        if key not in walk_cache:
            anc_dict = walk_to_ancestors(name_to_module, dep_graph, inp)
            if not anc_dict:
                return None
            walk_cache[key] = anc_dict
        anc_dict = walk_cache[key]
        rep = resolve_representative(frozenset(anc_dict))
        arm_ch = _cat_arm_channels(inp, rep, dep_graph, name_to_module)
        if arm_ch > 0:
            live_width_by_ancestor[rep] = (
                live_width_by_ancestor.get(rep, 0) + arm_ch
            )

    groups: list[CatAncestorGroup] = []
    for anc_name, live_w in live_width_by_ancestor.items():
        anc_module = name_to_module.get(anc_name)
        if anc_module is None:
            return None
        out_ch = get_out_channels(dep_graph, anc_module)
        if out_ch is None or out_ch <= 0:
            return None
        if live_w % int(out_ch) != 0:
            return None
        groups.append(CatAncestorGroup(
            ancestor_name=anc_name,
            ancestor_module=anc_module,
            effective_multiplier=live_w // int(out_ch),
            ancestor_channels=int(out_ch),
        ))

    return groups
