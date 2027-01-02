# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""The single-entry, single-exit region that a set of modules spans in an FX graph.

A custom root removes its members as one group, and the prune replaces the
region they span by the value they read. :func:`find_module_region` finds
that region from the graph alone:

1. **Entry.** Each member is called once, and every input of a member call
   that does not come from the region itself is one value: the entry.
   Self-attention reads its hidden state there. A member may read another
   member's output, so chained projections fit too.
2. **Meeting point.** Walking the graph in order from the member calls,
   the first node at which every path from the members has met: SDPA for
   attention, the gated product for a SwiGLU. Side inputs, such as rotary
   tables or a mask, may enter anywhere, but a transform module, such as a
   Linear, that feeds only the region must be a member. A path that first
   reaches a graph output, such as a key/value cache, or a transform that
   is not a member, rejects the match.
3. **Exit.** From the meeting point, the walk follows the single user of
   each node while that user's only tensor input is the node (transposes,
   reshapes, dropout), and stops before a module with parameters or
   buffers, a merge with an operand from outside, or a graph output. The
   last node it reaches is the exit.

The entry and the exit are the group's input and output: calibration
measures them, and the prune replaces the exit by the entry. A size read
from inside the region may only be used there or by what feeds the region
alone, such as a mask, because the prune erases both. The finder reads
operations, module calls and module scopes; the only module names it reads
are the members it is given.
"""

from __future__ import annotations

import operator
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

import torch
from torch.fx import GraphModule, Node

from depth_pruning.graph.chain_walk import innermost_stack_fqn
from depth_pruning.graph.ops import is_runtime_assertion, is_shape_query, tells_place

_SIZE_ARITHMETIC = frozenset({
    operator.getitem, operator.add, operator.sub, operator.mul, operator.floordiv,
    operator.truediv, operator.neg,
})


@dataclass(frozen=True)
class ModuleRegion:
    """The graph a custom root removes, from its entry to its exit.

    ``calls`` are the member calls, in the order the members were given.
    ``meet`` is the first node where every path from them has met, and
    ``nodes`` holds every node from the member calls to ``exit``. Side
    inputs that enter the region are not among them. ``coupled`` names the
    other modules called inside the region or only for it, in graph order;
    ``scopes`` the module scopes below the members' parent that no module
    call stands for and whose nodes all lie inside it or feed only it, such
    as an inlined norm; and ``attrs`` the tensors that only the region
    reads through ``get_attr``.
    """

    entry: Node
    exit: Node
    meet: Node
    calls: tuple[Node, ...]
    nodes: frozenset[Node]
    coupled: tuple[str, ...]
    scopes: tuple[str, ...]
    attrs: tuple[str, ...]


def _is_size(node: Node) -> bool:
    """Whether *node* computes a size from shape queries alone, such as ``x.size(0)`` or ``x.shape[1] * 2``."""
    if is_shape_query(node):
        return True
    if node.op != "call_function" or node.target not in _SIZE_ARITHMETIC:
        return False
    inputs = node.all_input_nodes
    return bool(inputs) and all(_is_size(n) for n in inputs)


def _ignored(node: Node) -> bool:
    """A user that reads no tensor data from its input: a size, or a runtime check with no users."""
    return is_runtime_assertion(node) or _is_size(node)


def _tensor_inputs(node: Node) -> list[Node]:
    return [n for n in node.all_input_nodes if not _is_size(n)]


def _has_state(gm: GraphModule, node: Node) -> bool:
    """Whether the module a ``call_module`` *node* calls holds parameters or buffers."""
    module = gm.get_submodule(node.target)
    return next(module.parameters(), None) is not None or next(module.buffers(), None) is not None


def _parent(names: Sequence[str]) -> str:
    """The deepest module that holds every name in *names*: their longest common dotted prefix."""
    parts = [name.split(".")[:-1] for name in names]
    common: list[str] = []
    for level in zip(*parts):
        if any(part != level[0] for part in level):
            break
        common.append(level[0])
    return ".".join(common)


def _all_scope_nodes(gm: GraphModule) -> Callable[[str], Iterable[Node]]:
    """Every node of each innermost module scope, read in one pass over the graph."""
    by_scope: dict[str, list[Node]] = {}
    for node in gm.graph.nodes:
        scope = innermost_stack_fqn(node)
        if scope is not None:
            by_scope.setdefault(scope, []).append(node)
    return lambda fqn: by_scope.get(fqn, ())


def _side_nodes(region: set[Node], entry: Node) -> set[Node]:
    """The nodes outside *region* whose every user lies in it or among them, such as a rotary unsqueeze.

    The entry is never one: the prune hands it the exit's uses. A runtime
    check with no users counts as no user.
    """
    side: set[Node] = set()
    stack = [n for node in region for n in node.all_input_nodes if n not in region]
    while stack:
        node = stack.pop()
        if node in side or node in region or node is entry or node.op in ("placeholder", "output") or tells_place(node):
            continue
        if all(user in region or user in side or (is_runtime_assertion(user) and not user.users)
               for user in node.users):
            side.add(node)
            stack.extend(node.all_input_nodes)
    return side


def _is_tensor_attr(gm: GraphModule, target: str) -> bool:
    """Whether *target* names a tensor of *gm*, such as a parameter or a buffer, rather than a submodule."""
    owner_name, _, attr = target.rpartition(".")
    try:
        owner = gm.get_submodule(owner_name) if owner_name else gm
    except AttributeError:
        return False
    return isinstance(getattr(owner, attr, None), torch.Tensor)


def _escape(live: Iterable[Node], order: dict[Node, int]) -> str | None:
    """The reason when a still-open path of the region is a graph output."""
    for node in sorted(live, key=order.__getitem__):
        if any(user.op == "output" for user in node.users):
            return f"{node.name} leaves the region as a graph output before the members' paths meet"
    return None


def find_module_region(
    gm: GraphModule,
    members: Sequence[str],
    is_transform: Callable[[str], bool],
    *,
    scope_nodes: Callable[[str], Iterable[Node]] | None = None,
) -> ModuleRegion | str:
    """Find the region spanned by *members* in *gm*, or explain why they cannot form a region.

    *is_transform* says whether the module called at a name is a transform,
    such as a Linear or a convolution: one that is not a member must not
    lie between the members and their meeting point. *scope_nodes* gives
    every node of a module scope; without it the graph is read once.
    """
    if not members:
        return "no members were given"
    member_set = set(members)
    nodes = list(gm.graph.nodes)
    order = {node: i for i, node in enumerate(nodes)}
    calls: dict[str, list[Node]] = {name: [] for name in members}
    for node in nodes:
        if node.op == "call_module" and node.target in member_set:
            calls[node.target].append(node)
    for name in members:
        if len(calls[name]) != 1:
            return f"{name} is not called in the graph" if not calls[name] else \
                f"{name} is called {len(calls[name])} times"
    member_calls = tuple(calls[name][0] for name in members)
    call_set = set(member_calls)

    # Walk in graph order until every path from the members has met.
    region: set[Node] = set()
    open_users: dict[Node, int] = {}
    live: set[Node] = set()
    entries: dict[Node, None] = {}
    remaining = len(call_set)
    meet = None
    for node in nodes[min(order[call] for call in member_calls):]:
        if node not in call_set and (not any(n in region for n in node.all_input_nodes) or _ignored(node)):
            continue
        if node.op == "output":
            return _escape(live, order) or "the members' paths never meet before the graph output"
        if node in call_set:
            remaining -= 1
            for n in _tensor_inputs(node):
                if n not in region:
                    entries.setdefault(n)
        elif node.op == "call_module" and is_transform(node.target):
            return _escape(live, order) or (
                f"{node.target} lies between the members and the node where their paths meet")
        for n in node.all_input_nodes:
            if n in live:
                open_users[n] -= 1
                if not open_users[n]:
                    live.discard(n)
        region.add(node)
        open_users[node] = sum(1 for user in node.users if not _ignored(user))
        if open_users[node]:
            live.add(node)
        elif node in call_set:
            return f"the output of {node.target} is not used"
        if not remaining and live == {node}:
            meet = node
            break
    if meet is None:
        return "the members' paths never meet in one node"
    if len(entries) != 1:
        if not entries:
            return "the members read no value from outside the region"
        return (f"the members read {len(entries)} different values from outside the region: "
                f"{', '.join(n.name for n in entries)}")
    (entry,) = entries

    # Follow the single user of each node while it only carries the value on.
    exit_node = meet
    while True:
        users = [user for user in exit_node.users if not _ignored(user)]
        if len(users) != 1:
            break
        (user,) = users
        if user.op not in ("call_function", "call_method", "call_module") or _tensor_inputs(user) != [exit_node]:
            break
        if user.op == "call_module" and (user.target in member_set or _has_state(gm, user)):
            break
        region.add(user)
        exit_node = user

    # A size read inside the region must stay inside: the prune erases it, and what feeds only the region.
    side = _side_nodes(region, entry)
    sizes: set[Node] = set()
    stack = [user for node in region if node is not exit_node for user in node.users if _ignored(user)]
    while stack:
        size = stack.pop()
        if size in sizes:
            continue
        sizes.add(size)
        for user in size.users:
            if user in region or user in side:
                continue
            if not _ignored(user):
                return f"{size.name}, a size read inside the region, is used outside it by {user.name}"
            stack.append(user)

    for node in sorted(side, key=order.__getitem__):
        if node.op == "call_module" and is_transform(node.target):
            return f"{node.target} feeds only the region but is not a member"
    parent = _parent(members)
    inside = region | side
    coupled = tuple(dict.fromkeys(
        node.target for node in sorted(inside, key=order.__getitem__)
        if node.op == "call_module" and node not in call_set
    ))
    live_modules = {node.target for node in nodes if node.op == "call_module" and node not in inside}
    scope_nodes = scope_nodes or _all_scope_nodes(gm)
    candidates = {innermost_stack_fqn(node) for node in inside} - {None}
    prefix = f"{parent}." if parent else ""
    scopes = tuple(sorted(
        scope for scope in candidates
        if scope.startswith(prefix) and scope != parent and scope not in member_set and scope not in coupled
        and not any(name == scope or name.startswith(f"{scope}.") for name in live_modules | member_set)
        and all(node in inside for node in scope_nodes(scope))
    ))
    attrs = tuple(sorted(node.target for node in side
                         if node.op == "get_attr" and _is_tensor_attr(gm, node.target)))
    return ModuleRegion(entry, exit_node, meet, member_calls, frozenset(region), coupled, scopes, attrs)


__all__ = ["ModuleRegion", "find_module_region"]
