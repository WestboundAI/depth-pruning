# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""Identify full branches and the width edits required at merges and splits.

A branch can disappear when its only consumers are merges that can
drop the operand. A numeric scale still needs an input, so pruning
``0.2 * branch(x)`` leaves ``0.2 * x``.

Pass-through operations can hide a repeated input. In
``x + identity(branch(x))``, bypassing the branch would double ``x``.
:func:`repeats_input` detects this case so the rewrite can drop the
branch operand instead.

:func:`needs_merge_width` and :func:`needs_split_width` check whether
the merge or the split feeding the branch must also change width.
"""

from __future__ import annotations

import operator

from collections.abc import Collection, Iterable

from torch.fx import Graph, Node

from depth_pruning.graph.chain_walk import ChainClassifier, NodeKind, first_data_predecessor
from depth_pruning.graph.fx_grouping import FxGroupBuilder
from depth_pruning.graph.merge_handlers import MergeOpHandler, get_handler_for_target, is_merge_target
from depth_pruning.graph.ops import (
    ADDITION_TARGETS, MULTIPLICATION_TARGETS, SPLIT_TARGETS, SUBTRACTION_TARGETS, broadcast_axes,
    is_runtime_assertion, is_shape_query,
)


_OPERATIONS = (ADDITION_TARGETS | SUBTRACTION_TARGETS, MULTIPLICATION_TARGETS)
"""The merges that make one sum or one product together."""


def _is_split_getitem(node: Node) -> bool:
    """Return *True* when *node* is a ``getitem`` indexing into a split/chunk."""
    return (
        node.op == "call_function"
        and node.target is operator.getitem
        and isinstance(node.args[0], Node)
        and node.args[0].op == "call_function"
        and node.args[0].target in SPLIT_TARGETS
    )


def readers_of(node: Node, classifier: ChainClassifier) -> list[tuple[Node, Node]]:
    """Return each consumer and the operand it reads, following pass-through nodes.

    Ignore shape queries and runtime assertions because they only inspect metadata,
    and what only changes the value in place.
    """
    readers, holders = [], [node]
    for value in holders:  # Append pass-through users to continue the walk.
        for user in value.users:
            if classifier.handed_on(user) is value:
                holders.append(user)
            elif not (is_shape_query(user) or is_runtime_assertion(user) or classifier.only_changes(user, value)):
                readers.append((user, value))
    return readers


def _source(node: Node, classifier: ChainClassifier, pruned: Collection[str] = ()) -> Node:
    """Find the source of a value, skipping pass-through nodes and the modules marked for removal."""
    while True:
        gone = node.op == "call_module" and node.target in pruned
        before = first_data_predecessor(node) if gone else classifier.handed_on(node)
        if before is None:
            return node
        node = before


def is_full_branch_removal(
    cat_input: Node,
    names_set: set[str],
    *,
    classifier: ChainClassifier | None = None,
    graph: Graph | None = None,
) -> tuple[bool, set[str]]:
    """Check whether a chain can be removed as an independent merge operand.

    Walk back from *cat_input* through the modules in *names_set* to a
    fork or split. With a classifier, the walk can also cross reshapes,
    pass-through layers and inlined scopes used only by this chain.

    Every remaining reader must be a merge that can drop the operand.
    Reject mixed consumers that would require conflicting width edits,
    such as a channel concatenation and a sum. A merge also needs a
    surviving operand, which rules out ``y * sigmoid(y)``.

    Return the decision and the names of inlined scopes to remove with
    the branch.
    """
    chain_nodes: set[Node] = set()
    admitted_scopes: set[str] = set()

    # Walk back to the input shared with the surviving path.
    current = cat_input
    while True:
        if (
            current.op == "call_module"
            and current.target in names_set
            and current.args
            and isinstance(current.args[0], Node)
        ):
            chain_nodes.add(current)
            current = current.args[0]
            continue

        if classifier is None:
            break

        kind = classifier.classify(current)

        if kind is NodeKind.STRUCTURAL_PASSTHROUGH or (
            current.op == "call_module" and len(current.users) == 1 and classifier.handed_on(current) is not None
        ):
            pred = first_data_predecessor(current)
            if pred is None:
                break
            chain_nodes.add(current)
            current = pred
            continue

        if kind is NodeKind.INLINED_COUPLED_SCOPE and graph is not None:
            if any(reader not in chain_nodes for reader, _ in readers_of(current, classifier)):
                break  # Something else reads its result, so the branch starts after it.
            scope = classifier.try_admit_inlined_scope(
                graph, current, chain_nodes, admitted_scopes,
            )
            source = None if scope is None else classifier.scope_source(scope)
            if source is None:
                break
            current = source
            continue

        break

    if current is cat_input:
        return False, set()
    start = current if classifier is None else _source(current, classifier)
    if start.target in names_set:
        return False, set()  # The first surviving input lies farther upstream.

    readers = current.users if classifier is None else [reader for reader, _ in readers_of(current, classifier)]
    fans_out = any(reader not in chain_nodes and reader.op != "output" for reader in readers)
    if not (fans_out or _is_split_getitem(current)):
        return False, set()

    # Every external consumer must be able to drop the branch.
    if classifier is not None:
        # An input cast can also feed the shortcut. Keep it outside the branch.
        chain_nodes -= {node for node in chain_nodes if _source(node, classifier) is start}
    merges: dict[Node, MergeOpHandler] = {}
    members = list(chain_nodes)
    for member in members:  # Include pass-through users discovered during the walk.
        pruned = member.op == "call_module" and member.target in names_set
        for user in member.users:
            if user in chain_nodes:
                continue
            if (user.op == "call_module" and user.target in names_set) or (
                classifier is not None and classifier.handed_on(user) is member
            ):
                chain_nodes.add(user)
                members.append(user)
                continue
            handler = get_handler_for_target(user.target) if user.op == "call_function" else None
            if not pruned or handler is None or not handler.can_detach_input(user, member):
                return False, set()
            merges[user] = handler
    for merge in merges:
        operands = merge.args[0] if isinstance(merge.args[0], (list, tuple)) else merge.args
        own = [operand for operand in operands if operand in chain_nodes]
        # Multiple positions of one member in the operand list would mean the
        # chain is still producing a value for a surviving operand.
        if len(own) == len(operands) or len(own) > len(set(own)):
            return False, set()
    if len({handler.needs_successor_dim_adjustment for handler in merges.values()}) > 1:
        return False, set()

    return True, admitted_scopes


def repeats_input(merge: Node, operand: Node, pruned: Collection[str], classifier: ChainClassifier) -> bool:
    """Check whether bypassing *operand* would repeat another input to the same sum or product.

    Follow nested operations such as ``(x + a(x)) + b(x)``. A second
    occurrence of a pruned branch does not count as a shortcut. For
    example, removing ``a`` from ``a(x) + a(x)`` should still yield ``x + x``.

    If a merge loses every term, check that its consumer can also drop
    the result. Keep broadcast operands because merging them can change
    the output shape, as in pairwise attention.
    """
    operation = next((targets for targets in _OPERATIONS if merge.target in targets), ())
    source, seen, emptied = _source(operand, classifier, pruned), set(), True
    while merge.target in operation:  # from the merge itself to the ones around it
        terms = [arg for arg in merge.args if isinstance(arg, Node) and arg is not operand]
        if emptied and (not get_handler_for_target(merge.target).can_detach_input(merge, operand)
                        or broadcast_axes(merge, terms[0])):
            return False
        for term in terms:  # Expand nested sums or products as we encounter them.
            if term is source:
                return True
            if term in seen:
                continue
            seen.add(term)
            if term.target in operation:
                terms.extend(arg for arg in term.args if isinstance(arg, Node))
            elif term.target not in pruned and (value := classifier.handed_on(term)) is not None:
                terms.append(value)
            elif _source(term, classifier, pruned) is not source:
                emptied = False  # This term stays, and with it the merge.
        readers = readers_of(merge, classifier)
        if len(readers) != 1:
            return False
        [(merge, operand)] = readers
    return False


def _only_repeats_input(nodes: Iterable[Node], pruned: Collection[str], classifier: ChainClassifier) -> bool:
    """Check that every consumer outside the pruned region would receive a repeated input."""
    exits = [(reader, operand) for node in nodes for reader, operand in readers_of(node, classifier)
             if reader.target not in pruned]
    return bool(exits) and all(repeats_input(merge, operand, pruned, classifier) for merge, operand in exits)


def is_tree_full_branch_removal(
    group_builder: FxGroupBuilder | None,
    root_name: str,
    op_names: list[str],
) -> tuple[bool, set[str]]:
    """Check whether a transform group occupies a whole branch.

    Return ``(is_full_removal, admitted_scope_fqns)``. The second item
    identifies inlined modules that must be deleted along with the named
    operations. A merge can also drop the branch if bypassing it would
    repeat another operand.
    """
    all_names = set([root_name] + op_names)
    last_name = op_names[-1] if op_names else root_name

    node = group_builder.get_node(last_name)
    if node is None:
        return False, set()

    classifier = group_builder.classifier
    nodes = [found for found in map(group_builder.get_node, all_names) if found is not None]
    if _only_repeats_input(nodes, all_names, classifier):
        return True, set()
    if any(user.op == "call_function" and is_merge_target(user.target) for user in node.users):
        return is_full_branch_removal(node, all_names, classifier=classifier, graph=node.graph)
    return False, set()


def needs_merge_width(group_builder, root_name, op_names) -> bool:
    """Return whether a merge consuming the chain needs a downstream width edit."""
    last_name = op_names[-1] if op_names else root_name
    node = group_builder.get_node(last_name)
    if node is None:
        return False

    for user in node.users:
        if user.op == "call_function":
            handler = get_handler_for_target(user.target)
            if handler is not None and handler.needs_successor_dim_adjustment:
                return True
    return False


def needs_split_width(group_builder, root_name) -> bool:
    """Check whether removing the chain also frees an unshared split or chunk output."""
    root_node = group_builder.get_node(root_name)
    if root_node is None:
        return False

    current = root_node
    while current.args and isinstance(current.args[0], Node):
        pred = current.args[0]
        if len(pred.users) > 1:
            return False  # Something else reads it, so the chunk stays.
        if _is_split_getitem(pred):
            return True
        if pred.op != "call_module":
            return False
        current = pred
    return False
