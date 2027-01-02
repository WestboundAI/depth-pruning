# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""Delete pruned modules from the traced graph and erase what they leave behind.

:func:`fx_rewire_and_delete` bypasses each pruned module, repairs the
merges and splits around it, and deletes the module from the model.
:func:`rewire_graph` does the graph part alone, also on an unowned
:func:`copy_graph` for dry runs. :func:`erase_orphan_subtree` erases the
nodes that a splice leaves without users, for :func:`splice_merges` and
:func:`fx_splice_addition`.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Collection, Iterable

from torch.fx import Graph, GraphModule, Node

from depth_pruning.graph.addition.adapters import call_effects
from depth_pruning.graph.chain_walk import ChainClassifier, innermost_stack_fqn
from depth_pruning.graph.devices import ask_another_tensor
from depth_pruning.graph.merge_handlers import ElementWiseHandler, get_handler_for_target
from depth_pruning.graph.ops import is_runtime_assertion, tells_place
from depth_pruning.graph.rewrite.branches import is_full_branch_removal, readers_of, repeats_input
from depth_pruning.graph.rewrite.merges import (
    detach_from_merge_nodes,
    is_self_merge,
    live_split_chunks,
    simplify_merge_nodes,
    update_split_args,
)


def fx_rewire_and_delete(
    traced: GraphModule,
    module_names: list[str],
    *,
    classifier: ChainClassifier | None = None,
    extra_scope_fqns: Iterable[str] = (),
) -> dict[str, str]:
    """Rewire the FX graph around pruned modules and clean up.

    Modifies *traced* **in-place**:

    1. Collects all ``call_module`` nodes whose targets are in
       *module_names* and detects full-branch removal positions.
    2. For each node: detaches from merge inputs, redirects users to the
       predecessor, and erases the node.
    3. Simplifies merge nodes that lost a branch; an element-wise
       ``x op x`` that existed before the prune, or that a merge after the
       removed branch now computes, is kept.
    4. Erases what is left of a removed branch and other dead code, and
       synchronises split args.
    5. Deletes orphaned submodules from the traced module hierarchy,
       including any inlined coupled scopes admitted by the backward
       branch-removal walk or passed via ``extra_scope_fqns``, and the
       identity and dropout layers of a removed branch. If that takes the
       weight that tells where the model is, another one tells it.

    Returns the FX names of values directly substituted into surviving uses.

    Raises ``RuntimeError`` before any change when a named module has more
    than one call: erasing every call would remove more than one group.
    """
    split_chunks = live_split_chunks(traced.graph)
    bypassed, admitted_scopes = rewire_graph(traced.graph, module_names, classifier=classifier,
                                             is_impure_node=module_purity(traced))
    admitted_scopes |= set(extra_scope_fqns)
    update_split_args(traced, split_chunks)

    all_delattr_names: list[str] = list(module_names) + sorted(admitted_scopes)
    deleted_prefixes: set[str] = set()
    for name in sorted(all_delattr_names, key=lambda n: n.count(".")):
        if not name:
            continue
        if any(name.startswith(p + ".") for p in deleted_prefixes):
            continue
        parts = name.split(".")
        parent = traced
        try:
            for part in parts[:-1]:
                parent = getattr(parent, part)
        except AttributeError:
            continue
        if hasattr(parent, parts[-1]):
            delattr(parent, parts[-1])
            deleted_prefixes.add(name)

    ask_another_tensor(traced)
    traced.graph.lint()
    traced.recompile()
    return bypassed


def rewire_graph(
    graph: Graph,
    module_names: Iterable[str],
    *,
    classifier: ChainClassifier | None = None,
    is_impure_node: Callable[[Node], bool] | None = None,
) -> tuple[dict[str, str], set[str]]:
    """Steps 1-4 of :func:`fx_rewire_and_delete`, on *graph* alone.

    Returns the bypassed values and the modules that go along: the coupled
    scopes the branch walk admitted, and the identity and dropout layers
    that nothing calls any more. On an unowned copy (:func:`copy_graph`)
    merge simplification folds no weights, and *is_impure_node* answers the
    dead-code purity test that FX would ask the owning module.
    """
    names_set = set(module_names)
    call_counts = Counter(
        node.target for node in graph.nodes
        if node.op == "call_module" and node.target in names_set
    )
    reused = sorted(name for name, count in call_counts.items() if count > 1)
    if reused:
        raise RuntimeError(
            f"Cannot delete {reused}: each is called more than once, and "
            "deleting one call would delete the others too."
        )

    nodes_to_rewire: list[Node] = []
    pruned_readers: set[Node] = set()
    full_removals: dict[Node, set[Node]] = {}
    admitted_scopes: set[str] = set()
    passing = _passing_modules(graph, classifier)

    self_merges = [node for node in graph.nodes if is_self_merge(node)]

    for node in graph.nodes:
        if node.op == "call_module" and node.target in names_set:
            nodes_to_rewire.append(node)
            pruned_readers.update(node.users)
            merges = [user for user in node.users if user.op == "call_function"
                      and get_handler_for_target(user.target) is not None]
            if not merges:
                continue
            # Only the module's own operand decides whether its branch goes;
            # the chain of another merge operand holds no pruned module.
            full, scopes = is_full_branch_removal(node, names_set, classifier=classifier, graph=graph)
            if full:
                admitted_scopes.update(scopes)
                for merge in merges:
                    full_removals.setdefault(merge, set()).add(node)

    bypassed = {}
    remains: list[Node] = list(full_removals)
    if classifier is not None:
        remains += _detach_repeated_input(graph, nodes_to_rewire, names_set, classifier)
    for node in nodes_to_rewire:
        detach_from_merge_nodes(node, full_removals)
        remains.append(node.args[0])
        if node.users:
            bypassed[node.name] = node.args[0].name
        node.replace_all_uses_with(node.args[0])
        graph.erase_node(node)
    erase_orphan_subtree(graph, remains)

    # Only a merge that read a pruned module lost a branch. Any other
    # element-wise merge whose operands become one value, such as ``y + x``
    # once ``y = x + conv(x)`` is ``x``, still computes ``x op x``.
    keep = self_merges + [
        node for node in graph.nodes
        if node not in pruned_readers and node.op == "call_function"
        and isinstance(get_handler_for_target(node.target), ElementWiseHandler)
    ]
    simplify_merge_nodes(graph, keep=keep)
    graph.eliminate_dead_code(is_impure_node=is_impure_node)
    return bypassed, admitted_scopes | (passing - _passing_modules(graph, classifier))


def _detach_repeated_input(
    graph: Graph, nodes: Iterable[Node], pruned: Collection[str], classifier: ChainClassifier,
) -> list[Node]:
    """Detach the operands through which a merge would read the input of a branch again, and return them.

    *nodes* are the pruned modules. All such operands are found before the
    first one goes, as each step changes what the others are compared with.
    """
    repeats: dict[Node, set[Node]] = {}
    for node in nodes:
        for merge, operand in readers_of(node, classifier):
            if repeats_input(merge, operand, pruned, classifier):
                repeats.setdefault(merge, set()).add(operand)
    for merge in list(graph.nodes):  # A merge comes before the one that it is nested in.
        operands = repeats.get(merge, ())
        if len(operands) == 2:  # Nothing is left of it, so the outer merge loses it as a whole.
            for outer, operand in readers_of(merge, classifier):
                repeats.setdefault(outer, set()).add(operand)
        elif operands:
            get_handler_for_target(merge.target).detach_input(merge, *operands)
            graph.erase_node(merge)
    return [operand for operands in repeats.values() for operand in operands]


def _passing_modules(graph: Graph, classifier: ChainClassifier | None) -> set[str]:
    """The modules *graph* calls that only hand their input on, such as identity and dropout layers."""
    return {node.target for node in graph.nodes
            if classifier is not None and node.op == "call_module" and classifier.handed_on(node) is not None}


def copy_graph(graph: Graph) -> Graph:
    """An unowned copy of *graph* with the same node names, for dry runs."""
    copy = Graph()
    value, output = copy.graph_copy(graph, {}, return_output_node=True)
    copy.output(value, type_expr=output.type)
    if [n.name for n in copy.nodes] != [n.name for n in graph.nodes]:
        raise RuntimeError("Copying the graph renamed its nodes")
    return copy


def module_purity(traced: GraphModule) -> Callable[[Node], bool]:
    """The dead-code purity test for *traced*'s graph or an unowned copy of it.

    A write in place is no dead code, even if nobody reads its result:
    ``y[:, :3].mul_(2)`` changes what later lines read of ``y``.
    """
    def is_impure(node: Node) -> bool:
        if node.users:  # It stays anyway, and most nodes do.
            return True
        if call_effects(node, traced).writes:
            return True
        if node.op == "call_module":
            return bool(getattr(traced.get_submodule(node.target), "_is_impure", False))
        return node.is_impure()
    return is_impure


def erase_orphan_subtree(
    graph: Graph,
    seeds: Iterable[Node | None],
) -> tuple[int, set[str]]:
    """Remove orphaned producers after a splice and return the count and emptied scopes.

    Revisit shared producers until no more nodes can be erased. A single
    backward pass can reach a producer before its last consumer disappears.
    Runtime assertions tied to a removed value disappear with it, and so do
    impure calls such as attention, which ``eliminate_dead_code`` keeps.

    Only report inlined scopes with no remaining nodes or live descendants.
    The caller can then delete those modules from the model hierarchy.
    """
    # Snapshot scope membership before any erasure so we can tell
    # which scopes become fully empty.
    scope_members: dict[str, set[Node]] = {}
    for node in graph.nodes:
        fqn = innermost_stack_fqn(node)
        if fqn is not None:
            scope_members.setdefault(fqn, set()).add(node)

    candidates: set[Node] = {
        n for n in seeds if isinstance(n, Node)
    }
    erased_nodes: set[Node] = set()
    erased = 0
    while True:
        progress = False
        for node in list(candidates):
            if node._erased or node.op in ("placeholder", "output"):
                candidates.discard(node)
                continue
            if not all(is_runtime_assertion(u) for u in node.users):
                continue  # keep; revisit once its users are erased
            for check in list(node.users):
                candidates.update(n for n in check.all_input_nodes if n is not node)
                graph.erase_node(check)
                erased_nodes.add(check)
                erased += 1
            inputs = list(node.all_input_nodes)
            graph.erase_node(node)
            erased_nodes.add(node)
            candidates.discard(node)
            erased += 1
            progress = True
            for inp in inputs:
                candidates.add(inp)
        if not progress:
            break

    emptied_scopes: set[str] = set()
    for fqn, members in scope_members.items():
        if members and members.issubset(erased_nodes):
            emptied_scopes.add(fqn)

    # A child call or attribute can survive even if every node tagged with
    # the parent scope is gone. Keep the parent so those paths still resolve.
    live: set[str] = set()
    for n in graph.nodes:
        if n.op in ("call_module", "get_attr") and isinstance(n.target, str) and not tells_place(n):
            live.add(n.target)
        fqn = innermost_stack_fqn(n)
        if fqn:
            live.add(fqn)
    emptied_scopes = {
        fqn for fqn in emptied_scopes
        if not any(t == fqn or t.startswith(fqn + ".") for t in live)
    }

    return erased, emptied_scopes


def splice_merges(
    traced: GraphModule,
    merges: Iterable[tuple[Node, Node, ElementWiseHandler]],
) -> tuple[int, set[str]]:
    """Detach dead operands from element-wise merges and erase their subgraphs.

    Each merge is replaced by its surviving operand and erased; the
    now-disconnected operands seed
    :func:`erase_orphan_subtree`, which cascades backward
    through the dead subgraph (RoPE muls/adds, transposes, cat,
    reshape, SDPA, projections) while preserving upstream nodes that
    still have live users elsewhere (LN output, cos/sin, attention
    mask).

    Returns ``(erased, emptied_scope_fqns)``.
    """
    erased = 0
    orphan_seeds: list[Node] = []
    for merge, pruned_input, handler in merges:
        if not handler.detach_input(merge, pruned_input):
            continue
        traced.graph.erase_node(merge)
        orphan_seeds.append(pruned_input)
        erased += 1

    cascade_erased, emptied_scopes = erase_orphan_subtree(
        traced.graph, orphan_seeds,
    )
    return erased + cascade_erased, emptied_scopes


def fx_splice_addition(
    traced: GraphModule,
    end_node: Node,
    skip: Node,
    sink_nodes: Iterable[Node] = (),
) -> tuple[int, set[str]]:
    """Replace an addition output with its validated replacement and erase the group.

    *end_node* is the root ``add`` of the sum, or the last op after it
    that belongs to the block (a post-add ReLU).  *skip* takes over its
    uses.  The skip need not be an operand: in ``(x + f1(x)) + f2(x)``
    it feeds the inner ``add``.  The other inputs of *end_node* seed the
    orphan erase, together with *sink_nodes*, user-less nodes on branch
    tensors (runtime assertions, in-place writes into branch storage)
    that would otherwise keep the branch alive.  The caller is
    responsible for having verified that the group is used only inside
    itself and through *end_node*
    (:func:`~depth_pruning.graph.addition.discovery.discover_addition_groups`); then
    every group node is erased here.

    Returns ``(erased, emptied_scope_fqns)`` like :func:`splice_merges`.
    """
    seeds = [n for n in end_node.all_input_nodes if n is not skip]
    end_node.replace_all_uses_with(skip)
    traced.graph.erase_node(end_node)
    erased, emptied_scopes = erase_orphan_subtree(
        traced.graph, seeds + list(sink_nodes),
    )
    return erased + 1, emptied_scopes


def delete_unused_attrs(traced: GraphModule, targets: Iterable[str]) -> None:
    """Delete parameters and buffers in *targets* that no ``get_attr`` still reads.

    Used after a splice so that tensors referenced only by the erased
    branch (inlined norm weights, layer scales, bias tables) leave the
    module and stop counting towards its parameters. If one of them tells
    where the model is, another one does from now on.
    """
    live = {n.target for n in traced.graph.find_nodes(op="get_attr") if not tells_place(n)}
    for target in targets:
        if target in live:
            continue
        owner_name, _, attr = target.rpartition(".")
        try:
            owner = traced.get_submodule(owner_name) if owner_name else traced
        except AttributeError:
            continue
        if hasattr(owner, attr):
            delattr(owner, attr)
    ask_another_tensor(traced)
