# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""Checks applied equally to built-in rules, custom rules and overrides."""
from __future__ import annotations

from numbers import Real
import math
from collections.abc import Iterable
from torch import nn
from torch.fx import Graph, Node
from .context import GraphContext

from depth_pruning._types import is_conv, is_forward_conv, is_linear
from depth_pruning.graph.chain_walk import NodeKind, innermost_stack_fqn
from depth_pruning.graph.merge_handlers import get_handler_for_target
from depth_pruning.graph.ops import (
    ADDITION_NAMES, CAT_NAMES, MULTIPLICATION_NAMES, data_inputs, is_runtime_assertion, is_shape_query, operands,
    target_name, tells_place,
)
from .adapters import bind_add
from .rules import eligible
from .spec import AdditionGroupSpec


def private_dependencies(nodes: set[Node], skip: Node) -> set[Node]:
    """*nodes* plus the upstream nodes read only by them.

    Such producers (a norm weight behind a ``.to(float32)`` cast, a
    bias table) die with the branch; runtime assertions on them do not
    count as reads.  The skip survives, so the walk stops there.
    """
    private = set(nodes)
    stack = [p for n in nodes for p in n.all_input_nodes]
    while stack:
        node = stack.pop()
        if node in private or node is skip or node.op == "placeholder" or tells_place(node):
            continue
        if all(u in private or is_runtime_assertion(u) for u in node.users):
            private.add(node)
            stack.extend(node.all_input_nodes)
    return private


def owned_members(nodes: set[Node], idx: GraphContext) -> tuple[list[str], list[str]]:
    """``call_module`` targets and inlined scopes used only by *nodes*, in graph order."""
    ordered = sorted(nodes, key=idx.order.__getitem__)
    modules: list[str] = []
    for node in ordered:
        target = node.target
        if node.op != "call_module" or not isinstance(target, str) or target in modules:
            continue
        if all(site in nodes for site in idx.call_sites.get(target, ())):
            modules.append(target)
    module_set = set(modules)
    scopes = [
        fqn for fqn in dict.fromkeys(innermost_stack_fqn(n) for n in ordered)
        if fqn and fqn not in module_set and idx.owned_privately(fqn, nodes)
    ]
    return modules, scopes


def block_scope(names: Iterable[str]) -> str:
    """Longest module path shared by the parents of *names*; ``""`` if none."""
    parents = [name.split(".")[:-1] for name in names]
    shared: list[str] = []
    for parts in zip(*parents):
        if len(set(parts)) > 1:
            break
        shared.append(parts[0])
    return ".".join(shared)


def scope_output(scope: frozenset[Node], feed: Node) -> Node | None:
    """The one node through which *scope* is read, when only *feed* flows in.

    Besides *feed*, the scope may read only ``get_attr`` weights, and
    every other scope node must be used inside the scope or by runtime
    assertions.
    """
    if not scope or any(
        pred not in scope and pred is not feed and pred.op != "get_attr"
        for node in scope for pred in data_inputs(node)
    ):
        return None
    outputs = [
        n for n in scope
        if any(u not in scope and not is_runtime_assertion(u) for u in n.users)
    ]
    return outputs[0] if len(outputs) == 1 else None


def alias_violation(end, replacement, removed, ctx):
    """Explain a storage conflict caused by this replacement, or return an empty string."""
    if replacement.coefficient != 1:
        return ''  # multiplication creates storage
    return substitution_violation(end, ctx.by_name[replacement.node], removed, ctx)


def substitution_violation(end, source, removed, ctx):
    """Why retained code reading *source* in place of *end* is unsafe, or ''.

    An in-place write that reached *end*'s storage must not reach storage
    that is still observed through *source*, and a write to *source*'s
    storage must not reach readers that saw *end* before it.
    """
    old_root,new_root=ctx.root.get(end,end),ctx.root.get(source,source)
    if old_root is new_root:
        return ''
    boundary=ctx.order[end]
    old_readers=[n for n in ctx._readers.get(old_root,()) if n not in removed and ctx.order[n]>boundary]
    old_readers += [n for n in ctx.graph.nodes if n.op=='output' and old_root in ctx.roots(n.all_input_nodes)]
    source_live=new_root.op in ('placeholder','get_attr') or new_root in ctx.output_roots or any(
        n not in removed and n is not end and ctx.order[n]>boundary for n in ctx._readers.get(new_root,()))
    for writer,roots in ctx.written.items():
        if writer in removed or ctx.order[writer]<=boundary:
            continue
        if old_root in roots and source_live:
            return 'replacement introduces observable downstream mutation through an alias'
        if new_root in roots and any(ctx.order[r]>ctx.order[writer] for r in old_readers):
            return 'later retained-input write would change the replacement output'
    # Unknown module effects cannot prove separation after the replacement.
    if any(n in ctx.unsupported for n in old_readers):
        return 'unknown downstream storage effects'
    return ''


def effects_in_rewrite_reach(ctx: GraphContext) -> bool:
    """Whether an FX rewrite could expose an in-place write or an unknown effect.

    The rewrites that prune transform roots (module bypass, merge detach
    and simplification) replace only ``call_module`` nodes, merge nodes and
    ``call_module`` operands, by values that a ``call_module`` or merge node
    reads. Every replacement precedes the writes
    :func:`substitution_violation` asks about. So a write cannot be exposed
    when the writer is no merge and no value that aliases its storage and
    runs before it is a ``call_module`` node, a merge, or read by one.
    Unknown effects are always in reach. A rewrite that replaces other
    values must check every write instead.
    """
    if ctx.unsupported:
        return True
    aliases: dict[Node, list[Node]] = {}
    for node, roots in ctx.held.items():
        for root in roots:
            aliases.setdefault(root, []).append(node)

    def merge(node: Node) -> bool:
        return node.op == "call_function" and get_handler_for_target(node.target) is not None

    def rewritable(node: Node) -> bool:
        return node.op == "call_module" or merge(node)

    for writer, roots in ctx.written.items():
        if merge(writer):
            return True  # a merge that loses an operand changes the write itself
        here = ctx.order[writer]
        for root in roots:
            for node in aliases.get(root, ()):
                if ctx.order[node] < here and (rewritable(node) or any(map(rewritable, node.users))):
                    return True
    return False


def rewrite_violation(ctx: GraphContext, edited: Graph) -> str:
    """Why *edited*, a rewrite of ``ctx.graph``, is unsafe for in-place writes, or ''.

    Nodes are matched by name. A kept node that reads a different value
    than before is one substitution, checked like an addition's
    replacement; nodes missing from *edited* are the removed region.
    Several substitutions can join tensors that each of them alone keeps
    apart, so they are checked together as well.
    """
    kept = {node.name: node for node in edited.nodes}
    removed = {node for node in ctx.graph.nodes if node.name not in kept}
    replaced: dict[Node, tuple[Node, Node]] = {}
    for node in ctx.graph.nodes:
        new = kept.get(node.name)
        if new is None:
            continue
        before, after = _input_names(node), _input_names(new)
        if before == after:
            continue
        if len(before) != len(after):
            # A merge lost an operand; it still writes fresh storage unless it writes in place.
            if node in ctx.written:
                return f'the rewrite changes the inputs of the in-place {node.name}'
            continue
        for old, name in zip(before, after):
            if old == name:
                continue
            end, source = ctx.by_name[old], ctx.by_name.get(name)
            if source is None:
                return f'the rewrite feeds {node.name} a value that was not in the graph'
            reason = substitution_violation(end, source, removed, ctx)
            if reason:
                return f'{reason} (reading {name} for {old})'
            if ctx.root[end] in removed:
                replaced.setdefault(ctx.root[end], (source, end))
    return _joint_violation(ctx, edited, removed, replaced)


def _joint_violation(ctx: GraphContext, edited: Graph, removed: set[Node],
                     replaced: dict[Node, tuple[Node, Node]]) -> str:
    """Why the substitutions of a rewrite are unsafe together, or ''.

    Each kept node must see the same in-place write in each tensor that it
    reads as before the edit, or none. *replaced* gives for each tensor
    that is gone the value read instead, and the removed node that it
    stands for: a removed layer hands on what it read. Where no two of
    them become one tensor, :func:`substitution_violation` is enough.
    """
    def joined(root: Node) -> Node:
        while root in replaced:
            root = ctx.root[replaced[root][0]]
        return root

    if len({joined(root) for root in replaced}) == len(replaced):
        return ''

    def last_writes(storage: GraphContext, value: Node, reader: Node) -> list[str | None]:
        """The last write that *reader* sees in each tensor that *value* holds."""
        return [last_write(storage, root, reader) for root in storage.held[value]]

    def last_write(storage: GraphContext, root: Node, reader: Node) -> str | None:
        while True:
            writes = [w for w in storage.writes_between(root, root, reader) if w not in removed]
            if writes or root not in replaced:
                return writes[-1].name if writes else None
            value, reader = replaced[root]
            root = storage.root[value]

    after = ctx.after_edit(edited)
    for node in edited.nodes:
        if is_shape_query(node):
            continue
        old = ctx.by_name[node.name]
        expected = iter([last_writes(ctx, ctx.by_name[name], old) for name in _input_names(old)])
        for name in _input_names(node):
            # A merge may have lost an operand. The others keep their order.
            if last_writes(after, after.by_name[name], node) not in expected:
                return ('replacements together introduce observable downstream mutation through an alias '
                        f'({node.name} reads {name})')
    return ''


def _input_names(node: Node) -> list[str]:
    return [value.name for value in operands(node)]


def _tail(proposal, nodes, ctx):
    modules,scopes=owned_members(nodes,ctx)
    block=block_scope(modules+scopes)
    end=proposal.add
    explicit = dict(ctx.policy.boundaries).get(proposal.add.name)
    if explicit == end.name:
        return end
    while True:
        users=[u for u in end.users if not is_runtime_assertion(u)]
        if not users:
            return end
        node=users[0]
        op=ctx.operation(node)
        owner=str(node.target) if node.op=='call_module' else innermost_stack_fqn(node)
        inlined = (ctx.classifier is not None and
                   ctx.classifier.classify(node) is NodeKind.INLINED_COUPLED_SCOPE)
        if len(users) != 1 and not inlined:
            return end
        if not inlined and (op is None or not op.tail or node.all_input_nodes!=[end]):
            return end
        if not owner and not explicit:
            return end
        if not explicit and block and not (owner==block or owner.startswith(block+'.')):
            return end
        if not explicit and not block and (ctx.is_norm(owner) or (op and op.kind=='norm')):
            return end
        if ctx.excluded(owner):
            return end
        if inlined:
            scope = ctx.classifier.scope_nodes(ctx.graph, owner)
            if any(user not in scope for user in users):
                return end
            output = scope_output(scope, end)
            if output is None:
                return end
            nodes.update(scope)
            end = output
        else:
            nodes.add(node)
            end=node
        if explicit == end.name:
            return end


def validate(proposal, ctx, *, allow_alignment=False):
    """Return a validated addition spec and an empty reason, or ``(None, reason)`` on rejection."""
    coefficient = proposal.replacement.coefficient
    if not isinstance(coefficient, Real) or not math.isfinite(coefficient):
        return None, 'unsupported replacement coefficient'
    add,source=proposal.add,proposal.source
    if ctx.excluded(''):
        return None,'excluded model scope'
    if add not in ctx.order or bind_add(add,ctx) is None:
        return None,'invalid addition root'
    if source not in ctx.order or source.op=='get_attr':
        return None,'invalid common activation input'
    replacement=ctx.by_name.get(proposal.replacement.node)
    if replacement is None or ctx.order[replacement]>=ctx.order[add]:
        return None,'replacement is not available before addition'
    if replacement is not source and replacement not in proposal.nodes:
        return None,'replacement outside proposed region'
    nodes=set(proposal.nodes)
    if not any(eligible(n,ctx) for n in nodes):
        return None,'no recognized activation-dependent branch'
    scope=innermost_stack_fqn(add)
    root_op=ctx.operation(add)
    if scope and ctx.is_norm(scope):
        return None,'addition is internal to a semantic normalization'
    if root_op is not None and root_op.atomic:
        return None, f'addition is internal to {scope or "an atomic operation"}'
    # A custom rule cannot hide dependencies or side effects by supplying a
    # smaller node set than the graph region actually requires.
    binding=bind_add(add,ctx)
    required=ctx.bounded_region(binding.operands,source,add)
    if not required.issubset(nodes):
        return None,'proposal omits branch dependencies'
    if any(o is not source and o not in required for o in binding.operands):
        return None,'operands do not share the proposed activation boundary'
    nodes |= {u for n in nodes for u in n.users if is_runtime_assertion(u)}
    end=_tail(proposal,nodes,ctx)
    explicit = dict(ctx.policy.boundaries).get(add.name)
    if explicit is not None and explicit != end.name:
        return None, 'invalid or unsafe post-add output boundary'
    nodes |= {u for n in nodes for u in n.users if is_runtime_assertion(u)}
    retained=ctx.bounded_region([replacement],source,add) if replacement is not source else set()
    if replacement is not source:
        retained.add(replacement)
    removed=(nodes-retained) | {add}
    if end is not add:
        removed.add(end)
    if not any(eligible(n,ctx) for n in removed):
        return None,'no removable branch operation'
    for n in removed:
        if n in ctx.unsupported:
            return None,ctx.unsupported[n]
        for owner in ctx.owners(n):
            if ctx.excluded(owner):
                return None,f'excluded operation: {owner}'
        # Functional/inlined uses still belong to their parameter-owning scope.
        for dependency in n.all_input_nodes:
            if dependency.op=='get_attr' and ctx.excluded(str(dependency.target)):
                return None,f'excluded functional resource: {dependency.target}'
        if n is end:
            continue
        # The users are enough even if n writes storage. A later reader of that
        # storage names a removed node, which then has it as a user, or it reads
        # end or something made from end, and end is replaced for all readers.
        if any(u not in removed for u in n.users):
            return None,f'escaping removed result: {n.name}'
    for n in removed - {add}:
        for root in ctx.written.get(n,()):
            if root not in removed:
                return None,f'{n.name} writes storage outside the removable region'
    # A root add may also update a private skip temporary (h += F(h)).
    # A caller input/buffer or an older alias observed outside the region is
    # never private, even if the graph returns the root add as well.
    for root in ctx.written.get(add,()):
        if root not in removed:
            if root.op in ('placeholder', 'get_attr') or root in ctx.unsupported:
                return None,'root addition writes externally visible or retained storage'
            observers = list(ctx._readers.get(root, ()))
            observers.extend(n for n in ctx.graph.nodes if n.op == 'output')
            if any(
                user not in removed and any(
                    ctx.root.get(value, value) is root and
                    ctx.order[value] < ctx.order[add]
                    for value in user.all_input_nodes
                )
                for user in observers
            ):
                return None, 'root addition writes an externally observed skip alias'
    ok,reason=ctx.compatible(replacement,end)
    alignment = None
    if not ok:
        if proposal.rule == 'siblings' and replacement is source and ctx.policy.channel_alignment:
            alignment = ctx.channel_alignment(replacement, end)
        if alignment is None:
            return None,reason
        if not allow_alignment:
            return None,'channel shape alignment requires a pruning context'
    reason=alias_violation(end,proposal.replacement,removed,ctx)
    if reason:
        return None,reason
    private=private_dependencies(removed,source)-retained
    modules,scopes=owned_members(removed-{add},ctx)
    claimed_modules,claimed_scopes=owned_members(nodes,ctx)
    attrs=tuple(dict.fromkeys(n.target for n in sorted(private,key=ctx.order.__getitem__)
                             if n.op=='get_attr' and all(a in private for a in ctx.attr_nodes.get(n.target,()))))
    if any(ctx.excluded(str(n)) for n in modules+scopes+list(attrs)):
        return None,'excluded removal ownership'
    order=lambda ns: tuple(n.name for n in sorted(ns,key=ctx.order.__getitem__))
    representatives=[m for m in modules if ctx.is_transform(m)]
    return AdditionGroupSpec(
        add.name,end.name,source.name,proposal.replacement,order(nodes|{add}),order(removed),
        order(retained),(tuple(modules)),tuple(scopes),attrs,
        frozenset(claimed_modules+claimed_scopes+[str(n.target) for n in removed if n.op=='call_module']),proposal.rule,ctx.version,
        ctx.contract(end),representatives[-1] if representatives else None,
        tuple(n.name for n in sorted(removed,key=ctx.order.__getitem__) if is_runtime_assertion(n)),
        tuple(n.name for n in sorted(removed,key=ctx.order.__getitem__) if n in ctx.written and not n.users),
        alignment,
    ),''


def validate_channel_alignment(spec, ctx, edits, removed):
    """Propagate removed channel slots through FX, check every affected edge and prove the aligned shapes."""
    masks = {key: set(indices) for key, indices in edits.items()}
    changed = {}
    calls = ctx.call_sites
    affected = {name for name, _ in masks}
    tensor_owners = ctx.tensor_owners
    for name in affected:
        module = ctx.module(name)
        if ctx.excluded(name):
            raise ValueError(f'excluded width resource: {name}')
        if len(calls.get(name, ())) != 1:
            raise ValueError(f'Width edit of reused or inlined module is unsupported: {name}')
        if any(len(tensor_owners[id(t)]) != 1
               for t in (*module.parameters(recurse=False), *module.buffers(recurse=False))):
            raise ValueError(f'Shared width parameter or buffer is unsupported: {name}')
        if not (is_linear(module) or is_forward_conv(module)) and not ctx.preserves_channels(calls[name][0]):
            raise ValueError(f'Unsupported width module: {name}')
        if isinstance(module, (nn.Conv1d, nn.ConvTranspose1d, nn.ConvTranspose2d, nn.ConvTranspose3d)):
            raise ValueError(f'Unsupported channel layout or transpose convolution: {name}')
    for node in ctx.graph.nodes:
        inputs = [p for p in node.all_input_nodes if ctx.channel_count(p) is not None]
        incoming = [changed.get(p, set()) for p in inputs]
        active = any(incoming)
        if node.op == 'output':
            if active:
                raise ValueError('Width alignment would change a public output shape')
            continue
        if is_runtime_assertion(node):
            if active:
                raise ValueError('Width-dependent runtime assertion cannot be rewritten')
            continue
        if is_shape_query(node):
            continue
        if node.op == 'call_module' and isinstance(ctx.module(node.target), (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d)):
            name = str(node.target)
            if len(inputs) != 1:
                raise ValueError('Ambiguous dense input channel mapping')
            module = ctx.module(name)
            depthwise = is_conv(module) and module.groups == module.in_channels == module.out_channels
            expected_in = masks.get((name, 'out' if depthwise else 'in'), set())
            if incoming[0] != expected_in:
                raise ValueError(f'Incomplete input width dependency at {name}')
            changed[node] = masks.get((name, 'out'), set())
        elif target_name(node) in CAT_NAMES:
            dim = node.kwargs.get('dim', node.args[1] if len(node.args) > 1 else 0)
            contract = ctx.contract(node)
            if active and (contract is None or not isinstance(dim, int)):
                raise ValueError('Unknown concatenation width mapping')
            axis = 2 if contract and len(contract.shape) == 3 else 1
            if contract and dim % len(contract.shape) == axis:
                offset, out = 0, set()
                for pred in inputs:
                    out.update(offset + i for i in changed.get(pred, ()))
                    offset += ctx.channel_count(pred)
                changed[node] = out
            elif active:
                if any(mask != incoming[0] for mask in incoming):
                    raise ValueError('Inconsistent non-channel concatenation masks')
                changed[node] = incoming[0]
        elif ctx.preserves_channels(node):
            if active and len(inputs) != 1:
                raise ValueError('Ambiguous channel-preserving operation')
            mask = incoming[0] if incoming else set()
            if node.op == 'call_module':
                name = str(node.target)
                module = ctx.module(name)
                # Parameterized coupled modules must actually be resized.
                if mask and (list(module.parameters(recurse=False)) or list(module.buffers(recurse=False))):
                    if masks.get((name, 'out'), masks.get((name, 'in'), set())) != mask:
                        raise ValueError(f'Missing coupled width edit: {name}')
            changed[node] = mask
        elif target_name(node) in ADDITION_NAMES | MULTIPLICATION_NAMES | {'sub'}:
            if active:
                if any(ctx.channel_count(p) != ctx.channel_count(node) or mask != incoming[0]
                       for p, mask in zip(inputs, incoming)):
                    raise ValueError('Inconsistent additive/broadcast channel mappings')
                changed[node] = incoming[0]
        elif active:
            raise ValueError(f'Unsupported width propagation through {node.name}')
        if changed.get(node) and ctx.channel_count(node) is None:
            raise ValueError(f'Unknown changed tensor contract: {node.name}')
    source, end = ctx.by_name[spec.common_input], ctx.by_name[spec.end_node]
    high_node, low_node = (end, source) if spec.alignment.expanding else (source, end)
    if changed.get(high_node, set()) != set(removed) or changed.get(low_node, set()):
        raise ValueError('Width cascade does not align the proposed boundaries')
    # The analysis after the edit must prove the two shapes equal again. What it
    # could not prove is refused here, while the model is still whole.
    after = ctx.after_width_edit(edits, end)
    ok, reason = after.compatible(source, end)
    if not ok:
        for node in (source, end):
            if after.contract(node) is None:
                raise ValueError(f'Unproven tensor shape after the width edit: {_lost_at(node, ctx, after).name}')
        raise ValueError(f'Width edit does not align the addition: {reason}')


def _lost_at(node, ctx, after):
    """The operation, *node* or one above it, whose shape *ctx* knows and *after* loses first."""
    while True:
        above = [p for p in node.all_input_nodes if ctx.values.get(p) is not None and after.values.get(p) is None]
        if not above:
            return node
        node = above[0]

