# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""Pattern proposals; all accepted groups pass the same validator."""
from __future__ import annotations

from torch.fx import Node
from torch import nn

from depth_pruning._types import is_forward_conv
from depth_pruning.graph.ops import MULTIPLICATION_NAMES, is_runtime_assertion, is_shape_query, target_name

from .adapters import bind_add
from .spec import Proposal, Replacement


def sum_tree(add, ctx):
    """Flatten unshared nested sums into weighted operands and internal addition nodes."""
    leaves = {}
    internal=set()
    stack=[(add,1)]
    while stack:
        node,scale=stack.pop()
        binding=bind_add(node,ctx)
        if binding is None:
            return None
        for operand,coefficient in zip(binding.operands,binding.coefficients):
            coefficient *= scale
            if bind_add(operand,ctx) is not None and all(u is node or is_runtime_assertion(u) for u in operand.users):
                internal.add(operand)
                stack.append((operand,coefficient))
            else:
                leaves[operand]=leaves.get(operand,0)+coefficient
    return leaves,internal


def eligible(node, ctx):
    """Check whether this node supplies a removable operation or learned scale."""
    op=ctx.operation(node)
    if op is None:
        return False
    if op.kind in ('transform','norm','fused'):
        return True
    if op.kind=='scale':
        return any(n.op=='get_attr' and isinstance(ctx.attribute(n.target),nn.Parameter) for n in node.all_input_nodes)
    return False


def shortcut(output, source, nodes, ctx):
    """Identify a shortcut, allowing simple projections, pooling and normalization."""
    if target_name(output) in MULTIPLICATION_NAMES and source in output.all_input_nodes:
        return True
    relevant=[n for n in nodes if n.op in ('call_module','call_function','call_method') and not is_shape_query(n)]
    transforms=[n for n in relevant if ctx.operation(n) and ctx.operation(n).kind=='transform']
    if len(transforms)>1:
        return False
    if transforms:
        transform=transforms[0]
        module=ctx.module(transform.target) if transform.op=='call_module' else None
        if is_forward_conv(module) and any(k!=1 for k in module.kernel_size):
            return False
        if module is None and target_name(transform).startswith('conv'):
            weight=ctx.attribute(transform.args[1].target) if len(transform.args)>1 and isinstance(transform.args[1],Node) and transform.args[1].op=='get_attr' else None
            if weight is None or any(k!=1 for k in weight.shape[2:]):
                return False
    # A shortcut projection may include normalization/pooling and layout ops,
    # but a nonlinear activation makes it a general learned branch.
    return bool(relevant) and all(ctx.operation(n) is not None and ctx.operation(n).kind in ('transform','norm','pool','structural') for n in relevant)


def propose(add, ctx):
    """Choose a replacement for the sum and leave shape and storage checks to validation."""
    tree=sum_tree(add,ctx)
    if tree is None:
        return None
    leaves,internal=tree
    outputs=list(leaves)
    # Identity is first, including branches populated by intervening writes.
    for source in sorted(outputs,key=ctx.order.__getitem__):
        nodes=ctx.bounded_region(outputs,source,add) | internal
        if all(o is source or o in nodes for o in outputs):
            return Proposal(add,source,Replacement(source.name,leaves[source]),frozenset(nodes),frozenset(internal),'identity')
    source=ctx.common_ancestor(outputs)
    if source is None:
        return None
    paths={o:ctx.bounded_region([o],source,add) for o in outputs}
    nodes=set.union(*paths.values()) | internal
    selected=[o for o in outputs if shortcut(o,source,paths[o],ctx)]
    override=dict(ctx.policy.overrides).get(add.name)
    if override is not None:
        replacement=ctx.by_name.get(override)
        if replacement is None:
            return None
        coefficient=leaves.get(replacement,1)
        rule='override'
    elif len(selected)==1:
        replacement=selected[0]
        coefficient=leaves[replacement]
        rule='shortcut'
    else:
        replacement=source
        coefficient=1
        rule='siblings'
    return Proposal(add,source,Replacement(replacement.name,coefficient),frozenset(nodes),frozenset(internal),rule)
