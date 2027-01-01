# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""One discovery pipeline for every supported addition pattern."""
import logging

from .context import GraphContext
from .policy import AdditionPolicy
from .rules import propose
from .adapters import bind_add
from .spec import Rejection
from .validation import validate

logger=logging.getLogger(__name__)


def discover_addition_groups(model, *, policy=None, version=0, classifier=None,
                             example_inputs=None, provenance=None, excluded_keywords=(),
                             excluded_modules=(), norm_types=(), diagnostics=None,
                             width_resolver=None):
    """Find nonoverlapping addition groups and optionally record rejected proposals.

    Nested candidates can displace an enclosing sum without a rejection.
    A width-changing sum requires a *width_resolver* to validate the edit.
    """
    policy=policy or AdditionPolicy.standard()
    ctx=GraphContext(model,policy,version=version,classifier=classifier,example_inputs=example_inputs,
                     provenance=provenance,excluded_keywords=excluded_keywords,excluded_modules=excluded_modules,
                     norm_types=norm_types)
    return discover_in_context(ctx, diagnostics=diagnostics, width_resolver=width_resolver)


def discover_in_context(ctx, *, diagnostics=None, width_resolver=None):
    """Run proposals and validation on a caller-validated analysis context.

    Nothing is cached here. The pruner keeps the result for as long as it
    keeps the context (:class:`~depth_pruning.pruning.roots.addition.AdditionRootSpec`).
    """
    model, policy = ctx.model, ctx.policy
    accepted={}
    proposals={}
    def reject(node, reason):
        logger.debug('Addition discovery: skipping %s: %s',node.name,reason)
        if diagnostics is not None:
            diagnostics.append(Rejection(node.name,reason))
    for node in model.graph.nodes:
        if bind_add(node,ctx) is None:
            continue
        proposal=propose(node,ctx)
        custom=[p for rule in policy.rules if (p:=rule(node,ctx)) is not None]
        if len(custom)>1:
            reject(node,'ambiguous registered pattern rules')
            continue
        if custom:
            proposal=custom[0]
        if proposal is None:
            reject(node,'no unique common activation boundary')
            continue
        spec,reason=validate(proposal,ctx,allow_alignment=width_resolver is not None)
        if spec is None:
            reject(node,reason)
            continue
        if spec.alignment is not None:
            reason = width_resolver(spec, ctx)
            if reason:
                reject(node, reason)
                continue
        accepted[node]=spec
        proposals[node]=proposal
    # Prefer the innermost independent group. Sums folded into the same
    # expression belong to their parent and cannot compete separately.
    minimal={n:s for n,s in accepted.items() if not any(
        inner in accepted and inner not in proposals[n].internal for inner in proposals[n].nodes)}
    absorbed={inner for n in minimal for inner in proposals[n].internal}
    result=[]
    claimed=set()
    for node,spec in minimal.items():
        if node in absorbed:
            continue
        if claimed.intersection(spec.removable_nodes):
            reject(node,'overlapping addition regions')
            continue
        claimed.update(spec.removable_nodes)
        result.append(spec)
    return result
