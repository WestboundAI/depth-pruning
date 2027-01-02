# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""Classify FX nodes for group discovery and branch removal.

Both walks use the same rules for transforms, coupled modules,
inlined scopes, reshapes and merges. This keeps a normalization
attached to its transform even when export inserts a view or
decomposes the normalization into primitive operations.

:meth:`ChainClassifier.handed_on` identifies nodes that pass through
an existing value. :func:`channel_split_after` detects a reshape that
requires a grouped width edit, such as a split into attention heads.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping
from enum import Enum, auto

import torch
from torch import nn
from torch.fx import Graph, GraphModule, Node

from depth_pruning._types import TORCH_DROPOUT, TORCH_RESHAPE, hands_input_on
from depth_pruning.graph.merge_handlers import is_merge_target
from depth_pruning.graph.ops import (
    CONVERSION_METHODS,
    LAYOUT_NAMES,
    MULTIPLICATION_NAMES,
    data_inputs,
    is_reshape,
    is_structural_passthrough_target,
    splits_axis,
    target_name,
    tensor_shape,
)
from depth_pruning.graph.with_blocks import WithBlock


class NodeKind(Enum):
    """Classification of an FX node for chain walks."""

    TRANSFORM = auto()
    """A pruning-root boundary (Linear / Conv).  Walks stop here."""

    COUPLED_CALL_MODULE = auto()
    """``call_module`` of a coupled type (act / norm / dropout).

    The module's FQN is admitted into the coupled set and the walk
    continues through it.
    """

    INLINED_COUPLED_SCOPE = auto()
    """``call_function`` or ``with`` block inside an inlined coupled module's scope.

    ``torch.export`` flattens modules such as ``Qwen3RMSNorm`` into
    aten ops; the original module's FQN is preserved in each node's
    ``nn_module_stack`` meta.  Admitting the scope FQN once is
    equivalent to admitting the whole inlined module.
    """

    STRUCTURAL_PASSTHROUGH = auto()
    """Shape-only tensor ops (``view``, ``reshape``, ``transpose``, ...).

    Transparent to chain walks: the walk continues through them
    without admitting anything.
    """

    MERGE = auto()
    """``add`` / ``mul`` / ``cat`` merge node.

    Branch-removal detection treats these as boundaries and consults
    :class:`depth_pruning.graph.merge_handlers.MergeOpHandler` for
    semantics.
    """

    IDENTITY = auto()
    """``call_module`` of ``nn.Identity``.

    The forward walk passes it, so a layer keeps the norm or activation
    that follows one.
    """

    BOUNDARY = auto()
    """``call_module`` of a boundary type (pooling / reshape module).

    Walks stop here without admitting the module.
    """

    EXTERNAL = auto()
    """Anything else -- ``placeholder`` / ``output`` / ``get_attr`` /
    unclassified ``call_function`` / ``call_module`` of an unknown
    type.  Walks stop here; reaching an external user also breaks
    scope-exclusivity.
    """


# nn_module_stack helpers


def innermost_stack_fqn(node: Node) -> str | None:
    """Return the innermost ``nn_module_stack`` FQN for *node*, or ``None``.

    ``torch.export`` attaches a ``nn_module_stack`` dict to every
    exported node whose values are ``(fqn, type)`` tuples ordered from
    outermost to innermost scope.  We return the FQN of the innermost
    scope (the module that actually produced the op), which is the
    natural identifier for an inlined submodule such as
    ``model.layers.27.post_attention_layernorm``.

    Returns ``None`` when the meta is missing (``symbolic_trace``
    graphs have no such entries) or malformed.
    """
    meta = getattr(node, "meta", None)
    if not meta:
        return None
    stack = meta.get("nn_module_stack")
    if not stack:
        return None
    try:
        last = next(reversed(stack.values()))
    except StopIteration:
        return None
    if isinstance(last, tuple) and last:
        candidate = last[0]
        return candidate if isinstance(candidate, str) else None
    if isinstance(last, str):
        return last
    return None


def free_path(gm: GraphModule, owner: str | None, name: str) -> str:
    """Where a new layer *name* of the module *owner* goes: the first such name there that nothing has yet."""
    try:
        parent = gm.get_submodule(owner or "")
    except AttributeError:  # the module holds no layer of its own, so the graph has no place for it yet
        parent = None
    path, index = name, 0
    while hasattr(parent, path):
        index += 1
        path = f"{name}_{index}"
    return f"{owner}.{path}" if owner else path


# Chain classifier


class ChainClassifier:
    """Classify FX nodes for forward / backward chain walks.

    Parameters
    ----------
    module_types:
        ``{fqn: type}`` -- resolved from ``named_modules()`` on the
        active model (or FX ``GraphModule``).
    transform_types / coupled_types / boundary_types:
        Type sets used to decide which classification bucket a module
        / scope falls into.  ``transform_types`` are pruning-root
        boundaries, ``coupled_types`` are admitted into the chain,
        ``boundary_types`` stop the walk without admission.
    dropout_types:
        The coupled types that do nothing in evaluation mode, for
        :meth:`handed_on`.
    changes:
        The inputs that a node only changes in place, by name, for
        :meth:`only_changes`.

    The set of FQNs that are *already* part of a specific chain is
    walker state (``is_full_branch_removal`` threads it as a local
    argument); the classifier is purely type-based so a single
    instance can be reused across probe + rewire on the same graph.
    """

    def __init__(
        self,
        module_types: dict[str, type],
        *,
        transform_types: Iterable[type],
        coupled_types: Iterable[type],
        boundary_types: Iterable[type],
        dropout_types: Iterable[type] = TORCH_DROPOUT,
        changes: Mapping[str, Collection[str]] | None = None,
    ) -> None:
        self._module_types = module_types
        self._changes = changes or {}
        self._transform_types: tuple[type, ...] = tuple(transform_types)
        self._coupled_types: tuple[type, ...] = tuple(coupled_types)
        self._boundary_types: tuple[type, ...] = tuple(boundary_types)
        self._passing_types: tuple[type, ...] = (nn.Identity, *TORCH_RESHAPE, *dropout_types)

        self._scope_node_cache: dict[
            tuple[int, str], frozenset[Node]
        ] = {}

    # --- Type probes ---------------------------------------------------

    def _type_in(self, fqn: str | None, types: tuple[type, ...]) -> bool:
        if fqn is None:
            return False
        mod_type = self._module_types.get(fqn)
        if mod_type is None:
            return False
        return any(issubclass(mod_type, t) for t in types)

    def is_transform_fqn(self, fqn: str | None) -> bool:
        """Check whether the qualified name denotes a registered transform."""
        return self._type_in(fqn, self._transform_types)

    def is_coupled_fqn(self, fqn: str | None) -> bool:
        """Check whether the named module can be grouped with its preceding transform."""
        return self._type_in(fqn, self._coupled_types)

    def is_boundary_fqn(self, fqn: str | None) -> bool:
        """Check whether the named module is a pooling or reshape layer, which ends the forward walk."""
        return self._type_in(fqn, self._boundary_types)

    def has_type(self, fqn: str | None, types: Iterable[type]) -> bool:
        """Whether the module at *fqn* is an instance of one of *types*.

        Uses the pre-export type for modules that ``torch.export``
        inlined, like the other type probes.
        """
        return self._type_in(fqn, tuple(types))

    def only_changes(self, node: Node, value: Node) -> bool:
        """Whether *node* does nothing with its input *value* but change it in place."""
        return value.name in self._changes.get(node.name, ())

    # --- Node classifier -----------------------------------------------

    def classify(self, node: Node) -> NodeKind:
        """Return the :class:`NodeKind` for *node*."""
        op = node.op
        if op == "call_module":
            target = node.target
            if not isinstance(target, str):
                return NodeKind.EXTERNAL
            if self.is_transform_fqn(target):
                return NodeKind.TRANSFORM
            if self.is_coupled_fqn(target):
                return NodeKind.COUPLED_CALL_MODULE
            if self.is_boundary_fqn(target):
                return NodeKind.BOUNDARY
            if self._type_in(target, (nn.Identity,)):
                return NodeKind.IDENTITY
            if self._type_in(target, (WithBlock,)) and self.is_coupled_fqn(innermost_stack_fqn(node)):
                return NodeKind.INLINED_COUPLED_SCOPE
            return NodeKind.EXTERNAL

        if op == "call_function":
            target = node.target
            if is_structural_passthrough_target(target):
                return NodeKind.STRUCTURAL_PASSTHROUGH
            # Inlined coupled modules (e.g. ``Qwen3RMSNorm``) decompose
            # into aten ``mul`` / ``add`` primitives whose targets would
            # otherwise be classified as ``MERGE``.  When the node's
            # innermost ``nn_module_stack`` FQN resolves to a coupled
            # type, treat the whole scope as an inlined coupled module
            # -- the scope's internal merge-like ops are part of the
            # module's computation, not a cross-branch merge.
            fqn = innermost_stack_fqn(node)
            if fqn is not None and self.is_coupled_fqn(fqn):
                return NodeKind.INLINED_COUPLED_SCOPE
            if is_merge_target(target):
                return NodeKind.MERGE
            return NodeKind.EXTERNAL

        if op == "call_method":
            target = node.target
            if isinstance(target, str):
                tensor_fn = getattr(torch.Tensor, target, None)
                if tensor_fn is not None and is_structural_passthrough_target(
                    tensor_fn
                ):
                    return NodeKind.STRUCTURAL_PASSTHROUGH
            return NodeKind.EXTERNAL

        return NodeKind.EXTERNAL

    def handed_on(self, node: Node) -> Node | None:
        """The input whose values *node* returns, or ``None`` when it computes something.

        In evaluation mode an identity layer, dropout and stochastic depth
        return their input, and so do a reshape, a copy, a cast and a
        product with 1, at most in another shape or type.
        """
        if node.op == "call_module":
            return first_data_predecessor(node) if self._type_in(node.target, self._passing_types) else None
        if node.op not in ("call_function", "call_method"):
            return None
        name = target_name(node)
        if name in _SCALING_NAMES:
            value, factor = node.args if len(node.args) == 2 else (None, None)
            if isinstance(factor, Node) and name.strip("_") in ("mul", "rmul"):
                value, factor = factor, value
            return value if isinstance(value, Node) and factor == 1 else None
        return first_data_predecessor(node) if name in _VALUE_KEEPING_NAMES else None

    # --- Scope helpers --------------------------------------------------

    def scope_nodes(self, graph: Graph, fqn: str) -> frozenset[Node]:
        """Return every node in *graph* whose innermost scope is *fqn*.

        Cached per (graph_id, fqn) pair because the forward BFS and
        backward chain walk often query the same scope repeatedly.
        """
        key = (id(graph), fqn)
        cached = self._scope_node_cache.get(key)
        if cached is not None:
            return cached
        collected = {
            n for n in graph.nodes if innermost_stack_fqn(n) == fqn
        }
        frozen = frozenset(collected)
        self._scope_node_cache[key] = frozen
        return frozen

    def scope_is_exclusive(
        self,
        scope: frozenset[Node],
        chain_nodes: set[Node],
        *,
        extra_external_allowed: Iterable[Node] = (),
        allow_merge_users: bool = True,
    ) -> bool:
        """Return *True* when *scope*'s external uses are all chain-safe.

        Every ``scope`` node must have users that are either:

        * another ``scope`` member (internal data flow),
        * a ``chain_nodes`` member (already admitted to the chain),
        * one of ``extra_external_allowed`` (typically the node
          from which the walk just stepped into the scope),
        * or -- when ``allow_merge_users`` is True -- a ``MERGE``-type
          ``call_function`` that the chain terminates into.  This
          matters for patterns like Qwen3's decoder layer, where the
          input-dtype of ``hidden_states.to(torch.float32)`` happens
          to coincide with the residual (both are fp32 at export
          time), so the LN's first ``to_dtype`` is shared with the
          residual ``add``.  The residual add IS the chain's
          terminating merge -- not a leakage.

        A scope with fan-out into an unrelated subgraph (an output
        node, another transform root, etc.) fails this check and the
        caller falls back to treating the scope as ``EXTERNAL``.
        """
        allowed_external: set[Node] = set(extra_external_allowed)
        for node in scope:
            for user in node.users:
                if user in scope or user in chain_nodes:
                    continue
                if user in allowed_external:
                    continue
                if user.op == "output":
                    return False
                if (
                    allow_merge_users
                    and user.op == "call_function"
                    and is_merge_target(user.target)
                ):
                    continue
                return False
        return True

    # --- Admission helpers ---------------------------------------------

    def scope_external_predecessors(
        self, scope: frozenset[Node],
    ) -> list[Node]:
        """Return distinct data predecessors of *scope* that live outside it.

        Used by backward walks: once an inlined coupled scope is
        admitted, the walk needs to step past the whole scope and
        continue from whatever feeds its data input(s).
        """
        preds: list[Node] = []
        seen: set[int] = set()
        for node in scope:
            for pred in data_inputs(node):
                if pred in scope:
                    continue
                if id(pred) in seen:
                    continue
                seen.add(id(pred))
                preds.append(pred)
        return preds

    def scope_source(self, scope: frozenset[Node]) -> Node | None:
        """Return the unique non-parameter input to *scope*, or ``None`` if there is no unique input."""
        values = [pred for pred in self.scope_external_predecessors(scope) if pred.op != "get_attr"]
        return values[0] if len(values) == 1 else None

    def predecessor_past(self, node: Node, scopes: Collection[str]) -> Node | None:
        """Find the data input upstream of the inlined module scopes."""
        node = first_data_predecessor(node)
        while node is not None and (fqn := innermost_stack_fqn(node)) in scopes:
            node = self.scope_source(self.scope_nodes(node.graph, fqn))
        return node

    def try_admit_inlined_scope(
        self,
        graph: Graph,
        node: Node,
        chain_nodes: set[Node],
        admitted_scopes: set[str],
        *,
        require_reachable_from_chain: bool = False,
    ) -> frozenset[Node] | None:
        """Admit the ``nn_module_stack`` scope containing *node* into the chain.

        Returns the scope's node set on success (``chain_nodes`` and
        ``admitted_scopes`` are updated in place).  Returns *None*
        when the scope cannot be admitted, so the caller can terminate
        its walk along this path.

        When ``require_reachable_from_chain`` is *True* the scope is
        additionally required to have at least one input that is
        already in ``chain_nodes``.  Forward BFS sets this to guard
        against admitting an entirely unrelated scope that happens to
        share a later node with the chain; the backward walk doesn't
        need it because it steps into the scope from the previously
        admitted node.
        """
        fqn = innermost_stack_fqn(node)
        if fqn is None:
            return None

        scope = self.scope_nodes(graph, fqn)
        if not scope:
            return None

        if fqn in admitted_scopes:
            chain_nodes.add(node)
            return scope

        if require_reachable_from_chain:
            reachable_from_chain = any(
                any(p in chain_nodes for p in s.all_input_nodes) for s in scope
            )
            if not reachable_from_chain:
                return None

        if not self.scope_is_exclusive(scope, chain_nodes):
            return None

        admitted_scopes.add(fqn)
        chain_nodes.update(scope)
        return scope


# Data-predecessor helper (shared between walks)


def first_data_predecessor(node: Node) -> Node | None:
    """Return ``node.args[0]`` when it is a ``Node``, else ``None``.

    For FX ``call_module`` / ``call_function`` / ``call_method`` nodes
    the first positional argument is the primary tensor input (``self``
    for method calls, the only input for structural ops, etc.).  Using
    this rather than ``all_input_nodes[0]`` keeps ``sym_int`` /
    ``getattr`` style auxiliary inputs out of the chain walk.
    """
    if not node.args:
        return None
    first = node.args[0]
    if isinstance(first, Node):
        return first
    return None


# Reshapes after a producer

_CAST_NAMES = CONVERSION_METHODS | frozenset({"_to_copy"})
_SHAPE_KEEPING_NAMES = frozenset({
    "contiguous", "clone", "detach", "alias", "dropout", "dropout_", "dropout1d", "dropout2d", "dropout3d",
    "feature_dropout", "alpha_dropout", "feature_alpha_dropout",
})
_VALUE_KEEPING_NAMES = _CAST_NAMES | _SHAPE_KEEPING_NAMES | LAYOUT_NAMES
_SCALING_NAMES = MULTIPLICATION_NAMES | frozenset({"__rmul__", "div", "div_", "truediv", "__truediv__"})


def _module(gm: GraphModule, node: Node) -> nn.Module | None:
    """The module a ``call_module`` *node* calls, or ``None`` when the graph module has none at its target."""
    try:
        return gm.get_submodule(node.target)
    except AttributeError:
        return None


def _keeps_shape(gm: GraphModule, user: Node, value: Node) -> bool:
    """Whether *user* passes *value* on in its shape: a cast, ``contiguous``, dropout or scaling by a constant."""
    if user.op == "call_module":
        return user.args == (value,) and not user.kwargs and hands_input_on(_module(gm, user))
    if user.op not in ("call_function", "call_method"):
        return False
    name = target_name(user)
    if name in _SCALING_NAMES:
        if len(user.args) != 2 or user.kwargs or value not in user.args:
            return False
        constant = user.args[1] if user.args[0] is value else user.args[0]
        return isinstance(constant, (int, float)) and not isinstance(constant, bool)
    if first_data_predecessor(user) is not value:
        return False
    if name in _CAST_NAMES:
        return True
    return name in _SHAPE_KEEPING_NAMES and not any(
        isinstance(arg, Node) for arg in (*user.args[1:], *user.kwargs.values()))


def _reshapes(gm: GraphModule, user: Node, value: Node) -> bool:
    """Whether *user* lays *value*'s elements out in a new shape: a view, reshape or unflatten."""
    if first_data_predecessor(user) is not value:
        return False
    if user.op == "call_module":
        return isinstance(_module(gm, user), nn.Unflatten)
    return is_reshape(user)


def reshapes_after(gm: GraphModule, node: Node) -> tuple[Node, ...]:
    """The reshapes that receive *node*'s output in its own shape.

    A reshape is a ``view``, ``reshape`` or ``unflatten`` call or an
    ``nn.Unflatten``. From *node*, the walk passes only single-input
    operations that keep the shape: casts, ``contiguous``, dropout, and
    scaling by a constant. A reshape ends its path.
    """
    found: list[Node] = []
    stack, seen = [node], {node}
    while stack:
        value = stack.pop()
        for user in value.users:
            if user in seen:
                continue
            seen.add(user)
            if _reshapes(gm, user, value):
                found.append(user)
            elif _keeps_shape(gm, user, value):
                stack.append(user)
    return tuple(found)


def channel_split_after(gm: GraphModule, node: Node, axis: int) -> tuple[Node, tuple[int, ...] | None] | None:
    """The first reshape after *node* that splits its output's channel *axis*, with the sizes it splits it into.

    The reshapes are those of :func:`reshapes_after`, read through their
    shapes (:func:`~depth_pruning.graph.ops.splits_axis`). The sizes are
    ``None`` when the graph does not show a reshape's shapes, which may hide
    a split. ``None`` when every reshape keeps the axis whole or merges it
    with others.
    """
    for reshape in reshapes_after(gm, node):
        in_shape, out_shape = tensor_shape(first_data_predecessor(reshape)), tensor_shape(reshape)
        if in_shape is None or out_shape is None:
            return reshape, None
        sizes = splits_axis(in_shape, out_shape, axis)
        if sizes is not None:
            return reshape, sizes
    return None


# Public surface
__all__ = [
    "NodeKind",
    "ChainClassifier",
    "innermost_stack_fqn",
    "first_data_predecessor",
    "reshapes_after",
    "channel_split_after",
]
