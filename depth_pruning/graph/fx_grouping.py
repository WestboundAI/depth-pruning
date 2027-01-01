# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""FX-based pattern grouping for depth pruning.

Builds a :class:`FxGroupBuilder` from an FX ``GraphModule`` (from
``symbolic_trace``, ``torch.export`` / Dynamo, or any compatible trace)
and discovers transform-rooted groups via BFS over the call graph.  Each
group consists of a **transform root** (Conv / Linear) and its
**coupled operations** (BatchNorm, ReLU, Dropout, etc.) that form a
linear chain immediately after the root.

Modules that a custom-root declaration groups, such as the Q/K/V
projections of an attention block, are discovered from the declaration
(``DepthPruner(custom_roots=...)``) and never become transform roots.

Discovery and deletion use this one graph representation.
"""

from __future__ import annotations

import logging
from collections import Counter, deque
from collections.abc import Collection, Mapping
from typing import TYPE_CHECKING

from torch.fx import GraphModule, Node
from torch.nn import Module

from depth_pruning._types import TORCH_DROPOUT
from depth_pruning.graph.chain_walk import (
    ChainClassifier,
    NodeKind,
    first_data_predecessor,
)

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)


class FxGroupBuilder:
    """Discovers transform-rooted groups by BFS over a ``torch.fx`` ``GraphModule``.

    Parameters
    ----------
    fx_graph : GraphModule
        FX view of *model* (e.g. ``torch.fx.symbolic_trace``, or export /
        Dynamo flattening). ``call_module`` targets must be qualified names
        that appear in ``model.named_modules()``.
    model : Module
        The original (or current) ``nn.Module`` -- used to resolve
        module types from their string names.
    transform_types : set[type]
        Types treated as transform roots (e.g. Conv, Linear).
    coupled_types : set[type]
        Types that are coupled to a root and travel with it during
        pruning (e.g. BatchNorm, ReLU, Dropout).
    boundary_types : set[type]
        Types that terminate group expansion (e.g. pooling, reshape).
    dropout_types : set[type]
        The coupled types that do nothing in evaluation mode.
    changes : Mapping[str, Collection[str]]
        The inputs that a node only changes in place, by name.
    """

    def __init__(
        self,
        fx_graph: GraphModule,
        model: Module,
        transform_types: set[type],
        coupled_types: set[type],
        boundary_types: set[type],
        *,
        dropout_types: set[type] = TORCH_DROPOUT,
        extra_type_sources: tuple[Module, ...] = (),
        changes: Mapping[str, Collection[str]] | None = None,
    ) -> None:
        self._fx_graph = fx_graph
        self._model = model
        self._transform_types = transform_types
        self._coupled_types = coupled_types
        self._boundary_types = boundary_types

        self._module_types: dict[str, type] = {}
        for name, mod in model.named_modules():
            self._module_types[name] = type(mod)

        # Some builders (e.g. ``DynamoGraphBuilder``) hand us a flat
        # ``GraphModule`` whose hierarchy contains placeholder bare
        # :class:`torch.nn.Module` instances at FQNs whose original
        # types were inlined during export (``Qwen3RMSNorm`` etc.).
        # For those FQNs we prefer the concrete pre-export type so
        # the classifier can recognise them as coupled modules.
        for source in extra_type_sources:
            for name, mod in source.named_modules():
                if not name:
                    continue
                existing = self._module_types.get(name)
                if existing is None or existing is Module:
                    self._module_types[name] = type(mod)

        self._nodes: dict[str, Node] = {}
        self._calls: dict[str, list[Node]] = {}
        for node in fx_graph.graph.nodes:
            self._nodes[node.name] = node
            if node.op == "call_module":
                self._calls.setdefault(node.target, []).append(node)

        # Calls per module *object*: tied weights can be reached through
        # several paths, and one path can be called more than once.
        owners: dict[str, int] = {}
        per_object: Counter[int] = Counter()
        for target, nodes in self._calls.items():
            try:
                owners[target] = id(fx_graph.get_submodule(target))
            except AttributeError:
                continue
            per_object[owners[target]] += len(nodes)
        self._object_calls: dict[str, int] = {
            target: per_object[key] for target, key in owners.items()
        }

        self.classifier: ChainClassifier = ChainClassifier(
            self._module_types,
            transform_types=transform_types,
            coupled_types=coupled_types,
            boundary_types=boundary_types,
            dropout_types=dropout_types,
            changes=changes,
        )

    # ------------------------------------------------------------------
    # Node lookup
    # ------------------------------------------------------------------

    def get_node(self, module_name: str) -> Node | None:
        """O(1) lookup of the FX ``call_module`` node for *module_name*."""
        calls = self._calls.get(module_name)
        return calls[-1] if calls else None

    def node_named(self, name: str) -> Node | None:
        """O(1) lookup of the FX node called *name*."""
        return self._nodes.get(name)

    def call_sites(self, module_name: str) -> tuple[Node, ...]:
        """All FX calls to a module, in execution order."""
        return tuple(self._calls.get(module_name, ()))

    def object_call_count(self, module_name: str) -> int:
        """How many FX calls reach the module object at *module_name*.

        Counts every call of that object, whatever path it goes through.
        Tracing gives each call of a stateless module its own copy, so a
        count above one means a module with parameters or buffers that
        is reused (tied weights).  Removing one call of it would keep
        its parameters and leave its other calls in place.
        """
        return self._object_calls.get(module_name, 0)

    # ------------------------------------------------------------------
    # Group discovery
    # ------------------------------------------------------------------

    def get_transform_roots(self) -> list[str]:
        """Return module names of all transform-type nodes, in graph order.

        A module object called more than once is not a root: pruning one
        of its calls would neither remove its parameters nor leave its
        other calls intact.
        """
        classifier = self.classifier
        roots: list[str] = []
        for node in self._fx_graph.graph.nodes:
            if not (
                node.op == "call_module"
                and isinstance(node.target, str)
                and classifier.is_transform_fqn(node.target)
            ):
                continue
            calls = self.object_call_count(node.target)
            if calls > 1:
                logger.debug(
                    "Skipping transform root %s: its module is called %d times",
                    node.target, calls,
                )
                continue
            roots.append(node.target)
        return roots

    def get_coupled_ops(
        self, root_name: str,
    ) -> tuple[list[str], set[str]]:
        """BFS forward from *root_name*, collecting coupled operations.

        Returns a pair ``(coupled_names, admitted_scope_fqns)``:

        * ``coupled_names`` -- FQNs of ``call_module`` coupled types
          (act / norm / dropout) admitted into the chain, in BFS order.
        * ``admitted_scope_fqns`` -- FQNs of inlined coupled modules
          (``torch.export`` flattened e.g. ``Qwen3RMSNorm``) whose
          entire aten subgraph was admitted because every external use
          of the scope lives inside the chain.

        Inclusion rules:

        * **COUPLED_CALL_MODULE** -- admitted only when its sole data
          predecessor is already in the chain (strictly linear) and its
          module object has no other call; a reused module ends the walk.
        * **INLINED_COUPLED_SCOPE** -- the whole ``nn_module_stack``
          scope is admitted once, gated by
          :meth:`ChainClassifier.scope_is_exclusive`.
        * **STRUCTURAL_PASSTHROUGH** and **IDENTITY** -- transparent; the
          walk continues without admitting the node.

        The walk stops at ``TRANSFORM`` / ``MERGE`` / ``BOUNDARY`` /
        ``EXTERNAL`` nodes.
        """
        root_node = self.get_node(root_name)
        if root_node is None:
            return [], set()

        classifier = self.classifier

        coupled: list[str] = []
        admitted_scopes: set[str] = set()
        chain_nodes: set[Node] = {root_node}
        visited: set[Node] = {root_node}
        queue: deque[Node] = deque(root_node.users.keys())

        while queue:
            node = queue.popleft()
            if node in visited:
                continue
            visited.add(node)

            kind = classifier.classify(node)

            if kind in (NodeKind.STRUCTURAL_PASSTHROUGH, NodeKind.IDENTITY):
                # Transparent; continue the walk only if our tensor
                # input is already in the chain.  Sym-int / getattr
                # aux inputs are ignored by using args[0] as the data
                # predecessor.
                pred = first_data_predecessor(node)
                if pred is not None and pred in chain_nodes:
                    chain_nodes.add(node)
                    queue.extend(node.users.keys())
                continue

            if kind is NodeKind.COUPLED_CALL_MODULE:
                if self.object_call_count(node.target) > 1:
                    continue
                data_preds = [a for a in node.args if isinstance(a, Node)]
                if len(data_preds) == 1 and data_preds[0] in chain_nodes:
                    coupled.append(node.target)
                    chain_nodes.add(node)
                    queue.extend(node.users.keys())
                continue

            if kind is NodeKind.INLINED_COUPLED_SCOPE:
                self._try_admit_scope(
                    node,
                    classifier=classifier,
                    chain_nodes=chain_nodes,
                    admitted_scopes=admitted_scopes,
                    visited=visited,
                    queue=queue,
                )
                continue

            # TRANSFORM / MERGE / BOUNDARY / EXTERNAL -- terminate.

        return coupled, admitted_scopes

    def _try_admit_scope(
        self,
        node: Node,
        *,
        classifier: ChainClassifier,
        chain_nodes: set[Node],
        admitted_scopes: set[str],
        visited: set[Node],
        queue: deque[Node],
    ) -> None:
        """Admit an inlined coupled scope if all external uses are chain nodes.

        On success, every node in the scope joins ``chain_nodes`` and
        its external users are enqueued so the BFS can continue past
        the scope.  On failure the scope is ignored and the walk
        terminates along this path.
        """
        scope = classifier.try_admit_inlined_scope(
            self._fx_graph.graph,
            node,
            chain_nodes,
            admitted_scopes,
            require_reachable_from_chain=True,
        )
        if scope is None:
            return
        visited.update(scope)
        for scope_node in scope:
            for user in scope_node.users:
                if user not in scope:
                    queue.append(user)
