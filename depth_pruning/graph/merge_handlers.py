# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""Handle changes to FX merge operands during graph rewrites.

Register a :class:`MergeOpHandler` in ``MERGE_HANDLERS`` to support
another merge operation.
"""

from __future__ import annotations

import operator
from abc import ABC, abstractmethod

import torch
from torch import nn
from torch.fx import Graph, GraphModule, Node

from depth_pruning._types import is_conv, is_linear
from depth_pruning.graph.dependency import get_out_channels
from depth_pruning.graph.ops import ADDITION_TARGETS, MULTIPLICATION_TARGETS, SUBTRACTION_TARGETS, broadcast_axes


def _node_channel_width(gm: GraphModule, node: Node) -> int | None:
    """Find the output width of the nearest upstream layer with a known channel count.

    Follow the first argument of any other operation as if it kept the
    channels, so callers must check the width against the layers they edit.
    Return ``None`` if no layer is found.
    """
    seen: set[int] = set()
    current: Node | None = node
    while isinstance(current, Node) and id(current) not in seen:
        seen.add(id(current))
        if current.op == "call_module":
            try:
                mod = gm.get_submodule(current.target)
            except AttributeError:
                return None
            width = get_out_channels(None, mod)
            if width is not None:
                return width
            # Parameter-free / channel-preserving module: pass through.
        elif current.op in ("placeholder", "get_attr"):
            return None
        first = current.args[0] if current.args else None
        current = first if isinstance(first, Node) else None
    return None


def _input_channel_axis(module: nn.Module) -> int | None:
    """Weight axis indexed by input channels when *module* is a dense linear
    map over them; ``None`` otherwise.

    ``Linear`` and ``groups == 1`` convolutions qualify.  A transposed
    convolution stores its weight as ``[in, out, ...]``, so its input axis
    is 0.  A grouped convolution mixes only channels of the same group.
    """
    if is_linear(module):
        return 1
    if is_conv(module) and module.groups == 1:
        return 0 if module.transposed else 1
    return None


def _fold_input_channels(
    module, fold_pairs: list[tuple[range, range]], axis: int = 1,
) -> None:
    """Sum each duplicate input-channel slice into its kept slice, then
    drop the duplicate slices (``weight`` axis *axis*, see
    :func:`_input_channel_axis`).  Lossless because the consumer is linear
    over input channels:
    ``W[:, keep] x + W[:, dup] x == (W[:, keep] + W[:, dup]) x``.

    An existing ``weight.grad`` is folded the same way and carried onto the
    new ``Parameter``.  Otherwise the fresh ``Parameter`` would drop ``.grad``
    and a subsequent gradient-based importance scorer (e.g. Taylor) would hit
    ``weight.grad is None`` and crash -- this mirrors how Torch-Pruning keeps
    grads shape-aligned with weights across structural edits.
    """
    weight = module.weight.data.clone()
    grad = module.weight.grad
    grad = grad.detach().clone() if grad is not None else None

    def index(positions) -> torch.Tensor:
        return torch.tensor(list(positions), dtype=torch.long, device=weight.device)

    for keep_r, dup_r in fold_pairs:
        weight.index_add_(axis, index(keep_r), weight.index_select(axis, index(dup_r)))
        if grad is not None:
            grad.index_add_(axis, index(keep_r), grad.index_select(axis, index(dup_r)))
    drop = {c for _, dup_r in fold_pairs for c in dup_r}
    keep = index(c for c in range(weight.shape[axis]) if c not in drop)
    new_weight = torch.nn.Parameter(
        weight.index_select(axis, keep).contiguous(),
        requires_grad=module.weight.requires_grad,
    )
    if grad is not None:
        new_weight.grad = grad.index_select(axis, keep).contiguous()
    module.weight = new_weight
    for attr in ("in_channels", "in_features"):
        if hasattr(module, attr):
            setattr(module, attr, len(keep))


class MergeOpHandler(ABC):
    """Base class for merge-operation handlers.

    A *merge* is any ``call_function`` FX node that combines two or more
    branch tensors into a single output (``cat``, ``add``, ``mul``, ...).
    """

    targets: frozenset
    """FX ``call_function`` targets this handler matches."""

    def is_merge_target(self, target) -> bool:
        """Return *True* when *target* belongs to this handler."""
        return target in self.targets

    @abstractmethod
    def detach_input(self, merge_node: Node, pruned_node: Node) -> bool:
        """Remove *pruned_node* from *merge_node*'s arguments.

        Called during the rewire phase for **full** branch removals.
        Returns *True* if the detachment was performed.
        """

    def can_detach_input(self, merge_node: Node, pruned_node: Node) -> bool:
        """Whether :meth:`detach_input` would drop *pruned_node* (read-only).

        When it would not, the merge keeps its operand, and a prune of the
        branch bypasses the pruned modules instead.
        """
        return True

    @abstractmethod
    def simplify(self, node: Node, graph: Graph) -> bool:
        """Simplify *node* if it became trivial after branch removal.

        Returns *True* if the node was simplified (replaced + erased).
        """

    @property
    @abstractmethod
    def needs_successor_dim_adjustment(self) -> bool:
        """*True* when removing a branch changes the merge output channel count."""

# Concrete handlers

class CatHandler(MergeOpHandler):
    """Handler for ``torch.cat`` (channel-dim concatenation)."""

    targets = frozenset({torch.cat})

    def can_detach_input(self, merge_node: Node, pruned_node: Node) -> bool:
        """Check whether the branch appears in the concatenation input list."""
        return isinstance(merge_node.args[0], (list, tuple)) and pruned_node in merge_node.args[0]

    def detach_input(self, merge_node: Node, pruned_node: Node) -> bool:
        """Remove all occurrences of the branch from the concatenation."""
        if not self.can_detach_input(merge_node, pruned_node):
            return False
        new_list = [x for x in merge_node.args[0] if x is not pruned_node]
        merge_node.args = (new_list,) + tuple(merge_node.args[1:])
        return True

    def simplify(self, node: Node, graph: Graph) -> bool:
        """Fold duplicate branches where possible and bypass single-input concatenations."""
        if not (
            len(node.args) >= 1
            and isinstance(node.args[0], (list, tuple))
        ):
            return False
        inputs = [a for a in node.args[0] if isinstance(a, Node)]
        if len(inputs) <= 1:
            if inputs:
                node.replace_all_uses_with(inputs[0])
            graph.erase_node(node)
            return True
        if self._fold_duplicate_branches(node, graph):
            # Folding may have reduced the cat to a single input.
            remaining = [a for a in node.args[0] if isinstance(a, Node)]
            if len(remaining) == 1:
                node.replace_all_uses_with(remaining[0])
                graph.erase_node(node)
            return True
        return False

    def _fold_duplicate_branches(self, node: Node, graph: Graph) -> bool:
        """Losslessly fold identical cat input branches into the consumer.

        After a residual ``add(y1, branch)`` collapses to ``y1`` the same
        node can be concatenated twice (``cat([y0, y1, y1, y3])``).  When
        the cat runs along the channel/feature dim and **every** consumer
        is a dense conv/linear, fold each duplicate's input-channel weight
        slice into the kept slice of every consumer and drop the redundant
        cat entries.  Non-foldable consumers (grouped/depthwise conv, other
        module types, a directly-returned cat, an unknown-width input, ...)
        leave the cat untouched -- the duplicate stays but nothing breaks.
        """
        # Axis 1 or -1 can hold channels. Verify their combined width
        # against each consumer before folding any duplicate weights.
        if self.cat_dim(node) not in (1, -1):
            return False
        dups = self.find_duplicate_positions(node)
        if not dups:
            return False
        gm = graph.owning_module
        if gm is None:
            return False
        users = list(node.users)
        if not users or any(u.op != "call_module" for u in users):
            return False
        consumers = [gm.get_submodule(u.target) for u in users]
        # Foldable = a dense linear map over input channels whose input
        # axis spans the whole concatenated width (``_input_channel_axis``).
        axes = [_input_channel_axis(m) for m in consumers]
        if any(axis is None for axis in axes):
            return False
        weights = [m.weight for m in consumers]

        widths = [_node_channel_width(gm, inp) for inp in node.args[0]]
        if any(w is None for w in widths):
            return False
        offsets: list[int] = []
        acc = 0
        for w in widths:
            offsets.append(acc)
            acc += w
        # Each input must tile every consumer's input axis exactly; this
        # also rejects mis-inferred widths and non-channel (e.g. spatial) cats.
        if any(w.shape[axis] != acc for w, axis in zip(weights, axes)):
            return False

        fold_pairs: list[tuple[range, range]] = []
        drop_positions: set[int] = set()
        for idxs in dups.values():
            kp = idxs[0]
            keep_r = range(offsets[kp], offsets[kp] + widths[kp])
            for dp in idxs[1:]:
                fold_pairs.append(
                    (keep_r, range(offsets[dp], offsets[dp] + widths[dp]))
                )
                drop_positions.add(dp)

        for m, axis in zip(consumers, axes):
            _fold_input_channels(m, fold_pairs, axis)

        node.args = (
            [a for i, a in enumerate(node.args[0]) if i not in drop_positions],
        ) + tuple(node.args[1:])
        return True

    def find_duplicate_positions(self, node: Node) -> dict[Node, list[int]]:
        """Map each cat input that appears 2+ times to its list indices.

        Pure FX inspection -- detects when the **same** FX node is
        concatenated more than once (e.g. ``cat([y0, y1, y1, y3])`` once a
        residual ``add(y1, branch)`` has collapsed to ``y1``).  Unlike
        :meth:`simplify`, removing such a duplicate changes the channel
        count, so the caller must fold the consumer weights -- this helper
        only reports *where* the duplicates are.  Indices are ascending,
        so ``idxs[0]`` is the first (kept) occurrence.
        """
        if not (
            len(node.args) >= 1
            and isinstance(node.args[0], (list, tuple))
        ):
            return {}
        positions: dict[Node, list[int]] = {}
        for i, inp in enumerate(node.args[0]):
            if isinstance(inp, Node):
                positions.setdefault(inp, []).append(i)
        return {n: idxs for n, idxs in positions.items() if len(idxs) >= 2}

    def cat_dim(self, node: Node) -> int:
        """Return the concatenation dim from positional/keyword args (default 0)."""
        if len(node.args) >= 2 and isinstance(node.args[1], int):
            return node.args[1]
        dim = node.kwargs.get("dim", 0)
        return dim if isinstance(dim, int) else 0

    @property
    def needs_successor_dim_adjustment(self) -> bool:
        """Dropping a channel slice narrows the input of downstream layers."""
        return True


class ElementWiseHandler(MergeOpHandler):
    """Handle tensor addition, subtraction and multiplication.

    Removing an operand leaves the surviving tensor with its original
    coefficient. A broadcast operand must first match the result shape
    (see :func:`~depth_pruning.graph.rewrite.lone_operands.repeat_lone_operands`).
    """

    targets = ADDITION_TARGETS | SUBTRACTION_TARGETS | MULTIPLICATION_TARGETS

    def _replacement(self, merge_node: Node, pruned_node: Node) -> tuple[Node, float] | None:
        """``(survivor, scale)`` with ``merge == scale * survivor`` once the pruned
        operand reads as its identity (0 for add/sub, 1 for mul).

        ``torch.add``/``torch.sub`` scale the second operand by ``alpha``,
        and ``a - b`` keeps ``-b`` when ``a`` goes.  ``None`` when this cannot
        be proven: a number as survivor (then the pruned module is bypassed
        instead), an ``out=`` write, or a non-numeric ``alpha``.
        """
        if len(merge_node.args) != 2:
            return None
        a, b = merge_node.args
        if (a is pruned_node) == (b is pruned_node):
            return None
        survivor = b if a is pruned_node else a
        if not isinstance(survivor, Node) or broadcast_axes(merge_node, survivor) is None:
            return None
        kwargs = dict(merge_node.kwargs)
        alpha = kwargs.pop("alpha", 1)
        if kwargs or isinstance(alpha, bool) or not isinstance(alpha, (int, float)):
            return None
        if merge_node.target in MULTIPLICATION_TARGETS:
            return None if "alpha" in merge_node.kwargs else (survivor, 1)
        scale = alpha if survivor is b else 1
        if merge_node.target in SUBTRACTION_TARGETS and survivor is b:
            scale = -scale
        return survivor, scale

    def can_detach_input(self, merge_node: Node, pruned_node: Node) -> bool:
        """Check that a surviving tensor and its scale can replace the merge."""
        return self._replacement(merge_node, pruned_node) is not None

    def detach_input(self, merge_node: Node, pruned_node: Node) -> bool:
        """Redirect users to the surviving operand, applying its sign and scale."""
        found = self._replacement(merge_node, pruned_node)
        if found is None:
            return False
        survivor, scale = found
        if scale != 1:
            with merge_node.graph.inserting_after(merge_node):
                survivor = merge_node.graph.call_function(operator.mul, (survivor, scale))
        merge_node.replace_all_uses_with(survivor)
        return True

    def simplify(self, node: Node, graph: Graph) -> bool:
        """Bypass a merge whose two inputs now refer to the same node."""
        if (
            len(node.args) >= 2
            and isinstance(node.args[0], Node)
            and isinstance(node.args[1], Node)
            and node.args[0] is node.args[1]
        ):
            node.replace_all_uses_with(node.args[0])
            graph.erase_node(node)
            return True
        return False

    @property
    def needs_successor_dim_adjustment(self) -> bool:
        """Removing an elementwise operand preserves the merge width."""
        return False


# Registry

MERGE_HANDLERS: list[MergeOpHandler] = [CatHandler(), ElementWiseHandler()]
"""Global registry of merge-operation handlers.

Append a new :class:`MergeOpHandler` instance to extend support to
additional merge operations without modifying the traversal code.
"""


def get_handler_for_target(target) -> MergeOpHandler | None:
    """Look up the handler for an FX ``call_function`` *target*."""
    for handler in MERGE_HANDLERS:
        if handler.is_merge_target(target):
            return handler
    return None


def is_merge_target(target) -> bool:
    """Return *True* when *target* is handled by any registered handler."""
    return get_handler_for_target(target) is not None
