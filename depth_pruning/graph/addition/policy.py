# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""Immutable, per-pruner extension registration (no global registries)."""
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class AdditionPolicy:
    """Configure how a pruner recognizes sums and selects their replacements.

    Each ``with_`` method returns a new policy. Use node names from
    ``pruner.model.graph`` for overrides. For example::

        policy = dp.AdditionPolicy.standard().with_override("add", "conv3")
        pruner = dp.DepthPruner(model, x, addition_policy=policy)

    Custom proposals pass the same checks as built-in proposals.
    ``pruner.addition_diagnostics`` records rejected candidates. The
    ``context`` passed to rules and adapters describes the graph's shapes,
    storage and module names. They return ``Proposal``, ``Operation`` and
    ``Addition`` objects from ``depth_pruning.graph.addition``.
    """
    rules: tuple = ()
    operation_adapters: tuple = ()
    addition_adapters: tuple = ()
    # (addition node name, retained node name); still subject to validation.
    overrides: tuple[tuple[str, str], ...] = ()
    boundaries: tuple[tuple[str, str], ...] = ()
    channel_alignment: bool = True

    def __post_init__(self):
        for field in ("rules", "operation_adapters", "addition_adapters", "overrides", "boundaries"):
            object.__setattr__(self, field, tuple(getattr(self, field)))
        if len(dict(self.overrides)) != len(self.overrides):
            raise ValueError("Duplicate addition boundary overrides")
        if len(dict(self.boundaries)) != len(self.boundaries):
            raise ValueError("Duplicate addition output boundaries")

    @classmethod
    def standard(cls):
        """Start with the built-in addition rules."""
        return cls()

    def with_rule(self, rule):
        """Add a rule that proposes a replacement for a sum.

        ``rule(node, context)`` returns a ``Proposal`` to override the built-in
        rule or ``None`` to defer. Multiple proposals for one sum cause rejection.
        """
        return replace(self, rules=self.rules + (rule,))

    def with_operation(self, adapter):
        """Describe the shape and storage effects of a custom operation.

        ``adapter(node, context)`` returns an ``Operation`` or ``None``.
        Discovery rejects a branch when it cannot account for an operation.
        """
        return replace(self, operation_adapters=self.operation_adapters + (adapter,))

    def with_addition(self, adapter):
        """Recognize additional ways to express a sum.

        ``adapter(node, context)`` returns an ``Addition`` describing both
        operands and their coefficients, or ``None`` to defer.
        """
        return replace(self, addition_adapters=self.addition_adapters + (adapter,))

    def with_override(self, add_node, retained_node):
        """Select the node whose value replaces *add_node* when the group is removed.

        This has no effect on ``x + f(x)``, where *x* always stays.
        """
        return replace(self, overrides=self.overrides + ((add_node, retained_node),))

    def with_boundary(self, add_node, end_node):
        """Include operations through *end_node*, such as an activation after the sum."""
        return replace(self, boundaries=self.boundaries + ((add_node, end_node),))

    def with_channel_alignment(self, enabled=True):
        """Allow width-changing additions to be removed (the default), or keep them with ``False``.

        Their removal narrows the wider side.
        """
        return replace(self, channel_alignment=bool(enabled))
