# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""Rewrites that an exported graph needs before pruning.

* :func:`erase_metadata_checks` frees it of the device and the number
  format of the trace.
* :func:`remap_aten_merge_targets` gives ATen merges their Python
  operators, so the merge handlers recognise them.
"""

from __future__ import annotations

import operator
from typing import Any

import torch
from torch.fx import Graph, GraphModule, Node

from depth_pruning.graph.ops import INPLACE_OPERATORS


def erase_metadata_checks(program: torch.export.ExportedProgram) -> None:
    """Take out the checks that hold *program* to the device and the number format of its trace.

    Export puts one in front of each conversion such as ``x.to(y.dtype)``.
    The conversion itself stays and takes any input, so a model without
    the checks can move to another device and run under ``torch.autocast``.
    """
    for module in program.graph_module.modules():
        if not isinstance(module, GraphModule):
            continue
        checks = [node for node in module.graph.nodes
                  if node.target is torch.ops.aten._assert_tensor_metadata.default]
        for node in checks:
            module.graph.erase_node(node)
        if checks and module is not program.graph_module:  # That one is taken apart next.
            module.recompile()


def _aten_merge_map() -> dict[Any, Any]:
    """Aten-to-Python-operator mapping for merge nodes.

    Returns ``{}`` when the expected aten ops don't exist (older PyTorch
    builds); callers treat an empty map as a no-op.
    """
    try:
        return {
            torch.ops.aten.add.Tensor: operator.add,
            torch.ops.aten.add_.Tensor: operator.iadd,
            torch.ops.aten.sub.Tensor: operator.sub,
            torch.ops.aten.sub_.Tensor: operator.isub,
            torch.ops.aten.mul.Tensor: operator.mul,
            torch.ops.aten.mul_.Tensor: operator.imul,
            torch.ops.aten.cat.default: torch.cat,
        }
    except AttributeError:
        return {}


def remap_aten_merge_targets(graph: Graph) -> None:
    """Replace aten merge-op targets with their Python-operator equivalents
    so the existing :mod:`merge_handlers` recognise them.

    An in-place call merges two branches only if it reads both and its
    result is read: ``y.mul_(2)`` and the statement ``y[:, :4] *= x`` stay
    ATen operations. Those tell FX that they write, so dead-code
    elimination leaves the statement in the graph.
    """
    mapping = _aten_merge_map()
    if not mapping:
        return
    for node in graph.nodes:
        if node.op == "call_function" and node.target in mapping:
            operation = mapping[node.target]
            # Python arithmetic operators cannot bind ATen's keyword-only
            # coefficients (e.g. add(alpha=2)). Keep that schema intact for
            # addition adapters and preserve the original forward semantics.
            if operation is not torch.cat and (
                node.kwargs or len(node.args) != 2
            ):
                continue
            if operation in INPLACE_OPERATORS and not (node.users and isinstance(node.args[1], Node)):
                continue
            node.target = operation
