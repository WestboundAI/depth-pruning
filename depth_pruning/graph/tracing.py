# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""Select a tracer and record why each unsuccessful attempt failed."""

from __future__ import annotations

import logging
from typing import Any, Callable

from depth_pruning.errors import TracingError
from depth_pruning.graph.export import parity
from depth_pruning.graph.export.builder import DynamoGraphBuilder
from depth_pruning.graph.graph_builder import GraphBuilder
from depth_pruning.graph.second_trace import TRACE_LOCK
from depth_pruning.utils.example_run import gradients_kept, train_modes_kept

logger = logging.getLogger(__name__)


def create_graph_builder(
    graph_builder_cls: type[GraphBuilder] | None,
    builder_kwargs: dict[str, Any],
    output_transform: Callable | None,
    *,
    dynamic_shapes: Any = None,
) -> GraphBuilder:
    """Trace in evaluation mode, and leave the caller's training flags and gradients as they are.

    An explicit *graph_builder_cls* selects a single tracer. Otherwise,
    try symbolic tracing first and fall back to export on failure. Only
    export uses *dynamic_shapes*. A graph counts only if it gives the
    model's own output on the example.

    A trace stores training flags as constants, hence evaluation mode.
    Dropout calls become layers, so they still follow later mode changes.
    If no attempt succeeds, ``TracingError.failures`` lists the reasons.
    """
    model = builder_kwargs["model"]
    with TRACE_LOCK, train_modes_kept(model), gradients_kept(model):
        model.eval()
        return _traced_builder(graph_builder_cls, builder_kwargs, output_transform, dynamic_shapes)


def _trace(builder: GraphBuilder) -> bool:
    """Trace with *builder*, and return whether its graph can stand in for the model.

    ``torch.fx`` runs ``forward`` on stand-ins for the arguments. A check
    such as ``isinstance(x, torch.Tensor)`` then takes the other way without
    a word, so the graph's output is compared with the model's. A builder
    with its own way of tracing answers for its graph itself, as export does.
    """
    model = builder.model
    builder.try_build_fx_graph()
    if builder.fx_graph is None or type(builder).try_build_fx_graph is not GraphBuilder.try_build_fx_graph:
        return builder.fx_graph is not None
    mismatch = parity.output_mismatch(builder.fx_graph, model, model, *builder.example_call, symbolic=True)
    if mismatch is not None:
        reason = f"symbolic_trace: the traced graph does not reproduce the model ({mismatch})"
        logger.info(reason)
        builder.trace_failures.append(reason)
    return mismatch is None


def _traced_builder(
    graph_builder_cls: type[GraphBuilder] | None,
    builder_kwargs: dict[str, Any],
    output_transform: Callable | None,
    dynamic_shapes: Any,
) -> GraphBuilder:
    if graph_builder_cls is not None:
        kwargs = dict(builder_kwargs)
        if (
            graph_builder_cls is not GraphBuilder
            and output_transform is not None
        ):
            kwargs["output_transform"] = output_transform
        if graph_builder_cls is DynamoGraphBuilder or issubclass(
            graph_builder_cls, DynamoGraphBuilder,
        ):
            kwargs["dynamic_shapes"] = dynamic_shapes
        builder = graph_builder_cls(**kwargs)
        if not _trace(builder):
            raise TracingError(builder.trace_failures)
        return builder

    builder = GraphBuilder(**builder_kwargs)
    if _trace(builder):
        return builder

    logger.info("Falling back to DynamoGraphBuilder (torch.export)")
    dynamo_kwargs = dict(builder_kwargs)
    if output_transform is not None:
        dynamo_kwargs["output_transform"] = output_transform
    dynamo_kwargs["dynamic_shapes"] = dynamic_shapes
    dynamo_builder = DynamoGraphBuilder(**dynamo_kwargs)
    if not _trace(dynamo_builder):
        raise TracingError(builder.trace_failures + dynamo_builder.trace_failures)
    return dynamo_builder
