# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""Convert an exported model to a single FX graph for pruning.

``DepthPruner`` tries this builder when symbolic tracing fails. Pass
``graph_builder_cls=DynamoGraphBuilder`` to use export alone.
"""

from __future__ import annotations

import inspect
import logging
from contextlib import nullcontext
from typing import Any, Callable

import torch
from torch.fx import GraphModule, Node
from torch.nn import Module

from depth_pruning.graph.devices import ask_an_input, follow_inputs
from depth_pruning.graph.dropout import erase_views, recorded_by_export
from depth_pruning.graph.export import flatten, guards, parity, patches
from depth_pruning.graph.export.blocks import blocks_to_layers, unpack_blocks
from depth_pruning.graph.graph_builder import GraphBuilder
from depth_pruning.graph.ops import every_graph
from depth_pruning.graph.with_blocks import autocast_on_paper
from depth_pruning.utils.example_run import restore_point, state_devices

logger = logging.getLogger(__name__)


class DynamoGraphBuilder(GraphBuilder):
    """Trace with ``torch.export`` and check the flattened graph against the example output.

    Export follows the execution path taken by the example inputs.
    The flattened graph retains the input guards for that path. If
    dynamic export fails, the builder retries with fixed shapes.

    Args:
        output_transform: Optional selection to export with the model.
            If the wrapped model cannot be exported and flattened, the
            builder retries with the original output.
        dynamic_shapes: Shape specification for ``torch.export.export``.
            By default, infer variable dimensions for a single positional
            image batch or token tensor. Pass ``False`` to fix all dimensions.
        **kwargs: Arguments for :class:`GraphBuilder`.
    """

    def __init__(
        self,
        *,
        output_transform: Callable | None = None,
        dynamic_shapes: Any = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._output_transform = output_transform
        args, keywords = self.example_call
        if keywords:
            # Export builds the public FX signature in example order. Keep
            # declared parameters in forward order even for f(y=y, x=x).
            # Extra **kwargs retain their insertion order.
            params = inspect.signature(self.model.forward).parameters.values()
            declared = {p.name: keywords[p.name] for p in params if p.name in keywords
                        and p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)}
            self.example_call = args, {**declared, **keywords}
        if dynamic_shapes is False:
            self._dynamic_shapes: Any = None
        elif dynamic_shapes is None:
            self._dynamic_shapes = None if keywords else guards.default_dynamic_shapes(args)
        else:
            self._dynamic_shapes = dynamic_shapes
        # Retained as the source for the initial ``torch.export()`` and
        # ``parity.probe_compatibility()``.  Only used during the first
        # ``try_build_fx_graph()`` call; never used for re-export.
        self._original_model = self.model

    def _extra_type_sources(self) -> tuple[Module, ...]:
        """Recover types of modules that export inlined.

        The flattened graph may retain only a generic module for a scope.
        Use the original model to classify that scope during discovery.
        """
        if self._original_model is None:
            return ()
        return (self._original_model,)

    def try_build_fx_graph(self) -> None:
        """Accept the flattened graph only if it still calls a transform module and matches the example output.

        The model finds autocast switched on, but nothing is cast
        (:func:`~depth_pruning.graph.with_blocks.autocast_on_paper`). So the
        graph keeps the steps that the model takes out of autocast. A model
        that gives another output then is traced again without.
        """
        restore = restore_point(
            self._original_model, state_devices(self._original_model, self.example_call),
        )
        flat_gm = None
        try:
            for on_paper in (True, False):
                restore()
                self.trace_failures.clear()
                flat_gm = self._traced(restore, on_paper)
                if flat_gm is not None:
                    break
        finally:
            restore()
        for failure in self.trace_failures:
            logger.warning("DynamoGraphBuilder: %s", failure)
        self.fx_graph = flat_gm
        self.group_builder = None
        if flat_gm is not None:
            self.model = flat_gm
            self._dep_graph_args.pop("output_transform", None)
            self.group_builder = self._make_group_builder(flat_gm)

    def _traced(self, restore: Callable[[], None], on_paper: bool) -> GraphModule | None:
        """The flattened graph, if it can stand in for the model. ``trace_failures`` says why if not."""
        with autocast_on_paper(*self.traced_home) if on_paper else nullcontext():
            flat_gm, used_wrapper = self._try_export_and_flatten(restore=restore)
        if flat_gm is None:
            return None

        # Before the probe and output check, so both see the final graph.
        self.normalize_traced_graph(flat_gm)

        if not parity.probe_compatibility(
            flat_gm, self._original_model, self._transform_types,
        ):
            self.trace_failures.append("the exported graph calls no transform module of the model")
            return None

        restore()
        reason = parity.output_mismatch(
            flat_gm, self._original_model, self._original_model, *self.example_call,
            self._output_transform if used_wrapper else None,
        )
        if reason is not None:
            self.trace_failures.append(f"the exported graph does not reproduce the model ({reason})")
            return None
        return flat_gm

    def _try_export_and_flatten(
        self, *, restore: Callable[[], None] | None = None,
    ) -> tuple[GraphModule | None, bool]:
        """Try export + unflatten + flatten.

        Returns ``(flat_gm, used_wrapper)``: *flat_gm* is ``None`` on
        failure, and *used_wrapper* tells whether the graph computes
        ``output_transform(model(x))`` rather than ``model(x)``.
        """
        if restore is None:
            restore = restore_point(
                self._original_model, state_devices(self._original_model, self.example_call),
            )
        attempts = [(self._original_model, "", False)]
        # Prefer the wrapper for non-pytree outputs such as CausalLMOutputWithPast.
        if self._output_transform is not None:
            wrapper = guards.export_output_wrapper(
                self._original_model, self._output_transform, *self.example_call,
            )
            attempts.insert(0, (wrapper, "model", True))
        for model, prefix, used_wrapper in attempts:
            try:
                flat_gm = self._export_unflatten_flatten(
                    model, strip_prefix=prefix, restore=restore,
                )
                if flat_gm is not None:
                    return flat_gm, used_wrapper
            finally:
                # Unflatten/flatten failures must not poison the next attempt.
                restore()
        return None, False

    @property
    def _leaf_types(self) -> tuple[type, ...]:
        """Module types kept as ``call_module`` leaves in the flat graph.

        Includes transform types (Linear, Conv), norm types (BatchNorm,
        LayerNorm, etc.), activation types (SiLU, GELU, etc.
        including auto-discovered third-party types like HuggingFace
        ``SiLUActivation``), and dropout types, which read their training
        flag only as layers.

        Modules whose ``InterpreterModule`` returns multiple values
        (e.g. ``Qwen3RMSNorm``) are still inlined by the output-count
        guard in ``flatten._should_inline``, even if their type is listed here.
        """
        return tuple(self._transform_types | self._norm_types | self._act_types | self._dropout_types)

    def _export_unflatten_flatten(
        self,
        model_to_export: Module,
        strip_prefix: str,
        *,
        restore: Callable[[], None],
    ) -> GraphModule | None:
        """Run the full export → unflatten → flatten pipeline."""
        def export(**kwargs: Any) -> torch.export.ExportedProgram:
            try:
                args, keywords = self.example_call
                if strip_prefix and "dynamic_shapes" in kwargs:
                    kwargs["dynamic_shapes"] = guards.wrapper_shapes(
                        self._original_model, model_to_export, self.example_call, kwargs["dynamic_shapes"],
                    )
                with recorded_by_export(self._original_model, self._dropout_types):
                    program = torch.export.export(model_to_export, args, kwargs=keywords, **kwargs)
                erase_views(program)
                patches.erase_metadata_checks(program)
                unpack_blocks(program.graph_module, device)
                return program
            finally:
                # Exported constants can alias the model's buffers. Restore
                # them before unflatten clones values or a retry reads them.
                restore()

        device = self.traced_home[0]
        export_kwargs: dict[str, Any] = {"strict": False}
        if self._dynamic_shapes is not None:
            export_kwargs["dynamic_shapes"] = self._dynamic_shapes
        try:
            ep = export(**export_kwargs)
        except Exception as exc:
            self.trace_failures.append(f"torch.export: {type(exc).__name__}: {exc}")
            if self._dynamic_shapes is not None:
                logger.info(
                    "DynamoGraphBuilder: retrying torch.export with static shapes"
                )
                try:
                    ep = export(strict=False)
                except Exception as exc2:
                    self.trace_failures.append(
                        f"torch.export with static shapes: {type(exc2).__name__}: {exc2}")
                    return None
            else:
                return None

        try:
            from torch.export import unflatten

            uf = unflatten(ep)
        except Exception as exc:
            self.trace_failures.append(f"unflatten: {type(exc).__name__}: {exc}")
            return None

        try:
            flat_gm = flatten.flatten_module_graph(
                uf,
                self._original_model,
                strip_prefix=strip_prefix,
                leaf_types=self._leaf_types,
            )
            follow_inputs(flat_gm, _inputs(flat_gm), device)  # A block gets what its steps read, also the device.
            for gm in every_graph(flat_gm):
                here = ask_an_input(gm, _inputs(gm), device)
                blocks_to_layers(gm, lambda _call: here)
                if isinstance(here, Node) and not here.users:
                    gm.graph.erase_node(here)
                if gm is not flat_gm:  # a branch of torch.cond
                    gm.recompile()
            patches.remap_aten_merge_targets(flat_gm.graph)
            guards.preserve_input_constraints(flat_gm, ep)
        except Exception as exc:
            self.trace_failures.append(f"flatten: {type(exc).__name__}: {exc}")
            return None

        return flat_gm


def _inputs(gm: GraphModule) -> dict[Node, Any]:
    """The inputs of an exported graph with their example values, which have no data."""
    return {node: node.meta.get("val") for node in gm.graph.nodes if node.op == "placeholder"}
