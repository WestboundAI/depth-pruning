# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""How export sees the model, and what the flat graph assumes about its inputs.

* :func:`default_dynamic_shapes` picks ``Dim.AUTO`` dimensions for common inputs.
* :func:`export_output_wrapper` and :func:`wrapper_shapes` export
  ``output_transform(model(...))`` with the model's own signature.
* :func:`preserve_input_constraints` keeps export's input guards in the
  flattened graph.
"""

from __future__ import annotations

import inspect
from typing import Any, Callable

import torch
from torch import nn
from torch.fx import Graph, GraphModule, Node
from torch.fx.graph import _PyTreeCodeGen
from torch.utils._pytree import tree_flatten


def default_dynamic_shapes(example_inputs: Any) -> Any:
    """Suggest variable dimensions for one positional tensor using ``Dim.AUTO``.

    Allow both axes of 2D token IDs and the batch axis of 4D floating-point
    images to vary. A one-element tuple or list is unwrapped. Other inputs
    return ``None``. The caller skips inference for keyword inputs.

    Named ``Dim`` objects fail on attention such as Qwen3's. With
    ``Dim.AUTO``, export can still specialize a dimension when the model
    requires it. The flattened graph keeps those constraints.
    """
    try:
        Dim = torch.export.Dim
        auto = Dim.AUTO
    except AttributeError:
        return None

    if isinstance(example_inputs, torch.Tensor):
        tensor = example_inputs
    elif isinstance(example_inputs, (tuple, list)) and len(example_inputs) == 1 \
            and isinstance(example_inputs[0], torch.Tensor):
        tensor = example_inputs[0]
    else:
        return None

    if tensor.dim() == 2 and not tensor.is_floating_point():
        return ({0: auto, 1: auto},)
    if tensor.dim() == 4 and tensor.is_floating_point():
        return ({0: auto},)
    return None


class _OutputTransform(nn.Module):
    def __init__(self, fn: Callable):
        super().__init__()
        self.fn = fn

    def forward(self, result):
        return self.fn(result)


def export_output_wrapper(model, transform, args, kwargs):
    """Delegate the supplied forward signature and transform its result inside export."""
    from torch.export._trace import _get_forward_arg_names

    graph = Graph()
    names = _get_forward_arg_names(model, args, kwargs)
    inputs = [graph.placeholder(name) for name in names]
    positional = tuple(inputs[:len(args)])
    keywords = dict(zip(kwargs, inputs[len(args):]))
    result = graph.call_module("model", positional, keywords)
    graph.output(graph.call_module("output_transform", (result,)))
    return GraphModule({"model": model, "output_transform": _OutputTransform(transform)}, graph)


def wrapper_shapes(model, wrapper, call, shapes):
    """Map forward's shape spec (including *args/**kwargs) to wrapper parameters."""
    if not isinstance(shapes, (dict, tuple, list)):
        return shapes  # e.g. a ShapesCollection keyed by tensor identity
    args, kwargs = call
    names = list(inspect.signature(wrapper.forward).parameters)
    if isinstance(shapes, dict) and shapes.keys() == set(names):
        return shapes
    if len(names) == 1 and not kwargs and isinstance(shapes, dict) and shapes.keys() == {"x"}:
        return {names[0]: shapes["x"]}  # signature of the previous single-input wrapper

    keywords = dict(zip(kwargs, names[len(args):]))
    slots = inspect.signature(model.forward).bind(*names[:len(args)], **keywords)
    if isinstance(shapes, (list, tuple)):
        shapes = dict(zip(slots.arguments, shapes, strict=True))
    flat_names, spec = tree_flatten(slots.arguments)
    return dict(zip(flat_names, spec.flatten_up_to(shapes), strict=True))


class _ExportInputConstraints(nn.Module):
    """Keep export's input guards when its computation graph is flattened.

    Store guard expressions, not the exported model or its weights.
    Older PyTorch releases use a metadata-based input check instead.
    """

    _is_impure = True  # A user-less call must survive FX dead-code removal.

    def __init__(self, ep: torch.export.ExportedProgram, guarded: GraphModule) -> None:
        super().__init__()
        self._guards_code: list[str] | None = None
        self._input_paths: Any = None
        self._placeholders: list[Node] = []
        self._ranges = ep.range_constraints
        user_inputs = {
            spec.arg.name: spec.arg for spec in ep.graph_signature.input_specs
            if spec.kind.name == "USER_INPUT"
        }
        inputs = [
            node for node in ep.graph.nodes
            if node.op == "placeholder" and node.name in user_inputs
        ]
        self.num_inputs = len(inputs)
        # Export's own guards compare numbers, flags and strings with the example, but skip None.
        self._none_inputs = {
            index: node.name for index, node in enumerate(inputs)
            if getattr(user_inputs[node.name], "value", node) is None
        }
        if hasattr(guarded, "_guards_fn"):
            # Use the same guard construction as ExportedProgram.module().
            # Retain its source expressions so deepcopy and torch.save can
            # rebuild the generated callable without pickling a local function.
            from torch.export import _unlift

            signature = inspect.signature(guarded.forward)
            self._input_paths = _unlift._get_input_paths(ep.example_inputs, signature)
            self._guards_code = _unlift._get_input_guards_for_graph(
                list(guarded.graph.find_nodes(op="placeholder")),
                self._ranges, self._input_paths,
            )
            guards = _unlift._force_ep_signature_match(ep._guards_code, self._input_paths)
            self._guards_code.extend(_unlift._force_gm_signature_match(guards, signature))
            self._compile_guards()
        else:
            if getattr(ep, "_guards_code", None):
                raise RuntimeError("This PyTorch version cannot preserve the export input guards")
            # Detached placeholder nodes avoid retaining the export graph.
            graph = Graph()
            for node in inputs:
                placeholder = graph.placeholder(node.name)
                placeholder.meta["val"] = node.meta.get("val")
                self._placeholders.append(placeholder)

    def _compile_guards(self) -> None:
        from torch.export._unlift import _convert_guards_code_to_fn

        self._check = _convert_guards_code_to_fn(self._guards_code, self._input_paths).forward

    def __getstate__(self):
        state = super().__getstate__()
        state.pop("_check", None)
        return state

    def __setstate__(self, state):
        super().__setstate__(state)
        if self._guards_code is not None:
            self._compile_guards()

    def forward(self, *args: Any) -> None:
        try:
            for index, name in self._none_inputs.items():
                if args[index] is not None:
                    raise RuntimeError(f"Guard failed: {name} is None")
            if self._guards_code is not None:
                self._check(*args)
            else:
                from torch._export.utils import _check_input_constraints_for_graph
                from torch.utils._pytree import tree_flatten_with_path

                _check_input_constraints_for_graph(
                    self._placeholders, tree_flatten_with_path(args)[0], self._ranges,
                )
        except (AssertionError, RuntimeError) as exc:
            raise RuntimeError(
                "Input violates the exported graph's shape constraints; "
                f"retrace with the intended input shapes. {exc}"
            ) from exc


def preserve_input_constraints(flat_gm: GraphModule, ep: torch.export.ExportedProgram) -> None:
    """Insert the export input check before the flattened computation."""
    placeholders = [node for node in flat_gm.graph.nodes if node.op == "placeholder"]
    if not placeholders:
        return
    # Unflatten exposes tensor leaves as graph placeholders. Restore export's
    # public input structure while keeping the pruning graph's tensor output.
    guarded = ep.module()
    info = guarded.graph._codegen.pytree_info
    flat_gm.graph.set_codegen(_PyTreeCodeGen(info._replace(out_spec=None)))
    constraints = _ExportInputConstraints(ep, guarded)
    if len(placeholders) != constraints.num_inputs:
        raise RuntimeError("Flattening changed the number of inputs needed by the export guards")
    name = "_depth_pruning_input_constraints"
    while hasattr(flat_gm, name):
        name = "_" + name
    flat_gm.add_module(name, constraints)
    with flat_gm.graph.inserting_after(placeholders[-1]):
        flat_gm.graph.call_module(name, tuple(placeholders))
    flat_gm.recompile()
