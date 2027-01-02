# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""Checks that a traced graph can stand in for the model.

:func:`probe_compatibility` requires calls to the model's own transform
modules, and :func:`output_mismatch` compares outputs on the example
inputs. A symbolic trace needs the second check only.
"""

from __future__ import annotations

import logging
from dataclasses import fields, is_dataclass
from typing import Any, Callable, Iterator

import torch
from torch.fx import GraphModule
from torch.nn import Module
from torch.utils._pytree import tree_leaves

from depth_pruning.utils.example_run import example_call, gradients_kept, own_copy, restore_point, state_devices

logger = logging.getLogger(__name__)

_PART = 2**22
"""How many numbers of two outputs are compared at a time."""


def probe_compatibility(
    flat_gm: GraphModule,
    original_model: Module,
    transform_types: set[type],
) -> bool:
    """Validate that the flat graph has usable ``call_module`` nodes
    whose targets resolve against the original model."""
    call_targets = [
        n.target for n in flat_gm.graph.nodes if n.op == "call_module"
    ]
    if not call_targets:
        return False

    orig_names = {name for name, _ in original_model.named_modules()}
    resolvable = sum(1 for t in call_targets if t in orig_names)
    if resolvable == 0:
        return False

    orig_types: dict[str, type] = {
        name: type(mod) for name, mod in original_model.named_modules()
    }
    has_transform = any(
        any(issubclass(orig_types.get(t, type(None)), tt) for tt in transform_types)
        for t in call_targets
    )
    if not has_transform:
        logger.info(
            "DynamoGraphBuilder: unflattened graph has %d call_module nodes "
            "but none are transform types.",
            len(call_targets),
        )
        return False

    return True


def _tolerance(dtype: torch.dtype) -> tuple[float, float]:
    """``(rtol, atol)`` for comparing the flat graph with the model."""
    if dtype in (torch.float16, torch.bfloat16):
        return 1e-2, 1e-2
    if dtype.is_floating_point or dtype.is_complex:
        return 1e-3, 1e-3
    return 0.0, 0.0


def _tensors(output: Any) -> list[torch.Tensor]:
    """The tensors of a model's output, in order, with those of a dataclass, which PyTorch takes for one value."""
    tensors: list[torch.Tensor] = []
    for leaf in tree_leaves(output):
        if isinstance(leaf, torch.Tensor):
            tensors.append(leaf)
        elif is_dataclass(leaf) and not isinstance(leaf, type):
            tensors += _tensors([getattr(leaf, field.name) for field in fields(leaf)])
    return tensors


def _in_parts(a: torch.Tensor, e: torch.Tensor) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """The same part of both tensors at a time, of at most :data:`_PART` numbers each.

    A part is a view, so nothing is copied. Only strided tensors are cut.
    """
    if a.numel() <= _PART or not a.layout == e.layout == torch.strided:
        yield a, e
        return
    axis = next(axis for axis, size in enumerate(a.shape) if size > 1)
    for halves in zip(a.chunk(2, axis), e.chunk(2, axis)):
        yield from _in_parts(*halves)


def _difference(a: torch.Tensor, e: torch.Tensor, rtol: float | None, atol: float | None) -> str | None:
    """What ``assert_close`` says of *a* and *e*, or ``None`` if they are close.

    It makes several tensors as large as the two it compares. For the logits
    of a language model these can take more memory than the weights, so it
    gets a part at a time, and both as a whole only to describe a difference.
    """
    def said(a: torch.Tensor, e: torch.Tensor) -> str | None:
        try:
            torch.testing.assert_close(a, e, rtol=rtol, atol=atol, equal_nan=True)
        except AssertionError as exc:
            return " ".join(line.strip() for line in str(exc).splitlines() if line.strip())
        return None

    return said(a, e) if any(said(*part) is not None for part in _in_parts(a, e)) else None


def output_mismatch(
    flat_gm: GraphModule,
    reference: Module,
    state_model: Module,
    example_inputs: Any,
    example_kwargs: dict | None = None,
    output_transform: Callable | None = None,
    *,
    symbolic: bool = False,
) -> str | None:
    """Why *flat_gm* does not reproduce *reference*; ``None`` when it does.

    Each runs on its own copy of *example_inputs*, which a model may write
    into, and from the same buffers and RNG state of *state_model*, without
    gradients.  All of them are restored afterwards.  The flat graph returns
    the export's output leaves rather than the model's nested structure,
    so tensor leaves are compared in order: count, shapes, and dtypes
    first, then values.  NaN and infinity positions must match.

    Export replaces operations, which moves digits. A *symbolic* trace is
    made of the model's own operations, so only rounding may differ. A model
    whose ``forward`` takes gradients itself fails where PyTorch records
    none. A symbolic trace keeps that step as a call, so both then run with
    gradients, and those left on the weights count as outputs. Export leaves
    the step out or writes it as operations, which no edit would follow.
    """
    call = example_call(example_inputs, example_kwargs)
    devices = state_devices(state_model, call)
    restore = restore_point(state_model, devices)

    def run(fn: Callable, gradients: bool, transform: Callable | None = None) -> list[torch.Tensor]:
        restore()
        for device in {torch.device("cpu"), *devices}:
            torch.rand(1, device=device)  # A trace may hold the random numbers that come first.
        with torch.set_grad_enabled(gradients), gradients_kept(state_model):
            args, kwargs = own_copy(call)
            output = fn(*args, **kwargs)
            if transform is not None:
                output = transform(output)
            return _tensors([output, *(parameter.grad for parameter in state_model.parameters())])

    label, gradients = "model", False
    try:
        try:
            expected = run(reference, gradients, output_transform)
        except Exception:
            if not symbolic:
                raise
            gradients = True
            expected = run(reference, gradients, output_transform)
        label = "flat graph"
        actual = run(flat_gm, gradients)
    except Exception as exc:
        return f"the {label} raised {type(exc).__name__}: {exc}"
    finally:
        restore()

    if len(actual) != len(expected):
        return f"{len(actual)} output tensors, expected {len(expected)}"
    for i, (a, e) in enumerate(zip(actual, expected)):
        if a.shape != e.shape or a.dtype != e.dtype:
            return (
                f"output {i} is {tuple(a.shape)} {a.dtype}, "
                f"expected {tuple(e.shape)} {e.dtype}"
            )
    for i, (a, e) in enumerate(zip(actual, expected)):
        rtol, atol = (None, None) if symbolic else _tolerance(e.dtype)  # None: PyTorch's own, for rounding
        difference = _difference(a, e, rtol, atol)
        if difference is not None:
            return f"output {i} differs: {difference}"
    return None
