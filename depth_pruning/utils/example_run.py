# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""Run a model on its example inputs and leave no trace of the run.

The pruner, both graph builders and calibration run the model while they
trace, rank and check edits. Each run must leave training flags, buffers,
gradients, random number generators, what the model keeps in its attributes
and the example itself as it found them; the helpers here record what a run
can change and put it back.
"""

from __future__ import annotations

import copy
import inspect
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import torch
from torch.fx import Interpreter
from torch.nn import Module
from torch.utils._pytree import tree_leaves, tree_map_only


def example_call(inputs: Any, kwargs: dict[str, Any] | None = None) -> tuple[tuple, dict]:
    """Normalize the public example inputs to a Python call (args, kwargs)."""
    if isinstance(inputs, dict) and kwargs is None:
        return (), inputs
    args = tuple(inputs) if isinstance(inputs, (list, tuple)) else (inputs,)
    return args, {} if kwargs is None else kwargs


def home(model: Module, inputs: Any = ()) -> tuple[torch.device, torch.dtype]:
    """The device and the number format of *model*: those of its first tensor, or of *inputs* if it holds none."""
    tensors = [*model.parameters(), *model.buffers()]
    tensors = tensors or [leaf for leaf in tree_leaves(inputs) if isinstance(leaf, torch.Tensor)]
    device = tensors[0].device if tensors else torch.device("cpu")
    return device, next((tensor.dtype for tensor in tensors if tensor.is_floating_point()), torch.get_default_dtype())


def moved_along(inputs: Any, before: tuple[torch.device, torch.dtype], now: tuple[torch.device, torch.dtype]) -> Any:
    """*inputs* as a model takes them whose :func:`home` was *before* when they were given, and is *now* another.

    A tensor that was elsewhere, or had another number format, keeps it.
    """
    if before == now:
        return inputs

    def moved(tensor: torch.Tensor) -> torch.Tensor:
        own = tensor.device, tensor.dtype
        device, dtype = (new if mine == old else mine for mine, old, new in zip(own, before, now))
        return tensor.detach().to(device, dtype).requires_grad_(tensor.requires_grad)

    return tree_map_only(torch.Tensor, moved, inputs)


def own_copy(inputs: Any) -> Any:
    """*inputs* with a copy of each tensor, for a run that may write into it or take gradients for it."""
    return tree_map_only(torch.Tensor, lambda t: t.detach().clone().requires_grad_(t.requires_grad), inputs)


@contextmanager
def train_modes_kept(model: Module) -> Iterator[None]:
    """Put every module's ``training`` flag back when the block exits."""
    modes = [(module, module.training) for module in model.modules()]
    try:
        yield
    finally:
        for module, training in modes:
            module.training = training


@contextmanager
def gradients_kept(model: Module) -> Iterator[None]:
    """Let the block start without gradients in *model*, and put them back when it exits.

    A ``forward`` that takes gradients itself would add to them.
    """
    own = [(parameter, parameter.grad) for parameter in model.parameters()]
    try:
        for parameter, _ in own:
            parameter.grad = None
        yield
    finally:
        for parameter, grad in own:
            parameter.grad = grad


@contextmanager
def example_run(model: Module, inputs: Any) -> Iterator[Any]:
    """Lend the block a copy of *inputs* for a run of *model* in eval mode, and undo what the run changes.

    That is everything a :func:`restore_point` saves, the gradients and the training flags.
    """
    restore = restore_point(model, state_devices(model, inputs))
    try:
        with train_modes_kept(model), gradients_kept(model):
            model.eval()
            yield own_copy(inputs)
    finally:
        restore()


def interpret_example(interpreter: Interpreter, call: tuple[tuple, dict]) -> None:
    """Run the graph of *interpreter* once on the example *call*, in eval mode without gradients.

    Runs node by node, so the graph's code is not recompiled, and leaves no
    trace of the run on the model and the example (:func:`example_run`).
    """
    model = interpreter.module
    with example_run(model, call) as (args, kwargs), torch.no_grad():
        bound = inspect.signature(model.forward).bind(*args, **kwargs)
        bound.apply_defaults()
        interpreter.run(*bound.args)


def state_devices(model: Module, example_inputs: Any) -> set[torch.device]:
    """Devices whose RNG state can be used by the model or its inputs."""
    devices = {t.device for t in tree_leaves(example_inputs) if isinstance(t, torch.Tensor)}
    return devices | {p.device for p in model.parameters()} | {b.device for b in model.buffers()}


def rng_restore_point(devices: set[torch.device]) -> Callable[[], None]:
    """Snapshot the CPU generator and the generator of each accelerator in *devices*.

    Returns a function that puts every snapshot back.
    """
    rng: list[tuple[torch.device | None, torch.Tensor]] = [(None, torch.get_rng_state())]
    for device in devices:
        if device.type not in ("cpu", "meta"):
            rng.append((device, torch.get_device_module(device.type).get_rng_state(device)))

    def restore() -> None:
        for device, state in rng:
            if device is None:
                torch.set_rng_state(state)
            else:
                torch.get_device_module(device.type).set_rng_state(state, device)

    return restore


def _attributes_restore_point(module: Module) -> Callable[[], None]:
    """Snapshot the attributes of *module*, where ``forward`` may keep a cache or a counter.

    Returns a function that puts them back. It leaves a module alone that
    has got a new layer, weight or buffer in the meantime, because the
    traced graph shares it.
    """
    attributes = dict(vars(module))
    contents = [(value, copy.copy(value)) for value in attributes.values() if type(value) in (dict, list, set)]
    owned = [*module._modules, *module._parameters, *module._buffers]

    def restore() -> None:
        if [*module._modules, *module._parameters, *module._buffers] != owned:
            return
        training = module.training
        vars(module).clear()
        vars(module).update(attributes, training=training)
        for value, saved in contents:
            value.clear()
            if isinstance(value, list):
                value.extend(saved)
            else:
                value.update(saved)

    return restore


def restore_point(model: Module, devices: set[torch.device]) -> Callable[[], None]:
    """Snapshot *model*'s buffers, the attributes of its own modules, and the RNG state of *devices*.

    Returns a function that puts them back, so two runs can start from
    the same state and leave none behind. Layers of PyTorch keep nothing
    but buffers. A weight that ``forward`` itself rewrites, as a max-norm
    constraint does, stays rewritten, as after any other call.
    """
    restore_attributes = [
        _attributes_restore_point(module) for module in model.modules()
        if not type(module).__module__.startswith("torch.")
    ]
    buffers = [
        (module, name, buf, name in module._non_persistent_buffers_set)
        for module in model.modules()
        for name, buf in module._buffers.items()
    ]
    # The same tensor can be registered under several names (e.g. a
    # cached value and its original). Preserve those aliases with one copy.
    saved_buffers: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    for _, _, buf, _ in buffers:
        if buf is not None and id(buf) not in saved_buffers:
            saved_buffers[id(buf)] = (buf, buf.detach().clone())
    restore_rng = rng_restore_point(devices)
    uses_mps = any(device.type == "mps" for device in devices)
    if uses_mps:
        # Complete the snapshot copies before tracing starts. MPS queues
        # copies, so restoration also waits before releasing saved sources.
        torch.mps.synchronize()

    def restore() -> None:
        for restore_module in restore_attributes:
            restore_module()
        with torch.no_grad():
            for module, name, buf, non_persistent in buffers:
                module._buffers[name] = buf
                if non_persistent:
                    module._non_persistent_buffers_set.add(name)
                else:
                    module._non_persistent_buffers_set.discard(name)
            for buf, saved in saved_buffers.values():
                buf.copy_(saved)
        restore_rng()
        if uses_mps:
            torch.mps.synchronize()

    return restore
