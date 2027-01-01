# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""Roll a pruning edit back, object identities included.

:func:`pruning_transaction` snapshots what one edit can touch: the traced
graph, every module's attribute dicts, the parameters the edit narrows and
all buffers, the pruner's and the builder's attributes with the containers
they hold, and the RNG state. If the edit raises, even on an interrupt,
everything is restored in place, so hook handles and the bookkeeping that
scorers reference stay valid. A trial asks for the same restore after an
edit that succeeded.

The restored graph is a copy: its nodes are new objects, and the width
plans, the storage analysis and the dependency graph are dropped. The
builder counts each rollback, so a group or decision from before it is
resolved again on the live graph, like one from before an edit. The plans
of a calibration still read the dropped dependency graph, so its channel
routing is restored too.
"""
from __future__ import annotations

import copy
from contextlib import contextmanager
from typing import TYPE_CHECKING

import torch

from depth_pruning.graph.dependency import routing_restore_point
from depth_pruning.utils.example_run import rng_restore_point, state_devices

if TYPE_CHECKING:
    from depth_pruning.pruner import DepthPruner


def _refill(container, saved) -> None:
    """Give *container* the contents of its copy *saved*, keeping its identity."""
    if isinstance(container, list):
        container[:] = saved
    else:
        container.clear()
        container.update(saved)


@contextmanager
def pruning_transaction(pruner: DepthPruner, affected_modules, *, keep: bool = True):
    """Restore object identities as well as contents if a combined edit fails.

    With ``keep=False`` the edit is restored when the block ends normally
    as well: the block made a trial edit and measured the edited model.
    """
    builder = pruner._graph_builder
    gm = pruner._fx_graph
    graph = copy.deepcopy(gm.graph)
    modules = list(dict.fromkeys(list(gm.modules()) + list(pruner.model.modules())))
    # Each module keeps its own parameter, submodule and hook dicts, so
    # hook handles and other references to them stay valid.
    states = [(m, dict(m.__dict__), {k: v.copy() for k, v in m.__dict__.items()
                                      if isinstance(v, (dict, list, set))}) for m in modules]
    # Module dictionaries retain all parameter identities, including deleted
    # branches. Snapshot width-edited parameters and all buffers, including
    # state that a dependency trace or a failed edit may update elsewhere.
    affected = []
    for name in set(affected_modules):
        if name in pruner.name_to_module:
            affected.extend(pruner.name_to_module[name].parameters(recurse=False))
        else:
            affected.append(gm.get_parameter(name))
    tensors = list(dict.fromkeys(affected + [b for m in modules for b in m.buffers(recurse=False)]))
    snapshots = [(t, t.detach(), t.detach().clone(), t.grad if isinstance(t, torch.nn.Parameter) else None)
                 for t in tensors]
    builder_state = builder.__dict__.copy()
    pruner_state = pruner.__dict__.copy()
    addition = pruner._addition_state
    addition_state = addition.__dict__.copy()
    # Scorers can hold references to the pruner's bookkeeping containers.
    # Restore them in place if splice cleanup changes their contents.
    containers = {id(value): (value, value.copy())
                  for value in (*builder_state.values(), *pruner_state.values(), *addition_state.values())
                  if isinstance(value, (dict, list, set))}
    restore_routing = routing_restore_point(builder._dep_graph)
    restore_rng = rng_restore_point(state_devices(gm, (pruner.example_inputs, pruner.example_kwargs)))

    def restore() -> None:
        for module, attributes, contents in states:
            module.__dict__.clear()
            module.__dict__.update(attributes)
            for key, saved in contents.items():
                _refill(attributes[key], saved)
        with torch.no_grad():
            for tensor, storage, data, grad in snapshots:
                tensor.data = storage
                tensor.copy_(data)
                if isinstance(tensor, torch.nn.Parameter):
                    tensor.grad = grad
        gm.graph = graph
        gm.recompile()
        builder.__dict__.clear()
        builder.__dict__.update(builder_state)
        builder.rollbacks += 1
        pruner.__dict__.clear()
        pruner.__dict__.update(pruner_state)
        addition.__dict__.clear()
        addition.__dict__.update(addition_state)
        for container, saved in containers.values():
            _refill(container, saved)
        restore_routing()
        # Rolled-back tensor versions can differ; no cached selection is valid.
        addition.invalidate_width_plans()
        builder._dep_graph = None
        builder.group_builder = builder._make_group_builder(gm)

    try:
        yield
    except BaseException:  # an interrupt must not leave a half-edited model
        restore()
        raise
    else:
        if not keep:
            restore()
    finally:
        restore_rng()
