# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""Temporary, deduplicated module and FX observations for pruning calibration."""

from contextlib import contextmanager, ExitStack

import torch

from depth_pruning.graph.taps import tap_nodes


@contextmanager
def _install_activation_probes(gm, callbacks):
    """Install one probe per physical site and restore the graph on every exit.

    Input probes create a differentiable clone routed only to the specified
    consumer(s) (:func:`_consumer_edge`). Output taps retain the existing
    graph and observe its tensor.
    Callbacks may register backward hooks; their caller owns those handles.

    The graph remembers an erased probe node and its target, so an FX input
    probe reads its observers from a list that is emptied on exit.
    """
    handles, inserted, rewired = [], [], []
    held = []
    taps = {}
    physical = {}
    for site, observers in callbacks.items():
        identity = (("fx", site.node_name, site.consumers) if site.node_name is not None
                    else ("module", site.module, site.kind))
        if identity not in physical:
            physical[identity] = (site, [])
        physical[identity][1].extend(observers)
    try:
        for site, observers in physical.values():
            def observe(value, observers=tuple(observers)):
                for callback in observers:
                    callback(value)

            if site.node_name is None:
                if site.kind == "input":
                    def pre_hook(_m, args, kwargs, observe=observe):
                        value = args[0] if args else kwargs.get("input")
                        if not torch.is_tensor(value):
                            return None
                        edge = _consumer_edge(value)
                        observe(edge)
                        return ((edge, *args[1:]), kwargs) if args else (
                            args, {**kwargs, "input": edge},
                        )
                    handles.append(site.module.register_forward_pre_hook(
                        pre_hook, with_kwargs=True, prepend=True,
                    ))
                else:
                    def out_hook(_m, _args, value, observe=observe):
                        observe(value[0] if isinstance(value, tuple) else value)
                    handles.append(site.module.register_forward_hook(out_hook))
            elif site.consumers:
                if gm is None:
                    raise ValueError("An FX input probe requires a traced graph")
                nodes = {node.name: node for node in gm.graph.nodes}
                source = nodes[site.node_name]
                consumers = [nodes[name] for name in site.consumers]
                if any(source not in node.all_input_nodes for node in consumers):
                    raise ValueError("Planned FX input edge no longer exists")

                held.append(list(observers))
                with gm.graph.inserting_after(source):
                    edge_node = gm.graph.call_function(_fx_input_probe(held[-1]), (source,))
                inserted.append(edge_node)
                for node in consumers:
                    rewired.append((node, node.args, node.kwargs))
                    node.replace_input_with(source, edge_node)
            else:
                if gm is None:
                    raise ValueError("An FX output probe requires a traced graph")
                taps.setdefault(site.node_name, []).append(observe)
        if gm is not None and (taps or inserted):
            gm.recompile()
            with tap_nodes(gm, taps):
                yield
        else:
            yield
    finally:
        for handle in handles:
            handle.remove()
        for node, args, kwargs in reversed(rewired):
            node.args, node.kwargs = args, kwargs
        for node in reversed(inserted):
            gm.graph.erase_node(node)
        for observers in held:
            observers.clear()
        if inserted:
            gm.recompile()


def _consumer_edge(value):
    """A consumer's own copy of *value*, differentiable wherever a gradient can exist.

    The copy of an input that carries no gradient, such as a detached one,
    becomes a leaf that requires one. The consumer's own use of the input is
    then measured, and the gradient stops at the copy as it stopped before.
    Integer inputs and passes that run without gradients are left alone.
    """
    edge = value.clone()
    if not edge.requires_grad and edge.is_floating_point() and torch.is_grad_enabled():
        edge.requires_grad_()
    return edge


def _fx_input_probe(observers):
    """The target of one FX input probe; FX codegen needs a named function."""
    def input_probe(value):
        edge = _consumer_edge(value)
        for callback in observers:
            callback(edge)
        return edge

    return input_probe


class HookSession:
    """Own module/FX probes and every gradient hook for one measurement pass.

    An input is observed on a differentiable copy that only its consumer
    reads; an output on the graph's own tensor. *graph* is the traced
    module that FX sites name; module sites need none.
    """

    def __init__(self, graph=None):
        self.graph = graph
        self.handles = []
        self._stack = ExitStack()
        self.active = False

    def __enter__(self):
        if self.active:
            raise RuntimeError("HookSession is already active")
        self.active = True
        return self

    def install(self, callbacks):
        """Attach activation probes for the lifetime of the active session."""
        if not self.active:
            raise RuntimeError("Observation requires an active HookSession")
        self._stack.enter_context(_install_activation_probes(self.graph, dict(callbacks)))

    def watch_gradient(self, tensor, callback):
        """Register a tensor hook that the session will remove even on failure."""
        if not self.active:
            raise RuntimeError("Gradient observation requires an active HookSession")
        handle = tensor.register_hook(callback)
        self.handles.append(handle)
        return handle

    def close(self):
        """Remove gradient hooks and restore the graph after observation."""
        try:
            for handle in self.handles:
                handle.remove()
        finally:
            self.handles.clear()
            self.active = False
            self._stack.close()

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
