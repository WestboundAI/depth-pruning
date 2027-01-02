"""Counting the expensive calls that a public call makes, for the tests that bound them.

:class:`CallCounter` counts calls, by code object, to the operations whose
repetition dominated profiles (:data:`COUNTED`):

- dependency-graph builds, group lookups and channel scoring in
  Torch-Pruning;
- dependency-helper construction;
- RMSNorm discovery and the discovery of each root kind;
- the external-edit guards;
- the steps of a ``torch.export`` trace;
- recompiles of a graph that holds weights.

What ``torch.export`` calls inside those steps is left out, and so are the
small graphs without weights, which are the steps of a ``with`` block: how
many there are depends on the versions of PyTorch and Transformers.

:func:`assert_exact_counts` compares the counts of a test's public calls
with its bounds. ``tests/test_perf_counts.py`` bounds the built-in scorers;
a scorer that is one module keeps its own case in its own test file.
"""
from __future__ import annotations

import sys
from collections import Counter

import torch
import torch.export
import torch_pruning as tp

import depth_pruning as dp
from depth_pruning.graph import dependency
from depth_pruning.graph.addition import context, discovery
from depth_pruning.pruning.roots.transform import TransformRootSpec
from depth_pruning.pruning.width import alignment

try:
    from depth_pruning.custom.root import CustomRootSpec
except ImportError:  # the custom package is optional; the fixtures that declare roots skip without it
    CustomRootSpec = None

COUNTED = {
    "build_dependency": tp.dependency.DependencyGraph.build_dependency,
    "get_pruning_group": tp.dependency.DependencyGraph.get_pruning_group,
    "channel_scores": dependency.channel_scores,
    "DepGraphHelper": dp.DepGraphHelper.__init__,
    "discover_rmsnorm_types": dp.discover_rmsnorm_types,
    "discover_in_context": discovery.discover_in_context,
    "discover_transforms": TransformRootSpec.discover,
    **({"discover_custom": CustomRootSpec.discover} if CustomRootSpec is not None else {}),
    "analysis_signature": context.analysis_signature,
    "width_model_signature": alignment.width_model_signature,
    "export": torch.export.export,
    "unflatten": torch.export.unflatten,
    "exported_module": torch.export.ExportedProgram.module,
    "recompile": torch.fx.GraphModule.recompile,
}
"""The counted operations, by the name a bound gives them."""


def _inside_export(frame) -> bool:
    """Whether *frame*, the caller of a counted operation, runs for ``torch.export`` and not for the library."""
    while frame is not None:
        module = frame.f_globals.get("__name__", "")
        if module.startswith("depth_pruning"):
            return False
        if module.startswith(("torch.export", "torch._export")):
            return True
        frame = frame.f_back
    return False


def _without_weights(frame) -> bool:
    """Whether *frame* compiles a graph module that holds no weights."""
    return frame.f_code is torch.fx.GraphModule.recompile.__code__ and not any(
        True for _ in frame.f_locals["self"].parameters())


class CallCounter:
    """Count calls to :data:`COUNTED` made on this thread inside the ``with`` block."""

    def __init__(self):
        self.names = {fn.__code__: name for name, fn in COUNTED.items()}
        self.counts: Counter[str] = Counter()

    def _profile(self, frame, event, arg):
        if event == "call":
            name = self.names.get(frame.f_code)
            if name is not None and not _inside_export(frame.f_back) and not _without_weights(frame):
                self.counts[name] += 1

    def __enter__(self):
        self.previous = sys.getprofile()
        sys.setprofile(self._profile)
        return self

    def __exit__(self, *exc):
        sys.setprofile(self.previous)


def assert_exact_counts(counts: dict[str, dict[str, int]], bounds: dict[str, dict[str, int]], where: str) -> None:
    """Fail unless each public call made exactly the counted calls of its bound.

    *counts* and *bounds* map a public call, such as ``"rank"``, to its
    calls by their :data:`COUNTED` name. A count above its bound is a
    regression. A count below it fails until the bound is lowered, so the
    bounds only tighten; *where* names the bounds in that message.
    """
    above = {call: {fn: (n, bounds[call].get(fn, 0)) for fn, n in counts[call].items()
                    if n > bounds[call].get(fn, 0)} for call in counts}
    assert not any(above.values()), f"more calls than the bound (count, bound): {above}"
    assert counts == bounds, f"fewer calls than the bounds; lower {where} to {counts}"
