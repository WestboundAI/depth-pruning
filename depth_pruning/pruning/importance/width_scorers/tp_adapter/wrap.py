# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""Wrap Torch-Pruning scorers so declared units place their rows and RMSNorm weights are scored.

:func:`make_pruning_aware_importance` rebinds a shallow copy of any
``Group*Importance`` scorer to a cached subclass of its own class. The
subclass routes a dependency group through the custom reduce of
:mod:`.reduce` only when the group needs it, and delegates to the base
class otherwise. Custom reduce always sums: depth pruning ranks total
cascade mass, and wrapped scorers are coerced to sum when bound.

Row placement is enabled only when a declared unit's scorer reduces rows
(:func:`units_reduce_rows`), as a head scorer does for grouped-query
attention. RMSNorm handler scoring is independent of it.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable

import torch
from torch_pruning.pruner import importance as tp_importance

from depth_pruning._types import discover_rmsnorm_types
from depth_pruning.custom_pruners import RMSNormPruner
from depth_pruning.graph.dependency import summing_scorer
from depth_pruning.pruning.importance.width_scorers.tp_adapter.reduce import (
    _build_cascade_plan,
    _infer_axis_size,
    _is_rmsnorm_handler,
    _merge_rmsnorm,
    _needs_custom_path,
    _reduce_base_rows,
    _unit_entry,
)

if TYPE_CHECKING:
    from torch.nn import Module

    from depth_pruning.pruner import DepthPruner
    from depth_pruning.pruning.importance.width_scorers.tp_adapter.reduce import _CascadePlan


def needs_handler_wrap(pruner: "DepthPruner") -> bool:
    """Return whether RMSNorm weights need a custom scoring handler."""
    return bool(discover_rmsnorm_types(pruner.model))


def units_reduce_rows(pruner: "DepthPruner") -> bool:
    """True when a declared unit's scorer places some of its members' cascade rows itself."""
    return any(scorer.reduces_rows(pruner, match) for match, scorer in pruner.unit_scorers().items())


def should_wrap_handler_scorer(pruner: "DepthPruner") -> bool:
    """True when custom handlers (e.g. HF RMSNorm) need a scoring branch."""
    return needs_handler_wrap(pruner)


@dataclass(frozen=True)
class HandlerRegistry:
    """Channel pruning handlers recognized when scoring a dependency group."""
    rmsnorm_out: Callable | None = None


def build_handler_registry(pruner: "DepthPruner") -> HandlerRegistry:
    """Prefer a registered RMSNorm handler and fall back to the built-in handler."""
    rmsnorm_types = discover_rmsnorm_types(pruner.model)
    if not rmsnorm_types:
        return HandlerRegistry()
    custom = pruner.customized_pruners
    for t in rmsnorm_types:
        p = custom.get(t)
        if p is not None and hasattr(p, "prune_out_channels"):
            return HandlerRegistry(rmsnorm_out=p.prune_out_channels)
    return HandlerRegistry(rmsnorm_out=RMSNormPruner.prune_out_channels)


@dataclass(frozen=True)
class AdapterBinding:
    """What a pruning-aware scorer knows about the pruner it is bound to.

    It is the one attribute the adapter puts on a scorer. Rebinding
    replaces it instead of changing it, so a shallow copy made earlier
    keeps its own binding.
    """

    #: The pruner whose declared unit scorers place their members' rows, or
    #: ``None`` when none does. The scorer asks it at every call, so it sees
    #: width edits without rebinding.
    units: DepthPruner | None = None
    handlers: HandlerRegistry = field(default_factory=HandlerRegistry)
    #: Whether handled RMSNorm weights are scored by the adapter.
    rmsnorm: bool = True


def adapter_binding(scorer: Any) -> AdapterBinding | None:
    """The binding of a pruning-aware *scorer*, or ``None`` for any other scorer."""
    binding = getattr(scorer, "_adapter_binding", None)
    return binding if isinstance(binding, AdapterBinding) else None


_PRUNING_AWARE_CLS_CACHE: dict[type, type] = {}


def _make_pruning_aware_subclass(base_cls: type) -> type:
    cached = _PRUNING_AWARE_CLS_CACHE.get(base_cls)
    if cached is not None:
        return cached

    def __init__(
        self,
        *args: Any,
        units: DepthPruner | None = None,
        handlers: HandlerRegistry | None = None,
        handlers_enabled: bool = True,
        **kwargs: Any,
    ):
        base_cls.__init__(self, *args, **kwargs)
        self._adapter_binding = AdapterBinding(units, handlers or HandlerRegistry(), rmsnorm=handlers_enabled)
        # The cascade plan and group of the call in progress, for _reduce.
        self._active: tuple[_CascadePlan, Any] | None = None

    def _reduce(self, group_imp: list, group_idxs: list):
        if self._active is None:
            return base_cls._reduce(self, group_imp, group_idxs)
        plan, group = self._active
        return _reduce_base_rows(group_imp, group_idxs, plan, group, self._adapter_binding.units)

    @torch.no_grad()
    def __call__(self, group):
        binding = self._adapter_binding
        if not _needs_custom_path(group, binding):
            return base_cls.__call__(self, group)

        plan = _build_cascade_plan(self, group, binding)
        if not plan.base_rows and not plan.rmsnorm:
            return None

        self._active = (plan, group)
        saved_norm = self.normalizer
        self.normalizer = None
        try:
            reduced = base_cls.__call__(self, group)
        finally:
            self._active = None
            self.normalizer = saved_norm

        if reduced is None and not plan.rmsnorm:
            return None

        if reduced is None:
            reduced = torch.zeros(_infer_axis_size(group, binding.units), dtype=torch.float32)

        if plan.rmsnorm:
            reduced = _merge_rmsnorm(reduced, plan.rmsnorm)

        return self._normalize(reduced, self.normalizer)

    cls = type(
        f"PruningAware{base_cls.__name__}",
        (base_cls,),
        {
            "__init__": __init__,
            "__call__": __call__,
            "_reduce": _reduce,
        },
    )
    _PRUNING_AWARE_CLS_CACHE[base_cls] = cls
    return cls


PruningAwareGroupMagnitudeImportance = _make_pruning_aware_subclass(
    tp_importance.GroupMagnitudeImportance
)


PruningAwareGroupTaylorImportance = _make_pruning_aware_subclass(
    tp_importance.GroupTaylorImportance
)


def base_scorer_class(scorer: tp_importance.Importance) -> type:
    """The Torch-Pruning class a pruning-aware *scorer* wraps, else its own class."""
    cls = type(scorer)
    return next((base for base, wrapper in _PRUNING_AWARE_CLS_CACHE.items() if wrapper is cls), cls)


def scores_rows_itself(scorer: tp_importance.Importance, layer: "Module",
                       pruner_of_module: Callable[["Module"], Any]) -> bool:
    """Whether a pruning-aware *scorer* scores *layer*'s rows instead of its base class.

    The wrapper lets the scorer of a declared unit that reduces rows place
    its members' rows, and scores handled RMSNorm weights. Its base class
    scores every other row unchanged.
    """
    binding = adapter_binding(scorer)
    if binding is None:
        return False
    if _unit_entry(binding.units, layer) is not None:
        return True
    return binding.rmsnorm and _is_rmsnorm_handler(
        getattr(pruner_of_module(layer), "prune_out_channels", None), binding.handlers)


def make_pruning_aware_importance(
    base_scorer: tp_importance.Importance,
    pruner: "DepthPruner",
    *,
    enable_units: bool | None = None,
    enable_handlers: bool | None = None,
) -> tp_importance.Importance:
    """Extend a Torch-Pruning scorer to the pruner's declared width units and to RMSNorm.

    ``enable_units`` lets the scorers of the pruner's declared units place
    their members' rows, as a head scorer places grouped key/value rows on
    the query channels; by default whenever one reduces rows
    (:func:`units_reduce_rows`). When it is false, every row follows
    Torch-Pruning's lineage. When ``enable_handlers`` is false, RMSNorm rows
    use the stock TP path.
    """
    if enable_units is None:
        enable_units = units_reduce_rows(pruner)
    if enable_handlers is None:
        enable_handlers = should_wrap_handler_scorer(pruner)
    if not enable_units and not enable_handlers and adapter_binding(base_scorer) is None:
        return base_scorer

    base_scorer = summing_scorer(base_scorer, keep_normalizer=True)
    binding = AdapterBinding(
        units=pruner if enable_units else None,
        handlers=build_handler_registry(pruner) if enable_handlers else HandlerRegistry(),
        rmsnorm=enable_handlers,
    )

    if adapter_binding(base_scorer) is not None:
        if hasattr(base_scorer, "group_reduction"):
            base_scorer.group_reduction = "sum"  # type: ignore[attr-defined]
        base_scorer._adapter_binding = binding  # type: ignore[attr-defined]
        return base_scorer

    target_cls = _make_pruning_aware_subclass(type(base_scorer))
    new = copy.copy(base_scorer)
    try:
        new.__class__ = target_cls  # type: ignore[assignment]
    except TypeError:
        return base_scorer
    new._adapter_binding = binding  # type: ignore[attr-defined]
    new._active = None  # type: ignore[attr-defined]
    return new
