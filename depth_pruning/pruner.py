# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""Coordinate tracing, calibration, ranking and removal on a single model."""

from __future__ import annotations

import functools
import math
import warnings
from collections.abc import Iterable
from typing import Any, Callable

import torch
from torch.nn import Module
from torch_pruning.dependency import DependencyGraph

from depth_pruning._types import resolve_type_registries
from depth_pruning.errors import InvalidWidthPlan, PruningBatchError
from depth_pruning.graph.addition.context import Provenance
from depth_pruning.graph.addition.policy import AdditionPolicy
from depth_pruning.graph.addition.state import AdditionState
from depth_pruning.graph.fx_grouping import FxGroupBuilder
from depth_pruning.graph.graph_builder import GraphBuilder
from depth_pruning.graph.tracing import create_graph_builder
from depth_pruning.custom_pruners import build_dep_graph_args
from depth_pruning.utils.example_run import example_call, example_run, train_modes_kept
from depth_pruning.utils.filters import matches_excluded_keyword, parse_excluded
from depth_pruning.pruning.calibration.runner import calibrate_width
from depth_pruning.pruning.collection import ScoredGroup, collect_pruning_groups
from depth_pruning.pruning.importance.calibrated_base import CalibratedWidthImportance
from depth_pruning.pruning.importance.defaults import default_depth_importance, default_width_importance
from depth_pruning.pruning.importance.interface import DepthImportance
from depth_pruning.pruning.importance.width_scorers.tp_adapter.wrap import (
    adapter_binding,
    make_pruning_aware_importance,
    should_wrap_handler_scorer,
    units_reduce_rows,
)
from depth_pruning.pruning.importance.width_scorers.unit_scorers import ChannelScorer, UnitScorer
from depth_pruning.pruning.roots.base import CustomRootBinding, CustomRootRejection
from depth_pruning.pruning.width.units import ChannelUnit, UnitMatch, WidthUnit, match_label

import torch_pruning as tp


def _public_call(method: Callable) -> Callable:
    """Share the graph analysis check across nested calls, including a ranking inside ``step``."""
    @functools.wraps(method)
    def call(self: DepthPruner, *args: Any, **kwargs: Any) -> Any:
        with self._addition_state.public_call():
            return method(self, *args, **kwargs)
    return call


class DepthPruner:
    """Trace a model, rank removable groups and prune them in place.

    Place the model and the inputs on the same device. Use ``pruner.model``
    for training, scoring and saving; ``pruner.model.to(device)`` moves it.
    The original model can share edited layers with the trace but keeps its
    original wiring.

    Args:
        model: Model to trace in evaluation mode. The traced model also
            starts in evaluation mode.
        example_inputs: A tensor, a list or tuple of positional arguments,
            or a dictionary of keyword arguments. Wrap one structured
            argument in a tuple, as in ``(batch,)``.
        example_kwargs: Explicit keyword arguments. When supplied, a
            dictionary in *example_inputs* is a positional argument.
        output_transform: Select a tensor from structured output, for
            example ``lambda out: out.logits``. Symbolic tracing preserves
            the full return value. Export can include this selection in
            the traced model.
        customized_pruners: Torch-Pruning handlers keyed by layer type.
        customized_act: Extra activation types to add to *act_types*.
        transform_types: Layer types eligible to start a transform group.
            Defaults to linear layers and convolutions.
        act_types: Activations to group with their layer. Defaults to PyTorch
            activations and those of Transformers if imported.
        norm_types: Normalizations to group with their layer. Defaults to
            PyTorch types. The model's RMSNorm classes are always included.
        excluded: Layers to keep. A string matches whole path components,
            so ``"head"`` covers ``model.head.fc`` but skips ``head2``.
            Use a name for a container or a module instance for a single
            layer. Include the output layer to preserve its interface.
        custom_roots: Declarations of modules to prune as a group.
        depth_importance: Scorer for whole groups. The default weight Taylor
            scorer requires a backward pass before ranking.
        width_importance: Scorer for channels when a removal narrows a
            layer. Defaults independently to weight Taylor, which also
            needs weight gradients.
        graph_builder_cls: Tracer to use. By default, try
            ``torch.fx.symbolic_trace`` and fall back to ``torch.export`` on
            failure. Pass ``DynamoGraphBuilder`` to use export directly.
        dynamic_shapes: Shape specification for ``torch.export``. For one
            positional tensor, export can vary batch size for 4D floating
            point images and both dimensions for 2D token IDs. Other inputs
            default to fixed sizes. A size of one stays fixed. Pass ``False``
            to fix all dimensions.
        residual_groups: Discover addition groups before custom and
            transform groups. Set to ``False`` to skip addition groups.
        addition_policy: Rules for interpreting sums and choosing which
            operand to keep. Defaults to ``AdditionPolicy.standard()``.

    Raises:
        TracingError: All attempted tracers failed. See ``failures`` on the
            exception for the reason each attempt failed.
    """

    def __init__(
        self,
        model: Module,
        example_inputs: Any = (),
        *,
        example_kwargs: dict[str, Any] | None = None,
        output_transform: Callable | None = None,
        customized_pruners: dict[type, Any] | None = None,
        customized_act: set[type] | None = None,
        transform_types: set[type] | None = None,
        act_types: set[type] | None = None,
        norm_types: set[type] | None = None,
        excluded: set[str | Module] | None = None,
        custom_roots: Iterable[Any] | None = None,
        depth_importance: DepthImportance | None = None,
        width_importance: tp.importance.Importance | None = None,
        graph_builder_cls: type[GraphBuilder] | None = None,
        dynamic_shapes: Any = None,
        residual_groups: bool = True,
        addition_policy=None,
    ):
        self.example_inputs = example_inputs
        self.example_kwargs = example_kwargs

        # Discover additions first so their members cannot also compete as smaller groups.
        self.residual_groups = residual_groups
        self.addition_policy = addition_policy or AdditionPolicy.standard()
        if not isinstance(self.addition_policy, AdditionPolicy):
            raise TypeError("addition_policy must be an AdditionPolicy")
        self._addition_state = AdditionState(Provenance(model))
        self.addition_diagnostics = []
        self._last_replacement_version = 0
        # Each cacheable root kind's last roots and their discovery key.
        self._discovered_roots: dict[type, tuple[Any, tuple]] = {}

        # A custom depth scorer leaves the default channel scorer untouched.
        # Channel selection can therefore still require weight gradients.
        self.depth_importance: DepthImportance = (
            depth_importance
            if depth_importance is not None
            else default_depth_importance()
        )
        self.width_importance: tp.importance.Importance = (
            width_importance
            if width_importance is not None
            else default_width_importance()
        )

        registries = resolve_type_registries(
            model,
            transform_types=transform_types,
            act_types=act_types,
            norm_types=norm_types,
            customized_act=customized_act,
        )
        self.transform_types = registries.transform_types
        self.act_types = registries.act_types
        self.norm_types = registries.norm_types

        exclusion = parse_excluded(excluded)
        self.excluded_keywords = exclusion.keywords
        self.excluded_modules = exclusion.modules

        dep_graph_args = build_dep_graph_args(
            model,
            example_inputs,
            self.act_types,
            self.norm_types,
            customized_pruners=customized_pruners,
            output_transform=output_transform,
        )

        builder_kwargs: dict[str, Any] = dict(
            model=model,
            example_inputs=example_inputs,
            dep_graph_args=dep_graph_args,
            transform_types=self.transform_types,
            act_types=self.act_types,
            norm_types=self.norm_types,
        )
        if example_kwargs is not None:
            builder_kwargs["example_kwargs"] = example_kwargs
        self._graph_builder = create_graph_builder(
            graph_builder_cls, builder_kwargs, output_transform,
            dynamic_shapes=dynamic_shapes,
        )
        self._graph_builder.build()
        self.model = self._graph_builder.model
        # Index declarations by match and by member. Other edits use single channels.
        self._width_units: dict[UnitMatch, WidthUnit] = {}
        self._unit_scorers: dict[UnitMatch, UnitScorer] = {}
        self._member_units: dict[str, tuple[UnitMatch, WidthUnit]] = {}
        self._channel_scorer = ChannelScorer()
        #: The custom-root declarations bound to this pruner, and their members.
        self.custom_root_bindings: tuple[CustomRootBinding, ...] = ()
        self.declared_members: frozenset[str] = frozenset()
        #: The declared matches that the last discovery rejected, and why.
        self.custom_root_diagnostics: list[CustomRootRejection] = []
        self._bind_custom_roots(custom_roots or ())
        self._exclude_copies_of_excluded()
        self._warn_unmatched_excluded_keywords()
        self._check_residual_groups()

        # Unit-specific row placement and RMSNorm scoring can be enabled independently.
        enable_units = units_reduce_rows(self)
        enable_handlers = should_wrap_handler_scorer(self)
        if enable_units or enable_handlers:
            self.width_importance = make_pruning_aware_importance(
                self.width_importance,
                self,
                enable_units=enable_units,
                enable_handlers=enable_handlers,
            )
        self.depth_importance.bind_pruner(self)

    # Width units

    def width_unit(self, match: UnitMatch) -> WidthUnit | None:
        """Return the width unit for *match*, or ``None`` if undeclared."""
        return self._width_units.get(match)

    def member_unit(self, name: str) -> tuple[UnitMatch, WidthUnit] | None:
        """Return the declared match and width unit for *name*, or ``None`` if undeclared."""
        return self._member_units.get(name)

    def unit_scorer(self, match: UnitMatch | None) -> UnitScorer:
        """Return the scorer for *match*, using the channel scorer for ``None``."""
        if match is None:
            return self._channel_scorer
        scorer = self._unit_scorers.get(match)
        if scorer is None:
            raise InvalidWidthPlan(f"No declared width unit for {match.parent or 'the model'}")
        return scorer

    def unit_scorers(self) -> dict[UnitMatch, UnitScorer]:
        """Return a copy of the mapping from declared matches to unit scorers."""
        return dict(self._unit_scorers)

    def member_scorer(self, module: Module) -> tuple[UnitMatch, UnitScorer] | None:
        """Return the declared match and scorer for *module*, or ``None`` if undeclared."""
        name = self.module_to_name.get(module)
        entry = self._member_units.get(name) if name is not None else None
        return None if entry is None else (entry[0], self._unit_scorers[entry[0]])

    def _declare(self, match: UnitMatch, unit: WidthUnit, scorer: UnitScorer) -> None:
        """Keep *match*'s width unit and unit scorer, and the unit of each member."""
        self._width_units[match] = unit
        self._unit_scorers[match] = scorer
        for name in match.members:
            self._member_units[name] = (match, unit)

    def _bind_custom_roots(self, declarations: Iterable[Any]) -> None:
        """Bind each custom-root declaration and keep the unit and scorer of each of its matches.

        A declaration is any object with a ``bind(pruner)`` method that
        returns a :class:`depth_pruning.pruning.roots.base.CustomRootBinding`.
        A match's scorer is the one its declaration names, else its unit's
        ``default_scorer``, else the channel scorer for a :class:`ChannelUnit`.
        Raises ``ValueError`` for two declarations with one name, a module
        that two declarations name and a unit without a scorer; warns for a
        declaration that matches nothing.
        """
        bindings: list[CustomRootBinding] = []
        owners: dict[str, str] = {}
        for declaration in declarations:
            bind = getattr(declaration, "bind", None)
            if not callable(bind):
                raise TypeError(f"A custom root needs a bind(pruner) method: {declaration!r}")
            binding = bind(self)
            if not isinstance(binding, CustomRootBinding):
                raise TypeError(f"{type(declaration).__name__}.bind() must return a CustomRootBinding")
            if any(earlier.name == binding.name for earlier in bindings):
                raise ValueError(f"Two custom roots are named {binding.name!r}")
            if not binding.units:
                warnings.warn(f"Custom root {binding.name!r} matches no module.", stacklevel=3)
            for match, unit, scorer in binding.units:
                for name in match.members:
                    if name in owners:
                        raise ValueError(f"{name} is declared by {owners[name]} and by the custom root "
                                         f"{binding.name!r}; a module belongs to one declaration")
                    owners[name] = f"the custom root {binding.name!r}"
                if scorer is None:
                    scorer = unit.default_scorer
                if scorer is None and isinstance(unit, ChannelUnit):
                    scorer = self._channel_scorer
                if scorer is None:
                    raise ValueError(f"{match_label(match)}: the {unit.name} unit names no default scorer; "
                                     "pass unit_scorer=")
                self._declare(match, unit, scorer)
            bindings.append(binding)
        self.custom_root_bindings = tuple(bindings)
        self.declared_members = frozenset(name for binding in bindings for name in binding.members)

    def _check_residual_groups(self) -> None:
        """Reject a depth scorer that cannot rank the requested addition groups."""
        if not self.residual_groups:
            return
        if not getattr(self.depth_importance, "supports_addition_groups", False):
            raise ValueError(
                f"{type(self.depth_importance).__name__} cannot score addition "
                "groups; pass residual_groups=False, or use "
                "a scorer declaring supports_addition_groups=True."
            )

    def _exclude_copies_of_excluded(self) -> None:
        """Exclude each per-call copy made by tracing whose source is excluded.

        Tracing gives every extra call of a stateless module its own copy
        (:func:`depth_pruning.graph.graph_builder.unshare_stateless_calls`).
        A copy under a new name would otherwise escape an exclusion of its
        source by instance or by keyword.
        """
        provenance = self._addition_state.provenance
        for path, source in self._graph_builder.call_copies.items():
            if provenance.excluded(source, self.excluded_keywords, self.excluded_modules):
                module = self.model.get_submodule(path)
                self.excluded_modules.add(module)
                provenance.modules[path] = module

    def _warn_unmatched_excluded_keywords(self) -> None:
        """Warn about exclusions that match neither an original nor a traced module."""
        names = list(set(self.name_to_module) | set(self._addition_state.provenance.modules))
        for keyword in sorted(self.excluded_keywords):
            if not any(matches_excluded_keyword(name, keyword) for name in names):
                warnings.warn(
                    f"Excluded keyword {keyword!r} matches no module name; keywords "
                    "match whole dot-separated name segments (e.g. 'lm_head', 'model.22').",
                    stacklevel=3,
                )

    # Graph state

    @property
    def dep_graph(self) -> DependencyGraph | None:
        """Torch-Pruning's dependency graph of :attr:`model`, built on first use after each edit."""
        return self._graph_builder.dep_graph

    @property
    def graph_version(self) -> int:
        """Revision of the traced graph, restored on rollback."""
        return self._graph_builder.version

    @property
    def graph_rollbacks(self) -> int:
        """Number of graph edits rolled back, including temporary trials.

        A rollback restores the version but replaces the graph object.
        Groups use this counter to detect when to look up their roots again.
        """
        return self._graph_builder.rollbacks

    @property
    def state_key(self) -> tuple:
        """Cache key for the graph, depth calibration and channel selection.

        A rolled-back trial restores the key. Changes to weights or gradients
        outside the pruner do not change it. After such changes, call
        :meth:`invalidate_selections` before ranking again.
        """
        return (self.graph_version, getattr(self.depth_importance, "calibration_revision", 0),
                self._addition_state.selection_revision)

    @property
    def customized_pruners(self) -> dict[Any, Any]:
        """Customized Torch-Pruning pruners, available before the dependency graph is built."""
        return self._graph_builder.customized_pruners

    @property
    def _fx_graph(self) -> torch.fx.GraphModule | None:
        return self._graph_builder.fx_graph

    @property
    def group_builder(self) -> FxGroupBuilder | None:
        """The analysis of the traced graph that finds transform groups and the operations they own."""
        return self._graph_builder.group_builder

    @property
    def module_to_name(self) -> dict[Module, str]:
        """The name of each module of :attr:`model`."""
        return self._graph_builder.module_to_name

    @property
    def name_to_module(self) -> dict[str, Module]:
        """Each module of :attr:`model` by its name."""
        return self._graph_builder.name_to_module

    @property
    def model_modules(self) -> set[Module]:
        """Every module of :attr:`model`, as a set."""
        return self._graph_builder.model_modules

    def _validate_edited_forward(self):
        """Run the edited graph on the example, and leave no trace of the run."""
        self._graph_builder.refresh_code()
        self._fx_graph.graph.lint()
        call = self._graph_builder.moved(example_call(self.example_inputs, self.example_kwargs))
        with example_run(self.model, call) as (args, kwargs), torch.no_grad():
            self.model(*args, **kwargs)

    def _build(self) -> None:
        """Refresh module introspection caches and invalidate the dependency graph."""
        self._graph_builder.build()
        self._addition_state.invalidate_width_plans()

    def _refresh_bound_scorers(self) -> None:
        """Rebind the scorers that hold this pruner's module identities."""
        if adapter_binding(self.width_importance) is not None:
            self.width_importance = make_pruning_aware_importance(self.width_importance, self)
        if getattr(self.depth_importance, "pruner", None) is self:
            self.depth_importance.bind_pruner(self)

    def replace_module_by_name(self, module_name: str, new_module: Module) -> None:
        """Replace a submodule and invalidate saved decisions and calibration for the previous graph."""
        old = self.model.get_submodule(module_name)
        if old is new_module:
            return
        parent_name, _, child = module_name.rpartition(".")
        setattr(self.model.get_submodule(parent_name), child, new_module)
        self._addition_state.provenance.replace(module_name, new_module)
        live_modules = set(self.model.modules())
        for suffix, previous in old.named_modules():
            try:
                current = new_module.get_submodule(suffix)
            except AttributeError:
                current = None
            if previous in self.excluded_modules:
                if previous not in live_modules:
                    self.excluded_modules.discard(previous)
                if current is not None:
                    self.excluded_modules.add(current)
        modes = [(m, m.training) for m in self.model.modules()]
        self._build()
        for m, mode in modes:
            m.training = mode
        self._graph_builder.group_builder = self._graph_builder._make_group_builder(self._fx_graph)
        self._last_replacement_version = self.graph_version
        self._addition_state.bypassed_nodes.clear()
        self._refresh_bound_scorers()

    def _delete_modules(
        self,
        module_names: list[str],
        *,
        extra_scope_fqns: set[str] | None = None,
    ) -> None:
        """Rewire the graph around *module_names*, delete them, and update pruner state."""
        bypassed = self._graph_builder.fx_rewire_and_delete(
            module_names, extra_scope_fqns=extra_scope_fqns,
        )
        if bypassed:
            self._addition_state.bypassed_nodes.update(bypassed)
        self.model = self._graph_builder.model
        self._addition_state.invalidate_width_plans()

    # Calibration and pruning

    @_public_call
    def calibrate(self, forward_fn: Callable, **kwargs) -> None:
        """Run the depth scorer's calibration on the current graph.

        ``forward_fn(model)`` must replay the same batches on each call.
        Activation Taylor needs the task loss and a backward pass. Enable
        gradients on floating-point inputs or the embedding layer inside the
        callback, because calibration freezes the weights first. Angular
        distance only needs forward passes.

        A shared activation scorer may run the callback twice to choose
        channels before scoring groups. The default weight scorer does
        nothing here and needs a separate backward pass.
        """
        if getattr(self.depth_importance, "pruner", self) is not self:
            self.depth_importance.bind_pruner(self)
        self.depth_importance.calibrate(self.model, forward_fn, **kwargs)

    @_public_call
    def calibrate_width(self, forward_fn: Callable) -> None:
        """Calibrate the width scorer separately and discard prior channel selections.

        Use this when the depth scorer leaves channel calibration to you.
        For activation Taylor, ``forward_fn(model)`` must run the forward and
        backward passes as in :meth:`calibrate`. If the depth scorer also
        needs independent calibration, call this method first.

        Returns immediately for scorers that need no width calibration.
        Raises ``RuntimeError`` if the depth scorer fills the same width
        scorer during :meth:`calibrate`.
        """
        width = self.width_importance
        if not isinstance(width, CalibratedWidthImportance):
            return
        if width.filled_by(self.depth_importance):
            raise RuntimeError(
                f"{type(self.depth_importance).__name__} fills the width scorer in its own calibration, at the "
                "channels its depth scores are taken at; call pruner.calibrate(forward_fn)")
        calibrate_width(self, width, forward_fn)

    @property
    def width_calibrated(self) -> bool:
        """Whether width calibration is current or unnecessary.

        This flag does not check weight gradients. An edit invalidates
        measurements from the previous graph.
        """
        width = self.width_importance
        return not isinstance(width, CalibratedWidthImportance) or width.calibrated_for(self)

    def set_importance(
        self,
        depth_importance: DepthImportance | None = None,
        width_importance: tp.importance.Importance | None = None,
    ) -> None:
        """Swap the depth scorer, the width scorer, or both.

        The channel selections ranked so far are dropped, as by
        :meth:`invalidate_selections`. A new width scorer gets the same
        declared-unit and RMSNorm handling as a constructor argument, and a
        new depth scorer is bound to this pruner.
        """
        self.invalidate_selections()
        if width_importance is not None:
            self.width_importance = make_pruning_aware_importance(width_importance, self)
        if depth_importance is not None:
            self.depth_importance = depth_importance
            depth_importance.bind_pruner(self)

    def measure(self, fn: Callable[[Module], Any]) -> Any:
        """Return ``fn(model)`` in evaluation mode with gradients disabled.

        Use this for a baseline under the same conditions as a group trial.
        The pruner restores each module's training mode. The callback must
        preserve weights, devices and dtypes.
        """
        model = self.model
        with train_modes_kept(model), torch.no_grad():
            model.eval()
            return fn(model)

    def invalidate_selections(self) -> None:
        """Forget the channels that the last ranking chose.

        Call this when what a scorer reads changes outside :meth:`calibrate`,
        for example after accumulating new weight gradients. A ranked decision
        that selected channels then raises
        :class:`depth_pruning.errors.StalePruningDecision` when pruned, and
        the next ranking selects channels again.
        """
        self._addition_state.invalidate_width_plans(new_selection=True)

    @_public_call
    def get_pruning_groups(
        self,
        *,
        depth_importance: DepthImportance | None = None,
    ) -> list[ScoredGroup]:
        """Return groups in ascending order of importance.

        Each ``ScoredGroup`` pairs a score with a group. Unsupported edits
        rank last with infinite importance and a ``group.unsupported_reason``.
        Pass *depth_importance* to override the scorer for this ranking only.

        Raises:
            MissingMeasurements: A scorer needs gradients or calibration
                before the groups can be ranked.
        """
        scorer = depth_importance if depth_importance is not None else self.depth_importance
        if isinstance(scorer, DepthImportance) and (
                scorer is not self.depth_importance or getattr(scorer, "pruner", self) is not self):
            scorer.bind_pruner(self)
        return collect_pruning_groups(self, depth_importance=scorer)

    @_public_call
    def step(
        self,
        n: int = 1,
        *,
        groups: list[ScoredGroup] | None = None,
        depth_importance: DepthImportance | None = None,
    ) -> None:
        """Remove up to *n* groups in ranking order or in the supplied order.

        By default, rank the current graph and remove the first group.
        Pass *groups* from :meth:`get_pruning_groups` to reuse saved channel
        choices. With a supplied ranking, *depth_importance* is ignored.
        A nonpositive *n* or an empty selection leaves the model unchanged.

        The pruner checks the whole selection before editing. Save any
        labels you need before their modules disappear.

        Raises:
            ValueError: Measurements are missing, or the selection includes
                a nonfinite score, a duplicate root or another pruner's group.
            PruningBatchError: A later removal failed. Earlier removals remain
                in effect and are listed in ``committed_roots``.
        """
        if n <= 0:
            return
        if groups is None:
            groups = self.get_pruning_groups(depth_importance=depth_importance)
        selected = groups[:n]
        if not selected:
            return

        for importance, group in selected:
            if not math.isfinite(importance):
                reason = group.unsupported_reason or "missing or nonfinite importance"
                raise ValueError(f"Cannot prune an unscored group {group.label}: {reason}")

        for _, group in selected:
            if group.pruner is not self or getattr(group.root_spec, "pruner", self) is not self:
                raise ValueError("Selected pruning group belongs to another pruner")

        if len(selected) == 1:
            selected[0].group.prune()
            return

        seen_roots = set()
        for _, group in selected:
            key = group._decision.root if group._decision is not None else group.root_key
            if key in seen_roots:
                raise ValueError(f"Duplicate pruning root: {key[1]}")
            seen_roots.add(key)

        # Prepare every edit on the same graph and capture names before rewiring.
        prepared = [item.group._prepare() for item in selected]
        labels = [group.label for group in prepared]
        prepared[0]._commit()

        # prune() revalidates the saved decision against the graph left by the preceding edit.
        for index in range(1, len(prepared)):
            try:
                prepared[index].prune()
            except Exception as exc:
                raise PruningBatchError(labels[index], labels[:index], exc) from exc
