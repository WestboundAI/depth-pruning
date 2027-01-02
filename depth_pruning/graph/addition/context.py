# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""Shared structural analysis within one validated analysis generation."""
from __future__ import annotations

from collections.abc import Iterable
import copy
from dataclasses import replace
import hashlib
import heapq
import operator
from torch.fx import Graph, Node
from torch.utils._pytree import tree_leaves
import torch
import sympy as sp

from depth_pruning._types import TORCH_NORM_LAYERS, is_forward_conv, is_linear, is_torch_norm
from depth_pruning.graph.chain_walk import innermost_stack_fqn
from depth_pruning.graph.ops import (
    ADDITION_NAMES, CHANNEL_PRESERVING_NAMES, data_inputs, is_shape_query, reads_device, target_name, tells_place,
)
from depth_pruning.utils.example_run import example_call, home
from depth_pruning.utils.filters import matches_excluded_keyword
from .adapters import builtin_operation, held_tensors, infer_contract, infer_from_options, operation_effects
from .spec import ChannelAlignment, TensorContract, promote_dtypes


class Provenance:
    """Retain original ownership, including modules erased by tracing."""
    def __init__(self, model):
        self.modules = dict(model.named_modules(remove_duplicate=False))
        self.resources = dict(model.named_parameters(remove_duplicate=False))
        self.resources.update(dict(model.named_buffers(remove_duplicate=False)))

    def replace(self, name, module):
        """Refresh just the replaced subtree, preserving owners erased by tracing elsewhere."""
        prefix = name + "."
        for inventory, entries in (
            (self.modules, module.named_modules(remove_duplicate=False)),
            (self.resources, (*module.named_parameters(remove_duplicate=False),
                              *module.named_buffers(remove_duplicate=False))),
        ):
            for key in tuple(inventory):
                if key == name or key.startswith(prefix):
                    del inventory[key]
            for suffix, value in entries:
                inventory[prefix + suffix if suffix else name] = value

    def excluded_paths(self, modules):
        """Every path of *modules*, including owners erased by tracing."""
        return tuple(path for path, module in self.modules.items() if module in modules)

    def excluded(self, name, keywords, modules):
        """Check exclusions against paths that may have disappeared during tracing."""
        return name_excluded(name, keywords, self.excluded_paths(modules))


def name_excluded(name, keywords, paths):
    """Whether *name* matches an excluded keyword or lies under one of *paths*."""
    if any(matches_excluded_keyword(name, key) for key in keywords):
        return True
    return any(not path or name == path or name.startswith(path + '.') for path in paths)


def _prefixes(fqn: str) -> list[str]:
    parts = fqn.split(".")
    return [".".join(parts[: i + 1]) for i in range(len(parts))]


def _analysis_value(value):
    """Snapshot configuration/contract metadata without reading tensor contents."""
    if isinstance(value, torch.Tensor):
        return (type(value), tuple(map(str, value.shape)), value.dtype, value.device)
    if isinstance(value, Node):
        return id(value)
    if isinstance(value, dict):
        return tuple((k, _analysis_value(v)) for k, v in value.items())
    if isinstance(value, (tuple, list)):
        return tuple(_analysis_value(v) for v in value)
    if isinstance(value, (set, frozenset)):
        return frozenset(_analysis_value(v) for v in value)
    return repr(value)


def analysis_signature(model, policy, *, version=0, classifier=None,
                       example_inputs=None, example_kwargs=None, provenance=None, excluded_keywords=(),
                       excluded_modules=(), norm_types=()):
    """Linear structural snapshot for detecting edits outside the pruner API.

    Tensor values and training updates do not affect these proofs. Shapes,
    types, identities/sharing, configuration, FX arguments and relevant metadata
    do. Keep this separate from the transitive hashes used by export fallback.
    """
    nodes = []
    for node in model.graph.nodes:
        resource = None
        if node.op == 'get_attr':
            resource = model
            for part in str(node.target).split('.'):
                resource = getattr(resource, part, None)
            resource = (id(resource), _analysis_value(resource))
        nodes.append((id(node), node.name, node.op, node.target,
                      _analysis_value(node.args), _analysis_value(node.kwargs), resource,
                      _analysis_value({k: node.meta.get(k) for k in
                          ('val', 'nn_module_stack', '_addition_export_contract')})))
    modules = []
    for name, module in model.named_modules():
        resources = tuple((key, id(t), _analysis_value(t)) for key, t in
                          (*module.named_parameters(recurse=False), *module.named_buffers(recurse=False)))
        config = tuple((k, _analysis_value(v)) for k, v in vars(module).items()
                       if not k.startswith('_') and isinstance(v, (int, float, str, bool, tuple, list,
                                                                   torch.dtype, torch.device, type(None))))
        modules.append((name, id(module), type(module), getattr(module, 'code', None), config, resources))
    classifier_state = None if classifier is None else _analysis_value({
        k: v for k, v in vars(classifier).items() if k != '_scope_node_cache'})
    return (id(model), id(model.graph), version, tuple(nodes), tuple(modules),
            id(policy), _analysis_value(policy), id(classifier), classifier_state,
            _analysis_value((example_inputs, example_kwargs)), _analysis_value(excluded_keywords),
            frozenset(map(id, excluded_modules)), frozenset(norm_types), id(provenance),
            None if provenance is None else tuple((n, id(m)) for n, m in provenance.modules.items()))


def _renamed(value, old, new):
    """*value*, a contract, a device or a tuple of them, with the device *new* for *old*."""
    if old == new:
        return value
    if isinstance(value, TensorContract):
        return replace(value, device=new) if value.device == old else value
    if isinstance(value, tuple):
        return tuple(_renamed(each, old, new) for each in value)
    return new if isinstance(value, torch.device) and value == old else value


class GraphContext:
    """Shared facts about one FX graph for addition discovery and validation.

    Track tensor shapes, types, storage aliases and module ownership.
    A graph or policy change invalidates this analysis.

    *traced_on* is the device of the model while it was traced, which the
    records of an export name. The model may have moved since then.
    """
    def __init__(self, model, policy, *, version=0, classifier=None,
                 example_inputs=None, example_kwargs=None, provenance=None, excluded_keywords=(), excluded_modules=(), norm_types=(),
                 generation=0, traced_on=None):
        self.model, self.policy, self.version = model, policy, version
        self.generation = generation
        self.classifier = classifier
        self.norm_types = norm_types
        self.provenance = provenance or Provenance(model)
        self.excluded_keywords, self.excluded_modules = excluded_keywords, excluded_modules
        self._excluded_paths = self.provenance.excluded_paths(excluded_modules)
        self.operations = {}
        self.values = {}
        self.fingerprints = {}
        self._channel_counts = None
        self.constraints = {}
        self.type_constraints = {}
        self.exported = any(str(n.target).startswith('_depth_pruning_input_constraints') for n in model.graph.nodes)
        self._here, _ = home(model, (example_inputs, example_kwargs))
        self._traced_on = traced_on or self._here
        self._index_graph(model.graph)
        evidence = []
        args, kwargs = example_call(example_inputs, example_kwargs)
        # Export uses one placeholder per pytree leaf. Symbolic FX uses one
        # per forward parameter, including omitted defaults and named arguments.
        examples = iter(tree_leaves((args, kwargs)) if self.exported else args)
        for node in model.graph.nodes:
            value = None
            if node.op == 'placeholder':
                example = next(examples, kwargs.get(node.target))
                meta = node.meta.get('val')
                # Exported placeholders are guarded, unlike an FX calibration example.
                if self.exported and isinstance(meta, torch.Tensor):
                    value = self._live(self.from_tensor(meta, symbolic=False, provenance='export-input-guard'))
                elif isinstance(example, torch.Tensor):
                    value = self.from_tensor(example, symbolic=True, prefix=node.name)
            elif node.op == 'get_attr':
                obj = self.attribute(node.target)
                if isinstance(obj, torch.Tensor):
                    value = self.from_tensor(obj)
            else:
                value = self._derived(node, evidence if self.exported and version <= 1 else None)
            self.values[node] = value
        for node in evidence:
            signature = self.signature(node)
            node.meta['_addition_export_contract'] = (
                signature, self.fingerprint(node), self._as_traced(self.values[node]))
        #: Whether this analysis wrote export evidence into node metadata.
        self.recorded_evidence = bool(evidence)
        # Later transforms can constrain dimensions of earlier nodes.
        self._channel_counts = {node: self.channel_count(node) for node in model.graph.nodes}
        self.tensor_owners = {}
        for name, module in model.named_modules():
            for value in (*module.parameters(recurse=False), *module.buffers(recurse=False)):
                self.tensor_owners.setdefault(id(value), set()).add(name)

    def _index_graph(self, graph: Graph) -> None:
        self.graph = graph
        self.order: dict[Node, int] = {}
        self.by_name: dict[str, Node] = {}
        self.call_sites: dict[str, list[Node]] = {}
        self.attr_nodes: dict[str, list[Node]] = {}
        # Nodes owned at or below each module path: nodes whose
        # ``nn_module_stack`` scope, ``call_module`` target, or
        # ``get_attr`` owner lies under it.
        self.owned: dict[str, list[Node]] = {}
        self.held: dict[Node, tuple[Node, ...]] = {}
        self.root: dict[Node, Node] = {}
        self.written: dict[Node, frozenset[Node]] = {}
        self.unsupported: dict[Node, str] = {}
        self.output_roots: set[Node] = set()
        self._writers: dict[Node, list[Node]] = {}
        self._readers: dict[Node, list[Node]] = {}
        self._attr_roots: dict[str, Node] = {}
        for i, node in enumerate(graph.nodes):
            self.order[node] = i
            self.by_name[node.name] = node
            self._index_storage(node)
            owners: set[str] = set()
            fqn = innermost_stack_fqn(node)
            if fqn:
                owners.add(fqn)
            if node.op == "call_module" and isinstance(node.target, str):
                self.call_sites.setdefault(node.target, []).append(node)
                owners.add(node.target)
            elif node.op == "get_attr" and isinstance(node.target, str) and not tells_place(node):
                self.attr_nodes.setdefault(node.target, []).append(node)
                owner = node.target.rpartition(".")[0]
                if owner:
                    owners.add(owner)
            for owner in owners:
                for prefix in _prefixes(owner):
                    self.owned.setdefault(prefix, []).append(node)


    def roots(self, values: Iterable[Node]) -> frozenset[Node]:
        """The tensors whose storage *values* hold, also those in a list of several."""
        return frozenset(root for value in values for root in self.held.get(value, (value,)))


    def preds(self, node: Node) -> list[Node]:
        """Inputs of *node*, plus earlier in-place writes to the storage it reads."""
        preds = list(node.all_input_nodes)
        if is_shape_query(node):
            return preds
        here = self.order[node]
        for root in self.roots(node.all_input_nodes):
            preds.extend(w for w in self._writers.get(root, ()) if self.order[w] < here)
        return preds


    def succs(self, node: Node) -> list[Node]:
        """Users of *node*, plus later readers of the storage it writes in place."""
        succs = list(node.users)
        here = self.order[node]
        for root in self.written.get(node, ()):
            succs.extend(r for r in self._readers.get(root, ()) if self.order[r] > here)
        return succs


    def writes_between(self, node: Node, after: Node, before: Node) -> list[Node]:
        """In-place writes to *node*'s storage that run after *after* and before *before*."""
        low, high = self.order[after], self.order[before]
        return [
            w for w in self._writers.get(self.root.get(node, node), ())
            if low < self.order[w] < high
        ]


    def uses_before_write(self, writer: Node) -> set[Node]:
        """Return producers and readers of the affected storage that run before *writer*."""
        here = self.order[writer]
        return {n for root in self.written[writer] for n in (root, *self._readers.get(root, ()))
                if self.order[n] < here}


    def after_edit(self, graph: Graph) -> GraphContext:
        """This analysis with the storage of *graph*, the live graph after an edit or an edited copy of it.

        Contracts are not derived again, so only questions about order and
        storage have an answer.
        """
        after = copy.copy(self)
        after.operations = dict(self.operations)
        after._index_graph(graph)
        return after


    def owned_privately(self, fqn: str, nodes: frozenset[Node]) -> bool:
        """True when every node owned under *fqn* is inside *nodes*.

        A ``get_attr`` node is never a branch node itself; it counts as
        private when all of its users are.
        """
        for node in self.owned.get(fqn, ()):
            if node.op == "get_attr":
                if any(user not in nodes for user in node.users):
                    return False
            elif node not in nodes:
                return False
        return True


    def _derived(self, node, fresh=None):
        """What *node* returns, from what it reads, or None when nothing proves it.

        Export's record comes before :func:`infer_from_options`: it writes a
        symbolic size as the rest of the export does, so the two compare
        equal. *fresh* is a list while the recorded shapes are those of this
        very graph, and collects the nodes that rest on one.
        """
        value = self._by_rule(infer_contract, node)
        if value is None and fresh is not None:
            value = self._live(self.from_meta(node.meta.get('val')))
            if value is not None:
                fresh.append(node)
        if value is None and self.exported:
            value = self._by_evidence(node)
        return self._by_rule(infer_from_options, node) if value is None else value

    def _by_rule(self, rule, node):
        try:
            return rule(node, self)
        except (TypeError, ValueError, IndexError, AttributeError, ZeroDivisionError):
            return None

    def _by_evidence(self, node):
        """The contract that export recorded for *node*, if what it was recorded with still holds.

        An operation returns the same shape, dtype and device for the same
        arguments and operands of the same contracts (:meth:`signature`).
        Where an operand has no contract, every layer and operation above
        the node must be as it was (:meth:`fingerprint`).
        """
        saved = node.meta.get('_addition_export_contract')
        if saved is None:
            return None
        signature, fingerprint, value = saved
        current = self.signature(node)
        if (current is not None and signature == current) or fingerprint == self.fingerprint(node):
            return self._live(value)
        return None

    def _as_traced(self, value):
        """*value*, a contract, a device or a tuple of them, as it is where the model was traced.

        Every record in the graph is written this way, so it holds wherever
        the model goes.
        """
        return _renamed(value, self._here, self._traced_on)

    def _live(self, value):
        """A recorded *value* as it is where the model is now."""
        return _renamed(value, self._traced_on, self._here)

    def after_width_edit(self, edits, end):
        """This analysis as it will be once *edits* have narrowed their layers, up to node *end*.

        *edits* maps ``(layer, side)`` to the channels that the layer loses
        there. What they do not reach stays as proven. Everything else is
        derived again from its narrower operands by the rules that will hold
        after the edit, so what is unknown here would be unknown there.
        """
        after = copy.copy(self)
        after.values, after.fingerprints = dict(self.values), dict(self.fingerprints)
        after.constraints, after.type_constraints = dict(self.constraints), dict(self.type_constraints)
        after._channel_counts = None
        layers = {name for name, _ in edits}
        reached = set()
        for node in self.graph.nodes:
            if (node.op == 'call_module' and node.target in layers) or not reached.isdisjoint(node.all_input_nodes):
                reached.add(node)
                after.fingerprints[node] = None  # it covers the layers above, and one of them changes
                value = after._derived(node)
                module = self.module(node.target) if node.op == 'call_module' else None
                # A layer sets its own channels; any other operation follows its operands.
                if value is not None and (is_linear(module) or is_forward_conv(module)):
                    shape, axis = list(value.shape), -1 if is_linear(module) else -1 - len(module.kernel_size)
                    shape[axis] -= len(set(edits.get((node.target, 'out'), ())))
                    value = replace(value, shape=tuple(shape))
                after.values[node] = value
            if node is end:
                break
        return after

    def from_meta(self, value):
        """Convert export metadata to tensor contracts, symbolic sizes or scalar values."""
        if isinstance(value, torch.Tensor):
            return self.from_tensor(value, provenance='export-operation')
        if isinstance(value, torch.SymInt):
            return value.node.expr
        if isinstance(value, (int, float, bool)):
            return value
        if isinstance(value, (tuple,list)):
            return tuple(self.from_meta(v) for v in value)
        return None

    def fingerprint(self, node):
        """Structural evidence for unchanged exported opaque subgraphs.

        Includes tensor resource shapes and nested exported code, not tensor
        values. Replacing an upstream operation invalidates the fingerprint.
        """
        # Explicit postorder avoids Python recursion on deep exported graphs.
        stack = [(node, False)]
        while stack:
            current, ready = stack.pop()
            if current in self.fingerprints:
                continue
            if ready:
                self.fingerprints[current] = self._fingerprint(current)
            else:
                stack.append((current, True))
                stack.extend((pred, False) for pred in current.all_input_nodes
                             if pred not in self.fingerprints)
        return self.fingerprints[node]

    def _fingerprint(self, node):
        if reads_device(node):  # It is the same device whichever tensor tells it.
            return repr(self._as_traced(self.values[node]))
        args = torch.fx.map_arg(node.args, self.fingerprints.__getitem__)
        kwargs = torch.fx.map_arg(dict(node.kwargs), self.fingerprints.__getitem__)
        obj = self.attribute(node.target) if node.op in ('get_attr','call_module') else None
        resource = None
        if isinstance(obj, torch.Tensor):
            resource = (tuple(obj.shape),obj.dtype,self._as_traced(obj.device))
        elif isinstance(obj, torch.nn.Module):
            resource = (type(obj),getattr(obj,'code',None),
                tuple((name,tuple(t.shape),t.dtype,self._as_traced(t.device)) for name,t in
                      list(obj.named_parameters())+list(obj.named_buffers())),
                tuple((k,v) for k,v in vars(obj).items() if not k.startswith('_')
                      and isinstance(v,(int,float,str,bool,tuple))))
        elif node.op == 'get_attr':
            resource = repr(obj)
        return hashlib.sha256(repr((node.op,node.target,args,kwargs,resource)).encode()).hexdigest()

    def signature(self, node):
        """Revalidate export evidence against current operand/resource contracts.

        Never trust a surviving tensor_meta alone after an edit. A changed width,
        call target, scalar argument or unproven input invalidates this evidence.
        """
        valid = True
        def operand(n):
            nonlocal valid
            value = self.values.get(n)
            if value is None:
                valid = False
            if isinstance(value, TensorContract):
                value = self.contract(n)
                value = replace(value, provenance='signature')
            return self._as_traced(value)
        args = torch.fx.map_arg(node.args, operand)
        kwargs = torch.fx.map_arg(dict(node.kwargs), operand)
        module = self.module(node.target) if node.op == 'call_module' else None
        resources = tuple((name,tuple(p.shape),p.dtype,self._as_traced(p.device))
                          for name,p in module.named_parameters()) if module else ()
        return (node.op,node.target,args,kwargs,resources) if valid else None

    @staticmethod
    def from_tensor(tensor, symbolic=False, prefix='input', provenance='structural'):
        """Describe a tensor using its recorded properties or symbolic input constraints."""
        dims = tuple(sp.Symbol(f'{prefix}_{i}', integer=True, positive=True) if symbolic
                     else (d.node.expr if isinstance(d, torch.SymInt) else int(d))
                     for i,d in enumerate(tensor.shape))
        return TensorContract(dims, ('input_dtype',prefix) if symbolic else tensor.dtype,
                              ('input_device',prefix) if symbolic else tensor.device, provenance)

    def attribute(self, name):
        """Resolve a dotted attribute on the traced model, or return ``None`` if missing."""
        obj = self.model
        try:
            for part in str(name).split('.'):
                obj = getattr(obj, part)
        except AttributeError:
            return None
        return obj

    def module(self, name):
        """Look up a submodule in the traced model, or return ``None`` if missing."""
        try:
            return self.model.get_submodule(str(name))
        except AttributeError:
            return None

    def is_transform(self, name):
        """Identify a transform by its registered type or the built-in layer rules."""
        if self.classifier:
            return self.classifier.is_transform_fqn(name)
        module = self.module(name)
        return is_linear(module) or is_forward_conv(module)

    def is_norm(self, name):
        """Check the normalization type, including original types recovered after export."""
        if self.classifier:
            return self.classifier.has_type(name, types=tuple(self.norm_types) or TORCH_NORM_LAYERS)
        return is_torch_norm(self.module(name))

    def operation(self, node):
        """Cache the unique adapter match or the built-in description for this node."""
        if node not in self.operations:
            matches = [result for adapter in self.policy.operation_adapters
                       if (result := adapter(node, self)) is not None]
            if len(matches)>1:
                raise ValueError(f'Ambiguous operation adapters at {node.name}')
            self.operations[node] = matches[0] if matches else builtin_operation(node,self)
        return self.operations[node]

    def _index_storage(self, node):
        # All graph indexing uses the registered, module-aware effect analyzer.
        if node.op == 'output':
            self.output_roots = self.roots(node.all_input_nodes)
            return
        if node.op == 'get_attr' and isinstance(node.target, str):
            self.root[node] = self._attr_roots.setdefault(node.target, node)
            self.held[node] = (self.root[node],)
            return
        effects = operation_effects(node,self)
        held = held_tensors(node, effects, self.held)
        if effects.unsupported:
            self.unsupported[node] = effects.unsupported
        elif not held:
            self.unsupported[node] = 'its result may alias more than one tensor'
        elif effects.alias_list and any(u.op!='call_function' or u.target is not operator.getitem for u in node.users):
            self.unsupported[node] = 'its list of aliases is used other than through getitem'
        self.held[node] = held or (node,)
        self.root[node] = held[0] if len(held)==1 else node  # a list of several is storage of its own
        written = self.roots(effects.writes)
        if written:
            self.written[node] = written
            for root in written:
                self._writers.setdefault(root,[]).append(node)
        if not is_shape_query(node):
            for root in self.roots(node.all_input_nodes):
                self._readers.setdefault(root,[]).append(node)

    def resolve(self, dim):
        """Substitute known dimension constraints into a symbolic expression."""
        return sp.sympify(dim).subs(self.constraints)

    def constrain(self, dim, value):
        """Bind a free dimension symbol when its value is known numerically."""
        dim,value = self.resolve(dim),self.resolve(value)
        if isinstance(dim,sp.Symbol) and value.is_number:
            self.constraints[dim] = value

    def resolve_type(self, value):
        """Resolve input types and reduce any pending dtype promotions."""
        if value in self.type_constraints:
            return self.type_constraints[value]
        if isinstance(value,tuple) and value and value[0]=='promote':
            return promote_dtypes(*map(self.resolve_type, value[1:]))
        return value

    def constrain_type(self, value, expected):
        """Record a known dtype or device for a symbolic input."""
        if isinstance(value,tuple) and value[0] in ('input_dtype','input_device'):
            self.type_constraints[value]=expected

    def contract(self, node):
        """Return the resolved tensor contract, or ``None`` for an unknown or nontensor value."""
        value=self.values.get(node)
        return replace(value,shape=tuple(self.resolve(d) for d in value.shape),
                       dtype=self.resolve_type(value.dtype),device=self.resolve_type(value.device)) if isinstance(value,TensorContract) else None

    def compatible(self, a, b):
        """Return whether the tensor contracts provably match and a reason on failure."""
        x,y=self.contract(a),self.contract(b)
        if x is None or y is None:
            return False, 'unknown replacement tensor contract'
        if x.dtype!=y.dtype or x.device!=y.device or len(x.shape)!=len(y.shape):
            return False,'incompatible replacement tensor contract'
        if any(sp.simplify(p-q)!=0 for p,q in zip(x.shape,y.shape)):
            return False,'unproven replacement shape equality'
        return True,''

    def channel_alignment(self, a, b):
        """Describe a mismatch confined to the channel axis, or return ``None``."""
        x, y = self.contract(a), self.contract(b)
        if x is None or y is None or x.dtype != y.dtype or x.device != y.device:
            return None
        rank = len(x.shape)
        if rank != len(y.shape) or rank < 2:
            return None
        axis = rank - 1 if rank == 3 else 1
        if any(sp.simplify(p-q) != 0 for i, (p,q) in enumerate(zip(x.shape,y.shape)) if i != axis):
            return None
        widths = [sp.sympify(c.shape[axis]) for c in (x,y)]
        if any(not w.is_Integer or w <= 0 for w in widths) or widths[0] == widths[1]:
            return None
        return ChannelAlignment(axis, *map(int, widths))

    def channel_count(self, node):
        """Return the known positive channel count, or ``None`` for an unresolved width."""
        if self._channel_counts is not None:
            return self._channel_counts.get(node)
        contract = self.contract(node)
        if contract is None or len(contract.shape) < 2:
            return None
        axis = 2 if len(contract.shape) == 3 else 1
        value = sp.sympify(contract.shape[axis])
        return int(value) if value.is_Integer and value > 0 else None


    def preserves_channels(self, node):
        """Check whether this operation is known to preserve channel positions."""
        if node.op == 'call_module':
            op = self.operation(node)
            return op is not None and op.kind in ('activation', 'norm', 'pool')
        return target_name(node).removesuffix('_') in CHANNEL_PRESERVING_NAMES


    def channel_path(self, start, end):
        """Look for a path of equal-width sums and channel-preserving operations."""
        # Reachability only needs a visited set for this fixed start. Retaining
        # all (start, end) answers across width boundaries would be quadratic.
        seen = set()
        stack = [end]
        width = self.channel_count(start)
        while stack:
            node = stack.pop()
            if node is start:
                return True
            if node in seen:
                continue
            seen.add(node)
            if self.channel_count(node) != width:
                continue
            inputs = data_inputs(node)
            if target_name(node) in ADDITION_NAMES:
                stack.extend(inputs)
            elif len(inputs) == 1 and self.preserves_channels(node):
                stack.extend(inputs)
        return False


    def excluded(self, name):
        """Check both name-based exclusions and excluded paths in the original model."""
        return name_excluded(name, self.excluded_keywords, self._excluded_paths)

    def owners(self, node):
        """List the innermost scope and any module directly called by this node."""
        owners = []
        scope=innermost_stack_fqn(node)
        if scope:
            owners.append(scope)
        if node.op=='call_module':
            owners.append(str(node.target))
        return owners

    def common_ancestor(self, outputs):
        """The latest node every output depends on, if it is their only boundary.

        Ancestors follow :meth:`preds` and stop at resources and shape
        queries. The latest common ancestor is the boundary only when every
        other common ancestor is one of its own ancestors; otherwise the
        outputs meet at incomparable nodes and there is none.

        One sweep visits ancestors latest first, marking each with the
        outputs that reach it and, once the boundary is found, whether the
        boundary reaches it. Marks only flow from pending nodes to earlier
        ones, so the sweep stops when some output's mark is missing from
        every pending node outside the boundary's ancestry: no node left
        can be another common ancestor. A residual block therefore costs
        about its own size, even when its branch also reads early tensors
        such as rotary tables.
        """
        order = self.order
        width = len(outputs)
        everyone, below = (1 << width) - 1, 1 << width
        # Pending nodes outside the boundary's ancestry that carry each output's mark.
        carriers = [0] * width
        marks: dict[Node, int] = {}
        heap: list[tuple[int, Node]] = []

        def count(mark, step):
            for bit in range(width):
                if mark >> bit & 1:
                    carriers[bit] += step

        for bit, output in enumerate(outputs):
            if output not in marks:
                marks[output] = 0
                heapq.heappush(heap, (-order[output], output))
            marks[output] |= 1 << bit
            carriers[bit] += 1
        source = None
        while heap and 0 not in carriers:
            node = heapq.heappop(heap)[1]
            mark = marks[node]
            if not mark & below:
                count(mark, -1)
            if node.op == 'get_attr' or is_shape_query(node):
                continue
            if mark & everyone == everyone and not mark & below:
                if source is not None:
                    return None  # a common ancestor outside the boundary's ancestry
                source, mark = node, mark | below
            for pred in self.preds(node):
                old = marks.get(pred)
                if old is None:
                    marks[pred] = mark
                    heapq.heappush(heap, (-order[pred], pred))
                    if not mark & below:
                        count(mark, 1)
                elif mark & ~old:
                    marks[pred] = old | mark
                    if not old & below:
                        if mark & below:
                            count(old, -1)  # joins the boundary's ancestry
                        else:
                            count(mark & ~old, 1)
        return source

    def bounded_region(self, outputs, source, add):
        """Collect dependencies back to *source*, including writes before the sum."""
        nodes=set()
        for output in outputs:
            if output is source:
                continue
            region=backward_region(output,source,self)
            for writer in self.writes_between(output,source,add):
                region |= backward_region(writer,source,self)
            nodes |= reachable_within(source,region,self)
        return nodes


def backward_region(output: Node, skip: Node, idx: GraphContext) -> set[Node]:
    """Ancestors of *output* that come no earlier than *skip* in graph order.

    In-place writes to storage an ancestor reads count as ancestors.
    Graph order only bounds the search; membership is decided later by
    intersecting with the nodes reachable from *skip*.
    """
    bound = idx.order[skip]
    region = {output}
    stack = [output]
    while stack:
        node = stack.pop()
        for pred in idx.preds(node):
            if pred in region:
                continue
            if pred is skip:
                region.add(pred)
                continue
            if idx.order[pred] < bound:
                continue
            region.add(pred)
            stack.append(pred)
    return region


def reachable_within(skip: Node, region: set[Node], idx: GraphContext) -> set[Node]:
    """Nodes of *region* reachable forward from *skip*, excluding *skip*.

    Shape queries on *skip* are side inputs: the skip survives the prune,
    so a reshape that reads ``x.size()`` stays valid.
    """
    nodes: set[Node] = set()
    stack = [u for u in idx.succs(skip) if u in region and not is_shape_query(u)]
    while stack:
        node = stack.pop()
        if node in nodes:
            continue
        nodes.add(node)
        stack.extend(u for u in idx.succs(node) if u in region and u not in nodes)
    return nodes


