"""Bound analysis storage without changing addition boundaries or evidence."""
import copy
import operator
import random

import pytest
import torch
import torch_pruning as tp
from torch import nn
from torch.fx import Graph, GraphModule

import depth_pruning as dp
from depth_pruning.graph.addition.context import GraphContext
from depth_pruning.graph.addition.policy import AdditionPolicy
from depth_pruning.graph.addition.rules import propose
from depth_pruning.graph.ops import is_shape_query
from depth_pruning.pruning.roots.addition import _addition_specs
from depth_pruning.pruning.transaction import pruning_transaction
from depth_pruning.graph.addition import state as state_module
from depth_pruning.graph.addition.state import addition_context
from tests.helpers.models import AdditionBlock, WidthSiblings
from tests.helpers.pruners import additions, make_width_pruner


def context(graph, root=None, **kwargs):
    return GraphContext(GraphModule(root or nn.Module(), graph), AdditionPolicy.standard(), **kwargs)


def ancestors(ctx, node):
    """Every ancestor of *node* along ``ctx.preds``, stopping at resources and shape queries."""
    reached = set()
    seen = {node}
    stack = [node]
    while stack:
        current = stack.pop()
        if current.op == 'get_attr' or is_shape_query(current):
            continue
        reached.add(current)
        for pred in ctx.preds(current):
            if pred not in seen:
                seen.add(pred)
                stack.append(pred)
    return reached


def closure_common_ancestor(ctx, outputs):
    """The full-closure definition that GraphContext.common_ancestor must match."""
    common = None
    for output in outputs:
        common = ancestors(ctx, output) if common is None else common & ancestors(ctx, output)
        if not common:
            return None
    if not common:
        return None
    source = max(common, key=ctx.order.__getitem__)
    return source if common <= ancestors(ctx, source) else None


@pytest.mark.parametrize('length', [2, 400])
def test_nonidentity_chain_finds_its_boundary_without_walking_the_chain(length, monkeypatch):
    graph = Graph()
    node = graph.placeholder('x')
    for _ in range(length):
        source = node
        a = graph.call_function(operator.mul, (node, 2))
        b = graph.call_function(operator.mul, (node, 3))
        node = graph.call_function(operator.add, (a, b))
    graph.output(node)
    ctx = context(graph, example_inputs=torch.randn(2, 4))
    assert propose(node, ctx).source is source
    visited = []
    preds = ctx.preds
    monkeypatch.setattr(ctx, 'preds', lambda n: visited.append(n) or preds(n))
    assert ctx.common_ancestor([a, b]) is source
    # The sweep stops at the last block's boundary, however long the chain.
    assert visited == [b, a, source]
    assert not ctx.fingerprints  # Ordinary FX contracts need no export hashes.


def test_branches_reading_early_tensors_stop_at_their_boundary(monkeypatch):
    # Like rotary tables: every block's branch also reads one early tensor.
    graph = Graph()
    x, rotary = graph.placeholder('x'), graph.placeholder('rotary')
    table = graph.call_function(torch.sigmoid, (rotary,))
    node = graph.call_function(torch.relu, (x,))
    for _ in range(50):
        source = node
        inner = graph.call_function(torch.relu, (node,))
        branch = graph.call_function(operator.mul, (inner, table))
        node = graph.call_function(operator.add, (node, branch))
    graph.output(node)
    ctx = context(graph, example_inputs=(torch.randn(2, 4), torch.randn(2, 4)))
    visited = []
    preds = ctx.preds
    monkeypatch.setattr(ctx, 'preds', lambda n: visited.append(n) or preds(n))
    assert ctx.common_ancestor([source, branch]) is source
    # The branch's path to the table stays pending without the boundary's
    # mark, but it cannot carry the identity output's mark, so the sweep stops.
    assert visited == [branch, inner, source]


def test_shape_queries_and_resources_stop_ancestor_traversal():
    graph = Graph()
    x, y = graph.placeholder('x'), graph.placeholder('y')
    a = graph.call_function(operator.mul, (x, 2))
    size = graph.call_method('size', (x, 1))
    b = graph.call_method('reshape', (y, -1, size))
    resource = graph.get_attr('scale')
    graph.output((a, b, resource))
    root = nn.Module()
    root.register_buffer('scale', torch.ones(4))
    ctx = context(graph, root, example_inputs=(torch.randn(2, 4), torch.randn(2, 4)))
    assert ctx.common_ancestor([a, b]) is None
    assert x not in ancestors(ctx, b)
    assert not ancestors(ctx, size)
    assert not ancestors(ctx, resource)
    assert ctx.common_ancestor([b, size]) is None
    assert ctx.common_ancestor([a, resource]) is None


def test_ancestor_query_includes_intervening_writes():
    graph = Graph()
    x = graph.placeholder('x')
    scratch = graph.call_function(torch.zeros_like, (x,))
    branch = graph.call_function(operator.mul, (x, 2))
    write = graph.call_method('copy_', (scratch, branch))
    left = graph.call_function(torch.relu, (scratch,))
    right = graph.call_function(torch.sigmoid, (scratch,))
    graph.output((left, right))
    ctx = context(graph, example_inputs=torch.randn(2, 4))
    assert write not in left.all_input_nodes
    assert {write, branch, x} <= ancestors(ctx, left)
    assert ctx.common_ancestor([left, right]) is write


def test_incomparable_common_ancestors_are_not_a_single_boundary():
    graph = Graph()
    x, y = graph.placeholder('x'), graph.placeholder('y')
    left = graph.call_function(operator.mul, (x, y))
    right = graph.call_function(operator.sub, (x, y))
    graph.output((left, right))
    ctx = context(graph, example_inputs=(torch.randn(2, 4), torch.randn(2, 4)))
    assert ctx.common_ancestor([left, right]) is None


def _random_graph(rng):
    """Elementwise ops with views, in-place writes, shape queries and a resource."""
    graph = Graph()
    x, y = graph.placeholder('x'), graph.placeholder('y')
    tensors = [x, y, graph.call_function(torch.cos, (x,))]
    for _ in range(rng.randint(4, 40)):
        pick = lambda: rng.choice(tensors)
        kind = rng.random()
        if kind < .4:
            node = graph.call_function(rng.choice([operator.add, operator.mul, operator.sub]), (pick(), pick()))
        elif kind < .55:
            node = graph.call_function(rng.choice([torch.relu, torch.sigmoid]), (pick(),))
        elif kind < .7 and len(tensors) > 3:
            # An in-place write to a computed value or a view of one.
            node = graph.call_method(rng.choice(['add_', 'copy_']), (rng.choice(tensors[3:]), pick()))
        elif kind < .85:
            size = graph.call_method('size', (pick(), 1))
            node = graph.call_method('reshape', (pick(), -1, size))
        else:
            node = graph.call_function(operator.mul, (pick(), graph.get_attr('scale')))
        tensors.append(node)
    graph.output(tuple(tensors[-3:]))
    root = nn.Module()
    root.register_buffer('scale', torch.ones(4))
    return context(graph, root, example_inputs=(torch.randn(2, 4), torch.randn(2, 4)))


@pytest.mark.parametrize('seed', range(60))
def test_common_ancestor_matches_the_closure_definition_on_random_graphs(seed):
    rng = random.Random(seed)
    ctx = _random_graph(rng)
    nodes = [n for n in ctx.order if n.op != 'output']
    for _ in range(80):
        outputs = rng.sample(nodes, rng.randint(1, min(4, len(nodes))))
        if rng.random() < .1:
            outputs.append(outputs[0])
        assert ctx.common_ancestor(outputs) is closure_common_ancestor(ctx, outputs), [n.name for n in outputs]


@pytest.mark.parametrize('model', ['resnet18', 'qwen3'])
def test_common_ancestor_matches_the_closure_definition_on_models(model):
    if model == 'qwen3':
        pytest.importorskip('transformers')
        from tests.helpers.qwen import make_qwen3_pruner, tiny_qwen3
        pruner = make_qwen3_pruner(tiny_qwen3(), residual_groups=True)
    else:
        models = pytest.importorskip('torchvision.models')
        pruner = dp.DepthPruner(models.resnet18(num_classes=10).eval(), torch.randn(1, 3, 32, 32))
    ctx = addition_context(pruner)
    adds = [n for n in ctx.order if n.op == 'call_function' and n.target in (operator.add, torch.add, torch.ops.aten.add.Tensor)]
    assert adds
    rng = random.Random(0)
    nodes = [n for n in ctx.order if n.op != 'output']
    for outputs in [list(n.all_input_nodes) for n in adds] + [rng.sample(nodes, 2) for _ in range(40)]:
        assert ctx.common_ancestor(outputs) is closure_common_ancestor(ctx, outputs), [n.name for n in outputs]


def opaque(x):
    return x


def opaque_with_unknown_input(x, token):
    return x


def exported_probe(depth=1):
    # Synthetic export evidence isolates fallback from the exporter itself.
    root = nn.Module()
    root.add_module('_depth_pruning_input_constraints_probe', nn.Identity())
    root.proj = nn.Linear(4, 8)
    graph = Graph()
    x = graph.placeholder('x')
    x.meta['val'] = torch.empty(2, 4)
    node = graph.call_module('_depth_pruning_input_constraints_probe', (x,))
    node = graph.call_module('proj', (node,))
    for _ in range(depth):
        node = graph.call_function(torch.relu, (node,))
    last = graph.call_function(opaque, (node,))
    last.meta['val'] = torch.empty(2, 8)
    graph.output(last)
    return GraphModule(root, graph), node, last


def test_export_fallback_preserves_signature_or_fingerprint_semantics():
    gm, activation, last = exported_probe()
    policy = AdditionPolicy.standard()
    first = GraphContext(gm, policy, version=1)
    old_hash = first.fingerprint(last)
    old_contract = first.values[last]
    activation.target = torch.sigmoid
    same_shape = GraphContext(gm, policy, version=2)
    assert same_shape.values[last] is old_contract
    assert not same_shape.fingerprints  # Matching signature needs no hashing.
    assert same_shape.fingerprint(last) != old_hash
    gm.proj = nn.Linear(4, 6)
    changed_shape = GraphContext(gm, policy, version=3)
    assert changed_shape.contract(last) is None
    assert changed_shape.fingerprint(last) != old_hash


def test_export_fallback_can_use_fingerprint_when_signature_is_unproven():
    gm, activation, last = exported_probe()
    with gm.graph.inserting_before(last):
        unknown = gm.graph.call_function(opaque, (activation,))
    last.target = opaque_with_unknown_input
    last.args = (activation, unknown)
    policy = AdditionPolicy.standard()
    first = GraphContext(gm, policy, version=1)
    assert first.signature(last) is None
    second = GraphContext(gm, policy, version=2)
    assert second.signature(last) is None
    assert second.values[last] is first.values[last]
    assert second.fingerprint(last) == first.fingerprint(last)
    activation.target = torch.sigmoid
    changed = GraphContext(gm, policy, version=3)
    assert changed.contract(last) is None


def test_deep_export_fingerprints_are_iterative_and_memoized(monkeypatch):
    gm, _, last = exported_probe(depth=1200)
    ctx = GraphContext(gm, AdditionPolicy.standard(), version=1)
    assert ctx.contract(last).shape == (2, 8)
    saved_hash = ctx.fingerprint(last)
    ctx.fingerprints.clear()
    hashed = []
    fingerprint = ctx._fingerprint

    def record(node):
        hashed.append(node)
        return fingerprint(node)

    monkeypatch.setattr(ctx, '_fingerprint', record)
    assert ctx.fingerprint(last) == saved_hash
    assert ctx.fingerprint(last) == saved_hash
    assert len(hashed) == len(set(hashed)) == len(list(gm.graph.nodes)) - 1


def test_channel_counts_use_constraints_from_later_transforms():
    graph = Graph()
    x = graph.placeholder('x')
    activation = graph.call_function(torch.relu, (x,))
    projection = graph.call_module('proj', (activation,))
    graph.output(projection)
    root = nn.Module()
    root.proj = nn.Linear(4, 8)
    ctx = context(graph, root, example_inputs=torch.randn(2, 4))
    assert ctx.channel_count(x) == ctx.channel_count(activation) == 4
    assert ctx.channel_count(projection) == 8


def test_channel_walk_handles_deep_paths():
    gm, activation, _ = exported_probe(depth=1200)
    ctx = GraphContext(gm, AdditionPolicy.standard(), version=1)
    assert ctx.channel_path(ctx.by_name['proj'], activation)
    assert not ctx.channel_path(ctx.by_name['x'], activation)


def test_channel_walk_visits_reconvergent_nodes_once(monkeypatch):
    graph = Graph()
    x, y = graph.placeholder('x'), graph.placeholder('y')
    node = x
    for _ in range(20):
        a = graph.call_function(torch.relu, (node,))
        b = graph.call_function(torch.sigmoid, (node,))
        node = graph.call_function(operator.add, (a, b))
    graph.output(node)
    ctx = context(graph, example_inputs=(torch.randn(2, 4), torch.randn(2, 4)))
    calls = []
    channel_count = ctx.channel_count

    def record(n):
        calls.append(n)
        return channel_count(n)

    monkeypatch.setattr(ctx, 'channel_count', record)
    assert not ctx.channel_path(y, node)
    assert len(calls) <= len(ctx.order)
    assert ctx.channel_path(x, node)


@pytest.mark.parametrize('blocks', [20, 40])
def test_channel_queries_do_not_accumulate_pair_cache(blocks):
    graph = Graph()
    root = nn.Module()
    node = graph.placeholder('x')
    width = 4
    boundaries, transforms = [], []
    for i in range(blocks):
        after = 8 if width == 4 else 4
        inputs = []
        for branch in ('f', 'g'):
            name = f'{branch}{i}'
            root.add_module(name, nn.Linear(width, after))
            transform = graph.call_module(name, (node,))
            transforms.append(transform)
            inputs.append(transform)
        node = graph.call_function(operator.add, tuple(inputs))
        boundaries.append(node)
        width = after
    graph.output(node)
    ctx = context(graph, root, example_inputs=torch.randn(2, 4))
    sizes = {name: len(value) for name, value in vars(ctx).items() if isinstance(value, dict)}
    for boundary in boundaries:
        for transform in transforms:
            ctx.channel_path(boundary, transform.all_input_nodes[0])
            ctx.channel_path(transform, boundary)
    assert sizes == {name: len(value) for name, value in vars(ctx).items() if isinstance(value, dict)}


def test_discovery_is_reused_while_its_analysis_holds():
    p = dp.DepthPruner(AdditionBlock(), torch.randn(2, 4))
    calls = []

    def observe(node, active):
        calls.append(active)

    p.addition_policy = p.addition_policy.with_rule(observe)
    ctx = addition_context(p)
    first = _addition_specs(p)
    count = len(calls)
    assert count > 0 and all(active is ctx for active in calls)
    diagnostics = p.addition_diagnostics
    p.addition_diagnostics = ["stale"]
    assert _addition_specs(p) is first
    assert len(calls) == count
    assert p.addition_diagnostics == diagnostics
    assert addition_context(p) is ctx
    # A new selection ends the analysis, so discovery runs on the new context.
    p.invalidate_selections()
    assert _addition_specs(p) == first
    assert len(calls) == 2 * count and calls[-1] is not ctx


@pytest.mark.parametrize('change', ['policy', 'exclusions', 'norms', 'classifier', 'inputs',
                                   'module', 'parameter', 'buffer', 'dtype', 'graph', 'target', 'args'])
def test_context_generation_detects_external_changes(change):
    p = make_width_pruner(WidthSiblings(), torch.randn(2, 6))
    before = addition_context(p)
    if change == 'policy':
        p.addition_policy = p.addition_policy.with_channel_alignment(False)
    elif change == 'exclusions':
        p.excluded_keywords.add('tail')
    elif change == 'norms':
        p.norm_types.add(nn.Identity)
    elif change == 'classifier':
        p.group_builder.classifier._boundary_types += (nn.Identity,)
    elif change == 'inputs':
        p.example_inputs = torch.randn(2, 6, dtype=torch.float64)
    elif change == 'module':
        p.model.tail.out_features += 1
    elif change == 'parameter':
        p.model.g.weight = p.model.f.weight
    elif change == 'buffer':
        shared = torch.ones(8)
        p.model.f.register_buffer('shared', shared)
        p.model.g.register_buffer('shared', shared)
    elif change == 'dtype':
        p.model.double()
    elif change == 'graph':
        p._fx_graph.graph = copy.deepcopy(p._fx_graph.graph)
    elif change == 'target':
        before.by_name['f'].target = 'g'
    else:
        before.by_name['tail'].args = (before.by_name['g'],)
    after = addition_context(p)
    assert after is not before
    assert after.generation > before.generation
    assert addition_context(p) is after
    if change == 'policy':
        assert not additions(p)
    elif change == 'parameter':
        assert after.tensor_owners[id(p.model.f.weight)] == {'f', 'g'}
    elif change == 'buffer':
        assert after.tensor_owners[id(shared)] == {'f', 'g'}


def test_a_public_call_proves_its_analysis_once(monkeypatch):
    p = make_width_pruner(WidthSiblings(), torch.randn(2, 6))
    proofs = []
    signature = state_module.analysis_signature
    monkeypatch.setattr(state_module, 'analysis_signature', lambda *a, **k: proofs.append(1) or signature(*a, **k))
    ctx = addition_context(p)
    assert addition_context(p) is ctx and len(proofs) == 2  # outside a call, every use proves it
    with p._addition_state.public_call():
        assert addition_context(p) is ctx and len(proofs) == 3
        assert addition_context(p) is ctx and len(proofs) == 3
        with p._addition_state.public_call():  # a nested call joins the outer one
            assert addition_context(p) is ctx and len(proofs) == 3
        # The pruner's own edits end the analysis; a rebuilt one is trusted too.
        p._addition_state.invalidate_analysis()
        rebuilt = addition_context(p)
        assert rebuilt is not ctx and len(proofs) == 4
        assert addition_context(p) is rebuilt and len(proofs) == 4
        p._graph_builder.version += 1  # so does a rebuild of the graph
        assert addition_context(p) is not rebuilt and len(proofs) == 5


def test_an_outside_edit_inside_a_public_call_is_caught_by_the_next_call():
    p = make_width_pruner(WidthSiblings(), torch.randn(2, 6))
    with p._addition_state.public_call():
        ctx = addition_context(p)
        p.model.tail.out_features += 1  # e.g. a scorer callback that edits the model
        assert addition_context(p) is ctx
    assert addition_context(p) is not ctx


def test_a_step_proves_each_analysis_once(monkeypatch):
    magnitude = tp.importance.GroupMagnitudeImportance(p=2, group_reduction='sum', normalizer=None)
    p = dp.DepthPruner(nn.Sequential(AdditionBlock(), AdditionBlock(), AdditionBlock()), torch.randn(2, 4),
                       depth_importance=dp.AggregateDepthImportance(scorer=magnitude), width_importance=magnitude)
    groups = p.get_pruning_groups()
    proofs = []
    signature = state_module.analysis_signature
    monkeypatch.setattr(state_module, 'analysis_signature', lambda *a, **k: proofs.append(1) or signature(*a, **k))
    p.step(2, groups=groups)
    # Once when the step starts, and once for the analysis rebuilt after the
    # first edit; each group's revalidation used to prove it again.
    assert len(proofs) == 2
    assert p._addition_state.call is None


def test_rollback_never_restores_context_with_old_nodes():
    p = make_width_pruner(WidthSiblings(), torch.randn(2, 6))
    before = addition_context(p)
    version = p.graph_version
    with pytest.raises(RuntimeError, match='rollback probe'):
        with pruning_transaction(p, ['f']):
            p._addition_state.invalidate_analysis()
            addition_context(p)
            raise RuntimeError('rollback probe')
    assert p.graph_version == version
    assert p._addition_state.analysis is None
    after = addition_context(p)
    assert after.graph is p._fx_graph.graph and after.graph is not before.graph
    assert not set(before.order).intersection(after.order)
    [group] = additions(p)
    group.prune()
    assert p.model(torch.randn(3, 6)).shape == (3, 3)


def test_width_validation_uses_new_context_before_version_increment(monkeypatch):
    # Patch the name PruningGroup._commit looks up, and check it ran.
    import depth_pruning.pruning.group as group_module

    p = make_width_pruner(WidthSiblings(), torch.randn(2, 6))
    [group] = additions(p)
    before = addition_context(p)
    apply = group_module.apply_width_edits
    calls = []

    def check(rs, edits, *, regime=None):
        apply(rs, edits, regime=regime)
        calls.append(edits)
        assert p._addition_state.analysis is None
        after = addition_context(p)
        assert after is not before and after.version == before.version
        assert after.channel_count(after.by_name['f']) == 4

    monkeypatch.setattr(group_module, 'apply_width_edits', check)
    group.prune()
    assert len(calls) == 1
    assert p.model(torch.randn(3, 6)).shape == (3, 3)
