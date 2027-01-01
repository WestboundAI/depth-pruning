"""Selected width plans execute without rescoring and retain their exact edits."""
import copy

import pytest
import torch
from torch import nn
import torch_pruning as tp

import depth_pruning as dp
from depth_pruning.pruning.transaction import pruning_transaction
from depth_pruning.pruning.width.edits import _execute_width_plan
from tests.helpers.pruners import make_width_pruner
from tests.helpers.qwen import make_qwen3_pruner, qwen3_attention, tiny_qwen3


def unexpected_scoring(*args, **kwargs):
    raise AssertionError('Executing a width plan must not rank channels again')


def assert_output_and_gradient(actual, expected, x):
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual.sum(), x)[0],
                               torch.autograd.grad(expected.sum(), x)[0])


@pytest.mark.parametrize('before,after', [(4, 8), (8, 4)])
def test_direct_transform_executes_selected_plan(before, after):
    model = nn.Sequential(nn.Linear(6, before), nn.Linear(before, after), nn.Linear(after, 3))
    original = copy.deepcopy(model)
    x = torch.randn(2, 6, requires_grad=True)
    p = make_width_pruner(model, x, excluded={'0', '2'}, residual_groups=False)
    [group] = dp.discover_pruning_groups(p)
    plan = group.root_spec.plan_width(p.width_importance)
    keep = [i for i in range(max(before, after)) if i not in plan.root_indices.tolist()]
    p.width_importance = unexpected_scoring
    _execute_width_plan(group.root_spec, plan)
    group.prune()  # Already aligned; this depth edit must not require selection.
    if before < after:
        original[2].weight = nn.Parameter(original[2].weight[:, keep].clone())
    else:
        original[0].weight = nn.Parameter(original[0].weight[keep].clone())
        original[0].bias = nn.Parameter(original[0].bias[keep].clone())
    assert_output_and_gradient(p.model(x), original[2](original[0](x)), x)


@pytest.mark.parametrize('repeat,output', [(1, 8), (2, 19)])
@pytest.mark.parametrize('ranked', [False, True])
def test_concat_plan_executes_ancestor_indices_and_overshoot(repeat, output, ranked):
    class Cat(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem = nn.Conv2d(2, 4, 1)
            self.a = nn.Conv2d(4, 4, 1)
            self.b = nn.Conv2d(4, 4, 1)
            self.c = nn.Conv2d(4, 4, 1)
            self.root = nn.Conv2d(12 * repeat, output, 1)
            self.head = nn.Conv2d(output, 2, 1)

        def forward(self, x):
            x = self.stem(x)
            return self.head(self.root(torch.cat((self.a(x), self.b(x), self.c(x)) * repeat, 1)))

    model = Cat().eval()
    original = copy.deepcopy(model)
    x = torch.randn(2, 2, 3, 3, requires_grad=True)
    mag = tp.importance.GroupMagnitudeImportance(group_reduction="sum", normalizer=None)
    p = make_width_pruner(model, x, excluded={'stem', 'a', 'b', 'c', 'head'}, residual_groups=False,
                    depth_importance=dp.AggregateDepthImportance(mag))
    [group] = dp.discover_pruning_groups(p)
    plan = group.root_spec.plan_width(p.width_importance)
    selections = {p.module_to_name[item.ancestor_module]: item.indices for item in plan.ancestor_slices}
    if ranked:
        # The reference plan above was selected independently of this ranking.
        from unittest.mock import Mock
        selector = Mock(wraps=p.width_importance)
        p.width_importance = selector
        [item] = p.get_pruning_groups()
        assert selector.call_count == len(selections) + bool(plan.root_overshoot_indices)
        p.width_importance = unexpected_scoring
        p.step(groups=[item])
    else:
        p.width_importance = unexpected_scoring
        _execute_width_plan(group.root_spec, plan)
        group.prune()
    h = original.stem(x)
    arms = tuple(getattr(original, name)(h)[:, [i for i in range(4) if i not in selections.get(name, [])]]
                 for name in ('a', 'b', 'c'))
    keep = [i for i in range(output) if i not in (plan.root_overshoot_indices or [])]
    original.head.weight = nn.Parameter(original.head.weight[:, keep].clone())
    expected = original.head(torch.cat(arms * repeat, 1))
    assert_output_and_gradient(p.model(x), expected, x)


@pytest.mark.parametrize('kind', ['attention', 'o_proj'])
def test_attention_plan_executes_selected_q_and_kv_channels(kind):
    original = tiny_qwen3()
    p = make_qwen3_pruner(original)
    attn = original.model.layers[0].self_attn
    groups = dp.discover_pruning_groups(p)
    if kind == 'attention':
        group = next(g for g in groups if g.label == 'attention[model.layers.0.self_attn]')
    else:
        group = next(g for g in groups if g.get_root_module() is attn.o_proj)
    plan = group.root_spec.plan_width(p.width_importance)
    weights = {name: getattr(attn, name).weight.detach().clone()
               for name in ('q_proj', 'k_proj', 'v_proj', 'o_proj')}
    match, unit = p.member_unit(p.module_to_name[attn.q_proj])
    heads = unit.head_counts(p, match)
    q_heads, kv_heads = heads[attn.q_proj], heads[attn.k_proj]
    head_dim = attn.q_proj.out_features // q_heads
    removed_q = set(plan.root_indices.tolist())
    removed_groups = {i // (head_dim * (q_heads // kv_heads)) for i in removed_q}
    removed_kv = {i for g in removed_groups for i in range(g * head_dim, (g + 1) * head_dim)}
    keep_q = [i for i in range(attn.q_proj.out_features) if i not in removed_q]
    keep_kv = [i for i in range(attn.k_proj.out_features) if i not in removed_kv]
    p.width_importance = unexpected_scoring
    _execute_width_plan(group.root_spec, plan)
    torch.testing.assert_close(attn.q_proj.weight, weights['q_proj'][keep_q])
    torch.testing.assert_close(attn.k_proj.weight, weights['k_proj'][keep_kv])
    torch.testing.assert_close(attn.v_proj.weight, weights['v_proj'][keep_kv])
    torch.testing.assert_close(attn.o_proj.weight, weights['o_proj'][:, keep_q])
    heads = unit.head_counts(p, match)
    assert heads[attn.q_proj] == len(keep_q) // head_dim
    assert heads[attn.k_proj] == heads[attn.v_proj] == len(keep_kv) // head_dim
    assert p.model(p.example_inputs).shape == (1, 8, 100)


def test_transaction_restores_bookkeeping_containers_in_place():
    p = make_width_pruner(nn.Sequential(nn.Linear(6, 4), nn.Linear(4, 3)), torch.randn(2, 6))
    projection = p.model.get_submodule('0')
    p.excluded_modules.add(projection)
    observer_reference = p.excluded_modules
    with pytest.raises(RuntimeError, match='cleanup failed'):
        with pruning_transaction(p, ['0']):
            p.excluded_modules.clear()
            raise RuntimeError('cleanup failed')
    assert p.excluded_modules is observer_reference
    assert observer_reference == {projection}


def test_transaction_restores_the_addition_state_in_place():
    p = make_width_pruner(nn.Sequential(nn.Linear(6, 4), nn.Linear(4, 3)), torch.randn(2, 6))
    state = p._addition_state
    bypassed, revision = state.bypassed_nodes, state.selection_revision
    with pytest.raises(RuntimeError, match='probe'):
        with pruning_transaction(p, ['0']):
            state.bypassed_nodes['spliced'] = 'kept'
            state.selection_revision += 1
            state.width_plans = {'add': 'plan'}
            raise RuntimeError('probe')
    assert p._addition_state is state and state.bypassed_nodes is bypassed and not bypassed
    assert state.selection_revision == revision and state.width_plans == {}


def test_transaction_rolls_back_an_interrupted_edit():
    p = make_width_pruner(nn.Sequential(nn.Linear(6, 4), nn.Linear(4, 3)), torch.randn(2, 6))
    x = torch.randn(2, 6)
    expected = p.model(x)
    graph = str(p.model.graph)
    with pytest.raises(KeyboardInterrupt):
        with pruning_transaction(p, ['0']):
            with torch.no_grad():
                p.model.get_submodule('0').weight.zero_()
            p.model.delete_submodule('1')
            raise KeyboardInterrupt
    assert str(p.model.graph) == graph
    torch.testing.assert_close(p.model(x), expected)


def test_rollback_keeps_hook_handles_working():
    p = make_width_pruner(nn.Sequential(nn.Linear(6, 4), nn.Linear(4, 3)), torch.randn(2, 6))
    layer = p.model.get_submodule('0')
    parameters = layer._parameters
    calls = []
    handle = layer.register_forward_hook(lambda *args: calls.append(args))
    with pytest.raises(RuntimeError, match='probe'):
        with pruning_transaction(p, ['0']):
            del layer._parameters['bias']
            raise RuntimeError('probe')
    assert layer._parameters is parameters and 'bias' in parameters
    handle.remove()
    p.model(torch.randn(2, 6))
    assert not calls


@pytest.mark.parametrize("dynamic_shapes", [None, False], ids=["dynamic", "static"])
@pytest.mark.parametrize("kind", ["attention", "o_proj"])
def test_public_gqa_edit_matches_reference_outputs_and_gradients(kind, dynamic_shapes):
    """Exercise the real exported GQA layout with a traceable, fixed-length causal mask.

    A static export bakes the sequence length into the Q/K/V views; only the
    ``repeat_kv`` head counts may change after the prune.
    """
    class MaskedLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.lm = tiny_qwen3()

        def forward(self, tokens):
            positions = torch.arange(tokens.shape[1], device=tokens.device)
            mask = (positions[:, None] >= positions[None, :])[None, None]
            return self.lm(tokens, attention_mask=mask, use_cache=False).logits

    model = MaskedLM().eval()
    reference = copy.deepcopy(model)
    attn = model.lm.model.layers[0].self_attn
    tokens = torch.arange(8).unsqueeze(0)
    mag = tp.importance.GroupMagnitudeImportance(group_reduction="sum", normalizer=None)
    pruner = dp.DepthPruner(model, tokens, depth_importance=dp.AggregateDepthImportance(mag),
                            custom_roots=[qwen3_attention()],
                            width_importance=mag, excluded={"lm_head", "embed_tokens"},
                            residual_groups=False, graph_builder_cls=dp.DynamoGraphBuilder,
                            dynamic_shapes=dynamic_shapes)
    # Remove the first of two KV groups: 16 Q channels and 8 K/V channels.
    pruner.width_importance = lambda group: torch.arange(len(group[0].idxs)).float()
    # The aggregate leaves head width edits unscored, so prune the discovered
    # group directly: it plans its KV groups with the width scorer above.
    discovered = dp.discover_pruning_groups(pruner)
    if kind == "attention":
        [candidate] = [g for g in discovered if g.label == "attention[lm.model.layers.0.self_attn]"]
    else:
        [candidate] = [g for g in discovered if g.get_root_module() is attn.o_proj]

    ref_attn = reference.lm.model.layers[0].self_attn
    if kind == "attention":
        def bypass(hidden_states, **kwargs):
            return nn.functional.linear(hidden_states, ref_attn.o_proj.weight[:, 16:]), None
        ref_attn.forward = bypass
    else:
        for projection, offset in ((ref_attn.q_proj, 16), (ref_attn.k_proj, 8), (ref_attn.v_proj, 8)):
            projection.weight = nn.Parameter(projection.weight[offset:].detach().clone())
            projection.out_features = projection.weight.shape[0]
        ref_attn.o_proj = nn.Identity()
    candidate.prune()
    qkv = [f"lm.model.layers.0.self_attn.{name}" for name in ("q_proj", "k_proj", "v_proj")]
    if kind == "attention":
        # The bypass deletes Q/K/V with their heads.
        assert not set(qkv) & set(pruner.name_to_module)
    else:
        match, unit = pruner.member_unit(qkv[0])
        assert unit.head_counts(pruner, match) == {attn.q_proj: 2, attn.k_proj: 1, attn.v_proj: 1}
    actual, expected = pruner.model(tokens), reference(tokens)
    torch.testing.assert_close(actual, expected)
    param_name = "lm.model.embed_tokens.weight"
    actual_grad, = torch.autograd.grad(actual.square().sum(), pruner.model.get_parameter(param_name))
    expected_grad, = torch.autograd.grad(expected.square().sum(), reference.get_parameter(param_name))
    torch.testing.assert_close(actual_grad, expected_grad)
