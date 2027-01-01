"""Addition width plans must describe the exact executed network edit."""
import copy

import pytest
import torch
from torch import nn
import torch_pruning as tp

import depth_pruning as dp
from depth_pruning.errors import StalePruningDecision
from tests.helpers.models import WidthSiblings
from tests.helpers.pruners import additions, make_width_pruner


@pytest.mark.parametrize('conv',[False,True])
@pytest.mark.parametrize('before,after',[(4,8),(8,4)])
@pytest.mark.parametrize('post',[False,True])
def test_width_then_bypass_matches_explicit_reference(before,after,conv,post):
    torch.manual_seed(9)
    model = WidthSiblings(before,after,conv=conv,post=post)
    original = copy.deepcopy(model).eval()
    x = torch.randn(2,6,5,5) if conv else torch.randn(2,6)
    p = make_width_pruner(model,x)
    [group] = additions(p)
    plan = group.root_spec.plan_width(p.width_importance)
    assert plan.kept == (0,2,4,6)
    # Changing the scorer after planning must not change the executed indices.
    p.width_importance = lambda _: (_ for _ in ()).throw(AssertionError('re-ranked'))
    if before < after:
        original.tail.weight = nn.Parameter(original.tail.weight[:,list(plan.kept)].clone())
    else:
        original.stem.weight = nn.Parameter(original.stem.weight[list(plan.kept)].clone())
        original.stem.bias = nn.Parameter(original.stem.bias[list(plan.kept)].clone())
    group.prune()
    assert not hasattr(p.model,'f') and not hasattr(p.model,'g')
    for batch in (1,3):
        a = torch.randn((batch,)+tuple(x.shape[1:]),requires_grad=True)
        actual = p.model(a)
        expected = original.tail(original.stem(a))
        torch.testing.assert_close(actual,expected)
        torch.testing.assert_close(torch.autograd.grad(actual.sum(),a)[0],
                                   torch.autograd.grad(expected.sum(),a)[0])


def test_contraction_updates_external_sibling():
    model=WidthSiblings(8,4,side=True)
    original=copy.deepcopy(model).eval()
    p=make_width_pruner(model,torch.randn(2,6))
    [group]=additions(p)
    plan=group.root_spec.plan_width(p.width_importance)
    original.stem.weight=nn.Parameter(original.stem.weight[list(plan.kept)].clone())
    original.stem.bias=nn.Parameter(original.stem.bias[list(plan.kept)].clone())
    original.side.weight=nn.Parameter(original.side.weight[:,list(plan.kept)].clone())
    group.prune()
    x=torch.randn(3,6)
    torch.testing.assert_close(p.model(x),(original.tail(original.stem(x)),original.side(original.stem(x))))


@pytest.mark.parametrize('before,after',[(4,8),(8,4)])
def test_disable_alignment_and_standalone_discovery(before,after):
    from depth_pruning.graph.addition import discover_addition_groups
    x=torch.randn(2,6)
    p=make_width_pruner(WidthSiblings(before,after),x,
        addition_policy=dp.AdditionPolicy.standard().with_channel_alignment(False))
    assert not additions(p)
    diagnostics=[]
    assert not discover_addition_groups(p._fx_graph,example_inputs=x,diagnostics=diagnostics)
    assert any('pruning context' in d.reason for d in diagnostics)


def test_public_output_and_excluded_width_dependencies_rejected():
    p=make_width_pruner(WidthSiblings(tail=False),torch.randn(2,6))
    assert not additions(p)
    assert any('public output' in d.reason for d in p.addition_diagnostics)
    p=make_width_pruner(WidthSiblings(),torch.randn(2,6),excluded={'tail'})
    assert not additions(p)
    assert any('excluded width resource' in d.reason for d in p.addition_diagnostics)
    assert any(isinstance(g.root_spec,dp.TransformRootSpec) for g in dp.discover_pruning_groups(p))


def test_stale_plan_rejected_before_any_mutation():
    p=make_width_pruner(WidthSiblings(),torch.randn(2,6))
    [group]=additions(p)
    group.root_spec.plan_width(p.width_importance)
    with torch.no_grad():
        p.model.tail.weight.add_(1)
    state=copy.deepcopy(p.model.state_dict())
    with pytest.raises(dp.InvalidWidthPlan,match='Stale'):
        group.prune()
    for key,value in p.model.state_dict().items():
        torch.testing.assert_close(value,state[key])


def test_failed_splice_rolls_back_width_and_module_identity(monkeypatch):
    from depth_pruning.graph.rewrite import delete
    p=make_width_pruner(WidthSiblings(),torch.randn(2,6))
    [group]=additions(p)
    state=copy.deepcopy(p.model.state_dict())
    modules=dict(p.model.named_modules())
    graph=str(p._fx_graph.graph)
    def fail(*args,**kwargs):
        raise RuntimeError('injected splice failure')
    monkeypatch.setattr(delete,'fx_splice_addition',fail)
    with pytest.raises(RuntimeError,match='injected'):
        group.prune()
    assert str(p._fx_graph.graph)==graph
    assert dict(p.model.named_modules())==modules
    for key,value in p.model.state_dict().items():
        torch.testing.assert_close(value,state[key])
    assert p.model(torch.randn(2,6)).shape==(2,3)


def test_concat_common_input_uses_mapped_ancestor_slices():
    class Cat(nn.Module):
        def __init__(self):
            super().__init__()
            self.a=nn.Linear(6,4);self.b=nn.Linear(6,4)
            self.f=nn.Linear(8,4);self.g=nn.Linear(8,4);self.tail=nn.Linear(4,3)
        def forward(self,x):
            h=torch.cat([self.a(x),self.b(x)],dim=1)
            return self.tail(self.f(h)+self.g(h))
    model=Cat().eval();original=copy.deepcopy(model)
    p=make_width_pruner(model,torch.randn(2,6))
    [group]=additions(p)
    group.prune()
    assert p.model.a.out_features==p.model.b.out_features==2
    x=torch.randn(3,6)
    h=torch.cat([original.a(x)[:,[0,2]],original.b(x)[:,[0,2]]],1)
    torch.testing.assert_close(p.model(x),original.tail(h))


@pytest.mark.parametrize('before,after',[(4,8),(8,4)])
def test_exported_graph_supports_width_and_keeps_input_guards(before,after):
    p=make_width_pruner(WidthSiblings(before,after),torch.randn(2,6),graph_builder_cls=dp.DynamoGraphBuilder,
                  dynamic_shapes=({0:torch.export.Dim.AUTO},))
    [group]=additions(p)
    group.prune()
    assert p.model(torch.randn(3,6)).shape==(3,3)
    with pytest.raises((RuntimeError,AssertionError)):
        p.model(torch.randn(3,7))


def test_multi_operand_sum_has_one_coordinated_plan():
    class Three(WidthSiblings):
        def __init__(self):
            super().__init__();self.third=nn.Linear(4,8)
        def forward(self,x):
            h=self.stem(x)
            return self.tail(self.f(h)+self.g(h)+self.third(h))
    p=make_width_pruner(Three(),torch.randn(2,6))
    [group]=additions(p)
    plan=group.root_spec.plan_width(p.width_importance)
    assert {'f','g','third'} <= {a.module for a in plan.actions}
    group.prune()
    assert not hasattr(p.model,'third')
    assert p.model(torch.randn(3,6)).shape==(3,3)


def test_grouped_conv_budget_preserves_groups_and_batchnorm():
    class Grouped(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem=nn.Conv2d(6,4,1)
            self.f=nn.Sequential(nn.Conv2d(4,8,1,groups=2),nn.BatchNorm2d(8),nn.ReLU())
            self.g=nn.Sequential(nn.Conv2d(4,8,1,groups=2),nn.BatchNorm2d(8),nn.ReLU())
            self.tail=nn.Conv2d(8,3,1)
        def forward(self,x):
            h=self.stem(x);return self.tail(self.f(h)+self.g(h))
    original=Grouped().eval();p=make_width_pruner(copy.deepcopy(original),torch.randn(2,6,5,5))
    [group]=additions(p)
    plan=group.root_spec.plan_width(p.width_importance)
    assert plan.removed==(1,3,5,7)
    group.prune()
    original.tail.weight=nn.Parameter(original.tail.weight[:,list(plan.kept)].clone())
    x=torch.randn(3,6,5,5)
    torch.testing.assert_close(p.model(x),original.tail(original.stem(x)))


def test_expansion_into_concat_preserves_other_arm():
    class CatOut(WidthSiblings):
        def __init__(self):
            super().__init__();self.side=nn.Linear(6,2);self.tail=nn.Linear(10,3)
        def forward(self,x):
            h=self.stem(x);z=self.f(h)+self.g(h)
            return self.tail(torch.cat([self.side(x),z],1))
    original=CatOut().eval();p=make_width_pruner(copy.deepcopy(original),torch.randn(2,6))
    [group]=additions(p)
    plan=group.root_spec.plan_width(p.width_importance)
    keep=[0,1]+[2+i for i in plan.kept]
    original.tail.weight=nn.Parameter(original.tail.weight[:,keep].clone())
    group.prune()
    x=torch.randn(3,6)
    torch.testing.assert_close(p.model(x),original.tail(torch.cat([original.side(x),original.stem(x)],1)))


def test_two_groups_require_rediscovery_between_width_edits():
    class Two(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem=nn.Linear(6,4);self.f=nn.Linear(4,8);self.g=nn.Linear(4,8)
            self.mid=nn.Linear(8,4);self.h=nn.Linear(4,8);self.k=nn.Linear(4,8);self.tail=nn.Linear(8,3)
        def forward(self,x):
            x=self.stem(x);x=self.mid(self.f(x)+self.g(x))
            return self.tail(self.h(x)+self.k(x))
    p=make_width_pruner(Two(),torch.randn(2,6))
    first,second=additions(p)
    first.prune()
    with pytest.raises(StalePruningDecision,match='Stale addition group'):
        second.prune()
    [second]=additions(p)
    second.prune()
    assert p.model(torch.randn(3,6)).shape==(3,3)


def test_failure_after_module_deletion_restores_graph_and_allows_retry(monkeypatch):
    x = torch.randn(2, 6)
    p = make_width_pruner(WidthSiblings(), x)
    [group] = additions(p)
    expected = p.model(x).detach().clone()
    parameters = dict(p.model.named_parameters())
    version = p.graph_version
    rewire = p._graph_builder.fx_rewire_and_delete

    def fail_after_delete(*args, **kwargs):
        rewire(*args, **kwargs)
        assert not hasattr(p.model, 'f')
        raise RuntimeError('injected failure after deletion')

    with monkeypatch.context() as patch:
        patch.setattr(p._graph_builder, 'fx_rewire_and_delete', fail_after_delete)
        with pytest.raises(RuntimeError, match='after deletion'):
            group.prune()
    assert p.graph_version == version
    assert dict(p.model.named_parameters()) == parameters
    torch.testing.assert_close(p.model(x), expected)
    [retry] = additions(p)
    retry.prune()
    assert p.model(x).shape == (2, 3)


@pytest.mark.parametrize('case', ['spatial', 'public_input', 'shared', 'shared_buffer', 'reused', 'group_budget'])
def test_unsafe_width_alignment_is_rejected_without_claiming_branches(case):
    model = WidthSiblings(conv=case in ('spatial', 'group_budget'))
    x = torch.randn(2, 6, 5, 5) if case in ('spatial', 'group_budget') else torch.randn(2, 6)
    if case == 'spatial':
        model.f.stride = model.g.stride = (2, 2)
    elif case == 'public_input':
        model = WidthSiblings(8, 4)
        model.stem = nn.Identity()
        x = torch.randn(2, 8)
    elif case == 'shared':
        model.g.weight = model.f.weight
    elif case == 'shared_buffer':
        model.f = nn.Sequential(model.f, nn.BatchNorm1d(8))
        model.g = nn.Sequential(model.g, nn.BatchNorm1d(8))
        model.g[1].running_mean = model.f[1].running_mean
    elif case == 'reused':
        model.g = model.f
    else:
        model.stem = nn.Conv2d(6, 6, 1)
        model.f = nn.Sequential(nn.Conv2d(6, 4, 1), nn.Conv2d(4, 8, 1, groups=4))
        model.g = copy.deepcopy(model.f)
    p = make_width_pruner(model, x)
    state = copy.deepcopy(p.model.state_dict())
    assert not additions(p)
    assert p.addition_diagnostics
    for name, parameter in p.model.state_dict().items():
        torch.testing.assert_close(parameter, state[name])


@pytest.mark.parametrize('before,after', [(4, 8), (8, 4)])
@pytest.mark.parametrize('layout', ['bsc', 'conv3d'])
def test_other_supported_layouts_match_reference(before, after, layout):
    model = WidthSiblings(before, after)
    if layout == 'conv3d':
        for name in ('stem', 'f', 'g', 'tail'):
            layer = getattr(model, name)
            setattr(model, name, nn.Conv3d(layer.in_features, layer.out_features, 1))
    x = torch.randn(2, 3, 6) if layout == 'bsc' else torch.randn(2, 6, 2, 3, 3)
    original = copy.deepcopy(model).eval()
    p = make_width_pruner(model, x)
    [group] = additions(p)
    plan = group.root_spec.plan_width(p.width_importance)
    if before < after:
        original.tail.weight = nn.Parameter(original.tail.weight[:, list(plan.kept)].clone())
    else:
        original.stem.weight = nn.Parameter(original.stem.weight[list(plan.kept)].clone())
        original.stem.bias = nn.Parameter(original.stem.bias[list(plan.kept)].clone())
    group.prune()
    torch.testing.assert_close(p.model(x), original.tail(original.stem(x)))


def test_motivating_64_to_256_group_aligns_width():
    depth = dp.AggregateDepthImportance(tp.importance.GroupMagnitudeImportance(
        p=1, group_reduction='sum', normalizer=None))
    p = make_width_pruner(WidthSiblings(64, 256), torch.randn(2, 6), depth_importance=depth)
    [group] = additions(p)
    assert depth.score_group(group) < float('inf')
    plan = p._addition_state.width_plans[group.root_spec.spec.add_node]
    assert len(plan.removed) == 192
    assert len(plan.kept) == 64
    group.prune()
    assert p.model.tail.in_features == 64
    assert p.model(torch.randn(3, 6)).shape == (3, 3)
