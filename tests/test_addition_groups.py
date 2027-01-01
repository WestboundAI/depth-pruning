"""Standard addition discovery and exact replacement behavior."""
import copy

import pytest
import torch
from torch import nn
from torch.nn import functional as F

import depth_pruning as dp
from depth_pruning.graph.addition.discovery import discover_addition_groups
from tests.helpers.models import AdditionBlock
from tests.helpers.pruners import additions


@pytest.mark.parametrize('kind', ['identity','projection','norm','scale','gate','weighted','method','inplace','functional'])
def test_pattern_prune_and_dynamic_batch(kind):
    model = AdditionBlock(kind).eval()
    reference = copy.deepcopy(model)
    pruner = dp.DepthPruner(model, torch.randn(2,4))
    groups = additions(pruner)
    assert len(groups) == 1, pruner.addition_diagnostics
    group = groups[0]
    if kind in ('projection','gate'):
        assert 'p' in group.root_spec.claimed_names or 'gate.0' in group.root_spec.claimed_names
    group.prune()
    for batch in (1, 5):
        x = torch.randn(batch,4,requires_grad=True)
        actual = pruner.model(x)
        expected = reference.replacement(x)
        torch.testing.assert_close(actual,expected)
        torch.testing.assert_close(torch.autograd.grad(actual.sum(), x)[0],
                                   torch.autograd.grad(expected.sum(), x)[0])
    assert pruner._graph_builder._dep_graph is None


class Siblings(nn.Module):
    def __init__(self, reverse=False):
        super().__init__()
        self.a=nn.Sequential(nn.Linear(4,5),nn.ReLU(),nn.Linear(5,4))
        self.b=copy.deepcopy(self.a)
        self.reverse=reverse
    def forward(self,x):
        return self.b(x)+self.a(x) if self.reverse else self.a(x)+self.b(x)


@pytest.mark.parametrize('reverse',[False,True])
def test_siblings_remove_both_paths(reverse):
    pruner=dp.DepthPruner(Siblings(reverse),torch.randn(2,4))
    [group]=additions(pruner)
    assert group.root_spec.spec.rule=='siblings'
    group.prune()
    x=torch.randn(3,4)
    torch.testing.assert_close(pruner.model(x),x)
    assert not list(pruner.model.parameters())


class Nested(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm=nn.LayerNorm(4)
        self.f=nn.Linear(4,4)
    def forward(self,x):
        return x+self.f(x+self.norm(x))


def test_minimality_uses_one_addition_pipeline():
    standard=dp.DepthPruner(Nested(),torch.randn(2,4))
    [inner]=additions(standard)
    assert inner.root_spec.spec.member_modules==('norm',)
    inner.prune()
    [outer]=additions(standard)
    assert outer.label=='addition[f]'
    outer.prune()
    assert not list(standard.model.parameters())


def test_projection_is_owned_but_not_deleted_or_scored():
    p=dp.DepthPruner(AdditionBlock('projection'),torch.randn(2,4))
    [g]=additions(p)
    assert 'p' in g.root_spec.claimed_names and 'p' not in g.root_spec.member_names
    retained={id(x) for x in p.model.p.parameters()}
    assert not retained.intersection(id(x) for x in g.root_spec.member_parameters())
    assert len(dp.discover_pruning_groups(p))==1
    g.prune()
    assert retained=={id(x) for x in p.model.p.parameters()}


@pytest.mark.parametrize('functional',[False,True])
def test_owned_post_add_tail_matches_module_policy(functional):
    class Tail(nn.Module):
        def __init__(self):
            super().__init__()
            self.f=nn.Linear(4,4)
            self.relu=nn.ReLU()
        def forward(self,x):
            y=x+self.f(x)
            return F.relu(y) if functional else self.relu(y)
    p=dp.DepthPruner(nn.Sequential(Tail()),torch.randn(2,4))
    [g]=additions(p)
    assert g.root_spec.spec.end_node!=g.root_spec.spec.add_node
    g.prune()
    x=torch.randn(2,4)
    torch.testing.assert_close(p.model(x),x)


@pytest.mark.parametrize('factory,count', [('resnet50',16),('mobilenet_v2',10),('mobilenet_v3_large',10),('mobilenet_v3_small',6)])
def test_vision_model_counts(factory,count):
    models=pytest.importorskip('torchvision.models')
    model=getattr(models,factory)(weights=None).eval()
    p=dp.DepthPruner(model,torch.randn(1,3,64,64))
    assert len(dp.AdditionRootSpec.discover(p))==count, p.addition_diagnostics
    assert p._graph_builder._dep_graph is None


def test_explicit_tail_boundary():
    class Unscoped(nn.Module):
        def __init__(self):
            super().__init__()
            self.f = nn.Linear(4, 4)
        def forward(self, x):
            return torch.relu(x + self.f(x))
    policy = dp.AdditionPolicy.standard().with_boundary('add', 'relu')
    p = dp.DepthPruner(Unscoped(), torch.randn(2, 4), addition_policy=policy)
    [group] = additions(p)
    assert group.root_spec.spec.end_node == 'relu'
    group.prune()
    x = -torch.ones(2, 4)
    torch.testing.assert_close(p.model(x), x)


def test_pooling_shortcut_keeps_its_complete_adapter():
    class PoolShortcut(nn.Module):
        def __init__(self):
            super().__init__()
            self.pool = nn.AvgPool2d(2, 2)
            self.f = nn.Conv2d(3, 3, 2, stride=2)
        def forward(self, x):
            return self.pool(x) + self.f(x)
    model = PoolShortcut().eval()
    p = dp.DepthPruner(model, torch.randn(1, 3, 8, 8))
    [group] = additions(p)
    assert group.root_spec.spec.replacement.node == 'pool'
    group.prune()
    for size in (8, 9):
        x = torch.randn(2, 3, size, size)
        torch.testing.assert_close(p.model(x), model.pool(x))


@pytest.mark.parametrize('functional_conv', [False, True])
def test_graph_anchored_parameter_branch(functional_conv):
    class Parameters(nn.Module):
        def __init__(self):
            super().__init__()
            self.pre = nn.Conv2d(3, 4, 1)
            self.weight = nn.Parameter(torch.randn(4, 4, 1, 1) if functional_conv else torch.ones(4, 1, 1))
        def forward(self, x):
            h = self.pre(x)
            branch = F.conv2d(h, self.weight) if functional_conv else h * self.weight
            return h + branch
    model = Parameters().eval()
    p = dp.DepthPruner(model, torch.randn(2, 3, 8, 8))
    [root] = dp.AdditionRootSpec.discover(p)
    assert root.get_module() is None
    assert root.member_parameters() == [model.weight]
    from depth_pruning.pruning.group import PruningGroup
    PruningGroup(p, root).prune()
    x = torch.randn(1, 3, 10, 10)
    torch.testing.assert_close(p.model(x), model.pre(x))
