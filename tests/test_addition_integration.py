"""Scores, extension interfaces, and repeated pruning use the same spec."""
import math

import pytest
import torch
from torch import nn
import torch_pruning as tp

import depth_pruning as dp
from depth_pruning.graph.addition import Operation, StorageEffects
from depth_pruning.graph.addition.spec import TensorContract
from tests.helpers.models import AdditionBlock
from tests.helpers.pruners import additions
from tests.helpers.qwen import tiny_qwen3


@pytest.mark.parametrize('kind',['projection','weighted','norm','functional'])
def test_taylor_uses_actual_replacement(kind):
    torch.manual_seed(4)
    model=AdditionBlock(kind).eval()
    x=torch.randn(2,4,requires_grad=True)
    output=model(x)
    gradient=torch.autograd.grad(output.square().sum(),output)[0]
    expected=float(((output.detach()-model.replacement(x).detach())*gradient).abs().sum())
    scorer=dp.DepthActivationImportance()
    p=dp.DepthPruner(model,x,depth_importance=scorer)
    [g]=additions(p)
    p.calibrate(lambda m: m(x).square().sum().backward())
    assert scorer.score_group(g)==pytest.approx(expected,rel=1e-5,abs=1e-5)
    assert p._graph_builder._dep_graph is None
    g.prune()
    with pytest.raises(ValueError, match="not calibrated for this graph"):
        scorer.score_group(g)


def test_angular_uses_weighted_replacement():
    model=AdditionBlock('weighted').eval()
    x=torch.randn(2,4)
    scorer=dp.DepthAngularImportance()
    p=dp.DepthPruner(model,x,depth_importance=scorer)
    [g]=additions(p)
    expected=float(scorer.angular_distance(2*x,model(x)))
    p.calibrate(lambda m:m(x))
    assert scorer.score_group(g)==pytest.approx(expected)


class LegacyScorer(dp.DepthImportance):
    supports_residual_groups=True
    def __init__(self):
        self.seen=[]
    def score_group(self,group):
        self.seen.append(group)
        raise AssertionError("An unmigrated scorer must not receive addition groups")


def test_unmigrated_scorer_requires_explicit_addition_capability():
    scorer = LegacyScorer()
    with pytest.raises(ValueError, match="supports_addition_groups"):
        dp.DepthPruner(AdditionBlock('projection'), torch.randn(2, 4), depth_importance=scorer)
    assert not scorer.seen


@pytest.mark.parametrize('kind', ['identity', 'projection', 'weighted', 'norm', 'functional'])
def test_one_root_and_spec_interface_for_custom_scorers(kind):
    class AdditionScorer(dp.DepthImportance):
        supports_addition_groups = True

        def score_group(self, group):
            assert type(group.root_spec) is dp.AdditionRootSpec
            assert isinstance(group.root_spec.spec, dp.AdditionGroupSpec)
            return len(group.root_spec.spec.removable_nodes)

    p = dp.DepthPruner(AdditionBlock(kind), torch.randn(2, 4), depth_importance=AdditionScorer())
    [group] = additions(p)
    assert group.label.startswith('addition[')
    assert p.depth_importance.score_group(group) > 0


def test_retired_discovery_modules_and_interfaces_are_absent():
    import importlib.util

    assert importlib.util.find_spec('depth_pruning.graph.residual') is None
    assert importlib.util.find_spec('depth_pruning.graph.addition.legacy') is None
    assert not hasattr(dp, 'ResidualRootSpec')
    assert not hasattr(dp.AdditionPolicy, 'legacy')


def test_inlined_post_add_norm_uses_shared_tail_analysis():
    class InlinedNorm(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(4))

        def forward(self, x):
            return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * self.weight

    class PostNorm(nn.Module):
        def __init__(self):
            super().__init__()
            self.f = nn.Linear(4, 4)
            self.norm = InlinedNorm()

        def forward(self, x):
            return self.norm(x + self.f(x))

    class InliningBuilder(dp.DynamoGraphBuilder):
        @property
        def _leaf_types(self):
            return tuple(t for t in super()._leaf_types if t is not InlinedNorm)

    x = torch.randn(2, 4)
    p = dp.DepthPruner(nn.Sequential(PostNorm()).eval(), x,
                       graph_builder_cls=InliningBuilder,
                       norm_types=dp.TORCH_NORMS | {InlinedNorm})
    groups = additions(p)
    assert len(groups) == 1, p.addition_diagnostics
    [group] = groups
    assert '0.norm' in group.root_spec.spec.member_scopes
    assert group.root_spec.spec.end_node != group.root_spec.spec.add_node
    group.prune()
    torch.testing.assert_close(p.model(x), x)


def test_aggregate_excludes_retained_projection():
    scorer=dp.AggregateDepthImportance(scorer=tp.importance.GroupMagnitudeImportance(p=2))
    p=dp.DepthPruner(AdditionBlock('projection'),torch.randn(2,4),depth_importance=scorer)
    [g]=additions(p)
    expected=sum(float(t.detach().square().sum()) for t in p.model.f.parameters())
    assert scorer.score_group(g)==pytest.approx(expected)


def test_parameter_free_norm_has_unsupported_parameter_score():
    class Norm(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm=nn.LayerNorm(4,elementwise_affine=False)
        def forward(self,x):
            return x+self.norm(x)
    p=dp.DepthPruner(Norm(),torch.randn(2,4))
    [g]=additions(p)
    assert math.isinf(p.depth_importance.score_group(g))
    assert 'no deleted parameters' in g.unsupported_reason


def test_multistep_keeps_neighbor_revalidation():
    p=dp.DepthPruner(nn.Sequential(AdditionBlock(),AdditionBlock()),torch.randn(2,4))
    groups=additions(p)
    assert len(groups)==2
    for g in groups:
        g.prune()
    x=torch.randn(3,4)
    torch.testing.assert_close(p.model(x),x)


@torch.fx.wrap
def custom_fused(x):
    return x.tanh()*2


class Fused(nn.Module):
    def forward(self,x):
        return x+custom_fused(x)


def fused_adapter(node,ctx):
    if node.op=='call_function' and node.target is custom_fused:
        return Operation('fused', contract=lambda n,c:c.contract(n.args[0]))


def test_registered_adapter_needs_no_consumer_changes():
    policy=dp.AdditionPolicy.standard().with_operation(fused_adapter)
    scorer=dp.DepthAngularImportance()
    p=dp.DepthPruner(Fused(),torch.randn(2,4),addition_policy=policy,depth_importance=scorer)
    [g]=additions(p)
    assert g.get_root_module() is None
    p.calibrate(lambda m:m(torch.randn(2,4)))
    assert math.isfinite(scorer.score_group(g))
    g.prune()
    x=torch.randn(2,4)
    torch.testing.assert_close(p.model(x),x)
    assert dp.AdditionPolicy.standard().operation_adapters==()


@torch.fx.wrap
def custom_alias(x):
    return x.view_as(x)


@pytest.mark.parametrize('mutate', [False, True])
def test_registered_storage_effects_participate_in_common_alias_checks(mutate):
    class AliasConsumer(nn.Module):
        def __init__(self):
            super().__init__()
            self.f = nn.Linear(4, 4)

        def forward(self, x):
            y = custom_alias(x + self.f(x))
            if mutate:
                y.relu_()
            return y

    def adapter(node, ctx):
        if node.op == 'call_function' and node.target is custom_alias:
            return Operation('structural',
                             contract=lambda n, c: c.contract(n.args[0]),
                             effects=lambda n, c: StorageEffects(aliases=(n.args[0],)))

    p = dp.DepthPruner(AliasConsumer(), torch.randn(2, 4),
                       addition_policy=dp.AdditionPolicy.standard().with_operation(adapter))
    groups = additions(p)
    if mutate:
        assert not groups
        assert any('observable downstream mutation' in r.reason for r in p.addition_diagnostics)
    else:
        [group] = groups
        group.prune()
        x = torch.randn(3, 4)
        torch.testing.assert_close(p.model(x), x)


def test_exported_qwen_rediscovery_and_pruning():
    model=tiny_qwen3(num_hidden_layers=2,head_dim=4,use_cache=False)
    ids=torch.randint(0,100,(1,8))
    p=dp.DepthPruner(model,ids,graph_builder_cls=dp.DynamoGraphBuilder,
        output_transform=lambda o:o.logits,excluded={'lm_head','embed_tokens'},depth_importance=dp.DepthAngularImportance())
    for count in (4,3,2):
        groups=additions(p)
        assert len(groups)==count,p.addition_diagnostics
        p.calibrate(lambda m:m(ids))
        assert all(math.isfinite(p.depth_importance.score_group(g)) for g in groups)
        groups[0].prune()
        assert p.model(ids).shape==(1,8,100)
        assert p._graph_builder._dep_graph is None


def test_qwen35_standard_policy_preserves_private_write_groups(qwen3_5):
    ref,ids,p=qwen3_5
    p.addition_policy=dp.AdditionPolicy.standard()
    groups=additions(p)
    assert len(groups)==8,p.addition_diagnostics
    assert any(g.root_spec.spec.mutation_nodes for g in groups)
    def forward(model):
        model.get_submodule('model.embed_tokens').weight.requires_grad_(True)
        model(ids).square().mean().backward()
    p.calibrate(forward)
    assert all(math.isfinite(p.depth_importance.score_group(g)) for g in groups)
    groups[0].prune()
    assert len(additions(p))==7,p.addition_diagnostics
    assert p.model(ids).shape==(1,8,128)
    assert p._graph_builder._dep_graph is None


def test_resnet_projection_prune_matches_retained_adapter():
    import copy
    import types
    models = pytest.importorskip('torchvision.models')
    model = models.resnet50(weights=None).eval()
    reference = copy.deepcopy(model)
    def bypass(self, x):
        return self.downsample(x)
    reference.layer1[0].forward = types.MethodType(bypass, reference.layer1[0])
    p = dp.DepthPruner(model, torch.randn(1, 3, 64, 64))
    group = next(g for g in dp.AdditionRootSpec.discover(p)
                 if 'layer1.0.downsample.0' in g.claimed_names)
    from depth_pruning.pruning.group import PruningGroup
    PruningGroup(p, group).prune()
    with torch.no_grad():
        for size in (48, 64):
            x = torch.randn(1, 3, size, size)
            torch.testing.assert_close(p.model(x), reference(x))
    assert p.model.get_submodule('layer1.0.downsample.1') is model.layer1[0].downsample[1]
    assert p._graph_builder._dep_graph is None


def test_export_preserves_nonunit_add_coefficient():
    x = torch.randn(2, 4)
    model = AdditionBlock('weighted').eval()
    expected = model(x)
    p = dp.DepthPruner(model, x, graph_builder_cls=dp.DynamoGraphBuilder)
    torch.testing.assert_close(p.model(x), expected)
    [group] = additions(p)
    assert group.root_spec.spec.replacement.coefficient == 2
    group.prune()
    torch.testing.assert_close(p.model(x), 2 * x)
