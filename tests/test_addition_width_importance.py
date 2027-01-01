"""Independent analytical checks for the combined width and depth score."""
import copy

import pytest
import torch
from torch import nn
import torch_pruning as tp

import depth_pruning as dp
from tests.helpers.models import WidthSiblings
from tests.helpers.pruners import FixedWidth, additions, make_width_pruner
from depth_pruning.pruning.importance.numerics import reduce_depth_taylor


@pytest.mark.parametrize('before,after',[(4,8),(8,4)])
@pytest.mark.parametrize('conv',[False,True])
@pytest.mark.parametrize('multivariable',[False,True])
def test_taylor_equals_aligned_delta_plus_nonoverlapping_width(before,after,conv,multivariable):
    torch.manual_seed(21)
    model=WidthSiblings(before,after,conv=conv).eval()
    original=copy.deepcopy(model)
    x=torch.randn(2,6,3,3) if conv else torch.randn(2,6)
    depth=dp.DepthActivationImportance(width_scorer=FixedWidth(),multivariable=multivariable)
    p=make_width_pruner(model,x,depth_importance=depth)
    [group]=additions(p)
    state=copy.deepcopy(p.model.state_dict())
    def calibrate(m):
        m(x.detach().requires_grad_(True)).sum().backward()
    p.calibrate(calibrate)
    h=original.stem(x);z=original.f(h)+original.g(h)
    grad=torch.autograd.grad(original.tail(z).sum(),z)[0]
    keep,remove=[0,2,4,6],[1,3,5,7]
    if before<after:
        delta=(z[:,keep]-h)*grad[:,keep]
        width=z[:,remove]*grad[:,remove]
        expected=reduce_depth_taylor(delta,multivariable=multivariable)+reduce_depth_taylor(width,multivariable=multivariable)
    else:
        expected=reduce_depth_taylor((z-h[:,keep])*grad,multivariable=multivariable)
    assert depth.score_group(group)==pytest.approx(float(expected.detach()),rel=1e-5,abs=1e-5)
    for key,value in p.model.state_dict().items():
        torch.testing.assert_close(value,state[key])


def test_contraction_counts_external_side_cost_once():
    torch.manual_seed(32)
    original=WidthSiblings(8,4,side=True).eval()
    x=torch.randn(2,6)
    depth=dp.DepthActivationImportance(width_scorer=FixedWidth())
    p=make_width_pruner(copy.deepcopy(original),x,depth_importance=depth)
    [group]=additions(p)
    p.calibrate(lambda m:sum(y.sum() for y in m(x.detach().requires_grad_(True))).backward())
    h=original.stem(x);z=original.f(h)+original.g(h)
    gz=torch.autograd.grad(original.tail(z).sum(),z)[0]
    side_input=h.detach().requires_grad_(True)
    gs=torch.autograd.grad(original.side(side_input).sum(),side_input)[0]
    expected=((z-h[:,[0,2,4,6]])*gz).abs().sum()+(h[:,[1,3,5,7]]*gs[:,[1,3,5,7]]).abs().sum()
    assert depth.score_group(group)==pytest.approx(float(expected.detach()),rel=1e-5)


@pytest.mark.parametrize('before,after',[(4,8),(8,4)])
def test_aggregate_counts_parameter_union(before,after):
    original=WidthSiblings(before,after).eval()
    depth=dp.AggregateDepthImportance(tp.importance.GroupMagnitudeImportance(p=2, group_reduction='sum', normalizer=None))
    p=make_width_pruner(copy.deepcopy(original),torch.randn(2,6),depth_importance=depth)
    [group]=additions(p)
    expected=sum(float(w.detach().square().sum()) for m in (original.f,original.g) for w in m.parameters())
    if before<after:
        expected+=float(original.tail.weight.detach()[:,[1,3,5,7]].square().sum())
    else:
        expected+=float(original.stem.weight.detach()[[1,3,5,7]].square().sum()+original.stem.bias.detach()[[1,3,5,7]].square().sum())
    assert depth.score_group(group)==pytest.approx(expected,rel=1e-5)


def test_activation_width_selection_uses_two_passes_and_frozen_indices():
    width=dp.WidthActivationImportance();depth=dp.DepthActivationImportance(width_scorer=width)
    x=torch.randn(2,6)
    p=make_width_pruner(WidthSiblings(),x,width_importance=width,depth_importance=depth)
    [group]=additions(p);calls=[]
    def calibrate(m):
        calls.append(1);m(x.detach().requires_grad_(True)).square().sum().backward()
    p.calibrate(calibrate)
    assert len(calls)==2
    assert depth.score_group(group)<float('inf')
    plan=p._addition_state.width_plans[group.root_spec.spec.add_node]
    weight=p.model.tail.weight.detach().clone()
    width.scores.clear();width.scores_in.clear()
    group.prune()
    torch.testing.assert_close(p.model.tail.weight,weight[:,list(plan.kept)])


def test_angular_cannot_silently_ignore_width_cost():
    depth=dp.DepthAngularImportance()
    p=make_width_pruner(WidthSiblings(),torch.randn(2,6),depth_importance=depth)
    [group]=additions(p)
    p.calibrate(lambda m:m(torch.randn(2,6)))
    assert depth.score_group(group)==float('inf')


def test_large_width_cost_changes_ranking_even_with_zero_bypass_delta():
    class Ranking(nn.Module):
        def __init__(self):
            super().__init__()
            self.wide = WidthSiblings()
            self.cheap = nn.Linear(6, 6, bias=False)
            with torch.no_grad():
                self.wide.stem.weight.fill_(1)
                self.wide.stem.bias.zero_()
                self.wide.f.weight.fill_(0.25)
                self.wide.f.bias.zero_()
                self.wide.g.weight.zero_()
                self.wide.g.bias.zero_()
                self.wide.tail.weight.fill_(1)
                self.cheap.weight.fill_(0.01)

        def forward(self, x):
            return self.wide(x), x + self.cheap(x)

    x = torch.ones(2, 6)
    depth = dp.DepthActivationImportance(width_scorer=FixedWidth())
    p = make_width_pruner(Ranking(), x, depth_importance=depth)
    groups = additions(p)
    wide = next(g for g in groups if g.is_dimension_changing)
    cheap = next(g for g in groups if not g.is_dimension_changing)
    p.calibrate(lambda m: sum(y.sum() for y in m(x.requires_grad_())).backward())
    assert depth.scores[wide.root_spec.measurement_key] == pytest.approx(0)
    assert depth.score_group(wide) > depth.score_group(cheap) > 0
    depth.calibration_result.channel_scores_in.pop(id(p.model.wide.tail))
    with pytest.raises(ValueError, match="reads activation gradients, and some are missing"):
        depth.score_group(wide)


def test_expansion_counts_fanout_cost_before_opposing_gradients_cancel():
    class Fanout(WidthSiblings):
        def __init__(self):
            super().__init__()
            self.other = nn.Linear(8, 3, bias=False)
            with torch.no_grad():
                self.other.weight.copy_(-self.tail.weight)

        def forward(self, x):
            h = self.stem(x)
            z = self.f(h) + self.g(h)
            return self.tail(z), self.other(z)

    original = Fanout().eval()
    x = torch.randn(2, 6)
    depth = dp.DepthActivationImportance(width_scorer=FixedWidth())
    p = make_width_pruner(copy.deepcopy(original), x, depth_importance=depth)
    [group] = additions(p)
    p.calibrate(lambda m: sum(y.sum() for y in m(x.requires_grad_())).backward())
    h = original.stem(x)
    z = original.f(h) + original.g(h)
    gradient = original.tail.weight.sum(0)
    expected = 2 * (z[:, [1, 3, 5, 7]] * gradient[[1, 3, 5, 7]]).abs().sum()
    assert depth.scores[group.root_spec.measurement_key] == pytest.approx(0, abs=1e-6)
    assert depth.score_group(group) == pytest.approx(float(expected.detach()), rel=1e-5)
    assert depth.score_group(group) > 0


@pytest.mark.parametrize('before,after', [(4, 8), (8, 4)])
def test_weight_taylor_and_parameter_reduction_include_external_slices(before, after):
    depth = dp.AggregateDepthImportance(tp.importance.GroupTaylorImportance(
        group_reduction='sum', normalizer=None))
    p = make_width_pruner(WidthSiblings(before, after), torch.randn(2, 6), depth_importance=depth)
    [group] = additions(p)
    for parameter in p.model.parameters():
        parameter.grad = torch.arange(1, parameter.numel() + 1).reshape_as(parameter).float()
    removed = [1, 3, 5, 7]
    slices = [(parameter, parameter.grad) for module in (p.model.f, p.model.g)
              for parameter in module.parameters()]
    if before < after:
        parameter = p.model.tail.weight
        slices.append((parameter[:, removed], parameter.grad[:, removed]))
    else:
        slices.extend((parameter[removed], parameter.grad[removed])
                      for parameter in p.model.stem.parameters())
    expected = sum(float((parameter.detach() * gradient).abs().sum())
                   for parameter, gradient in slices)
    removed_count = sum(parameter.numel() for parameter, _ in slices)
    before_count = sum(parameter.numel() for parameter in p.model.parameters())
    assert depth.score_group(group) == pytest.approx(expected, rel=1e-5)
    group.prune()
    assert before_count - sum(parameter.numel() for parameter in p.model.parameters()) == removed_count


def test_post_add_relu_is_the_scored_endpoint():
    original = WidthSiblings(post=True).eval()
    x = torch.randn(2, 6)
    depth = dp.DepthActivationImportance(width_scorer=FixedWidth())
    p = make_width_pruner(copy.deepcopy(original), x, depth_importance=depth)
    [group] = additions(p)
    p.calibrate(lambda m: m(x.requires_grad_()).sum().backward())
    h = original.stem(x)
    z = original.post(original.f(h) + original.g(h))
    grad = original.tail.weight.sum(0)
    expected = ((z[:, [0, 2, 4, 6]] - h) * grad[[0, 2, 4, 6]]).abs().sum()
    expected += (z[:, [1, 3, 5, 7]] * grad[[1, 3, 5, 7]]).abs().sum()
    assert group.root_spec.spec.end_node == 'post'
    assert depth.score_group(group) == pytest.approx(float(expected.detach()), rel=1e-5)


def test_missing_width_gradients_raise_and_do_not_mutate():
    depth = dp.AggregateDepthImportance()
    p = make_width_pruner(WidthSiblings(), torch.randn(2, 6), depth_importance=depth,
                    width_importance=tp.importance.GroupTaylorImportance())
    [group] = additions(p)
    state = copy.deepcopy(p.model.state_dict())
    for call in (lambda: depth.score_group(group), group.prune, p.step):
        with pytest.raises(ValueError, match='The width scorer reads weight gradients'):
            call()
    for name, parameter in p.model.state_dict().items():
        torch.testing.assert_close(parameter, state[name])
    p.model(torch.randn(2, 6)).sum().backward()
    assert depth.score_group(group) < float('inf')
    group.prune()
    assert depth.score_group(group) == float('inf')
    assert 'Stale addition group' in group.unsupported_reason


def test_unsupported_parameter_formula_does_not_request_width_scores():
    with pytest.warns(UserWarning):
        depth = dp.AggregateDepthImportance(FixedWidth())

    def unexpected_width(*args):
        raise AssertionError('An unsupported formula must not select width channels')

    p = make_width_pruner(WidthSiblings(), torch.randn(2, 6), depth_importance=depth,
                    width_importance=unexpected_width)
    [group] = additions(p)
    assert depth.score_group(group) == float('inf')
    assert 'slice-cost contract' in group.unsupported_reason
    assert p._addition_state.width_plans == {}
