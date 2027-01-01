"""Contract, exclusion and storage safety checks are independent of patterns."""
import pytest
import torch
from torch import nn

import depth_pruning as dp
from depth_pruning.graph.addition.adapters import call_effects
from depth_pruning.graph.addition.context import GraphContext
from depth_pruning.graph.addition.policy import AdditionPolicy
from depth_pruning.graph.addition.spec import promote_dtypes
from tests.helpers.models import AdditionBlock
from tests.helpers.pruners import additions


class AliasedWrite(nn.Module):
    def __init__(self, view=False):
        super().__init__()
        self.f=nn.Linear(4,4)
        self.view=view
    def forward(self,x):
        y=x+self.f(x)
        if self.view:
            y.view(-1).relu_()
        else:
            y.relu_()
        return x*2,y


@pytest.mark.parametrize('view',[False,True])
def test_replacement_does_not_introduce_writes_to_caller(view):
    p=dp.DepthPruner(AliasedWrite(view),torch.randn(2,4))
    assert not additions(p)
    assert any('alias' in r.reason for r in p.addition_diagnostics)


class FlattenedWrite(nn.Module):
    """``x + conv(x)`` reaches an in-place ReLU through a view of the sum."""
    def __init__(self, form):
        super().__init__()
        self.form=form
        self.conv=nn.Conv2d(4,4,1)
        self.act=nn.ReLU(inplace=True)
        self.fc=nn.Linear(64,2)
    def forward(self,x):
        y=x+self.conv(x)
        if self.form=='method':
            y=y.flatten(1)
        elif self.form=='flatten':
            y=torch.flatten(y,1)
        elif self.form=='reshape':
            y=torch.reshape(y,(y.shape[0],-1))
        else:
            y=torch.transpose(y,2,3).reshape(y.shape[0],-1)
        return self.fc(self.act(y))


@pytest.mark.parametrize('form',['method','flatten','reshape','transpose'])
def test_function_form_views_alias_their_input(form):
    # Without the branch, the in-place ReLU would write into the caller's x.
    p=dp.DepthPruner(FlattenedWrite(form),torch.randn(2,4,4,4),excluded={'fc'})
    assert not additions(p)
    assert any('alias' in r.reason for r in p.addition_diagnostics)


class Expansion(nn.Module):
    def __init__(self):
        super().__init__()
        self.a=nn.Linear(4,4)
        self.b=nn.Linear(4,4)
    def forward(self,x,reference):
        return self.a(x).expand(-1,reference.shape[1],-1)+self.b(x).expand(-1,reference.shape[1],-1)


def test_example_singleton_does_not_prove_dynamic_compatibility():
    p=dp.DepthPruner(Expansion(),(torch.randn(2,1,4),torch.randn(2,1,4)))
    assert not additions(p)
    assert any('shape' in r.reason for r in p.addition_diagnostics)


@pytest.mark.parametrize('instance',[False,True])
def test_functional_parameter_owner_exclusion(instance):
    model=AdditionBlock('functional')
    p=dp.DepthPruner(model,torch.randn(2,4),excluded={model.p if instance else 'p'})
    assert not additions(p)
    assert any('excluded' in r.reason for r in p.addition_diagnostics)


def test_excluded_projection_can_survive():
    model=AdditionBlock('projection')
    p=dp.DepthPruner(model,torch.randn(2,4),excluded={model.p})
    [g]=additions(p)
    g.prune()
    assert p.model.p is model.p


def test_excluded_classifier_does_not_block_upstream_pruning():
    model=nn.Sequential(AdditionBlock(),nn.Linear(4,2))
    p=dp.DepthPruner(model,torch.randn(2,4),excluded={model[1]})
    [g]=additions(p)
    g.prune()
    x=torch.randn(3,4)
    torch.testing.assert_close(p.model(x),model[1](x))


def test_parent_exclusion():
    model=nn.Sequential(AdditionBlock())
    p=dp.DepthPruner(model,torch.randn(2,4),excluded={model[0]})
    assert not additions(p)


def test_override_cannot_waive_incompatible_shape():
    p=dp.DepthPruner(AdditionBlock('projection'),torch.randn(2,4),
                    addition_policy=dp.AdditionPolicy.standard().with_override('add','x'))
    assert not additions(p)
    assert any('shape' in r.reason for r in p.addition_diagnostics)


def test_later_input_write_cannot_change_previously_fresh_output():
    class LaterWrite(nn.Module):
        def __init__(self):
            super().__init__()
            self.f=nn.Linear(4,4)
        def forward(self,x):
            y=x+self.f(x)
            x.mul_(2)
            return y
    p=dp.DepthPruner(LaterWrite(),torch.randn(2,4))
    assert not additions(p)
    assert any('later retained-input' in r.reason for r in p.addition_diagnostics)


def test_shared_module_invocation_is_not_offered_as_a_transform():
    class Shared(nn.Module):
        def __init__(self):
            super().__init__()
            self.f=nn.Linear(4,4)
        def forward(self,x):
            return x+self.f(x),self.f(x*2)
    p=dp.DepthPruner(Shared(),torch.randn(2,4))
    [g]=additions(p)
    assert len(dp.discover_pruning_groups(p))==1
    assert not g.root_spec.member_parameters()
    f=p.model.f
    g.prune()
    x=torch.randn(2,4)
    torch.testing.assert_close(p.model(x)[0],x)
    torch.testing.assert_close(p.model(x)[1],f(x*2))


def test_stale_width_metadata_does_not_authorize_a_bypass():
    p=dp.DepthPruner(AdditionBlock(),torch.randn(2,4))
    [g]=additions(p)
    p.model.f.add_module('2',nn.Linear(6,8))
    p._graph_builder.build()
    assert not dp.AdditionRootSpec.discover(p)
    with pytest.raises(RuntimeError,match='no longer matches'):
        g.prune()


def test_observed_dtype_does_not_prove_sibling_bypass():
    class Scales(nn.Module):
        def __init__(self):
            super().__init__()
            self.a=nn.Parameter(torch.ones(4))
            self.b=nn.Parameter(torch.ones(4))
        def forward(self,x):
            return self.a*x+self.b*x
    model=Scales()
    assert model(torch.ones(2,4,dtype=torch.float16)).dtype==torch.float32
    p=dp.DepthPruner(model,torch.ones(2,4,dtype=torch.float32))
    assert not additions(p)


def test_tied_parameter_survives_excluded_use_and_is_not_scored():
    class Tied(nn.Module):
        def __init__(self):
            super().__init__()
            self.f = nn.Linear(4, 4, bias=False)
            self.protected = nn.Linear(4, 4, bias=False)
            self.protected.weight = self.f.weight
        def forward(self, x):
            return x + self.f(x), self.protected(x * 2)
    model = Tied()
    weight = model.protected.weight
    p = dp.DepthPruner(model, torch.randn(2, 4), excluded={model.protected})
    [group] = additions(p)
    assert group.root_spec.member_parameters() == []
    group.prune()
    assert p.model.protected.weight is weight
    x = torch.randn(2, 4)
    torch.testing.assert_close(p.model(x)[0], x)
    torch.testing.assert_close(p.model(x)[1], model.protected(x * 2))


def test_inplace_add_to_private_skip_is_supported():
    class PrivateSkip(nn.Module):
        def __init__(self):
            super().__init__()
            self.pre = nn.Linear(4, 4)
            self.f = nn.Linear(4, 4)
        def forward(self, x):
            h = self.pre(x)
            return h.add_(self.f(h))
    model = PrivateSkip()
    p = dp.DepthPruner(model, torch.randn(2, 4))
    [root] = dp.AdditionRootSpec.discover(p)
    from depth_pruning.pruning.group import PruningGroup
    PruningGroup(p, root).prune()
    x = torch.randn(3, 4)
    torch.testing.assert_close(p.model(x), model.pre(x))


def test_promoted_dtypes_are_order_free_sets():
    x, y = ('input_dtype', 'x'), ('input_dtype', 'y')
    f16, f32 = torch.float16, torch.float32
    assert promote_dtypes(f16, f32) is f32
    assert promote_dtypes(x, x) == x
    assert promote_dtypes(x, f32) == promote_dtypes(f32, x) == ('promote', x, f32)
    # Nested promotions flatten, and their known dtypes reduce to one.
    assert promote_dtypes(promote_dtypes(f16, x), promote_dtypes(y, f32)) == ('promote', x, y, f32)
    assert promote_dtypes(promote_dtypes(x, y), x) == ('promote', x, y)
    ctx = GraphContext(torch.fx.symbolic_trace(nn.Identity()), AdditionPolicy.standard())
    ctx.type_constraints[x] = f16
    assert ctx.resolve_type(('promote', x, f32)) is f32
    assert ctx.resolve_type(('promote', x, y)) == ('promote', y, f16)


def _mixing(blocks):
    class Mixing(nn.Module):
        """Each block mixes a second input into the stream and reads the stream twice."""
        def forward(self, x, y):
            for _ in range(blocks):
                x = x + x * y
            return x
    gm = torch.fx.symbolic_trace(Mixing())
    ctx = GraphContext(gm, AdditionPolicy.standard(), example_inputs=(torch.randn(2, 4), torch.randn(2, 4)))
    [output] = gm.graph.find_nodes(op='output')
    return ctx, output.args[0]


def test_mixing_two_inputs_in_every_block_keeps_one_flat_dtype():
    mixed = ('promote', ('input_dtype', 'x'), ('input_dtype', 'y'))
    ctx, out = _mixing(3)
    assert ctx.values[out].dtype == mixed
    # Nested promotions doubled with each block here: 60 blocks never finished.
    ctx, out = _mixing(60)
    assert ctx.contract(out).dtype == mixed


class ScaledStream(nn.Module):
    """The stream's dtype is the input's promoted with a parameter's."""
    def __init__(self, commuted):
        super().__init__()
        self.commuted = commuted
        self.s = nn.Parameter(torch.ones(4))
        self.f = nn.Linear(4, 4)
    def forward(self, x):
        h = x * self.s
        if self.commuted:
            return h + (self.s * x) * self.f(h).sigmoid()
        return h + self.f(h)


@pytest.mark.parametrize('commuted', [False, True])
def test_a_stream_of_promoted_dtype_admits_its_bypass(commuted):
    p = dp.DepthPruner(ScaledStream(commuted), torch.randn(2, 4))
    [group] = additions(p)
    group.prune()
    x = torch.randn(3, 4)
    torch.testing.assert_close(p.model(x), x * p.model.s)


class CastBranch(nn.Module):
    """``h + cast(g(h))``: the sum takes the cast's dtype when it is wider."""
    def __init__(self, form):
        super().__init__()
        self.form = form
        self.f = nn.Linear(4, 4)
        self.g = nn.Linear(4, 4)
        self.register_buffer('ref', torch.ones(4, dtype=torch.float64))
    def forward(self, x):
        h = self.f(x)
        b = self.g(h)
        if self.form == 'type_as':
            b = b.type_as(self.ref)
        elif self.form == 'to_tensor':
            b = b.to(self.ref)
        elif self.form == 'to_device_dtype':
            b = b.to('cpu', torch.float64)
        elif self.form == 'to_computed':
            b = b.to(x.double().dtype)
        elif self.form == 'type_as_stream':
            b = b.type_as(h)
        return h + b


@pytest.mark.parametrize('form', ['type_as', 'to_tensor', 'to_device_dtype', 'to_computed'])
def test_a_cast_that_widens_the_sum_blocks_its_bypass(form):
    model = CastBranch(form)
    assert model(torch.randn(2, 4)).dtype == torch.float64
    p = dp.DepthPruner(model, torch.randn(2, 4))
    assert not additions(p)


def test_a_cast_to_the_stream_dtype_keeps_its_bypass():
    p = dp.DepthPruner(CastBranch('type_as_stream'), torch.randn(2, 4))
    [group] = additions(p)
    group.prune()
    x = torch.randn(3, 4)
    torch.testing.assert_close(p.model(x), p.model.f(x))


class WriteThroughCast(nn.Module):
    """An in-place write through a conversion that returns its input."""
    def __init__(self, cast):
        super().__init__()
        self.cast = cast
        self.f = nn.Linear(4, 4)
        self.g = nn.Linear(4, 4)
    def forward(self, x):
        h = self.f(x)
        y = h + self.g(h)
        converted = getattr(y, self.cast)(h) if self.cast in ('type_as', 'to') else getattr(y, self.cast)()
        converted.relu_()
        return h * 2, y


@pytest.mark.parametrize('cast', ['type_as', 'to', 'cpu', 'float'])
@pytest.mark.parametrize('builder', [dp.GraphBuilder, dp.DynamoGraphBuilder])
def test_a_write_through_a_conversion_reaches_its_input(cast, builder):
    model = WriteThroughCast(cast)
    assert (model(torch.randn(2, 4))[1] >= 0).all()
    p = dp.DepthPruner(model, torch.randn(2, 4), graph_builder_cls=builder)
    assert not additions(p)
    assert any('alias' in r.reason for r in p.addition_diagnostics)


class LateWriteThroughView(nn.Module):
    """``h`` changes after the addition. The sum doesn't, but without ``f`` it would be ``h`` itself."""
    def __init__(self, view):
        super().__init__()
        self.stem, self.f, self.head = nn.Linear(4, 4), nn.Linear(4, 4), nn.Linear(4, 4)
        self.view = view
    def forward(self, x):
        h = self.stem(x)
        y = h + self.f(h)
        written = self.view(h).mul_(0.5)
        return self.head(y), written.sum()


VIEWS = {
    'mT': lambda h: h.mT, 'T': lambda h: h[0].T, 'H': lambda h: h[0].H, 'mH': lambda h: h.mH, 'real': lambda h: h.real,
    'adjoint': lambda h: h.adjoint(), 'swapdims': lambda h: h.swapdims(1, 2), 'moveaxis': lambda h: torch.moveaxis(h, 1, 2),
    'ravel': lambda h: h.ravel(), 'broadcast_to': lambda h: h.broadcast_to(h.shape), 'conj': lambda h: h.conj(),
    'hsplit': lambda h: h.hsplit(2)[1], 'vsplit': lambda h: torch.vsplit(h, 2)[0], 'dsplit': lambda h: h.dsplit(2)[1],
    'einsum': lambda h: torch.einsum('nlc->ncl', h), 'einsum of a list': lambda h: torch.einsum('nlc->ncl', [h]),
    # These hand back their input itself, which PyTorch does not declare.
    'atleast_1d': torch.atleast_1d, 'atleast_2d': torch.atleast_2d, 'atleast_3d': torch.atleast_3d, 'plus': lambda h: +h,
    'sum_to_size': lambda h: h.sum_to_size(2, 4, 4), 'to_dense': lambda h: h.to_dense(),
    'dequantize': lambda h: h.dequantize(), 'conj_physical': lambda h: h.conj_physical(),
    'unsafe_chunk': lambda h: h.unsafe_chunk(2)[1], 'unsafe_split': lambda h: torch.unsafe_split(h, 2, 1)[0],
    'unsafe_split_with_sizes': lambda h: h.unsafe_split_with_sizes([1, 3], 1)[1],
    'linalg.diagonal': lambda h: torch.linalg.diagonal(h),
    # These take several tensors and hand back a list, in which each element holds its own one.
    'atleast_3d of two': lambda h: torch.atleast_3d(h.clone(), h)[1],
    'atleast_1d of a list': lambda h: torch.atleast_1d([h, h.clone()])[0],
    'broadcast_tensors': lambda h: torch.broadcast_tensors(h.clone(), h)[-1],
    'broadcast_tensors of one': lambda h: torch.broadcast_tensors(h, h)[0],
    'meshgrid': lambda h: torch.meshgrid(h.flatten(), h.new_ones(1), indexing='ij')[0],
    # These combine several tensors, but hand back a tensor given alone.
    'cartesian_prod': lambda h: torch.cartesian_prod(h.flatten()), 'chain_matmul': lambda h: torch.chain_matmul(h[0]),
}


def turned(t):
    return t.permute(0, 2, 1)


def handed_back(t, scale=1):
    return t if scale == 1 else t * scale


def second_of(first, second):
    return second


def with_a_copy(t):
    return {'copy': t.clone(), 'own': t}


def doubled(t):
    return t * 2


def halve(t):
    t.mul_(0.5)


for function in (turned, handed_back, second_of, with_a_copy, doubled, halve):
    torch.fx.wrap(function.__name__)  # a symbolic trace keeps each of them as one call
VIEWS |= {
    'a function that turns it': turned, 'a function that hands it back': handed_back,
    'a function that hands back its second input': lambda h: second_of(h.clone(), h),
    'a function that puts it in a dict': lambda h: with_a_copy(h)['own'],
}


@pytest.mark.parametrize('builder', [dp.GraphBuilder, dp.DynamoGraphBuilder])
@pytest.mark.parametrize('view', VIEWS)
def test_a_write_through_any_view_reaches_its_tensor(view, builder):
    p = dp.DepthPruner(LateWriteThroughView(VIEWS[view]), torch.randn(2, 4, 4), graph_builder_cls=builder)
    assert not additions(p)
    assert any('later retained-input write' in r.reason for r in p.addition_diagnostics)


class WriteInAFunction(nn.Module):
    """``halve`` changes what it gets. Without ``f`` that would be ``h`` itself."""
    def __init__(self, residual):
        super().__init__()
        self.stem, self.f, self.residual = nn.Linear(4, 4), nn.Linear(4, 4), residual
    def forward(self, x):
        h = torch.tanh(self.stem(x))
        y = h + self.f(h) if self.residual else self.f(h)
        halve(y)
        return torch.cat([y, h], 1)


@pytest.mark.parametrize('builder', [dp.GraphBuilder, dp.DynamoGraphBuilder])
@pytest.mark.parametrize('residual', [True, False])
def test_a_write_inside_a_function_reaches_its_input(residual, builder):
    p = dp.DepthPruner(WriteInAFunction(residual), torch.randn(2, 4), graph_builder_cls=builder, excluded={'stem'},
                       residual_groups=residual)
    if residual:
        assert not additions(p)
        assert any('observable downstream mutation' in r.reason for r in p.addition_diagnostics)
    else:
        [group] = dp.discover_pruning_groups(p)
        with pytest.raises(ValueError, match='observable downstream mutation'):
            group.prune()


def test_a_function_that_the_example_did_not_show_has_unknown_effects():
    class Model(nn.Module):
        def forward(self, x):
            return doubled(x)

    traced = torch.fx.symbolic_trace(Model())
    [node] = [node for node in traced.graph.nodes if node.op == 'call_function']
    assert 'did not show' in call_effects(node, traced).unsupported


def list_read_after(m, h):
    pair = torch.broadcast_tensors(h + m.f(h), h.new_ones(1))
    return torch.stack(pair), h.mul_(0.5), torch.stack(pair)


def list_returned(m, h):
    pair = torch.broadcast_tensors(h + m.f(h), h.new_ones(1))
    return pair, h.mul_(0.5)


def list_of_the_input(m, h):
    pair = torch.broadcast_tensors(h, h.new_ones(1))
    return h.add_(m.f(h)), torch.stack(pair)


@pytest.mark.parametrize('builder', [dp.GraphBuilder, dp.DynamoGraphBuilder])
@pytest.mark.parametrize('rest, reason', [
    (list_read_after, 'later retained-input write'), (list_returned, 'later retained-input write'),
    (list_of_the_input, 'externally observed skip alias'),
])
def test_a_list_with_a_view_of_the_tensor_shows_a_later_write(rest, reason, builder):
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem, self.f = nn.Linear(4, 4), nn.Linear(4, 4)

        def forward(self, x):
            return rest(self, self.stem(x))

    p = dp.DepthPruner(Model(), torch.randn(2, 4), graph_builder_cls=builder)
    assert not additions(p)
    assert any(reason in r.reason for r in p.addition_diagnostics)


def test_a_write_through_data_reaches_its_tensor():
    p = dp.DepthPruner(LateWriteThroughView(lambda h: h.data), torch.randn(2, 4, 4), graph_builder_cls=dp.GraphBuilder)
    assert not additions(p)


@pytest.mark.parametrize('builder', [dp.GraphBuilder, dp.DynamoGraphBuilder])
@pytest.mark.parametrize('copy', [
    lambda h: h.clone(), lambda h: torch.einsum('nlc,nlc->nlc', h, h), lambda h: torch.broadcast_tensors(h, h.clone())[1],
    lambda h: torch.cartesian_prod(h.flatten(), h.new_ones(1)), doubled,
], ids=['clone', 'einsum', 'broadcast_tensors', 'cartesian_prod', 'a function'])
def test_a_write_to_a_new_tensor_reaches_no_other(copy, builder):
    x, model = torch.randn(2, 4, 4), LateWriteThroughView(copy)
    p = dp.DepthPruner(model, x, graph_builder_cls=builder)
    [group] = additions(p)
    group.prune()
    h = p.model.stem(x)
    torch.testing.assert_close(p.model(x), (p.model.head(h), copy(h).mul(0.5).sum()))
