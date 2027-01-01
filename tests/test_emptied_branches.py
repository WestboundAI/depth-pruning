"""What a branch leaves once its layers are gone, one by one: nothing, though an identity, a view or a copy still
stands on it, when the merge has the branch's own input as its other operand. Beside a gate, only the gate stays."""
from __future__ import annotations

import copy
import operator
from itertools import product

import pytest
import torch
import torch_pruning as tp
from torch import nn
from torch.nn import functional as F

import depth_pruning as dp
from tests.helpers.models import DropPath
from tests.helpers.pruners import BUILDERS

FULL, BYPASS = dp.PruneRegime.FULL_BRANCH, dp.PruneRegime.WIDTH_PARTIAL
X = torch.randn(2, 3, 4, 4, generator=torch.Generator().manual_seed(1))
WIDE, TALL = torch.randn(2, 3, 5, 6), torch.randn(3, 3, 7, 4)


class ToyRMSNorm(nn.Module):
    """A norm that an export writes out, with a runtime check at each of its two casts."""

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.full((8, 1, 1), 2.0))

    def forward(self, x):
        y = x.to(torch.float32)
        return (self.weight * y * torch.rsqrt(y.pow(2).mean(1, keepdim=True) + 1e-6)).to(x.dtype)


class Net(nn.Module):
    """``head(body(self, stem(x)))``, with the layers that a body can call."""

    def __init__(self, body):
        super().__init__()
        self.stem, self.f, self.g, self.k, self.head = (nn.Conv2d(n, 8, 1) for n in (3, 8, 8, 8, 8))
        self.small, self.narrow, self.widen = nn.Conv2d(4, 4, 1), nn.Conv2d(8, 1, 1), nn.Conv2d(1, 8, 1)
        self.wide, self.twice = nn.Conv2d(16, 8, 1), nn.Conv2d(8, 16, 1)
        self.same, self.flat = nn.Conv2d(16, 16, 1), nn.Conv2d(16, 1, 1)
        self.identity, self.dropout, self.drop_path = nn.Identity(), nn.Dropout(0.2), DropPath()
        self.norm, self.token_norm, self.sigmoid = ToyRMSNorm(), nn.LayerNorm(8), nn.Sigmoid()
        self.pos, self.gamma = nn.Parameter(torch.randn(1, 8, 1, 1)), nn.Parameter(torch.randn(8, 1, 1))
        self.body = body

    def forward(self, x):
        return self.head(self.body(self, self.stem(x)))


def make_pruner(model, builder, x=X, **options):
    magnitude = tp.importance.GroupMagnitudeImportance(p=2, group_reduction="sum", normalizer=None)
    return dp.DepthPruner(model.eval(), x, **{
        "graph_builder_cls": builder, "excluded": {"stem", "head"}, "residual_groups": False,
        "depth_importance": dp.AggregateDepthImportance(scorer=magnitude), "width_importance": magnitude, **options})


def remove(pruner, *names):
    """Remove the layers *names* one after the other, and return the regime of each removal."""
    regimes = []
    for name in names:
        [group] = [g for g in dp.discover_pruning_groups(pruner) if g.label == name]
        regimes.append(dp.detect_regime(group))
        group.prune()
    return regimes


def assert_computes(pruner, body, x=X):
    """The pruned model equals its unpruned self with *body* in place of its own."""
    model = pruner.original
    with torch.no_grad():
        torch.testing.assert_close(pruner.model(x), model.head(body(model, model.stem(x))))


def prune(body, builder, *names, **options):
    torch.manual_seed(0)
    model = Net(body)
    pruner = make_pruner(copy.deepcopy(model), builder, **options)
    pruner.original = model.eval()
    return pruner, remove(pruner, *names)


LEFTOVERS = {
    "identity": lambda m, y: m.identity(y),
    "dropout": lambda m, y: m.dropout(y),
    "stochastic depth": lambda m, y: m.drop_path(y),
    "dropout call": lambda m, y: F.dropout(y, 0.2, m.training),
    "dropout at rate 0": lambda m, y: F.dropout(y, 0.0, m.training),
    "clone": lambda m, y: y.clone(),
    "cast": lambda m, y: y.float(),
    "views": lambda m, y: y.flatten(2).view(y.shape),
    "transposes": lambda m, y: y.transpose(2, 3).contiguous().transpose(2, 3),
    "times one": lambda m, y: 1.0 * y,
}


@BUILDERS
@pytest.mark.parametrize("leftover", LEFTOVERS)
def test_an_emptied_block_returns_its_input(builder, leftover):
    passes = LEFTOVERS[leftover]
    for place, order in product(range(3), (("f", "g"), ("g", "f"))):
        def body(m, h):
            y = h
            for i, layer in enumerate((m.f, m.g, None)):
                y = passes(m, y) if i == place else y
                y = layer(y) if layer else y
            return h + y

        pruner, regimes = prune(body, builder, *order)

        assert regimes == [BYPASS, FULL]
        assert_computes(pruner, lambda m, h: h)
        assert {n.target for n in pruner.model.graph.nodes if n.op == "call_module"} >= {"stem", "head"}
        assert not {"f", "g", "identity", "dropout", "drop_path"} & pruner.name_to_module.keys()


MERGES = {
    "h + y": (lambda h, y: h + y, lambda m, h: h),
    "y + h": (lambda h, y: y + h, lambda m, h: h),
    "h - y": (lambda h, y: h - y, lambda m, h: h),
    "y - h": (lambda h, y: y - h, lambda m, h: -h),
    "h * y": (lambda h, y: h * y, lambda m, h: h),
    "a view of h": (lambda h, y: (h.flatten(2) + y.flatten(2)).view(h.shape), lambda m, h: h),
    "h.add(y)": (lambda h, y: h.add(y), lambda m, h: h),
    "h.sub(y)": (lambda h, y: h.sub(y), lambda m, h: h),
    "h.mul(y)": (lambda h, y: h.mul(y), lambda m, h: h),
    "y.add_(h)": (lambda h, y: y.add_(h), lambda m, h: h),
    "h.clone().sub_(y)": (lambda h, y: h.clone().sub_(y), lambda m, h: h),
    "y.mul_(h)": (lambda h, y: y.mul_(h), lambda m, h: h),
}


@BUILDERS
@pytest.mark.parametrize("merge", MERGES)
def test_the_merge_drops_the_emptied_operand(builder, merge):
    merged, left = MERGES[merge]
    pruner, regimes = prune(lambda m, h: merged(h, m.identity(m.f(h.clone()))), builder, "f")
    assert regimes == [FULL]
    assert_computes(pruner, left)


@BUILDERS
def test_a_layer_scale_written_in_place_is_still_one(builder):
    pruner, _ = prune(lambda m, h: h + m.f(h).mul_(m.gamma), builder, residual_groups=True)
    [branch] = dp.discover_pruning_groups(pruner)
    assert branch.label == "addition[f]"
    branch.prune()
    assert_computes(pruner, lambda m, h: h)


@pytest.mark.parametrize("write", [operator.iadd, operator.isub, operator.imul])
def test_an_inplace_statement_that_nobody_reads_is_no_merge(write):
    """It changes a part of a tensor that is read later. (torch.fx cannot trace one.)"""
    def written(m, h):
        y = m.k(h).clone()
        write(y[:, :4], h[:, 4:])
        return y

    pruner, regimes = prune(lambda m, h: m.f(h) + written(m, h), dp.DynamoGraphBuilder, "f")
    assert regimes == [FULL]
    assert_computes(pruner, written)


SUMS = {
    "(h + a) + b": lambda h, a, b: (h + a) + b,
    "h + (a + b)": lambda h, a, b: h + (a + b),
    "(a + b) + h": lambda h, a, b: (a + b) + h,
}


@BUILDERS
@pytest.mark.parametrize("total", SUMS)
def test_each_emptied_branch_of_a_sum_goes(builder, total):
    def body(m, h):
        return SUMS[total](h, m.identity(m.f(h)), m.dropout(m.g(h)))

    for first, last in (("f", "g"), ("g", "f")):
        pruner, regimes = prune(body, builder, first)
        assert regimes == [FULL]
        assert_computes(pruner, lambda m, h: h + getattr(m, last)(h))
        assert remove(pruner, last) == [FULL]
        assert_computes(pruner, lambda m, h: h)


READ_TWICE = {  # i and d hand y on: what the sum or product of both leaves
    "(i + d) + h": (lambda m, h, i, d: (i + d) + h, lambda m, h: h),
    "(h + d) + d": (lambda m, h, i, d: (h + d) + d, lambda m, h: h),
    "h + (i + d).clone()": (lambda m, h, i, d: h + (i + d).clone(), lambda m, h: h),
    "(i - d) + h": (lambda m, h, i, d: (i - d) + h, lambda m, h: h),
    "(i - h) + d": (lambda m, h, i, d: (i - h) + d, lambda m, h: -h),
    "(i - (d + k)) + h": (lambda m, h, i, d: (i - (d + m.k(h))) + h, lambda m, h: h - m.k(h)),
    "(i * d) * h": (lambda m, h, i, d: (i * d) * h, lambda m, h: h),
}


@BUILDERS
@pytest.mark.parametrize("total", READ_TWICE)
def test_one_layer_read_twice_by_a_sum_goes_from_both_places(builder, total):
    body, left = READ_TWICE[total]
    pruner, regimes = prune(lambda m, h: body(m, h, m.identity(y := m.f(h)), m.dropout(y)), builder, "f")
    assert regimes == [FULL]
    assert_computes(pruner, left)


@BUILDERS
def test_a_number_in_between_does_not_hide_the_other_term(builder):
    pruner, regimes = prune(lambda m, h: ((m.k(h) + m.identity(m.f(h))) + 1) + h, builder, "f")
    assert regimes == [FULL]
    assert_computes(pruner, lambda m, h: (m.k(h) + 1) + h)


@BUILDERS
def test_a_term_that_the_model_adds_twice_stays_twice(builder):
    """No other term is the branch's input here, so nothing is added a second time by the removal."""
    def body(m, h):
        end = m.dropout(m.f(m.g(h)))
        return (m.k(h) + end) + end

    pruner, regimes = prune(body, builder, "f")
    assert regimes == [BYPASS]
    assert_computes(pruner, lambda m, h: m.k(h) + 2 * m.g(h))


BYPASSES = {
    "another branch": (lambda m, h: m.k(h) + y(m, h), lambda m, h: m.k(h) + h),
    "a concatenation": (lambda m, h: torch.cat([h, y(m, h)], 1)[:, :8], lambda m, h: h),
    "a position embedding": (lambda m, h: y(m, h) + m.pos, lambda m, h: h + m.pos),
    "a layer scale": (lambda m, h: h + m.gamma * y(m, h), lambda m, h: h + m.gamma * h),
    "a number": (lambda m, h: h + 0.5 * m.f(h), lambda m, h: 1.5 * h),
    "a size": (lambda m, h: m.k(h) + m.f(h) * h.size(1), lambda m, h: m.k(h) + 8 * h),
    "itself and a number": (lambda m, h: h + (twice(y(m, h)) + 1), lambda m, h: h + (2 * h + 1)),
    "itself, over pairs": (lambda m, h: over_pairs(operator.add, h, twice(y(m, h))),
                           lambda m, h: over_pairs(operator.add, h, 2 * h)),
}


def y(m, h):
    return m.f(h).clone()


def twice(value):
    return value + value.clone()


def over_pairs(merge, a, b):
    """*merge* for each pair of rows of *a* and *b*, as additive attention does for each pair of tokens."""
    return torch.tanh(merge(a.unsqueeze(2), b.unsqueeze(3))).mean(2)


@BUILDERS
@pytest.mark.parametrize("other", BYPASSES)
def test_a_merge_with_anything_else_keeps_the_bypass(builder, other):
    body, left = BYPASSES[other]
    pruner, regimes = prune(body, builder, "f")
    assert regimes == [BYPASS]
    assert_computes(pruner, left)


@BUILDERS
@pytest.mark.parametrize("layer", ["identity", "dropout", "drop_path"])
def test_a_layer_that_does_nothing_may_start_a_branch(builder, layer):
    """The branch then goes whole from any merge, as if the layer were not there, and takes the layer along."""
    def branch(m, h):
        return m.f(getattr(m, layer)(h))

    for body, left in (
        (lambda m, h: m.k(h) + branch(m, h), lambda m, h: m.k(h)),
        (lambda m, h: m.wide(torch.cat([m.k(h), branch(m, h)], 1)),
         lambda m, h: F.conv2d(m.k(h), m.wide.weight[:, :8], m.wide.bias)),
    ):
        pruner, regimes = prune(body, builder, "f", excluded={"stem", "wide", "head"})
        assert regimes == [FULL]
        assert_computes(pruner, left)
        assert layer not in pruner.name_to_module


@BUILDERS
def test_an_identity_layer_with_two_readers_is_no_start_of_a_branch(builder):
    """Its values come from the layer before it, whose input nothing else reads."""
    def body(m, h):
        end = m.identity(m.f(m.g(h)))
        return m.sigmoid(h + end) + F.dropout(end, 0.2, m.training)

    pruner, regimes = prune(body, builder, "f")
    assert regimes == [BYPASS]
    assert_computes(pruner, lambda m, h: m.sigmoid(h + m.g(h)) + m.g(h))


READ_HALFWAY = {  # y is the layer f, end(y) what follows it in its group
    "a concatenation, then a sum": lambda m, h, y, end: m.wide(torch.cat([y, m.k(h) + end(y)], 1)),
    "a concatenation, then a layer and a sum": lambda m, h, y, end: m.wide(torch.cat([y, m.k(h) + m.g(end(y))], 1)),
    "a sum, then a layer and a concatenation": lambda m, h, y, end: m.wide(torch.cat([m.k(h) + y, m.g(end(y))], 1)),
    "a sum, then a concatenation": lambda m, h, y, end: m.wide(torch.cat([m.k(h) + y, end(y)], 1)),
    "both at once": lambda m, h, y, end: m.wide(torch.cat([y, m.k(h) + y], 1)),
}


@BUILDERS
@pytest.mark.parametrize("end", ["sigmoid", "dropout call"])
@pytest.mark.parametrize("readers", READ_HALFWAY)
def test_a_layer_that_a_sum_and_a_concatenation_read_is_bypassed_at_both(builder, readers, end):
    body, ends = READ_HALFWAY[readers], {**LEFTOVERS, "sigmoid": lambda m, y: m.sigmoid(y)}
    pruner, regimes = prune(lambda m, h: body(m, h, m.f(h), lambda y: ends[end](m, y)), builder, "f")
    assert regimes == [BYPASS]
    assert_computes(pruner, lambda m, h: body(m, h, h, lambda y: y))


@BUILDERS
@pytest.mark.parametrize("merge", [operator.mul, operator.add, operator.sub])
def test_a_merge_that_reads_one_layer_only_is_bypassed(builder, merge):
    """Such as a SiLU written out: without the layer, its input is all that is left for the next one."""
    pruner, regimes = prune(lambda m, h: h + m.wide(merge(y := m.twice(h), m.sigmoid(y))), builder, "twice",
                            excluded={"stem", "wide", "head"})
    assert regimes == [BYPASS]
    assert_computes(pruner, lambda m, h: h + pruner.model.wide(h))


@BUILDERS
def test_a_branch_starts_after_a_norm_that_something_else_reads(builder):
    def body(m, h):
        normed = m.norm(h)
        return (h + m.f(normed)) * normed

    pruner, regimes = prune(body, builder, "f")
    assert regimes == [FULL]
    assert_computes(pruner, lambda m, h: h * m.norm(h))


@BUILDERS
def test_only_what_reads_the_values_makes_a_fork(builder):
    """A size is not a second path past the layer: without this one, the output would not depend on the input."""
    pruner, regimes = prune(lambda m, h: m.f(h) + m.pos.expand(h.shape), builder, "f")
    assert regimes == [BYPASS]
    assert_computes(pruner, lambda m, h: h + m.pos)


@BUILDERS
@pytest.mark.parametrize("leftover", LEFTOVERS)
def test_an_emptied_block_leaves_no_second_reader(builder, leftover):
    def body(m, h):
        h = h + LEFTOVERS[leftover](m, m.f(h))
        return m.g(h) + m.pos

    pruner, regimes = prune(body, builder, "f", "g")
    assert regimes == [FULL, BYPASS]
    assert_computes(pruner, lambda m, h: h + m.pos)


@BUILDERS
@pytest.mark.parametrize("passes", [lambda m, y: y, LEFTOVERS["identity"]], ids=["direct", "identity"])
def test_a_branch_that_the_merge_broadcasts_leaves_the_other_operand(builder, passes):
    pruner, regimes = prune(lambda m, h: h * passes(m, m.sigmoid(m.narrow(h))), builder, "narrow")
    assert regimes == [FULL]
    assert_computes(pruner, lambda m, h: h)


@BUILDERS
def test_an_input_that_the_merge_broadcasts_cannot_stand_for_an_emptied_branch(builder):
    def widened(m, h):
        one = m.narrow(h)
        return one + m.widen(one).clone()

    with pytest.raises(dp.InvalidWidthPlan):
        prune(widened, builder, "widen", excluded={"stem", "narrow", "head"})


@BUILDERS
@pytest.mark.parametrize("merge", [operator.add, operator.mul])
def test_a_merge_over_pairs_keeps_both_operands(builder, merge):
    """The result has an axis from each of them, so neither can stand for it."""
    for order in (("f", "g"), ("g", "f")):
        pruner, regimes = prune(lambda m, h: over_pairs(merge, m.f(h), m.g(h)), builder, *order)
        assert regimes == [BYPASS, BYPASS]
        assert_computes(pruner, lambda m, h: over_pairs(merge, h, h))


GATES = {  # What stands beside the layer f, which reads h too.
    "full size": lambda m, h: m.sigmoid(m.g(h)),
    "per channel": lambda m, h: m.sigmoid(m.g(h.mean((2, 3), keepdim=True))),
    "per position": lambda m, h: m.sigmoid(m.narrow(h)),
    "one number": lambda m, h: h.mean(),
}


def assert_leaves(builder, body, left, *names):
    """Without the layers *names*, *body* computes *left*, on other image sizes too where the trace allows them."""
    pruner, regimes = prune(body, builder, *names, x=WIDE)
    assert set(regimes) == {FULL}
    for x in (WIDE, TALL) if builder is dp.GraphBuilder else (WIDE,):
        assert_computes(pruner, left, x)
    return pruner


@BUILDERS
@pytest.mark.parametrize("merge", [operator.mul, operator.add])
@pytest.mark.parametrize("gate", GATES)
def test_only_the_other_operand_stays_at_the_size_of_the_result(builder, gate, merge):
    gate = GATES[gate]
    assert_leaves(builder, lambda m, h: merge(m.f(h), gate(m, h)), lambda m, h: gate(m, h).expand(h.shape), "f")


@BUILDERS
def test_what_stays_beside_a_layer_that_widens_gets_its_width(builder):
    assert_leaves(builder, lambda m, h: m.wide(m.twice(h) * GATES["per position"](m, h)),
                  lambda m, h: m.wide(GATES["per position"](m, h).repeat(1, 16, 1, 1)), "twice")
    pruner, regimes = prune(lambda m, h: (one := m.narrow(h)) + m.widen(one), builder, "widen",
                            excluded={"stem", "narrow", "head"})
    assert regimes == [FULL]
    assert_computes(pruner, lambda m, h: m.narrow(h).expand(h.shape))


@BUILDERS
@pytest.mark.parametrize("gate", GATES)
def test_a_sum_around_it_broadcasts_a_small_operand_again(builder, gate):
    gate = GATES[gate]
    pruner = assert_leaves(builder, lambda m, h: h + m.f(h) * gate(m, h), lambda m, h: h + gate(m, h), "f")
    assert "repeat" not in {node.target for node in pruner.model.graph.nodes}


READERS = {  # z is a product of which only a small gate stays: what reads it needs the full size
    "a layer": lambda m, h, z: m.k(z),
    "a layer and a sum": lambda m, h, z: (h + z) + m.k(z),
    "a sum with itself": lambda m, h, z: z + z,
    "a scaled sum": lambda m, h, z: h + 0.5 * z,
    "a sum in place": lambda m, h, z: z.add_(h),
    "an activation in place": lambda m, h, z: h + torch.relu_(z),
    "a view": lambda m, h, z: h + z.flatten(2).view(h.shape),
}


@BUILDERS
@pytest.mark.parametrize("reader", READERS)
def test_any_other_reader_gets_the_full_size(builder, reader):
    gate, read = GATES["per channel"], READERS[reader]
    assert_leaves(builder, lambda m, h: read(m, h, m.f(h) * gate(m, h)),
                  lambda m, h: read(m, h, gate(m, h).repeat(1, 1, *h.shape[2:])), "f")


@BUILDERS
def test_of_two_small_operands_in_one_sum_one_gets_the_full_size(builder):
    channel, position = GATES["per channel"], GATES["per position"]
    assert_leaves(builder, lambda m, h: (y := m.f(h)) * channel(m, h) + y * channel(m, h.abs()) + y * position(m, h),
                  lambda m, h: channel(m, h) + channel(m, h.abs()) + position(m, h), "f")


@pytest.mark.parametrize("gate", [
    pytest.param(lambda m: m.pos, id="parameter"),
    pytest.param(lambda m: m.sigmoid(m.gamma)[None], id="from a parameter"),
])
def test_a_lone_parameter_grows_with_the_batch_though_the_example_has_one_image(gate):
    pruner, regimes = prune(lambda m, h: m.wide(torch.cat([h, m.f(h) * gate(m)], 1)), dp.GraphBuilder, "f", x=X[:1])
    assert regimes == [FULL]
    for x in (X[:1], WIDE, TALL):
        assert_computes(pruner, lambda m, h: m.wide(torch.cat([h, gate(m).expand(h.shape)], 1)), x)


def tokens(image):
    return image.flatten(2).transpose(1, 2)


def flipped(image, h=None):
    return image.transpose(2, 3)


RESHAPED = {  # The product is in the layout of the norm or activation that goes with the layer f.
    "transposed": (lambda m, y: m.sigmoid(flipped(y)), flipped, flipped),
    "tokens": (lambda m, y: m.token_norm(tokens(y)), tokens, lambda z, h: z.transpose(1, 2).reshape(h.shape)),
}


@BUILDERS
@pytest.mark.parametrize("gate", ["per channel", "per position"])
@pytest.mark.parametrize("layout", RESHAPED)
def test_a_reshape_before_the_merge_applies_to_the_size_too(builder, layout, gate):
    gate, (end, there, back) = GATES[gate], RESHAPED[layout]
    assert_leaves(builder, lambda m, h: back(end(m, m.f(h)) * there(gate(m, h)), h),
                  lambda m, h: gate(m, h).expand(h.shape), "f")


def test_the_size_comes_from_before_a_split_that_loses_its_chunk():
    def body(m, h, layer=lambda m, b: m.small(b)):
        a, b = (chunks := torch.split(h, [4, 4], 1))[0], chunks[1]
        return torch.cat([a, layer(m, b) * m.gamma[:4]], 1)

    pruner = assert_leaves(dp.GraphBuilder, body, lambda m, h: body(m, h, lambda m, b: torch.ones_like(b)), "small")
    assert pruner.model.stem.out_channels == 4


def test_the_size_comes_from_before_a_norm_that_goes_with_the_layer():
    """The sum shares the norm's first cast, so the export writes the norm out in front of the layer."""
    def body(m, h, layer=lambda m, h: m.f(m.norm(h))):
        gate = GATES["per channel"](m, h)
        return m.k(layer(m, h) * gate) + h

    pruner = assert_leaves(dp.DynamoGraphBuilder, body, lambda m, h: body(m, h, lambda m, h: torch.ones_like(h)), "f")
    assert not [node for node in pruner.model.graph.nodes if "rsqrt" in node.name]


@BUILDERS
def test_a_gate_keeps_its_width_when_a_later_edit_narrows_its_input(builder):
    pruner, regimes = prune(lambda m, h: m.wide(m.same(h := m.twice(h)) * m.sigmoid(m.flat(h))), builder,
                            "same", "twice")
    assert regimes == [FULL, BYPASS]
    assert pruner.model.flat.in_channels == 8
    assert_computes(pruner, lambda m, h: m.wide(m.sigmoid(pruner.model.flat(h)).repeat(1, 16, 1, 1)))


@BUILDERS
@pytest.mark.parametrize("gate", ["per channel", "per position"])
def test_the_residual_branch_around_a_lone_gate_can_still_go(builder, gate):
    pruner, _ = prune(lambda m, h: h + m.k(m.f(h) * GATES[gate](m, h)), builder, "f")
    pruner.residual_groups = True
    [branch] = [group for group in dp.discover_pruning_groups(pruner) if group.label.startswith("addition")]
    branch.prune()
    assert_computes(pruner, lambda m, h: h)


@BUILDERS
@pytest.mark.parametrize("passes", [lambda m, y: y, LEFTOVERS["identity"]], ids=["direct", "identity"])
def test_a_chunk_that_the_merge_reads_too_stays(builder, passes):
    def body(m, h):
        a, b = torch.split(h, [4, 4], 1)
        return torch.cat([a, b + passes(m, m.small(b))], 1)

    pruner, regimes = prune(body, builder, "small")
    assert regimes == [FULL]
    assert_computes(pruner, lambda m, h: h)


def test_a_layer_whose_result_nobody_reads_has_a_regime():
    """Torch-Pruning does not know such a layer, so its widths come from the layer itself."""
    pruner, _ = prune(lambda m, h: (m.g(h), h + m.f(h))[1], dp.GraphBuilder)
    regimes = {group.label: dp.detect_regime(group) for group in dp.discover_pruning_groups(pruner)}
    assert regimes == {"f": FULL, "g": BYPASS}


@BUILDERS
def test_a_removed_branch_takes_its_runtime_checks_along(builder):
    pruner, _ = prune(lambda m, h: h + m.f(m.norm(h)), builder, "f")
    if builder is dp.DynamoGraphBuilder:  # torch.fx has no norm to couple, only its operations
        assert_computes(pruner, lambda m, h: h)
        assert not [n for n in pruner.model.graph.nodes if "rsqrt" in n.name]


class IdentityBlock(nn.Module):
    """A residual block with identity layers where others regularize, as timm writes its ResNets."""

    def __init__(self, identity=nn.Identity, merge=operator.add):
        super().__init__()
        self.merge = merge
        self.conv1, self.bn1, self.drop_block = nn.Conv2d(8, 8, 1), nn.BatchNorm2d(8), identity()
        self.act1 = nn.ReLU(inplace=True)
        self.aa, self.conv2, self.bn2, self.drop_path = identity(), nn.Conv2d(8, 8, 1), nn.BatchNorm2d(8), identity()
        self.act2 = nn.ReLU(inplace=True)

    def forward(self, x):
        y = self.aa(self.act1(self.drop_block(self.bn1(self.conv1(x)))))
        return self.act2(self.merge(self.drop_path(self.bn2(self.conv2(y))), x))


def blocks(*options):
    torch.manual_seed(0)
    return nn.Sequential(nn.Conv2d(3, 8, 1), nn.ReLU(), IdentityBlock(*options), IdentityBlock(*options),
                         nn.Conv2d(8, 4, 1))


@BUILDERS
@pytest.mark.parametrize("order", [("2.conv1", "2.conv2"), ("2.conv2", "2.conv1")], ids="-".join)
def test_a_block_with_identity_layers_empties_and_trains(builder, order):
    model = blocks()
    pruner = make_pruner(copy.deepcopy(model), builder, excluded={"0", "4"})
    assert remove(pruner, *order) == [BYPASS, FULL]
    assert not [name for name in pruner.name_to_module if name.startswith("2.") and name != "2.act2"]

    expected = nn.Sequential(model[0], model[1], model[2].act2, model[3], model[4])
    with torch.no_grad():
        torch.testing.assert_close(pruner.model(X), expected.eval()(X))
    pruner.model(X).square().sum().backward()
    assert all(p.grad is not None for p in pruner.model.parameters())


@pytest.mark.parametrize("merge", [operator.add, operator.mul])
@pytest.mark.parametrize("scorer", ["magnitude", "activation"])
def test_identity_layers_change_no_group_and_no_score(scorer, merge):
    """The same network with identity layers and without, before and after the first block loses a layer."""
    def loss_gradients(model):
        model.zero_grad(set_to_none=True)
        model(X.clone().requires_grad_()).square().sum().backward()

    def rankings(identity):
        width = dp.WidthActivationImportance()
        options = {} if scorer == "magnitude" else {
            "width_importance": width, "depth_importance": dp.DepthActivationImportance(width_scorer=width)}
        pruner = make_pruner(blocks(identity, merge), dp.GraphBuilder, excluded={"0", "4"}, **options)
        for name in ("2.conv1", "2.conv2"):
            if options:
                pruner.calibrate(forward_fn=loss_gradients)
            yield {ranked.group.label: (dp.detect_regime(ranked.group), sorted(ranked.group.op_subtree_names),
                                        ranked.importance) for ranked in pruner.get_pruning_groups()}
            remove(pruner, name)

    assert list(rankings(nn.Identity)) == list(rankings(nn.Sequential))
