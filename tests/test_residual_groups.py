"""Residual groups: discovery, pruning, and scoring.

A residual group is the branch of an identity-skip ``add`` -- a decoder
layer's attention or MLP, a shortcut bottleneck.  Covers the pure FX
walk (``discover_addition_groups``), discovery through ``DepthPruner``,
the splice (checked against models whose branch output is zeroed), and
the scorer checks.
"""

from __future__ import annotations

import copy
import logging
import math
import operator

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_pruning as tp
from torch.fx import symbolic_trace

import depth_pruning as dp
from depth_pruning.graph.export.parity import output_mismatch
from depth_pruning.graph.addition import discover_addition_groups
from depth_pruning.graph.addition.context import GraphContext
from depth_pruning.pruning.collection import ScoredGroup
from tests.helpers.models import FanOutCatSkipCNN
from tests.helpers.qwen import make_qwen3_pruner, tiny_qwen3


# ---------------------------------------------------------------------------
# Toy models
# ---------------------------------------------------------------------------

D = 16
TOKENS = torch.randn(2, 8, 8)
X_SEQ = torch.randn(2, 3, D)


class ToyAttention(nn.Module):
    """RoPE-style arithmetic with singleton buffers, valid at any sequence length."""

    def __init__(self, d: int = D, seq: int = 8):
        super().__init__()
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.register_buffer("cos", torch.randn(1, d))
        self.register_buffer("sin", torch.randn(1, d))

    def forward(self, x):
        q, k, v = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        half = q.shape[-1] // 2
        rot = torch.cat((-q[..., half:], q[..., :half]), dim=-1)
        q = q * self.cos + rot * self.sin
        return self.o_proj(F.scaled_dot_product_attention(q, k, v))


class ToyMLP(nn.Module):
    def __init__(self, d: int = D):
        super().__init__()
        self.gate_proj = nn.Linear(d, 2 * d, bias=False)
        self.up_proj = nn.Linear(d, 2 * d, bias=False)
        self.down_proj = nn.Linear(2 * d, d, bias=False)
        self.act_fn = nn.SiLU()

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class ToyDecoderLayer(nn.Module):
    def __init__(self, d: int = D):
        super().__init__()
        self.input_layernorm = nn.LayerNorm(d)
        self.self_attn = ToyAttention(d)
        self.post_attention_layernorm = nn.LayerNorm(d)
        self.mlp = ToyMLP(d)

    def forward(self, x):
        x = x + self.self_attn(self.input_layernorm(x))
        return x + self.mlp(self.post_attention_layernorm(x))


class ToyLM(nn.Module):
    def __init__(self, d: int = D, n_layers: int = 2):
        super().__init__()
        self.embed = nn.Linear(8, d)
        self.layers = nn.ModuleList(ToyDecoderLayer(d) for _ in range(n_layers))
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, 4)

    def forward(self, x):
        h = self.embed(x)
        for layer in self.layers:
            h = layer(h)
        return self.head(self.norm(h))


class ConvBNAct(nn.Module):
    """Conv -> BN -> SiLU, like ultralytics ``Conv``."""

    def __init__(self, c1: int, c2: int, k: int = 3):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, padding=k // 2, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class Bottleneck(nn.Module):
    def __init__(self, c: int = 4):
        super().__init__()
        self.cv1 = ConvBNAct(c, c)
        self.cv2 = ConvBNAct(c, c)

    def forward(self, x):
        return x + self.cv2(self.cv1(x))


class C2fLike(nn.Module):
    """YOLOv8 ``C2f_v2`` shape: every bottleneck output is concatenated."""

    def __init__(self, c1: int = 8, c: int = 4, n: int = 2):
        super().__init__()
        self.cv0 = ConvBNAct(c1, c, 1)
        self.cv1 = ConvBNAct(c1, c, 1)
        self.m = nn.ModuleList(Bottleneck(c) for _ in range(n))
        self.cv2 = ConvBNAct((2 + n) * c, c1, 1)

    def forward(self, x):
        y = [self.cv0(x), self.cv1(x)]
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))


class Nested(nn.Module):
    """``x + post(inner(x))`` where ``inner`` is itself a residual."""

    def __init__(self, c: int = 4):
        super().__init__()
        self.inner = Bottleneck(c)
        self.post = ConvBNAct(c, c)

    def forward(self, x):
        return x + self.post(self.inner(x))


class SharedReLUBlock(nn.Module):
    """torchvision ``BasicBlock`` pattern: one ReLU used inside and after the add."""

    def __init__(self, c: int = 4):
        super().__init__()
        self.conv1 = nn.Conv2d(c, c, 3, padding=1)
        self.conv2 = nn.Conv2d(c, c, 3, padding=1)
        self.relu = nn.ReLU()

    def forward(self, x):
        out = self.conv2(self.relu(self.conv1(x)))
        return self.relu(out + x)


class ProjectionShortcut(nn.Module):
    def __init__(self, c: int = 4):
        super().__init__()
        self.a = nn.Conv2d(c, c, 3, padding=1)
        self.b = nn.Conv2d(c, c, 1)

    def forward(self, x):
        return self.a(x) + self.b(x)


class ParameterAdd(nn.Module):
    def __init__(self, d: int = D):
        super().__init__()
        self.lin = nn.Linear(d, d)
        self.pos = nn.Parameter(torch.randn(d))

    def forward(self, x):
        return self.lin(x) + self.pos


class ReturnsBranch(nn.Module):
    def __init__(self, d: int = D):
        super().__init__()
        self.lin = nn.Linear(d, d)

    def forward(self, x):
        branch = self.lin(x)
        return x + branch, branch


class Untraceable(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(4, 4)

    def forward(self, x):
        if x.sum() > 0:
            return x + self.lin(x)
        return x


class SkipFirstSum(nn.Module):
    """``x + t0(x) + t1(x) + ...``, which FX builds as ``(x + t0(x)) + t1(x)``."""

    def __init__(self, d: int = D, n: int = 2):
        super().__init__()
        self.terms = nn.ModuleList(nn.Linear(d, d, bias=False) for _ in range(n))

    def forward(self, x):
        out = x
        for term in self.terms:
            out = out + term(x)
        return out


class SharedNormSum(nn.Module):
    """Cohere layout: one norm feeds both terms and the skip is added first."""

    def __init__(self, d: int = D):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.attn = nn.Linear(d, d, bias=False)
        self.mlp = nn.Linear(d, d, bias=False)

    def forward(self, x):
        h = self.norm(x)
        return x + self.attn(h) + self.mlp(h)


class TwoTerms(nn.Module):
    def __init__(self, d: int = D):
        super().__init__()
        self.f1 = nn.Linear(d, d, bias=False)
        self.f2 = nn.Linear(d, d, bias=False)


class SkipLastSum(TwoTerms):
    """``f1(x) + f2(x) + x``, the GPT-J layout."""

    def forward(self, x):
        return self.f1(x) + self.f2(x) + x


class DoubleSkipSum(TwoTerms):
    """``(x + f1(x)) + (x + f2(x))`` adds the skip twice."""

    def forward(self, x):
        return (x + self.f1(x)) + (x + self.f2(x))


class SequentialSum(TwoTerms):
    """Two stacked residuals: ``f2`` reads the first sum."""

    def forward(self, x):
        y = x + self.f1(x)
        return y + self.f2(y)


class ReturnsPartialSum(TwoTerms):
    """The partial sum ``x + f1(x)`` is also a graph output."""

    def forward(self, x):
        y = x + self.f1(x)
        return y + self.f2(x), y


class RepVGGBlock(nn.Module):
    """RepVGG training block: three sibling paths and no identity skip."""

    def __init__(self, c: int = 4):
        super().__init__()
        self.dense = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.pointwise = nn.Conv2d(c, c, 1, bias=False)
        self.identity = nn.BatchNorm2d(c)

    def forward(self, x):
        return self.dense(x) + self.pointwise(x) + self.identity(x)


class FusionAdd(nn.Module):
    """FPN-style ``lateral(c4) + top_down(p5)`` over two independent maps."""

    def __init__(self, c: int = 4):
        super().__init__()
        self.lateral = nn.Conv2d(c, c, 1)
        self.top_down = nn.Conv2d(c, c, 3, padding=1)

    def forward(self, c4, p5):
        return self.lateral(c4) + self.top_down(p5)


class PostActBlock(nn.Module):
    """``bn(relu(x + conv(x)))``: the ReLU and BN after the add belong to the block."""

    def __init__(self, c: int = 4):
        super().__init__()
        self.conv = nn.Conv2d(c, c, 3, padding=1)
        self.relu = nn.ReLU()
        self.bn = nn.BatchNorm2d(c)

    def forward(self, x):
        return self.bn(self.relu(x + self.conv(x)))


class FlattenedTail(nn.Module):
    """A ``flatten`` between the post-add ReLU and the next activation."""

    def __init__(self, d: int = D):
        super().__init__()
        self.f = nn.Linear(d, d)
        self.act = nn.ReLU()
        self.post = nn.ReLU()

    def forward(self, x):
        return self.post(self.act(x + self.f(x)).flatten(1))


class ReLUSharedByTwoBlocks(nn.Module):
    """One ReLU module after both blocks' adds."""

    def __init__(self, c: int = 4):
        super().__init__()
        self.conv_a = nn.Conv2d(c, c, 3, padding=1)
        self.conv_b = nn.Conv2d(c, c, 3, padding=1)
        self.relu = nn.ReLU()

    def forward(self, x):
        y = self.relu(x + self.conv_a(x))
        return self.relu(y + self.conv_b(y))


class LayerScaleBlock(nn.Module):
    """``x + gamma * lin(x)``: the branch ends in a ``mul``, not a module."""

    def __init__(self, d: int = D):
        super().__init__()
        self.lin = nn.Linear(d, d)
        self.gamma = nn.Parameter(torch.rand(d))

    def forward(self, x):
        return x + self.gamma * self.lin(x)


class InPlaceSkip(nn.Module):
    """``h += f(h)`` writes the sum into the skip's tensor."""

    def __init__(self, d: int = D):
        super().__init__()
        self.pre = nn.Linear(d, d)
        self.f = nn.Linear(d, d)

    def forward(self, x):
        h = self.pre(x)
        h += self.f(h)
        return h


class LoopWrite(nn.Module):
    """``out[:, i] = f(h)[:, i]`` token by token, then ``h + out``."""

    def __init__(self, d: int = D):
        super().__init__()
        self.pre = nn.Linear(d, d)
        self.f = nn.Linear(d, d)

    def forward(self, x):
        h = self.pre(x)
        z = self.f(h)
        out = torch.zeros_like(z)
        for i in range(z.shape[1]):
            out[:, i] = z[:, i] * (i + 1)
        return h + out


class ChainedViewWrite(LoopWrite):
    """A write through a view of a view."""

    def forward(self, x):
        h = self.pre(x)
        z = self.f(h)
        out = torch.zeros_like(z)
        row = out[:, 0]
        row[:, : D // 2] = z[:, 0, : D // 2]
        return h + out


class AliasReadAfterWrite(LoopWrite):
    """A view taken before the write is read after it."""

    def forward(self, x):
        h = self.pre(x)
        z = self.f(h)
        out = torch.zeros_like(z)
        first = out[:, 0]
        out[:, 0] = z[:, 0]
        return h + z * first.unsqueeze(1)


class InPlaceAddOutside(nn.Module):
    """``scratch += f(h)`` writes a tensor made before the skip."""

    def __init__(self, d: int = D):
        super().__init__()
        self.pre = nn.Linear(d, d)
        self.f = nn.Linear(d, d)
        self.g = nn.Linear(d, d)

    def forward(self, x):
        scratch = x * 1.0
        h = self.pre(x)
        scratch += self.f(h)
        return h + self.g(scratch)


class WritesInput(nn.Module):
    """The branch overwrites the caller's input and reads it back."""

    def __init__(self, d: int = D):
        super().__init__()
        self.pre = nn.Linear(d, d)
        self.f = nn.Linear(d, d)
        self.g = nn.Linear(d, d)

    def forward(self, x):
        h = self.pre(x)
        x.copy_(self.f(h))
        return h + self.g(x)


class WritesBuffer(nn.Module):
    """The branch stores a statistic in a buffer and reads it back."""

    def __init__(self, d: int = D):
        super().__init__()
        self.pre = nn.Linear(d, d)
        self.f = nn.Linear(d, d)
        self.register_buffer("scale", torch.ones(d))

    def forward(self, x):
        h = self.pre(x)
        b = self.f(h)
        self.scale.copy_(b.mean(dim=0))
        return h + b * self.scale


class WrittenReadOutside(nn.Module):
    """The tensor the branch writes is also returned on its own."""

    def __init__(self, d: int = D):
        super().__init__()
        self.pre = nn.Linear(d, d)
        self.f = nn.Linear(d, d)

    def forward(self, x):
        h = self.pre(x)
        out = torch.zeros_like(h)
        out.select(1, 0).copy_(self.f(h).select(1, 0))
        return h + out, out * 2


class ChunkCat(nn.Module):
    """``chunk``'s list of views goes straight into ``cat``."""

    def __init__(self, d: int = D):
        super().__init__()
        self.pre = nn.Linear(d, d)
        self.f = nn.Linear(d, d)

    def forward(self, x):
        h = self.pre(x)
        return h + torch.cat(self.f(h).chunk(2, dim=-1), dim=-1)


class GatedRMSNorm(nn.Module):
    def __init__(self, d: int = D):
        super().__init__()
        self.weight = nn.Parameter(torch.rand(d) + 0.5)

    def forward(self, hidden_states, gate):
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        return self.weight * hidden_states * torch.rsqrt(variance + 1e-6) * F.silu(gate)


class GatedNormBlock(nn.Module):
    """The gate is computed first, as in Qwen3.5, so unflatten lists it first."""

    def __init__(self, d: int = D):
        super().__init__()
        self.gate = nn.Linear(d, d)
        self.value = nn.Linear(d, d)
        self.norm = GatedRMSNorm(d)
        self.out = nn.Linear(d, d)

    def forward(self, x):
        gate = self.gate(x)
        return x + self.out(self.norm(self.value(x) * 2, gate))


class LogitsOut:
    def __init__(self, logits):
        self.logits = logits


class ReturnsLogitsObject(nn.Module):
    """Returns a non-pytree object, so only the ``output_transform`` export works."""

    def __init__(self, d: int = D):
        super().__init__()
        self.f = nn.Linear(d, d)

    def forward(self, x):
        return LogitsOut(self.f(x))


class NestedOutputs(nn.Module):
    def __init__(self, d: int = D):
        super().__init__()
        self.f = nn.Linear(d, d)
        self.g = nn.Linear(d, d)

    def forward(self, x):
        return self.f(x), [self.g(x), x * 2]


class StatefulRandom(nn.Module):
    """Counts calls in a buffer and adds noise, even in eval mode."""

    def __init__(self, d: int = D):
        super().__init__()
        self.f = nn.Linear(d, d)
        self.register_buffer("calls", torch.zeros(()))

    def forward(self, x):
        self.calls += 1
        return self.f(x) + torch.rand_like(x)


class BufferedLinear(nn.Module):
    """Aliased non-persistent buffers and an initially empty buffer slot."""

    def __init__(self, d: int = D):
        super().__init__()
        self.f = nn.Linear(d, d)
        self.register_buffer("scale", torch.arange(1.0, d + 1), persistent=False)
        self.register_buffer("scale_alias", self.scale, persistent=False)
        self.register_buffer("optional", None, persistent=False)

    def forward(self, x):
        return self.f(x) * self.scale


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _branches(model: nn.Module):
    gm = symbolic_trace(model)
    conv = next((m for m in model.modules() if isinstance(m, nn.Conv2d)), None)
    linear = next((m for m in model.modules() if isinstance(m, nn.Linear)), None)
    sample = (torch.randn(2, conv.in_channels, 8, 8) if conv is not None else
              torch.randn(2, linear.in_features if linear is not None else D))
    count = sum(n.op == "placeholder" for n in gm.graph.nodes)
    inputs = tuple(sample.clone() for _ in range(count))
    return discover_addition_groups(gm, example_inputs=inputs)


def _lm(seed: int = 0) -> ToyLM:
    torch.manual_seed(seed)
    return ToyLM().eval()


def _lm_pruner(model: nn.Module, **kwargs) -> dp.DepthPruner:
    kwargs.setdefault("excluded", {"head"})
    return dp.DepthPruner(model, TOKENS, **kwargs)


def _by_label(pruner: dp.DepthPruner) -> dict[str, dp.PruningGroup]:
    return {g.label: g for g in dp.discover_pruning_groups(pruner)}


def _residuals(pruner: dp.DepthPruner) -> list[dp.PruningGroup]:
    return [
        g for g in dp.discover_pruning_groups(pruner)
        if isinstance(g.root_spec, dp.AdditionRootSpec)
    ]


def _run(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        out = model(x)
    return out.logits if hasattr(out, "logits") else out


def _dynamo(model: nn.Module, x: torch.Tensor = X_SEQ, **kwargs) -> dp.DepthPruner:
    return dp.DepthPruner(model, x, graph_builder_cls=dp.DynamoGraphBuilder, **kwargs)


LAYER0_ATTN = "addition[layers.0.self_attn.o_proj]"
LAYER0_MLP = "addition[layers.0.mlp.down_proj]"


# ---------------------------------------------------------------------------
# Pure FX walk
# ---------------------------------------------------------------------------


class TestIdentityAdditionDiscovery:
    def test_decoder_layer_yields_attention_and_mlp(self):
        """The RoPE add inside attention does not veto the attention branch."""
        attn, mlp = _branches(ToyDecoderLayer())
        assert set(attn.member_modules) == {
            "input_layernorm", "self_attn.q_proj", "self_attn.k_proj",
            "self_attn.v_proj", "self_attn.o_proj",
        }
        assert attn.representative == "self_attn.o_proj"
        assert set(attn.member_attrs) == {"self_attn.cos", "self_attn.sin"}
        assert set(mlp.member_modules) == {
            "post_attention_layernorm", "mlp.gate_proj", "mlp.act_fn",
            "mlp.up_proj", "mlp.down_proj",
        }
        assert mlp.representative == "mlp.down_proj"

    def test_bottleneck_yields_one_branch(self):
        [branch] = _branches(Bottleneck())
        assert set(branch.member_modules) == {
            f"{cv}.{op}" for cv in ("cv1", "cv2") for op in ("conv", "bn", "act")
        }
        assert branch.representative == "cv2.conv"

    def test_c2f_bottlenecks_are_branches_and_outer_convs_are_not(self):
        branches = _branches(C2fLike())
        assert [b.representative for b in branches] == ["m.0.cv2.conv", "m.1.cv2.conv"]
        members = {m for b in branches for m in b.member_modules}
        assert all(m.startswith("m.") for m in members)

    def test_nested_yields_only_the_inner_residual(self):
        [branch] = _branches(Nested())
        assert branch.representative == "inner.cv2.conv"
        assert not any(m.startswith("post.") for m in branch.member_modules)

    @pytest.mark.parametrize(
        "model",
        [ParameterAdd(), ReturnsBranch(), FusionAdd()],
        ids=["parameter-add", "branch-is-an-output", "fusion-add"],
    )
    def test_non_residual_adds_are_rejected(self, model):
        assert _branches(model) == []

    def test_module_called_inside_and_in_the_owned_tail_is_a_member(self):
        [branch] = _branches(SharedReLUBlock())
        assert branch.member_modules == ("conv1", "relu", "conv2")
        assert branch.end_node != branch.add_node

    @pytest.mark.parametrize("model,rule,retained", [
        (ProjectionShortcut(), "shortcut", "b"),
        (RepVGGBlock(), "siblings", "x"),
    ])
    def test_nonidentity_additions_use_the_same_discovery(self, model, rule, retained):
        [spec] = _branches(model)
        assert spec.rule == rule
        assert spec.replacement.node == retained

    def test_skip_first_sum_is_one_branch(self):
        """The partial sum ``x + t0(x)`` is not a branch of its own."""
        [branch] = _branches(SkipFirstSum())
        assert branch.member_modules == ("terms.0", "terms.1")
        assert branch.replacement.node == "x"
        assert branch.rule == "identity"

    def test_third_term_joins_the_sum(self):
        [branch] = _branches(SkipFirstSum(n=3))
        assert branch.member_modules == ("terms.0", "terms.1", "terms.2")

    def test_shared_norm_sum_is_one_branch(self):
        """No partial sum is a residual alone: the norm also feeds the other term."""
        [branch] = _branches(SharedNormSum())
        assert set(branch.member_modules) == {"norm", "attn", "mlp"}

    def test_skip_last_sum_is_one_branch(self):
        [branch] = _branches(SkipLastSum())
        assert set(branch.member_modules) == {"f1", "f2"}

    @pytest.mark.parametrize(
        ("model", "expected"),
        [
            (DoubleSkipSum(), [("f1", "f2")]),
            (SequentialSum(), [("f1",), ("f2",)]),
            (ReturnsPartialSum(), [("f1",)]),
        ],
        ids=["skip-added-twice", "sequential", "partial-sum-returned"],
    )
    def test_sums_that_stay_separate(self, model, expected):
        assert [b.member_modules for b in _branches(model)] == expected


class TestInPlaceWrites:
    """In-place writes count as data flow; a branch may write only storage it creates."""

    @pytest.mark.parametrize(
        "model", [LoopWrite(), ChainedViewWrite(), AliasReadAfterWrite()],
        ids=["writes-in-a-loop", "chained-views", "alias-read-after-write"],
    )
    def test_private_writes_form_one_prunable_branch(self, model):
        model.eval()
        ref = copy.deepcopy(model)
        pruner = _dynamo(model)
        [group] = _residuals(pruner)
        assert group.root_spec.spec.mutation_nodes

        group.prune()

        assert not any(
            n.target is torch.ops.aten.copy_.default for n in pruner.model.graph.nodes
        )
        torch.testing.assert_close(_run(pruner.model, X_SEQ), _run(ref.pre, X_SEQ))

    def test_every_write_into_one_tensor_is_erased_with_the_branch(self):
        [group] = _residuals(_dynamo(LoopWrite().eval()))
        assert len(group.root_spec.spec.mutation_nodes) == X_SEQ.shape[1]

    def test_in_place_operator_writes_and_aliases_its_target(self):
        """Export's ``aten.add_`` reaches the walk as ``operator.iadd``, with no schema."""
        model = _dynamo(InPlaceSkip().eval()).model
        graph = model.graph
        idx = GraphContext(model, dp.AdditionPolicy.standard())
        iadd = next(n for n in graph.nodes if n.target is operator.iadd)
        target = idx.root[iadd.args[0]]
        assert idx.written[iadd] == {target}
        assert idx.root[iadd] is target

    def test_remapped_in_place_add_into_outside_storage_rejects_the_branch(self, caplog):
        """``aten.add_`` reaches the walk as a schema-less ``operator.iadd``."""
        with caplog.at_level(logging.DEBUG, logger="depth_pruning.graph.addition.discovery"):
            pruner = _dynamo(InPlaceAddOutside().eval())
            assert _residuals(pruner) == []
        assert any(n.target is operator.iadd for n in pruner.model.graph.nodes)
        assert "writes storage outside the removable region" in caplog.text

    def test_in_place_skip_sum_prunes_through_export(self):
        model = InPlaceSkip().eval()
        ref = copy.deepcopy(model)
        pruner = _dynamo(model)
        [group] = _residuals(pruner)

        group.prune()

        torch.testing.assert_close(_run(pruner.model, X_SEQ), _run(ref.pre, X_SEQ))

    def test_branch_writing_the_callers_input_is_rejected(self, caplog):
        x = X_IN.clone()
        WritesInput()(x)
        assert not torch.equal(x, X_IN)  # the caller sees the write after forward returns

        with caplog.at_level(logging.DEBUG, logger="depth_pruning.graph.addition.discovery"):
            assert _branches(WritesInput()) == []
        assert "copy_ writes storage outside the removable region" in caplog.text

    @pytest.mark.parametrize(
        ("model", "reason"),
        [
            (WritesBuffer(), "copy_ writes storage outside the removable region"),
            (WrittenReadOutside(), "escaping removed result:"),
            (ChunkCat(), "its list of aliases is used other than through getitem"),
        ],
        ids=["writes-a-buffer", "written-tensor-read-outside", "alias-list-into-cat"],
    )
    def test_unsafe_writes_and_aliases_reject_the_branch(self, model, reason, caplog):
        with caplog.at_level(logging.DEBUG, logger="depth_pruning.graph.addition.discovery"):
            assert _branches(model) == []
        assert reason in caplog.text


# ---------------------------------------------------------------------------
# Discovery through DepthPruner
# ---------------------------------------------------------------------------


class TestDiscovery:
    def test_residual_groups_replace_projection_groups(self):
        groups = _by_label(_lm_pruner(_lm()))
        assert set(groups) == {
            LAYER0_ATTN, LAYER0_MLP,
            "addition[layers.1.self_attn.o_proj]", "addition[layers.1.mlp.down_proj]",
            "embed",
        }
        # The transform walk from embed reaches layer 0's pre-norm; the
        # residual group owns it.
        assert groups["embed"].root_spec.member_names == {"embed"}

    def test_flag_off_restores_projection_groups(self):
        labels = set(_by_label(_lm_pruner(_lm(), residual_groups=False)))
        assert {"layers.0.self_attn.q_proj", "layers.0.self_attn.o_proj",
                "layers.0.mlp.down_proj"} <= labels
        assert not any(label.startswith("addition[") for label in labels)

    def test_attention_blocks_are_claimed_through_qkv(self):
        custom = pytest.importorskip("depth_pruning.custom")
        attention = custom.CustomRoot("attention", ("q_proj", "k_proj", "v_proj"))

        def kinds(residual_groups: bool) -> set[str]:
            pruner = _lm_pruner(_lm(), custom_roots=[attention], residual_groups=residual_groups)
            return {g.root_spec.kind for g in dp.discover_pruning_groups(pruner)}

        assert "custom" not in kinds(True)
        assert "custom" in kinds(False)

    def test_excluded_member_rejects_the_residual(self):
        labels = set(_by_label(
            _lm_pruner(_lm(), excluded={"head", "layers.0.mlp.up_proj"}),
        ))
        assert LAYER0_MLP not in labels
        assert "layers.0.mlp.down_proj" in labels
        assert LAYER0_ATTN in labels

    def test_cat_inside_a_residual_branch(self):
        pruner = dp.DepthPruner(
            FanOutCatSkipCNN(), torch.randn(1, 3, 32, 32), excluded={"fc", "conv1"},
        )
        [group] = _residuals(pruner)
        assert {"conv2a", "conv2b", "conv2c", "conv3"} <= group.root_spec.member_names

    def test_tail_stays_inside_the_block(self):
        """The pre-norm LayerNorm and the model's final norm belong elsewhere."""
        groups = _by_label(_lm_pruner(_lm()))
        assert "layers.0.post_attention_layernorm" in groups[LAYER0_MLP].root_spec.member_names
        assert "layers.0.post_attention_layernorm" not in groups[LAYER0_ATTN].root_spec.member_names
        last_mlp = groups["addition[layers.1.mlp.down_proj]"].root_spec
        assert "norm" not in last_mlp.member_names
        assert last_mlp.spec.end_node == last_mlp.spec.add_node

    def test_passthrough_ends_the_tail(self):
        pruner = dp.DepthPruner(FlattenedTail().eval(), torch.randn(2, D))
        [group] = _residuals(pruner)
        assert group.root_spec.member_names == {"f", "act"}
        assert group.root_spec.spec.end_node == "act"

    def test_skip_first_sum_is_one_group(self):
        """Neither ``addition[terms.0]`` nor a ``terms.1`` transform group remains."""
        pruner = dp.DepthPruner(SkipFirstSum().eval(), torch.randn(2, D))
        assert [g.label for g in dp.discover_pruning_groups(pruner)] == ["addition[terms.1]"]

    def test_excluded_term_falls_back_to_the_partial_sum(self):
        pruner = dp.DepthPruner(
            SkipFirstSum().eval(), torch.randn(2, D), excluded={"terms.1"},
        )
        assert [g.label for g in dp.discover_pruning_groups(pruner)] == ["addition[terms.0]"]

    def test_untraceable_model_names_both_tracer_failures(self):
        with pytest.raises(dp.TracingError) as info:
            dp.DepthPruner(Untraceable(), torch.ones(1, 4))
        first, *rest = info.value.failures
        assert first.startswith("symbolic_trace: TraceError")
        assert rest and all(failure.startswith("torch.export") for failure in rest)


# ---------------------------------------------------------------------------
# Pruning
# ---------------------------------------------------------------------------


class TestPrune:
    def test_attention_residual_equals_zeroed_o_proj(self):
        model = _lm()
        ref = copy.deepcopy(model)
        ref.layers[0].self_attn.o_proj.weight.data.zero_()
        pruner = _lm_pruner(model)

        _by_label(pruner)[LAYER0_ATTN].prune()

        torch.testing.assert_close(_run(pruner.model, TOKENS), _run(ref, TOKENS))
        remaining = dict(pruner.model.named_modules())
        assert "layers.0.self_attn.q_proj" not in remaining
        assert "layers.0.input_layernorm" not in remaining
        assert "layers.0.mlp.down_proj" in remaining
        assert not any(
            name.startswith("layers.0.self_attn") for name, _ in pruner.model.named_buffers()
        )

    def test_mlp_residual_equals_zeroed_down_proj(self):
        model = _lm()
        ref = copy.deepcopy(model)
        ref.layers[0].mlp.down_proj.weight.data.zero_()
        pruner = _lm_pruner(model)

        _by_label(pruner)[LAYER0_MLP].prune()

        torch.testing.assert_close(_run(pruner.model, TOKENS), _run(ref, TOKENS))

    def test_step_prunes_both_residuals_of_a_block(self):
        """The MLP residual's skip changes when attention is spliced first."""
        model = _lm()
        ref = copy.deepcopy(model)
        ref.layers[0].self_attn.o_proj.weight.data.zero_()
        ref.layers[0].mlp.down_proj.weight.data.zero_()
        pruner = _lm_pruner(model)
        groups = _by_label(pruner)

        pruner.step(n=2, groups=[
            ScoredGroup(0.0, groups[LAYER0_ATTN]),
            ScoredGroup(0.0, groups[LAYER0_MLP]),
        ])

        torch.testing.assert_close(_run(pruner.model, TOKENS), _run(ref, TOKENS))
        assert set(_by_label(pruner)) == {
            "addition[layers.1.self_attn.o_proj]", "addition[layers.1.mlp.down_proj]",
            "embed",
        }

    def test_pruned_group_is_stale(self):
        pruner = _lm_pruner(_lm())
        group = _by_label(pruner)[LAYER0_ATTN]
        group.prune()
        with pytest.raises(RuntimeError, match="rediscover"):
            group.prune()

    def test_bottleneck_prune_equals_skip_through(self):
        torch.manual_seed(0)
        model = nn.Sequential(ConvBNAct(4, 4), Bottleneck(4), ConvBNAct(4, 4)).eval()
        x = torch.randn(1, 4, 8, 8)
        ref = copy.deepcopy(model)
        ref[1] = nn.Identity()
        pruner = dp.DepthPruner(model, x)

        [group] = _residuals(pruner)
        group.prune()

        torch.testing.assert_close(_run(pruner.model, x), _run(ref, x))

    def test_c2f_prune_folds_the_duplicated_cat_slice(self):
        torch.manual_seed(0)
        model = C2fLike().eval()
        x = torch.randn(1, 8, 8, 8)
        ref = copy.deepcopy(model)
        ref.m[0] = nn.Identity()
        pruner = dp.DepthPruner(model, x)

        _by_label(pruner)["addition[m.0.cv2.conv]"].prune()

        assert pruner.model.get_submodule("cv2.conv").in_channels == 12
        torch.testing.assert_close(_run(pruner.model, x), _run(ref, x))

    def test_post_add_relu_is_pruned_with_its_block(self):
        """``SharedReLUBlock`` calls its ReLU only inside the block and after the add."""
        model = SharedReLUBlock().eval()
        x = torch.randn(1, 4, 8, 8)
        pruner = dp.DepthPruner(model, x)

        [group] = _residuals(pruner)
        group.prune()

        torch.testing.assert_close(_run(pruner.model, x), x)
        assert "relu" not in dict(pruner.model.named_modules())

    def test_relu_shared_with_another_block_survives(self):
        torch.manual_seed(0)
        model = ReLUSharedByTwoBlocks().eval()
        x = torch.randn(1, 4, 8, 8)
        with torch.no_grad():
            expected = model.relu(x + model.conv_a(x))
        pruner = dp.DepthPruner(model, x)

        group = _by_label(pruner)["addition[conv_b]"]
        assert "relu" not in group.root_spec.member_names
        group.prune()

        torch.testing.assert_close(_run(pruner.model, x), expected)
        relu_calls = [
            n for n in pruner.model.graph.nodes
            if n.op == "call_module" and n.target == "relu"
        ]
        assert len(relu_calls) == 1

    def test_second_basic_block_takes_its_post_add_relu(self):
        """No ReLU is left stacked on the previous block's post-add ReLU."""
        resnet = pytest.importorskip("torchvision.models.resnet")
        torch.manual_seed(0)
        model = nn.Sequential(resnet.BasicBlock(4, 4), resnet.BasicBlock(4, 4)).eval()
        x = torch.randn(1, 4, 8, 8)
        ref = copy.deepcopy(model)
        ref[1] = nn.Identity()
        pruner = dp.DepthPruner(model, x)

        _by_label(pruner)["addition[1.conv2]"].prune()

        torch.testing.assert_close(_run(pruner.model, x), _run(ref, x))
        assert not any(name.startswith("1.") for name, _ in pruner.model.named_modules())
        [last] = [n for n in pruner.model.graph.nodes if n.op == "output"][0].all_input_nodes
        # Tracing gives the block's second (post-add) ReLU call its own copy.
        assert last.op == "call_module" and last.target == "0.relu_call1"

    def test_post_add_relu_and_bn_are_pruned_with_their_block(self):
        torch.manual_seed(0)
        model = nn.Sequential(PostActBlock(), nn.Conv2d(4, 4, 1)).eval()
        x = torch.randn(1, 4, 8, 8)
        ref = copy.deepcopy(model)
        ref[0] = nn.Identity()
        pruner = dp.DepthPruner(model, x)

        [group] = _residuals(pruner)
        assert {"0.relu", "0.bn"} <= group.root_spec.member_names
        assert "1" not in group.root_spec.member_names
        group.prune()

        torch.testing.assert_close(_run(pruner.model, x), _run(ref, x))

    def test_outer_residual_surfaces_after_inner_is_pruned(self):
        pruner = dp.DepthPruner(Nested().eval(), torch.randn(1, 4, 8, 8))
        [inner] = _residuals(pruner)
        assert inner.label == "addition[inner.cv2.conv]"

        inner.prune()

        [outer] = _residuals(pruner)
        assert outer.label == "addition[post.conv]"

    @pytest.mark.parametrize(
        "make_model", [lambda: SkipFirstSum(n=3), SharedNormSum],
        ids=["skip-first", "shared-norm"],
    )
    def test_sum_prune_equals_zeroed_terms(self, make_model):
        """The skip feeds a partial sum, not the root add it replaces."""
        torch.manual_seed(0)
        model = make_model().eval()
        x = torch.randn(2, D)
        ref = copy.deepcopy(model)
        for module in ref.modules():
            if isinstance(module, nn.Linear):
                module.weight.data.zero_()
        pruner = dp.DepthPruner(model, x)

        [group] = _residuals(pruner)
        group.prune()

        torch.testing.assert_close(_run(pruner.model, x), _run(ref, x))
        assert not list(pruner.model.parameters())


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


class _NoResidualImportance(dp.DepthImportance):
    """Stand-in scorer that does not support residual groups."""

    def score_group(self, group) -> float:
        return 0.0


class TestScoring:
    def test_aggregate_scores_every_member_parameter(self):
        mag = tp.importance.GroupMagnitudeImportance(p=2)
        pruner = _lm_pruner(_lm(), depth_importance=dp.AggregateDepthImportance(scorer=mag))
        group = _by_label(pruner)[LAYER0_ATTN]
        assert dp.detect_regime(group) is dp.PruneRegime.ADDITION

        members = ["layers.0.input_layernorm"] + [
            f"layers.0.self_attn.{p}" for p in ("q_proj", "k_proj", "v_proj", "o_proj")
        ]
        expected = sum(
            p.detach().pow(2).sum().item()
            for name in members
            for p in pruner.model.get_submodule(name).parameters()
        )
        assert pruner.depth_importance.score_group(group) == pytest.approx(expected)

    def test_scorer_without_residual_support_is_refused(self):
        with pytest.raises(ValueError, match="residual_groups=False"):
            _lm_pruner(_lm(), depth_importance=_NoResidualImportance())
        pruner = _lm_pruner(
            _lm(), depth_importance=_NoResidualImportance(), residual_groups=False,
        )
        assert not _residuals(pruner)

    def test_one_shot_override_is_refused(self):
        pruner = _lm_pruner(_lm())
        with pytest.raises(TypeError, match="residual_groups=False"):
            pruner.get_pruning_groups(depth_importance=_NoResidualImportance())


X_IN = torch.randn(4, D)


def _output(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    out = model(x)
    return out.logits if hasattr(out, "logits") else out


def _squared_output_loss(x: torch.Tensor):
    def forward_fn(model: nn.Module) -> None:
        _output(model, x.clone().requires_grad_(True)).pow(2).sum().backward()

    return forward_fn


def _activation_pruner(model: nn.Module, x: torch.Tensor, **kwargs):
    depth = dp.DepthActivationImportance()
    return dp.DepthPruner(model, x, depth_importance=depth, **kwargs), depth


def _angular_last(x: torch.Tensor, z: torch.Tensor) -> float:
    """PruneMe angular distance of the last token, mean over the batch."""
    if x.dim() >= 3:
        x, z = x[:, -1], z[:, -1]
    x = x.detach().float()
    z = z.detach().float()
    x = x / x.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    z = z / z.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    cosine = (x * z).sum(dim=-1).clamp(-1.0, 1.0)
    return float((torch.acos(cosine) / torch.pi).mean())


def _hand_score(split, x: torch.Tensor) -> float:
    """``Σ |(Z − X) ⊙ ∇Z|`` for ``split(inp) -> (X, Z, output)`` under the same loss."""
    inp = x.clone().requires_grad_(True)
    skip, z, out = split(inp)
    z.retain_grad()
    out.pow(2).sum().backward()
    return float(((z - skip) * z.grad).abs().sum())


class TestActivationScore:
    """``DepthActivationImportance`` scores a residual group as ``Σ |(Z − X) ⊙ ∇Z|``."""

    def _score(self, model: nn.Module, x: torch.Tensor = X_IN) -> float:
        pruner, depth = _activation_pruner(model, x)
        depth.calibrate(pruner.model, _squared_output_loss(x))
        [group] = _residuals(pruner)
        return depth.score_group(group)

    def test_one_term(self):
        torch.manual_seed(0)
        model = SkipFirstSum(n=1).eval()
        ref = copy.deepcopy(model)

        def split(x):
            z = x + ref.terms[0](x)
            return x, z, z

        assert self._score(model) == pytest.approx(_hand_score(split, X_IN), rel=1e-5)

    def test_angular_last_token_averages_forwards(self):
        torch.manual_seed(0)
        model = SkipFirstSum(n=1).eval()
        x1 = torch.randn(2, 4, D)
        x2 = torch.randn(2, 4, D)
        depth = dp.DepthAngularImportance()
        pruner = dp.DepthPruner(model, x1, depth_importance=depth)

        def forward_fn(traced: nn.Module) -> None:
            _squared_output_loss(x1)(traced)
            _squared_output_loss(x2)(traced)

        depth.calibrate(pruner.model, forward_fn)
        [group] = _residuals(pruner)
        with torch.no_grad():
            a1 = _angular_last(x1, x1 + model.terms[0](x1))
            a2 = _angular_last(x2, x2 + model.terms[0](x2))
        assert depth.score_group(group) == pytest.approx(0.5 * (a1 + a2), rel=1e-5)

    def test_angular_kernel_compares_the_channel_vectors_of_a_feature_map(self):
        """Each spatial position of an NCHW map is one channel vector, as for a token."""
        torch.manual_seed(0)
        x, z = torch.randn(2, 4, 5, 6), torch.randn(2, 4, 5, 6)
        cosine = F.cosine_similarity(x, z, dim=1)
        expected = float((torch.acos(cosine.clamp(-1.0, 1.0)) / torch.pi).mean())
        assert dp.DepthAngularImportance.angular_distance(x, z) == pytest.approx(expected, rel=1e-5)

    def test_layer_scale_branch_ends_in_a_mul(self):
        torch.manual_seed(0)
        model = LayerScaleBlock().eval()
        ref = copy.deepcopy(model)

        def split(x):
            z = x + ref.gamma * ref.lin(x)
            return x, z, z

        assert self._score(model) == pytest.approx(_hand_score(split, X_IN), rel=1e-5)

    def test_cancelling_terms_score_zero(self):
        torch.manual_seed(0)
        model = SkipFirstSum(n=2).eval()
        model.terms[1].weight.data = -model.terms[0].weight.data
        ref = copy.deepcopy(model)

        inp = X_IN.clone().requires_grad_(True)
        o = ref.terms[0](inp)
        z = inp + o + ref.terms[1](inp)
        z.retain_grad()
        z.pow(2).sum().backward()
        per_term = 2 * float((o * z.grad).abs().sum())

        assert self._score(model) <= 1e-5 * per_term

    def test_basic_block_ends_at_its_post_add_relu(self):
        resnet = pytest.importorskip("torchvision.models.resnet")
        torch.manual_seed(0)
        model = resnet.BasicBlock(4, 4).eval()
        ref = copy.deepcopy(model)
        x = torch.randn(1, 4, 8, 8)

        def split(inp):
            out = ref.bn2(ref.conv2(ref.relu(ref.bn1(ref.conv1(inp)))))
            z = torch.relu(out + inp)
            return inp, z, z

        assert self._score(model, x) == pytest.approx(_hand_score(split, x), rel=1e-5)

    def test_in_place_relu_outside_the_block_does_not_change_z(self):
        torch.manual_seed(0)
        # A private producer makes the retained value safe to mutate. Using
        # the caller's input here would introduce an observable alias on prune.
        model = nn.Sequential(nn.Linear(D, D), SkipFirstSum(n=1), nn.ReLU(inplace=True)).eval()
        ref = copy.deepcopy(model)
        pruner, _ = _activation_pruner(copy.deepcopy(model), X_IN)
        [group] = _residuals(pruner)
        assert group.root_spec.spec.end_node == group.root_spec.spec.add_node

        def split(x):
            h = ref[0](x)
            z = h + ref[1].terms[0](h)
            return h, z, torch.relu(z)

        assert self._score(model) == pytest.approx(_hand_score(split, X_IN), rel=1e-5)

    def test_external_in_place_tail_cannot_mutate_callers_input_after_pruning(self):
        model = nn.Sequential(SkipFirstSum(n=1), nn.ReLU(inplace=True)).eval()
        pruner, _ = _activation_pruner(model, X_IN)
        assert not _residuals(pruner)
        assert any("observable downstream mutation" in r.reason for r in pruner.addition_diagnostics)

    def test_sum_written_into_its_skip(self):
        torch.manual_seed(0)
        model = InPlaceSkip().eval()
        ref = copy.deepcopy(model)

        def split(x):
            h = ref.pre(x)
            z = h + ref.f(h)
            return h, z, z

        expected = _hand_score(split, X_IN)
        assert expected > 0
        assert self._score(model) == pytest.approx(expected, rel=1e-5)

    def test_stacked_decoder_shares_z_and_x(self):
        """The attention group's ``Z`` is the MLP group's ``X``."""
        model = _lm()
        ref = copy.deepcopy(model)
        pruner, depth = _activation_pruner(model, TOKENS, excluded={"head", "embed"})
        depth.calibrate(pruner.model, _squared_output_loss(TOKENS))

        outputs = {}

        def keep(module_name):
            def hook(_module, _inputs, out):
                out.retain_grad()
                outputs[module_name] = out
            return hook

        for layer in range(2):
            for name in (f"layers.{layer}.self_attn.o_proj", f"layers.{layer}.mlp.down_proj"):
                ref.get_submodule(name).register_forward_hook(keep(name))
        _output(ref, TOKENS.clone().requires_grad_(True)).pow(2).sum().backward()

        groups = _residuals(pruner)
        assert len(groups) == 4
        for group in groups:
            out = outputs[group.root_spec.representative_name]
            expected = float((out * out.grad).abs().sum())
            assert depth.score_group(group) == pytest.approx(expected, rel=1e-4)

    def test_calibration_restores_the_graph(self):
        pruner, depth = _activation_pruner(SkipFirstSum(n=1).eval(), X_IN)
        gm = pruner.model
        before = ([n.name for n in gm.graph.nodes], gm.code)

        depth.calibrate(gm, _squared_output_loss(X_IN))
        assert ([n.name for n in gm.graph.nodes], gm.code) == before

        def fails(model: nn.Module) -> None:
            model(X_IN)
            raise RuntimeError("boom")

        with pytest.raises(RuntimeError, match="boom"):
            depth.calibrate(gm, fails)
        assert ([n.name for n in gm.graph.nodes], gm.code) == before

    def test_calibrating_another_module_raises(self):
        model = SkipFirstSum(n=1).eval()
        untraced = copy.deepcopy(model)
        pruner, depth = _activation_pruner(model, X_IN)

        with pytest.raises(RuntimeError, match="did not run the traced graph"):
            depth.calibrate(untraced, _squared_output_loss(X_IN))

    def test_uncalibrated_score_raises(self):
        pruner, depth = _activation_pruner(SkipFirstSum(n=1).eval(), X_IN)
        [group] = _residuals(pruner)
        with pytest.raises(ValueError, match="not calibrated for this graph"):
            depth.score_group(group)


# ---------------------------------------------------------------------------
# Real decoders under torch.export
# ---------------------------------------------------------------------------


@pytest.fixture
def qwen3():
    return _qwen3()


def _qwen3(depth_importance: dp.DepthImportance | None = None):
    model = tiny_qwen3(num_hidden_layers=2, use_cache=False)
    ref = copy.deepcopy(model)
    ids = torch.randint(0, 100, (1, 8))
    overrides = {} if depth_importance is None else {"depth_importance": depth_importance}
    return ref, ids, make_qwen3_pruner(model, ids, residual_groups=True, **overrides)


class TestQwen3Dynamo:
    def test_trace_preserves_rope_and_held_out_outputs(self, monkeypatch):
        model = tiny_qwen3(num_hidden_layers=2, use_cache=False)
        trace_ids = torch.randint(0, 100, (1, 8))
        held_ids = torch.randint(0, 100, (1, 8))
        expected = _run(model, held_ids).clone()
        rotary = model.model.rotary_emb
        buffers = {name: buf for name, buf in rotary._buffers.items() if buf is not None}
        saved = {name: buf.clone() for name, buf in buffers.items()}
        real_export = torch.export.export

        def corrupt_after_export(*args, **kwargs):
            ep = real_export(*args, **kwargs)
            for name, buf in rotary.named_buffers():
                if "inv_freq" in name:
                    buf.zero_()
            return ep

        monkeypatch.setattr(torch.export, "export", corrupt_after_export)
        pruner = _dynamo(model, trace_ids, output_transform=lambda out: out.logits)

        assert pruner._fx_graph is not None
        for name, buf in buffers.items():
            assert rotary._buffers[name] is buf
            torch.testing.assert_close(buf, saved[name], rtol=0, atol=0)
        actual = _run(pruner.model, held_ids)
        torch.testing.assert_close(actual, expected)
        labels = held_ids[:, 1:].reshape(-1)
        expected_nll = F.cross_entropy(expected[:, :-1].reshape(-1, model.config.vocab_size), labels)
        actual_nll = F.cross_entropy(actual[:, :-1].reshape(-1, model.config.vocab_size), labels)
        assert torch.isfinite(actual_nll)
        torch.testing.assert_close(actual_nll, expected_nll)

    def test_activation_scores_every_residual_group(self):
        depth = dp.DepthActivationImportance()
        _, ids, pruner = _qwen3(depth)

        def forward_fn(model: nn.Module) -> None:
            model.get_submodule("model.embed_tokens").weight.requires_grad_(True)
            _output(model, ids).float().pow(2).mean().backward()

        depth.calibrate(pruner.model, forward_fn)

        groups = _residuals(pruner)
        assert len(groups) == 4
        assert all(math.isfinite(depth.score_group(g)) for g in groups)

    def test_two_residual_groups_per_layer(self, qwen3):
        ref, _, pruner = qwen3
        groups = dp.discover_pruning_groups(pruner)
        labels = {g.label for g in groups}
        assert labels == {
            f"addition[model.layers.{i}.{name}]"
            for i in (0, 1) for name in ("self_attn.o_proj", "mlp.down_proj")
        }

        attn = next(
            g.root_spec for g in groups
            if g.label == "addition[model.layers.0.self_attn.o_proj]"
        )
        prefix = "model.layers.0.self_attn."
        assert {prefix + p for p in ("q_proj", "k_proj", "v_proj", "o_proj",
                                     "q_norm", "k_norm")} <= set(attn.spec.member_modules)
        layer = ref.model.layers[0]
        expected = sum(
            p.numel()
            for m in (layer.self_attn, layer.input_layernorm)
            for p in m.parameters()
        )
        # The inlined input_layernorm weight is covered even though its
        # first cast is shared with the skip.
        assert sum(p.numel() for p in attn.member_parameters()) == expected

    def test_prune_attention_residual_matches_zeroed_o_proj(self, qwen3):
        ref, ids, pruner = qwen3
        ref.model.layers[0].self_attn.o_proj.weight.data.zero_()
        group = next(
            g for g in dp.discover_pruning_groups(pruner)
            if g.label == "addition[model.layers.0.self_attn.o_proj]"
        )

        group.prune()

        torch.testing.assert_close(_run(pruner.model, ids), _run(ref, ids))
        assert all(
            not name.startswith("model.layers.0.self_attn")
            for name, _ in pruner.model.named_parameters()
        )

    def test_last_mlp_keeps_the_final_norm(self, qwen3):
        ref, ids, pruner = qwen3
        ref.model.layers[1].mlp.down_proj.weight.data.zero_()
        group = next(
            g for g in dp.discover_pruning_groups(pruner)
            if g.label == "addition[model.layers.1.mlp.down_proj]"
        )
        assert "model.norm" not in group.root_spec.member_names

        group.prune()

        torch.testing.assert_close(_run(pruner.model, ids), _run(ref, ids))
        assert "model.norm" in dict(pruner.model.named_modules())


@pytest.fixture
def cohere():
    """Two parallel layers, each ``x + attn(ln(x)) + mlp(ln(x))``."""
    transformers = pytest.importorskip("transformers")
    config = transformers.CohereConfig(
        vocab_size=100, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
        use_cache=False,
    )
    torch.manual_seed(0)
    model = transformers.CohereForCausalLM(config).eval()
    ref = copy.deepcopy(model)
    ids = torch.randint(0, 100, (1, 8))
    mag = tp.importance.GroupMagnitudeImportance()
    pruner = dp.DepthPruner(
        model=model,
        example_inputs=ids,
        output_transform=lambda out: out.logits,
        graph_builder_cls=dp.DynamoGraphBuilder,
        customized_pruners={nn.SiLU: dp.OperationPruner()},
        excluded={"lm_head", "embed_tokens"},
        width_importance=mag,
        depth_importance=dp.AggregateDepthImportance(scorer=mag),
    )
    return ref, ids, pruner


class TestCohereDynamo:
    def test_one_residual_group_per_parallel_layer(self, cohere):
        ref, _, pruner = cohere
        groups = dp.discover_pruning_groups(pruner)
        assert [g.label for g in groups] == [
            f"addition[model.layers.{i}.mlp.down_proj]" for i in (0, 1)
        ]

        layer0 = groups[0].root_spec
        prefix = "model.layers.0."
        assert {prefix + p for p in ("self_attn.q_proj", "self_attn.o_proj",
                                     "mlp.gate_proj", "mlp.down_proj")} <= set(
            layer0.spec.member_modules
        )
        # The input_layernorm weight is read through a ``.to(float32)``
        # cast that the skip does not reach.
        assert sum(p.numel() for p in layer0.member_parameters()) == sum(
            p.numel() for p in ref.model.layers[0].parameters()
        )

    def test_prune_parallel_layer_matches_zeroed_projections(self, cohere):
        ref, ids, pruner = cohere
        layer = ref.model.layers[0]
        layer.self_attn.o_proj.weight.data.zero_()
        layer.mlp.down_proj.weight.data.zero_()

        dp.discover_pruning_groups(pruner)[0].prune()

        torch.testing.assert_close(_run(pruner.model, ids), _run(ref, ids))
        assert not any(
            name.startswith("model.layers.0.") for name, _ in pruner.model.named_parameters()
        )


class TestDynamoFlatten:
    def test_two_input_norm_is_inlined_and_matches_eager(self):
        """A kept call would run ``norm(gate, hidden)``: unflatten lists the gate first."""
        model = GatedNormBlock().eval()
        ref = copy.deepcopy(model)
        pruner = _dynamo(model, norm_types=dp.TORCH_NORMS | {GatedRMSNorm})

        assert pruner._fx_graph is not None
        assert "norm" not in {n.target for n in pruner.model.graph.nodes if n.op == "call_module"}
        torch.testing.assert_close(_run(pruner.model, X_SEQ), _run(ref, X_SEQ))

    def test_wrapper_and_raw_exports_match_their_reference(self):
        wrapped = _dynamo(ReturnsLogitsObject().eval(), output_transform=lambda out: out.logits)
        raw = _dynamo(NestedOutputs().eval())

        assert wrapped._fx_graph is not None and raw._fx_graph is not None
        assert wrapped._graph_builder._try_export_and_flatten()[1]
        assert not raw._graph_builder._try_export_and_flatten()[1]

    def test_output_check_reports_structure_value_and_error(self):
        ref = NestedOutputs().eval()

        def raises(_):
            raise RuntimeError("boom")

        def check(flat):
            return output_mismatch(flat, ref, ref, X_SEQ)

        assert check(symbolic_trace(ref)) is None
        assert check(lambda x: ref(x)[0]) == "1 output tensors, expected 3"
        assert check(lambda x: (ref(x)[0][:, :1], ref(x)[1])) == (
            "output 0 is (2, 1, 16) torch.float32, expected (2, 3, 16) torch.float32"
        )
        assert check(lambda x: (ref(x)[0] + 1, ref(x)[1])).startswith("output 0 differs")
        assert check(raises) == "the flat graph raised RuntimeError: boom"

    @pytest.mark.parametrize("training", [False, True], ids=["eval", "training"])
    def test_mismatch_raises_tracing_error(self, monkeypatch, training):
        from depth_pruning.graph.export import parity

        monkeypatch.setattr(parity, "output_mismatch", lambda *args: "forced difference")
        with pytest.raises(dp.TracingError, match="does not reproduce the model \\(forced difference\\)"):
            _dynamo(NestedOutputs().train(training), residual_groups=False)

    def test_output_check_leaves_buffers_and_rng_untouched(self):
        model = StatefulRandom().eval()
        rng = torch.get_rng_state()

        pruner = _dynamo(model, residual_groups=False)

        # Both runs drew the same noise, and neither left a trace.
        assert pruner._fx_graph is not None
        assert model.calls.item() == 0
        assert torch.equal(torch.get_rng_state(), rng)


class TestDynamoBufferPreservation:
    @pytest.fixture
    def buffered(self):
        model = BufferedLinear().eval()
        bindings = dict(model._buffers)
        saved = {name: buf.clone() for name, buf in bindings.items() if buf is not None}
        non_persistent = model._non_persistent_buffers_set.copy()
        rng = torch.get_rng_state()
        yield model
        for name, buf in bindings.items():
            assert model._buffers[name] is buf
            if buf is not None:
                torch.testing.assert_close(buf, saved[name], rtol=0, atol=0)
        assert model._non_persistent_buffers_set.intersection(bindings) == non_persistent
        assert torch.equal(torch.get_rng_state(), rng)

    @staticmethod
    def corrupt(model, *, replace=False):
        if replace:
            model.register_buffer("scale", torch.zeros_like(model.scale), persistent=True)
        else:
            model.scale.zero_()
        model.optional = torch.ones_like(model.scale)
        torch.rand(4)

    @pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS is unavailable")
    def test_mps_restores_buffer_copies(self, monkeypatch):
        model = BufferedLinear().eval().to("mps")
        inputs = X_SEQ.to("mps")
        expected = _run(model, inputs).cpu()
        original = model.scale
        saved = original.cpu().clone()
        rng_cpu, rng_mps = torch.get_rng_state(), torch.mps.get_rng_state()
        real_export = torch.export.export

        def corrupt_after_export(*args, **kwargs):
            ep = real_export(*args, **kwargs)
            self.corrupt(model)
            torch.rand(4, device="mps")
            return ep

        monkeypatch.setattr(torch.export, "export", corrupt_after_export)
        pruner = _dynamo(model, inputs, residual_groups=False)

        assert pruner._fx_graph is not None
        assert model.scale is original
        torch.testing.assert_close(model.scale.cpu(), saved, rtol=0, atol=0)
        assert torch.equal(torch.get_rng_state(), rng_cpu)
        assert torch.equal(torch.mps.get_rng_state(), rng_mps)
        torch.testing.assert_close(_run(pruner.model, inputs).cpu(), expected)

    @pytest.mark.parametrize("replace", [False, True], ids=["in-place", "replacement"])
    @pytest.mark.parametrize("training", [False, True], ids=["eval", "training"])
    def test_export_restores_before_unflatten(self, buffered, monkeypatch, replace, training):
        from torch.export import unflatten

        model = buffered.train(training)
        original = model.scale
        expected = _run(model, X_SEQ).clone()
        rng = torch.get_rng_state()
        real_export = torch.export.export

        def corrupt_after_export(*args, **kwargs):
            ep = real_export(*args, **kwargs)
            self.corrupt(model, replace=replace)
            return ep

        def check_before_unflatten(ep):
            assert model.scale is original and model.scale_alias is original
            assert model.optional is None
            assert torch.equal(torch.get_rng_state(), rng)
            return unflatten(ep)

        monkeypatch.setattr(torch.export, "export", corrupt_after_export)
        monkeypatch.setattr(torch.export, "unflatten", check_before_unflatten)
        pruner = _dynamo(model, residual_groups=False)

        assert pruner._fx_graph is not None
        torch.testing.assert_close(_run(pruner.model, X_SEQ), expected)

    def test_failed_export_restores_state(self, buffered, monkeypatch):
        def failed_export(*args, **kwargs):
            self.corrupt(buffered, replace=True)
            raise RuntimeError("export corrupted state")

        monkeypatch.setattr(torch.export, "export", failed_export)
        with pytest.raises(dp.TracingError, match="export corrupted state"):
            _dynamo(buffered, dynamic_shapes=False, residual_groups=False)

    def test_static_retry_starts_from_original_state(self, buffered, monkeypatch):
        saved = buffered.scale.clone()
        rng = torch.get_rng_state()
        real_export = torch.export.export
        calls = []

        def retrying_export(*args, **kwargs):
            calls.append("dynamic_shapes" in kwargs)
            torch.testing.assert_close(buffered.scale, saved, rtol=0, atol=0)
            assert torch.equal(torch.get_rng_state(), rng)
            if "dynamic_shapes" in kwargs:
                self.corrupt(buffered)
                raise RuntimeError("retry with static shapes")
            return real_export(*args, **kwargs)

        monkeypatch.setattr(torch.export, "export", retrying_export)
        pruner = _dynamo(
            buffered, dynamic_shapes=({0: torch.export.Dim.AUTO},), residual_groups=False,
        )

        assert calls == [True, False, False]  # The last one is the second trace, which explains the first.
        assert pruner._fx_graph is not None

    def test_raw_retry_restores_failed_flatten_state(self, buffered, monkeypatch):
        from depth_pruning.graph.export import flatten

        saved = buffered.scale.clone()
        rng = torch.get_rng_state()
        real_export = torch.export.export
        real_flatten = flatten.flatten_module_graph
        attempts = []

        def checked_export(*args, **kwargs):
            torch.testing.assert_close(buffered.scale, saved, rtol=0, atol=0)
            assert torch.equal(torch.get_rng_state(), rng)
            return real_export(*args, **kwargs)

        def failed_wrapper_flatten(*args, **kwargs):
            attempts.append(kwargs["strip_prefix"])
            if kwargs["strip_prefix"]:
                self.corrupt(buffered, replace=True)
                raise RuntimeError("wrapper flatten corrupted state")
            return real_flatten(*args, **kwargs)

        monkeypatch.setattr(torch.export, "export", checked_export)
        monkeypatch.setattr(flatten, "flatten_module_graph", failed_wrapper_flatten)
        pruner = _dynamo(buffered, output_transform=lambda out: out, residual_groups=False)

        assert attempts == ["model", ""]
        assert pruner._fx_graph is not None

    @pytest.mark.parametrize("stage", ["probe", "mismatch", "exception"])
    def test_later_failures_restore_state(self, buffered, monkeypatch, stage):
        from depth_pruning.graph.export import parity

        def fail(*args):
            self.corrupt(buffered, replace=True)
            if stage == "exception":
                raise RuntimeError("unexpected probe error")
            return False if stage == "probe" else "forced mismatch"

        target = "output_mismatch" if stage == "mismatch" else "probe_compatibility"
        monkeypatch.setattr(parity, target, fail)
        if stage == "exception":
            with pytest.raises(RuntimeError, match="unexpected probe error"):
                _dynamo(buffered, residual_groups=False)
        else:
            with pytest.raises(dp.TracingError):
                _dynamo(buffered, residual_groups=False)

    def test_new_lifted_buffer_remains_usable(self, buffered, monkeypatch):
        from depth_pruning.graph.export import flatten

        expected = _run(buffered, X_SEQ).clone()
        real_flatten = flatten.flatten_module_graph

        def flatten_with_lifted_buffer(*args, **kwargs):
            flat = real_flatten(*args, **kwargs)
            lifted = buffered.scale.clone()
            buffered.register_buffer("lifted_tensor_test", lifted)
            flat.register_buffer("lifted_tensor_test", lifted)
            for node in flat.graph.nodes:
                if node.op == "get_attr" and node.target == "scale":
                    node.target = "lifted_tensor_test"
            flat.recompile()
            return flat

        monkeypatch.setattr(flatten, "flatten_module_graph", flatten_with_lifted_buffer)
        pruner = _dynamo(buffered, residual_groups=False)

        assert pruner._fx_graph is not None
        assert pruner.model.lifted_tensor_test is buffered.lifted_tensor_test
        torch.testing.assert_close(_run(pruner.model, X_SEQ), expected)


class TestQwen3_5Dynamo:
    def test_traced_graph_matches_eager(self, qwen3_5):
        ref, ids, pruner = qwen3_5
        assert pruner._fx_graph is not None
        torch.testing.assert_close(_run(pruner.model, ids), _run(ref, ids))

    def test_every_block_is_a_residual_group(self, qwen3_5):
        _, _, pruner = qwen3_5
        assert {g.label for g in _residuals(pruner)} == {
            *(f"addition[model.layers.{i}.linear_attn.out_proj]" for i in range(3)),
            "addition[model.layers.3.self_attn.o_proj]",
            *(f"addition[model.layers.{i}.mlp.down_proj]" for i in range(4)),
        }

    def test_activation_taylor_scores_every_group(self, qwen3_5):
        _, ids, pruner = qwen3_5
        depth = pruner.depth_importance

        def forward_fn(model: nn.Module) -> None:
            model.get_submodule("model.embed_tokens").weight.requires_grad_(True)
            _output(model, ids).float().pow(2).mean().backward()

        depth.calibrate(pruner.model, forward_fn)

        groups = _residuals(pruner)
        assert groups, "expected Qwen3.5 addition groups for Taylor scoring"
        assert all(math.isfinite(depth.score_group(g)) for g in groups)

    def test_prune_linear_attention_matches_zeroed_out_proj(self, qwen3_5):
        ref, ids, pruner = qwen3_5
        ref.model.layers[0].linear_attn.out_proj.weight.data.zero_()
        group = next(
            g for g in _residuals(pruner)
            if g.label == "addition[model.layers.0.linear_attn.out_proj]"
        )
        assert group.root_spec.spec.mutation_nodes

        group.prune()

        torch.testing.assert_close(_run(pruner.model, ids), _run(ref, ids))
        assert not any(
            name.startswith("model.layers.0.linear_attn")
            for name, _ in pruner.model.named_parameters()
        )


class TestLazyDependencyGraph:
    """Residual groups never read Torch-Pruning's graph, so it is built on demand."""

    @pytest.fixture
    def builds(self, monkeypatch):
        count = {"n": 0}
        original = tp.dependency.DependencyGraph.build_dependency

        def counting(self, *args, **kwargs):
            count["n"] += 1
            return original(self, *args, **kwargs)

        monkeypatch.setattr(tp.dependency.DependencyGraph, "build_dependency", counting)
        return count

    @staticmethod
    def _residual_only():
        depth = dp.DepthAngularImportance()
        pruner = _lm_pruner(_lm(), excluded={"head", "embed"}, depth_importance=depth)
        return pruner, depth

    def test_residual_only_flow_never_builds_it(self, builds):
        pruner, depth = self._residual_only()
        depth.calibrate(pruner.model, lambda model: model(TOKENS))
        pruner.step(n=2)
        assert builds["n"] == 0

    def test_repeated_access_builds_once(self, builds):
        pruner, _ = self._residual_only()
        graph = pruner.dep_graph
        assert pruner.dep_graph is graph
        assert builds["n"] == 1

    def test_prune_invalidates_it_and_the_rebuild_sees_the_current_model(self, builds):
        pruner, _ = self._residual_only()
        assert pruner.dep_graph is not None
        o_proj = pruner.name_to_module["layers.0.self_attn.o_proj"]

        _by_label(pruner)[LAYER0_ATTN].prune()

        assert builds["n"] == 1
        rebuilt = pruner.dep_graph
        assert builds["n"] == 2
        assert o_proj not in rebuilt.module2node

    def test_calibration_is_stale_after_a_prune(self):
        pruner, depth = self._residual_only()
        depth.calibrate(pruner.model, lambda model: model(TOKENS))
        assert math.isfinite(depth.score_group(_by_label(pruner)[LAYER0_MLP]))

        _by_label(pruner)[LAYER0_ATTN].prune()

        with pytest.raises(ValueError, match="not calibrated for this graph"):
            depth.score_group(_by_label(pruner)[LAYER0_MLP])

    def test_projection_groups_still_build_it(self, builds):
        dp.discover_pruning_groups(_lm_pruner(_lm(), residual_groups=False))
        assert builds["n"] >= 1
