"""The region a set of modules spans: one entry, a meeting point, one exit.

The toy graphs are traced symbolically; tiny Qwen3 and the inlined norm
check the export path, whose graphs carry module scopes and lifted tensors.
"""

from __future__ import annotations

import operator

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from torch.fx import GraphModule, symbolic_trace

import depth_pruning as dp
from depth_pruning.custom.region import ModuleRegion, find_module_region
from tests.helpers.qwen import make_qwen3_pruner, tiny_qwen3

QKV = ("q_proj", "k_proj", "v_proj")


def _rotate(t):
    return torch.cat((-t[..., 4:], t[..., :4]), dim=-1)


class _SwiGLU(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj, self.up_proj, self.down_proj = nn.Linear(16, 32), nn.Linear(16, 32), nn.Linear(32, 16)

    def forward(self, x):
        return x + self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _Attention(nn.Module):
    """Self-attention over heads of 8, varied by *kind*.

    ``side`` is a rotary table, or the mask of ``eager`` attention, or the
    encoder states of ``cross`` attention.
    """

    def __init__(self, kind: str = "rope"):
        super().__init__()
        self.kind = kind
        self.q_proj, self.k_proj, self.v_proj = (nn.Linear(16, 32) for _ in range(3))
        self.q_norm = nn.LayerNorm(8)
        self.extra = nn.Linear(32, 32)
        self.o_proj = nn.Linear(32, 16)

    def forward(self, x, side):
        b, s = x.size(0), x.size(1)
        kv_input = side if self.kind == "cross" else x
        q = self.q_proj(x)
        if self.kind == "extra":
            q = self.extra(q)
        if self.kind == "twice":
            q = q + self.q_proj(x)
        q = self.q_norm(q.view(b, s, -1, 8)).transpose(1, 2)
        k = self.k_proj(kv_input).view(b, s, -1, 8).transpose(1, 2)
        v = self.v_proj(kv_input).view(b, s, -1, 8).transpose(1, 2)
        if self.kind in ("eager", "cut mask"):
            side = side[..., :k.size(-2)] if self.kind == "cut mask" else side
            out = torch.softmax(q @ k.transpose(-2, -1) * 0.125 + side, -1) @ v
        else:
            if self.kind != "cross":
                q = q * side + _rotate(q) * side
                k = k * side + _rotate(k) * side
            out = F.scaled_dot_product_attention(q, k, v)
        y = self.o_proj(out.transpose(1, 2).reshape(b, s, -1))
        if self.kind == "size":
            y = y * q.size(-1)
        return (x + y, k) if self.kind == "cache" else x + y


class _Chained(nn.Module):
    """A low-rank member chain, down → norm → up, gated by a third member."""

    def __init__(self):
        super().__init__()
        self.down, self.norm, self.up = nn.Linear(16, 8), nn.LayerNorm(8), nn.Linear(8, 32)
        self.gate, self.out = nn.Linear(16, 32), nn.Linear(32, 16)

    def forward(self, x):
        return x + self.out(self.up(self.norm(self.down(x))) * F.silu(self.gate(x)))


def _traced(model: nn.Module, members) -> tuple[GraphModule, ModuleRegion | str]:
    gm = symbolic_trace(model)
    return gm, find_module_region(gm, members, lambda name: isinstance(gm.get_submodule(name), nn.Linear))


def _call(gm: GraphModule, name: str):
    return next(n for n in gm.graph.nodes if n.op == "call_module" and n.target == name)


def test_swiglu():
    gm, region = _traced(_SwiGLU(), ("gate_proj", "up_proj"))
    gate, up = _call(gm, "gate_proj"), _call(gm, "up_proj")
    assert region.entry.op == "placeholder" and region.calls == (gate, up)
    assert region.meet is region.exit and region.meet.target is operator.mul
    assert set(region.exit.users) == {_call(gm, "down_proj")}
    assert region.nodes == {gate, up, region.meet, next(iter(gate.users))}
    assert region.coupled == region.scopes == region.attrs == ()


def test_attention_with_rotary_side_inputs():
    gm, region = _traced(_Attention("rope"), QKV)
    assert region.entry.name == "x"
    assert region.meet.target is F.scaled_dot_product_attention
    assert set(region.exit.users) == {_call(gm, "o_proj")}
    assert region.coupled == ("q_norm",)
    side = next(n for n in gm.graph.nodes if n.name == "side")
    rotary = [user for user in side.users]
    assert rotary and all(node in region.nodes for node in rotary) and side not in region.nodes


def _source(node):
    """The module call that *node* reshapes, following first arguments back."""
    while node.op != "call_module":
        node = node.args[0]
    return node


def test_eager_attention_with_a_mask_add():
    gm, region = _traced(_Attention("eager"), QKV)
    # The meeting point multiplies the attention weights by V's heads.
    assert region.meet.target is operator.matmul and _source(region.meet.args[1]) is _call(gm, "v_proj")
    assert set(region.exit.users) == {_call(gm, "o_proj")}
    mask_add = next(n for n in region.nodes if n.target is operator.add)
    assert any(n.name == "side" for n in mask_add.all_input_nodes)


def test_a_size_read_by_a_mask_that_only_the_region_reads_stays_with_it():
    """The mask is cut to the number of keys. The prune erases the cut as well, and so the size that it reads."""
    gm, region = _traced(_Attention("cut mask"), QKV)
    size = next(n for n in gm.graph.nodes if n.op == "call_method" and n.target == "size" and n.args[1:] == (-2,))
    assert size.args[0] in region.nodes and not region.nodes.intersection(size.users)
    assert set(region.exit.users) == {_call(gm, "o_proj")}


def test_chained_members():
    gm, region = _traced(_Chained(), ("down", "up", "gate"))
    assert region.entry.name == "x" and region.coupled == ("norm",)
    assert region.meet is region.exit and region.meet.target is operator.mul
    assert set(region.exit.users) == {_call(gm, "out")}


@pytest.mark.parametrize("kind, members, reason", [
    ("cross", QKV, "the members read 2 different values from outside the region: x, side"),
    ("twice", QKV, "q_proj is called 2 times"),
    ("extra", QKV, "extra lies between the members and the node where their paths meet"),
    ("rope", ("q_proj", "k_proj"), "v_proj feeds only the region but is not a member"),
    ("rope", ("q_proj", "missing"), "missing is not called in the graph"),
])
def test_rejections(kind, members, reason):
    assert _traced(_Attention(kind), members)[1] == reason


def test_a_cache_output_rejects_the_region():
    gm, reason = _traced(_Attention("cache"), QKV)
    returned_keys = next(n for n in gm.graph.nodes if n.op == "output").args[0][1]
    assert reason == f"{returned_keys.name} leaves the region as a graph output before the members' paths meet"


def test_a_size_read_outside_rejects_the_region():
    gm, reason = _traced(_Attention("size"), QKV)
    size = next(n for n in gm.graph.nodes if n.op == "call_method" and n.target == "size" and n.args[1:] == (-1,))
    (user,) = size.users
    assert reason == f"{size.name}, a size read inside the region, is used outside it by {user.name}"


def test_qwen3_export_regions():
    """Q/K/V meet at SDPA and leave at o_proj's input; gate and up meet at their product."""
    pruner = make_qwen3_pruner(tiny_qwen3(num_hidden_layers=2))
    gm, is_transform = pruner.model, pruner.group_builder.classifier.is_transform_fqn
    attn = "model.layers.0.self_attn"
    region = find_module_region(gm, tuple(f"{attn}.{name}" for name in QKV), is_transform)
    q_call = _call(gm, f"{attn}.q_proj")
    assert region.entry is q_call.args[0] and len(set(region.entry.users)) == 3
    assert region.meet.target is torch.ops.aten.scaled_dot_product_attention.default
    assert set(region.exit.users) == {_call(gm, f"{attn}.o_proj")}
    assert region.coupled == (f"{attn}.q_norm", f"{attn}.k_norm")
    # The empty key/value cache that export lifts is read only here.
    assert region.attrs and all(attr.startswith(f"{attn}.lifted_tensor") for attr in region.attrs)

    mlp = "model.layers.0.mlp"
    region = find_module_region(gm, (f"{mlp}.gate_proj", f"{mlp}.up_proj"), is_transform)
    assert region.meet is region.exit and set(region.exit.users) == {_call(gm, f"{mlp}.down_proj")}
    assert region.coupled == (f"{mlp}.act_fn",) and region.attrs == ()


class _ScaleNorm(nn.Module):
    """A norm of a class the pruner does not know, which export inlines into its scope."""

    def __init__(self, width: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * self.weight


class _NormedGate(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj, self.up_proj, self.down_proj = nn.Linear(16, 32), nn.Linear(16, 32), nn.Linear(32, 16)
        self.gate_norm = _ScaleNorm(32)

    def forward(self, x):
        return x + self.down_proj(F.silu(self.gate_norm(self.gate_proj(x))) * self.up_proj(x))


class _Wrapped(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = _NormedGate()

    def forward(self, x):
        return self.mlp(x)


def test_an_inlined_norm_is_a_scope_with_its_weight():
    pruner = dp.DepthPruner(_Wrapped().eval(), (torch.randn(2, 5, 16),),
                            graph_builder_cls=dp.DynamoGraphBuilder, residual_groups=False)
    region = find_module_region(pruner.model, ("mlp.gate_proj", "mlp.up_proj"),
                                pruner.group_builder.classifier.is_transform_fqn)
    assert region.coupled == ()
    assert region.scopes == ("mlp.gate_norm",) and region.attrs == ("mlp.gate_norm.weight",)
