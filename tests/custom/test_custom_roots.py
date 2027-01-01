"""Custom roots prune declared modules as one group, through the region they span."""

from __future__ import annotations

import re

import pytest
import torch
import torch.nn.functional as F
from torch import nn

import depth_pruning as dp
from depth_pruning.custom import CustomRoot, CustomRootSpec, HeadScorer, HeadUnit
from depth_pruning.graph.ops import ADDITION_TARGETS
from depth_pruning.pruning.calibration.planning import fx_activation_site
from depth_pruning.pruning.regime import PruneRegime
from depth_pruning.pruning.width.plans import TransformWidthPlan, TransformWidthPlanType
from tests.helpers.models import HEAD_INPUT, HeadAttentionBlock
from tests.helpers.pruners import make_width_pruner
from tests.helpers.qwen import QKV, make_qwen3_pruner, tiny_qwen3

ATTENTION = CustomRoot("attention", QKV, width_unit=HeadUnit())
MLP = CustomRoot("mlp", ("gate_proj", "up_proj"))
IDS = torch.randint(0, 100, (1, 8), generator=torch.Generator().manual_seed(3))


def _qwen3(*, layers: int = 1, roots=(ATTENTION, MLP), model=None, **overrides):
    """Tiny Qwen3 and its exported pruner with *roots* declared."""
    model = tiny_qwen3(num_hidden_layers=layers) if model is None else model
    return model, make_qwen3_pruner(model, IDS, custom_roots=list(roots), **overrides)


def _groups(pruner) -> dict[str, dp.PruningGroup]:
    return {g.label: g for g in dp.discover_pruning_groups(pruner)}


def _params(pruner) -> int:
    return sum(p.numel() for p in pruner.model.parameters())


def _logits(pruner) -> torch.Tensor:
    with torch.no_grad():
        out = pruner.model(IDS)
    return getattr(out, "logits", out)


class _GatedMLP(nn.Module):
    def __init__(self, inner: int = 32):
        super().__init__()
        self.gate_proj, self.up_proj = nn.Linear(16, inner), nn.Linear(16, inner)
        self.down_proj = nn.Linear(inner, 16)

    def forward(self, h):
        return self.down_proj(F.silu(self.gate_proj(h)) * self.up_proj(h))


class _MLPBlock(nn.Module):
    """A pre-norm gated MLP residual, symbolically traced."""

    def __init__(self, inner: int = 32):
        super().__init__()
        self.norm = nn.LayerNorm(16)
        self.mlp = _GatedMLP(inner)

    def forward(self, x):
        return x + self.mlp(self.norm(x))


class _FlatAttention(nn.Module):
    """Q, K and V attended as one head of 16 channels each: no view splits them."""

    def __init__(self):
        super().__init__()
        self.q_proj, self.k_proj, self.v_proj = (nn.Linear(16, 16) for _ in range(3))

    def forward(self, h):
        return F.scaled_dot_product_attention(self.q_proj(h), self.k_proj(h), self.v_proj(h))


class _CrossAttention(nn.Module):
    """Queries read the hidden states, keys and values a memory: two values from outside."""

    def __init__(self):
        super().__init__()
        self.q_proj, self.k_proj, self.v_proj = (nn.Linear(16, 32) for _ in range(3))

    def forward(self, h, memory):
        b, s, m = h.size(0), h.size(1), memory.size(1)
        q = self.q_proj(h).view(b, s, -1, 8).transpose(1, 2)
        k = self.k_proj(memory).view(b, m, -1, 8).transpose(1, 2)
        v = self.v_proj(memory).view(b, m, -1, 8).transpose(1, 2)
        return F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, s, -1)


class _AttentionBlock(nn.Module):
    def __init__(self, attn: nn.Module, width: int):
        super().__init__()
        self.norm = nn.LayerNorm(16)
        self.attn = attn
        self.o_proj = nn.Linear(width, 16)

    def forward(self, x, *memory):
        return x + self.o_proj(self.attn(self.norm(x), *memory))


def _toy_pruner(model: nn.Module, *roots, inputs=(HEAD_INPUT,), **kwargs) -> dp.DepthPruner:
    return make_width_pruner(model, inputs, residual_groups=False, custom_roots=list(roots), **kwargs)


# -- Discovery ----------------------------------------------------------------

def test_declared_blocks_are_one_group_each_and_their_members_no_groups_of_their_own():
    _, pruner = _qwen3(layers=2)
    groups = _groups(pruner)
    assert set(groups) == {label.format(i) for i in (0, 1) for label in (
        "attention[model.layers.{}.self_attn]", "mlp[model.layers.{}.mlp]",
        "model.layers.{}.self_attn.o_proj", "model.layers.{}.mlp.down_proj")}
    assert {g.root_spec.kind for label, g in groups.items() if "[" in label} == {"custom"}
    assert pruner.custom_root_diagnostics == []

    attention = groups["attention[model.layers.0.self_attn]"].root_spec
    assert isinstance(attention, CustomRootSpec)
    assert attention.representative == "model.layers.0.self_attn.q_proj"
    assert attention.member_names == {f"model.layers.0.self_attn.{name}"
                                      for name in (*QKV, "q_norm", "k_norm")}
    mlp = groups["mlp[model.layers.0.mlp]"].root_spec
    assert mlp.representative == "model.layers.0.mlp.gate_proj"
    assert mlp.member_names == {f"model.layers.0.mlp.{name}" for name in ("gate_proj", "up_proj", "act_fn")}
    assert "[0] Custom Root: attention[model.layers.0.self_attn]  (heads unit, HeadScorer, dim-changing)" \
        in str(groups["attention[model.layers.0.self_attn]"])


def test_head_widths_come_from_the_graph():
    model, pruner = _qwen3()
    [match] = [m for m in pruner.unit_scorers() if m.name == "attention"]
    assert match.data == (8, 8, 8)
    counts = pruner.width_unit(match).head_counts(pruner, match)
    names = {module: name.rpartition(".")[2] for name, module in pruner.name_to_module.items()}
    config = model.config
    assert {names[module]: count for module, count in counts.items()} == {
        "q_proj": config.num_attention_heads, "k_proj": config.num_key_value_heads,
        "v_proj": config.num_key_value_heads}


def test_head_widths_come_from_the_graph_on_a_symbolic_trace():
    pruner = _toy_pruner(HeadAttentionBlock(), ATTENTION)
    [match] = pruner.unit_scorers()
    assert (match.parent, match.data) == ("attn", (8, 8, 8))
    assert set(pruner.width_unit(match).head_counts(pruner, match).values()) == {4}


def test_a_single_key_value_head_takes_the_head_width_the_queries_show():
    """One key/value head is viewed as 1 × 8, which splits nothing, so the query heads give its width."""
    model, pruner = _qwen3(model=tiny_qwen3(num_kv_heads=1), roots=[ATTENTION])
    [match] = pruner.unit_scorers()
    assert match.data == (8, 8, 8)
    attn = model.model.layers[0].self_attn
    counts = pruner.width_unit(match).head_counts(pruner, match)
    assert counts == {attn.q_proj: 4, attn.k_proj: 1, attn.v_proj: 1}


@pytest.mark.parametrize("counts", [{"q_proj": 4, "k_proj": 2, "v_proj": 2},
                                    lambda attn: {"q_proj": 4, "k_proj": 2}])
def test_declared_head_counts_that_agree_with_the_graph_are_accepted(counts):
    _, pruner = _qwen3(roots=[CustomRoot("attention", QKV, width_unit=HeadUnit(counts))])
    assert [m.data for m in pruner.unit_scorers()] == [(8, 8, 8)]


@pytest.mark.parametrize("counts, message", [
    ({"k_proj": 4}, "attention[model.layers.0.self_attn]: model.layers.0.self_attn.k_proj is declared with "
                    "4 heads of 4 channels, but a view splits its output channels into 2 × 8"),
    ({"k_proj": 3}, "attention[model.layers.0.self_attn]: 3 heads do not divide the 16 output channels of "
                    "model.layers.0.self_attn.k_proj"),
    ({"o_proj": 2}, "attention[model.layers.0.self_attn]: HeadUnit(num_heads=...) counts the heads of o_proj, "
                    "which are not its members"),
])
def test_declared_head_counts_must_agree_with_the_graph(counts, message):
    with pytest.raises(ValueError, match=re.escape(message)):
        _qwen3(roots=[CustomRoot("attention", QKV, width_unit=HeadUnit(counts))])


def test_a_block_without_a_head_split_needs_declared_counts():
    with pytest.raises(ValueError, match=re.escape(
            "attention[attn]: no view splits the output channels of attn.q_proj into heads; "
            "declare its head count with HeadUnit(num_heads=...)")):
        _toy_pruner(_AttentionBlock(_FlatAttention(), 16), ATTENTION)
    one_head = CustomRoot("attention", QKV, width_unit=HeadUnit({"q_proj": 1, "k_proj": 1, "v_proj": 1}))
    pruner = _toy_pruner(_AttentionBlock(_FlatAttention(), 16), one_head)
    assert [m.data for m in pruner.unit_scorers()] == [(16, 16, 16)]
    assert "attention[attn]" in _groups(pruner)


def test_where_selects_matches_by_the_parent_name():
    for where, layer in (("*.1.mlp", 1), (lambda name, module: name.endswith("0.mlp"), 0)):
        _, pruner = _qwen3(layers=2, roots=[CustomRoot("mlp", ("gate_proj", "up_proj"), where=where)])
        assert [m.parent for m in pruner.unit_scorers()] == [f"model.layers.{layer}.mlp"]
        labels = set(_groups(pruner))
        assert f"mlp[model.layers.{layer}.mlp]" in labels
        # The other layer's projections are undeclared, so they are transform groups again.
        other = 1 - layer
        assert {f"model.layers.{other}.mlp.gate_proj", f"model.layers.{other}.mlp.up_proj"} <= labels


def test_dotted_members_match_under_their_common_parent():
    root = CustomRoot("attention", tuple(f"self_attn.{name}" for name in QKV),
                      width_unit=HeadUnit({"self_attn.q_proj": 4}))
    _, pruner = _qwen3(roots=[root])
    [match] = pruner.unit_scorers()
    assert match.parent == "model.layers.0"
    assert match.members == tuple(f"model.layers.0.self_attn.{name}" for name in QKV)
    assert "attention[model.layers.0]" in _groups(pruner)


# -- Construction -------------------------------------------------------------

@pytest.mark.parametrize("kwargs, error, message", [
    (dict(name="", members=("a",)), ValueError, "A custom root needs a name"),
    (dict(name="x", members=()), ValueError, "Custom root 'x' declares no members"),
    (dict(name="x", members=("a", "a")), ValueError, "Custom root 'x' declares a member twice"),
    (dict(name="x", members=("a",), width_unit=object()), TypeError, "Custom root 'x': width_unit must be a WidthUnit"),
    (dict(name="x", members=("a",), unit_scorer=dp.ChannelScorer()), ValueError,
     "Custom root 'x': unit_scorer needs a width_unit other than channels"),
    (dict(name="x", members=("a",), where=3), TypeError, "Custom root 'x': where must be a glob or a callable"),
])
def test_a_declaration_checks_itself(kwargs, error, message):
    with pytest.raises(error, match=re.escape(message)):
        CustomRoot(**kwargs)


def test_a_single_member_may_be_named_alone():
    assert CustomRoot("x", "gate_proj").members == ("gate_proj",)


def test_the_pruner_refuses_conflicting_declarations():
    with pytest.raises(ValueError, match="Two custom roots are named 'mlp'"):
        _toy_pruner(_MLPBlock(), MLP, CustomRoot("mlp", ("down_proj",)))
    with pytest.raises(ValueError, match=re.escape(
            "mlp.up_proj is declared by the custom root 'mlp' and by the custom root 'up'; "
            "a module belongs to one declaration")):
        _toy_pruner(_MLPBlock(), MLP, CustomRoot("up", ("up_proj",)))


def test_the_pruner_takes_any_object_that_binds():
    class Unbound:
        pass

    class WrongBinding:
        def bind(self, pruner):
            return None

    with pytest.raises(TypeError, match="A custom root needs a bind\\(pruner\\) method"):
        _toy_pruner(_MLPBlock(), Unbound())
    with pytest.raises(TypeError, match=re.escape("WrongBinding.bind() must return a CustomRootBinding")):
        _toy_pruner(_MLPBlock(), WrongBinding())


def test_a_unit_needs_a_scorer():
    class Bare(dp.WidthUnit):
        name = "bare"

    with pytest.raises(ValueError, match=re.escape(
            "mlp[mlp]: the bare unit names no default scorer; pass unit_scorer=")):
        _toy_pruner(_MLPBlock(), CustomRoot("mlp", ("gate_proj", "up_proj"), width_unit=Bare()))
    scorer = dp.ChannelScorer()
    pruner = _toy_pruner(_MLPBlock(), CustomRoot("mlp", ("gate_proj", "up_proj"), width_unit=Bare(),
                                                 unit_scorer=scorer))
    assert list(pruner.unit_scorers().values()) == [scorer]


def test_a_declaration_that_matches_nothing_warns():
    with pytest.warns(UserWarning, match="Custom root 'attention' matches no module."):
        pruner = _toy_pruner(_MLPBlock(), ATTENTION)
    assert pruner.custom_root_bindings[0].units == () and pruner.declared_members == frozenset()


# -- Regions and measurements -------------------------------------------------

def test_the_bypass_is_measured_at_the_region_entry_and_exit():
    _, pruner = _qwen3()
    groups = _groups(pruner)
    [q_call] = pruner.group_builder.call_sites("model.layers.0.self_attn.q_proj")
    [o_call] = pruner.group_builder.call_sites("model.layers.0.self_attn.o_proj")
    attention = groups["attention[model.layers.0.self_attn]"].root_spec.module_region
    # Q, K and V read the normed hidden state, and the output projection reads the heads' output.
    assert q_call.args[0] is attention.entry and o_call.args[0] is attention.exit
    for label in ("attention[model.layers.0.self_attn]", "mlp[model.layers.0.mlp]"):
        rs = groups[label].root_spec
        depth = rs.depth_measurement()
        assert depth.key == label and depth.needs_width and not depth.residual
        assert depth.regime is PruneRegime.WIDTH_PARTIAL
        assert depth.x == fx_activation_site(pruner, rs.module_region.entry.name)
        assert depth.y == depth.width_cost_site == fx_activation_site(pruner, rs.module_region.exit.name)


def test_rejected_matches_are_reported_and_their_members_are_no_groups():
    model = _AttentionBlock(_CrossAttention(), 32)
    memory = torch.randn(2, 7, 16, generator=torch.Generator().manual_seed(1))
    pruner = _toy_pruner(model, ATTENTION, inputs=(HEAD_INPUT, memory))
    groups = _groups(pruner)
    assert set(groups) == {"o_proj"}
    [rejection] = pruner.custom_root_diagnostics
    assert (rejection.name, rejection.members) == ("attention", tuple(f"attn.{name}" for name in QKV))
    assert rejection.reason.startswith("attention[attn]: the members read 2 different values from outside the region")
    # The head unit still governs the output projection's cascade.
    plan = groups["o_proj"].width_plan()
    assert isinstance(plan, dp.UnitWidthPlan) and plan.match.name == "attention"


def test_an_excluded_member_rejects_its_match():
    model = HeadAttentionBlock()
    pruner = _toy_pruner(model, ATTENTION, excluded={model.attn.k_proj})
    assert set(_groups(pruner)) == {"o_proj"}
    assert [r.reason for r in pruner.custom_root_diagnostics] == ["attention[attn]: attn.k_proj is excluded"]


def test_addition_groups_claim_declared_blocks_whose_units_still_govern():
    _, pruner = _qwen3(residual_groups=True)
    groups = dp.discover_pruning_groups(pruner)
    assert groups and {g.root_spec.kind for g in groups} == {"addition"}
    assert pruner.custom_root_diagnostics == []
    match, unit = pruner.member_unit("model.layers.0.self_attn.q_proj")
    assert isinstance(unit, HeadUnit) and match.name == "attention"
    assert isinstance(pruner.unit_scorer(match), HeadScorer)


# -- Prunes -------------------------------------------------------------------

def test_the_head_unit_plans_the_output_projection_and_the_block_then_leaves_the_residual():
    _, pruner = _qwen3()
    o_proj = _groups(pruner)["model.layers.0.self_attn.o_proj"]
    plan = o_proj.width_plan()
    assert isinstance(plan, dp.UnitWidthPlan) and plan.match.name == "attention"
    # 32 query channels narrow to 16: one KV group of two query heads goes.
    assert plan.root_indices.tolist() in (list(range(16)), list(range(16, 32)))
    o_proj.prune()

    attention = _groups(pruner)["attention[model.layers.0.self_attn]"]
    rs = attention.root_spec
    assert rs.detect_regime() is PruneRegime.FULL_BRANCH and not rs.is_dimension_changing
    other, merge = rs.splice_nodes
    assert pruner.group_builder.node_named(merge).target in ADDITION_TARGETS
    depth = rs.depth_measurement()
    assert depth.residual and depth.key == merge and depth.y.node_name == merge
    removed = sum(p.numel() for name in rs.member_names for p in pruner.name_to_module[name].parameters())
    before = _params(pruner)
    attention.prune()
    assert _params(pruner) == before - removed
    assert rs.member_names.isdisjoint(pruner.name_to_module)
    assert pruner.group_builder.node_named(merge) is None
    assert _logits(pruner).shape == (1, 8, 100)


def test_the_mlp_bypass_keeps_the_down_projection():
    _, pruner = _qwen3()
    mlp = _groups(pruner)["mlp[model.layers.0.mlp]"]
    rs = mlp.root_spec
    assert rs.detect_regime() is PruneRegime.WIDTH_PARTIAL and rs.width_bounds() == (16, 32)
    plan = mlp.width_plan()
    assert isinstance(plan, TransformWidthPlan) and plan.plan_type is TransformWidthPlanType.DIRECT
    assert len(plan.root_indices) == 16
    entry = rs.module_region.entry.name
    mlp.prune()

    down = pruner.name_to_module["model.layers.0.mlp.down_proj"]
    assert (down.in_features, down.out_features) == (16, 16)
    [call] = pruner.group_builder.call_sites("model.layers.0.mlp.down_proj")
    assert [node.name for node in call.all_input_nodes] == [entry]
    assert rs.member_names.isdisjoint(pruner.name_to_module)
    assert _groups(pruner)["model.layers.0.mlp.down_proj"].root_spec.detect_regime() is PruneRegime.FULL_BRANCH
    assert _logits(pruner).shape == (1, 8, 100)


def test_the_mlp_leaves_the_residual_once_its_down_projection_is_gone():
    _, pruner = _qwen3()
    _groups(pruner)["model.layers.0.mlp.down_proj"].prune()
    mlp = _groups(pruner)["mlp[model.layers.0.mlp]"]
    rs = mlp.root_spec
    assert rs.detect_regime() is PruneRegime.FULL_BRANCH
    assert list(rs.width_seeds(None, PruneRegime.FULL_BRANCH)) == []
    merge = rs.splice_nodes[1]
    mlp.prune()
    assert pruner.group_builder.node_named(merge) is None
    assert rs.member_names.isdisjoint(pruner.name_to_module)
    assert _logits(pruner).shape == (1, 8, 100)


def test_a_shift_that_the_addition_broadcasts_is_no_shortcut_around_the_region():
    class Shifted(_MLPBlock):
        def forward(self, x):
            x = self.norm(x)
            return self.mlp(x) + x.mean(1, keepdim=True)

    model = Shifted(inner=16)
    pruner = _toy_pruner(model, MLP)
    _groups(pruner)["mlp.down_proj"].prune()
    mlp = _groups(pruner)["mlp[mlp]"]
    assert mlp.root_spec.detect_regime() is PruneRegime.WIDTH_PARTIAL
    mlp.prune()
    x = model.norm(HEAD_INPUT)
    torch.testing.assert_close(pruner.model(HEAD_INPUT), x + x.mean(1, keepdim=True))


def test_a_narrower_representative_is_refused():
    pruner = _toy_pruner(_MLPBlock(inner=8), MLP)
    [ranked] = dp.score_pruning_groups([_groups(pruner)["mlp[mlp]"]], pruner.depth_importance)
    message = ("mlp[mlp]: mlp.gate_proj has 8 output channels, fewer than the 16 its region reads, "
               "and a bypass cannot widen it")
    assert ranked.importance == float("inf") and ranked.group.unsupported_reason == message
    with pytest.raises(dp.InvalidWidthPlan, match=re.escape(message)):
        _groups(pruner)["mlp[mlp]"].prune()


def test_a_square_bypass_runs_the_edited_forward():
    """A prune without width edits still runs the example call, so a bad rewrite is rolled back."""
    pruner = _toy_pruner(_MLPBlock(inner=16), MLP)
    mlp = _groups(pruner)["mlp[mlp]"]
    assert not mlp.root_spec.is_dimension_changing
    state = {name: p.clone() for name, p in pruner.model.state_dict().items()}
    calls = []
    original = pruner._validate_edited_forward

    def validate():
        calls.append(True)
        original()
        raise RuntimeError("the edited forward failed")

    pruner._validate_edited_forward = validate
    with pytest.raises(RuntimeError, match="the edited forward failed"):
        mlp.prune()
    assert calls and set(pruner.model.state_dict()) == set(state)
    assert "mlp.gate_proj" in pruner.name_to_module


def test_a_group_is_pruned_after_its_own_edit_was_rolled_back():
    """A rollback restores a copy of the graph, so the region's nodes are found again by the root's key."""
    pruner = _toy_pruner(_MLPBlock(), MLP)
    [ranked] = [sg for sg in dp.score_pruning_groups(dp.discover_pruning_groups(pruner), lambda group: 1.0)
                if sg.group.label == "mlp[mlp]"]
    stale = ranked.group.root_spec.module_region.exit
    original = pruner._validate_edited_forward

    def validate():
        original()
        raise RuntimeError("the edited forward failed")

    pruner._validate_edited_forward = validate
    with pytest.raises(RuntimeError, match="the edited forward failed"):
        ranked.group.prune()
    pruner._validate_edited_forward = original
    assert pruner.graph_rollbacks == 1 and stale not in pruner.model.graph.nodes

    pruner.step(groups=[ranked])
    assert "mlp.gate_proj" not in pruner.name_to_module
    assert pruner.name_to_module["mlp.down_proj"].in_features == 16
    assert pruner.model(HEAD_INPUT).shape == HEAD_INPUT.shape


class _WrittenExit(nn.Module):
    """A pair whose output a layer reads before a later line changes it in place."""

    def __init__(self):
        super().__init__()
        self.pre = nn.Linear(16, 16)
        self.pair = nn.Module()
        self.pair.a, self.pair.b = nn.Linear(16, 16), nn.Linear(16, 16)
        self.side, self.head = nn.Linear(16, 2), nn.Linear(16, 2)

    def forward(self, x):
        x = self.pre(x)
        h = torch.matmul(self.pair.a(x).unsqueeze(-1), self.pair.b(x).unsqueeze(-2)).sum(-1)
        side = self.side(h)
        h.add_(1)
        return self.head(x + 1), side, h


def test_a_bypass_is_refused_when_a_write_after_the_exit_would_land_on_the_entry():
    pruner = _toy_pruner(_WrittenExit(), CustomRoot("pair", ("a", "b")))
    [ranked] = dp.score_pruning_groups([_groups(pruner)["pair[pair]"]], pruner.depth_importance)
    message = ("Unsafe graph rewrite: replacement introduces observable downstream mutation through an alias "
               "(reading pre for sum_1)")
    assert ranked.importance == float("inf") and ranked.group.unsupported_reason == message
    with pytest.raises(ValueError, match=re.escape(f"Cannot prune pair[pair]: {message}")):
        _groups(pruner)["pair[pair]"].prune()
    assert {"pair.a", "pair.b"} <= set(pruner.name_to_module)


def test_a_group_from_before_an_edit_is_stale():
    _, pruner = _qwen3()
    groups = _groups(pruner)
    groups["model.layers.0.self_attn.o_proj"].prune()
    with pytest.raises(dp.StalePruningDecision, match="Stale custom group; rediscover before pruning"):
        groups["mlp[model.layers.0.mlp]"].prune()


def test_a_ranked_decision_is_checked_against_the_live_graph():
    _, pruner = _qwen3()
    ranked = {sg.group.label: sg.group
              for sg in dp.score_pruning_groups(dp.discover_pruning_groups(pruner), pruner.depth_importance)}
    mlp = ranked["mlp[model.layers.0.mlp]"]
    assert mlp.decision is not None and mlp.decision.regime is PruneRegime.WIDTH_PARTIAL
    ranked["model.layers.0.mlp.down_proj"].prune()
    with pytest.raises(dp.StalePruningDecision, match="Pruning boundary or channel dimensions changed"):
        mlp.prune()


# -- Activation scores --------------------------------------------------------

def _activation_pruner(model: nn.Module, **kwargs) -> tuple[dp.DepthPruner, dp.DepthActivationImportance]:
    """A calibrated activation pruner of exported Qwen3; ``pruner.forward_fn`` calibrates it again."""
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm

    width = dp.WidthActivationImportance()
    depth = dp.DepthActivationImportance(width_scorer=width)
    pruner = dp.DepthPruner(
        model=model, example_inputs=IDS, output_transform=lambda output: output.logits,
        graph_builder_cls=dp.DynamoGraphBuilder,
        customized_pruners={nn.SiLU: dp.OperationPruner(), Qwen3RMSNorm: dp.RMSNormPruner()},
        norm_types=dp.TORCH_NORMS | {Qwen3RMSNorm}, excluded={"lm_head", "embed_tokens"},
        depth_importance=depth, width_importance=width, residual_groups=False, **kwargs)

    def forward_fn(m):
        for p in pruner.name_to_module["model.embed_tokens"].parameters():
            p.requires_grad_(True)
        m.zero_grad(set_to_none=True)
        m(IDS).sum().backward()

    pruner.calibrate(forward_fn=forward_fn)
    pruner.forward_fn = forward_fn
    return pruner, depth


def _attention_group(pruner, layer: int = 0):
    """The layer's attention group from a fresh ranking."""
    label = f"attention[model.layers.{layer}.self_attn]"
    ranked = dp.score_pruning_groups(dp.discover_pruning_groups(pruner), pruner.depth_importance)
    return next(sg for sg in ranked if sg.group.label == label)


def test_the_attention_bypass_removes_whole_kv_groups_and_feeds_the_output_projection_its_entry():
    pruner, depth = _activation_pruner(tiny_qwen3(num_hidden_layers=2), custom_roots=[ATTENTION])
    for layer in (0, 1):
        ranked = _attention_group(pruner, layer)
        rs = ranked.group.root_spec
        assert rs.kind == "custom" and torch.isfinite(torch.tensor(ranked.importance))
        # The exit is the value the output projection reads, so its channel scores are that input's.
        result = depth.calibration_result
        o_proj = pruner.name_to_module[f"model.layers.{layer}.self_attn.o_proj"]
        assert torch.equal(result.value_channel_scores[rs.module_region.exit.name],
                           result.channel_scores_in[id(o_proj)])

    ranked = _attention_group(pruner)
    rs = ranked.group.root_spec
    [edit] = ranked.group.decision.edits
    # 32 query channels narrow to the 16 the block reads: one KV group of two query heads goes.
    assert edit.seed.module == "model.layers.0.self_attn.q_proj" and edit.seed.direction == "out"
    assert edit.seed.indices in (tuple(range(16)), tuple(range(16, 32)))
    entry = rs.module_region.entry.name
    ranked.group.prune()

    o_proj = pruner.name_to_module["model.layers.0.self_attn.o_proj"]
    assert (o_proj.in_features, o_proj.out_features) == (16, 16)
    [call] = pruner.group_builder.call_sites("model.layers.0.self_attn.o_proj")
    assert [node.name for node in call.all_input_nodes] == [entry]
    assert rs.member_names.isdisjoint(pruner.name_to_module)
    assert _logits(pruner).shape == (1, 8, 100)


def test_a_dead_block_is_measured_at_its_residual_addition():
    """Once the output projection is gone, the whole branch is measured where it is added."""
    pruner, depth = _activation_pruner(tiny_qwen3(), custom_roots=[ATTENTION])
    _groups(pruner)["model.layers.0.self_attn.o_proj"].prune()
    pruner.calibrate(forward_fn=pruner.forward_fn)
    ranked = _attention_group(pruner)
    rs = ranked.group.root_spec
    measurement = depth.calibration_result.plan.depth[rs.measurement_key]
    assert rs.detect_regime() is PruneRegime.FULL_BRANCH
    assert measurement.residual and measurement.key == rs.splice_nodes[1]
    assert (measurement.x.node_name, measurement.y.node_name) == rs.splice_nodes
    assert ranked.importance == depth.calibration_result.scores[rs.splice_nodes[1]] < float("inf")


def test_custom_groups_rank_with_a_magnitude_scorer():
    """The aggregate scorer scores channel bypasses, and refuses head width edits with a reason."""
    _, pruner = _qwen3()
    ranked = {sg.group.label: sg for sg in dp.score_pruning_groups(dp.discover_pruning_groups(pruner),
                                                                   pruner.depth_importance)}
    assert ranked["mlp[model.layers.0.mlp]"].importance < float("inf")
    attention = ranked["attention[model.layers.0.self_attn]"]
    assert attention.importance == float("inf")
    assert attention.group.unsupported_reason == "AggregateDepthImportance cannot score head width edits"
