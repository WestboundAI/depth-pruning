"""The head unit cuts whole KV groups and rebuilds the GQA key/value indices."""

from __future__ import annotations

import re

import pytest

import depth_pruning as dp
from depth_pruning.custom import CustomRoot, head_unit
from depth_pruning.custom.head_unit import HeadUnit
from depth_pruning.graph.dependency import dependency_group
from depth_pruning.pruning.width.edits import ChannelSeed, UnitSeed, unit_seed
from tests.helpers.models import HEAD_INPUT, HeadAttentionBlock, SharedOutputAttention
from tests.helpers.pruners import make_width_pruner
from tests.helpers.qwen import QKV, make_qwen3_pruner, tiny_qwen3

ATTENTION = CustomRoot("attention", QKV, width_unit=HeadUnit())


def _layer0_plan(kind: str):
    """The pruner, layer-0 attention block, and the KV-group plan of its attention or o_proj group."""
    model = tiny_qwen3()
    pruner = make_qwen3_pruner(model)
    attn = model.model.layers[0].self_attn
    groups = dp.discover_pruning_groups(pruner)
    if kind == "attention":
        group = next(g for g in groups if g.label == "attention[model.layers.0.self_attn]")
    else:
        group = next(g for g in groups if g.get_root_module() is attn.o_proj)
    return pruner, attn, group.root_spec.plan_width(pruner.width_importance)


def _cuts(pruner, cascade) -> dict[tuple[str, str], list[int]]:
    """The indices that *cascade* cuts at each projection and norm, by module name and side."""
    dg = pruner.dep_graph
    return {(pruner.module_to_name[dep.target.module].rpartition(".")[2],
             "out" if dg.is_out_channel_pruning_fn(dep.handler) else "in"): list(indices)
            for dep, indices in cascade if dep.target.module in pruner.module_to_name}


def _kv_channels(geometry, query_channels) -> list[int]:
    """The key/value channels of the KV groups that *query_channels* lie in."""
    groups = sorted({c // (geometry.heads_per_kv * geometry.head_dim) for c in query_channels})
    return [c for g in groups for c in range(g * geometry.head_dim, (g + 1) * geometry.head_dim)]


@pytest.mark.parametrize("kind, direction", [("attention", "out"), ("o_proj", "in")])
def test_gqa_cascade_cuts_each_removed_kv_channel_once(kind, direction):
    pruner, attn, plan = _layer0_plan(kind)
    match, unit = pruner.member_unit(pruner.module_to_name[attn.k_proj])
    assert isinstance(unit, HeadUnit) and plan.match == match
    geometry = unit.geometry(pruner, match)
    assert geometry.heads_per_kv == 2
    seed = unit_seed(pruner, plan, direction)
    expected = _kv_channels(geometry, seed.indices)

    cuts = _cuts(pruner, unit.cascade(pruner, match, seed))
    assert cuts["k_proj", "out"] == cuts["v_proj", "out"] == expected
    assert cuts["q_proj", "out"] == list(seed.indices)
    # q_norm and k_norm weigh one head's channels, shared by every head.
    assert cuts["q_norm", "out"] == cuts["k_norm", "out"] == []

    # Torch-Pruning maps the exported repeat_kv expand, so its own cascade
    # already cuts these key/value channels, once per query head that shares
    # them. The override keeps that set and drops the repeats.
    root = pruner.name_to_module[seed.module]
    handler = getattr(pruner.dep_graph.get_pruner_of_module(root), f"prune_{direction}_channels")
    raw = _cuts(pruner, dependency_group(pruner.dep_graph, root, handler, list(seed.indices)))
    assert sorted(raw["k_proj", "out"]) == sorted(raw["v_proj", "out"]) == sorted(expected * geometry.heads_per_kv)


def test_override_replaces_key_value_indices_passed_through_unmapped(monkeypatch):
    pruner, attn, _ = _layer0_plan("attention")
    match, unit = pruner.member_unit(pruner.module_to_name[attn.q_proj])
    geometry = unit.geometry(pruner, match)
    names = {pruner.name_to_module[name] for name in match.members}
    kv = {module for module, count in unit.head_counts(pruner, match).items() if count == geometry.num_kv_heads}

    def unmapped(dg, module, fn, indices):
        # A graph whose expand Torch-Pruning does not know passes query
        # channels to K and V unchanged.
        group = dependency_group(dg, module, fn, indices)
        for i in range(len(group)):
            dep, _ = group[i]
            if dep.target.module in kv and dg.is_out_channel_pruning_fn(dep.handler):
                group[i] = (dep, list(indices))
        return group

    monkeypatch.setattr(head_unit, "dependency_group", unmapped)
    first_group = tuple(range(geometry.heads_per_kv * geometry.head_dim))
    seed = ChannelSeed(pruner.module_to_name[attn.q_proj], "out", first_group,
                       UnitSeed(match, unit.layout(pruner, match)))
    cuts = _cuts(pruner, unit.cascade(pruner, match, seed))
    assert kv and kv < names
    assert cuts["k_proj", "out"] == cuts["v_proj", "out"] == list(range(geometry.head_dim))


def test_layout_change_refuses_the_frozen_seed():
    pruner, attn, plan = _layer0_plan("attention")
    match, unit = pruner.member_unit(pruner.module_to_name[attn.q_proj])
    seed = unit_seed(pruner, plan, "out")
    stale = ChannelSeed(seed.module, seed.direction, seed.indices,
                        UnitSeed(match, tuple((name, count + 1, width) for name, count, width in seed.unit.layout)))
    with pytest.raises(dp.InvalidWidthPlan, match="head geometry changed"):
        unit.cascade(pruner, match, stale)


def test_declared_heads_plan_whole_heads_on_a_symbolic_trace():
    """The block whose undeclared o_proj is refused (test_width_split_check.py) plans whole heads."""
    pruner = make_width_pruner(HeadAttentionBlock(), (HEAD_INPUT,), residual_groups=False,
                               custom_roots=[ATTENTION])
    o_proj = next(g for g in dp.discover_pruning_groups(pruner) if g.label == "o_proj")
    plan = o_proj.width_plan()
    assert isinstance(plan, dp.UnitWidthPlan)
    assert set(plan.match.members) == {"attn.q_proj", "attn.k_proj", "attn.v_proj"}
    # 32 query channels narrow to 16: two whole heads of 8 go.
    indices = plan.root_indices.tolist()
    heads = sorted({c // 8 for c in indices})
    assert len(heads) == 2 and sorted(indices) == [h * 8 + i for h in heads for i in range(8)]

    o_proj.prune()
    widths = {pruner.name_to_module[f"attn.{name}"].out_features for name in ("q_proj", "k_proj", "v_proj")}
    assert widths == {16}
    assert pruner.model(HEAD_INPUT).shape == HEAD_INPUT.shape


def test_a_cascade_reaching_two_head_matches_is_refused():
    """One o_proj reads the sum of two head blocks, whose units would cut different heads."""
    pruner = make_width_pruner(SharedOutputAttention(), (HEAD_INPUT,), residual_groups=False,
                               custom_roots=[ATTENTION])
    groups = [group for group in dp.discover_pruning_groups(pruner) if group.label == "o_proj"]
    [ranked] = dp.score_pruning_groups(groups, pruner.depth_importance)

    refusal = re.compile(r"o_proj: its channels cannot be removed in one width unit\. Its cascade reaches the "
                         r"members of attention\[(a|b)\] and of attention\[(a|b)\], which are cut "
                         r"separately\. Exclude o_proj\.")
    found = refusal.fullmatch(ranked.group.unsupported_reason)
    assert ranked.importance == float("inf")
    assert found and found.group(1) != found.group(2)
    with pytest.raises(dp.InvalidWidthPlan, match=refusal.pattern):
        next(g for g in groups if g.label == "o_proj").prune()
