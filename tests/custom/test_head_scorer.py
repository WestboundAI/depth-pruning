"""The head scorer: which matches it scores, and what activations reach whole KV groups."""

from __future__ import annotations

import torch

import depth_pruning as dp
from depth_pruning.custom import CustomRoot, HeadUnit
from depth_pruning.custom.head_scorer import HeadScorer
from depth_pruning.pruning.calibration.results import CalibrationResult
from tests.helpers.models import HEAD_INPUT, HeadAttentionBlock
from tests.helpers.pruners import make_width_pruner
from tests.helpers.qwen import QKV, make_qwen3_pruner, tiny_qwen3


def _activation_pruner():
    """A tiny GQA Qwen3 pruner scored by activations, and its layer-0 attention block."""
    width = dp.WidthActivationImportance()
    model = tiny_qwen3()
    pruner = make_qwen3_pruner(model, width_importance=width,
                               depth_importance=dp.DepthActivationImportance(width_scorer=width))
    return pruner, model.model.layers[0].self_attn


def _query_cascade(pruner, q_proj):
    """The full out-channel cascade of *q_proj*, which reaches K/V through the GQA expand."""
    dg = pruner.dep_graph
    prune_fn = dg.get_pruner_of_module(q_proj)
    return dg.get_pruning_group(q_proj, prune_fn.prune_out_channels,
                                list(range(prune_fn.get_out_channels(q_proj))))


def test_declared_heads_are_scored_by_the_head_scorer():
    model = tiny_qwen3()
    pruner = make_qwen3_pruner(model)
    attn = model.model.layers[0].self_attn
    match, unit = pruner.member_unit(pruner.module_to_name[attn.q_proj])
    scorer = pruner.unit_scorer(match)
    assert isinstance(scorer, HeadScorer) and scorer is unit.default_scorer
    assert set(pruner.unit_scorers()) == {match}
    assert type(pruner.unit_scorer(None)) is dp.ChannelScorer
    # Four query heads share two KV heads, so the scorer places K/V rows.
    assert scorer.reduces_rows(pruner, match)
    assert scorer.reduced_width(pruner, match, attn.q_proj) == 32
    assert scorer.reduced_width(pruner, match, attn.k_proj) is None


def test_uniform_heads_leave_rows_to_torch_pruning():
    pruner = make_qwen3_pruner(tiny_qwen3(num_kv_heads=4))
    (match, scorer), = pruner.unit_scorers().items()
    assert isinstance(scorer, HeadScorer) and not scorer.reduces_rows(pruner, match)
    assert dp.make_pruning_aware_importance(dp.WidthActivationImportance(), pruner,
                                            enable_handlers=False).__class__ is dp.WidthActivationImportance


def test_kv_activations_do_not_reach_the_query_channel_scores():
    """Found in review: grouped K/V rows have no lineage, and the activation convention skips them.

    The pruning-aware wrapper places such rows for Torch-Pruning scorers,
    but the activation width scorer never reaches its reduce. So the scores
    of a query cascade, which select whole KV groups, follow the query
    projection's activations alone.
    """
    pruner, attn = _activation_pruner()
    scorer = pruner.width_importance
    cascade = _query_cascade(pruner, attn.q_proj)
    torch.manual_seed(0)
    for module in (attn.q_proj, attn.k_proj, attn.v_proj):
        scorer.scores[id(module)] = torch.rand(module.out_features)
    before = scorer(cascade)
    assert before is not None and before.shape == (32,)

    for module in (attn.k_proj, attn.v_proj):
        scorer.scores[id(module)] = scorer.scores[id(module)] * 100 + 1
    torch.testing.assert_close(scorer(cascade), before, rtol=0, atol=0)

    scorer.scores[id(attn.q_proj)] = scorer.scores[id(attn.q_proj)] + 1
    torch.testing.assert_close(scorer(cascade), before + 1)


def test_missing_activations_score_as_the_norm_weights_alone():
    """Found in review: without recorded activations, the wrapper fills zeros instead of refusing.

    Only the shared q_norm and k_norm weights remain: each of their eight
    unit weights scores ``|w|² = 1``, shared by the four query heads.
    """
    pruner, attn = _activation_pruner()
    cascade = _query_cascade(pruner, attn.q_proj)
    assert not pruner.width_importance.scores and not pruner.width_importance.scores_in
    scores = pruner.width_importance(cascade)
    torch.testing.assert_close(scores, torch.full((32,), 2 / 4))


def test_missing_head_measurements_cost_inf():
    """Without a site, a head plan's activation cost reads the out-channel convention.

    With nothing recorded it is ``inf``, a missing measurement, rather than
    the zero it used to sum to.
    """
    pruner = make_width_pruner(HeadAttentionBlock(), (HEAD_INPUT,), residual_groups=False,
                               custom_roots=[CustomRoot("attention", QKV, width_unit=HeadUnit())])
    o_proj = next(g for g in dp.discover_pruning_groups(pruner) if g.label == "o_proj")
    plan = o_proj.width_plan()
    scorer = HeadScorer()
    assert scorer.activation_cost(pruner, plan.match, plan, CalibrationResult(), o_proj.root_spec) == float("inf")

    result = CalibrationResult()
    result.channel_scores[id(pruner.name_to_module["attn.q_proj"])] = torch.ones(32)
    # Each of the 16 removed query channels costs 1.
    assert scorer.activation_cost(pruner, plan.match, plan, result, o_proj.root_spec) == 16.0
