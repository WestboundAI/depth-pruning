"""Width plans lend their selection scores to imp(W) only when rescoring would match.

The aggregate scorer evaluates ``imp(W)`` on the cascade the width planner
already scored to choose channels. When the depth scorer is the selector,
or a scorer with the same settings, it reuses those scores; rankings and
selected channels must equal a ranking that scores the cascade again.
"""

from __future__ import annotations

import copy

import pytest
import torch
import torch_pruning as tp

import depth_pruning as dp
from depth_pruning.pruning.importance.width_scorers import terms
from depth_pruning.pruning.width.plans import TransformWidthPlan
from tests.helpers.qwen import make_qwen3_pruner, tiny_qwen3


def _summing_magnitude():
    return tp.importance.GroupMagnitudeImportance(p=2, group_reduction="sum", normalizer=None)


def _rank(pruner, monkeypatch, *, reuse):
    """One ranking's labels, scores and width edits, and its cascade scorings and plans."""
    calls, plans = [], []
    score_cascade, plan_scores = terms.score_cascade_per_channel, terms.plan_channel_scores

    def counted(*args, **kwargs):
        calls.append(args[1])
        return score_cascade(*args, **kwargs)

    def recorded(plan, scorer):
        plans.append(plan)
        return plan_scores(plan, scorer)

    with monkeypatch.context() as m:
        m.setattr(terms, "score_cascade_per_channel", counted)
        m.setattr(terms, "plan_channel_scores", recorded)
        if not reuse:
            m.setattr(terms, "_scores_alike", lambda a, b: False)
        ranked = pruner.get_pruning_groups()
    rows = [(s.group.label, s.importance, s.group.decision and s.group.decision.edits) for s in ranked]
    return rows, len(calls), plans


def test_direct_plans_reuse_the_selectors_scores(monkeypatch):
    models = pytest.importorskip("torchvision.models")
    torch.manual_seed(0)
    model = models.resnet50(num_classes=10).eval()
    x = torch.rand(1, 3, 32, 32, generator=torch.Generator().manual_seed(2))
    magnitude = _summing_magnitude()
    pruner = dp.DepthPruner(model, x, excluded={"fc"}, residual_groups=False,
                            depth_importance=dp.AggregateDepthImportance(scorer=magnitude),
                            width_importance=magnitude)

    rescored, rescorings, _ = _rank(pruner, monkeypatch, reuse=False)
    reused, reusings, plans = _rank(pruner, monkeypatch, reuse=True)

    direct = [p for p in plans if isinstance(p, TransformWidthPlan) and p.selection is not None]
    assert direct and all(p.selection.scorer is magnitude for p in direct)
    assert reusings == rescorings - len(direct)
    assert reused == rescored
    assert sum(score < float("inf") for _, score, _ in reused) == len(reused)


def test_alike_pruning_aware_scorers_share_direct_scores(monkeypatch):
    pytest.importorskip("transformers")
    magnitude = _summing_magnitude()
    pruner = make_qwen3_pruner(tiny_qwen3(), width_importance=magnitude,
                               depth_importance=dp.AggregateDepthImportance(scorer=magnitude))
    width, depth = pruner.width_importance, pruner.depth_importance._scorer
    # Each role wraps the scorer for head and RMSNorm rows on its own.
    assert width is not depth and terms._scores_alike(width, depth)

    rescored, rescorings, _ = _rank(pruner, monkeypatch, reuse=False)
    reused, reusings, plans = _rank(pruner, monkeypatch, reuse=True)

    kinds = {type(p) for p in plans if p.selection is not None}
    assert kinds == {TransformWidthPlan}
    assert reusings == rescorings - sum(p.selection is not None for p in plans)
    assert reused == rescored
    # Head width edits are left unscored, so their selection scores are never read.
    heads = [score for label, score, _ in reused
             if label.startswith("attention[") or label.endswith("self_attn.o_proj")]
    assert len(heads) == 2 and all(score == float("inf") for score in heads)


def test_a_selector_with_other_settings_scores_again(monkeypatch):
    pytest.importorskip("transformers")
    # The default normalizer rescales selection scores; imp(W) sums raw ones.
    pruner = make_qwen3_pruner(tiny_qwen3())
    assert pruner.width_importance.normalizer == "mean"
    assert pruner.depth_importance._scorer.normalizer is None

    rescored, rescorings, _ = _rank(pruner, monkeypatch, reuse=False)
    ranked, scorings, _ = _rank(pruner, monkeypatch, reuse=True)
    assert scorings == rescorings
    assert ranked == rescored


class _CustomMagnitude(tp.importance.GroupMagnitudeImportance):
    pass


@pytest.mark.parametrize("other, alike", [
    (lambda s: s, True),
    (copy.copy, True),
    (lambda s: tp.importance.GroupMagnitudeImportance(p=1, group_reduction="sum", normalizer=None), False),
    (lambda s: tp.importance.GroupMagnitudeImportance(p=2, group_reduction="sum", normalizer="mean"), False),
    (lambda s: tp.importance.GroupTaylorImportance(group_reduction="sum", normalizer=None), False),
])
def test_scores_alike_requires_one_scorer_with_the_same_settings(other, alike):
    scorer = _summing_magnitude()
    assert terms._scores_alike(scorer, other(scorer)) is alike


def test_random_custom_and_tensor_valued_scorers_are_never_alike():
    random = tp.importance.RandomImportance()
    assert not terms._scores_alike(random, random)
    custom = _CustomMagnitude(p=2, group_reduction="sum", normalizer=None)
    assert not terms._scores_alike(custom, custom)
    first, second = _summing_magnitude(), _summing_magnitude()
    first.scale, second.scale = torch.ones(3), torch.ones(3)
    assert not terms._scores_alike(first, second)
