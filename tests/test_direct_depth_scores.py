"""A depth-only score must match the score of the filtered cascade on the same weights."""

import pytest
import torch
import torch_pruning as tp
from torch import nn

import depth_pruning as dp
from depth_pruning.graph.dependency import channel_scores, partition_items
from depth_pruning.pruning.importance.depth_scorers import weight_terms
from tests.helpers.qwen import make_qwen3_pruner, tiny_qwen3


@pytest.mark.parametrize("kind", ["linear", "conv", "depthwise"])
@pytest.mark.parametrize("method,bias", [("magnitude", False), ("magnitude", True), ("taylor", True)])
def test_direct_score_matches_full_dependency_group(kind, method, bias, monkeypatch):
    torch.manual_seed(0)
    if kind == "linear":
        root, bn, x = nn.Linear(4, 4), nn.BatchNorm1d(4), torch.randn(2, 4)
    else:
        root = nn.Conv2d(4, 4, 3, padding=1, groups=4 if kind == "depthwise" else 1)
        bn, x = nn.BatchNorm2d(4), torch.randn(2, 4, 6, 6)
    model = nn.Sequential(root, bn, nn.ReLU(), nn.Identity()).eval()
    # Nonzero bias terms make omitted or double-counted bias visible.
    torch.nn.init.uniform_(bn.bias)
    scorer_cls = tp.importance.GroupTaylorImportance if method == "taylor" else tp.importance.GroupMagnitudeImportance
    scorer = scorer_cls(group_reduction="sum", normalizer=None, bias=bias)
    p = dp.DepthPruner(model, x, residual_groups=False)
    p.model(x).square().sum().backward()
    rs = next(g.root_spec for g in dp.discover_pruning_groups(p) if g.label == "0")
    items = partition_items(rs.build_d_cascade(), root, rs.op_subtree_names, p.module_to_name)
    expected = channel_scores(scorer, items)
    torch.testing.assert_close(channel_scores(scorer, weight_terms._direct_depth_group(rs, scorer)), expected)
    monkeypatch.setattr(rs, "build_d_cascade", lambda: pytest.fail("unnecessary full traversal"))
    # The pinned TP Taylor scorer does not handle depthwise+BN. Preserve
    # that missing measurement as infinity, just as on the full cascade.
    expected_score = float("inf") if expected is None else expected.sum().item()
    assert weight_terms.score_d(scorer, rs) == pytest.approx(expected_score)


def test_weight_taylor_adds_up_each_weight_once():
    """|w * grad|, summed. A weight that two modules share counts once."""
    scorer = tp.importance.GroupTaylorImportance(group_reduction="sum", normalizer=None)
    weight = nn.Parameter(torch.tensor([-2.0, 3.0]))
    weight.grad = torch.tensor([4.0, -5.0])
    assert weight_terms.score_params(scorer, [weight, weight]) == pytest.approx(23)


def test_reused_module_is_not_a_root():
    """Removing one call of a module called twice keeps its weights, so it is never offered."""
    class Reused(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(4, 4, 1)
            self.bn = nn.BatchNorm2d(4)

        def forward(self, x):
            return self.bn(self.conv(x)) + self.conv(x * 2)

    p = dp.DepthPruner(Reused().eval(), torch.randn(1, 4, 4, 4), residual_groups=False)
    assert "conv" not in {g.label for g in dp.discover_pruning_groups(p)}
    assert p.group_builder.object_call_count("conv") == 2


class NormBranch(nn.Module):
    """A residual branch whose deleted chain holds a handled RMSNorm."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Linear(6, 8)
        self.fc = nn.Linear(8, 8)
        self.norm = nn.RMSNorm(8)
        self.act = nn.SiLU()
        self.head = nn.Linear(8, 4)

    def forward(self, x):
        h = self.stem(x)
        return self.head(h + self.act(self.norm(self.fc(h))))


def _transform_roots(pruner):
    return {pruner.module_to_name[g.root_spec.get_module()]: g.root_spec
            for g in dp.discover_pruning_groups(pruner)
            if isinstance(g.root_spec, dp.TransformRootSpec)}


def test_wrapped_scorer_scores_direct_members_like_the_stock_scorer(monkeypatch):
    pruner = make_qwen3_pruner(tiny_qwen3(num_hidden_layers=2))
    magnitude = tp.importance.GroupMagnitudeImportance(group_reduction="sum", normalizer=None)
    wrapped = dp.make_pruning_aware_importance(magnitude, pruner)
    assert type(wrapped) is not type(magnitude)
    roots = _transform_roots(pruner)
    direct = {name for name, rs in roots.items() if weight_terms._direct_depth_group(rs, magnitude) is not None}
    assert direct
    assert direct == {name for name, rs in roots.items()
                      if weight_terms._direct_depth_group(rs, wrapped) is not None}
    scores = {name: weight_terms.score_d(wrapped, roots[name]) for name in direct}
    assert scores == {name: weight_terms.score_d(magnitude, roots[name]) for name in direct}

    monkeypatch.setattr(weight_terms, "_direct_depth_group", lambda rs, scorer: None)
    assert scores == pytest.approx({name: weight_terms.score_d(wrapped, roots[name]) for name in direct},
                                   rel=1e-6)


def test_members_a_wrapper_scores_keep_the_full_cascade():
    torch.manual_seed(0)
    pruner = dp.DepthPruner(NormBranch().eval(), torch.randn(2, 6),
                            excluded={"stem", "head"}, residual_groups=False)
    rs = _transform_roots(pruner)["fc"]
    assert "norm" in rs.op_subtree_names
    magnitude = tp.importance.GroupMagnitudeImportance(group_reduction="sum", normalizer=None)
    wrapped = dp.make_pruning_aware_importance(magnitude, pruner)
    assert weight_terms._direct_depth_group(rs, magnitude) is not None
    assert weight_terms._direct_depth_group(rs, wrapped) is None
