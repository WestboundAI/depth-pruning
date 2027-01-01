"""Tests for structural pass-through in coupled-op discovery.

The FX forward BFS in :meth:`FxGroupBuilder.get_coupled_ops` must treat
shape-only tensor ops (``view`` / ``reshape`` / ``transpose`` /
``permute`` / ``contiguous`` / ``squeeze`` / ``unsqueeze`` /
``flatten``) as transparent edges so downstream coupled modules
(``LayerNorm`` / ``ReLU`` / ``Dropout``) still join the root's chain.

Before the unified chain-discovery change the BFS terminated at any
``call_function`` node, so ``Linear -> view -> LayerNorm -> ReLU ->
Linear2`` would leave ``LayerNorm`` and ``ReLU`` out of ``Linear``'s
``op_subtree_names``.

The last tests cover modules that channel cascades pass through: a
module that changes the channel count (``nn.GLU``) must fail its groups
closed, and an ``RMSNorm`` without a weight must rank and prune.
"""

from __future__ import annotations

import copy
import math

import pytest
import torch
import torch_pruning as tp
from torch import nn
from torch.fx import symbolic_trace

import depth_pruning as dp

from depth_pruning.graph.chain_walk import ChainClassifier, NodeKind
from depth_pruning.graph.fx_grouping import FxGroupBuilder


class LinearViewNormReLUModel(nn.Module):
    """``Linear -> view -> LayerNorm -> ReLU -> Linear2`` chain."""

    def __init__(self, in_features: int = 8, hidden: int = 16, out_features: int = 4):
        super().__init__()
        self.linear1 = nn.Linear(in_features, hidden)
        self.ln = nn.LayerNorm(hidden)
        self.relu = nn.ReLU()
        self.linear2 = nn.Linear(hidden, out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.linear1(x)
        # ``view`` keeps shape identical but breaks a call_module-only
        # BFS.  The hidden dim is preserved so LayerNorm still normalises
        # the same axis.
        h = h.view(h.size(0), -1)
        h = self.ln(h)
        h = self.relu(h)
        return self.linear2(h)


def _make_group_builder(model: nn.Module) -> FxGroupBuilder:
    """Build an ``FxGroupBuilder`` for *model* via ``symbolic_trace``."""
    traced = symbolic_trace(model)
    return FxGroupBuilder(
        fx_graph=traced,
        model=model,
        transform_types={nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d},
        coupled_types={nn.LayerNorm, nn.ReLU, nn.Dropout, nn.BatchNorm2d},
        boundary_types=set(),
    )


class TestStructuralPassthrough:
    """Shape-only tensor ops must be transparent to ``get_coupled_ops``."""

    def test_linear_view_norm_relu_chain(self):
        model = LinearViewNormReLUModel()
        gb = _make_group_builder(model)
        coupled, scopes = gb.get_coupled_ops("linear1")
        assert "ln" in coupled
        assert "relu" in coupled
        assert scopes == set()

    def test_view_is_classified_as_passthrough(self):
        model = LinearViewNormReLUModel()
        traced = symbolic_trace(model)
        classifier = ChainClassifier(
            {name: type(m) for name, m in model.named_modules()},
            transform_types={nn.Linear},
            coupled_types={nn.LayerNorm, nn.ReLU},
            boundary_types=set(),
        )
        view_nodes = [
            n for n in traced.graph.nodes
            if n.op in ("call_function", "call_method")
            and getattr(n, "target", None) in (torch.Tensor.view, "view")
        ]
        assert view_nodes, "expected a view node in the traced graph"
        for vn in view_nodes:
            assert classifier.classify(vn) is NodeKind.STRUCTURAL_PASSTHROUGH

    def test_linear2_is_transform_boundary(self):
        model = LinearViewNormReLUModel()
        gb = _make_group_builder(model)
        coupled, _ = gb.get_coupled_ops("linear1")
        assert "linear2" not in coupled

    def test_model_still_forwards_after_get_coupled_ops(self):
        model = LinearViewNormReLUModel()
        gb = _make_group_builder(model)
        gb.get_coupled_ops("linear1")
        x = torch.randn(3, 8)
        with torch.no_grad():
            y = model(x)
        assert y.shape == (3, 4)


class ConvReshapeBNModel(nn.Module):
    """``Conv -> reshape -> BatchNorm2d -> ReLU -> Conv2``."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 8, 3, padding=1)
        self.bn = nn.BatchNorm2d(8)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(8, 16, 3, padding=1)

    def forward(self, x):
        x = self.conv1(x)
        x = x.reshape(x.shape[0], x.shape[1], x.shape[2], x.shape[3])
        x = self.bn(x)
        x = self.relu(x)
        return self.conv2(x)


class TestReshapePassthrough:
    """``reshape`` should also be transparent for Conv chains."""

    def test_conv_reshape_bn_relu_chain(self):
        model = ConvReshapeBNModel()
        gb = _make_group_builder(model)
        coupled, _ = gb.get_coupled_ops("conv1")
        assert "bn" in coupled
        assert "relu" in coupled


# =====================================================================
# Channel cascades through GLU and a weightless RMSNorm
# =====================================================================

def _scorers(kind):
    if kind == "taylor":
        make = lambda: tp.importance.GroupTaylorImportance(group_reduction="sum", normalizer=None)
    else:
        make = lambda: tp.importance.GroupMagnitudeImportance(group_reduction="sum", normalizer=None)
    return {"depth_importance": dp.AggregateDepthImportance(make()), "width_importance": make()}


def test_cascade_through_glu_fails_closed():
    """GLU halves the channels; Torch-Pruning maps it one to one."""
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 8), nn.GLU(), nn.Linear(4, 4), nn.ReLU(),
                          nn.Linear(4, 4), nn.Linear(4, 2)).eval()
    x = torch.randn(3, 4)
    p = dp.DepthPruner(copy.deepcopy(model), x, excluded={"5"}, **_scorers("magnitude"))

    ranked = {g.group.label: g for g in p.get_pruning_groups()}

    assert sorted(ranked) == ["0", "2", "4"]
    assert math.isinf(ranked["0"].importance)
    assert "channel cascade" in ranked["0"].group.unsupported_reason
    assert math.isfinite(ranked["2"].importance) and math.isfinite(ranked["4"].importance)
    p.step(groups=[ranked["2"]])
    with torch.no_grad():
        torch.testing.assert_close(p.model(x), model[5](model[4](model[1](model[0](x)))))


@pytest.mark.parametrize("scorer", ["magnitude", "taylor"])
@pytest.mark.parametrize("affine", [False, True])
def test_rmsnorm_without_weight_ranks_and_takes_a_width_cut(affine, scorer):
    """Removing ``2`` (8 -> 6) cuts two channels through the norm."""
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 8), nn.RMSNorm(8, elementwise_affine=affine),
                          nn.Linear(8, 6), nn.ReLU(), nn.Linear(6, 2)).eval()
    x = torch.randn(3, 4)
    p = dp.DepthPruner(model, x, excluded={"4"}, **_scorers(scorer))
    if scorer == "taylor":
        p.model(x).pow(2).sum().backward()

    ranked = {g.group.label: g for g in p.get_pruning_groups()}

    assert sorted(ranked) == ["0", "2"]
    assert all(math.isfinite(g.importance) for g in ranked.values())
    p.step(groups=[ranked["2"]])
    norm = p.model.get_submodule("1")
    assert tuple(norm.normalized_shape) == (6,)
    assert (norm.weight is None) is (not affine)
    assert affine is False or tuple(norm.weight.shape) == (6,)
    with torch.no_grad():
        assert p.model(x).shape == (3, 2)
