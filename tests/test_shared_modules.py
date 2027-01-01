"""A module object called at more than one site.

Tracing gives each call of a module without parameters or buffers its
own copy, so a prune at one site leaves the others in place and the
dependency graph sees one node per site.  A module with state that is
called more than once (tied weights) is never a root and ends the
chains around it, and the rewire refuses to erase a target that is
called more than once.
"""
from __future__ import annotations

import copy

import pytest
import torch
import torch_pruning as tp
from torch import nn
from torch.fx import symbolic_trace

import depth_pruning as dp
from depth_pruning.graph.rewrite.delete import fx_rewire_and_delete
from tests.helpers.pruners import BUILDERS



def make_pruner(model, x, builder, **kwargs):
    magnitude = lambda: tp.importance.GroupMagnitudeImportance(
        group_reduction="sum", normalizer=None)
    return dp.DepthPruner(model, x, graph_builder_cls=builder,
                          depth_importance=dp.AggregateDepthImportance(magnitude()),
                          width_importance=magnitude(), **kwargs)


def module_calls(gm):
    return [(n.target, gm.get_submodule(n.target))
            for n in gm.graph.nodes if n.op == "call_module"]


def prune(pruner, label):
    item = next(g for g in pruner.get_pruning_groups() if g.group.label == label)
    members = set(item.group.root_spec.member_names)
    pruner.step(groups=[item])
    return members


class SharedReLUBlock(nn.Module):
    """A residual block that calls one ReLU before and after the add."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(4, 4, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(4)
        self.conv2 = nn.Conv2d(4, 4, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(4)
        self.relu = nn.ReLU()
        self.head = nn.Conv2d(4, 2, 1)

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        return self.head(self.relu(self.bn2(self.conv2(out)) + x))


@BUILDERS
def test_pruning_one_call_keeps_the_other_calls_of_a_stateless_module(builder):
    torch.manual_seed(0)
    model = SharedReLUBlock().eval()
    x = torch.randn(2, 4, 6, 6)
    p = make_pruner(copy.deepcopy(model), x, builder, residual_groups=False)

    calls = module_calls(p.model)
    assert len({id(m) for _, m in calls}) == len(calls)
    assert p._graph_builder.call_copies == {"relu_call1": "relu"}
    with torch.no_grad():
        torch.testing.assert_close(p.model(x), model(x))

    assert prune(p, "conv1") == {"conv1", "bn1", "relu"}
    assert "relu_call1" in {target for target, _ in module_calls(p.model)}
    with torch.no_grad():
        want = model.head(model.relu(model.bn2(model.conv2(x)) + x))
        torch.testing.assert_close(p.model(x), want)


@pytest.mark.parametrize("excluded", ["keyword", "instance"])
def test_a_copy_inherits_the_exclusion_of_its_source(excluded):
    model = SharedReLUBlock().eval()
    p = make_pruner(model, torch.randn(2, 4, 6, 6), dp.GraphBuilder,
                    excluded={"relu" if excluded == "keyword" else model.relu})
    assert p.model.get_submodule("relu_call1") in p.excluded_modules


@BUILDERS
def test_resnet18_conv1_group_leaves_the_post_residual_relu(builder):
    models = pytest.importorskip("torchvision.models")
    torch.manual_seed(0)
    resnet = models.resnet18().eval()
    x = torch.randn(2, 3, 64, 64)
    p = make_pruner(copy.deepcopy(resnet), x, builder, residual_groups=False)

    calls = module_calls(p.model)
    assert len({id(m) for _, m in calls}) == len(calls)
    with torch.no_grad():
        torch.testing.assert_close(p.model(x), resnet(x))

    members = prune(p, "layer1.0.conv1")

    assert members == {"layer1.0.conv1", "layer1.0.bn1", "layer1.0.relu"}
    block = resnet.layer1[0]
    block.forward = lambda t: block.relu(block.bn2(block.conv2(t)) + t)
    with torch.no_grad():
        torch.testing.assert_close(p.model(x), resnet(x))


class TiedSamePath(nn.Module):
    """``shared`` is called twice through one attribute."""

    def __init__(self):
        super().__init__()
        self.inp = nn.Linear(4, 8)
        self.shared = nn.Linear(8, 8)
        self.mid = nn.Linear(8, 8)
        self.act = nn.ReLU()
        self.out = nn.Linear(8, 2)

    def forward(self, x):
        return self.out(self.shared(self.act(self.mid(self.shared(self.inp(x))))))


class TiedTwoPaths(TiedSamePath):
    """``shared`` is called once through each of two attributes."""

    def __init__(self):
        super().__init__()
        self.other = self.shared

    def forward(self, x):
        return self.out(self.other(self.act(self.mid(self.shared(self.inp(x))))))


@BUILDERS
@pytest.mark.parametrize("tied", [TiedSamePath, TiedTwoPaths])
def test_a_tied_module_is_not_a_root(builder, tied):
    torch.manual_seed(0)
    model = tied().eval()
    x = torch.randn(3, 4)
    p = make_pruner(copy.deepcopy(model), x, builder, excluded={"inp", "out"})

    assert [g.group.label for g in p.get_pruning_groups()] == ["mid"]
    assert prune(p, "mid") == {"mid", "act"}
    with torch.no_grad():
        torch.testing.assert_close(p.model(x), model.out(model.shared(model.shared(model.inp(x)))))


class SharedNorm(nn.Module):
    """One LayerNorm, with its parameters, follows both fc1 and fc2."""

    def __init__(self):
        super().__init__()
        self.inp = nn.Linear(4, 8)
        self.fc1 = nn.Linear(8, 8)
        self.fc2 = nn.Linear(8, 8)
        self.norm = nn.LayerNorm(8)
        self.act = nn.ReLU()
        self.out = nn.Linear(8, 2)

    def forward(self, x):
        return self.out(self.norm(self.fc2(self.act(self.norm(self.fc1(self.inp(x)))))))


@BUILDERS
def test_a_shared_norm_ends_the_chain_and_keeps_both_calls(builder):
    torch.manual_seed(0)
    model = SharedNorm().eval()
    x = torch.randn(3, 4)
    p = make_pruner(copy.deepcopy(model), x, builder, excluded={"inp", "out"})

    assert prune(p, "fc1") == {"fc1"}

    assert [t for t, _ in module_calls(p.model)].count("norm") == 2
    with torch.no_grad():
        want = model.out(model.norm(model.fc2(model.act(model.norm(model.inp(x))))))
        torch.testing.assert_close(p.model(x), want)


def test_rewire_refuses_a_target_that_is_called_twice():
    gm = symbolic_trace(TiedSamePath())
    before = [node.format_node() for node in gm.graph.nodes]

    with pytest.raises(RuntimeError, match="called more than once"):
        fx_rewire_and_delete(gm, ["shared"])

    assert [node.format_node() for node in gm.graph.nodes] == before
