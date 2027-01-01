"""Unit tests for FX graph-cleaning helpers: merge-node simplification,
branch detachment from merge nodes, and dead-code elimination.

Tests validate:
- ``detach_from_merge_nodes`` removes a pruned branch from cat/add/mul inputs
- ``simplify_merge_nodes`` handles residual patterns (``add(x, x) → x``,
  ``mul(x, x) → x``, ``cat([x]) → x``)
- ``Graph.eliminate_dead_code()`` removes unreferenced nodes
- Handler registry extensibility (``mul`` merge via ``ElementWiseHandler``)
- Detaching a branch from ``sub`` and ``alpha`` merges keeps the arithmetic
- A merge after the removed branch keeps the ``x + x`` it now computes
- Splits are rewritten only for the chunks an edit removes
"""

import copy
import operator

import pytest
import torch
import torch_pruning as tp
from torch import nn
from torch.fx import symbolic_trace, Node

import depth_pruning as dp
from depth_pruning.graph.rewrite.branches import is_full_branch_removal
from depth_pruning.graph.rewrite.delete import fx_rewire_and_delete
from depth_pruning.graph.rewrite.merges import detach_from_merge_nodes, simplify_merge_nodes
from depth_pruning.graph.merge_handlers import (
    get_handler_for_target,
    is_merge_target,
)
from tests.helpers.models import MulTwoBranchModel


# =====================================================================
# Toy models that produce specific FX graph patterns
# =====================================================================

class AddSameInputModel(nn.Module):
    """Produces ``add(x, x)`` pattern -- both operands are the same node."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 16, 3, padding=1)

    def forward(self, x):
        x = self.conv(x)
        return x + x


class AddDifferentInputModel(nn.Module):
    """Produces ``add(a, b)`` -- two distinct operands."""

    def __init__(self):
        super().__init__()
        self.conv_a = nn.Conv2d(3, 16, 3, padding=1)
        self.conv_b = nn.Conv2d(3, 16, 3, padding=1)

    def forward(self, x):
        return self.conv_a(x) + self.conv_b(x)


class DoubledResidualModel(nn.Module):
    """``head((x + conv(x)) + x)``: without ``conv`` the model computes ``x + x``."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 3, 1)
        self.head = nn.Conv2d(3, 2, 1)

    def forward(self, x):
        y = x + self.conv(x)
        return self.head(y + x)


class CatSingleInputModel(nn.Module):
    """Produces ``cat([x], dim=1)`` -- single-element list."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 16, 3, padding=1)

    def forward(self, x):
        x = self.conv(x)
        return torch.cat([x], dim=1)


class CatMultiInputModel(nn.Module):
    """Produces ``cat([a, b], dim=1)`` -- two distinct inputs."""

    def __init__(self):
        super().__init__()
        self.conv_a = nn.Conv2d(3, 16, 3, padding=1)
        self.conv_b = nn.Conv2d(3, 16, 3, padding=1)

    def forward(self, x):
        return torch.cat([self.conv_a(x), self.conv_b(x)], dim=1)


class CatSameInputModel(nn.Module):
    """Produces ``cat([x, x], dim=1)`` -- same node appears twice."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 16, 3, padding=1)

    def forward(self, x):
        x = self.conv(x)
        return torch.cat([x, x], dim=1)


class DeadBranchModel(nn.Module):
    """One branch is used in the output, the other is dead."""

    def __init__(self):
        super().__init__()
        self.conv_a = nn.Conv2d(3, 16, 3, padding=1)
        self.conv_b = nn.Conv2d(3, 16, 3, padding=1)

    def forward(self, x):
        a = self.conv_a(x)
        _b = self.conv_b(x)  # noqa: F841 -- intentionally unused
        return a


# =====================================================================
# Helpers
# =====================================================================

def _magnitude_pruner(model, x, builder, excluded):
    """A transform-root pruner over a copy of *model*, traced by *builder*."""
    magnitude = tp.importance.GroupMagnitudeImportance(group_reduction="sum", normalizer=None)
    return dp.DepthPruner(
        copy.deepcopy(model), x, excluded=excluded, residual_groups=False,
        graph_builder_cls=dp.GraphBuilder if builder == "fx" else dp.DynamoGraphBuilder,
        depth_importance=dp.AggregateDepthImportance(magnitude), width_importance=magnitude)


def _count_call_function(graph, target):
    """Count ``call_function`` nodes with the given *target* in the graph."""
    return sum(
        1 for n in graph.nodes
        if n.op == "call_function" and n.target is target
    )


def _has_call_function(graph, target):
    return _count_call_function(graph, target) > 0


# =====================================================================
# Tests: add simplification
# =====================================================================

class TestAddSimplification:
    """``add(x, x) → x`` when both operands are the same FX node."""

    def test_add_same_input_is_simplified(self):
        model = AddSameInputModel()
        traced = symbolic_trace(model)

        assert _has_call_function(traced.graph, operator.add), \
            "precondition: traced graph should contain add"

        simplify_merge_nodes(traced.graph)
        traced.graph.lint()
        traced.recompile()

        assert not _has_call_function(traced.graph, operator.add), \
            "add(x, x) should have been removed"

    def test_add_same_input_output_unchanged(self):
        model = AddSameInputModel()
        traced = symbolic_trace(model)
        x = torch.randn(1, 3, 8, 8)

        before = traced(x).clone()

        simplify_merge_nodes(traced.graph)
        traced.graph.lint()
        traced.recompile()

        after = traced(x)
        assert after.shape == (1, 16, 8, 8)
        # After simplification x replaces x+x, so values halve
        assert not torch.allclose(before, after), \
            "output should change (x vs x+x)"

    def test_add_different_inputs_not_simplified(self):
        model = AddDifferentInputModel()
        traced = symbolic_trace(model)

        add_count_before = _count_call_function(traced.graph, operator.add)
        simplify_merge_nodes(traced.graph)
        add_count_after = _count_call_function(traced.graph, operator.add)

        assert add_count_before == add_count_after, \
            "add(a, b) with distinct operands should NOT be simplified"

    @pytest.mark.parametrize("builder", ["fx", "dynamo"])
    def test_prune_keeps_a_sum_its_removal_doubles(self, builder):
        """``y + x`` becomes ``x + x`` once ``y = x + conv(x)`` loses ``conv``."""
        torch.manual_seed(0)
        model = DoubledResidualModel().eval()
        x = torch.randn(1, 3, 4, 4)
        pruner = _magnitude_pruner(model, x, builder, excluded={"head"})
        [item] = pruner.get_pruning_groups()
        pruner.step(groups=[item])
        with torch.no_grad():
            torch.testing.assert_close(pruner.model(x), model.head(x + x))


# =====================================================================
# Tests: cat simplification
# =====================================================================

class TestCatSimplification:
    """``cat([x]) → x`` when the concatenation list has a single element."""

    def test_cat_single_input_is_simplified(self):
        model = CatSingleInputModel()
        traced = symbolic_trace(model)

        assert _has_call_function(traced.graph, torch.cat), \
            "precondition: traced graph should contain cat"

        simplify_merge_nodes(traced.graph)
        traced.graph.lint()
        traced.recompile()

        assert not _has_call_function(traced.graph, torch.cat), \
            "cat([x]) should have been removed"

    def test_cat_single_input_output_unchanged(self):
        model = CatSingleInputModel()
        traced = symbolic_trace(model)
        x = torch.randn(1, 3, 8, 8)

        before = traced(x).clone()

        simplify_merge_nodes(traced.graph)
        traced.graph.lint()
        traced.recompile()

        after = traced(x)
        assert torch.allclose(before, after), \
            "cat([x]) → x should produce identical output"

    def test_cat_multi_inputs_not_simplified(self):
        model = CatMultiInputModel()
        traced = symbolic_trace(model)

        cat_count_before = _count_call_function(traced.graph, torch.cat)
        simplify_merge_nodes(traced.graph)
        cat_count_after = _count_call_function(traced.graph, torch.cat)

        assert cat_count_before == cat_count_after, \
            "cat([a, b]) with distinct operands should NOT be simplified"

    def test_cat_same_input_twice_not_simplified(self):
        """``cat([x, x])`` should NOT be simplified (dimension would change)."""
        model = CatSameInputModel()
        traced = symbolic_trace(model)

        cat_count_before = _count_call_function(traced.graph, torch.cat)
        simplify_merge_nodes(traced.graph)
        cat_count_after = _count_call_function(traced.graph, torch.cat)

        assert cat_count_before == cat_count_after, \
            "cat([x, x]) must stay to preserve channel dimension"


# =====================================================================
# Tests: dead-code elimination
# =====================================================================

class TestDeadCodeElimination:
    """``Graph.eliminate_dead_code()`` removes nodes with no consumers."""

    def test_dead_branch_removed(self):
        model = DeadBranchModel()
        traced = symbolic_trace(model)

        call_modules_before = [
            n for n in traced.graph.nodes if n.op == "call_module"
        ]
        assert len(call_modules_before) == 2, \
            "precondition: both conv_a and conv_b should be in graph"

        traced.graph.eliminate_dead_code()
        traced.graph.lint()
        traced.recompile()

        call_modules_after = [
            n.target for n in traced.graph.nodes if n.op == "call_module"
        ]
        assert "conv_a" in call_modules_after, \
            "conv_a is used → should survive"
        assert "conv_b" not in call_modules_after, \
            "conv_b is dead → should be eliminated"

    def test_dead_branch_output_unchanged(self):
        model = DeadBranchModel()
        traced = symbolic_trace(model)
        x = torch.randn(1, 3, 8, 8)

        before = traced(x).clone()

        traced.graph.eliminate_dead_code()
        traced.graph.lint()
        traced.recompile()

        after = traced(x)
        assert torch.allclose(before, after)


# =====================================================================
# Models for branch-detachment tests
# =====================================================================

class CatTwoBranchModel(nn.Module):
    """Two-branch model merged via ``torch.cat``."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 16, 3, padding=1)
        self.branch_a = nn.Conv2d(16, 8, 1)
        self.branch_b = nn.Conv2d(16, 8, 1)
        self.head = nn.Conv2d(16, 4, 1)

    def forward(self, x):
        s = self.stem(x)
        a = self.branch_a(s)
        b = self.branch_b(s)
        return self.head(torch.cat([a, b], dim=1))


class AddTwoBranchModel(nn.Module):
    """Two-branch model merged via ``+``."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 16, 3, padding=1)
        self.branch_a = nn.Conv2d(16, 16, 1)
        self.branch_b = nn.Conv2d(16, 16, 1)
        self.head = nn.Conv2d(16, 4, 1)

    def forward(self, x):
        s = self.stem(x)
        a = self.branch_a(s)
        b = self.branch_b(s)
        return self.head(a + b)


class FanOutOperandModel(nn.Module):
    """``head(b(relu(x)) + c.contiguous()) + side(c)``.

    ``c`` has a second reader, so the walk back from the other operand of
    ``b``'s add stops at a fan-out, which alone passes as a full removal.
    """

    def __init__(self):
        super().__init__()
        self.b = nn.Conv2d(4, 4, 1)
        self.c = nn.Conv2d(4, 4, 1)
        self.head = nn.Conv2d(4, 2, 1)
        self.side = nn.Conv2d(4, 2, 1)

    def forward(self, x):
        c = self.c(x)
        return self.head(self.b(torch.relu(x)) + c.contiguous()) + self.side(c)


# =====================================================================
# Helper: simulate the full pruner rewire for a set of module names
# =====================================================================

def _rewire_modules(traced, module_names):
    """Replicate the three-phase rewire from DepthPruner."""
    names_set = set(module_names)

    # Mirror rewire_graph: a pruned module leaves the merges it feeds
    # when its own branch is fully removed.
    full_removals: dict[Node, set[Node]] = {}
    for node in traced.graph.nodes:
        if node.op == "call_module" and node.target in names_set and is_full_branch_removal(node, names_set)[0]:
            for user in node.users:
                if user.op == "call_function" and get_handler_for_target(user.target) is not None:
                    full_removals.setdefault(user, set()).add(node)

    for node in list(traced.graph.nodes):
        if node.op == "call_module" and node.target in names_set:
            detach_from_merge_nodes(node, full_removals)
            node.replace_all_uses_with(node.args[0])
            traced.graph.erase_node(node)
    simplify_merge_nodes(traced.graph)
    traced.graph.eliminate_dead_code()
    traced.graph.lint()
    traced.recompile()


# =====================================================================
# Tests: branch detachment from cat
# =====================================================================

class TestCatBranchDetachment:
    """Pruning one branch should *remove* its entry from the cat input
    list, not redirect it to the predecessor."""

    def test_cat_entry_removed_after_pruning_branch_b(self):
        traced = symbolic_trace(CatTwoBranchModel())
        _rewire_modules(traced, ["branch_b"])

        assert not _has_call_function(traced.graph, torch.cat), \
            "cat should be bypassed after removing one of two branches"

    def test_cat_entry_removed_after_pruning_branch_a(self):
        traced = symbolic_trace(CatTwoBranchModel())
        _rewire_modules(traced, ["branch_a"])

        assert not _has_call_function(traced.graph, torch.cat), \
            "cat should be bypassed after removing one of two branches"

    def test_graph_has_no_pruned_modules_after_branch_removal(self):
        traced = symbolic_trace(CatTwoBranchModel())
        _rewire_modules(traced, ["branch_b"])

        targets = {n.target for n in traced.graph.nodes if n.op == "call_module"}
        assert "branch_b" not in targets
        assert "stem" in targets
        assert "branch_a" in targets
        assert "head" in targets

    def test_surviving_branch_feeds_head_directly(self):
        traced = symbolic_trace(CatTwoBranchModel())
        _rewire_modules(traced, ["branch_b"])

        targets = [n.target for n in traced.graph.nodes if n.op == "call_module"]
        assert "branch_a" in targets, "surviving branch should remain"
        assert "branch_b" not in targets, "pruned branch should be gone"
        assert "head" in targets, "head should remain"


# =====================================================================
# Tests: branch detachment from add
# =====================================================================

class TestAddBranchDetachment:
    """Pruning one branch of an add should bypass the add entirely,
    connecting the surviving branch directly to the add's consumers."""

    def test_add_bypassed_after_pruning_branch_b(self):
        traced = symbolic_trace(AddTwoBranchModel())
        _rewire_modules(traced, ["branch_b"])

        assert not _has_call_function(traced.graph, operator.add), \
            "add should be bypassed after removing one branch"

    def test_add_bypassed_after_pruning_branch_a(self):
        traced = symbolic_trace(AddTwoBranchModel())
        _rewire_modules(traced, ["branch_a"])

        assert not _has_call_function(traced.graph, operator.add), \
            "add should be bypassed after removing one branch"

    def test_surviving_branch_output_used(self):
        model = AddTwoBranchModel()
        traced = symbolic_trace(model)
        x = torch.randn(1, 3, 8, 8)

        _rewire_modules(traced, ["branch_b"])
        out = traced(x)
        assert out.shape == (1, 4, 8, 8), \
            "output should match: stem → branch_a → head"

    @pytest.mark.parametrize("builder", ["fx", "dynamo"])
    def test_another_operand_cannot_remove_a_partial_branch(self, builder):
        """``b`` is bypassed as scored; ``relu`` stays although ``c`` fans out."""
        torch.manual_seed(0)
        model = FanOutOperandModel().eval()
        x = torch.randn(2, 4, 4, 4)
        pruner = _magnitude_pruner(model, x, builder, excluded={"head", "side"})
        item = next(s for s in pruner.get_pruning_groups() if s.group.label == "b")
        assert item.group.root_spec.detect_regime() is dp.PruneRegime.WIDTH_PARTIAL
        pruner.step(groups=[item])
        with torch.no_grad():
            c = model.c(x)
            torch.testing.assert_close(pruner.model(x), model.head(torch.relu(x) + c) + model.side(c))


# =====================================================================
# Models for mul-merge (handler extensibility)
# =====================================================================

class MulSameInputModel(nn.Module):
    """Produces ``mul(x, x)`` -- both operands are the same node."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 16, 3, padding=1)

    def forward(self, x):
        x = self.conv(x)
        return x * x


class SquareModel(nn.Module):
    """``h * h`` computed by the model itself, after a prunable square conv."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 16, 3, padding=1)
        self.mid = nn.Conv2d(16, 16, 1)
        self.head = nn.Conv2d(16, 4, 1)

    def forward(self, x):
        h = self.mid(self.stem(x))
        return self.head(h * h)


# =====================================================================
# Tests: handler registry
# =====================================================================

class TestHandlerRegistry:
    """Verify the handler registry recognises all expected targets."""

    def test_cat_target(self):
        assert is_merge_target(torch.cat)

    def test_add_targets(self):
        assert is_merge_target(operator.add)
        assert is_merge_target(torch.add)
        assert is_merge_target(operator.iadd)

    def test_mul_targets(self):
        assert is_merge_target(operator.mul)
        assert is_merge_target(torch.mul)
        assert is_merge_target(operator.imul)

    def test_sub_targets(self):
        assert is_merge_target(operator.sub)
        assert is_merge_target(torch.sub)

    def test_unknown_target(self):
        assert not is_merge_target(torch.sigmoid)
        assert get_handler_for_target(torch.sigmoid) is None


# =====================================================================
# Tests: mul simplification
# =====================================================================

class TestMulSimplification:
    """``mul(x, x) → x`` when both operands are the same FX node."""

    def test_mul_same_input_is_simplified(self):
        model = MulSameInputModel()
        traced = symbolic_trace(model)

        assert _has_call_function(traced.graph, operator.mul), \
            "precondition: traced graph should contain mul"

        simplify_merge_nodes(traced.graph)
        traced.graph.lint()
        traced.recompile()

        assert not _has_call_function(traced.graph, operator.mul), \
            "mul(x, x) should have been removed"

    def test_rewire_keeps_a_square_the_model_computes(self):
        """``h * h`` (an l2norm's square) stays even when the prune rewires ``h``."""
        torch.manual_seed(0)
        model = SquareModel().eval()
        traced = symbolic_trace(model)
        x = torch.randn(1, 3, 8, 8)

        fx_rewire_and_delete(traced, ["mid"])

        assert _has_call_function(traced.graph, operator.mul)
        with torch.no_grad():
            s = model.stem(x)
            torch.testing.assert_close(traced(x), model.head(s * s))


# =====================================================================
# Tests: branch detachment from mul
# =====================================================================

class TestMulBranchDetachment:
    """Pruning one branch of a mul should bypass the mul entirely."""

    def test_mul_bypassed_after_pruning_branch_b(self):
        traced = symbolic_trace(MulTwoBranchModel())
        _rewire_modules(traced, ["branch_b"])

        assert not _has_call_function(traced.graph, operator.mul), \
            "mul should be bypassed after removing one branch"

    def test_mul_bypassed_after_pruning_branch_a(self):
        traced = symbolic_trace(MulTwoBranchModel())
        _rewire_modules(traced, ["branch_a"])

        assert not _has_call_function(traced.graph, operator.mul), \
            "mul should be bypassed after removing one branch"

    def test_surviving_branch_output_used(self):
        model = MulTwoBranchModel()
        traced = symbolic_trace(model)
        x = torch.randn(1, 3, 8, 8)

        _rewire_modules(traced, ["branch_b"])
        out = traced(x)
        assert out.shape == (1, 4, 8, 8), \
            "output should match: stem → branch_a → head"


# =====================================================================
# Models for cat duplicate-branch dedup (lossless fold)
# =====================================================================

class CatDupConsumerModel(nn.Module):
    """``head(cat([a, x, x, b], 1))`` -- the same node ``x`` appears twice.

    Mimics a C2f cat after a bottleneck collapsed to identity.  The
    consumer ``head`` is a dense 1x1 conv, so the duplicate can be
    folded losslessly into the kept slice.
    """

    def __init__(self):
        super().__init__()
        self.conv_a = nn.Conv2d(3, 4, 1)
        self.conv_x = nn.Conv2d(3, 4, 1)
        self.conv_b = nn.Conv2d(3, 4, 1)
        self.head = nn.Conv2d(16, 8, 1)

    def forward(self, x):
        a = self.conv_a(x)
        m = self.conv_x(x)
        b = self.conv_b(x)
        return self.head(torch.cat([a, m, m, b], dim=1))


class CatDupLinearConsumerModel(nn.Module):
    """``head(cat([x, x], -1))`` with a ``Linear`` consumer."""

    def __init__(self):
        super().__init__()
        self.fc_x = nn.Linear(3, 4)
        self.head = nn.Linear(8, 5)

    def forward(self, x):
        m = self.fc_x(x)
        return self.head(torch.cat([m, m], dim=-1))


class CatDupReturnedModel(nn.Module):
    """``cat([x, x], 1)`` returned directly -- no foldable consumer."""

    def __init__(self):
        super().__init__()
        self.conv_x = nn.Conv2d(3, 4, 1)

    def forward(self, x):
        m = self.conv_x(x)
        return torch.cat([m, m], dim=1)


class CatDupTransposedConsumerModel(nn.Module):
    """``head(cat([x, x], 1))`` with a square ``ConvTranspose2d`` consumer.

    A transposed conv stores its weight as ``[in, out, ...]``, so the
    duplicate must be folded along weight axis 0, not 1.
    """

    def __init__(self, groups=1):
        super().__init__()
        self.conv_x = nn.Conv2d(3, 8, 1)
        self.head = nn.ConvTranspose2d(16, 16, 1, groups=groups)

    def forward(self, x):
        m = self.conv_x(x)
        return self.head(torch.cat([m, m], dim=1))


class CatDupDepthwiseConsumerModel(nn.Module):
    """``head(cat([x, x], 1))`` with a depthwise (grouped) conv consumer."""

    def __init__(self):
        super().__init__()
        self.conv_x = nn.Conv2d(3, 4, 1)
        self.head = nn.Conv2d(8, 8, 3, padding=1, groups=8)

    def forward(self, x):
        m = self.conv_x(x)
        return self.head(torch.cat([m, m], dim=1))


def _run_dedup(traced):
    """Run merge simplification (incl. cat dedup) and recompile."""
    simplify_merge_nodes(traced.graph)
    traced.graph.lint()
    traced.recompile()


def _cat_input_count(traced):
    cats = [n for n in traced.graph.nodes
            if n.op == "call_function" and n.target is torch.cat]
    return len(cats[0].args[0]) if cats else 0


# =====================================================================
# Tests: cat duplicate-branch dedup
# =====================================================================

class TestCatDuplicateDedup:
    """``cat([..., x, x, ...]) → cat([..., x, ...])`` with weight folding.

    The dedup lives in ``CatHandler.simplify`` (module-aware via
    ``graph.owning_module``), so ``simplify_merge_nodes`` drives it.
    """

    def test_duplicate_entry_removed(self):
        traced = symbolic_trace(CatDupConsumerModel())
        assert _cat_input_count(traced) == 4, "precondition: 4 cat inputs"

        _run_dedup(traced)

        assert _cat_input_count(traced) == 3, \
            "one duplicate entry should be folded out of the cat"

    def test_consumer_in_channels_reduced(self):
        traced = symbolic_trace(CatDupConsumerModel())
        _run_dedup(traced)
        assert traced.get_submodule("head").in_channels == 12, \
            "head should lose the duplicate's 4 input channels (16 → 12)"

    def test_output_preserved_lossless(self):
        model = CatDupConsumerModel()
        traced = symbolic_trace(model)
        x = torch.randn(2, 3, 8, 8)
        before = traced(x).clone()

        _run_dedup(traced)
        after = traced(x)

        assert after.shape == before.shape
        assert torch.allclose(before, after, atol=1e-6), \
            "folding duplicate input slices must preserve the output exactly"

    def test_linear_consumer_folds(self):
        model = CatDupLinearConsumerModel()
        traced = symbolic_trace(model)
        x = torch.randn(2, 3)
        before = traced(x).clone()

        _run_dedup(traced)
        after = traced(x)

        assert traced.get_submodule("head").in_features == 4, \
            "linear consumer should drop the duplicate features (8 → 4)"
        assert torch.allclose(before, after, atol=1e-6)

    def test_returned_cat_not_deduped(self):
        traced = symbolic_trace(CatDupReturnedModel())
        _run_dedup(traced)
        assert _cat_input_count(traced) == 2, \
            "cat with no foldable consumer must be left intact"

    def test_depthwise_consumer_not_deduped(self):
        traced = symbolic_trace(CatDupDepthwiseConsumerModel())
        _run_dedup(traced)
        assert _cat_input_count(traced) == 2, \
            "depthwise/grouped consumer cannot fold -- cat must stay"

    def test_transposed_consumer_folds_its_input_axis(self):
        traced = symbolic_trace(CatDupTransposedConsumerModel())
        x = torch.randn(2, 3, 5, 5)
        before = traced(x).clone()

        _run_dedup(traced)

        head = traced.get_submodule("head")
        assert _cat_input_count(traced) == 0, "the single remaining input replaces the cat"
        assert (head.in_channels, tuple(head.weight.shape)) == (8, (8, 16, 1, 1))
        torch.testing.assert_close(traced(x), before)

    def test_grouped_transposed_consumer_not_deduped(self):
        traced = symbolic_trace(CatDupTransposedConsumerModel(groups=2))
        _run_dedup(traced)
        assert _cat_input_count(traced) == 2, \
            "a grouped transposed consumer cannot fold -- cat must stay"


# =====================================================================
# Element-wise merges: a detached branch contributes the merge identity
# =====================================================================

class ElementWiseBranchModel(nn.Module):
    """``head(op(a(h), b(h)))`` for an element-wise *op*."""

    def __init__(self, op):
        super().__init__()
        self.op = op
        self.stem = nn.Conv2d(3, 8, 1)
        self.a = nn.Conv2d(8, 8, 1)
        self.b = nn.Conv2d(8, 8, 1)
        self.head = nn.Conv2d(8, 2, 1)

    def forward(self, x):
        h = self.stem(x)
        return self.head(self.op(self.a(h), self.b(h)))


class ScaledBranchModel(nn.Module):
    """``head(a(stem(x)) * 0.5)``: the merge's other operand is a scalar."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 8, 1)
        self.a = nn.Conv2d(8, 8, 1)
        self.head = nn.Conv2d(8, 2, 1)

    def forward(self, x):
        return self.head(self.a(self.stem(x)) * 0.5)


# Each case: the merge, then the value it must leave when branch a or b is
# pruned, as a function of the two branch outputs.
_ELEMENTWISE_CASES = {
    "a - b": (lambda a, b: a - b, {"a": lambda a, b: -b, "b": lambda a, b: a}),
    "add alpha=2": (lambda a, b: torch.add(a, b, alpha=2),
                    {"a": lambda a, b: 2 * b, "b": lambda a, b: a}),
    "sub alpha=3": (lambda a, b: torch.sub(a, b, alpha=3),
                    {"a": lambda a, b: -3 * b, "b": lambda a, b: a}),
}


class TestElementWiseDetachArithmetic:
    """Removing one operand of ``sub``/``alpha`` merges keeps the sign and scale."""

    @pytest.mark.parametrize("pruned", ["a", "b"])
    @pytest.mark.parametrize("case", list(_ELEMENTWISE_CASES))
    def test_detached_operand_keeps_sign_and_alpha(self, case, pruned):
        op, expected = _ELEMENTWISE_CASES[case]
        model = ElementWiseBranchModel(op).eval()
        traced = symbolic_trace(copy.deepcopy(model))

        fx_rewire_and_delete(traced, [pruned])

        x = torch.randn(2, 3, 4, 4)
        with torch.no_grad():
            h = model.stem(x)
            want = model.head(expected[pruned](model.a(h), model.b(h)))
            torch.testing.assert_close(traced(x), want)

    def test_scalar_operand_bypasses_the_pruned_branch(self):
        model = ScaledBranchModel().eval()
        traced = symbolic_trace(copy.deepcopy(model))

        fx_rewire_and_delete(traced, ["a"])

        x = torch.randn(2, 3, 4, 4)
        with torch.no_grad():
            torch.testing.assert_close(traced(x), model.head(model.stem(x) * 0.5))


# =====================================================================
# Splits: only the chunks an edit removes are dropped
# =====================================================================

class UnusedChunkModel(nn.Module):
    """``u, v = split(c(x), [2, 2], 1)`` where ``v`` is never read, beside
    an unrelated chain ``b(a(x))``."""

    def __init__(self):
        super().__init__()
        self.c = nn.Linear(4, 4)
        self.a = nn.Linear(4, 4)
        self.b = nn.Linear(4, 4)
        self.h = nn.Linear(2, 1)

    def forward(self, x):
        u, v = torch.split(self.c(x), [2, 2], 1)
        return self.h(u) + self.b(self.a(x)).sum(1, keepdim=True)


class TestSplitArgs:
    def test_unrelated_prune_keeps_a_split_with_an_unused_chunk(self):
        model = UnusedChunkModel().eval()
        traced = symbolic_trace(copy.deepcopy(model))

        fx_rewire_and_delete(traced, ["b"])

        [split] = [n for n in traced.graph.nodes if n.target is torch.split]
        assert list(split.args[1]) == [2, 2]
        x = torch.randn(3, 4)
        with torch.no_grad():
            want = model.h(model.c(x)[:, :2]) + model.a(x).sum(1, keepdim=True)
            torch.testing.assert_close(traced(x), want)
