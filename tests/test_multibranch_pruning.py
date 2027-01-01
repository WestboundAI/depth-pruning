"""Integration tests for depth pruning on multi-branch architectures.

Validates end-to-end correctness of merge-node simplification and
dead-code elimination across four structural patterns:

1. **Concatenation** -- branches merged via ``torch.cat``.
2. **Addition** -- branches merged via element-wise ``+``.
3. **Fan-out** -- a shared stem feeds multiple independent branches.
4. **Split + cat** -- ``torch.split`` partitions channels, each chunk
   is processed by a separate branch, then concatenated.

Each test:
- Builds a small multi-branch CNN
- Accumulates gradients (required for Taylor importance)
- Creates a ``DepthPruner``
- Iteratively prunes until no groups remain
- Asserts a valid forward pass after every step
- Checks structural properties of the final graph
"""

import operator

import pytest
import torch
from torch import nn

import depth_pruning as dp
from depth_pruning.utils.metrics import compute_sparsity, get_param_count
from tests.helpers.models import (
    CNN_EXCLUDED, CNN_INPUT, AddMergeCNN, CatMergeCNN, FanOutCatCNN, FanOutCatSkipCNN, SplitCatCNN,
)


# =====================================================================
# Helpers
# =====================================================================

def _warm_gradients(model: nn.Module, inputs: torch.Tensor, steps: int = 5):
    """Run a few forward+backward passes to populate ``.grad_fn`` for
    Taylor-based importance scoring."""
    model.train()
    for _ in range(steps):
        out = model(inputs)
        out.sum().backward()


def _make_pruner(model: nn.Module) -> dp.DepthPruner:
    _warm_gradients(model, CNN_INPUT)
    return dp.DepthPruner(
        model=model,
        example_inputs=CNN_INPUT,
        excluded=CNN_EXCLUDED,
        residual_groups=False,
    )


def _prune_all(pruner: dp.DepthPruner) -> int:
    """Iteratively prune until no groups remain. Returns number of steps."""
    steps = 0
    while True:
        groups = pruner.get_pruning_groups()
        if not groups:
            break
        pruner.step()
        steps += 1
        pruner.model.eval()
        with torch.no_grad():
            out = pruner.model(CNN_INPUT)
        assert out.shape == (1, 10), f"Bad output shape after step {steps}: {out.shape}"
        pruner.model.train()
    return steps


def _has_fx_function(model, target) -> bool:
    """Check if the FX graph of *model* contains a ``call_function``
    node with the given *target*."""
    if not hasattr(model, "graph"):
        return False
    return any(
        n.op == "call_function" and n.target is target
        for n in model.graph.nodes
    )


def _remaining_modules(model) -> set[str]:
    return {name for name, _ in model.named_modules() if name}


# =====================================================================
# Tests: Concatenation merge
# =====================================================================

class TestCatMergePruning:
    """End-to-end pruning of a two-branch concatenation network."""

    def test_iterative_pruning_succeeds(self):
        pruner = _make_pruner(CatMergeCNN())
        steps = _prune_all(pruner)
        assert steps >= 1, "should have pruned at least one group"

    def test_final_model_is_functional(self):
        pruner = _make_pruner(CatMergeCNN())
        _prune_all(pruner)
        pruner.model.eval()
        with torch.no_grad():
            out = pruner.model(CNN_INPUT)
        assert out.shape == (1, 10)

    def test_branch_modules_removed(self):
        """After full pruning, branch-specific modules should be gone."""
        pruner = _make_pruner(CatMergeCNN())
        _prune_all(pruner)
        mods = _remaining_modules(pruner.model)
        for name in ("conv2a", "bn2a", "relu2a", "conv2b", "bn2b", "relu2b",
                      "conv3", "bn3", "relu3"):
            assert name not in mods, f"{name} should have been deleted"

    def test_sparsity_increases(self):
        pruner = _make_pruner(CatMergeCNN())
        baseline = get_param_count(pruner.model)
        _prune_all(pruner)
        assert compute_sparsity(get_param_count(pruner.model), baseline) > 0.0

    def test_fx_group_builder_available(self):
        pruner = _make_pruner(CatMergeCNN())
        assert pruner.group_builder is not None, \
            "CatMergeCNN should be traceable by torch.fx"


# =====================================================================
# Tests: Addition merge
# =====================================================================

class TestAddMergePruning:
    """End-to-end pruning of a two-branch addition network.

    After both branches are pruned, the ``add(x, x)`` node should be
    simplified away by ``simplify_merge_nodes``.
    """

    def test_iterative_pruning_succeeds(self):
        pruner = _make_pruner(AddMergeCNN())
        steps = _prune_all(pruner)
        assert steps >= 1

    def test_final_model_is_functional(self):
        pruner = _make_pruner(AddMergeCNN())
        _prune_all(pruner)
        pruner.model.eval()
        with torch.no_grad():
            out = pruner.model(CNN_INPUT)
        assert out.shape == (1, 10)

    def test_add_simplified_after_full_pruning(self):
        """Once both branches point to the same predecessor, ``add(x, x)``
        should be simplified to ``x``."""
        pruner = _make_pruner(AddMergeCNN())
        _prune_all(pruner)
        assert not _has_fx_function(pruner.model, operator.add), \
            "add(x, x) should have been simplified away"

    def test_branch_modules_removed(self):
        pruner = _make_pruner(AddMergeCNN())
        _prune_all(pruner)
        mods = _remaining_modules(pruner.model)
        for name in ("conv2a", "bn2a", "relu2a", "conv2b", "bn2b", "relu2b",
                      "conv3", "bn3", "relu3"):
            assert name not in mods, f"{name} should have been deleted"

    def test_sparsity_increases(self):
        pruner = _make_pruner(AddMergeCNN())
        baseline = get_param_count(pruner.model)
        _prune_all(pruner)
        assert compute_sparsity(get_param_count(pruner.model), baseline) > 0.0


# =====================================================================
# Tests: Fan-out (shared input, independent branches)
# =====================================================================

class TestFanOutCatPruning:
    """End-to-end pruning of a three-branch fan-out network."""

    def test_iterative_pruning_succeeds(self):
        pruner = _make_pruner(FanOutCatCNN())
        steps = _prune_all(pruner)
        assert steps >= 1

    def test_final_model_is_functional(self):
        pruner = _make_pruner(FanOutCatCNN())
        _prune_all(pruner)
        pruner.model.eval()
        with torch.no_grad():
            out = pruner.model(CNN_INPUT)
        assert out.shape == (1, 10)

    def test_branch_modules_removed(self):
        pruner = _make_pruner(FanOutCatCNN())
        _prune_all(pruner)
        mods = _remaining_modules(pruner.model)
        for name in ("conv2a", "bn2a", "relu2a", "conv2b", "bn2b", "relu2b",
                      "conv2c", "bn2c", "relu2c", "conv3", "bn3", "relu3"):
            assert name not in mods, f"{name} should have been deleted"

    def test_shared_stem_preserved(self):
        """The shared stem (conv1, bn1, relu1) must survive pruning since
        it is excluded and feeds all branches."""
        pruner = _make_pruner(FanOutCatCNN())
        _prune_all(pruner)
        mods = _remaining_modules(pruner.model)
        for name in ("conv1", "bn1", "relu1"):
            assert name in mods, f"{name} (shared stem) should be preserved"

    def test_sparsity_increases(self):
        pruner = _make_pruner(FanOutCatCNN())
        baseline = get_param_count(pruner.model)
        _prune_all(pruner)
        assert compute_sparsity(get_param_count(pruner.model), baseline) > 0.0


# =====================================================================
# Tests: Split + cat (torch.split channels, process, cat back)
# =====================================================================

class TestSplitCatPruning:
    """End-to-end pruning with explicit ``torch.split`` channel partition."""

    def test_iterative_pruning_succeeds(self):
        pruner = _make_pruner(SplitCatCNN())
        steps = _prune_all(pruner)
        assert steps >= 1

    @pytest.mark.parametrize("branch, channels", [("a", range(16)), ("b", range(16, 24)), ("c", range(24, 32))])
    def test_the_stem_loses_the_channels_that_the_branch_read(self, branch, channels):
        pruner = _make_pruner(SplitCatCNN())
        before = pruner.name_to_module["conv1"].weight.detach().clone()
        [ranked] = [scored for scored in pruner.get_pruning_groups() if scored.group.label == f"conv2{branch}"]
        ranked.group.prune()
        kept = [place for place in range(32) if place not in channels]
        assert torch.equal(pruner.name_to_module["conv1"].weight, before[kept])

    def test_final_model_is_functional(self):
        pruner = _make_pruner(SplitCatCNN())
        _prune_all(pruner)
        pruner.model.eval()
        with torch.no_grad():
            out = pruner.model(CNN_INPUT)
        assert out.shape == (1, 10)

    def test_branch_modules_removed(self):
        pruner = _make_pruner(SplitCatCNN())
        _prune_all(pruner)
        mods = _remaining_modules(pruner.model)
        for name in ("conv2a", "bn2a", "relu2a", "conv2b", "bn2b", "relu2b",
                      "conv2c", "bn2c", "relu2c", "conv3", "bn3", "relu3"):
            assert name not in mods, f"{name} should have been deleted"

    def test_shared_stem_preserved(self):
        pruner = _make_pruner(SplitCatCNN())
        _prune_all(pruner)
        mods = _remaining_modules(pruner.model)
        for name in ("conv1", "bn1", "relu1"):
            assert name in mods, f"{name} (shared stem) should be preserved"

    def test_sparsity_increases(self):
        pruner = _make_pruner(SplitCatCNN())
        baseline = get_param_count(pruner.model)
        _prune_all(pruner)
        assert compute_sparsity(get_param_count(pruner.model), baseline) > 0.0


# =====================================================================
# Tests: Fan-out + skip (prune only branches A / B / C)
# =====================================================================

# The skip connection `x + skip` forces conv3's output to stay 32-ch
# (it must match the stem).  conv3/bn3/relu3 are therefore excluded so
# the pruner can only target the three branch groups.
_SKIP_EXCLUDED = {"fc", "conv1", "conv3"}


def _make_skip_pruner(model: nn.Module) -> dp.DepthPruner:
    _warm_gradients(model, CNN_INPUT)
    return dp.DepthPruner(
        model=model,
        example_inputs=CNN_INPUT,
        excluded=_SKIP_EXCLUDED,
        residual_groups=False,
    )


class TestFanOutCatSkipPruning:
    """Depth pruning of FanOutCatSkipCNN: only branches A/B/C are prunable.

    The residual skip from the stem to the add-node requires conv3's
    output channels to equal the stem's 32 channels, so conv3/bn3/relu3
    are excluded.  The pruner must therefore limit itself to the three
    branch groups (conv2a…relu2a, conv2b…relu2b, conv2c…relu2c).
    """

    def test_iterative_pruning_succeeds(self):
        pruner = _make_skip_pruner(FanOutCatSkipCNN())
        steps = _prune_all(pruner)
        assert steps >= 1, "should have pruned at least one branch group"

    def test_final_model_is_functional(self):
        pruner = _make_skip_pruner(FanOutCatSkipCNN())
        _prune_all(pruner)
        pruner.model.eval()
        with torch.no_grad():
            out = pruner.model(CNN_INPUT)
        assert out.shape == (1, 10)

    def test_branch_modules_removed(self):
        """All three branch groups must be eliminated after full pruning."""
        pruner = _make_skip_pruner(FanOutCatSkipCNN())
        _prune_all(pruner)
        mods = _remaining_modules(pruner.model)
        for name in (
            "conv2a", "bn2a", "relu2a",
            "conv2b", "bn2b", "relu2b",
            "conv2c", "bn2c", "relu2c",
        ):
            assert name not in mods, f"{name} (branch) should have been deleted"

    def test_bottleneck_preserved(self):
        """conv3/bn3/relu3 are excluded and must survive pruning."""
        pruner = _make_skip_pruner(FanOutCatSkipCNN())
        _prune_all(pruner)
        mods = _remaining_modules(pruner.model)
        for name in ("conv3", "bn3", "relu3"):
            assert name in mods, f"{name} (bottleneck) should be preserved due to skip"

    def test_stem_preserved(self):
        """The shared stem (conv1/bn1/relu1) must survive pruning."""
        pruner = _make_skip_pruner(FanOutCatSkipCNN())
        _prune_all(pruner)
        mods = _remaining_modules(pruner.model)
        for name in ("conv1", "bn1", "relu1"):
            assert name in mods, f"{name} (stem) should be preserved"

    def test_sparsity_increases(self):
        pruner = _make_skip_pruner(FanOutCatSkipCNN())
        baseline = get_param_count(pruner.model)
        _prune_all(pruner)
        assert compute_sparsity(get_param_count(pruner.model), baseline) > 0.0
