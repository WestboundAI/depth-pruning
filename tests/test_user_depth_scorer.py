"""A calibrated depth scorer of one's own needs only the names that ``depth_pruning`` exports.

The scorer below is the whole of one: what it observes at a boundary, how it
scores one observation, and how it reads a group's score. Calibration,
planning and hooks come from the base class.
"""
from __future__ import annotations

import math

import torch
from torch import nn

import depth_pruning as dp
from tests.helpers.pruners import BUILDERS


class MeanChange(dp.BaseActivationDepthImportance):
    """How much a residual branch changes its input: the mean of ``|z - x|`` over calibration batches."""

    def measurement_requirements(self, measurement):
        reason = None if measurement.residual else "MeanChange measures residual boundaries only"
        return dp.MeasurementRequirements(needs_gradient=False, reduction="mean", unsupported_reason=reason)

    def measure_depth(self, measurement, x, y, grad, alignment):
        return float((y - x).abs().mean()) if x.shape == y.shape else None

    def score_group(self, group):
        key = group.root_spec.measurement_key
        if not self.calibrated_for(group) or key not in self.scores:
            return dp.unscorable(group, self, "a group that its calibration did not measure")
        return self.scores[key]


class Blocks(nn.Module):
    """Three residual blocks whose branches change the input by different amounts, and one plain layer."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Linear(6, 6)
        self.blocks = nn.ModuleList(nn.Linear(6, 6) for _ in range(3))
        self.plain = nn.Linear(6, 6)
        self.head = nn.Linear(6, 2)
        for scale, block in zip((1.0, 0.01, 0.1), self.blocks):
            with torch.no_grad():
                block.weight.mul_(scale)
                block.bias.mul_(scale)

    def forward(self, x):
        h = self.stem(x)
        for block in self.blocks:
            h = h + block(h)
        return self.head(self.plain(h))


@BUILDERS
def test_a_scorer_written_with_public_names_ranks_and_prunes(builder):
    torch.manual_seed(0)
    x = torch.randn(8, 6)
    scorer = MeanChange()
    pruner = dp.DepthPruner(Blocks().eval(), x, excluded={"stem", "head"}, graph_builder_cls=builder,
                            depth_importance=scorer)
    with torch.no_grad():
        before = pruner.model(x)
    pruner.calibrate(lambda model: model(x))

    ranked = {item.group.label: item for item in pruner.get_pruning_groups()}
    scores = {label: item.importance for label, item in ranked.items()}
    additions = sorted((label for label in scores if label.startswith("addition[")), key=scores.get)
    assert additions == ["addition[blocks.1]", "addition[blocks.2]", "addition[blocks.0]"]
    assert all(math.isfinite(scores[label]) for label in additions)

    # Elsewhere it fails closed, and the group keeps the reason.
    plain = ranked["plain"]
    assert math.isinf(plain.importance)
    assert plain.group.unsupported_reason == "MeanChange cannot score a group that its calibration did not measure"
    assert scorer.measurement_plan.unsupported["plain"] == "MeanChange measures residual boundaries only"

    pruner.step()
    assert "blocks.1" not in dict(pruner.model.named_modules())
    with torch.no_grad():
        after = pruner.model(x)
    assert after.shape == before.shape and torch.allclose(after, before, atol=0.05)
