"""A ranking that lacks gradients or a calibration stops, and says what is missing and which call supplies it.

Where only some layers have no gradient, one error covers every group that
deletes or trims them, with the names that leave out exactly those groups.
A group that no scorer supports still ranks last, with its reason.
"""

from __future__ import annotations

import copy
import math
import random
import re

import pytest
import torch
import torch_pruning as tp
from torch import nn

import depth_pruning as dp
from depth_pruning.errors import MissingGradients, MissingMeasurements

LACKS = {
    "weight": "weight gradients, and some are missing; run a backward pass through pruner.model before ranking. "
              "A layer that is frozen, or that the loss does not reach, gets none",
    "activation": "activation gradients, and some are missing; "
                  "run a backward pass through pruner.model in forward_fn and calibrate again. "
                  "A layer that the loss does not reach gets none",
}
NO_CHANNELS = "The width scorer is not calibrated for this graph; call pruner.calibrate_width(forward_fn)"
NOT_CALIBRATED = "The depth scorer is not calibrated for this graph; call pruner.calibrate(forward_fn)"
INPUT = torch.randn(2, 4, generator=torch.Generator().manual_seed(0))


def _reads(scorers: str, source: str = "weight") -> str:
    """The reason of a ranking whose *scorers*, "depth", "width" or "both", lack gradients of *source*."""
    return ("Both scorers read " if scorers == "both" else f"The {scorers} scorer reads ") + LACKS[source]


class Residual(nn.Module):
    """A residual layer (an addition group) and a layer that narrows the width (a transform group)."""

    def __init__(self):
        super().__init__()
        self.stem, self.branch = nn.Linear(4, 8), nn.Linear(8, 8)
        self.narrow, self.head = nn.Linear(8, 6), nn.Linear(6, 2)

    def forward(self, x):
        x = self.stem(x)
        return self.head(self.narrow(x + self.branch(x)))


class TwoHeads(nn.Module):
    """A loss on the first output does not reach ``aux``. ``wide`` feeds both, so trimming it also trims ``aux``."""

    def __init__(self):
        super().__init__()
        self.wide, self.branch, self.head = nn.Linear(4, 8), nn.Linear(8, 8), nn.Linear(8, 2)
        self.aux = nn.ModuleDict({"branch": nn.Linear(8, 8), "narrow": nn.Linear(8, 6), "head": nn.Linear(6, 2)})

    def forward(self, x):
        x = self.wide(x)
        x = x + self.branch(x)
        return self.head(x), self.aux["head"](self.aux["narrow"](x + self.aux["branch"](x)))


def _pruner(model=Residual, excluded=("stem", "head"), frozen=(), **scorers) -> dp.DepthPruner:
    torch.manual_seed(0)
    model = model().eval()
    for name in frozen:
        model.get_submodule(name).requires_grad_(False)
    chosen = {model.get_submodule(name.removeprefix("model.")) if name.startswith("model.") else name for name in excluded}
    return dp.DepthPruner(model, INPUT, excluded=chosen, **scorers)


def _magnitude():
    return tp.importance.GroupMagnitudeImportance(p=2, group_reduction="sum", normalizer=None)


def _backward(model):
    """The loss of :class:`Residual`'s output, or of the first output of a model with several."""
    output = model(INPUT.clone().requires_grad_())
    (output[0] if isinstance(output, tuple) else output).pow(2).sum().backward()


class ByTrial(dp.DepthImportance):
    """Reads no gradient: like trial removal, it scores all groups in one call by editing the model."""

    supports_addition_groups = supports_addition_width = scores_in_batch = True

    def score_group(self, group):
        return group.trial(lambda model: sum(float(out.pow(2).sum()) for out in _outputs(model)))

    def score_groups(self, groups):
        return [self.score_group(group) for group in groups]


def _outputs(model) -> tuple[torch.Tensor, ...]:
    output = model(INPUT)
    return output if isinstance(output, tuple) else (output,)


def _message(pruner) -> str:
    """What a ranking and a step say. Both stop before any edit, so the model stays as it was."""
    version, said = pruner.graph_version, set()
    for call in (pruner.get_pruning_groups, pruner.step):
        with pytest.raises(ValueError, match="^Cannot rank ") as raised:
            call()
        said.add(str(raised.value))
    assert pruner.graph_version == version and pruner.graph_rollbacks == 0
    [message] = said
    return message


def _names(message: str) -> list[str]:
    """What the message says to add to ``excluded``: ``model.`` starts the name of a module itself."""
    listed = message.partition(". To rank the others, add to excluded: ")[2]
    return [name.strip('"') for name in listed.split(", ")] if listed else []


def _ranks(pruner, labels=("addition[branch]", "narrow")) -> None:
    ranked = pruner.get_pruning_groups()
    assert sorted(item.group.label for item in ranked) == sorted(labels)
    assert all(math.isfinite(item.importance) for item in ranked)


def _weights_alone():
    return dp.AggregateDepthImportance(_magnitude())


# -- Nothing was run -----------------------------------------------------------------

@pytest.mark.parametrize("depth,width,which,reason", [
    (None, None, "any of the 2 groups", _reads("both")),
    (None, _magnitude, "any of the 2 groups", _reads("depth")),
    (_weights_alone, None, "narrow", _reads("width") + '. To rank the others, add to excluded: "narrow"'),
    (ByTrial, None, "narrow", _reads("width") + '. To rank the others, add to excluded: "narrow"'),
], ids=["both", "depth", "width", "width under trials"])
def test_missing_gradients_of_either_scorer_stop_the_ranking(depth, width, which, reason):
    scorers = {"depth_importance": depth, "width_importance": width}
    pruner = _pruner(**{role: make() for role, make in scorers.items() if make is not None})
    assert _message(pruner) == f"Cannot rank {which}: {reason}"
    _backward(pruner.model)
    _ranks(pruner)
    pruner.step()


@pytest.mark.parametrize("depth", [_weights_alone, ByTrial], ids=["weights", "trials"])
def test_a_width_scorer_that_is_not_calibrated_stops_the_ranking_too(depth):
    pruner = _pruner(depth_importance=depth(), width_importance=dp.WidthActivationImportance())
    assert _message(pruner) == f"Cannot rank narrow: {NO_CHANNELS}"
    pruner.calibrate_width(_backward)
    _ranks(pruner)


def test_an_activation_scorer_asks_for_a_calibration_before_the_first_ranking_and_after_each_edit():
    width = dp.WidthActivationImportance()
    pruner = _pruner(depth_importance=dp.DepthActivationImportance(width_scorer=width), width_importance=width)
    assert _message(pruner) == f"Cannot rank addition[branch]: {NOT_CALIBRATED}"
    pruner.calibrate(_backward)
    _ranks(pruner)
    pruner.step()
    with pytest.raises(ValueError, match=re.escape(NOT_CALIBRATED)):
        pruner.step()


def test_a_calibration_without_a_backward_pass_stops_every_scorer_that_reads_it():
    width = dp.WidthActivationImportance()
    pruner = _pruner(depth_importance=dp.DepthActivationImportance(width_scorer=width), width_importance=width)
    pruner.calibrate(lambda model: model(INPUT.clone().requires_grad_()))
    assert _message(pruner) == f"Cannot rank any of the 2 groups: {_reads('both', 'activation')}"

    pruner = _pruner(depth_importance=ByTrial(), width_importance=dp.WidthActivationImportance())
    pruner.calibrate_width(lambda model: model(INPUT.clone().requires_grad_()))
    assert _message(pruner).startswith(f"Cannot rank narrow: {_reads('width', 'activation')}")


# -- Only some layers have no gradient -----------------------------------------------

def _activation_both():
    width = dp.WidthActivationImportance()
    return dict(depth_importance=dp.DepthActivationImportance(width_scorer=width), width_importance=width)


@pytest.mark.parametrize("scorers,measure,reads,left_out,ranked", [
    (dict, lambda pruner: _backward(pruner.model), _reads("both"), ["wide", "aux"], ["addition[branch]"]),
    (_activation_both, lambda pruner: pruner.calibrate(_backward), _reads("both", "activation"),
     ["wide", "aux"], ["addition[branch]"]),
    (lambda: dict(depth_importance=dp.DepthActivationImportance(), width_importance=_magnitude()),
     lambda pruner: pruner.calibrate(_backward), _reads("depth", "activation"), ["wide", "aux"], ["addition[branch]"]),
    (lambda: dict(depth_importance=ByTrial(), width_importance=dp.WidthActivationImportance()),
     lambda pruner: pruner.calibrate_width(_backward), _reads("width", "activation"),
     ["wide", "aux.narrow"], ["addition[branch]", "addition[aux.branch]"]),
    (lambda: dict(depth_importance=_weights_alone(), width_importance=dp.WidthActivationImportance()),
     lambda pruner: pruner.calibrate_width(_backward), _reads("width", "activation"),
     ["wide", "aux.narrow"], ["addition[branch]", "addition[aux.branch]"]),
], ids=["weights", "activations", "activations for the groups", "activations under trials", "activations for the channels"])
def test_a_loss_that_misses_a_branch_stops_the_ranking_until_its_groups_are_excluded(
        scorers, measure, reads, left_out, ranked):
    """Whatever a scorer reads, one error names all groups that it cannot rank. The others then rank."""
    pruner = _pruner(TwoHeads, ("head",), **scorers())
    measure(pruner)
    message = _message(pruner)
    count = 4 - len(ranked)
    assert message.startswith(f"Cannot rank {count} of the 4 groups: {reads}. To rank the others")
    assert _names(message) == left_out

    pruner = _pruner(TwoHeads, ("head", *left_out), **scorers())
    measure(pruner)
    _ranks(pruner, ranked)
    pruner.step()


def test_each_kind_of_gradient_that_is_missing_has_its_sentence():
    """Activation Taylor for the groups with the default width scorer: calibration and a backward pass, each its own."""
    pruner = _pruner(TwoHeads, ("head",), depth_importance=dp.DepthActivationImportance())
    _backward(pruner.model)
    pruner.calibrate(_backward)
    message = _message(pruner)
    assert _reads("width") in message and _reads("depth", "activation") in message
    assert _names(message) == ["wide", "aux"]


@pytest.mark.parametrize("frozen,left_out,ranked", [
    ("narrow", ["narrow"], ["addition[branch]"]),
    ("branch", [], []),  # removing ``narrow`` also trims the output channels of ``branch``, so no group is left
])
def test_a_frozen_layer_stops_the_ranking_until_its_groups_are_excluded(frozen, left_out, ranked):
    pruner = _pruner(frozen=[frozen])
    _backward(pruner.model)
    message = _message(pruner)
    assert _names(message) == left_out
    if not ranked:
        assert message == f"Cannot rank any of the 2 groups: {_reads('both')}"
        return
    assert message == f'Cannot rank narrow: {_reads("width")}. To rank the others, add to excluded: "narrow"'
    pruner = _pruner(excluded=("stem", "head", *left_out), frozen=[frozen])
    _backward(pruner.model)
    _ranks(pruner, ranked)


# -- The names leave out exactly the groups that lack gradients ------------------------

class Block(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.conv1, self.norm, self.conv2 = nn.Linear(width, width), nn.LayerNorm(width), nn.Linear(width, width)

    def forward(self, x):
        return x + self.conv2(self.norm(self.conv1(x)))


class Stages(nn.Module):
    """Named as a ResNet: ``conv1`` is also the name of a layer in every block."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Linear(4, 8)
        self.layer1, self.layer2 = nn.Sequential(Block(8), Block(8)), nn.Sequential(Block(8), Block(8))
        self.narrow, self.fc = nn.Linear(8, 6), nn.Linear(6, 2)

    def forward(self, x):
        return self.fc(self.narrow(self.layer2(self.layer1(self.conv1(x)))))


def _after(names, frozen, excluded=("fc",), **options) -> list[str]:
    pruner = _pruner(Stages, (*excluded, *names), frozen, **options)
    _backward(pruner.model)
    return sorted(item.group.label for item in pruner.get_pruning_groups())


def test_a_name_that_other_layers_share_is_given_as_the_module_itself():
    """``"conv1"`` in ``excluded`` would also match the first layer of every block, whose groups would be gone."""
    def ask(*frozen):
        # Magnitude chooses the channels, so only what a group deletes has to have a gradient.
        pruner = _pruner(Stages, ("fc",), frozen, width_importance=_magnitude(), depth_importance=OwnWeights())
        _backward(pruner.model)
        return _names(_message(pruner))

    assert ask("conv1") == ["model.conv1"]
    assert ask("conv1", "layer1") == ["model.conv1", "layer1"]
    assert ask("layer1.0.conv1", "layer2.1.norm") == ["layer1.0", "layer2.1"]


class OwnWeights(dp.DepthImportance):
    """Reads the gradients of what a group deletes, and not of what it trims."""

    supports_addition_groups = supports_addition_width = True

    def score_group(self, group):
        weights = [weight for name in group.root_spec.member_names if name in group.pruner.name_to_module
                   for weight in group.pruner.name_to_module[name].parameters()]
        if any(weight.grad is None for weight in weights):
            raise MissingGradients("weight", "depth")
        return sum(float((weight.detach() * weight.grad).abs().sum()) for weight in weights)


@pytest.mark.parametrize("residual_groups", [True, False])
def test_the_names_leave_out_exactly_the_groups_that_lack_gradients(residual_groups):
    """Random frozen layers: with the names of one message, the next ranking has all the other groups and no new one."""
    options = lambda: dict(width_importance=_magnitude(), depth_importance=OwnWeights(), residual_groups=residual_groups)
    layers = [name for name, module in Stages().named_modules() if list(module.parameters(recurse=False)) and name != "fc"]
    everything = _after((), (), **options())
    draw, asked = random.Random(0), 0
    for count in (1, 1, 2, 2, 3, 4, 6, 8):
        frozen = draw.sample(layers, count)
        pruner = _pruner(Stages, ("fc",), frozen, **options())
        _backward(pruner.model)
        lacking = {group.label for group in dp.discover_pruning_groups(pruner)
                   if any(name in frozen for name in group.root_spec.member_names)}
        if len(lacking) in (0, len(everything)):
            continue
        asked += 1
        assert _after(_names(_message(pruner)), frozen, **options()) == sorted(set(everything) - lacking), frozen
    assert asked >= 5


def test_groups_outside_the_ranking_are_not_named_either():
    """Ranking the residual groups alone: the names must not reach a layer that this ranking was not asked about."""
    class Flat(nn.Module):
        def __init__(self):
            super().__init__()
            self.part = nn.ModuleDict({name: nn.Linear(4, 4) for name in ("first", "second")} | {"wide": nn.Linear(4, 6)})
            self.head = nn.Linear(6, 2)

        def forward(self, x):
            x = x + self.part["first"](x)
            return self.head(self.part["wide"](x + self.part["second"](x)))

    pruner = _pruner(Flat, ("head",), ["part.first"], width_importance=_magnitude(), depth_importance=OwnWeights())
    _backward(pruner.model)
    branches = [group for group in dp.discover_pruning_groups(pruner) if group.label.startswith("addition")]
    with pytest.raises(ValueError, match=r"^Cannot rank addition\[part\.first\]: ") as raised:
        dp.score_pruning_groups(branches, pruner.depth_importance)
    assert _names(str(raised.value)) == ["part.first"]


def test_groups_without_a_module_are_named_by_their_labels():
    """Two additions that hold only a parameter: there is no layer to exclude, so the message lists the groups."""
    class Gains(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem, self.branch, self.head = nn.Linear(4, 8), nn.Linear(8, 8), nn.Linear(8, 2)
            self.first, self.second = nn.Parameter(torch.ones(8)), nn.Parameter(torch.ones(8))

        def forward(self, x):
            x = self.stem(x)
            x = x + x * self.first
            x = x + x * self.second
            return self.head(x + self.branch(x))

    class ParameterFree(dp.DepthImportance):
        supports_addition_groups = True

        def score_group(self, group):
            if group.label == "addition[branch]":
                return 1.0
            raise MissingGradients("weight", "depth")

    pruner = _pruner(Gains, depth_importance=ParameterFree())
    assert _message(pruner) == f"Cannot rank addition[add], addition[add_1]: {_reads('depth')}"


# -- What still goes on ---------------------------------------------------------------

def test_scorers_that_read_only_weights_need_nothing():
    _ranks(_pruner(depth_importance=_weights_alone(), width_importance=_magnitude()))


def test_groups_that_need_no_channels_rank_alone_without_the_width_scorer():
    pruner = _pruner(depth_importance=ByTrial())
    branches = [group for group in dp.discover_pruning_groups(pruner) if isinstance(group.root_spec, dp.AdditionRootSpec)]
    [branch] = dp.score_pruning_groups(branches, pruner.depth_importance)
    assert math.isfinite(branch.importance)
    pruner.step(groups=[branch])
    assert "branch" not in pruner.name_to_module


def test_a_calibration_goes_on_without_the_gradients_that_only_some_groups_need():
    """Activation Taylor for the groups, with the default width scorer: only ``narrow`` needs weight gradients."""
    pruner = _pruner(depth_importance=dp.DepthActivationImportance())
    pruner.calibrate(_backward)
    groups = {group.label: group for group in dp.discover_pruning_groups(pruner)}
    [branch] = dp.score_pruning_groups([groups["addition[branch]"]], pruner.depth_importance)
    assert math.isfinite(branch.importance)
    assert _message(pruner).startswith(f"Cannot rank narrow: {_reads('width')}")


def test_activation_taylor_ranks_frozen_layers():
    """It reads the gradients of the activations, which pass through a layer whether its weights train or not."""
    pruner = _pruner(frozen=["branch", "narrow"], **_activation_both())
    pruner.calibrate(_backward)
    _ranks(pruner)
    assert not any(weight.requires_grad for name in ("branch", "narrow")
                   for weight in pruner.model.get_submodule(name).parameters())


def test_a_group_that_no_scorer_supports_still_ranks_last_with_its_reason():
    """The angular scorer cannot score ``narrow``. No measurement would change that, so the ranking goes on."""
    pruner = _pruner(depth_importance=dp.DepthAngularImportance())
    assert _message(pruner) == f"Cannot rank addition[branch]: {NOT_CALIBRATED}"
    pruner.calibrate(lambda model: model(INPUT))
    branch, narrow = pruner.get_pruning_groups()
    assert math.isfinite(branch.importance)
    assert narrow.group.label == "narrow" and math.isinf(narrow.importance) and narrow.group.unsupported_reason


def test_a_group_whose_channels_cannot_be_observed_ranks_last_though_the_calibration_ran(monkeypatch):
    """No other loss would help it, so it is unsupported and does not stop the ranking."""
    from depth_pruning.pruning.importance.width_scorers import unit_scorers

    monkeypatch.setattr(unit_scorers, "resolve_width_activation_frontier", lambda group, dg=None: None)
    pruner = _pruner(depth_importance=_weights_alone(), width_importance=dp.WidthActivationImportance())
    pruner.calibrate_width(_backward)
    branch, narrow = pruner.get_pruning_groups()
    assert math.isfinite(branch.importance) and math.isinf(narrow.importance)
    assert narrow.group.unsupported_reason == "Required width measurements or channel plan are missing"


@pytest.mark.parametrize("scorer", [dp.DepthActivationImportance, dp.DepthAngularImportance])
def test_a_boundary_that_calibration_cannot_measure_says_so(scorer, monkeypatch):
    """The scorer learns it only while the calibration runs, from the tensors, so the plan of the group is there."""
    monkeypatch.setattr(scorer, "measure_depth", lambda *_: None)
    pruner = _pruner(depth_importance=scorer(), width_importance=_magnitude())
    pruner.calibrate(_backward)
    reason = "Invalid boundary alignment or unsupported tensor layout"
    branch = {item.group.label: item for item in pruner.get_pruning_groups()}["addition[branch]"]
    assert math.isinf(branch.importance) and branch.group.unsupported_reason == reason


# -- The error itself -------------------------------------------------------------------

def test_one_unranked_group_says_what_its_scorer_lacks():
    pruner = _pruner()
    groups = {group.label: group for group in dp.discover_pruning_groups(pruner)}
    with pytest.raises(MissingMeasurements) as raised:
        groups["narrow"].prune()
    assert str(raised.value) == _reads("width")
    with pytest.raises(ValueError, match=f"^Cannot rank narrow: {re.escape(_reads('width'))}$"):
        dp.score_pruning_groups([groups["narrow"]], pruner.depth_importance)


def test_the_error_of_missing_gradients_can_be_copied():
    """Calibration keeps a copy, without the traceback that would hold its graph, and each ranking raises another."""
    error = MissingGradients("activation", "width")
    again = copy.copy(error)
    assert type(again) is MissingGradients and str(again) == str(error) == _reads("width", "activation")
    assert isinstance(error, MissingMeasurements) and isinstance(error, ValueError)
