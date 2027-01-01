"""Contracts for the extracted scoring API and activation-only angular policy."""
import importlib
import inspect
import pkgutil
from types import SimpleNamespace

import pytest
import torch
from torch import nn

import depth_pruning as dp
from depth_pruning.pruning.importance.calibrated_base import BaseActivationDepthImportance
from depth_pruning.pruning.importance.depth_scorers.activation import DepthActivationImportance
from depth_pruning.pruning.importance.depth_scorers.aggregate import AggregateDepthImportance
from depth_pruning.pruning.importance.depth_scorers.angular import DepthAngularImportance
from depth_pruning.pruning.importance.width_scorers.activation import WidthActivationImportance
from depth_pruning.pruning.importance.interface import DepthImportance
from depth_pruning.pruning.calibration import HookSession
from depth_pruning.pruning.calibration.planning import ActivationSite
from depth_pruning.pruning.regime import PruneRegime
from depth_pruning.pruning.roots import detect_regime


def test_public_imports_are_identity_aliases():
    package = importlib.import_module("depth_pruning.pruning.importance")
    pruning = importlib.import_module("depth_pruning.pruning")
    assert pruning.PruneRegime is dp.PruneRegime is PruneRegime
    assert pruning.detect_regime is dp.detect_regime is detect_regime
    # The importance package exports scorers only; regimes and measurement planning live elsewhere.
    for name in ("PruneRegime", "detect_regime", "ChainHookSites", "resolve_width_activation_frontier"):
        assert not hasattr(package, name)
    assert package.DepthImportance is dp.DepthImportance is DepthImportance
    for name in ("WidthImportance", "MeasurementRequirements", "CalibratedWidthImportance", "unscorable"):
        assert getattr(package, name) is getattr(dp, name) and name in dp.__all__
    # Two former aliases of the activation scorers, and the retired cosine scorer.
    for gone in ("ActivationChannelImportance", "ActivationDepthImportance", "DepthCosineImportance"):
        assert not hasattr(package, gone) and not hasattr(dp, gone) and gone not in dp.__all__
    assert package.WidthActivationImportance is dp.WidthActivationImportance is WidthActivationImportance
    assert package.DepthActivationImportance is dp.DepthActivationImportance is DepthActivationImportance
    assert package.AggregateDepthImportance is dp.AggregateDepthImportance is AggregateDepthImportance
    assert package.DepthAngularImportance is dp.DepthAngularImportance is DepthAngularImportance
    assert issubclass(DepthAngularImportance, BaseActivationDepthImportance)
    assert not issubclass(DepthAngularImportance, DepthActivationImportance)
    assert not issubclass(AggregateDepthImportance, BaseActivationDepthImportance)


@pytest.mark.parametrize("multivariable,vector", [(False, [6., 8.]), (True, [2., 4.])])
def test_pure_class_methods_use_spatial_only_reduction(multivariable, vector):
    y = torch.tensor([[[[2., -1.]], [[-3., 1.]]]])
    y = torch.cat((y, -y)).requires_grad_(True)
    x, grad = torch.zeros_like(y), torch.ones_like(y)
    width = WidthActivationImportance(multivariable=multivariable)
    depth = DepthActivationImportance(multivariable=multivariable)
    actual = width.channel_taylor(y, grad, channel_axis=1)
    torch.testing.assert_close(actual, torch.tensor(vector))
    assert not actual.requires_grad
    assert depth.residual_taylor(x, y, grad) == pytest.approx(sum(vector))
    assert depth.bypass_taylor(x, y, grad, full_branch=False,
                               remove_indices=None, low=0, high=0) == pytest.approx(sum(vector))


class Residual(nn.Module):
    def __init__(self, *, conv=False, shear=False):
        super().__init__()
        self.branch = nn.Conv2d(2, 2, 1, bias=False) if conv else nn.Linear(2, 2, bias=False)
        self.head = nn.Conv2d(2, 1, 1, bias=False) if conv else nn.Linear(2, 1, bias=False)
        with torch.no_grad():
            # I + branch is a 90-degree rotation, or a shear for mean tests.
            weight = torch.tensor([[0., 1.], [0., 0.]]) if shear else torch.tensor([[-1., -1.], [1., -1.]])
            self.branch.weight.copy_(weight.reshape_as(self.branch.weight))
            self.head.weight.fill_(1.)

    def forward(self, x):
        return self.head(x + self.branch(x))


def angular_pruner(*, conv=False, shear=False, depth=None, example=None):
    depth = DepthAngularImportance() if depth is None else depth
    if example is None:
        example = torch.ones(1, 2, 1, 1) if conv else torch.ones(1, 2)
    return dp.DepthPruner(Residual(conv=conv, shear=shear), example,
                          depth_importance=depth, excluded={"head"}), depth


@pytest.mark.parametrize("shape", [(2,), (1, 2), (1, 3, 2)])
def test_angular_calibration_needs_no_gradients_or_backward(monkeypatch, shape):
    example = torch.ones(shape)
    pruner, scorer = angular_pruner(example=example)
    def unexpected_gradient(*args, **kwargs):
        raise AssertionError("Angular-only calibration installed a gradient hook")
    monkeypatch.setattr(HookSession, "watch_gradient", unexpected_gradient)
    calls = []
    def calibrate(model):
        value = model(example)
        assert not value.requires_grad
        calls.append(value)
    pruner.calibrate(forward_fn=calibrate)
    groups = pruner.get_pruning_groups()
    assert len(calls) == 1 and len(groups) == 1
    assert groups[0].importance == pytest.approx(.5, abs=1e-6)
    assert scorer.calibration_result.channel_scores == scorer.calibration_result.channel_scores_in == {}
    assert not scorer.measurement_plan.unsupported


def test_angular_preserves_mean_of_batch_observations():
    pruner, scorer = angular_pruner(shear=True)
    def calibrate(model):
        model(torch.tensor([[1., 0.], [1., 0.]]))  # batch mean 0
        model(torch.tensor([[-1., 1.]]))  # batch mean 1/4
    pruner.calibrate(forward_fn=calibrate)
    assert pruner.get_pruning_groups()[0].importance == pytest.approx(.125, abs=1e-6)
    assert list(scorer.calibration_result.observation_counts.values()) == [2]
    # Cleanup/recalibration must not retain the previous observations.
    pruner.calibrate(forward_fn=lambda m: m(torch.tensor([[-1., 1.]])))
    assert pruner.get_pruning_groups()[0].importance == pytest.approx(.25, abs=1e-6)


def test_angular_uses_last_token():
    x = torch.tensor([[[1., 0.], [0., 1.]]])
    z = torch.tensor([[[1., 0.], [1., 0.]]])
    assert DepthAngularImportance.angular_distance(x, z) == pytest.approx(.5)
    # The first tokens are orthogonal and the last ones identical: only the last token counts.
    x = torch.tensor([[[0., 1.], [1., 0.]]])
    assert DepthAngularImportance.angular_distance(x, z) == pytest.approx(0.0)


def test_angular_rejects_nchw_with_diagnostic():
    pruner, scorer = angular_pruner(conv=True)
    pruner.calibrate(forward_fn=lambda m: m(torch.ones(1, 2, 1, 1)))
    assert pruner.get_pruning_groups()[0].importance == float("inf")
    assert any("tensor layout" in reason for reason in scorer.measurement_plan.unsupported.values())


def test_angular_unsupported_transform_does_not_collect_width(monkeypatch):
    depth = DepthAngularImportance()
    model = nn.Sequential(nn.Linear(2, 3), nn.Linear(3, 1))
    pruner = dp.DepthPruner(model, torch.ones(1, 2), depth_importance=depth, excluded={"1"})
    def unexpected_width(*args, **kwargs):
        raise AssertionError("Unsupported angular group selected width channels")
    monkeypatch.setattr(dp.TransformRootSpec, "plan_width", unexpected_width)
    def calibrate(model):
        assert all(not m._forward_hooks and not m._forward_pre_hooks for m in model.modules())
        model(torch.ones(1, 2))
    pruner.calibrate(forward_fn=calibrate)
    assert depth.measurement_plan.width_sites == set()
    assert pruner.get_pruning_groups()[0].importance == float("inf")
    assert "residual boundaries only" in depth.measurement_plan.unsupported["0"]


def test_the_activation_scorer_has_one_score_per_regime():
    """The angular scorer is a class of its own, and the merge decides where a full branch is scored."""
    for option, value in (("residual_metric", "angular"), ("full_branch_boundary", "input")):
        with pytest.raises(TypeError, match=option):
            DepthActivationImportance(**{option: value})
    assert DepthActivationImportance.supports_addition_width is True
    assert "supports_addition_width" not in vars(DepthActivationImportance())


def test_generic_binding_and_optional_lifecycle():
    class Minimal(DepthImportance):
        def score_group(self, group):
            return 1.
    class Bound(Minimal):
        def bind_pruner(self, pruner):
            assert pruner.dep_graph is not None
            self.bound = pruner
            self.calls = getattr(self, "calls", 0) + 1
    for scorer in (Minimal(), Bound()):
        pruner = dp.DepthPruner(nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 1)),
                                torch.ones(1, 2), depth_importance=scorer, excluded={"1"},
                                residual_groups=False)
        assert pruner.get_pruning_groups()[0].importance == 1.
        if isinstance(scorer, Bound):
            assert scorer.bound is pruner and scorer.calls == 1


def _library_depth_scorers():
    """Every concrete depth scorer class that the library defines."""
    package = importlib.import_module("depth_pruning.pruning.importance.depth_scorers")
    for module in pkgutil.iter_modules(package.__path__):
        importlib.import_module(f"{package.__name__}.{module.name}")
    found, pending = [], [DepthImportance]
    while pending:
        for scorer_class in pending.pop().__subclasses__():
            pending.append(scorer_class)
            if scorer_class.__module__.startswith("depth_pruning.") and not inspect.isabstract(scorer_class):
                found.append(scorer_class)
    return found


def test_every_depth_scorer_that_binds_exposes_its_pruner():
    """The pruner reads ``scorer.pruner`` to decide whether a scorer must be bound again.

    A scorer that kept its binding under another name would look unbound to
    those checks, which then fall back to their defaults without an error.
    A scorer that cannot be built without arguments checks this in its own tests.
    """
    def needs_arguments(scorer_class):
        return any(parameter.default is parameter.empty
                   and parameter.kind not in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD)
                   for parameter in inspect.signature(scorer_class).parameters.values())

    binding = [scorer_class for scorer_class in _library_depth_scorers()
               if scorer_class.bind_pruner is not DepthImportance.bind_pruner
               and not needs_arguments(scorer_class)]
    assert {AggregateDepthImportance, DepthActivationImportance, DepthAngularImportance} <= set(binding)
    for scorer_class in binding:
        scorer = scorer_class()
        pruner = dp.DepthPruner(nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 1)).eval(), torch.ones(1, 2),
                                depth_importance=scorer, excluded={"1"})
        assert scorer.pruner is pruner, scorer_class.__name__


def test_aggregate_coercion_does_not_mutate_supplied_delegate():
    from torch_pruning.pruner.importance import GroupTaylorImportance
    supplied = GroupTaylorImportance(group_reduction="mean", normalizer="mean")
    with pytest.warns(UserWarning, match="coercing"):
        scorer = AggregateDepthImportance(supplied)
    assert supplied.group_reduction == supplied.normalizer == "mean"
    assert scorer._scorer.group_reduction == "sum" and scorer._scorer.normalizer is None
    pruner = SimpleNamespace(unit_scorers=lambda: {}, model=nn.Linear(2, 2))
    # No declared unit or custom norm path: repeated binding retains the same delegate.
    delegate = scorer._scorer
    scorer.bind_pruner(pruner)
    scorer.bind_pruner(pruner)
    assert scorer._scorer is delegate


def test_mixed_observers_share_one_probe_and_keep_separate_results():
    module = nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        module.weight.copy_(torch.eye(2))
    taylor_values, angular_values = [], []
    width = WidthActivationImportance(multivariable=True)
    baseline = torch.tensor([[1., 0.]])
    with HookSession() as session:
        def taylor(value):
            snapshot = value.detach().clone()
            session.watch_gradient(value, lambda grad: taylor_values.append(width.channel_taylor(snapshot, grad, 1)))
        def angular(value):
            angular_values.append(DepthAngularImportance.angular_distance(baseline, value))
        session.install({ActivationSite(module, "input"): [taylor, angular]})
        assert len(module._forward_pre_hooks) == 1
        module(torch.tensor([[0., 1.]], requires_grad=True)).sum().backward()
        assert len(session.handles) == 1
    assert not session.handles and not module._forward_pre_hooks
    assert angular_values == pytest.approx([.5])
    assert len(taylor_values) == 1
    torch.testing.assert_close(taylor_values[0], torch.tensor([0., 1.]))
