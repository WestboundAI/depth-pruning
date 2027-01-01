"""Channel layouts and gradients through the production activation probes."""

from contextlib import contextmanager

import pytest
import torch
from torch import nn

from depth_pruning.pruning.calibration import CalibrationRunner, HookSession
from depth_pruning.pruning.importance.depth_scorers.activation import DepthActivationImportance
from depth_pruning.pruning.importance.width_scorers.activation import WidthActivationImportance
from depth_pruning.pruning.importance.numerics import (
    activation_channel_axis,
)
from depth_pruning.pruning.calibration.planning import ActivationMeasurementPlan, ActivationSite


@contextmanager
def capture_input(module):
    """Observe values/gradients on the edge created by the production installer."""
    observations, handles = [], []

    def observe(value):
        snapshot = value.detach().clone()

        def record(grad):
            observations.append((snapshot, grad.detach().clone()))

        handles.append(value.register_hook(record))

    try:
        with HookSession() as session:
            session.install({ActivationSite(module, "input"): [observe]})
            yield observations
    finally:
        for handle in handles:
            handle.remove()


@pytest.mark.parametrize("module,shape,channels", [
    (nn.Conv1d(2, 3, 1), (1, 2, 5), 2),
    (nn.Conv1d(2, 3, 1), (2, 5), 2),
    (nn.Conv2d(2, 3, 1), (1, 2, 4, 5), 2),
    (nn.Linear(2, 3), (1, 4, 5, 2), 2),
])
def test_module_specific_input_axes(module, shape, channels):
    x = torch.ones(shape, requires_grad=True)
    with torch.no_grad():
        module.weight.fill_(1)
    with capture_input(module) as observed:
        module(x).sum().backward()
    value, grad = observed[0]
    axis = activation_channel_axis(module, value)
    dims = tuple(d for d in range(value.ndim) if d != axis)
    scores = (value * grad).abs().sum(dim=dims)
    assert scores.shape == (channels,)
    torch.testing.assert_close(scores, torch.full((channels,), x.numel() / channels * 3))


@pytest.mark.parametrize("module,shape,channels,per_channel", [
    (nn.Conv2d(4, 1, 1, bias=False), (2, 4, 3, 3), 4, 18.),
    (nn.Linear(8, 1, bias=False), (2, 5, 8), 8, 10.),
    (nn.Linear(6, 1, bias=False), (3, 6), 6, 3.),
], ids=["nchw", "bsh", "nc"])
def test_calibration_callback_reduces_nonchannel_dimensions(module, shape, channels, per_channel):
    model = nn.Sequential(module)
    nn.init.ones_(module.weight)
    width = WidthActivationImportance()
    depth = DepthActivationImportance(width_scorer=width)
    runner = CalibrationRunner(depth)
    measurements = ActivationMeasurementPlan(width_sites={ActivationSite(module, "input")})
    runner.prepare_callbacks(measurements, bypass=False)
    runner.run_pass(
        model, lambda m: m(torch.ones(shape, requires_grad=True)).sum().backward(),
    )
    torch.testing.assert_close(width.scores_in[id(module)], torch.full((channels,), per_channel))
    assert width.scores == {}


@pytest.mark.parametrize("multivariable", [False, True])
@pytest.mark.parametrize("activation_width", [False, True])
@pytest.mark.parametrize("layout", ["nc", "bsh", "nchw", "c", "cl", "chw",
                                    "batched_bsh", "batched_nchw"])
def test_multivariable_width_reduction(multivariable, activation_width, layout):
    if layout in {"nchw", "cl", "chw", "batched_nchw"}:
        module = (nn.Conv1d(2, 2, 1, bias=False) if layout == "cl" else
                  nn.Conv2d(2, 2, 1, bias=False))
        x = torch.tensor([[[[1., -1.]], [[2., -1.]]]])
        if layout == "cl":
            x = x.reshape(2, 2)
        elif layout == "chw":
            x = x.squeeze(0)
        elif layout == "batched_nchw":
            x = torch.tensor([[[[2., -1.]], [[3., -1.]]],
                              [[[-3., 1.]], [[-2., 1.]]]])
    else:
        module = nn.Linear(2, 2, bias=False)
        x = torch.tensor([[1., 2.], [-1., -1.]])
        if layout == "bsh":
            x = x.unsqueeze(0)
        elif layout == "c":
            x = torch.tensor([-1., 2.])
        elif layout == "batched_bsh":
            x = torch.tensor([[[2., 3.], [-1., -1.]],
                              [[-3., -2.], [1., 1.]]])
    with torch.no_grad():
        module.weight.copy_(torch.eye(2).reshape_as(module.weight))
    model = nn.Sequential(module)
    width = WidthActivationImportance(multivariable=multivariable) if activation_width else None
    # An activation width scorer controls its own store, independently of
    # the depth setting. Weight-based selection uses the depth setting.
    depth = DepthActivationImportance(
        width_scorer=width, multivariable=not multivariable if activation_width else multivariable,
    )
    runner = CalibrationRunner(depth)
    measurements = ActivationMeasurementPlan(width_sites={
        ActivationSite(module, "input"), ActivationSite(module, "output"),
    })
    runner.prepare_callbacks(measurements, bypass=False)
    runner.run_pass(model, lambda m: m(x.clone().requires_grad_(True)).sum().backward())
    if layout.startswith("batched_"):
        # Spatial/token cancellation occurs inside each sample. Opposite
        # sample totals must not cancel: old abs(sum_batch(...)) gave [1,1].
        expected = [3., 3.] if multivariable else [7., 7.]
    elif layout == "c":
        expected = [1., 2.]
    else:
        # NC has no spatial/token dimensions, so both modes agree.
        expected = [0., 1.] if multivariable and layout != "nc" else [2., 3.]
    for store in (depth.calibration_result.channel_scores_in, depth.calibration_result.channel_scores):
        torch.testing.assert_close(store[id(module)], torch.tensor(expected))

    if layout.startswith("batched_"):
        # With a sum loss, regrouping the same samples into separate forwards
        # must preserve the accumulated score.
        depth.calibration_result.channel_scores_in.clear()
        depth.calibration_result.channel_scores.clear()
        runner.prepare_callbacks(measurements, bypass=False)
        def calibrate_separately(m):
            for sample in x.split(1):
                m(sample.clone().requires_grad_(True)).sum().backward()
        runner.run_pass(model, calibrate_separately)
        for store in (depth.calibration_result.channel_scores_in, depth.calibration_result.channel_scores):
            torch.testing.assert_close(store[id(module)], torch.tensor(expected))


def test_probe_preserves_forward_and_upstream_gradients_with_inplace_relu():
    model = nn.Sequential(nn.Linear(2, 2), nn.ReLU(inplace=True))
    with torch.no_grad():
        model[0].weight.copy_(torch.eye(2))
        model[0].bias.zero_()
    x = torch.tensor([[-2., 3.]], requires_grad=True)
    expected = model(x)
    expected.sum().backward()
    expected_grad = x.grad.clone()
    x.grad = None
    with capture_input(model[0]) as observed:
        actual = model(x)
        actual.sum().backward()
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(x.grad, expected_grad)
    value, grad = observed[0]
    torch.testing.assert_close((value * grad).abs(), torch.tensor([[0., 3.]]))


def test_probe_handles_keyword_input_and_repeated_invocation_snapshots():
    module = nn.Linear(1, 1, bias=False)
    nn.init.ones_(module.weight)
    x = torch.tensor([[2.]], requires_grad=True)
    with capture_input(module) as observed:
        (module(input=x) + 3 * module(input=2*x)).sum().backward()
    terms = [float((value * grad).abs().sum()) for value, grad in observed]
    assert sorted(terms) == [2., 12.]
    assert x.grad.item() == 7
