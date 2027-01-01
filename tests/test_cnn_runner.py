"""The CNN example's pruner and passes: what stays in the model, which classifiers it can prune, and which gradients a pass takes."""
from __future__ import annotations

import time

import pytest
import torch
from torch import nn
from torch.nn import functional as F

import depth_pruning as dp

pytest.importorskip("torchvision")
from torchvision import models  # noqa: E402

from cnns import runner  # noqa: E402
from common.report import parameter_count  # noqa: E402
from common.scores import SCORES, WIDTH_SCORERS, finite  # noqa: E402


@pytest.mark.parametrize(("name", "kept"), [
    ("resnet18", {"conv1", "layer2.0.downsample.0", "fc"}),
    ("vgg11_bn", {"features.0", "classifier.0", "classifier.3", "classifier.6"}),
    ("mobilenet_v3_small", {"features.0.0", "classifier.3"}),
    ("shufflenet_v2_x0_5", {"conv1.0", "fc"}),
])
def test_the_stem_and_the_classes_stay(name, kept):
    model = models.get_model(name, weights=None).eval()
    assert kept <= {path for path, _ in model.named_modules()}
    pruner = runner.build_pruner(name, model, torch.randn(1, 3, 32, 32), depth_scorer=None, width_scorer=None)
    removed = {member for group in dp.discover_pruning_groups(pruner) for member in group.root_spec.member_names}
    assert len(removed) >= 5 and not removed & kept


@pytest.mark.parametrize(("name", "size"), [
    ("vgg16_bn", 64), ("densenet121", 64), ("inception_v3", 96), ("efficientnet_b0", 64), ("convnext_tiny", 64),
    ("shufflenet_v2_x1_0", 64),
])
def test_classifiers_of_every_kind_are_ranked_and_pruned(name, size):
    """Check classifiers outside the benchmark. An unbounded search would take far more than a minute."""
    options = {"init_weights": False, "transform_input": True} if name == "inception_v3" else {}  # as its checkpoint
    torch.manual_seed(0)
    model, image = models.get_model(name, weights=None, **options).eval(), torch.randn(1, 3, size, size)
    width, start = WIDTH_SCORERS["weight-magnitude"].build(), time.perf_counter()
    with torch.no_grad():
        reference = model(image)
    pruner = runner.build_pruner(name, model, image, width_scorer=width,
                                 depth_scorer=SCORES["weight-magnitude"].build(None, width))
    torch.testing.assert_close(pruner.measure(lambda traced: traced(image)), reference)
    sizes = [parameter_count(pruner.model)]
    for _ in range(3):
        pruner.step(groups=[finite(pruner.get_pruning_groups())[0]])
        logits = pruner.measure(lambda traced: traced(image))
        assert logits.shape == (1, 1000) and logits.isfinite().all()
        sizes.append(parameter_count(pruner.model))
    assert sizes == sorted(set(sizes), reverse=True) and time.perf_counter() - start < 120


class _Net(nn.Module):
    """Its normalization mixes the images of a batch in train mode only."""

    def __init__(self):
        super().__init__()
        self.conv, self.norm, self.head = nn.Conv2d(3, 4, 3), nn.BatchNorm2d(4), nn.Linear(4, 5)

    def forward(self, x):
        return self.head(F.relu(self.norm(self.conv(x))).mean((2, 3)))


def _data(*sizes: int) -> list:
    torch.manual_seed(0)
    return [(torch.randn(size, 3, 8, 8), torch.randint(0, 5, (size,))) for size in sizes]


def test_weight_gradients_are_those_of_the_mean_loss_over_all_images():
    torch.manual_seed(1)
    net, batches = _Net().train(), _data(4, 2)
    net.conv.weight.requires_grad_(False)  # as a calibration may leave it
    net.conv.weight.grad = torch.ones_like(net.conv.weight)
    runner.accumulate_weight_grads(net, batches)
    found = [parameter.grad.clone() for parameter in net.parameters()]
    assert not net.training
    images, labels = (torch.cat(parts) for parts in zip(*batches))
    for gradient, expected in zip(found, torch.autograd.grad(F.cross_entropy(net(images), labels), [*net.parameters()])):
        torch.testing.assert_close(gradient, expected)


def test_every_calibration_pass_starts_at_the_first_images():
    net, batches, expected, gradients = _Net().eval().requires_grad_(False), _data(4, 2, 4), [], []
    for images, labels in batches:
        leaf = images.clone().requires_grad_(True)
        expected += torch.autograd.grad(F.cross_entropy(net(leaf), labels), leaf)
    net.conv.register_forward_pre_hook(lambda _, inputs: inputs[0].register_hook(gradients.append) and None)
    forward_fn = runner.make_activation_calib_fn(batches)
    for _ in range(2):  # calibration may run the pass twice
        gradients.clear()
        forward_fn(net)
        assert [len(gradient) for gradient in gradients] == [4, 2, 4]
        for gradient, right in zip(gradients, expected):
            torch.testing.assert_close(gradient, right)
    assert not any(images.requires_grad for images, _ in batches)
