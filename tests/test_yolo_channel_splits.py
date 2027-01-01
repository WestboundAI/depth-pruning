"""Checkpoint and grouping regressions for YOLO pruning preparation."""
import copy

import pytest
import torch
from torch import nn

import depth_pruning as dp
from Yolov.utils.channel_splits import YOLO_ADDITION_POLICY, SplitProjection, replace_yolo_channel_splits

blocks = pytest.importorskip("ultralytics.nn.modules.block")


@pytest.mark.parametrize("shortcut", [False, True])
def test_psa_positional_add_belongs_to_attention(shortcut):
    block = blocks.PSABlock(64, num_heads=2, shortcut=shortcut).eval()
    x = torch.randn(2, 64, 6, 5)
    pruner = dp.DepthPruner(block, x, addition_policy=YOLO_ADDITION_POLICY,
                            graph_builder_cls=dp.DynamoGraphBuilder, dynamic_shapes=False)
    inner = pruner.group_builder.get_node("attn.proj.conv").args[0]
    roots = dp.AdditionRootSpec.discover(pruner)
    assert all(root.spec.add_node != inner.name for root in roots)
    assert any(r.node == inner.name and r.reason == "addition is internal to attn"
               for r in pruner.addition_diagnostics)
    torch.testing.assert_close(pruner.model(x), block(x))
    if not shortcut:
        assert not roots
        return

    attention, = [root for root in roots if inner.name in root.spec.removable_nodes]
    assert attention.spec.rule == "identity"
    assert {"attn.qkv.conv", "attn.pe.conv", "attn.proj.conv"} <= set(attention.spec.member_modules)
    expected = x + block.ffn(x)
    dp.PruningGroup(pruner, attention).prune()
    torch.testing.assert_close(pruner.model(x), expected)
    ffn, = dp.AdditionRootSpec.discover(pruner)
    assert "ffn.0.conv" in ffn.spec.member_modules


def test_preparation_checks_the_replacement_in_float64(monkeypatch):
    """The check sees a weight that is off by 1e-5, and rounding in float32 plays no part in it."""
    from ultralytics.nn.tasks import DetectionModel
    from Yolov.utils import channel_splits

    torch.manual_seed(0)
    detector = DetectionModel("yolov8n.yaml", nc=2, verbose=False)
    images = torch.rand(2, 3, 64, 64)
    for module in detector.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.momentum = None  # keep the statistics of this batch, or hardly any signal reaches the head
    with torch.no_grad():
        detector(images)
    before = copy.deepcopy(detector.state_dict())
    prepared = channel_splits.prepare_yolo_for_pruning(detector, images)
    assert any(isinstance(module, SplitProjection) for module in prepared.modules())
    assert not prepared.training and {p.dtype for p in prepared.parameters()} == {torch.float32}
    # The caller's detector keeps its modules, its weights and its mode.
    assert not any(isinstance(module, SplitProjection) for module in detector.modules())
    assert detector.training and all(torch.equal(value, before[name]) for name, value in detector.state_dict().items())

    def replace_wrongly(model):
        replace_yolo_channel_splits(model)
        projection = next(module for module in model.modules() if isinstance(module, SplitProjection))
        projection.branches[0].conv.weight.data.mul_(1 + 1e-5)

    monkeypatch.setattr(channel_splits, "replace_yolo_channel_splits", replace_wrongly)
    with pytest.raises(AssertionError):
        channel_splits.prepare_yolo_for_pruning(detector, images)


def test_custom_attention_forward_can_place_a_residual_before_proj():
    class CustomAttention(blocks.Attention):
        def forward(self, x):
            return self.proj(x + self.pe(x))

    model = CustomAttention(64, num_heads=2).eval()
    x = torch.randn(2, 64, 6, 5)
    pruner = dp.DepthPruner(model, x, addition_policy=YOLO_ADDITION_POLICY)
    root, = dp.AdditionRootSpec.discover(pruner)
    assert root.spec.rule == "identity"
    assert root.spec.add_node == pruner.group_builder.get_node("proj.conv").args[0].name


@pytest.mark.parametrize("training", [False, True])
def test_split_preserves_batchnorm_state_and_gradients(training):
    torch.manual_seed(7)
    native = blocks.C3k2(16, 16, n=2, c3k=True).double().train(training)
    bn = native.cv1.bn
    bn.eps, bn.momentum = 1e-3, 0.03
    bn.running_mean.normal_()
    bn.running_var.uniform_(0.1, 3)
    bn.num_batches_tracked.fill_(17)
    bn.bias.requires_grad_(False)
    converted = copy.deepcopy(native)
    assert replace_yolo_channel_splits(converted) == ["cv1"]
    assert replace_yolo_channel_splits(converted) == []
    pieces = converted.cv1.branches

    x = torch.randn(2, 16, 6, 5, dtype=torch.float64, requires_grad=True)
    y = x.detach().clone().requires_grad_()
    expected, actual = native(x), converted(y)
    torch.testing.assert_close(actual, expected)
    expected.square().mean().backward()
    actual.square().mean().backward()
    torch.testing.assert_close(y.grad, x.grad)
    torch.testing.assert_close(torch.cat([p.conv.weight.grad for p in pieces]), native.cv1.conv.weight.grad)
    torch.testing.assert_close(torch.cat([p.bn.weight.grad for p in pieces]), bn.weight.grad)
    for p in pieces:
        assert (p.bn.eps, p.bn.momentum, p.bn.training) == (bn.eps, bn.momentum, training)
        assert not p.bn.bias.requires_grad
        torch.testing.assert_close(p.bn.num_batches_tracked, bn.num_batches_tracked)
    for attr in ("running_mean", "running_var"):
        torch.testing.assert_close(torch.cat([getattr(p.bn, attr) for p in pieces]), getattr(bn, attr))


@pytest.mark.parametrize("name,args", [
    ("C2", (16, 16)), ("C2f", (16, 16)), ("C2fCIB", (16, 16)), ("C2fPSA", (128, 128)),
    ("C2PSA", (128, 128)), ("PSA", (128, 128)), ("RepNCSPELAN4", (16, 16, 16, 8)),
    ("ELAN1", (16, 16, 15, 8)),  # chunk gives 8 and 7 channels
    ("C2fAttn", (16, 16, 1, 8, 1, 12)),  # guide is a second input
    ("CBLinear", (16, [2, 5, 3])), ("SwiGLUFFN", (16, 8)),
])
def test_native_split_block_forwards(name, args):
    block = getattr(blocks, name)(*args).eval()
    inputs = (torch.randn(2, 3, args[0]),) if name == "SwiGLUFFN" else (torch.randn(2, args[0], 5, 5),)
    if name == "C2fAttn":
        inputs += (torch.randn(2, 3, 12),)
    with torch.no_grad():
        expected = block(*inputs)
        assert replace_yolo_channel_splits(block)
        torch.testing.assert_close(block(*inputs), expected)
        if hasattr(block, "forward_split") and name != "ELAN1":
            torch.testing.assert_close(block.forward_split(*inputs), expected)


def test_fused_checkpoint_and_subclass_with_a_different_forward():
    from ultralytics.utils.torch_utils import fuse_conv_and_bn

    class NoSplit(blocks.C2f):
        def forward(self, x):
            return self.cv1(x)

    ordinary = NoSplit(8, 8)
    assert replace_yolo_channel_splits(ordinary) == []
    model = blocks.C2f(8, 8).eval()
    proj = model.cv1
    proj.conv = fuse_conv_and_bn(proj.conv, proj.bn)
    del proj.bn
    proj.forward = proj.forward_fuse
    x = torch.randn(2, 8, 5, 5)
    expected = model(x)
    replace_yolo_channel_splits(model)
    torch.testing.assert_close(model(x), expected)
    assert all(p.conv.bias is not None and not hasattr(p, "bn") for p in model.cv1.branches)


def test_unsupported_or_shared_projection_fails_before_modifying_any_block():
    model = nn.Sequential(blocks.C2f(8, 8), blocks.CBLinear(8, [4, 4], g=2))
    with pytest.raises(ValueError, match=r"1\.conv:.*ungrouped"):
        replace_yolo_channel_splits(model)
    assert not isinstance(model[0].cv1, SplitProjection)
    model[1] = blocks.C2f(8, 8)
    model[1].cv1.conv.weight = model[0].cv1.conv.weight
    with pytest.raises(ValueError, match="shared"):
        replace_yolo_channel_splits(model)
    assert model[1].cv1.conv.weight is model[0].cv1.conv.weight
