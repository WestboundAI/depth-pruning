"""The YOLO example's export must cover calibration and validation batch sizes."""

from types import SimpleNamespace

import pytest
import torch

import depth_pruning as dp
from common.scores import finite, weight_magnitude, weight_taylor
from depth_pruning.graph.cat_ancestors import analyze_cat_predecessor


def _activation_taylor():
    width = dp.WidthActivationImportance()
    return {"width_scorer": width, "depth_scorer": dp.DepthActivationImportance(width_scorer=width)}


def _batch(size):
    return {
        "img": torch.full((size, 3, 64, 64), 128, dtype=torch.uint8),
        "cls": torch.zeros(size, 1),
        "bboxes": torch.tensor([[0.5, 0.5, 0.25, 0.25]]).repeat(size, 1),
        "batch_idx": torch.arange(size, dtype=torch.float32),
    }


@pytest.mark.parametrize("family", ["yolov8", "yolo11", "yolo26"])
def test_weight_taylor_ranking_and_pruning_on_local_architectures(family):
    pytest.importorskip("ultralytics")
    from ultralytics.nn.tasks import DetectionModel
    from Yolov.runner import build_pruner
    from Yolov.utils.model_adapters import yolo_detect_output

    torch.manual_seed(0)
    model = DetectionModel(f"{family}n.yaml", verbose=False).eval()
    head = model.model[-1]
    images = torch.rand(2, 3, 64, 64)
    width = weight_taylor()
    pruner = build_pruner(model, images, width_scorer=width, depth_scorer=dp.AggregateDepthImportance(width))
    # Ultralytics shares one SiLU between all Conv modules; tracing gives each call its own.
    calls = [pruner.model.get_submodule(n.target)
             for n in pruner.model.graph.nodes if n.op == "call_module"]
    assert len({id(m) for m in calls}) == len(calls)
    with torch.no_grad():
        reference = model(images)[0]
        torch.testing.assert_close(yolo_detect_output(pruner.model(images), detect_head=head), reference)

    def rank():
        from torch.utils._pytree import tree_leaves
        pruner.model.zero_grad(set_to_none=True)
        outputs = tree_leaves(pruner.model(images))
        sum(t.float().sum() for t in outputs if torch.is_tensor(t) and t.requires_grad).backward()
        return finite(pruner.get_pruning_groups())

    ranked = rank()
    if family == "yolo11":
        # C3k convolutions must score with the correct split-piece widths.
        labels = {item.group.label for item in ranked}
        assert {f"model.{i}.{conv}.conv" for i in (6, 8, 22) for conv in ("m.0.cv1", "cv2")} <= labels
        arms = analyze_cat_predecessor(pruner.group_builder, pruner.name_to_module, pruner.dep_graph,
                                       "model.4.cv2.conv")
        assert sum(a.ancestor_channels * a.effective_multiplier for a in arms) == 96
    before = sum(p.numel() for p in pruner.model.parameters())
    pruner.step(groups=ranked, n=1)
    assert sum(p.numel() for p in pruner.model.parameters()) < before
    with torch.no_grad():
        decoded = yolo_detect_output(pruner.model(images), detect_head=head)
        assert decoded.shape == reference.shape and torch.isfinite(decoded).all()
    assert rank()


def test_yolo26_export_matches_native_detections_and_dual_branch_loss():
    pytest.importorskip("ultralytics")
    from ultralytics.cfg import get_cfg
    from ultralytics.nn.tasks import DetectionModel
    from Yolov.runner import build_pruner
    from Yolov.utils.model_adapters import build_pruned_detection_model, yolo_detect_output

    torch.manual_seed(0)
    detector = DetectionModel("yolo26n.yaml", nc=2, verbose=False).eval()
    detector.args = get_cfg()
    head = detector.model[-1]
    # YAML initialization copies one tower into the other. Make choosing the
    # wrong tower observable without downloading a trained checkpoint.
    with torch.no_grad():
        for level in head.one2one_cv3:
            level[-1].bias[1].add_(3)
    images = torch.rand(2, 3, 96, 96)
    pruner = build_pruner(detector, images, **_activation_taylor())
    graph = pruner.model.eval()
    with torch.no_grad():
        for batch in (images, images[:1]):
            native = detector(batch)
            flat = graph(batch)
            torch.testing.assert_close(yolo_detect_output(native, detect_head=head), native[0])
            torch.testing.assert_close(yolo_detect_output(flat, detect_head=head), native[0])
        with pytest.raises(TypeError, match="raw prediction tensors"):
            yolo_detect_output(flat[:2 + head.nl], detect_head=head)

    batch = dict(_batch(2), img=images)
    with torch.no_grad():
        expected = detector.loss(batch)
    wrapped = build_pruned_detection_model(graph, detector, images).eval()
    actual = wrapped(batch)
    torch.testing.assert_close(actual, expected)
    actual[0].sum().backward()
    # Calibration must differentiate the two towers in the live FX graph,
    # including the one-to-one tower whose input features are detached.
    for tower in (head.cv3, head.one2one_cv3):
        param_name = next(name for name, param in detector.named_parameters() if param is tower[0][-1].bias)
        grad = graph.get_parameter(param_name).grad
        assert grad is not None and grad.abs().sum() > 0


@pytest.mark.parametrize("narrowed", [False, True], ids=["intact", "narrowed-head-input"])
@pytest.mark.parametrize("family", ["yolov5", "yolov8", "yolo11"])
def test_calibration_loss_runs_the_live_detect_head(family, narrowed):
    """A prune can change a head input's width, which a copy of the checkpoint's head cannot follow."""
    pytest.importorskip("ultralytics")
    import torch_pruning as tp
    from ultralytics.cfg import get_cfg
    from ultralytics.nn.tasks import DetectionModel
    from Yolov.runner import build_pruner
    from Yolov.utils.model_adapters import _named_predictions, build_pruned_detection_model

    torch.manual_seed(0)
    detector = DetectionModel(f"{family}n.yaml", nc=2, verbose=False).eval()
    detector.args = get_cfg()
    neck, head = detector.model[-2:]
    images = torch.rand(2, 3, 96, 96)
    pruner = build_pruner(detector, images, **_activation_taylor())
    if narrowed:
        last = "cv3" if family == "yolov5" else "cv2"
        conv = pruner.name_to_module[f"model.{neck.i}.{last}.conv"]
        pruner.dep_graph.get_pruning_group(conv, tp.prune_conv_out_channels, list(range(8))).prune()
    graph = pruner.model.eval()

    batch = dict(_batch(2), img=images)
    expected = detector.loss(batch, preds=_named_predictions(graph(images), head))
    actual = build_pruned_detection_model(graph, detector, images).eval()(batch)
    torch.testing.assert_close(actual, expected)
    actual[0].sum().backward()
    trainable = {name: param for name, param in graph.named_parameters()
                 if name.startswith(f"model.{head.i}.") and param.requires_grad}
    without_grad = [name for name, param in trainable.items() if param.grad is None]
    assert trainable and not without_grad


def test_labels_are_compared_beside_the_model_except_on_an_apple_gpu():
    pytest.importorskip("ultralytics")
    from ultralytics.nn.tasks import DetectionModel
    from Yolov.utils.model_adapters import head_on, output_device

    assert [str(output_device(name)) for name in ("cpu", "cuda:1", "mps")] == ["cpu", "cuda:1", "cpu"]
    # The strides and anchors are plain attributes, which Module.to leaves where they are.
    detector = DetectionModel("yolov8n.yaml", nc=2, verbose=False).eval()
    detector(torch.rand(1, 3, 64, 64))
    head = detector.model[-1]
    moved = head_on(head, "meta")
    tensors = [moved.stride, moved.anchors, moved.strides, *moved.parameters()]
    assert {tensor.device.type for tensor in tensors} == {"meta"}
    assert head.stride.device.type == head.anchors.device.type == "cpu" and head.anchors.numel()


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs an Apple GPU")
@pytest.mark.parametrize("family", ["yolov8", "yolo26"])
def test_an_apple_gpu_runs_the_network_and_the_cpu_the_rest(family):
    """The loss and the detections are those of the CPU run, and the same at every call."""
    pytest.importorskip("ultralytics")
    from ultralytics.cfg import get_cfg
    from ultralytics.nn.tasks import DetectionModel
    from Yolov.runner import build_pruner
    from Yolov.utils.dataset_utils import YoloValSetup
    from Yolov.utils.metric_utils import run_graph_module_val
    from Yolov.utils.model_adapters import build_pruned_detection_model

    results = {}
    for device in ("cpu", "mps"):
        torch.manual_seed(0)
        detector = DetectionModel(f"{family}n.yaml", nc=2, verbose=False).to(device).eval()
        detector.args = get_cfg()
        images = torch.rand(2, 3, 96, 96, generator=torch.Generator().manual_seed(0)).to(device)
        graph = build_pruner(detector, images, **_activation_taylor()).model.eval()
        wrapped = build_pruned_detection_model(graph, detector, images).eval()
        losses = [wrapped(dict(_batch(2), img=images))[0] for _ in range(3)]
        assert all(loss.device.type == "cpu" and torch.equal(loss, losses[0]) for loss in losses)
        losses[0].sum().backward()
        head = detector.model[-1]
        assert {p.grad.device.type for name, p in graph.named_parameters()
                if name.startswith(f"model.{head.i}.") and p.grad is not None} == {device}

        seen = []
        validator = SimpleNamespace(
            init_metrics=lambda model: None, postprocess=lambda preds: preds, get_stats=dict,
            preprocess=lambda batch: batch, update_metrics=lambda preds, batch: seen.append(preds))
        setup = YoloValSetup(yolo=SimpleNamespace(model=detector), validator=validator,
                             loader=[{"img": images.cpu()}], device=device)
        for _ in range(2):
            run_graph_module_val(graph, head, setup)
        assert seen[0].device.type == "cpu" and torch.equal(*seen)
        results[device] = losses[0].detach(), seen[0]
    for on_cpu, on_gpu in zip(*results.values()):
        torch.testing.assert_close(on_gpu, on_cpu, rtol=1e-3, atol=1e-2)


def test_a_pruned_detector_accepts_other_batches_but_no_other_image_size():
    pytest.importorskip("ultralytics")
    from ultralytics.nn.tasks import DetectionModel
    from Yolov.runner import build_pruner
    from Yolov.utils.dataset_utils import example_inputs_from_batch, preprocess_yolo_batch

    # Use the bundled model configuration; no pretrained weights or dataset.
    torch.manual_seed(0)
    images = example_inputs_from_batch(preprocess_yolo_batch(_batch(1), "cpu"), 1)
    width = weight_magnitude()
    pruner = build_pruner(DetectionModel("yolov8n.yaml", nc=1, verbose=False), images, width_scorer=width,
                          depth_scorer=dp.AggregateDepthImportance(width))
    assert pruner.example_inputs.shape == (2, 3, 64, 64)
    for _ in range(2):
        pruner.step(groups=[finite(pruner.get_pruning_groups())[0]])
    with torch.no_grad():
        for size in (1, 3, 4):
            assert pruner.model(torch.randn(size, 3, 64, 64))[0].shape[0] == size
        # Keep genuine export constraints; only the batch dimension is dynamic.
        with pytest.raises(RuntimeError, match="shape constraints; retrace"):
            pruner.model(torch.randn(1, 3, 96, 96))
