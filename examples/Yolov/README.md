# YOLO depth pruning

Remove residual branches and single layers from an Ultralytics detector, as [addition and transform groups](../../docs/src/content/docs/get-started/how-it-works.md#kinds-of-groups). Choose the trial with the highest mAP50–95 on calibration images. The results below are measured before fine-tuning. [Fine-tune the smaller model](../../docs/src/content/docs/guides/fine-tune-and-save.md) after pruning.

[Quick start](#quick-start) · [Benchmark results](#benchmark-results) · [Settings](#settings) · [Models](#models) · [Files](#files) · [Terms](#terms)

## Quick start

From the repository root:

```bash
python -m pip install -e ".[yolo]"
```

```bash
python examples/Yolov/main.py
```

```text
untouched: 3.16 M parameters, mAP50–95 0.3901
1. model.15.cv1.branches.0.conv: 3.15 M parameters, mAP50–95 0.3489
2. model.8.cv1.branches.0.conv: 3.08 M parameters, mAP50–95 0.3025
3. model.12.cv1.branches.0.conv: 3.05 M parameters, mAP50–95 0.2073
```

This is YOLOv8n on COCO val2017, on a GPU. The first run downloads 865 MB of COCO and 7 MB of weights. For a quick check on 128 images, add `--data coco128.yaml --calib-size 32`.

[`main.py`](main.py) repeats three steps:

1. **Measure the channels.** One backward pass over the calibration images fills the width scorer.
2. **Try candidates.** Temporarily remove each candidate group, measure mAP50–95 on calibration images, then restore the group. Later rankings use a [shortlist](../../docs/src/content/docs/reference/scorers.md#trial-removal).
3. **Remove the best candidate** and report model size and mAP50–95 on other images.

| What it chooses | By | In the library |
|---|---|---|
| The group that goes | The mAP that is left without it | [`TrialRemovalImportance(metric, cost=None)`](../../docs/src/content/docs/reference/scorers.md#trial-removal) |
| The channels that go with it | Activation Taylor, aligned | [`WidthActivationImportance()`](../../docs/src/content/docs/reference/scorers.md#activation-taylor) |

`main()` returns the pruned network, a `torch.fx.GraphModule` that you can fine-tune. It is not saved. For Ultralytics' loss, wrap it with [`build_pruned_detection_model`](utils/model_adapters.py).

## Benchmark results

Is there a better way to choose? These ablations prune the same detectors with other scores and measure every smaller model.

**[Results: which group goes](../../docs/src/content/docs/benchmarks/yolo.md)**, with eight scores on six detectors. To run it yourself:

```bash
bash examples/Yolov/run_importance.sh
```

**[Results: which channels go with it](../../docs/src/content/docs/benchmarks/channels.md)**, with five width scorers on four detectors. To run it yourself:

```bash
bash examples/Yolov/run_channels.sh
```

- **Downloads** on first use: the same 865 MB of COCO, and 128 MB of weights.
- **A part of it:** variables choose the models and the scores. Finished runs are skipped, so a script can be stopped and started again. [All settings](../../docs/src/content/docs/benchmarks/run.md#a-part-of-it)

```bash
MODELS=yolov8n SCORES="trial-per-parameter activation-taylor" bash examples/Yolov/run_importance.sh
```

- **`main.py` or the first row of the results?** The first row divides the same trials by the parameters that go, so it prefers large layers. On YOLOv8n its first three removals leave 2.73 M parameters with an mAP of 0.200, against 3.05 M and 0.207 above. At equal size it keeps up to 4 mAP more on the small detectors and about the same on the large ones. `main.py` leaves the division out to stay simple. `SCORES=trial` runs its score, which has no row in the results yet.

## Settings

| Option | Default | Meaning |
|---|---|---|
| `--model` | `yolov8n` | An Ultralytics detector by name, or your own `.pt` file |
| `--steps` | 3 | Removals, one after the other |
| `--device` | `auto` | `cuda`, else `mps`, else `cpu` |
| `--calib-size` | 128 | Images that the scores read |
| `--eval-size` | 500 | Other images, for the reported mAP |
| `--data` | COCO val2017 | An Ultralytics data file, of which the validation split is read |

[`compare_importance.py`](compare_importance.py), which the scripts call, takes the last four too. `--help` lists its scores.

## Models

| Family | Runs on record |
|---|---|
| YOLOv5u | YOLOv5nu. The original v7.0 checkpoints need another loader |
| YOLOv8 | YOLOv8n |
| YOLO11 | YOLO11n, YOLO11l |
| YOLO26 | YOLO26n, YOLO26l |

- **The detection head stays.** Its loss and its mAP are taken on the pruned network's own predictions, on YOLO26 with the head's own top-k choice.
- **Splits.** Where a block splits one layer's output over several branches, each branch gets its own layer with its share of the weights, so that one branch can go alone. The predictions are compared with the native model's before anything is pruned. In a block of your own, `self.proj = SplitProjection(self.proj)` does this.
- **Attention** in YOLO11 and YOLO26 goes as one addition group, with its positional sum. Build the pruner with [`build_pruner`](runner.py), as `main.py` does. A plain `DepthPruner` ranks the attention's `qkv` layer on its own, and [never finishes](../../docs/src/content/docs/reference/troubleshooting.md#ranking-never-ends-and-memory-grows).
- **On an Apple GPU** only the network runs there. The loss, the decoder and the metric stay on the CPU, because Ultralytics' loss is not always repeatable on that GPU.

## Files

| File | What it holds |
|---|---|
| [`main.py`](main.py) | Trial removal ranked by mAP50–95 alone |
| [`compare_importance.py`](compare_importance.py), `run_*.sh` | The ablations. Their loop, scores and tables are in [`common/`](../common) |
| [`runner.py`](runner.py) | A detector with its data: the pruner, the backward pass and mAP |
| [`utils/channel_splits.py`](utils/channel_splits.py) | One layer per branch, and the rule for attention |
| [`utils/dataset_utils.py`](utils/dataset_utils.py) | Calibration and validation images, with the download |
| [`utils/model_adapters.py`](utils/model_adapters.py) | Ultralytics' loss and decoder on the pruned graph |
| [`utils/metric_utils.py`](utils/metric_utils.py), [`utils/_utils.py`](utils/_utils.py) | mAP, and the gradient passes |

The tests use small random models and drawn images, and download nothing:

```bash
python -m pytest -q tests/test_yolo_examples.py tests/test_yolo_calibration_data.py \
  tests/test_yolo_trace_shapes.py tests/test_yolo_channel_splits.py tests/test_example_tasks.py
```

## Terms

- **Ultralytics** has [its own license](https://www.ultralytics.com/license), AGPL-3.0 or enterprise. Review it before you distribute or host both together.
- **COCO** keeps the [terms of its publisher](https://cocodataset.org/#termsofuse).
