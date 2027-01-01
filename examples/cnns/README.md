# CNN depth pruning

Remove residual blocks and single layers from a torchvision classifier, as [addition and transform groups](../../docs/src/content/docs/get-started/how-it-works.md#kinds-of-groups). Choose the trial with the highest top-1 accuracy on calibration images. The results below are measured before fine-tuning. [Fine-tune the smaller model](../../docs/src/content/docs/guides/fine-tune-and-save.md) after pruning.

[Quick start](#quick-start) · [Benchmark results](#benchmark-results) · [Settings](#settings) · [Models](#models) · [Files](#files) · [Terms](#terms)

## Quick start

From the repository root:

```bash
python -m pip install -e ".[vision]"
```

```bash
python examples/cnns/main.py
```

```text
untouched: 25.56 M parameters, top-1 0.8209
1. addition[layer3.3.conv3]: 24.44 M parameters, top-1 0.7892
2. addition[layer3.2.conv3]: 23.32 M parameters, top-1 0.7375
3. addition[layer4.2.conv3]: 18.86 M parameters, top-1 0.6905
```

This is ResNet-50 on 5,000 images of the ImageNet validation set, on a GPU. The first run downloads 662 MB of images and 103 MB of weights.

[`main.py`](main.py) repeats three steps:

1. **Measure the channels.** One backward pass over the calibration images fills the width scorer.
2. **Try candidates.** Temporarily remove each candidate group, measure top-1 accuracy on calibration images, then restore the group. Later rankings use a [shortlist](../../docs/src/content/docs/reference/scorers.md#trial-removal).
3. **Remove the best candidate** and report model size and top-1 accuracy on other images.

| What it chooses | By | In the library |
|---|---|---|
| The group that goes | The top-1 that is left without it | [`TrialRemovalImportance(metric, cost=None)`](../../docs/src/content/docs/reference/scorers.md#trial-removal) |
| The channels that go with it | Activation Taylor, aligned | [`WidthActivationImportance()`](../../docs/src/content/docs/reference/scorers.md#activation-taylor) |

`main()` returns the pruned network, a `torch.fx.GraphModule` that you can fine-tune. It is not saved.

## Benchmark results

Is there a better way to choose? These ablations prune the same kind of classifiers with other scores and measure every smaller model.

**[Results: which group goes](../../docs/src/content/docs/benchmarks/cnns.md)**, with eight scores on four classifiers. To run it yourself:

```bash
bash examples/cnns/run_importance.sh
```

**[Results: which channels go with it](../../docs/src/content/docs/benchmarks/channels.md)**, with five width scorers on three MobileNets. To run it yourself:

```bash
bash examples/cnns/run_channels.sh
```

- **Downloads** on first use include the same 662 MB of images and 149 MB of weights.
- **A part of it:** variables choose the models and the scores. Finished runs are skipped, so a script can be stopped and started again. [All settings](../../docs/src/content/docs/benchmarks/run.md#a-part-of-it)

```bash
MODELS=resnet50 SCORES="trial-per-parameter activation-taylor" bash examples/cnns/run_importance.sh
```

- **`main.py` or the first row of the results?** The first row divides the same trials by the parameters that go, so it prefers large blocks. On ResNet-50 its first two removals leave 16.6 M parameters with a top-1 of 0.703, fewer parameters and more accuracy than the three above. `main.py` leaves the division out to stay simple. `SCORES=trial` runs its score, which has no row in the results yet.

## Settings

| Option | Default | Meaning |
|---|---|---|
| `--model` | `resnet50` | A torchvision classifier, with its default ImageNet weights |
| `--steps` | 3 | Removals, one after the other |
| `--device` | `auto` | `cuda`, else `mps`, else `cpu` |
| `--calib-size` | 512 | Images that the scores read |
| `--eval-size` | 4488 | Other images, for the reported top-1 |
| `--images` | The public images | Your own ImageNet folder: one folder per synset, such as `n01440764/`, directly or in `train/`, `val/` and `test/`, which are pooled |

[`compare_importance.py`](compare_importance.py), which the scripts call, takes the last four too. `--help` lists its scores.

## Models

| Classifiers | Checked with |
|---|---|
| ResNet-50, MobileNetV2, MobileNetV3 small and large | [Top-1 accuracy with pretrained weights](../../docs/src/content/docs/benchmarks/cnns.md) |
| VGG-16, DenseNet-121, Inception v3, EfficientNet-B0, ConvNeXt-Tiny, ShuffleNet V2 | Ranked and pruned offline with random weights |

- **What stays:** the first convolution, and the last linear layer, which fixes the classes. A ResNet also keeps its projection shortcuts, and a VGG all its linear layers.
- **Images** are prepared as the checkpoint's own torchvision preset asks.
- **The public images** are the `test` split of [`timm/mini-imagenet`](https://huggingface.co/datasets/timm/mini-imagenet): 50 for each of 100 classes, at their original size, with their labels among all 1,000 classes.

## Files

| File | What it holds |
|---|---|
| [`main.py`](main.py) | Trial removal ranked by top-1 accuracy alone |
| [`compare_importance.py`](compare_importance.py), `run_*.sh` | The ablations. Their loop, scores and tables are in [`common/`](../common) |
| [`runner.py`](runner.py) | A classifier with its images: the pruner, the gradient passes and top-1 |
| [`images.py`](images.py) | The images, their preparation and top-1 |

The tests use random weights and drawn images, and download nothing:

```bash
python -m pytest -q tests/test_cnn_runner.py tests/test_cnn_images.py tests/test_example_tasks.py
```

## Terms

ImageNet images are for non-commercial research and education ([terms](https://www.image-net.org/download.php)). None of them is in this repository.
