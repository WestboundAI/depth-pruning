---
title: Installation
---

Install the library, and the extras for the examples that you want to run.

## Requirements

- Python 3.10 or newer
- PyTorch 2.10 or newer
- Git, for the examples only

## With the examples

```bash
git clone --branch v0.7.0 https://github.com/WestboundAI/depth-pruning.git
cd depth-pruning
python -m pip install -e ".[vision]"
```

Use `vision` for classifiers or `yolo` for detectors. To install both, use `python -m pip install -e ".[vision,yolo]"`.

| Extra | For | Adds |
|---|---|---|
| None, `-e .` | The library alone | PyTorch, Torch-Pruning 1.5.2, NumPy, SymPy |
| `vision` | Classifiers | torchvision, Hugging Face Hub, PyArrow |
| `yolo` | YOLO detectors | Ultralytics 8.4.21 and its dependencies, including torchvision |
| `llm` | Language models | PyTorch 2.10.0, Transformers 5.4.0, Datasets, Accelerate, Safetensors, tqdm, Requests |
| `speech` | Speech models | Transformers 5.4.0, Accelerate, Safetensors, SentencePiece, SoundFile |
| `dev` | The tests | pytest, pytest-cov |

Only `yolo` installs Ultralytics. Review its [license](https://www.ultralytics.com/license) before using the detector examples.

## The library alone

```bash
python -m pip install depth-pruning
```

## Check it

```bash
python -c "import depth_pruning; print(depth_pruning.__version__)"
```

Then go on with the [Quick start](quick-start.md).

## Tested versions

Every change is tested with these versions on Linux, on the CPU:

| Package | Version |
|---|---|
| Python | 3.10, 3.11 and 3.13 |
| PyTorch | 2.10.0 and 2.16.0 |
| torchvision | 0.25.0 and 0.29.1 |
| Transformers | 5.4.0 and 5.27.1 |
| Ultralytics | 8.4.21 |
| Torch-Pruning | 1.5.2 |

- **Torch-Pruning stays at 1.5.2.** Versions 1.5.3 to 1.6.1 never finish on the attention heads of models such as Qwen3.
- **On a Mac with an Apple GPU,** Transformers 5.18 or later and PyTorch 2.13 or later need one setting before attention heads can be removed: load the model with `attn_implementation="eager"`. Addition groups go without it.
