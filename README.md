![Depth-Pruning: Fewer Layers. Lighter Models.](assets/logo-crystal-stardust/depth-pruning-crystal-poster.png)

<p align="center">
  <a href="https://github.com/WestboundAI/depth-pruning/actions/workflows/tests.yml"><img src="https://github.com/WestboundAI/depth-pruning/actions/workflows/tests.yml/badge.svg" alt="Tests"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-blue" alt="Apache License 2.0"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/python-3.10%2B-blue" alt="Python 3.10+"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/PyTorch-2.10%2B-ee4c2c" alt="PyTorch 2.10+"></a>
</p>

**Depth Pruning** is a unified toolkit that automatically identifies and removes the least important layers, blocks, and residual branches in vision, language, and speech models.

**[Documentation](https://depth-pruning.westboundai.org/)** · [Quick start](https://depth-pruning.westboundai.org/get-started/quick-start/) · [Prune your model](#what-you-can-prune) · [Benchmarks](https://depth-pruning.westboundai.org/benchmarks/) · [Reference](https://depth-pruning.westboundai.org/reference/depth-pruner/)

## What it does

Given a model and an example input, `DepthPruner` finds groups of layers it can remove together. Each call to `pruner.step()` ranks the groups, removes the lowest-scoring one and reconnects the remaining layers. [How it works](https://depth-pruning.westboundai.org/get-started/how-it-works/)

[![A video in four parts. Six kinds of architectures each lose a group of layers. YOLO26n loses three of its 60 groups, those with the lowest scores, and 12% of its parameters. Six importance scores show what they measure. On 15 models, before any fine-tuning, trial removal per parameter keeps the most quality.](assets/video/depth-pruning.gif)](https://depth-pruning.westboundai.org/)

## Get started

```bash
python -m pip install depth-pruning
```

<details>
<summary><strong>Run a CPU example</strong> · 3 residual blocks → 2 · 3,394 → 2,322 parameters</summary>

The default Taylor scorers need gradients. This example uses a synthetic loss and keeps the input and output layers fixed.

```python
import torch
from torch import nn

import depth_pruning as dp
from depth_pruning.utils.metrics import get_param_count


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 16))

    def forward(self, x):
        return x + self.body(x)


torch.manual_seed(0)
model = nn.Sequential(nn.Linear(8, 16), Block(), Block(), Block(), nn.Linear(16, 2))
x = torch.randn(4, 8)

pruner = dp.DepthPruner(model, x, excluded={model[0], model[-1]})
before = get_param_count(pruner.model)
pruner.model(x).square().mean().backward()
pruner.step()
print(f"{before:,} -> {get_param_count(pruner.model):,} parameters")
```

```text
3,394 -> 2,322 parameters
```

Use `pruner.model` for the next step. On a trained model, use your task loss or [choose another scorer](https://depth-pruning.westboundai.org/guides/choose-a-score/).

</details>

Follow the [quick start](https://depth-pruning.westboundai.org/get-started/quick-start/) to inspect the ranking, fine-tune the smaller model and save it.

## Why Depth Pruning

- **Structural pruning.** Remove layers and reconnect the remaining operations.
- **One ranking.** Compare addition groups (whole residual branches), transform groups (single layers) and custom groups (modules you declare).
- **Your choice of score.** Use weights, activations or your own metric on a trial model.
- **Review before pruning.** Inspect scores and check `group.unsupported_reason` for candidates ranked at `inf`.
- **Rollback.** If a removal fails, the pruner undoes that edit. Earlier successful removals stay in place.

## What you can prune

| Task | Models |
|---|---|
| [Classification](https://depth-pruning.westboundai.org/prune-your-model/classifiers/) | VGG, ResNet, MobileNet V2 and V3, EfficientNet, Inception V3, DenseNet, ShuffleNet V2, ConvNeXt |
| [Detection](https://depth-pruning.westboundai.org/prune-your-model/detectors/) | YOLOv5u, YOLOv8, YOLO11, YOLO26 |
| [Language](https://depth-pruning.westboundai.org/prune-your-model/language-models/) | Qwen2.5, Qwen3, Qwen3.5, Llama 3.2 |
| [Speech](https://depth-pruning.westboundai.org/prune-your-model/speech-models/) | Whisper, Wav2Vec2, SpeechT5, Qwen2.5-Omni Thinker |

Each guide has one short example and says which checkpoints were run. For anything else, see [Your own model](https://depth-pruning.westboundai.org/prune-your-model/your-own-model/).

## Results

**[Explore the benchmarks](https://depth-pruning.westboundai.org/benchmarks/)** across 15 pretrained models and 9 importance scores.

We evaluated each model **immediately after pruning, before fine-tuning**, to isolate the effect of each removal.

- **How should you rank candidates?** Averaged across the sizes tested, trial removal per parameter ranked first or tied for first on [13 of the 15 models](https://depth-pruning.westboundai.org/benchmarks/importance-methods/#at-a-glance). Average runtime was 3 to 12 times that of activation Taylor, depending on the category.
- **What should you remove?** In [207 of 221 comparisons](https://depth-pruning.westboundai.org/benchmarks/whole-branches-vs-parts/#1-one-removal-at-a-time) across two Qwen models and ResNet-18, models performed better after losing a whole [addition group](https://depth-pruning.westboundai.org/get-started/how-it-works/#kinds-of-groups) than after losing just a transform or custom group inside it.

[Reproduce the benchmarks](https://depth-pruning.westboundai.org/benchmarks/run/)

## Roadmap

You can already [fine-tune and save](https://depth-pruning.westboundai.org/guides/fine-tune-and-save/) pruned models with PyTorch. Here’s what we plan to add next.

1. **Fine-tuning** — Training scripts for classifiers and detectors, with benchmark results after fine-tuning.
2. **Hugging Face integration** — Save and reload pruned language models as Hugging Face checkpoints. On selected architectures, fine-tune with `Trainer`, call `generate()` and serve with vLLM.
3. **Deployment** — Export guides for ONNX Runtime, TensorRT and OpenVINO.
4. **Quantization** — INT8 quantization for pruned classifiers and detectors.
5. **Mobile inference** — On-device deployment with ExecuTorch.

## FAQ

**Do I need to fine-tune?** Yes. Pruning costs accuracy, so train the smaller model for a while afterwards. How much comes back depends on the model and on how much you removed. [Fine-tune and save](https://depth-pruning.westboundai.org/guides/fine-tune-and-save/)

**Which score should I use?** Trial removal if you can measure your metric once for each group, else activation Taylor. [Choose a score](https://depth-pruning.westboundai.org/guides/choose-a-score/)

**Does it work with my model?** [List the candidate groups](https://depth-pruning.westboundai.org/prune-your-model/your-own-model/#3-look-at-the-groups) before choosing a score. A model can be traceable yet have nothing to prune, as with a single LSTM and an excluded output layer.

**How much can I remove?** Set a quality target and measure after each step. To keep the last acceptable model, save a copy with `copy.deepcopy(pruner.model)` before each removal. In our [ResNet-50 test](https://depth-pruning.westboundai.org/benchmarks/cnns/), the first removal cut 17% of the parameters. Top-1 accuracy went from 82.1% to 77.8% before fine-tuning. Smaller classifiers were more sensitive.

**May I use it commercially?** Yes. Apache 2.0 permits commercial use, including in proprietary products. Third-party dependencies and model weights remain subject to their own licenses. [License](#license)

## License

Depth Pruning is released under the [Apache License 2.0](LICENSE).

See [NOTICE](NOTICE) for attribution and [THIRD_PARTY.md](THIRD_PARTY.md) for third-party licenses.

## Citation

If you use Depth Pruning in your work, please cite it:

```bibtex
@misc{depth-pruning,
  author       = {{Westbound AI}},
  title        = {{A Generic Depth Pruning Toolkit for Neural Networks}},
  howpublished = {\url{https://github.com/WestboundAI/depth-pruning}},
  year         = {2027}
}
```

## Contributing

Reports, models and importance methods are welcome. [CONTRIBUTING.md](CONTRIBUTING.md) says how to open issues and pull requests, on which terms, and how to run the tests.

## Contact

Write to contact@westboundai.org. Bugs and model requests are better as an [issue](https://github.com/WestboundAI/depth-pruning/issues), where others find the answer too.
