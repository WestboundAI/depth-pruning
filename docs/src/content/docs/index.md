---
title: Depth Pruning
head:
  - tag: title
    content: Depth Pruning
---

Make a PyTorch model smaller by removing whole layers, blocks and residual branches. One API covers vision, language and speech models.

**[Quick start](get-started/quick-start.md)** · [Your own model](prune-your-model/your-own-model.md) · [Benchmarks](benchmarks/index.md) · [API reference](reference/depth-pruner.md)

[![A video in four parts. Six kinds of architectures each lose a group of layers. YOLO26n loses three of its 60 groups, those with the lowest scores, and 12% of its parameters. Six importance scores show what they measure. On 15 models, before any fine-tuning, trial removal per parameter keeps the most quality.](../../../../assets/video/depth-pruning.webp)](../../../../assets/video/depth-pruning.mp4)

You give it a model and an example input. It finds the groups of layers that can go, gives each one a score, removes the weakest and reconnects the rest. [How it works](get-started/how-it-works.md) shows each step.

## Why Depth Pruning

- **Structural pruning.** Remove layers and reconnect the remaining operations.
- **One ranking.** Compare addition groups (whole residual branches), transform groups (single layers) and custom groups (modules you declare).
- **Your choice of score.** Use weights, activations or your own metric on a trial model.
- **Review before pruning.** Inspect scores and check `group.unsupported_reason` for candidates ranked at `inf`.
- **Rollback.** If a removal fails, the pruner undoes that edit. Earlier successful removals stay in place.

## Models

| Task | Families |
|---|---|
| [Classification](../../../../examples/cnns/README.md) | VGG, ResNet, MobileNet V2 and V3, EfficientNet, Inception V3, DenseNet, ShuffleNet V2, ConvNeXt |
| [Detection](../../../../examples/Yolov/README.md) | YOLOv5u, YOLOv8, YOLO11, YOLO26 |
| [Language](../../../../examples/llms/README.md) | Qwen2.5, Qwen3, Qwen3.5, Llama 3.2 |
| [Speech](../../../../examples/speech_models/README.md) | Whisper, Wav2Vec2, SpeechT5, Qwen2.5-Omni Thinker |

Each guide has one short example and says which checkpoints were run. For anything else, see [Your own model](prune-your-model/your-own-model.md).
