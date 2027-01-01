---
title: Benchmarks
---

These benchmarks cover 15 pretrained models. We measured quality after each group removal, before fine-tuning.

[![Bars for CNNs, YOLO, language models and speech: the quality that each of the nine scores keeps on average while the models shrink. Trial removal per parameter keeps the most in all four.](../../../../public/benchmarks/figures/overview.svg)](importance-methods.md)

## How to read it

- **No fine-tuning.** No model was fine-tuned after pruning. Every number is the quality right after the removals.
- **Each bar** is one way to choose what goes next. A longer bar means that more quality is left.
- **100%** is the untouched model. The bars average the quality over all sizes down to 20% fewer parameters. For small detectors and language models the range ends at 10%, for large detectors at 5%.
- **Quality** is top-1 accuracy, mAP, 1/perplexity or word accuracy.

## What we learned

- **The score decides.** At the same size, the best score keeps many times the quality of the worst.
- **Trial removal per parameter** retained the most quality on average in each category at comparable model sizes. Average runtime was 3 to 12 times that of activation Taylor, depending on the category.
- **Activation Taylor** is the best quick score. For language and speech models, divide it by the parameters.
- **Weight scores** are hardly better than a random order, or worse. Weight Taylor is the default of `DepthPruner`, so [choose another score](../guides/choose-a-score.md).
- **Last layer first,** a common shortcut, ties with the best on ResNet-50 but breaks the small CNNs with its first removal.
- **Addition groups** hurt less to remove than the transform and custom groups inside them, in 207 of 221 comparisons.

## What was not measured

- **Fine-tuning.** [Fine-tune the smaller model](../guides/fine-tune-and-save.md) after pruning. These runs do not measure how much quality returns.
- **Speed.** Fewer parameters do not say how much faster a model runs. Measure that on your own hardware.

## All results

| Page | What it answers |
|---|---|
| [Importance methods](importance-methods.md) | Which score picks the groups that a model can spare? By model type: [CNNs](cnns.md), [YOLO](yolo.md), [language models](language-models.md), [speech](speech.md) |
| [Which channels go](channels.md) | When a removal narrows a layer, which channels should it drop? |
| [Addition vs transform groups](whole-branches-vs-parts.md) | Should a residual branch go whole, as one addition group, or only a transform or custom group inside it? |

[Run them yourself](run.md)
