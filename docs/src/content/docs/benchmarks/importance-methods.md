---
title: Pruning results without fine-tuning
---

Which score picks the groups that a model can spare? We compare nine scores across 15 pretrained models, removing one [group](../get-started/how-it-works.md#kinds-of-groups) at a time. We measure quality before fine-tuning.

## At a glance

The quality that is left, in % of the untouched model, averaged over [all sizes of a run](#how-to-read-the-numbers). The number of models is in brackets. An empty cell is a score that is not run there.

<!-- at a glance -->

| Score that picks the next removal | CNNs (4) | YOLO (6) | Language models (3) | Speech (2) |
| --- | ---: | ---: | ---: | ---: |
| Trial removal, per parameter | **79%** | **77%** | **80%** | **98%** |
| Trial removal, per MAC | 66% | 69% |  |  |
| Activation Taylor | 69% | 67% | 47% | 54% |
| Activation Taylor, per parameter | 24% | 65% | 72% | 77% |
| Angular distance |  |  | 47% |  |
| Weight Taylor | 7% | 27% | 38% | 21% |
| Weight magnitude | 1% | 5% | 27% | 7% |
| Last layer first | 24% | 58% | 30% | 50% |
| Random | 14% | 18% | 38% | 11% |

<!-- end -->

- **Trial removal per parameter** keeps the most quality on average for every model type. It ranks first or ties for first on 13 of the 15 models at the precision shown in the tables. Average runtime was 3 to 12 times that of activation Taylor.
- **Activation Taylor** is the best quick score. For language and speech models, divide it by the parameters. On small CNNs, that division breaks the model.
- **Weight scores** do not help. Weight magnitude is worse than random orders everywhere. Weight Taylor is worse on CNNs, level on language models and about 10 points better on the other two.
- **Last layer first,** a common shortcut, ties with the best on ResNet-50. But its first removal breaks the small CNNs and takes 25 to 50% of the mAP from every detector.
- **Most of these models have little to spare.** For 10 of the 15 models, no score cuts at least 5% of the parameters while retaining 90% of the original quality.

## By model type

| Results | Models | What stands out |
|---|---|---|
| [CNNs](cnns.md) | ResNet-50, MobileNetV2, MobileNetV3 small and large | The first removal costs less accuracy on ResNet-50 than on any of the three MobileNets |
| [YOLO](yolo.md) | YOLOv5nu, YOLOv8n, YOLO11n, YOLO26n, YOLO11l, YOLO26l | The large detectors have more to spare than the small ones |
| [Language models](language-models.md) | Qwen3-0.6B, Qwen2.5-0.5B, Llama-3.2-1B | It pays to divide a score by the parameters |
| [Speech](speech.md) | Wav2Vec2 Base, Whisper Small | Both have much to spare, if the right groups go |

A removal can also narrow a layer. [Which channels go](channels.md) compares five ways to choose them.

## The nine scores

[Choose a score](../guides/choose-a-score.md) explains the methods and when to use which.

| Score | Ranks the groups by | Name in the commands |
|---|---|---|
| Trial removal, per parameter | The quality lost without the group, for each parameter that goes | `trial-per-parameter` |
| Trial removal, per MAC | The same, for each operation (MAC) that goes | `trial-per-mac` |
| Activation Taylor | The change of the loss, estimated from activations and their gradients | `activation-taylor` |
| Activation Taylor, per parameter | The same, for each parameter that goes | `activation-taylor-per-parameter` |
| Angular distance | How far the group turns its input | `angular` |
| Weight Taylor | The change of the loss, estimated from weights and their gradients | `weight-taylor` |
| Weight magnitude | The size of the weights | `weight-magnitude` |
| Last layer first | The place in the network, from the end | `last-layer` |
| Random | Nothing. The results are the mean of three random orders | `random-1`, `-2`, `-3` |

- **Measured again before every removal,** because each removal changes what the other groups are worth.
- **Calibration data only.** All scores read it, trials included. The results come from other data.
- **Trials** cover every group in the first round and [a short list](../reference/scorers.md#trial-removal) after it.
- **Channels.** Where a removal must also drop channels, the two weight scores choose them by their own score. All others use the library's [aligned choice](channels.md).

<details>
<summary>How long one removal takes with each score</summary>

As a multiple of the time for activation Taylor: measure what the score reads, rank every group and remove one. These are averages over the models of a type, without Llama-3.2-1B, one of whose runs used the CPU. Last layer first and random orders take time where the aligned choice must be measured.

<!-- time of one removal -->

| Score | CNNs | YOLO, small | YOLO, large | Language models | Speech |
| --- | ---: | ---: | ---: | ---: | ---: |
| Trial removal, per parameter | 2.7× | 4.6× | 5.0× | 7.8× | 11.9× |
| Trial removal, per MAC | 2.7× | 4.6× | 5.5× |  |  |
| Activation Taylor | 1.0× | 1.0× | 1.0× | 1.0× | 1.0× |
| Activation Taylor, per parameter | 1.3× | 1.6× | 1.7× | 4.0× | 1.7× |
| Angular distance |  |  |  | 0.4× |  |
| Weight Taylor | 0.7× | 0.4× | 0.5× | 1.1× | 1.6× |
| Weight magnitude | <0.1× | <0.1× | <0.1× | <0.1× | <0.1× |
| Last layer first | 0.5× | 0.6× | 0.6× | <0.1× | <0.1× |
| Random | 0.4× | 0.6× | 0.5× | <0.1× | <0.1× |

<!-- end -->

</details>

## How to read the numbers

- **A run** prunes one model with one score. Each step ranks the groups, removes the lowest one and measures the smaller model.
- **It ends** after at least 8 removals (12 for language models), when a fixed share of the parameters is gone: 20% for CNNs and speech, 10% for small detectors and language models, 5% for large detectors.
- **The main number** is the average quality over 200 sizes, evenly spread down to that share. At each size counts the first model of the run that is at least that small. So a few large removals compare fairly with many small ones.
- **Quality** is top-1 accuracy, mAP50–95, 1/perplexity (exp(−loss)) or word accuracy (1 − word error rate).
- **A broken model** ends its run: below 2% of the quality, the last value counts for all sizes that are left. Language models have no such stop.
- **Removed at 90% quality,** in the tables of the models, is what trial removal takes out before a tenth of the quality is lost: per parameter for the parameters, per MAC for the MACs.

## Limits

- **Model selection.** We excluded one classifier and one small speech recognizer after reviewing their results. Even trial removal kept only about a tenth of their quality on average, so the averages of CNNs and speech would be lower with them.
- **One run per score,** except for the random orders. Differences of a point or two can change with other calibration data.
- **The short list of trial removal.** A group that breaks the model in the first round may not be tried again, even when a later removal makes it cheap.
- **One setup:** Python 3.11, PyTorch 2.10.0, torchvision 0.25.0, Transformers 5.4.0, Ultralytics 8.4.21 and Torch-Pruning 1.5.2, on one GPU, except weight Taylor on Llama-3.2-1B, which ran on the CPU. Another device gives slightly different numbers and can pick another group when two scores are close.
