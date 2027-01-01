---
title: CNN results
---

We compare four torchvision classifiers on ImageNet before fine-tuning. [How to read the numbers](importance-methods.md#how-to-read-the-numbers)

## What stands out

- **Trial removal per parameter** leads activation Taylor by 3 to 15 percentage points of top-1 accuracy on the three MobileNets. On ResNet-50, both tie with activation Taylor per parameter and last layer first.
- **ResNet-50 tolerates the first removal better.** Trial removal per parameter cuts 17% of its parameters at a cost of 4 percentage points of top-1 accuracy. The three MobileNets lose 7 to 18 points.
- **Activation Taylor per parameter and last layer first** both remove the widest layer before the MobileNet classifier. This cuts 28% to 41% of the parameters in one step and leaves top-1 accuracy at 0.3% or less.
- **The weight scores are no better than random orders** on average.

## Quality at each size

![Top-1 accuracy retained by each score on ResNet-50 and three MobileNets as up to 20% of the parameters are removed.](../../../../public/benchmarks/figures/cnns.svg)

**Top-1 accuracy in %**, averaged over the sizes down to 20% fewer parameters:

<!-- cnns: average over the sizes -->

| Score | ResNet-50 | MobileNetV2 | MobileNetV3 small | MobileNetV3 large |
| --- | ---: | ---: | ---: | ---: |
| *Untouched model* | *82.1* | *74.4* | *69.2* | *76.8* |
| Trial removal, per parameter | **76.8** | **60.8** | **39.6** | **63.6** |
| Trial removal, per MAC | 72.2 | 43.0 | 36.6 | 50.8 |
| Activation Taylor | **76.8** | 50.2 | 36.5 | 48.3 |
| Activation Taylor, per parameter | **76.8** | 0.2 | 0.1 | 0.3 |
| Weight Taylor | 21.7 | 0.1 | 1.0 | 0.3 |
| Weight magnitude | 2.4 | 0.0 | 0.0 | 0.0 |
| Last layer first | **76.8** | 0.2 | 0.1 | 0.3 |
| Random | 24.7 | 9.9 | 0.3 | 8.9 |

<!-- end -->

## Models and data

<!-- cnns: models -->

| Model | Parameters | MACs | Groups | Untouched top-1 | Parameters removed at 90% quality | MACs removed at 90% quality |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ResNet-50 | 25.6 M | 4.12 G | 16 | 82.1 | 17% | 5% |
| MobileNetV2 | 3.5 M | 0.32 G | 27 | 74.4 | 9% | 3% |
| MobileNetV3 small | 2.5 M | 0.06 G | 26 | 69.2 | 0% | 0% |
| MobileNetV3 large | 5.5 M | 0.23 G | 29 | 76.8 | 0% | 3% |

<!-- end -->

- **Data:** 5,000 images of the ImageNet validation set, 512 for the scores and 4,488 for the results. They cover 100 of the 1,000 classes, so the accuracy of an untouched model differs from the published one.
- **Weight Taylor cannot rank every group.** The Torch-Pruning scorer gives no score to a group containing only a depthwise convolution and its batch norm. This affects 3 of 27 groups in MobileNetV2 and one in each MobileNetV3.

## Run it

```bash
bash examples/cnns/run_importance.sh
```

[The guide](../../../../../examples/cnns/README.md#benchmark-results) says what it downloads. [All settings](run.md#a-part-of-it)

## More numbers

<details>
<summary>Average over the first 8 removals</summary>

A removal counts the same however many parameters it frees, which helps scores that remove small groups.

<!-- cnns: average over the removals -->

| Score | ResNet-50 | MobileNetV2 | MobileNetV3 small | MobileNetV3 large |
| --- | ---: | ---: | ---: | ---: |
| *Untouched model* | *82.1* | *74.4* | *69.2* | *76.8* |
| Trial removal, per parameter | 50.6 | 35.6 | 11.9 | 27.6 |
| Trial removal, per MAC | **53.6** | **38.3** | **13.0** | **32.9** |
| Activation Taylor | 49.8 | 37.5 | 12.3 | 8.4 |
| Activation Taylor, per parameter | 33.2 | 0.2 | 0.1 | 0.3 |
| Weight Taylor | 19.1 | 0.1 | 1.0 | 0.3 |
| Weight magnitude | 12.4 | 0.0 | 0.0 | 4.2 |
| Last layer first | 27.5 | 0.2 | 0.1 | 0.3 |
| Random | 13.5 | 2.8 | 0.3 | 6.2 |

<!-- end -->

![Top-1 accuracy retained by each score on ResNet-50 and three MobileNets over the first eight removals.](../../../../public/benchmarks/figures/cnns-removals.svg)

</details>

<details>
<summary>Every removal</summary>

Top-1 accuracy in %, with the share of the parameters that is gone.

<!-- cnns: every removal -->

**ResNet-50**, untouched 82.1

| After removal | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Trial removal, per parameter | 77.8 <sub>−17%</sub> | 70.3 <sub>−35%</sub> | 65.0 <sub>−39%</sub> | 58.8 <sub>−44%</sub> | 50.1 <sub>−48%</sub> | 41.4 <sub>−52%</sub> | 32.5 <sub>−57%</sub> | 8.8 <sub>−72%</sub> |
| Trial removal, per MAC | 78.9 <sub>−4.4%</sub> | 73.8 <sub>−8.7%</sub> | 69.1 <sub>−26%</sub> | 60.4 <sub>−31%</sub> | 52.5 <sub>−35%</sub> | 42.0 <sub>−52%</sub> | 32.5 <sub>−57%</sub> | 19.5 <sub>−58%</sub> |
| Activation Taylor | 77.8 <sub>−17%</sub> | 70.3 <sub>−35%</sub> | 63.1 <sub>−39%</sub> | 54.9 <sub>−44%</sub> | 45.9 <sub>−48%</sub> | 35.0 <sub>−52%</sub> | 32.5 <sub>−57%</sub> | 19.1 <sub>−58%</sub> |
| Activation Taylor, per parameter | 77.8 <sub>−17%</sub> | 70.3 <sub>−35%</sub> | 63.1 <sub>−39%</sub> | 14.7 <sub>−55%</sub> | 11.1 <sub>−59%</sub> | 10.3 <sub>−63%</sub> | 9.8 <sub>−68%</sub> | 8.8 <sub>−72%</sub> |
| Weight Taylor | 56.7 <sub>−0.3%</sub> | 38.5 <sub>−4.6%</sub> | 21.9 <sub>−9.0%</sub> | 14.9 <sub>−13%</sub> | 13.8 <sub>−31%</sub> | 4.1 <sub>−32%</sub> | 1.4 <sub>−33%</sub> |  |
| Weight magnitude | 56.7 <sub>−0.3%</sub> | 31.9 <sub>−0.6%</sub> | 4.9 <sub>−1.6%</sub> | 1.1 <sub>−2.7%</sub> |  |  |  |  |
| Last layer first | 77.8 <sub>−17%</sub> | 70.3 <sub>−35%</sub> | 17.7 <sub>−50%</sub> | 14.1 <sub>−55%</sub> | 11.1 <sub>−59%</sub> | 10.3 <sub>−63%</sub> | 9.8 <sub>−68%</sub> | 8.8 <sub>−72%</sub> |
| Random 1 | 56.7 <sub>−0.3%</sub> | 42.6 <sub>−4.6%</sub> | 24.4 <sub>−9.0%</sub> | 7.7 <sub>−9.3%</sub> | 1.5 <sub>−10%</sub> |  |  |  |
| Random 2 | 2.6 <sub>−0.2%</sub> | 1.7 <sub>−4.6%</sub> | 0.0 <sub>−20%</sub> |  |  |  |  |  |
| Random 3 | 69.9 <sub>−0.3%</sub> | 62.2 <sub>−18%</sub> | 37.4 <sub>−19%</sub> | 4.9 <sub>−23%</sub> | 5.5 <sub>−27%</sub> | 2.5 <sub>−31%</sub> | 0.0 <sub>−47%</sub> |  |

**MobileNetV2**, untouched 74.4

| After removal | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Trial removal, per parameter | 67.4 <sub>−9.1%</sub> | 56.4 <sub>−18%</sub> | 50.8 <sub>−20%</sub> | 38.1 <sub>−23%</sub> | 24.9 <sub>−27%</sub> | 19.9 <sub>−28%</sub> | 16.3 <sub>−30%</sub> | 11.0 <sub>−30%</sub> |
| Trial removal, per MAC | 71.3 <sub>−1.5%</sub> | 63.2 <sub>−4.9%</sub> | 52.9 <sub>−8.3%</sub> | 41.8 <sub>−9.8%</sub> | 30.3 <sub>−19%</sub> | 19.9 <sub>−28%</sub> | 16.3 <sub>−30%</sub> | 11.0 <sub>−30%</sub> |
| Activation Taylor | 71.3 <sub>−1.5%</sub> | 62.5 <sub>−11%</sub> | 54.2 <sub>−12%</sub> | 42.2 <sub>−14%</sub> | 28.2 <sub>−23%</sub> | 19.6 <sub>−23%</sub> | 13.4 <sub>−27%</sub> | 8.7 <sub>−27%</sub> |
| Activation Taylor, per parameter | 0.2 <sub>−39%</sub> |  |  |  |  |  |  |  |
| Weight Taylor | 0.1 <sub>−0.0%</sub> |  |  |  |  |  |  |  |
| Weight magnitude | 0.0 <sub>−0.1%</sub> |  |  |  |  |  |  |  |
| Last layer first | 0.2 <sub>−39%</sub> |  |  |  |  |  |  |  |
| Random 1 | 65.2 <sub>−9.1%</sub> | 0.0 <sub>−11%</sub> |  |  |  |  |  |  |
| Random 2 | 0.1 <sub>−0.5%</sub> |  |  |  |  |  |  |  |
| Random 3 | 0.0 <sub>−0.0%</sub> |  |  |  |  |  |  |  |

**MobileNetV3 small**, untouched 69.2

| After removal | 1 | 2 | 3 | 4 | 5 | 6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Trial removal, per parameter | 51.4 <sub>−12%</sub> | 23.5 <sub>−23%</sub> | 11.7 <sub>−25%</sub> | 4.6 <sub>−28%</sub> | 3.3 <sub>−29%</sub> | 0.2 <sub>−32%</sub> |
| Trial removal, per MAC | 51.4 <sub>−12%</sub> | 30.0 <sub>−14%</sub> | 11.7 <sub>−25%</sub> | 4.6 <sub>−28%</sub> | 3.3 <sub>−29%</sub> | 1.0 <sub>−29%</sub> |
| Activation Taylor | 46.2 <sub>−12%</sub> | 23.5 <sub>−23%</sub> | 15.9 <sub>−24%</sub> | 6.3 <sub>−27%</sub> | 3.3 <sub>−29%</sub> | 1.0 <sub>−29%</sub> |
| Activation Taylor, per parameter | 0.1 <sub>−41%</sub> |  |  |  |  |  |
| Weight Taylor | 1.0 <sub>−0.0%</sub> |  |  |  |  |  |
| Weight magnitude | 0.0 <sub>−0.0%</sub> |  |  |  |  |  |
| Last layer first | 0.1 <sub>−41%</sub> |  |  |  |  |  |
| Random 1 | 0.1 <sub>−0.6%</sub> |  |  |  |  |  |
| Random 2 | 0.1 <sub>−0.6%</sub> |  |  |  |  |  |
| Random 3 | 0.8 <sub>−0.4%</sub> |  |  |  |  |  |

**MobileNetV3 large**, untouched 76.8

| After removal | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Trial removal, per parameter | 68.6 <sub>−15%</sub> | 50.4 <sub>−29%</sub> | 29.1 <sub>−36%</sub> | 25.1 <sub>−37%</sub> | 20.7 <sub>−37%</sub> | 18.1 <sub>−38%</sub> | 7.6 <sub>−38%</sub> | 1.3 <sub>−42%</sub> |
| Trial removal, per MAC | 72.9 <sub>−0.6%</sub> | 59.9 <sub>−7.7%</sub> | 44.6 <sub>−22%</sub> | 35.5 <sub>−23%</sub> | 20.7 <sub>−37%</sub> | 18.1 <sub>−38%</sub> | 7.6 <sub>−38%</sub> | 3.7 <sub>−39%</sub> |
| Activation Taylor | 66.6 <sub>−15%</sub> | 0.1 <sub>−43%</sub> |  |  |  |  |  |  |
| Activation Taylor, per parameter | 0.3 <sub>−28%</sub> |  |  |  |  |  |  |  |
| Weight Taylor | 0.3 <sub>−0.1%</sub> |  |  |  |  |  |  |  |
| Weight magnitude | 33.9 <sub>−0.0%</sub> | 0.0 <sub>−0.1%</sub> |  |  |  |  |  |  |
| Last layer first | 0.3 <sub>−28%</sub> |  |  |  |  |  |  |  |
| Random 1 | 66.6 <sub>−7.0%</sub> | 0.0 <sub>−7.1%</sub> |  |  |  |  |  |  |
| Random 2 | 0.9 <sub>−3.2%</sub> |  |  |  |  |  |  |  |
| Random 3 | 72.9 <sub>−0.6%</sub> | 0.4 <sub>−3.8%</sub> |  |  |  |  |  |  |

<!-- end -->

</details>
