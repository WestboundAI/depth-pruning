---
title: Language model results
---

Three small language models, before fine-tuning. Every group is an addition group, the attention or the MLP branch of one decoder layer, so no removal has to drop channels. [How to read the numbers](importance-methods.md#how-to-read-the-numbers)

## What stands out

- **Trial removal per parameter is best on all three.** Activation Taylor per parameter comes second, in about half the time.
- **It pays to divide by the parameters.** An MLP branch is 1.5 to 7 times as large as an attention branch. Plain Taylor and angular distance remove almost only attention, so they need 8 to 21 removals to free 10% of the parameters. Taylor per parameter needs 3 to 7.
- **Random orders beat the weight scores** on Qwen2.5-0.5B, and all but the two scores per parameter on Llama-3.2-1B.
- **The last block is not the one to spare.** Without its MLP branch, where last layer first starts, the loss of each model rises by 0.5. The first removal of trial removal adds 0.01 to 0.05.

## Quality at each size

![Three panels, one for each language model: the quality, 1/perplexity, that each importance score keeps while up to 10% of the parameters are removed.](../../../../public/benchmarks/figures/llms.svg)

**Loss per token, lower is better**, averaged over the sizes down to 10% fewer parameters. An increase of 0.1 is about 10% more perplexity:

<!-- llms: average over the sizes -->

| Score | Qwen3-0.6B | Qwen2.5-0.5B | Llama-3.2-1B |
| --- | ---: | ---: | ---: |
| *Untouched model* | *3.62* | *3.23* | *2.83* |
| Trial removal, per parameter | **3.74** | **3.37** | **3.27** |
| Activation Taylor | 4.01 | 6.25 | 4.34 |
| Activation Taylor, per parameter | 3.87 | 3.42 | 3.46 |
| Angular distance | 3.99 | 5.47 | 4.28 |
| Weight Taylor | 4.16 | 7.83 | 4.67 |
| Weight magnitude | 4.40 | 10.26 | 5.68 |
| Last layer first | 4.79 | 5.06 | 4.57 |
| Random | 4.93 | 6.75 | 4.19 |

<!-- end -->

## Models and data

<!-- llms: models -->

| Model | Parameters | Groups | Untouched loss | Parameters removed at 90% quality |
| --- | ---: | ---: | ---: | ---: |
| Qwen3-0.6B | 596.0 M | 56 | 3.62 | 4% |
| Qwen2.5-0.5B | 494.0 M | 48 | 3.23 | 3% |
| Llama-3.2-1B | 1235.8 M | 32 | 2.83 | 1% |

<!-- end -->

**Data:** C4, 16 sequences of 512 tokens for the scores and 32 others for the results.

## Run it

```bash
bash examples/llms/run_importance.sh
```

[The guide](../../../../../examples/llms/README.md#benchmark-results) says what it downloads. [All settings](run.md#a-part-of-it)

## More numbers

<details>
<summary>Average over the first 12 removals</summary>

A removal counts the same however many parameters it frees, which helps scores that remove small groups.

<!-- llms: average over the removals -->

| Score | Qwen3-0.6B | Qwen2.5-0.5B | Llama-3.2-1B |
| --- | ---: | ---: | ---: |
| *Untouched model* | *3.62* | *3.23* | *2.83* |
| Trial removal, per parameter | **3.82** | **3.54** | **4.41** |
| Activation Taylor | 4.20 | 3.65 | 4.60 |
| Activation Taylor, per parameter | 4.12 | 4.54 | 7.40 |
| Angular distance | 4.12 | 3.71 | 5.20 |
| Weight Taylor | 4.42 | 5.45 | 4.74 |
| Weight magnitude | 4.90 | 8.74 | 5.68 |
| Last layer first | 5.34 | 6.48 | 7.54 |
| Random | 6.09 | 8.05 | 7.79 |

<!-- end -->

![Three panels, one for each language model: the quality, 1/perplexity, that each importance score keeps over the first twelve removals.](../../../../public/benchmarks/figures/llms-removals.svg)

</details>

<details>
<summary>Every removal</summary>

Loss per token, with the share of the parameters that is gone.

<!-- llms: every removal -->

**Qwen3-0.6B**, untouched 3.62

| After removal | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Trial removal, per parameter | 3.63 <sub>−1.1%</sub> | 3.65 <sub>−2.1%</sub> | 3.68 <sub>−3.2%</sub> | 3.71 <sub>−4.2%</sub> | 3.75 <sub>−5.8%</sub> | 3.79 <sub>−7.4%</sub> | 3.82 <sub>−8.4%</sub> | 3.85 <sub>−10%</sub> | 3.89 <sub>−11%</sub> | 3.95 <sub>−13%</sub> | 4.02 <sub>−14%</sub> | 4.07 <sub>−15%</sub> |
| Activation Taylor | 3.64 <sub>−1.1%</sub> | 3.72 <sub>−2.1%</sub> | 3.74 <sub>−3.2%</sub> | 3.88 <sub>−4.2%</sub> | 3.98 <sub>−5.3%</sub> | 4.03 <sub>−6.3%</sub> | 4.07 <sub>−7.4%</sub> | 4.14 <sub>−8.4%</sub> | 4.47 <sub>−9.5%</sub> | 4.82 <sub>−11%</sub> | 4.93 <sub>−12%</sub> | 4.93 <sub>−13%</sub> |
| Activation Taylor, per parameter | 3.64 <sub>−1.1%</sub> | 3.69 <sub>−2.6%</sub> | 3.73 <sub>−4.2%</sub> | 3.81 <sub>−5.3%</sub> | 3.90 <sub>−6.9%</sub> | 4.02 <sub>−8.4%</sub> | 4.20 <sub>−10%</sub> | 4.21 <sub>−11%</sub> | 4.37 <sub>−12%</sub> | 4.50 <sub>−14%</sub> | 4.56 <sub>−15%</sub> | 4.83 <sub>−16%</sub> |
| Angular distance | 3.63 <sub>−1.1%</sub> | 3.66 <sub>−2.1%</sub> | 3.76 <sub>−3.2%</sub> | 3.87 <sub>−4.2%</sub> | 4.11 <sub>−5.3%</sub> | 4.14 <sub>−6.3%</sub> | 4.19 <sub>−7.4%</sub> | 4.21 <sub>−9.0%</sub> | 4.24 <sub>−10%</sub> | 4.25 <sub>−12%</sub> | 4.66 <sub>−13%</sub> | 4.75 <sub>−14%</sub> |
| Weight Taylor | 3.65 <sub>−1.1%</sub> | 3.69 <sub>−2.1%</sub> | 3.81 <sub>−3.2%</sub> | 4.03 <sub>−4.2%</sub> | 4.11 <sub>−5.3%</sub> | 4.14 <sub>−6.3%</sub> | 4.41 <sub>−7.4%</sub> | 4.43 <sub>−8.4%</sub> | 4.62 <sub>−9.5%</sub> | 5.20 <sub>−11%</sub> | 5.35 <sub>−12%</sub> | 5.58 <sub>−13%</sub> |
| Weight magnitude | 3.63 <sub>−1.1%</sub> | 3.68 <sub>−2.1%</sub> | 3.77 <sub>−3.2%</sub> | 4.42 <sub>−4.2%</sub> | 4.18 <sub>−5.3%</sub> | 4.44 <sub>−6.3%</sub> | 4.70 <sub>−7.9%</sub> | 5.20 <sub>−9.0%</sub> | 5.40 <sub>−10%</sub> | 5.66 <sub>−12%</sub> | 6.17 <sub>−13%</sub> | 7.53 <sub>−15%</sub> |
| Last layer first | 4.13 <sub>−1.6%</sub> | 4.08 <sub>−2.6%</sub> | 4.52 <sub>−4.2%</sub> | 4.56 <sub>−5.3%</sub> | 4.95 <sub>−6.9%</sub> | 5.13 <sub>−7.9%</sub> | 5.58 <sub>−9.5%</sub> | 5.89 <sub>−11%</sub> | 6.18 <sub>−12%</sub> | 6.14 <sub>−13%</sub> | 6.35 <sub>−15%</sub> | 6.56 <sub>−16%</sub> |
| Random 1 | 3.74 <sub>−1.6%</sub> | 4.06 <sub>−3.2%</sub> | 4.13 <sub>−4.8%</sub> | 4.21 <sub>−5.8%</sub> | 4.22 <sub>−6.9%</sub> | 4.23 <sub>−8.4%</sub> | 4.30 <sub>−10%</sub> | 4.45 <sub>−11%</sub> | 4.65 <sub>−13%</sub> | 4.60 <sub>−14%</sub> | 4.60 <sub>−15%</sub> | 8.47 <sub>−16%</sub> |
| Random 2 | 3.69 <sub>−1.6%</sub> | 3.74 <sub>−2.6%</sub> | 3.90 <sub>−3.7%</sub> | 4.00 <sub>−4.8%</sub> | 5.66 <sub>−6.3%</sub> | 5.86 <sub>−7.4%</sub> | 6.15 <sub>−9.0%</sub> | 6.33 <sub>−11%</sub> | 6.75 <sub>−12%</sub> | 10.47 <sub>−14%</sub> | 11.57 <sub>−15%</sub> | 11.85 <sub>−16%</sub> |
| Random 3 | 3.65 <sub>−1.6%</sub> | 5.12 <sub>−3.2%</sub> | 5.12 <sub>−4.2%</sub> | 5.15 <sub>−5.3%</sub> | 5.26 <sub>−6.3%</sub> | 5.44 <sub>−7.9%</sub> | 8.69 <sub>−9.5%</sub> | 8.97 <sub>−11%</sub> | 8.90 <sub>−12%</sub> | 9.37 <sub>−14%</sub> | 9.00 <sub>−15%</sub> | 8.97 <sub>−16%</sub> |

**Qwen2.5-0.5B**, untouched 3.23

| After removal | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 | 20 | 21 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Trial removal, per parameter | 3.28 <sub>−2.6%</sub> | 3.35 <sub>−5.3%</sub> | 3.36 <sub>−5.7%</sub> | 3.43 <sub>−8.3%</sub> | 3.41 <sub>−8.7%</sub> | 3.49 <sub>−11%</sub> | 3.48 <sub>−12%</sub> | 3.59 <sub>−14%</sub> | 3.71 <sub>−17%</sub> | 3.73 <sub>−17%</sub> | 3.80 <sub>−20%</sub> | 3.82 <sub>−20%</sub> |  |  |  |  |  |  |  |  |  |
| Activation Taylor | 3.25 <sub>−0.4%</sub> | 3.33 <sub>−0.7%</sub> | 3.39 <sub>−1.1%</sub> | 3.43 <sub>−1.5%</sub> | 3.47 <sub>−1.9%</sub> | 3.55 <sub>−2.2%</sub> | 3.61 <sub>−2.6%</sub> | 3.67 <sub>−3.0%</sub> | 3.73 <sub>−3.3%</sub> | 3.84 <sub>−3.7%</sub> | 4.01 <sub>−4.1%</sub> | 4.48 <sub>−4.5%</sub> | 4.72 <sub>−4.8%</sub> | 5.07 <sub>−5.2%</sub> | 5.54 <sub>−5.6%</sub> | 5.76 <sub>−5.9%</sub> | 6.67 <sub>−6.3%</sub> | 6.75 <sub>−6.7%</sub> | 7.25 <sub>−7.1%</sub> | 10.32 <sub>−9.7%</sub> | 11.04 <sub>−12%</sub> |
| Activation Taylor, per parameter | 3.28 <sub>−2.6%</sub> | 3.35 <sub>−5.3%</sub> | 3.47 <sub>−7.9%</sub> | 3.63 <sub>−11%</sub> | 3.71 <sub>−13%</sub> | 3.85 <sub>−16%</sub> | 4.10 <sub>−19%</sub> | 4.28 <sub>−21%</sub> | 4.68 <sub>−24%</sub> | 5.55 <sub>−26%</sub> | 6.80 <sub>−29%</sub> | 7.73 <sub>−32%</sub> |  |  |  |  |  |  |  |  |  |
| Angular distance | 3.25 <sub>−0.4%</sub> | 3.28 <sub>−0.7%</sub> | 3.32 <sub>−1.1%</sub> | 3.40 <sub>−1.5%</sub> | 3.47 <sub>−1.9%</sub> | 3.51 <sub>−2.2%</sub> | 3.58 <sub>−2.6%</sub> | 3.81 <sub>−3.0%</sub> | 3.89 <sub>−3.3%</sub> | 4.23 <sub>−3.7%</sub> | 4.33 <sub>−4.1%</sub> | 4.51 <sub>−4.5%</sub> | 4.76 <sub>−4.8%</sub> | 4.96 <sub>−5.2%</sub> | 5.31 <sub>−5.6%</sub> | 5.70 <sub>−5.9%</sub> | 5.99 <sub>−6.3%</sub> | 6.38 <sub>−6.7%</sub> | 7.30 <sub>−7.1%</sub> | 7.79 <sub>−9.7%</sub> | 8.26 <sub>−10%</sub> |
| Weight Taylor | 3.25 <sub>−0.4%</sub> | 3.33 <sub>−0.7%</sub> | 3.54 <sub>−1.1%</sub> | 3.59 <sub>−1.5%</sub> | 3.63 <sub>−1.9%</sub> | 5.99 <sub>−2.2%</sub> | 6.42 <sub>−2.6%</sub> | 6.53 <sub>−3.0%</sub> | 7.21 <sub>−3.3%</sub> | 7.28 <sub>−3.7%</sub> | 7.30 <sub>−4.1%</sub> | 7.29 <sub>−4.5%</sub> | 7.41 <sub>−4.8%</sub> | 7.64 <sub>−5.2%</sub> | 7.95 <sub>−5.6%</sub> | 8.08 <sub>−5.9%</sub> | 8.29 <sub>−6.3%</sub> | 8.49 <sub>−6.7%</sub> | 8.20 <sub>−7.1%</sub> | 11.07 <sub>−9.7%</sub> | 12.70 <sub>−10%</sub> |
| Weight magnitude | 3.28 <sub>−0.4%</sub> | 3.33 <sub>−0.7%</sub> | 3.39 <sub>−1.1%</sub> | 3.54 <sub>−1.5%</sub> | 11.88 <sub>−4.1%</sub> | 10.95 <sub>−6.8%</sub> | 10.94 <sub>−7.2%</sub> | 11.51 <sub>−9.8%</sub> | 11.53 <sub>−10%</sub> | 11.67 <sub>−13%</sub> | 11.07 <sub>−15%</sub> | 11.81 <sub>−16%</sub> |  |  |  |  |  |  |  |  |  |
| Last layer first | 3.77 <sub>−2.6%</sub> | 4.15 <sub>−3.0%</sub> | 4.88 <sub>−5.7%</sub> | 5.00 <sub>−6.0%</sub> | 5.84 <sub>−8.7%</sub> | 6.02 <sub>−9.1%</sub> | 6.86 <sub>−12%</sub> | 6.91 <sub>−12%</sub> | 8.12 <sub>−15%</sub> | 8.27 <sub>−15%</sub> | 8.93 <sub>−18%</sub> | 9.00 <sub>−18%</sub> |  |  |  |  |  |  |  |  |  |
| Random 1 | 8.29 <sub>−0.4%</sub> | 8.47 <sub>−0.7%</sub> | 8.70 <sub>−3.4%</sub> | 8.86 <sub>−6.0%</sub> | 8.91 <sub>−8.7%</sub> | 8.69 <sub>−9.1%</sub> | 9.00 <sub>−9.4%</sub> | 9.31 <sub>−9.8%</sub> | 9.78 <sub>−12%</sub> | 10.81 <sub>−15%</sub> | 10.77 <sub>−18%</sub> | 11.33 <sub>−18%</sub> |  |  |  |  |  |  |  |  |  |
| Random 2 | 3.36 <sub>−2.6%</sub> | 3.48 <sub>−5.3%</sub> | 10.56 <sub>−5.7%</sub> | 10.71 <sub>−6.0%</sub> | 11.01 <sub>−6.4%</sub> | 11.92 <sub>−6.8%</sub> | 11.96 <sub>−9.4%</sub> | 12.68 <sub>−9.8%</sub> | 12.90 <sub>−12%</sub> | 13.12 <sub>−13%</sub> | 13.42 <sub>−15%</sub> | 13.05 <sub>−16%</sub> |  |  |  |  |  |  |  |  |  |
| Random 3 | 3.28 <sub>−0.4%</sub> | 3.40 <sub>−0.7%</sub> | 3.55 <sub>−1.1%</sub> | 3.67 <sub>−1.5%</sub> | 3.71 <sub>−1.9%</sub> | 4.11 <sub>−4.5%</sub> | 4.14 <sub>−7.2%</sub> | 4.13 <sub>−9.8%</sub> | 4.34 <sub>−10%</sub> | 4.60 <sub>−11%</sub> | 4.77 <sub>−11%</sub> | 4.89 <sub>−11%</sub> |  |  |  |  |  |  |  |  |  |

**Llama-3.2-1B**, untouched 2.83

| After removal | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Trial removal, per parameter | 2.88 <sub>−0.8%</sub> | 3.11 <sub>−4.9%</sub> | 3.19 <sub>−5.8%</sub> | 3.49 <sub>−9.8%</sub> | 3.77 <sub>−14%</sub> | 4.34 <sub>−18%</sub> | 4.89 <sub>−22%</sub> | 5.04 <sub>−23%</sub> | 5.01 <sub>−24%</sub> | 5.77 <sub>−28%</sub> | 5.67 <sub>−29%</sub> | 5.78 <sub>−30%</sub> |
| Activation Taylor | 2.88 <sub>−0.8%</sub> | 2.96 <sub>−1.7%</sub> | 3.12 <sub>−2.5%</sub> | 3.33 <sub>−3.4%</sub> | 3.52 <sub>−4.2%</sub> | 3.92 <sub>−5.1%</sub> | 4.50 <sub>−5.9%</sub> | 5.04 <sub>−6.8%</sub> | 5.73 <sub>−11%</sub> | 6.53 <sub>−15%</sub> | 7.04 <sub>−16%</sub> | 6.62 <sub>−17%</sub> |
| Activation Taylor, per parameter | 3.21 <sub>−4.1%</sub> | 3.57 <sub>−8.1%</sub> | 3.77 <sub>−12%</sub> | 4.87 <sub>−16%</sub> | 5.89 <sub>−20%</sub> | 6.74 <sub>−24%</sub> | 8.09 <sub>−29%</sub> | 8.75 <sub>−33%</sub> | 8.97 <sub>−37%</sub> | 10.93 <sub>−41%</sub> | 11.60 <sub>−45%</sub> | 12.41 <sub>−49%</sub> |
| Angular distance | 2.88 <sub>−0.8%</sub> | 2.98 <sub>−1.7%</sub> | 3.12 <sub>−2.5%</sub> | 3.33 <sub>−3.4%</sub> | 3.62 <sub>−4.2%</sub> | 4.27 <sub>−5.1%</sub> | 4.65 <sub>−5.9%</sub> | 5.32 <sub>−10%</sub> | 7.23 <sub>−11%</sub> | 7.59 <sub>−12%</sub> | 8.23 <sub>−13%</sub> | 9.17 <sub>−13%</sub> |
| Weight Taylor | 2.92 <sub>−0.8%</sub> | 3.02 <sub>−1.7%</sub> | 3.15 <sub>−2.5%</sub> | 3.34 <sub>−3.4%</sub> | 3.64 <sub>−4.2%</sub> | 4.07 <sub>−5.1%</sub> | 4.44 <sub>−5.9%</sub> | 4.71 <sub>−6.8%</sub> | 5.26 <sub>−7.6%</sub> | 7.25 <sub>−8.5%</sub> | 7.32 <sub>−13%</sub> | 7.81 <sub>−17%</sub> |
| Weight magnitude | 3.02 <sub>−0.8%</sub> | 4.21 <sub>−1.7%</sub> | 4.24 <sub>−2.5%</sub> | 5.89 <sub>−3.4%</sub> | 5.93 <sub>−4.2%</sub> | 5.35 <sub>−5.1%</sub> | 5.51 <sub>−5.9%</sub> | 6.36 <sub>−6.8%</sub> | 6.98 <sub>−7.6%</sub> | 6.87 <sub>−8.5%</sub> | 6.85 <sub>−9.3%</sub> | 6.98 <sub>−10%</sub> |
| Last layer first | 3.38 <sub>−4.1%</sub> | 3.76 <sub>−4.9%</sub> | 5.52 <sub>−9.0%</sub> | 5.77 <sub>−9.8%</sub> | 7.46 <sub>−14%</sub> | 7.40 <sub>−15%</sub> | 8.39 <sub>−19%</sub> | 8.54 <sub>−20%</sub> | 9.52 <sub>−24%</sub> | 9.65 <sub>−25%</sub> | 10.42 <sub>−29%</sub> | 10.63 <sub>−30%</sub> |
| Random 1 | 2.92 <sub>−0.8%</sub> | 3.58 <sub>−4.9%</sub> | 3.85 <sub>−9.0%</sub> | 9.35 <sub>−13%</sub> | 8.93 <sub>−17%</sub> | 10.43 <sub>−21%</sub> | 10.80 <sub>−22%</sub> | 11.48 <sub>−23%</sub> | 11.26 <sub>−27%</sub> | 11.46 <sub>−28%</sub> | 11.81 <sub>−29%</sub> | 11.49 <sub>−33%</sub> |
| Random 2 | 3.02 <sub>−0.8%</sub> | 3.11 <sub>−1.7%</sub> | 3.20 <sub>−2.5%</sub> | 3.41 <sub>−3.4%</sub> | 4.01 <sub>−4.2%</sub> | 4.66 <sub>−8.3%</sub> | 4.42 <sub>−12%</sub> | 4.94 <sub>−16%</sub> | 6.52 <sub>−17%</sub> | 8.15 <sub>−21%</sub> | 10.81 <sub>−22%</sub> | 9.93 <sub>−23%</sub> |
| Random 3 | 3.14 <sub>−0.8%</sub> | 3.52 <sub>−4.9%</sub> | 4.09 <sub>−9.0%</sub> | 8.55 <sub>−13%</sub> | 8.93 <sub>−14%</sub> | 8.89 <sub>−15%</sub> | 10.97 <sub>−19%</sub> | 10.80 <sub>−23%</sub> | 10.96 <sub>−24%</sub> | 11.99 <sub>−28%</sub> | 12.50 <sub>−29%</sub> | 12.60 <sub>−30%</sub> |

<!-- end -->

</details>
