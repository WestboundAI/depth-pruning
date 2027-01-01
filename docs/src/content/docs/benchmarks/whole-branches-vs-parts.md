---
title: Addition vs transform groups
---

Why does `depth_pruning` remove a residual branch as one [addition group](../get-started/how-it-works.md#kinds-of-groups)? Here we remove each addition group of Qwen3-0.6B, Qwen2.5-0.5B and ResNet-18, or only one of the two transform or custom groups inside it, and compare the damage on held-out data.

## Conclusion

**Remove the addition group. Removing only a transform or custom group inside it almost always hurts more.**

- **One removal at a time,** the addition group hurts less in 207 of 221 comparisons: 106 of 117 with transform groups and 101 of 104 with custom groups. It hurts more in 7, [all listed below](#where-an-addition-group-hurts-more), and 7 are open.
- **Step by step to 10% smaller,** addition groups keep the lower loss under both rankings. Trial removal, free to take any group, took an addition group at every step.
- **Without addition groups,** trial removal took both groups of a branch one right after the other, which removes the branch all the same, and took three times as long.
- **Why:** without one of its groups, the rest of the branch keeps adding something that points elsewhere, and that is worse than adding nothing.
- **The exceptions:** mostly `down_proj` in the first MLP blocks of both language models, which no ranking here removed, and `conv2` in ResNet-18's three downsampling blocks, where removing the addition group leaves only a 1×1 convolution.

Set before the first result:

| Test | The claim holds if | Result |
|---|---|---|
| One removal at a time | The addition group wins at least 3 of 4 comparisons, for each kind of branch | Holds: 77% to 100% per kind. ResNet-18's `conv2` alone: 5 of 8 |
| Step by step | Addition groups give the lower loss at equal size, under both rankings | Holds under both |

A transform or custom group that won half of its comparisons, or such groups beating addition groups step by step, would have refuted it.

## What is compared

| Addition group | First group inside it | Last group inside it |
|---|---|---|
| Attention branch | Custom: `q_proj`, `k_proj`, `v_proj`, with `HeadUnit()` | Transform: `o_proj` |
| MLP branch | Custom: `gate_proj`, `up_proj` | Transform: `down_proj` |
| Branch of a ResNet basic block | Transform: `conv1` | Transform: `conv2` |

- **Without the addition group,** the block computes `x` instead of `x + f(x)`.
- **Without a transform or custom group,** the rest of the branch stays and still adds something. A group that ends at another width than the layers next to it also drops channels, chosen by activation Taylor as a set.
- **Without both,** removed one after the other in either order, the loss is exactly that without the addition group, on every sequence and batch: the second one goes as a full branch. Checked on two branches of each model.
- **Data.** Qwen3-0.6B and Qwen2.5-0.5B: 16 sequences of 512 tokens from C4 for calibration and ranking, 32 others for every reported loss. ResNet-18: 512 images of the ImageNet validation set, from 100 classes, for calibration, 4,488 others for top-1.
- **Winner.** The 95% interval of the difference, over the same sequences or batches of 25 images. A comparison whose interval holds zero is open.

## 1. One removal at a time

Each group is removed from the untouched model, measured, and put back. No score ranks anything. Untouched, Qwen3-0.6B has a loss of 3.618, Qwen2.5-0.5B of 3.228, and ResNet-18 a top-1 of 71.5%. In ResNet-18's three downsampling blocks, `conv1` halves the resolution and is not offered alone.

<!-- alone -->

| Model | Removed instead of the addition group | All | Addition hurts less | Open | Addition hurts more | Addition hurts less per parameter |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3-0.6B | Custom: `q_proj`, `k_proj`, `v_proj` | 28 | 28 | 0 | 0 | 28 |
| Qwen3-0.6B | Transform: `o_proj` | 28 | 28 | 0 | 0 | 28 |
| Qwen3-0.6B | Custom: `gate_proj`, `up_proj` | 28 | 27 | 0 | 1 | 28 |
| Qwen3-0.6B | Transform: `down_proj` | 28 | 23 | 3 | 2 | 26 |
| Qwen2.5-0.5B | Custom: `q_proj`, `k_proj`, `v_proj` | 24 | 23 | 1 | 0 | 24 |
| Qwen2.5-0.5B | Transform: `o_proj` | 24 | 23 | 1 | 0 | 24 |
| Qwen2.5-0.5B | Custom: `gate_proj`, `up_proj` | 24 | 23 | 1 | 0 | 24 |
| Qwen2.5-0.5B | Transform: `down_proj` | 24 | 22 | 1 | 1 | 24 |
| ResNet-18 | Transform: `conv1` | 5 | 5 | 0 | 0 | 5 |
| ResNet-18 | Transform: `conv2` | 8 | 5 | 0 | 3 | 8 |

<!-- end -->

The last column compares the costs per parameter freed, as rankings do, without an interval.

![Three panels, one per model: the cost of removing each transform or custom group against the cost of removing the addition group around it.](../../../../public/benchmarks/figures/whole-branch-vs-parts.svg)

### Where an addition group hurts more

Every comparison that the addition group loses or that stays open. A cost is the loss rise, or for ResNet-18 the drop of top-1 in points.

<!-- part wins -->

| Model | Where | Group | Result | Its cost | Addition cost | Difference |
| --- | --- | --- | --- | ---: | ---: | ---: |
| Qwen3-0.6B | layer 1 | Transform: `down_proj` | Addition hurts more | 1.369 | 4.941 | -3.572 ± 0.405 |
| Qwen3-0.6B | layer 2 | Transform: `down_proj` | Addition hurts more | 0.479 | 4.109 | -3.630 ± 0.181 |
| Qwen3-0.6B | layer 5 | Transform: `down_proj` | Open | 0.175 | 0.173 | +0.002 ± 0.010 |
| Qwen3-0.6B | layer 7 | Transform: `down_proj` | Open | 0.121 | 0.117 | +0.004 ± 0.008 |
| Qwen3-0.6B | layer 8 | Transform: `down_proj` | Open | 0.071 | 0.067 | +0.004 ± 0.007 |
| Qwen3-0.6B | layer 26 | Custom: `gate_proj`, `up_proj` | Addition hurts more | 0.273 | 0.301 | -0.029 ± 0.006 |
| Qwen2.5-0.5B | layer 0 | Custom: `gate_proj`, `up_proj` | Open | 7.332 | 7.347 | -0.015 ± 0.155 |
| Qwen2.5-0.5B | layer 0 | Transform: `down_proj` | Addition hurts more | 6.757 | 7.347 | -0.590 ± 0.153 |
| Qwen2.5-0.5B | layer 1 | Custom: `q_proj`, `k_proj`, `v_proj` | Open | 5.342 | 5.061 | +0.281 ± 0.395 |
| Qwen2.5-0.5B | layer 1 | Transform: `o_proj` | Open | 4.704 | 5.061 | -0.357 ± 0.367 |
| Qwen2.5-0.5B | layer 2 | Transform: `down_proj` | Open | 1.924 | 2.161 | -0.237 ± 0.297 |
| ResNet-18 | `layer2.0` | Transform: `conv2` | Addition hurts more | 67.4 | 69.6 | -2.3 ± 0.6 |
| ResNet-18 | `layer3.0` | Transform: `conv2` | Addition hurts more | 71.3 | 71.5 | -0.2 ± 0.1 |
| ResNet-18 | `layer4.0` | Transform: `conv2` | Addition hurts more | 49.6 | 69.9 | -20.3 ± 1.2 |

<!-- end -->

- **Language models:** the addition group loses only in MLP branches, three times against `down_proj` in the first three blocks. Removing those addition groups costs 4.1 to 7.3 in loss, among the most of any. In Qwen3-0.6B's layer 2, what remains without `down_proj` points the way the branch did (cosine 0.99), at half its size.
- **ResNet-18:** `conv2` wins in the three downsampling blocks. There, removing the addition group leaves only the shortcut's 1×1 convolution, while removing `conv2` leaves the 3×3 `conv1`. Both break the model in `layer2.0` and `layer3.0` (top-1 below 5%). In `layer4.0`, 22% are left without `conv2` and 2% without the addition group.

### Why the groups inside hurt more

f is what a branch adds in the untouched model; g is what the rest of it adds without the group, on the same input. Removing the addition group leaves g = 0, an error of exactly 1.

<!-- corrections -->

| Model | Group removed | Median error, ‖f − g‖² / ‖f‖² | Median size, ‖g‖ / ‖f‖ | Median cosine of f and g |
| --- | --- | ---: | ---: | ---: |
| Qwen3-0.6B | Custom: `q_proj`, `k_proj`, `v_proj` | 13.93 | 3.59 | +0.00 |
| Qwen3-0.6B | Transform: `o_proj` | 2.05 | 1.03 | +0.00 |
| Qwen3-0.6B | Custom: `gate_proj`, `up_proj` | 3.27 | 1.55 | +0.02 |
| Qwen3-0.6B | Transform: `down_proj` | 1.28 | 0.58 | +0.04 |
| Qwen2.5-0.5B | Custom: `q_proj`, `k_proj`, `v_proj` | 23.23 | 4.73 | -0.00 |
| Qwen2.5-0.5B | Transform: `o_proj` | 5.21 | 2.05 | -0.00 |
| Qwen2.5-0.5B | Custom: `gate_proj`, `up_proj` | 6.98 | 2.45 | -0.00 |
| Qwen2.5-0.5B | Transform: `down_proj` | 1.39 | 0.65 | +0.02 |
| ResNet-18 | Transform: `conv1` | 6.25 | 2.63 | +0.11 |
| ResNet-18 | Transform: `conv2` | 1.21 | 0.38 | -0.03 |

<!-- end -->

Every median error is above 1: what is left points elsewhere (median cosine near 0), at 0.4 to 4.7 times the size of f. The error is not the whole story: in Qwen3-0.6B's layer 1, removing `down_proj` leaves an error of 1.33 and still hurts less than removing the addition group.

### Would other channels change this?

The transform and custom groups of six blocks of Qwen3-0.6B (0, 1, 8, 14, 17 and 27), with their channels chosen in five ways, each against the same addition group. In attention the channels go by whole heads, so as a set and one by one choose the same.

<!-- channels -->

| Width scorer | Comparisons | Addition hurts less | Open | Addition hurts more |
| --- | ---: | ---: | ---: | ---: |
| Activation Taylor, as a set (all other runs) | 24 | 22 | 1 | 1 |
| Activation Taylor, one by one (the library's choice for these MLPs) | 24 | 22 | 1 | 1 |
| Weight magnitude | 24 | 22 | 0 | 2 |
| Random, first draw | 24 | 23 | 0 | 1 |
| Random, second draw | 24 | 23 | 1 | 0 |

<!-- end -->

<!-- channels best -->

With the best of the 5 choices for each group, picked after seeing these results, the addition group still hurts less in 21 of 24 comparisons. The exceptions: `down_proj` in layer 1; `gate_proj`, `up_proj` in layer 27; `down_proj` in layer 27.

<!-- end -->

## 2. Step by step

One group after the other, the cheapest per parameter first, ranked again before every removal, until Qwen3-0.6B is 12% smaller: addition groups only, transform and custom groups only, or a free choice.

- **Trial removal** removes each candidate, measures the calibration loss and puts the candidate back: every candidate in the first round, then the library's short list. The cost is the rise of that loss per parameter freed. A removal that leaves less than half the quality, exp(−loss), of the best one is not taken.
- **Activation Taylor** estimates the loss change from activations and their gradients, per parameter freed.
- **The loss** in the first table is averaged over 200 sizes from 0 to 10% smaller. At each size counts the model with the lowest calibration loss that is at least that small, so a branch left half removed is not held against the transform and custom groups. In brackets: the difference from addition groups.

<!-- steps -->

| Ranking | Addition groups | Transform and custom groups | Free choice |
| --- | ---: | ---: | ---: |
| Trial removal, per parameter | 3.745 | 3.761 (+0.016 ± 0.013) | 3.745 (the same removals) |
| Activation Taylor, per parameter | 3.868 | 4.433 (+0.565 ± 0.050) | – |

<!-- end -->

<!-- removals -->

| Ranking | Offered | Removals | Addition | Other | Branches half removed | Smaller by | Time |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Trial removal, per parameter | Addition groups | 8 | 8 | 0 | 0 | 10.0% | 1.0× |
| Trial removal, per parameter | Transform and custom groups | 14 | 0 | 14 | 0 | 10.0% | 3.0× |
| Trial removal, per parameter | Free choice | 8 | 8 | 0 | 0 | 10.0% | 3.0× |
| Activation Taylor, per parameter | Addition groups | 7 | 7 | 0 | 0 | 10.0% | 1.0× |
| Activation Taylor, per parameter | Transform and custom groups | 8 | 0 | 8 | 8 | 10.7% | 4.5× |

<!-- end -->

- **Free choice** made the same 10 removals as addition groups alone.
- **Transform and custom groups under trial removal:** the last group of a branch, then its first, 8 times; the 17th removal began a ninth branch. The second removal leaves the block computing `x`, and in 7 of the 8 pairs the held-out loss fell with it.
- **The same under activation Taylor:** never both groups of a branch; 8 MLP branches lost one each.
- **Time** until 10% smaller, in the last column, as a multiple of that with addition groups: offering transform and custom groups made trial removal three times as slow.

![Two panels, one per ranking: the loss of Qwen3-0.6B while it shrinks, for addition groups, transform and custom groups, and a free choice.](../../../../public/benchmarks/figures/whole-branch-vs-parts-steps.svg)

## Found on the way

- **Channel pairs.** The library chooses channels as a set up to 2²⁰ channel pairs, fewer than these MLPs need, so by default it chooses theirs one by one. This file lifts the limit for its runs.
- **`o_proj` alone hides later addition groups.** After an attention's `o_proj` goes alone, no addition group is offered from that block to the end of the model until the rest of that branch is gone (`pruner.addition_diagnostics`: unknown replacement tensor contract). Free choice took only addition groups, so this did not affect the results.
- **An activation called as a function belongs to neither group.** With `x.relu()` between the two layers, removing both leaves `x + relu(x)`, not `x`. With an activation module, as in torchvision and in these language models, the second one goes as a full branch.
- **The norm stays.** With the last group first, the norm weight before the branch stays in the model: 1,024 numbers per branch in Qwen3-0.6B.

## Limits

- **No fine-tuning.** The pruned models are compared as they are.
- **Step by step on one model.** Only Qwen3-0.6B, with one run per ranking and kind of group.

## Run it

From the repository root:

```bash
python -m pip install -e ".[vision,llm]"
python examples/llms/whole_branch_vs_parts.py
python examples/llms/whole_branch_vs_parts.py --report --write
```

- **12 runs**, one JSON file each below `outputs/benchmarks/whole_branch_vs_parts/`. A finished run is skipped, so a stopped call goes on where it stopped. `--list` names the runs; a name given as an argument picks the runs that contain it.
- **`--report --write`** puts the runs into [`whole_branch_vs_parts.json`](../../../../public/benchmarks/results/whole_branch_vs_parts.json), and the tables and figures into this page.
- **Downloads:** ResNet-18's weights, 47 MB, beyond what the scripts of `llms/` and `cnns/` fetch.
- **Recorded** on one GPU with PyTorch 2.10.0, torchvision 0.25.0, Transformers 5.4.0 and Torch-Pruning 1.5.2, on 17 and 18 December 2026. Checkpoints: Qwen/Qwen3-0.6B at revision c1899de289a0, Qwen/Qwen2.5-0.5B at 060db6499f32, and torchvision's `ResNet18_Weights.IMAGENET1K_V1`. The commit in the data file is from the private development before the first release, so this repository does not have it.
