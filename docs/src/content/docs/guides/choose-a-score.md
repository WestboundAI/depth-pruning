---
title: Choose a score
---

An importance method gives each group a score, and the group with the lowest score goes first. In the code, a method is a *scorer*.

## Recommended

**Trial removal for groups, activation Taylor for channels.** In the [benchmarks](../benchmarks/index.md), trial removal per parameter retained the most quality on average in each category. For this classifier, supply a reusable list of `(images, labels)` batches as `calibration_data` and define [`forward_fn`](calibration.md#activation-taylor) for the channel scorer.

```python
import torch
import depth_pruning as dp
from depth_pruning.pruning.importance.depth_scorers.trial import (
    TrialRemovalImportance,
)


def accuracy(model):  # your metric: above zero, higher is better
    hits = torch.cat([model(images).argmax(1) == labels
                      for images, labels in calibration_data])
    return hits.float().mean().item()


pruner = dp.DepthPruner(
    model, x, excluded={"head"},
    depth_importance=TrialRemovalImportance(accuracy),  # groups
    width_importance=dp.WidthActivationImportance(),    # channels
)
for _ in range(3):
    pruner.calibrate_width(forward_fn)  # measures the channels
    pruner.step()  # tries the groups and removes the best
```

**Why the examples may choose a different group.** The code above divides the change in log accuracy by the number of parameters removed. The `main.py` of every example passes `cost=None` and [ranks by the metric alone](../reference/scorers.md#trial-removal).

## Which one fits?

| You have | Take |
|---|---|
| A metric, and time to measure it for every group | Trial removal |
| A large model or little time | Activation Taylor. For language and speech models, divide it by the parameters |
| No data | Weight magnitude, to see whether the model can be pruned at all |

The default is weight Taylor, for the groups and for the channels. It needs a backward pass before each ranking and [often does little better than chance](../benchmarks/importance-methods.md#at-a-glance), so pass scorers of your own choice for both.

## All methods

| Method | What it asks | What it needs |
|---|---|---|
| [Trial removal](../reference/scorers.md#trial-removal) | How good is the model without the group? | Your metric, measured once for each trial |
| [Activation Taylor](../reference/scorers.md#activation-taylor) | How much would the loss change without the group? | Forward and backward passes |
| [Angular distance](../reference/scorers.md#angular-distance) | How far does the group turn its input? | Forward passes. Width-preserving addition groups or custom groups directly feeding a sum. Vectors and token sequences only |
| [Weight Taylor](../reference/scorers.md#weight-scores) | How much would the loss change without the weights? | A backward pass |
| [Weight magnitude](../reference/scorers.md#weight-scores) | How large are the weights? | Nothing |
| [Per parameter](../reference/scorers.md#score-per-parameter) | One of the above, for each parameter that goes | What that method needs |

[Calibration](calibration.md) shows the code that measures them.

## Two choices, two scorers

- **`depth_importance`** ranks the groups.
- **`width_importance`** chooses channels when a removal narrows a layer. `dp.WidthActivationImportance()` retained the most quality in the [comparison](../benchmarks/channels.md). If you leave it out, weight Taylor chooses the channels and [needs a backward pass](calibration.md#what-to-run), even with trial removal.

To write your own method, start with [Write your own](../reference/scorers.md#write-your-own).
