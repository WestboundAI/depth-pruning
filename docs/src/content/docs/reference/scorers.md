---
title: Scorers
---

Every scorer with its options. [Choose a score](../guides/choose-a-score.md) helps you pick one, and [Calibration](../guides/calibration.md) says what to run before each ranking.

## For groups

Pass one of these as `depth_importance`:

<!-- names: AggregateDepthImportance DepthActivationImportance DepthAngularImportance TrialRemovalImportance PerCostImportance -->

| Name | What it is |
|---|---|
| [`AggregateDepthImportance()`](../../../../../depth_pruning/pruning/importance/depth_scorers/aggregate.py) | Sum weight importance over the modules a group deletes and the channels a bypass or an addition trims. |
| [`DepthActivationImportance()`](../../../../../depth_pruning/pruning/importance/depth_scorers/activation.py) | Estimate the first-order change in loss from bypassing a group and trimming channels. |
| [`DepthAngularImportance()`](../../../../../depth_pruning/pruning/importance/depth_scorers/angular.py) | Rank groups by the angle between a residual output and its replacement. |
| [`TrialRemovalImportance(metric)`](../../../../../depth_pruning/pruning/importance/depth_scorers/trial.py) | Measure the change in task quality by temporarily removing candidate groups. |
| [`PerCostImportance(scorer)`](../../../../../depth_pruning/pruning/importance/depth_scorers/per_cost.py) | Divide a depth score by the reduction in parameters or another measured cost. |

<!-- end -->

The last two are not in `dp`. Import them from the file that their name links to.

## For channels

Pass one of these as `width_importance`:

<!-- names: WidthActivationImportance -->

| Name | What it is |
|---|---|
| [`WidthActivationImportance()`](../../../../../depth_pruning/pruning/importance/width_scorers/activation.py) | Score channels using activations and their loss gradients over calibration data. |

<!-- end -->

You can also pass a Torch-Pruning channel scorer, such as `tp.importance.GroupMagnitudeImportance(p=2, group_reduction="sum", normalizer=None)`. The default is weight Taylor.

## Weight scores

`AggregateDepthImportance(scorer)` adds up what `scorer` gives to the weights that a removal deletes. Trimmed channels in the layers next to it count too, except for a [full branch](#activation-taylor), which counts only its own layers.

| Score | `scorer` |
|---|---|
| Weight Taylor | None given, the default |
| Weight magnitude | `tp.importance.GroupMagnitudeImportance(p=2, group_reduction="sum", normalizer=None)` |

It does not score removals that trim attention heads. The activation scorers do.

## Activation Taylor

`DepthActivationImportance` estimates how much the loss changes when a group goes: the difference between what enters the group and what leaves it, times the gradient. The trimmed channels count too. `WidthActivationImportance` chooses those channels, for this scorer and for trial removal.

**Channels are chosen as a set.** The benchmarks call this the [aligned choice](../benchmarks/channels.md). The channels that stay move into the places of the narrower side, in order. The scorer keeps the set that costs least in its new places, and counts what the dropped channels leave behind. The prune removes exactly the channels that were scored.

![A layer that turns six channels into four is removed, so two of the six have to go. Scored one by one, the two lowest scores go, and the other four cost 19 at the inputs of the next layer. Chosen as a set, three channels can reach each input. Dynamic programming finds the cheapest path through them: b, c, d and f, which cost 6.](../../../../../assets/channel-choice/channel-choice.gif)

In the animation, the narrower side is the next layer with its four inputs:

1. **Costs.** At an input, a channel costs its difference to what the next layer used to read there, times the gradient. Here every gradient is 1, so a cost is a number of squares. Nothing else reads the channels, so dropping one costs nothing more.
2. **Paths.** A prune deletes channels and never reorders them. So a choice is a path: one channel per input, each one later than the one before. From 256 to 128 channels, there are more than 10⁷⁵ paths.
3. **Totals.** Dynamic programming goes input by input, and each channel keeps only the cheapest way that leads to it. The cheapest total at the last input leads back to the best set.

**One by one instead,** the lowest first:

- for attention heads and other declared units, and under Torch-Pruning scorers
- above 2²⁰ pairs of channels, such as a layer from 3,072 to 1,024
- in a sum where a grouped convolution ties channels together, or where the cheapest set would leave a layer empty

**Full branches.** A transform group can span a branch that ends in a sum, product or concatenation. The scoring point depends on how the branch joins the model.

| The branch is | Scored at |
|---|---|
| Added or concatenated | Its input |
| Multiplied | Its output, as the change to the 1 that takes its place |
| Only scaled by a number, as in `x + 0.2 * branch(x)` | Both sides, because its input takes the place of its output |

A custom group that feeds a sum directly is scored at the sum, like an addition group.

**`multivariable`** says how the terms of one channel are added within a sample. Give both scorers the same value.

| Value | Terms of one channel |
|---|---|
| `False`, the default | Absolute values, then the sum over positions |
| `True` | The sum over positions, then its absolute value |

Neither is better on [every detector](../benchmarks/yolo.md#two-kernels-of-activation-taylor). The choice of channels adds values with their sign in both cases, because that [kept more accuracy](../benchmarks/channels.md#signed-sums-or-absolute-values). So with the default, the chosen set is not always the one with the lowest score.

## Angular distance

`DepthAngularImportance` measures the angle between a residual output and its replacement. It supports width-preserving addition groups and custom groups that feed directly into a sum. The two shapes must match. It accepts vectors and batches of vectors or token sequences, using only the last token of each sequence. It does not score 4D image tensors.

## Trial removal

`TrialRemovalImportance(metric)` removes each group, measures `metric(model)` and puts the group back. [Choose a score](../guides/choose-a-score.md#recommended) has an example.

- **`metric`** returns a number above zero, higher is better: accuracy, mAP or `exp(-loss)`. It runs in evaluation mode without gradients. Use data that your final evaluation never sees.
- **The score** is `log(before / after)`, divided by the parameters that go. Groups that leave less than half of what the best one leaves rank behind all others.
- **`cost`** divides by something else, such as a count of MACs. `cost=None` divides by nothing, so the group whose removal keeps the most of the metric goes first.
- **`shortlist`** limits later rankings. The first ranking tries every eligible group. By default, later rankings try the previous top 12, other groups in the affected layer and new groups. Set `shortlist=None` to try every group each time.
- **Cached trials.** If you update weights between rankings, call `pruner.invalidate_selections()` before ranking again.
- **Time:** one measurement for the model as it is, and one for each trial.

## Score per parameter

`PerCostImportance(scorer)` divides the score of another scorer by the parameters that go, so a large group can go before a small one with a lower score:

```python
import depth_pruning as dp
from depth_pruning.pruning.importance.depth_scorers.per_cost import (
    PerCostImportance,
)

channels = dp.WidthActivationImportance()
taylor = dp.DepthActivationImportance(width_scorer=channels)
pruner = dp.DepthPruner(
    model, x, excluded={"head"},
    depth_importance=PerCostImportance(taylor),
    width_importance=channels,
)
pruner.calibrate(forward_fn)
pruner.step()
```

The inner scorer determines calibration, channel selection and supported groups. With `PerCostImportance`, `cost=None` divides by the number of parameters removed. With `TrialRemovalImportance`, `cost=None` disables normalization.

## Write your own

A scorer for groups is one class with one method:

```python
class FewestWeights(dp.DepthImportance):
    """The smallest group goes first."""

    supports_addition_groups = True

    def score_group(self, group):
        modules = group.pruner.name_to_module
        weights = {weight for name in group.root_spec.member_names
                   for weight in modules[name].parameters()}
        return sum(weight.numel() for weight in weights)
```

- **`supports_addition_groups`** says that it can score addition groups. Without it, pass `residual_groups=False`. `supports_addition_width` says the same for those that change the width.
- **To score all groups at once**, set `scores_in_batch = True` and implement `score_groups(self, groups)`. The abstract method `score_group(self, group)` is still required. A batch scorer can try removals with `group.trial(measure)`.
- **For a group that it cannot score,** return `dp.unscorable(group, self, "what it is")`, which keeps the reason.
- **More examples:** the [last layer first and the random order](../../../../../examples/common/scores.py) of the benchmarks.

<!-- names: DepthImportance BaseActivationDepthImportance MeasurementRequirements WidthImportance CalibratedWidthImportance unscorable -->

| Name | What it is |
|---|---|
| [`DepthImportance`](../../../../../depth_pruning/pruning/importance/interface.py) | Base class for scorers that rank whole pruning groups. |
| [`BaseActivationDepthImportance`](../../../../../depth_pruning/pruning/importance/calibrated_base.py) | Base class for depth scorers that measure activations during calibration. |
| [`MeasurementRequirements()`](../../../../../depth_pruning/pruning/importance/interface.py) | Activations and gradients needed to score one group during calibration. |
| [`WidthImportance`](../../../../../depth_pruning/pruning/importance/interface.py) | Interface for scoring the channels of a Torch-Pruning dependency group. |
| [`CalibratedWidthImportance`](../../../../../depth_pruning/pruning/importance/calibrated_base.py) | Base class for channel scorers that use measurements from the current graph. |
| [`unscorable(group, scorer, what)`](../../../../../depth_pruning/pruning/importance/interface.py) | Record why `scorer` cannot score `group` and return infinite importance. |

<!-- end -->

These are the parts of the weight scores:

<!-- names: score_d score_cascade_per_channel make_pruning_aware_importance -->

| Name | What it does |
|---|---|
| [`score_d(scorer, rs)`](../../../../../depth_pruning/pruning/importance/depth_scorers/weight_terms.py) | Score the weights deleted with a root and its coupled operations, `imp(D)`. |
| [`score_cascade_per_channel(scorer, group_or_items, high)`](../../../../../depth_pruning/pruning/importance/width_scorers/terms.py) | Score each of the first `high` channels of a dependency group with a Torch-Pruning scorer. |
| [`make_pruning_aware_importance(base_scorer, pruner)`](../../../../../depth_pruning/pruning/importance/width_scorers/tp_adapter/wrap.py) | Extend a Torch-Pruning scorer to the pruner's declared width units and to RMSNorm. |

<!-- end -->
