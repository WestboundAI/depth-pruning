---
title: Calibration
---

Prepare the measurements your scorers need before calling `get_pruning_groups()` or letting `step()` rank the groups.

## What to run

Look up the group scorer first. If a candidate must narrow a layer, also check the [channel scorer](choose-a-score.md#two-choices-two-scorers).

| Scorer | Before each ranking |
|---|---|
| Weight Taylor, the default for both | [A backward pass](#weight-taylor) |
| Activation Taylor for the groups, or for both with a shared channel scorer | [`calibrate(forward_fn)`](#activation-taylor) |
| Activation Taylor for the channels only | [`calibrate_width(forward_fn)`](#only-the-channels) |
| Angular distance | [`calibrate(forward_fn)`](#angular-distance), forward only. It supports width-preserving addition groups and custom groups that feed a sum directly |
| Weight magnitude, trial removal | No separate measurements for this scorer |

**Without `width_importance`, weight Taylor chooses the channels.** Even with trial removal, run a backward pass if a candidate needs a channel selection. If the group scorer also needs `calibrate()`, run the backward pass first.

**Measure again after each removal.** An edit changes the scores and makes a calibration invalid. Pass `groups=ranked` to `step()` to reuse a ranking on the same graph.

**Missing measurements stop the ranking.** The `ValueError` tells you what to run. If some layers are frozen or the loss does not reach them, check [which layers to exclude](../reference/troubleshooting.md#the-depth-scorer-reads-weight-gradients-and-some-are-missing).

## Weight Taylor

```python
import torch.nn.functional as F
import depth_pruning as dp

# model is your network, x an example input,
# and calibration_data a list of (images, labels).
pruner = dp.DepthPruner(model, x, excluded={"head"})
for _ in range(2):
    pruner.model.zero_grad()
    for images, labels in calibration_data:
        F.cross_entropy(pruner.model(images), labels).backward()
    pruner.step()
```

Clear the gradients first. Otherwise those of the larger model still count.

## Activation Taylor

Pass the same `channels` object to `DepthActivationImportance` and `DepthPruner` so that one call to `calibrate()` measures both. Use this `forward_fn` for a classifier.

```python
import torch.nn.functional as F
import depth_pruning as dp


def forward_fn(model):
    for images, labels in calibration_data:
        images = images.detach().requires_grad_()
        F.cross_entropy(model(images), labels).backward()


channels = dp.WidthActivationImportance()
taylor = dp.DepthActivationImportance(width_scorer=channels)
pruner = dp.DepthPruner(
    model, x, excluded={"head"},
    depth_importance=taylor, width_importance=channels,
)
for _ in range(2):
    pruner.calibrate(forward_fn)
    pruner.step()
```

`forward_fn` runs your data through the model that it is given:

- **The images require gradients,** because calibration turns off those of the parameters.
- **It starts at the first batch every time.** Calibration calls it twice when channels must be chosen.
- **It uses the loss of your task,** because the scores estimate how much that loss changes.

Calibration runs in evaluation mode and restores the previous mode and gradients afterwards.

### Token IDs

Token IDs cannot require gradients. Let the gradients start at the embedding:

```python
def forward_fn(model):
    model.get_submodule("model.embed_tokens").requires_grad_()
    for input_ids in calibration_tokens:
        logits = model(input_ids)[:, :-1].flatten(0, 1)
        labels = input_ids[:, 1:].flatten()
        F.cross_entropy(logits, labels).backward()
```

The [runner of the language models](../../../../../examples/llms/runner.py) is a complete example.

## Only the channels

`pruner.calibrate_width(forward_fn)` measures the channels alone, with the same `forward_fn`. Use it when activation Taylor chooses the channels and another score ranks the groups, as in [Choose a score](choose-a-score.md#recommended).

The gradients of this pass do not stay on the weights, so weight Taylor still needs [a backward pass](#weight-taylor) of its own.

## Angular distance

It reads no gradients, so `forward_fn` only runs the model. It works on token sequences and vectors, not on images:

```python
def forward_fn(model):
    for input_ids in calibration_tokens:
        model(input_ids)


pruner = dp.DepthPruner(
    language_model, input_ids, excluded={"lm_head", "embed_tokens"},
    output_transform=lambda out: out.logits,
    graph_builder_cls=dp.DynamoGraphBuilder,
    depth_importance=dp.DepthAngularImportance(),
)
for _ in range(2):
    pruner.calibrate(forward_fn)
    pruner.step()
```

## How much data?

The [benchmarks](../benchmarks/importance-methods.md#by-model-type) use 512 images for classifiers, 128 images for detectors, 16 sequences of 512 tokens for language models and 64 utterances for speech. Keep this data apart from the data that you report results on.
