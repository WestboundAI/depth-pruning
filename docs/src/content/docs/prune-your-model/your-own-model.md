---
title: Your own model
---

Find the groups your model can lose, then rank and remove them one at a time.

## 1. Name the layers that stay

```python
import depth_pruning as dp

# model is your network, and x an example input.
# Both are on the device that you want to use.
pruner = dp.DepthPruner(model, x, excluded={"head"})
```

**Exclude the output layer by its actual name.** For example, use `excluded={"fc"}` for torchvision's ResNet-18. Removing its classifier leaves 512 features instead of 1,000 class scores.

The pruner traces in evaluation mode. Use `pruner.model` from now on. It shares layers with the original model, so pruning can change both.

| `excluded=` | What stays |
|---|---|
| `{"head"}` | Every module with `head` as a whole part of its name, such as `model.head`, and everything inside it. Not `head2` |
| `{"layer1.0"}` | The same for a longer piece of the name |
| `{model.conv1}` | Only this layer. The name `"conv1"` would also keep every block's `conv1` |

To keep a container and its children, use its name, for example `excluded={"classifier"}`. Passing the container object can leave the children eligible for removal.

Convolutions that change the image size, such as those with stride 2, cannot be removed on their own.

## 2. Describe the inputs and the output

| The model takes or returns | Write |
|---|---|
| Several inputs | `DepthPruner(model, (x, y))` |
| Keyword inputs | `DepthPruner(model, x, example_kwargs={"mask": mask})` |
| One dictionary or other structure | `DepthPruner(model, (batch,))` |
| A structured output | `DepthPruner(model, x, output_transform=lambda out: out.logits)` |

By default, Depth Pruning tries `torch.fx` first. If that fails, or if the traced model gives another output on your example, it falls back to `torch.export`. To use `torch.export` directly for a Hugging Face language model, pass `DynamoGraphBuilder`:

```python
pruner = dp.DepthPruner(
    language_model, input_ids, excluded={"lm_head", "embed_tokens"},
    output_transform=lambda out: out.logits,
    graph_builder_cls=dp.DynamoGraphBuilder,
)
```

- **`output_transform`** selects logits for tracing. Export can include that selection in `pruner.model`. Symbolic tracing preserves the original return structure. Check the result before writing the loss.
- **`input_ids`** should include at least two sequences of at least two tokens each if both dimensions need to vary. `torch.export` fixes dimensions of size one. For multiple inputs or keyword arguments, [specify `dynamic_shapes`](../reference/troubleshooting.md#guard-failed) if sizes need to vary.

If the model cannot be traced, `DepthPruner` stops with a [`TracingError`](../reference/troubleshooting.md#tracingerror).

## 3. Look at the groups

Inspect the candidates before you choose a scorer or prepare calibration data.

```python
for group in dp.discover_pruning_groups(pruner):
    print(group.label)

# Show rejected addition candidates and their reasons.
for rejection in pruner.addition_diagnostics:
    print(rejection.node, rejection.reason)
```

| You see | Do |
|---|---|
| The output layer, or another layer that must stay | Add it to `excluded` |
| No addition groups (`addition[…]`), although the model has residual branches | Pass `graph_builder_cls=dp.DynamoGraphBuilder` |
| No groups at all, with both tracers | Nothing in this model can go, and `step()` does nothing. An `nn.LSTM`, for example, is not a group |
| Only addition groups, and you want single layers (transform groups) | Pass `residual_groups=False` |
| Query, key and value projections one by one | Declare them as one [custom root](../guides/custom-roots.md) |
| A layer is missing | See [Troubleshooting](../reference/troubleshooting.md#a-layer-is-not-in-the-list) |

## 4. Rank and remove

Use [activation Taylor](../guides/choose-a-score.md) to rank groups and choose channels. Define [`forward_fn`](../guides/calibration.md#activation-taylor) for your task, then remove up to three groups.

```python
import math

channels = dp.WidthActivationImportance()
taylor = dp.DepthActivationImportance(width_scorer=channels)
pruner.set_importance(taylor, channels)

for _ in range(3):
    pruner.calibrate(forward_fn)
    ranked = pruner.get_pruning_groups()
    if not ranked:
        break
    if not math.isfinite(ranked[0].importance):
        print(ranked[0].group.unsupported_reason)
        break
    print("removing", ranked[0].group.label)
    pruner.step(groups=ranked)
```

The lowest score comes first. If it is infinite, no remaining group has a usable score. See [Troubleshooting](../reference/troubleshooting.md#cannot-prune-an-unscored-group) for the causes.

After the last removal, [fine-tune and save](../guides/fine-tune-and-save.md) `pruner.model`.
