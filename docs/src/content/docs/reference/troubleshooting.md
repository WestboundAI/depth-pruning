---
title: Troubleshooting
---

Search for a phrase from the error message or the symptom you see.

## The depth scorer reads weight gradients, and some are missing

> Cannot rank 2 of the 8 groups: The depth scorer reads weight gradients, and some are missing; run a backward pass through pruner.model before ranking. A layer that is frozen, or that the loss does not reach, gets none. To rank the others, add to excluded: "layer1"

Weight Taylor, the default score, reads the gradients of the weights. Activation Taylor reads those of the activations, and its message says so. "The width scorer" means the one that chooses channels.

- **You ran no backward pass:** run one before each ranking, [for the weights](../guides/calibration.md#weight-taylor) or [in `forward_fn`](../guides/calibration.md#activation-taylor).
- **You ran one:** a layer is frozen, or your loss does not reach it. Build the pruner again with what the message lists, exactly as it is written there. The other groups are then ranked:

```python
pruner = dp.DepthPruner(model, x, excluded={"fc", "layer1"})
```

- **Frozen layers may go too:** [choose a score](../guides/choose-a-score.md) that does not read the gradients of the weights, for both `depth_importance` and `width_importance`. Weight magnitude and activation Taylor also rank frozen layers.

## The depth scorer is not calibrated for this graph

> Cannot rank …: The depth scorer is not calibrated for this graph; call pruner.calibrate(forward_fn)

Activation scores describe one version of the model, so they expire with every removal. "The width scorer" in the message means the one that chooses channels.

- Call what the message names before each ranking: [`calibrate` or `calibrate_width`](../guides/calibration.md#what-to-run).

## Cannot prune an unscored group

> Cannot prune an unscored group …

An unsupported group gets a score of `inf` and ranks last. Read `group.unsupported_reason` to see why:

- **`Cannot remove single channels at …`:** once they are gone, a later layer would read other channels than now, or `forward` would fail. The message names the call or the layer. The usual causes are channels picked by number (`y[:, 6:]`) or put in another order (`y.flip(1)`), a fixed size (`y.view(5, 12)`), and convolutions in groups. The library tries the calls on random numbers, so one that fails on these (`cannot be tried`) keeps its group too.
- **`Invalid boundary alignment or unsupported tensor layout`:** activation Taylor cannot match the channels before and after the group, for example around a `Linear` on channels-last images. [Trial removal](../guides/choose-a-score.md#recommended) can score it.
- **[Angular distance](scorers.md#angular-distance)** needs a residual connection with matching input and output shapes.

What to do:

- If the first score is infinite, stop or [change scorers](../guides/choose-a-score.md).
- If a batch includes an unscored group, `step()` rejects the entire batch before editing. Select only entries with finite scores or [rank again after each removal](../prune-your-model/your-own-model.md#4-rank-and-remove).

## InvalidWidthPlan

A removal would require a channel edit the pruner cannot perform safely. During ranking, the group gets `inf` and `group.unsupported_reason` explains why. Applying an invalid edit directly can raise `InvalidWidthPlan`.

Check which layer the message names. If channels must move together, declare a [width unit](../guides/custom-roots.md#declare). Otherwise, exclude that layer and rank again.

## element 0 of tensors does not require grad

> RuntimeError: element 0 of tensors does not require grad and does not have a grad_fn

Calibration turns off the gradients of the parameters, so they must start at the input.

- In `forward_fn`, call `requires_grad_()` on the [images](../guides/calibration.md#activation-taylor), or on the embedding for [token IDs](../guides/calibration.md#token-ids).

## TracingError

> Cannot trace the model to an FX graph

Neither tracer could follow the model. The message holds the reason of each. The one of `torch.export` names the line in your code.

- **An input is missing or has another form:** [describe the inputs](../prune-your-model/your-own-model.md#2-describe-the-inputs-and-the-output) as the model takes them.
- **`Found … DynamicCache … in output`:** the model returns more than one tensor. Pick one with `output_transform`, as in the same section.
- **`takes another way when 'mask' is None`:** for `torch.fx`, the example must give every optional input that `forward` checks. `torch.export` also traces the model without it, unless you pass `graph_builder_cls=dp.GraphBuilder`.
- **`does not reproduce the model`:** the traced model gave another output on the example. See [what a trace leaves out](#the-traced-model-behaves-differently).
- **An `if` that depends on values,** such as `if x.sum() > 0`, stops both. Write the model without it, or prune only the part before or after it:

```python
# features is what model.blocks takes. The last block stays,
# because the rest of the model reads its output.
pruner = dp.DepthPruner(
    model.blocks, features, excluded=set(model.blocks[-1].modules()),
)
model.blocks = pruner.model
```

Run the whole `model` inside `forward_fn` so the loss includes the layers after `model.blocks`.

## The traced model behaves differently

The pruner compares the traced model with yours on the example. Before pruning, compare them on other inputs too, in evaluation mode. A trace leaves out these parts of `forward`:

- **`torch.no_grad()` and `torch.autocast()` blocks,** with `torch.fx`. Layers in a `no_grad` block then get gradients. `graph_builder_cls=dp.DynamoGraphBuilder` keeps the blocks, but it prunes no layer inside them.
- **What runs only in training,** such as an extra output behind `if self.training`. Dropout and batch normalization still follow `pruner.model.train()`, except inside the blocks that `DynamoGraphBuilder` keeps.
- **What runs only under `torch.autocast` or only on another device,** such as an extra `detach()` behind an `if`. The trace follows the example. FP16 can take a branch that BF16 does not take. The tracer warns where it finds one, but it can miss one, so compare both models under FP16 before you use it.
- **What it keeps on the model,** such as `self.last = x`. Updates of a buffer stay with `graph_builder_cls=dp.DynamoGraphBuilder`.

## Guard failed

> Input violates the exported graph's shape constraints; … Guard failed: input_ids.size()[0] == 1

`torch.export` fixes dimensions of size one. Use at least two examples and, for token IDs, at least two tokens per sequence.

`Guard failed: mask is None` means that the example had no mask, so the traced model takes none. Give the example one.

Automatic shape inference applies to a single positional tensor. It allows a variable batch size for 4D floating-point images and variable batch and sequence lengths for 2D token IDs. For other inputs, pass an explicit `dynamic_shapes` specification to `DepthPruner`. If dynamic export fails, the tracer can fall back to fixed sizes. Check the traced model at the sizes you plan to use.

## Expected m1 and m2 to have the same dtype

> expected m1 and m2 to have the same dtype, but got: float != c10::BFloat16

> mat1 and mat2 must have the same dtype, but got Float and BFloat16

The weights got another number format after you made the pruner, for example with `pruner.model.to(torch.bfloat16)`. `torch.export`, which traces the language models, writes the first one into the graph.

- **For mixed precision,** keep the weights in float32 and run the model inside `torch.autocast`.
- **For weights in bfloat16,** load them that way, and then make the pruner. They save memory. Use them to prune and to measure, not to fine-tune: they round small updates away. At a learning rate of 2e-5, three quarters of the weights of Qwen3-0.6B do not move.

`Tensor device mismatch!` and `Tensor dtype mismatch!` have two causes:

- **Version 0.7.0** could not move a traced language model or run it inside `torch.autocast`. Update the library and make the pruner again.
- **A file from `torch.export.save`** can be tied to the device and the number format of its export. Export the model again where you use it.

## A CPU constant moved to the GPU

Both tracers can store a constant such as `torch.tensor([1., 2.], device="cpu")` as a buffer. Moving `pruner.model` to a GPU moves that buffer too, even before you save the model. An explicit `x.to("cpu")` still runs on the CPU.

If a value must stay on the CPU, pass it as an input and keep that input on the CPU when you move the model.

## StalePruningDecision

> …; rediscover · …; rank this group again

The model or the calibration has changed since the ranking, so the ranking no longer holds. Nothing was edited.

- Rank again with `pruner.get_pruning_groups()`, and pass the new entries to `step()`.

## PruningBatchError

> Pruning … failed after committing …

`step(n=…)` had already removed some groups when one failed. The earlier removals stay, and the failed one was undone.

- `error.committed_roots` names the groups that are gone, and `error.failed_root` the one that failed.
- Rank again before each removal: call `step()` in a loop instead of `step(n=3)`.

## A layer is not in the list

- **It is excluded.** A name in `excluded` matches any whole part of a name: `"0"` also keeps `blocks.0`. Use the module itself, as in `excluded={model.conv1}`.
- **It goes with something else.** An addition group claims the layers of its branch. `residual_groups=False` offers them one by one, as transform groups.
- **It changes the image size.** A convolution with stride 2 cannot be removed on its own.
- **Its sum was rejected.** `pruner.addition_diagnostics` says why. For `unknown replacement tensor contract` and `unregistered opaque module effects`, which are common in transformers, pass `graph_builder_cls=dp.DynamoGraphBuilder`.

## The output has another shape

The output layer was removed, or its channels were trimmed.

- [Name it in `excluded`](../prune-your-model/your-own-model.md#1-name-the-layers-that-stay).

## Its channels cannot be removed one at a time

> …: its channels cannot be removed one at a time. Its cascade reaches …, whose output channels a view splits into 4 × 16. Declare these modules in a custom root with a width unit that removes whole groups, or exclude ….

Channels of an attention layer belong to heads, and heads only go as a whole. The group ranks last with this reason. With activation Taylor, it can also be `Width frontier has incomplete or ambiguous channel mappings`.

- Declare the projections as one custom root with [`HeadUnit()`](../guides/custom-roots.md#declare).
- Or name the layer in `excluded`.

## The dependency graph does not map channels one to one

> The channel cascade reaches index 31 of …, which has 16 channels: the dependency graph does not map channels one to one on the way there.

The model hands all its attention heads to one PyTorch call that shares keys and values between them, so single heads cannot be followed through it. The group ranks last with this reason.

- Load the model with `attn_implementation="eager"`. On a Mac, [newer versions](../get-started/installation.md#tested-versions) need it.
- Or remove the attention's addition group, which works either way.

## Ranking never ends and memory grows

Torch-Pruning does not return when it follows a layer that makes query, key and value at once, such as `qkv` in YOLO11, on its own.

- For YOLO, build the pruner as the [example](../../../../../examples/Yolov/README.md) does. Its attention goes as one addition group.
- For other models, name that layer in `excluded`, as in `excluded={"qkv"}`.

## Quality drops fast

- **Look for the output layer.** If it went, the output can keep its shape, but the layer before it has only one channel left for each class. [Name it in `excluded`](../prune-your-model/your-own-model.md#1-name-the-layers-that-stay).
- **Rank again** before every removal.
- **Use a better score.** [Trial removal](../guides/choose-a-score.md) measures the damage instead of estimating it.
- **Fine-tune.** Pruning costs quality, and [most models have little to spare](../benchmarks/importance-methods.md#at-a-glance).
