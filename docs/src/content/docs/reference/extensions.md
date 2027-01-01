---
title: Extensions
---

Everything for teaching the library about modules, sums and channels of your own. For a new score, see [Scorers](scorers.md#write-your-own).

## Custom roots

Modules that go together as one group. The [guide](../guides/custom-roots.md) explains them, and `depth_pruning.custom` holds them.

<!-- names: CustomRoot CustomRootSpec HeadUnit HeadScorer -->

| Name | What it is |
|---|---|
| [`CustomRoot(name, members)`](../../../../../depth_pruning/custom/declaration.py) | Declare modules to prune together and the unit to use for width edits. |
| [`CustomRootSpec(pruner, match, unit, module_region)`](../../../../../depth_pruning/custom/root.py) | One match of a custom-root declaration: its members, the unit that cuts them, and their region. |
| [`HeadUnit()`](../../../../../depth_pruning/custom/head_unit.py) | Whole KV groups: a key/value head and the query heads that share it. |
| [`HeadScorer`](../../../../../depth_pruning/custom/head_scorer.py) | The scorer of whole KV groups, the edits of `HeadUnit`. |

<!-- end -->

`custom_roots` takes any object with a method `bind(pruner)` that returns a `CustomRootBinding`:

<!-- names: CustomRootBinding CustomRootRejection -->

| Name | What it is |
|---|---|
| [`CustomRootBinding(name, kind, key)`](../../../../../depth_pruning/pruning/roots/base.py) | A custom-root declaration bound to one pruner: all that the core reads from it. |
| [`CustomRootRejection(name, members, reason)`](../../../../../depth_pruning/pruning/roots/base.py) | A declared match that discovery could not turn into a group: its declaration, members and the reason. |

<!-- end -->

## Width units

What one cut removes: single channels, whole heads, or a unit of your own. The guide [lists their hooks](../guides/custom-roots.md#units-and-scorers).

<!-- names: WidthUnit ChannelUnit UnitWidthPlan UnitScorer ChannelScorer -->

| Name | What it is |
|---|---|
| [`WidthUnit`](../../../../../depth_pruning/pruning/width/units.py) | Define which channels must be removed together in a declared group. |
| [`ChannelUnit`](../../../../../depth_pruning/pruning/width/units.py) | Remove individual channels using Torch-Pruning's dependency graph. |
| [`UnitWidthPlan`](../../../../../depth_pruning/pruning/width/plans.py) | A channel selection constrained by a declared unit, such as an attention head. |
| [`UnitScorer`](../../../../../depth_pruning/pruning/importance/width_scorers/unit_scorers.py) | Specify how to measure a width unit and include its cost in a group score. |
| [`ChannelScorer`](../../../../../depth_pruning/pruning/importance/width_scorers/unit_scorers.py) | Score individual channels when no declared unit controls the dependency group. |

<!-- end -->

## Addition policy

What the library should know about the sums in your model. Pass it as `addition_policy`.

<!-- names: AdditionPolicy AdditionGroupSpec -->

| Name | What it is |
|---|---|
| [`AdditionPolicy()`](../../../../../depth_pruning/graph/addition/policy.py) | Configure how a pruner recognizes sums and selects their replacements. |
| [`AdditionGroupSpec`](../../../../../depth_pruning/graph/addition/spec.py) | A validated addition group with the operations to remove and the value to retain. |

<!-- end -->

Each of its methods returns a new policy:

<!-- names: AdditionPolicy.standard AdditionPolicy.with_rule AdditionPolicy.with_operation AdditionPolicy.with_addition AdditionPolicy.with_override AdditionPolicy.with_boundary AdditionPolicy.with_channel_alignment -->

| Name | What it does |
|---|---|
| `standard()` | Start with the built-in addition rules. |
| `with_rule(rule)` | Add a rule that proposes a replacement for a sum. |
| `with_operation(adapter)` | Describe the shape and storage effects of a custom operation. |
| `with_addition(adapter)` | Recognize additional ways to express a sum. |
| `with_override(add_node, retained_node)` | Select the node whose value replaces `add_node` when the group is removed. |
| `with_boundary(add_node, end_node)` | Include operations through `end_node`, such as an activation after the sum. |
| `with_channel_alignment()` | Allow width-changing additions to be removed (the default), or keep them with `False`. |

<!-- end -->

**Example.** A block returns `self.conv3(x) + self.conv1(x)`. The library takes the 1×1 convolution for the shortcut, so the 3×3 one goes. This policy keeps the 3×3 one instead. `add` and `conv3` are names of nodes in `pruner.model.graph`:

```python
import depth_pruning as dp

policy = dp.AdditionPolicy.standard().with_override("add", "conv3")
pruner = dp.DepthPruner(
    model, images, excluded={"head"}, addition_policy=policy
)
for group in dp.discover_pruning_groups(pruner):
    print(group)
```

What a policy asks for passes the same checks as the library's own rules. `pruner.addition_diagnostics` lists the sums that failed, with the reason.

The [YOLO example](../../../../../examples/Yolov/utils/channel_splits.py) has a policy with rules of its own.

## Group kinds

How the library finds, scores and removes each kind of group. A kind of your own is a subclass of `RootSpec`.

<!-- names: RootSpec AdditionRootSpec TransformRootSpec PruneRegime detect_regime -->

| Name | What it is |
|---|---|
| [`RootSpec`](../../../../../depth_pruning/pruning/roots/base.py) | Define how to discover, score and remove one kind of pruning group. |
| [`AdditionRootSpec(pruner, spec)`](../../../../../depth_pruning/pruning/roots/addition.py) | A validated sum whose removable region can be replaced by a retained input. |
| [`TransformRootSpec(pruner, root_module)`](../../../../../depth_pruning/pruning/roots/transform.py) | A transform layer and the operations coupled to it, such as a following normalization. |
| [`PruneRegime`](../../../../../depth_pruning/pruning/regime.py) | How a group leaves the graph: as a full branch, through a bypass, or with its addition. |
| [`detect_regime(group)`](../../../../../depth_pruning/pruning/roots/base.py) | Return the removal strategy for `group` on the current graph. |

<!-- end -->

## Layer types

`DepthPruner` takes `transform_types`, `act_types` and `norm_types`. These are its defaults, and helpers that find such layers in a model:

| Name | What it is |
|---|---|
| `TORCH_TRANSFORM`, `TORCH_ACTIVATIONS`, `TORCH_NORMS` | The sets that `DepthPruner` uses |
| `TORCH_POOLING`, `TORCH_DROPOUT`, `TORCH_RESHAPE` | Sets of other layers |
| `TORCH_CONV`, `TORCH_LINEAR`, `TORCH_BATCHNORM`, `TORCH_LAYERNORM`, `TORCH_GROUPNORM`, `TORCH_INSTANCENORM`, `TORCH_RMSNORM`, `TORCH_EMBED`, `TORCH_PRELU`, `TORCH_LSTM`, `TORCH_MHA` | Single PyTorch types |

<!-- names: discover_activation_types discover_rmsnorm_types is_rmsnorm_type -->

| Name | What it does |
|---|---|
| [`discover_activation_types(model, act_types)`](../../../../../depth_pruning/_types.py) | The classes in `model` that are among `act_types`. |
| [`discover_rmsnorm_types(model)`](../../../../../depth_pruning/_types.py) | The RMSNorm classes in `model`. |
| [`is_rmsnorm_type(module_type)`](../../../../../depth_pruning/_types.py) | Whether a class is `nn.RMSNorm` or named like one, such as `LlamaRMSNorm`. |

<!-- end -->

## Torch-Pruning

How channels are cut in layers that Torch-Pruning does not know. Pass such pruners as `customized_pruners={MyLayer: dp.OperationPruner()}`.

<!-- names: OperationPruner RMSNormPruner DepGraphHelper DependencyDirection build_dep_graph_args build_merged_custom_pruners -->

| Name | What it is |
|---|---|
| [`OperationPruner()`](../../../../../depth_pruning/custom_pruners.py) | Stands in for modules without parameters, such as activations, in Torch-Pruning's dependency graph. |
| [`RMSNormPruner()`](../../../../../depth_pruning/custom_pruners.py) | Cuts the channels of RMSNorm modules, such as `nn.RMSNorm` and `LlamaRMSNorm`. |
| [`DepGraphHelper(pruner, module)`](../../../../../depth_pruning/graph/dependency.py) | The widths of one layer, and which side a removal narrows so that input and output match. |
| [`DependencyDirection`](../../../../../depth_pruning/graph/dependency.py) | Where a layer's channels are followed in the dependency graph: after its output or before its input. |
| [`build_dep_graph_args(model, example_inputs, act_types, norm_types)`](../../../../../depth_pruning/custom_pruners.py) | The arguments with which Torch-Pruning builds its dependency graph of `model`. |
| [`build_merged_custom_pruners(model, act_types, norm_types)`](../../../../../depth_pruning/custom_pruners.py) | The Torch-Pruning pruners for the layers of `model`: the library's own, and yours in place of them. |

<!-- end -->
