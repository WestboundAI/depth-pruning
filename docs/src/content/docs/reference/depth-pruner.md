---
title: DepthPruner
---

The class that does the work ([source](../../../../../depth_pruning/pruner.py)), and the groups, tracers and errors around it.

```python
import depth_pruning as dp

pruner = dp.DepthPruner(model, x, excluded={"head"})
loss_fn(pruner.model(images), labels).backward()

ranked = pruner.get_pruning_groups()  # the weakest first
pruner.step(groups=ranked)  # removes the first one
smaller = pruner.model
```

## Arguments

<!-- arguments: DepthPruner -->

| Argument | Meaning |
|---|---|
| `model` | Model to trace in evaluation mode. The traced model also starts in evaluation mode. |
| `example_inputs` | A tensor, a list or tuple of positional arguments, or a dictionary of keyword arguments. Wrap one structured argument in a tuple, as in `(batch,)`. |
| `example_kwargs` | Explicit keyword arguments. When supplied, a dictionary in `example_inputs` is a positional argument. |
| `output_transform` | Select a tensor from structured output, for example `lambda out: out.logits`. Symbolic tracing preserves the full return value. Export can include this selection in the traced model. |
| `customized_pruners` | Torch-Pruning handlers keyed by layer type. |
| `customized_act` | Extra activation types to add to `act_types`. |
| `transform_types` | Layer types eligible to start a transform group. Defaults to linear layers and convolutions. |
| `act_types` | Activations to group with their layer. Defaults to PyTorch activations and those of Transformers if imported. |
| `norm_types` | Normalizations to group with their layer. Defaults to PyTorch types. The model's RMSNorm classes are always included. |
| `excluded` | Layers to keep. A string matches whole path components, so `"head"` covers `model.head.fc` but skips `head2`. Use a name for a container or a module instance for a single layer. Include the output layer to preserve its interface. |
| `custom_roots` | Declarations of modules to prune as a group. |
| `depth_importance` | Scorer for whole groups. The default weight Taylor scorer requires a backward pass before ranking. |
| `width_importance` | Scorer for channels when a removal narrows a layer. Defaults independently to weight Taylor, which also needs weight gradients. |
| `graph_builder_cls` | Tracer to use. By default, try `torch.fx.symbolic_trace` and fall back to `torch.export` on failure. Pass `DynamoGraphBuilder` to use export directly. |
| `dynamic_shapes` | Shape specification for `torch.export`. For one positional tensor, export can vary batch size for 4D floating point images and both dimensions for 2D token IDs. Other inputs default to fixed sizes. A size of one stays fixed. Pass `False` to fix all dimensions. |
| `residual_groups=True` | Discover addition groups before custom and transform groups. Set to `False` to skip addition groups. |
| `addition_policy` | Rules for interpreting sums and choosing which operand to keep. Defaults to `AdditionPolicy.standard()`. |

<!-- end -->

## Methods

<!-- names: DepthPruner.get_pruning_groups DepthPruner.step DepthPruner.calibrate DepthPruner.calibrate_width DepthPruner.set_importance DepthPruner.invalidate_selections DepthPruner.measure -->

| Name | What it does |
|---|---|
| `get_pruning_groups()` | Return groups in ascending order of importance. |
| `step()` | Remove up to `n` groups in ranking order or in the supplied order. |
| `calibrate(forward_fn)` | Run the depth scorer's calibration on the current graph. |
| `calibrate_width(forward_fn)` | Calibrate the width scorer separately and discard prior channel selections. |
| `set_importance()` | Swap the depth scorer, the width scorer, or both. |
| `invalidate_selections()` | Forget the channels that the last ranking chose. |
| `measure(fn)` | Return `fn(model)` in evaluation mode with gradients disabled. |

<!-- end -->

- **`step(n=3)`** removes up to three groups from one ranking. With no groups it does nothing. If any selected score is infinite, it [rejects the batch](troubleshooting.md#cannot-prune-an-unscored-group) before the first edit.
- **`step(groups=chosen, n=len(chosen))`** removes the groups that you picked from `get_pruning_groups()`.
- **`step()` returns nothing.** Read `group.label` before the edit and [rank again](../prune-your-model/your-own-model.md#4-rank-and-remove) after each removal.
- **`calibrate` and `calibrate_width`** are explained in [Calibration](../guides/calibration.md).

## Attributes

| Name | What it is |
|---|---|
| `model` | The traced model. Every removal edits it |
| `addition_diagnostics` | Rejected addition candidates with their `node` and `reason`. Sums around smaller groups can be omitted |
| `custom_root_diagnostics` | Rejected custom roots with their `members` and `reason` |
| `width_calibrated` | True if width calibration is current or unnecessary. It does not check weight gradients |
| `graph_version` | Graph revision, restored on rollback |
| `state_key` | Cache key for graph, calibration and channel selection. Call `invalidate_selections()` after external changes to weights or gradients |
| `dep_graph` | Torch-Pruning's dependency graph of `model` |

## Groups

<!-- names: ScoredGroup PruningGroup PruningDecision discover_pruning_groups score_pruning_groups collect_pruning_groups -->

| Name | What it is |
|---|---|
| [`ScoredGroup(importance, group)`](../../../../../depth_pruning/pruning/collection.py) | A pruning group paired with its importance score. |
| [`PruningGroup(pruner, root_spec)`](../../../../../depth_pruning/pruning/group.py) | A set of operations removed together in a single transaction. |
| [`PruningDecision`](../../../../../depth_pruning/pruning/decision.py) | A ranked edit with its root, graph region, channel choices and calibration revision. |
| [`discover_pruning_groups(pruner)`](../../../../../depth_pruning/pruning/collection.py) | List candidate groups without scoring them or selecting channels. |
| [`score_pruning_groups(groups, scorer)`](../../../../../depth_pruning/pruning/collection.py) | Rank copies of `groups` by increasing importance and record their channel selections. |
| [`collect_pruning_groups(pruner, depth_importance=...)`](../../../../../depth_pruning/pruning/collection.py) | Discover and rank groups with the supplied depth scorer. |

<!-- end -->

`str(group)` lists everything that goes with a group. A group also has:

<!-- names: PruningGroup.label PruningGroup.is_dimension_changing PruningGroup.decision PruningGroup.trial PruningGroup.prune PruningGroup.replay -->

| Name | What it is |
|---|---|
| `label` | Short human-readable name for logs and rankings. |
| `is_dimension_changing` | Whether the group's input and output differ in width, so that its removal trims channels. |
| `decision` | Removal decision captured during scoring, or `None` if none was recorded. |
| `trial(measure)` | Measure the model with this group removed, then restore it. |
| `prune()` | Remove this group as it was ranked, or undo the edit if it fails. |
| `replay(record)` | Adopt a saved `PruningDecision.to_record` as this group's decision. |

<!-- end -->

- **`unsupported_reason`** explains an infinite score or failed trial. Missing gradients or calibration instead raise `ValueError` during ranking. See [Calibration](../guides/calibration.md#what-to-run).
- **To save a decision** about an addition group that trims channels, keep `group.decision.to_record()` as JSON. On a fresh trace of the same model, `group.replay(record)` takes it over, or raises `ValueError` if the removal would no longer be the same.

## Tracers

<!-- names: GraphBuilder DynamoGraphBuilder -->

| Name | What it is |
|---|---|
| [`GraphBuilder`](../../../../../depth_pruning/graph/graph_builder.py) | Trace with `torch.fx.symbolic_trace` and maintain the graph across pruning steps. |
| [`DynamoGraphBuilder`](../../../../../depth_pruning/graph/export/builder.py) | Trace with `torch.export` and check the flattened graph against the example output. |

<!-- end -->

Pass the class as `graph_builder_cls`. By default, the first one is tried, then the second.

## Errors

<!-- names: TracingError StalePruningDecision PruningBatchError InvalidWidthPlan -->

| Name | What it is |
|---|---|
| [`TracingError`](../../../../../depth_pruning/errors.py) | No tracer produced a usable FX graph of the model. |
| [`StalePruningDecision`](../../../../../depth_pruning/errors.py) | A previously ranked edit no longer applies to the current graph or calibration. |
| [`PruningBatchError`](../../../../../depth_pruning/errors.py) | A later edit failed after one or more groups were removed. |
| [`InvalidWidthPlan`](../../../../../depth_pruning/errors.py) | The required channel edit cannot be selected or executed safely. |

<!-- end -->

Missing gradients or calibration stop ranking with `depth_pruning.errors.MissingMeasurements`, a subclass of `ValueError`. See [Calibration](../guides/calibration.md#what-to-run) for the required measurements and [Troubleshooting](troubleshooting.md) for other errors.
