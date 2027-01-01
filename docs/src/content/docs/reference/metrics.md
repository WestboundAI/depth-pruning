---
title: Metrics
---

Count what a model costs before and after pruning.

```python
from depth_pruning.utils.metrics import (
    compute_sparsity, count_ops_and_params,
)

macs_before, before = count_ops_and_params(pruner.model, x)
loss_fn(pruner.model(images), labels).backward()
pruner.step()
macs, after = count_ops_and_params(pruner.model, x)
print(f"{compute_sparsity(after, before):.0%} fewer parameters")
```

The default score reads the gradients of the backward pass. Other scores need [something else](../guides/calibration.md#what-to-run) before `step()`.

<!-- names: count_ops_and_params get_param_count compute_sparsity compute_macs_sparsity -->

| Name | What it does |
|---|---|
| [`count_ops_and_params(model, example_inputs)`](../../../../../depth_pruning/utils/metrics.py) | Return Torch-Pruning's estimated MACs and total parameter count, including frozen weights. |
| [`get_param_count(model)`](../../../../../depth_pruning/utils/metrics.py) | Count trainable parameters only. |
| [`compute_sparsity(current_params, baseline_params)`](../../../../../depth_pruning/utils/metrics.py) | Return the fraction of baseline parameters removed, or zero for a nonpositive baseline. |
| [`compute_macs_sparsity(current_macs, baseline_macs)`](../../../../../depth_pruning/utils/metrics.py) | Return the fraction of baseline MACs saved, or zero for a nonpositive baseline. |

<!-- end -->

- **MACs** estimate multiply-accumulate operations per sample for positional inputs. With keyword-only inputs, the counter reports the whole batch.
- **Coverage** depends on module hooks. Export can inline operations such as `nn.MultiheadAttention` that the counter then misses. Compare models traced the same way and measure latency separately.
- **Frozen parameters** count in `count_ops_and_params`, but not in `get_param_count`.
