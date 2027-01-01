---
title: Quick start
---

Remove one [addition group](how-it-works.md#kinds-of-groups), a whole residual branch, on CPU. Then fine-tune and save the smaller model. The example uses synthetic inputs and random weights.

## 1. Install

```bash
python -m pip install depth-pruning
```

## 2. Prune

The model has three residual blocks. Each computes `x + body(x)`.

```python
from collections import OrderedDict

import torch
import torch_pruning as tp
from torch import nn

import depth_pruning as dp
from depth_pruning.utils.metrics import get_param_count


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 16)
        )

    def forward(self, x):
        return x + self.body(x)


torch.manual_seed(0)
model = nn.Sequential(OrderedDict(
    stem=nn.Linear(8, 16),
    block1=Block(), block2=Block(), block3=Block(),
    head=nn.Linear(16, 2),
))
x = torch.randn(4, 8)

magnitude = tp.importance.GroupMagnitudeImportance(
    p=2, group_reduction="sum", normalizer=None
)
pruner = dp.DepthPruner(
    model, x, excluded={"stem", "head"},
    depth_importance=dp.AggregateDepthImportance(scorer=magnitude),
    width_importance=magnitude,
)

ranked = pruner.get_pruning_groups()  # the weakest first
for score, group in ranked:
    print(f"{score:.1f}  {group.label}")

before = get_param_count(pruner.model)
pruner.step(groups=ranked)  # removes the first one
print(f"{before:,} -> {get_param_count(pruner.model):,} parameters")
```

```text
16.1  addition[block3.body.2]
16.6  addition[block2.body.2]
17.5  addition[block1.body.2]
3,394 -> 2,322 parameters
```

- **What went:** the addition group of the third block, which is its whole `body`. The block now passes `x` on.
- **`pruner.model`** is the smaller model. Use it from here on, not the one that you passed in.
- **`excluded`** names what stays. Always name the output layer: it can be removed like any other layer, and the model would then return something else.
- **Weight magnitude** needs no calibration data or gradients. For a trained model, [choose a score](../guides/choose-a-score.md) that uses your data.

## 3. Fine-tune and save

Fine-tune the smaller model after pruning. Create a new optimizer for its remaining parameters. For a real task, replace the synthetic batch below with your training data.

```python
batches = [(torch.randn(4, 8), torch.randint(0, 2, (4,)))]

network = pruner.model.train()
optimizer = torch.optim.AdamW(network.parameters(), lr=1e-4)
for inputs, labels in batches:
    optimizer.zero_grad()
    nn.functional.cross_entropy(network(inputs), labels).backward()
    optimizer.step()

torch.save(network.eval(), "pruned.pt")
```

See [Fine-tune and save](../guides/fine-tune-and-save.md#save-and-load) to reload `pruned.pt` or export a model for use with PyTorch alone.

## Next

The first four guides run scripts from the repository, so [clone it](installation.md#with-the-examples) first.

| You want to prune | Read |
|---|---|
| A torchvision classifier | [Classifiers](../../../../../examples/cnns/README.md) |
| A YOLO detector | [Detectors](../../../../../examples/Yolov/README.md) |
| A language model | [Language models](../../../../../examples/llms/README.md) |
| A speech recognizer | [Speech models](../../../../../examples/speech_models/README.md) |
| Something else | [Your own model](../prune-your-model/your-own-model.md) |
