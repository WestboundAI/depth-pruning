---
title: Fine-tune and save
---

Fine-tune `pruner.model` after the [last removal](../prune-your-model/your-own-model.md#4-rank-and-remove). Evaluate it on held-out data to measure how much accuracy returns.

## Fine-tune

```python
import torch
import torch.nn.functional as F

network = pruner.model.train()
optimizer = torch.optim.AdamW(network.parameters(), lr=1e-4)
for images, labels in training_data:
    optimizer.zero_grad()
    F.cross_entropy(network(images), labels).backward()
    optimizer.step()
network.eval()
```

- **Make the optimizer after the last removal.** A removal replaces parameters, and an older optimizer would go on training the ones that are gone.
- **Training mode.** The pruner traces in evaluation mode. Calling `train()` reactivates dropout and stochastic depth layers. It cannot restore code omitted during tracing, such as an extra output behind `if self.training` or attention dropout whose rate was fixed at zero.
- **On a GPU**, move the traced model with `pruner.model.to(device)` before or after pruning. Pass [constants that must stay on the CPU](../reference/troubleshooting.md#a-cpu-constant-moved-to-the-gpu) as inputs. For mixed precision, use `torch.autocast` and [keep the weights in float32](../reference/troubleshooting.md#expected-m1-and-m2-to-have-the-same-dtype). CUDA remains untested.
- **Language models,** traced [as in the example](../prune-your-model/your-own-model.md#2-describe-the-inputs-and-the-output), return logits alone. The traced graph has no `generate()`, `config` or `save_pretrained()`. For greedy decoding, append one token at a time with `ids = torch.cat([ids, network(ids)[:, -1:].argmax(-1)], dim=1)`.

## Save and load

| | `torch.save` | `torch.export.save` |
|---|---|---|
| Loads with PyTorch alone | No. It needs the library that the model came from, and Depth Pruning for all but the classifiers | Yes |
| Input sizes | As flexible as before | Fixed, except those that you name |
| Another device or `torch.autocast` | Yes | Not with every model. Export it again there |
| Can be trained further | Yes | Yes, but without `train()` and `eval()`, and batch norm keeps its statistics |

Prune first, then save. Pruning a loaded model again works for classifiers, but not for language models.

### torch.save

```python
torch.save(network, "pruned.pt")

network = torch.load("pruned.pt", weights_only=False)
```

`weights_only=False` can run code from the file, so load only files that you trust.

### torch.export.save

```python
from torch.export import Dim

program = torch.export.export(
    network, (x,), dynamic_shapes=({0: Dim.AUTO},)  # allow a variable batch size
)
torch.export.save(program, "pruned.pt2")

network = torch.export.load("pruned.pt2").module()
```

- **Variable batch size.** Use at least two rows in `x`. A batch of one stays fixed, and the model may impose other size constraints.
- **Token IDs** change in length too, so name both sizes: `({0: Dim.AUTO, 1: Dim.AUTO},)`.
