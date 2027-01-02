---
title: How it works
---

What happens between your model and the smaller one.

## Four steps

1. **Trace.** The library follows the example input through the model and writes the operations down as a graph. All edits happen on this graph, `pruner.model`.
2. **Find groups.** A group is a set of operations that can go together while the rest still runs.
3. **Score.** Each group gets a score. The lowest goes first.
4. **Remove.** The group leaves the graph, and what came before it feeds what comes after it.

Steps 2 to 4 repeat on the smaller model, because each removal changes what the other groups are worth.

![Depth Pruning traces five blocks, ranks 15 candidates, removes a transform group in block 3, and reconnects two projections after trimming their inputs from 6 channels to 4.](../../../../../assets/pipeline/overview.gif)

## Kinds of groups

Every group is built around a root. The library finds two base roots by itself: a sum (**addition**) and a single layer (**transform**). You can also declare [custom roots](../guides/custom-roots.md).

| Group | What goes | What stays |
|---|---|---|
| **Addition group** | The branch `F(x)` in `x + F(x)`. A normalization, activation or dropout immediately after the sum can also go | `x`. In `shortcut(x) + F(x)`, the shortcut |
| **Transform group** | One convolution or linear layer, with the normalization and activation that belong to it alone | The layers before and after it |
| **Custom group** | Modules that you declare together, such as the query, key and value projections of an attention block | The layer that reads them, such as the output projection |

The pruner looks for addition groups first, then custom groups, then transform groups. When an addition group claims a residual branch, discovery skips separate candidates for the layers it claimed. [Removing the addition group caused less damage](../benchmarks/whole-branches-vs-parts.md) than removing a transform or custom group inside it, in 207 of 221 comparisons.

## When the widths no longer match

A layer can have more channels on one side than on the other. When it goes, the wider side drops channels until both sides fit. The width scorer [chooses them](../reference/scorers.md#activation-taylor). Attention loses whole heads, once you [declare its projections](../guides/custom-roots.md).

![Prune & Reconnect. Six before-and-after diagrams show how pruning changes layer inputs, preserves a residual skip connection, trims channels across branches, and reduces attention heads and gated MLP inputs.](../../../../../assets/pipeline/prune-reconnect.svg)

- **Gold** marks what goes, and the new connections. **Blue** marks layers that get narrower.
- **Split and concat:** without the fusion layer, the three branches shrink from 4 + 4 + 4 channels to 2 + 3 + 3, so that the next layer still gets 8.

## What keeps the model intact

- **Decided before the edit.** The ranking records which operations and which channels go, and the removal does exactly that. If it no longer fits the model, it stops with an error.
- **Undone if it fails.** A failed removal puts back the graph, the weights and everything else that it touched.
- **Tried out.** After a removal that changes a width, the model runs on the example input before the removal counts.
- **Unsupported groups.** A score of `inf` puts a group last. Check `group.unsupported_reason` before choosing another candidate. Missing gradients or calibration stop the ranking with an error.
