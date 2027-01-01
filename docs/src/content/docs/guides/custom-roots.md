---
title: Custom roots
---

A custom root groups modules for removal and can specify a *width unit*, such as a whole attention head. Import `CustomRoot` and `HeadUnit` from `depth_pruning.custom`. The extension interfaces `WidthUnit`, `UnitScorer` and `CustomRootBinding` are in `depth_pruning`.

[Declare](#declare) · [How it works](#how-it-works) · [Units and scorers](#units-and-scorers) · [Bring your own](#bring-your-own) · [Limits](#limits)

## Declare

In a residual block, set `residual_groups=False`. Otherwise the addition group claims the declared modules. Use activation Taylor for both groups and channels so the scorer can evaluate head removals.

```python
import torch.nn.functional as F

import depth_pruning as dp
from depth_pruning.custom import CustomRoot, HeadUnit

# Use a Qwen3 causal language model and a batch of token IDs.
attention = CustomRoot(
    "attention", ("q_proj", "k_proj", "v_proj"),
    width_unit=HeadUnit(),
)
mlp = CustomRoot("mlp", ("gate_proj", "up_proj"), where="*.mlp")

channels = dp.WidthActivationImportance()
pruner = dp.DepthPruner(
    model, input_ids, excluded={"lm_head", "embed_tokens"},
    depth_importance=dp.DepthActivationImportance(width_scorer=channels),
    width_importance=channels,
    custom_roots=[attention, mlp], residual_groups=False,
    graph_builder_cls=dp.DynamoGraphBuilder,
    output_transform=lambda out: out.logits,
)


def forward_fn(model):
    model.get_submodule("model.embed_tokens").requires_grad_()
    logits = model(input_ids)[:, :-1].flatten(0, 1)
    F.cross_entropy(logits, input_ids[:, 1:].flatten()).backward()


pruner.calibrate(forward_fn)
pruner.step()
```

Repeat [calibration](calibration.md#token-ids) before each step. Before the first removal, this setup gives four groups per Qwen3-0.6B decoder layer. Layer 0 has `attention[model.layers.0.self_attn]`, `mlp[model.layers.0.mlp]` and transform groups for `o_proj` and `down_proj`.

| `CustomRoot` argument | Meaning |
|---|---|
| `name` | Labels the groups `name[parent]` |
| `members` | Module names or dotted paths under one parent; each module that has them all is a *match*, and one group |
| `where` | Narrows the matches: a glob on the parent's name, or a callable `(name, module) -> bool` |
| `width_unit` | What one width edit removes: channels for `None`, key/value groups for `HeadUnit()` |
| `unit_scorer` | What that edit costs; `None` means the unit's `default_scorer` |

A malformed declaration, or one the graph contradicts, raises when it is made or when the pruner is built. A match that cannot be one group is rejected at discovery, with the reason in `pruner.custom_root_diagnostics`.

## How it works

![Qwen3-0.6B layer 0. Attention loses four of eight key/value groups and the gated MLP loses 2,048 of 3,072 channels. Both exits narrow to 1,024 channels. Each normalized input then bypasses its custom root and feeds the retained output projection. Both residual connections remain.](../../../../../assets/custom-roots/custom-roots.gif)

The animation compares two separate edits to Qwen3-0.6B's first decoder layer. Both use a magnitude width scorer. **Gold** first marks what gets trimmed, then traces the new connections to `o_proj` and `down_proj`.

- **Attention** (top) cuts whole KV groups. Each column pairs two query heads with one key head and one value head.
- **Gated MLP** (bottom) cuts individual channels. Each bar represents 128 channels before trimming. Its gold portion shows how many of those channels the plan removes at matching positions in the gate and up projections.

### 1. Discover

Building the pruner binds each declaration: its members are matched by name, and its width unit reads what it needs from the graph, such as head widths, never from a model config. Each discovery then runs from coarse to fine (addition, custom, transform), each kind claiming its modules from the finer ones, and declared members never become transform groups. With `residual_groups=True`, the addition group that owns a block's residual branch claims the block, but the block's width unit still governs its members.

A custom group removes the *region* its members span in the traced graph:

- the **entry**: the one outside value the members read, such as the normalized hidden state;
- the **exit**: from the node where their paths meet (the attention operation or a gated MLP's product), the value carried on through reshapes and transposes, such as the attention output that `o_proj` reads;
- the **coupled modules**, such as `q_norm`, `k_norm` and the MLP's activation, which go with the members.

A match is rejected when its members do not span such a region, for example when a member is called twice, or a value leaves the region early, as a returned key/value cache does.

### 2. Plan width

The bypass ([step 4](#4-prune-and-rewire)) replaces the exit by the entry. So when the unit's representative member (`q_proj`, `gate_proj`) is wider than the entry, a width edit first narrows it to the entry's width; when it is narrower, the group cannot be bypassed and ranks last.

A width edit removes channels from a *cascade*, the tensors that Torch-Pruning couples to one module's channels:

1. A declared unit that governs the cascade plans it, whichever group made it. This is how `o_proj`'s transform group removes whole heads.
2. Without one, single channels are removed, unless a view splits the channels into groups, as a head view does. The plan is then refused, and the group ranks last with a reason that says what to declare.
3. The pruner's width scorer scores the channels. The governing unit's `select` picks the lowest-scoring whole units, or refuses; a channel plan takes the lowest-scoring channels. `dp.WidthActivationImportance` chooses a channel plan's channels [as a set](../reference/scorers.md#activation-taylor) instead, up to 2²⁰ channel pairs; the 1,024 × 3,072 of Qwen3-0.6B's gated MLP are more.

**Example.** Qwen3-0.6B's `o_proj` maps 2,048 channels to 1,024. Its cascade reaches `q_proj`, so the head unit removes the 4 lowest-scoring of the block's 8 KV groups. This leaves 1,024 outputs on `q_proj` and 512 each on `k_proj` and `v_proj`. The animation prunes the **attention custom group**, so the normalized input now feeds the square `o_proj` directly. Choosing the **`o_proj` transform group** instead would delete `o_proj` and keep the narrower attention computation, including the shared `q_norm` and `k_norm` weights.

### 3. Remove

The decision freezes the selected channels. `prune()` checks them against the live graph and removes them from every tensor of the cascade, including the inputs of the module that reads the exit.

### 4. Prune and rewire

| Regime | When | Prune |
|---|---|---|
| `WIDTH_PARTIAL`, a bypass | Unless `FULL_BRANCH` applies, such as while `o_proj` reads the exit | The entry takes over the exit's uses, and the region, members and coupled modules are deleted |
| `FULL_BRANCH` | The exit feeds only an addition that can drop it, as after `o_proj`'s prune | The addition drops the region |

In the animation, the attention bypass produces `y = x + o_proj(norm(x))`. The MLP bypass then produces `y + down_proj(norm(y))`. Each branch uses its own RMSNorm. The final counts include only projection weights.

Activation depth scorers measure a bypass at its entry and exit. Steps 3 and 4 run in one transaction per edit, which ends by running the edited model on the example inputs.

## Units and scorers

A *width unit* decides what one width edit removes, and its *unit scorer* decides how calibration observes the edit and what it costs. Every hook but `edits` takes `pruner, match` first, and `match.data` holds what `check` read.

| Unit hook | Does | Default |
|---|---|---|
| `check()` | Reads the match from the graph into `match.data`, or raises `ValueError` | Reads nothing |
| `representative()` | Names the member whose output channels seed the width edit | The first member |
| `governs(module, side)` | Says whether a cascade that reaches `module`'s `side` channels is planned here | The members' output channels |
| `select(scores, n)` | Picks the `n` channels to remove, or `None` to refuse | The lowest-scoring channels |
| `layout()` | Records what a frozen edit assumes about the members | Nothing |
| `cascade(seed)` | Maps a frozen selection onto every tensor | Torch-Pruning's cascade |
| `after_edit(seed)` | Repairs what an applied edit left stale | Nothing |

| Scorer hook | Called by | Default |
|---|---|---|
| `measurement_sites(cascade)` | Calibration planning | The cascade's activation frontier |
| `activation_scores(cascade, width_scorer)` | `dp.WidthActivationImportance` | The recorded scores, summed over the frontier |
| `reduces_rows`, `place_row`, `reduced_width` | Torch-Pruning width scorers | Torch-Pruning's channel lineage |
| `activation_cost(plan, result, rs, *, site=None, act_types=())` | Activation depth scorers | The removed channels' scores |
| `weight_cost(plan, scorer, rs)` | `dp.AggregateDepthImportance` | `imp(W)` and `imp(W ∩ D)` of the removed channels |
| `edits(plan)` | Reasons for a refused cost | `"<plan class> width plans"` |

A cost hook that returns `None` fails closed: the group scores `inf` with the reason `<depth scorer> cannot score <edits>`.

**Channels.** `dp.ChannelUnit`, the unit for `width_unit=None`, governs nothing, so a cascade that reaches only channel units is planned like an undeclared one. `dp.ChannelScorer` keeps the scorer defaults.

**Heads.** `HeadUnit()` reads each member's head width from the view that splits its output channels into heads, or from `num_heads=` where the graph shows no split. It selects whole key/value groups, keeps the norms every head shares, and repairs the head counts that `torch.export` writes into the graph. Its default `HeadScorer` splits each grouped key/value row's score among the query channels it serves, and its `weight_cost` returns `None`.

## Bring your own

Subclass `dp.WidthUnit`, setting `name` and `default_scorer`, and for your own costs `dp.UnitScorer` or `dp.ChannelScorer`; override only the hooks whose defaults do not fit. This unit removes channels in adjacent pairs, and its scorer keeps `AggregateDepthImportance` from costing them:

```python
import torch
import depth_pruning as dp
from depth_pruning.custom import CustomRoot


class PairUnit(dp.WidthUnit):
    """Removes channels in adjacent pairs."""

    name = "pair"
    default_scorer = dp.ChannelScorer()  # the sum of its channels

    def select(self, pruner, match, scores, n):
        if n % 2:
            return None  # refuses the width plan
        pairs = scores.reshape(-1, 2).sum(dim=1)
        lowest = torch.topk(pairs, n // 2, largest=False).indices
        return tuple(channel for pair in sorted(lowest.tolist())
                     for channel in (2 * pair, 2 * pair + 1))


class PairScorer(dp.ChannelScorer):
    """Only the activation scorers may cost a pair."""

    def edits(self, plan):
        return "pair width edits"

    def weight_cost(self, pruner, match, plan, scorer, rs):
        return None


mlp = CustomRoot("mlp", ("gate_proj", "up_proj"),
                 width_unit=PairUnit(), unit_scorer=PairScorer())
```

The unit governs the output channels of `gate_proj` and `up_proj`, so `down_proj`'s transform group plans in pairs too, and an odd count is refused. Under `AggregateDepthImportance`, both groups rank last with "AggregateDepthImportance cannot score pair width edits"; without `unit_scorer=`, the unit's `default_scorer` costs a pair like its two channels.

A declaration need not be a `CustomRoot`: `custom_roots` takes any object whose `bind(pruner)` returns a `dp.CustomRootBinding`, as [declaration.py](../../../../../depth_pruning/custom/declaration.py) and [root.py](../../../../../depth_pruning/custom/root.py) show.

## Limits

- Members must read one value, be called once each and meet in one node, so cross-attention cannot be one group.
- Only channels and attention heads are built in. Each cascade is planned in one unit, so one that reaches two declared matches, or a split of channels into groups that no unit governs, is refused.
- `AggregateDepthImportance` does not score head width edits; the activation depth scorers do.

Code: [declaration.py](../../../../../depth_pruning/custom/declaration.py), [root.py](../../../../../depth_pruning/custom/root.py), [region.py](../../../../../depth_pruning/custom/region.py), [head_unit.py](../../../../../depth_pruning/custom/head_unit.py), [head_scorer.py](../../../../../depth_pruning/custom/head_scorer.py). Tests: [tests/custom/](../../../../../tests/custom/).
