# Language model depth pruning

Remove attention and MLP blocks from a Hugging Face causal language model, each as one [addition group](../../docs/src/content/docs/get-started/how-it-works.md#kinds-of-groups). Choose the trial with the lowest loss on calibration text. The results below are measured before fine-tuning. [Fine-tune the smaller model](../../docs/src/content/docs/guides/fine-tune-and-save.md) after pruning.

[Quick start](#quick-start) · [Benchmark results](#benchmark-results) · [Settings](#settings) · [Models](#models) · [Files](#files) · [Terms](#terms)

## Quick start

From the repository root:

```bash
python -m pip install -e ".[llm]"
```

```bash
python examples/llms/main.py
```

```text
untouched: 596.05 M parameters, loss 3.6177
1. addition[model.layers.17.self_attn.o_proj]: 589.76 M parameters, loss 3.6322
2. addition[model.layers.8.self_attn.o_proj]: 583.46 M parameters, loss 3.6521
3. addition[model.layers.27.self_attn.o_proj]: 577.17 M parameters, loss 3.6789
```

This is Qwen3-0.6B on C4 text, on a GPU. The first ranking takes longest, because it tries all 56 groups; later ones try about 13. The loss is per token, and its exponential is the perplexity. The first run downloads 1.5 GB of weights and about 24 MB of text. For a quick look, add `--calib-size 4 --eval-size 8`.

[`main.py`](main.py) repeats two steps:

1. **Try candidates.** Temporarily remove each candidate group, measure loss on calibration text, then restore the group. Later rankings use a [shortlist](../../docs/src/content/docs/reference/scorers.md#trial-removal).
2. **Remove the best candidate** and report model size and loss on held-out text.

| What it chooses | By | In the library |
|---|---|---|
| The group that goes | The loss that is left without it | [`TrialRemovalImportance(metric, cost=None)`](../../docs/src/content/docs/reference/scorers.md#trial-removal) |
| Channels | Nothing to choose: an addition group goes whole, and its layer then passes its input on | [`WidthActivationImportance()`](../../docs/src/content/docs/reference/scorers.md#activation-taylor), not measured here |

`main()` returns the pruned network, a `torch.fx.GraphModule` that you can fine-tune. It returns the logits alone, has no `generate()`, and is not saved.

## Benchmark results

Is there a better way to choose? These ablations prune the same kind of models in other ways and measure every smaller model.

**[Results: which group goes](../../docs/src/content/docs/benchmarks/language-models.md)**, with eight scores on three models. To run it yourself:

```bash
bash examples/llms/run_importance.sh
```

**[Results: addition vs transform groups](../../docs/src/content/docs/benchmarks/whole-branches-vs-parts.md)**, on two language models and ResNet-18. This comparison also needs the `vision` extra:

```bash
python -m pip install -e ".[vision,llm]"
python examples/llms/whole_branch_vs_parts.py
```

- **Downloads** on first use: 5.0 GB of weights and the same 24 MB of text. The second one also needs the images of the [CNN examples](../cnns/README.md#models).
- **A part of it:** variables choose the models and the scores. Finished runs are skipped, so a script can be stopped and started again. [All settings](../../docs/src/content/docs/benchmarks/run.md#a-part-of-it)

```bash
MODELS=Qwen/Qwen3-0.6B SCORES="trial-per-parameter angular" bash examples/llms/run_importance.sh
```

- **If weight Taylor on Llama-3.2-1B does not fit on the GPU,** run it on the CPU first. The script then skips it:

```bash
MODELS=NousResearch/Llama-3.2-1B SCORES=weight-taylor DEVICE=cpu bash examples/llms/run_importance.sh
```

- **`main.py` or the first row of the results?** The first row divides the same trials by the parameters that go. On Qwen3-0.6B its first three removals are the three above. `main.py` leaves the division out to stay simple. `SCORES=trial` runs its score, which has no row in the results yet.

## Settings

| Option | Default | Meaning |
|---|---|---|
| `--model` | `Qwen/Qwen3-0.6B` | A causal language model from the Hugging Face Hub or a local folder, loaded with `trust_remote_code=False` |
| `--steps` | 3 | Removals, one after the other |
| `--device` | `auto` | `cuda`, else `mps`, else `cpu` |
| `--calib-size` | 16 | Sequences of 512 tokens that the scores read |
| `--eval-size` | 32 | Other sequences, for the reported loss |

[`compare_importance.py`](compare_importance.py), which the script calls, takes the last three too. `--help` lists its scores.

## Models

| Family | Pretrained runs on record | Offline tests |
|---|---|---|
| Qwen2, Qwen2.5 | Qwen2.5-0.5B | Yes |
| Qwen3 | Qwen3-0.6B | Yes |
| Qwen3.5, text only | Qwen3.5-0.8B, with `main.py` only | Yes |
| Llama | Llama-3.2-1B | Yes |

Other causal language models may work, but none was tried.

- **Addition groups only.** Each is the attention or the MLP branch of one decoder layer, so a layer holds two. The embedding and the output layer stay.
- **One length.** The model is traced at 512 tokens and keeps that length, so the text is packed into full sequences without padding.
- **Memory.** Tracing runs on the CPU, in float32. It holds the weights once, and the output of the example twice to compare them. `pruner.model.to(device)` then moves the traced model.
- **Qwen3.5 takes long,** because its linear attention runs in plain PyTorch here. Try it with `--calib-size 4 --eval-size 8` first.
- **The traced model is checked** against the original on one sequence. A loss that differs by more than 0.01 stops the run.
- **Attention heads.** The query, key and value projections are declared as one [custom root](../../docs/src/content/docs/guides/custom-roots.md) with `HeadUnit()`, so a removal that reaches them takes whole heads. Only `whole_branch_vs_parts.py` ranks them. Qwen3.5's gated query is left out, because it is twice as wide as its heads.

## Files

| File | What it holds |
|---|---|
| [`main.py`](main.py) | Trial removal ranked by loss alone |
| [`compare_importance.py`](compare_importance.py), [`run_importance.sh`](run_importance.sh) | The ablation of the scores. Its loop, scores and tables are in [`common/`](../common) |
| [`whole_branch_vs_parts.py`](whole_branch_vs_parts.py) | The ablation of addition vs transform groups, with its tables and figures |
| [`runner.py`](runner.py) | A language model with its text: the pruner, the gradient passes and the loss |
| [`utils/dataset_utils.py`](utils/dataset_utils.py), [`utils/metric_utils.py`](utils/metric_utils.py) | Packed text, and the loss |

The tests use small random models, and download nothing:

```bash
python -m pytest -q tests/test_llm_examples.py tests/test_llm_trace_shapes.py \
  tests/test_calib_dataloader.py tests/test_example_tasks.py
```

## Terms

- **Text:** the [C4](https://huggingface.co/datasets/allenai/c4) sample of [LLM-Drop](https://github.com/CASE-Lab-UMD/LLM-Drop), from a fixed commit, checked and kept in `~/.cache/depth_pruning`.
- **Models** keep the licenses of their publishers.
