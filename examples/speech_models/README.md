# Speech model depth pruning

Remove attention and feed-forward blocks from a speech recognizer, each as one [addition group](../../docs/src/content/docs/get-started/how-it-works.md#kinds-of-groups). Choose the trial with the lowest word error rate on calibration speech. The results below are measured before fine-tuning. [Fine-tune the smaller model](../../docs/src/content/docs/guides/fine-tune-and-save.md) after pruning.

[Quick start](#quick-start) · [Benchmark results](#benchmark-results) · [Settings](#settings) · [Models](#models) · [Models without a metric](#models-without-a-metric) · [Files](#files) · [Terms](#terms)

## Quick start

From the repository root:

```bash
python -m pip install -e ".[speech]"
```

```bash
python examples/speech_models/main.py
```

```text
untouched: 94.40 M parameters, word error rate 0.0349
1. addition[model.model.wav2vec2.encoder.layers.1.feed_forward.output_dense]: 89.67 M parameters, word error rate 0.0429
2. addition[model.model.wav2vec2.encoder.layers.1.attention.out_proj]: 87.31 M parameters, word error rate 0.0360
3. addition[model.model.wav2vec2.encoder.layers.3.feed_forward.output_dense]: 82.59 M parameters, word error rate 0.0542
```

This is Wav2Vec2 Base on LibriSpeech, on a GPU. The first run downloads 685 MB of speech and 378 MB of weights.

[`main.py`](main.py) repeats two steps:

1. **Try candidates.** Temporarily remove each candidate group, measure word error rate on calibration speech, then restore the group. Later rankings use a [shortlist](../../docs/src/content/docs/reference/scorers.md#trial-removal).
2. **Remove the best candidate** and report model size and word error rate on speech from other speakers.

| What it chooses | By | In the library |
|---|---|---|
| The group that goes | The word error rate that is left without it | [`TrialRemovalImportance(metric, cost=None)`](../../docs/src/content/docs/reference/scorers.md#trial-removal) |
| Channels | Nothing to choose: an addition group goes whole, and its layer then passes its input on | [`WidthActivationImportance()`](../../docs/src/content/docs/reference/scorers.md#activation-taylor), not measured here |

`main()` returns the pruned network, a `torch.fx.GraphModule` that you can fine-tune. It is not saved.

## Benchmark results

Is there a better way to choose? This ablation prunes two recognizers with other scores and measures every smaller model.

**[Results: which group goes](../../docs/src/content/docs/benchmarks/speech.md)**, with seven scores on two recognizers. To run it yourself:

```bash
bash examples/speech_models/run_importance.sh
```

- **Downloads** on first use: the same 685 MB of speech, and 1.34 GB of weights.
- **A part of it:** variables choose the models and the scores. Finished runs are skipped, so the script can be stopped and started again. [All settings](../../docs/src/content/docs/benchmarks/run.md#a-part-of-it)

```bash
MODELS=openai/whisper-small SCORES="trial-per-parameter activation-taylor" bash examples/speech_models/run_importance.sh
```

- **`main.py` or the first row of the results?** The first row divides the same trials by the parameters that go. On Wav2Vec2 Base its first three removals are the three above. `main.py` leaves the division out to stay simple. `SCORES=trial` runs its score, which has no row in the results yet.

## Settings

| Option | Default | Meaning |
|---|---|---|
| `--model` | `facebook/wav2vec2-base-960h` | Or `openai/whisper-base`, `openai/whisper-small` |
| `--steps` | 3 | Removals, one after the other |
| `--device` | `auto` | `cuda`, else `mps`, else `cpu` |
| `--calib-size` | 64 | Utterances that the scores read, from `dev-clean` |
| `--eval-size` | 200 | Other utterances, for the reported error rate, from `test-clean` |

[`compare_importance.py`](compare_importance.py), which the script calls, takes the last three too. `--help` lists its scores.

## Models

| Recognizer | How it reads | Runs on record |
|---|---|---|
| Wav2Vec2 Base | An encoder that gives a letter for every moment (CTC) | Yes |
| Whisper Small | An encoder, and a decoder that writes the text | Yes |
| Whisper Base | The same | No |

- **One shape.** Wav2Vec2 is traced with eight rows of ten seconds, Whisper with one row of 30. Shorter audio ends in silence.
- **Whisper's transcripts** are its exact greedy output. The decoder runs on the whole guess until the guess stays the same, and the encoder runs once for each recording. Later transcripts start from the first one, which saves passes.
- **Attention heads.** The query, key and value projections are declared as one [custom root](../../docs/src/content/docs/guides/custom-roots.md) with `HeadUnit()`, so a removal that reaches them takes whole heads.

## Models without a metric

[`run_weight_magnitude.py`](run_weight_magnitude.py) ranks and prunes by the weights alone, so it needs no data. It also takes models that have no metric here. It is a check of structure, not of quality: weight magnitude is the [weakest score](../../docs/src/content/docs/benchmarks/speech.md).

```bash
python examples/speech_models/run_weight_magnitude.py --list
python examples/speech_models/run_weight_magnitude.py --models microsoft/speecht5_tts --steps 1
```

| Model | What is pruned |
|---|---|
| Whisper Base and Small, Wav2Vec2 Base | The recognizer |
| SpeechT5 | Text to spectrogram, without the vocoder |
| Qwen2.5-Omni 3B | The Thinker's decoder alone. Only a small random version was tried |

- **`--steps`** is 0 by default, which only ranks. After each removal the script checks that the output is finite and keeps its shape, and that parameters are gone.
- **More options:** `--task`, `--device`, `--dtype`, `--output` for a JSON file, `--local-files-only`, `--cache-dir`. A model that fails is reported, and the others go on.

## Files

| File | What it holds |
|---|---|
| [`main.py`](main.py) | Trial removal ranked by word error rate alone |
| [`compare_importance.py`](compare_importance.py), [`run_importance.sh`](run_importance.sh) | The ablation. Its loop, scores and tables are in [`common/`](../common) |
| [`runner.py`](runner.py) | A recognizer with its speech: the pruner, the gradient passes and the word error rate |
| [`asr.py`](asr.py) | Batches, losses, transcripts and word error rate |
| [`librispeech.py`](librispeech.py) | The utterances, with the download |
| [`adapters.py`](adapters.py), [`run_weight_magnitude.py`](run_weight_magnitude.py) | Every speech model as a traced network, and the ranking by weights |

The tests use small random models, and download nothing:

```bash
python -m pytest -q tests/test_speech_magnitude_example.py tests/test_speech_asr.py tests/test_example_tasks.py
```

## Terms

LibriSpeech is under [CC BY 4.0](https://www.openslr.org/12). It is kept in `~/.cache/depth_pruning/LibriSpeech`.
