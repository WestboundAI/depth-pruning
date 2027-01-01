---
title: Run the benchmarks
---

Each run is one JSON file below `outputs/benchmarks/`. Finished runs are skipped, so you can stop at any time and start again. Reports ignore cached runs for models no longer in the benchmark.

## All of them

From the repository root:

```bash
python -m pip install -e ".[vision,yolo,llm,speech]"
bash examples/run_benchmarks.sh
```

This compares the importance scores and the width scorers. [Addition vs transform groups](whole-branches-vs-parts.md#run-it) has a script of its own.

## One model type

```bash
bash examples/cnns/run_importance.sh            # CNNs
bash examples/Yolov/run_importance.sh           # YOLO
bash examples/llms/run_importance.sh            # language models
bash examples/speech_models/run_importance.sh   # speech
bash examples/cnns/run_channels.sh              # which channels go, CNNs
bash examples/Yolov/run_channels.sh             # which channels go, YOLO
```

The guides say what each one downloads: [CNNs](../../../../../examples/cnns/README.md#benchmark-results), [YOLO](../../../../../examples/Yolov/README.md#benchmark-results), [language models](../../../../../examples/llms/README.md#benchmark-results), [speech](../../../../../examples/speech_models/README.md#benchmark-results).

## A part of it

Variables before the command choose what runs. Options after it go to the `compare_importance.py` of the model type.

```bash
MODELS=resnet50 SCORES="trial-per-parameter weight-magnitude" bash examples/cnns/run_importance.sh
```

| Setting | Default | What it changes |
|---|---|---|
| `MODELS`, `SCORES` | All of the script | Names from [`task.py`](../../../../../examples/common/task.py) and [the nine scores](importance-methods.md#the-nine-scores), separated by spaces |
| `WIDTHS`, `RUN_MODELS` | All of the script | For `run_channels.sh`: the width scorers, and the detectors of the whole runs |
| `DEVICE` | `auto` | `cuda`, `mps` or `cpu`; `auto` takes the first one there is |
| `OUTPUT` | `outputs/benchmarks` | The folder of the runs. Runs with other sample counts or steps need their own |
| `--steps N` | Until the run ends | Stop each run after N removals. An average that needs more shows – |
| `--calib-size N` | As on the page of the model type | Fewer calibration samples, for a quick look |
| `--eval-size N` | As on the page of the model type | Fewer evaluation samples, for a quick look |

## Your results

Each script ends with the tables of its runs. This prints them all:

```bash
python examples/common/results.py --runs outputs/benchmarks
```

- **Compare** them with the page of the model type. [At a glance](importance-methods.md#at-a-glance) averages over all its models, so one model alone gives other numbers there. [Another device](importance-methods.md#limits) can give slightly different ones.
- **Add a score or a model:** put it into `SCORES` in [`scores.py`](../../../../../examples/common/scores.py) or `MODELS` in `task.py`, and its name into the script. After the run, `--write` puts it into these pages, their figures and data files.
- **Download the reported runs** for [CNNs](../../../../public/benchmarks/results/cnns.json), [YOLO](../../../../public/benchmarks/results/yolo.json), [language models](../../../../public/benchmarks/results/llms.json), [speech](../../../../public/benchmarks/results/speech.json) or [channels](../../../../public/benchmarks/results/channels.json). The commits in these files are from the private development before the first release, so this repository does not have them.
