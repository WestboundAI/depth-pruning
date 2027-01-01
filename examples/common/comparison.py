"""Prune one model with each importance score, and measure what every removal leaves.

The command behind each family's ``compare_importance.py``. A run is one model and one score. It
starts from the checkpoint and repeats, without fine-tuning: measure what the score reads, rank every
group, remove the lowest, evaluate on other data. ``--channels`` makes the other comparison: every
removal that must also drop channels, tried alone, with the channels that each width scorer chooses.

Each run is one JSON file below ``--output``. A finished run is skipped, so a comparison that was
interrupted goes on where it stopped.
"""
from __future__ import annotations

import json
import math
import platform
import subprocess
import time
from datetime import date
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import depth_pruning as dp
from common.report import parameter_count, write_json
from common.runtime import RAND_SEED, release_memory, set_global_seeds
from common.scores import (
    ACTIVATIONS, FORWARD, GRADIENTS, SCORES, WIDTH_SCORERS, RandomGroups, Score, WidthScorer, finite,
)
from common.task import CATEGORIES, MODELS, Category, Model, Task, example_parser, positive

PACKAGES = ("torch", "torch-pruning", "torchvision", "ultralytics", "transformers")


# One ranking and one removal


def must_choose_channels(group: dp.PruningGroup) -> bool:
    """Whether the removal of *group* has to drop channels of the layers around it."""
    root = group.root_spec
    return root.needs_width_selection(root.detect_regime())


def calibrate(task: Task, pruner: dp.DepthPruner, score: Score | None, width: WidthScorer) -> None:
    """Measure what the two scorers read, on the model as it is now."""
    needs = score.needs if score is not None else ""
    if needs == ACTIVATIONS:
        pruner.calibrate(task.backward_pass(pruner))  # fills the width scorer too
    elif needs == FORWARD:
        pruner.calibrate(task.forward_pass(pruner))
    elif width.needs == GRADIENTS:
        task.weight_gradients(pruner)
        pruner.invalidate_selections()
    elif width.needs == ACTIVATIONS and any(map(must_choose_channels, dp.discover_pruning_groups(pruner))):
        pruner.calibrate_width(task.backward_pass(pruner))


def check_trials(groups: list[dp.PruningGroup]) -> None:
    """End the run when a trial ran out of memory. Its group only looks as if it could not be removed."""
    for group in groups:
        if "out of memory" in (group.unsupported_reason or ""):
            raise RuntimeError(f"{group.label}: {group.unsupported_reason}")


def remove_lowest(pruner: dp.DepthPruner, ranked: list[dp.ScoredGroup]) -> str | None:
    """Remove the group with the lowest score and return its name, or ``None`` when no group can go.

    The pruner rolls back an edit that fails, and the next group goes instead.
    """
    for item in finite(ranked):
        label = item.group.label  # Capture the label before removing its module.
        try:
            pruner.step(groups=[item])
            return label
        except (RuntimeError, ValueError, IndexError) as error:
            if "out of memory" in str(error):
                raise
            print(f"  {label} stays: {error}", flush=True)
    return None


# One run


def end_of_run(run: dict, model: Model, steps: int | None = None) -> str | None:
    """Why *run* ends with its last removal, or ``None`` while it goes on."""
    category, removals = CATEGORIES[model.category], len(run["params"]) - 1
    if steps is not None and removals >= steps:
        return "steps"
    if removals >= category.removals and run["params"][-1] <= run["params"][0] * (1 - model.remove / 100):
        return "size"
    if category.quality(run["values"][-1]) < category.stop_below * category.quality(run["values"][0]):
        return "quality"
    return None


def prune_and_measure(task: Task, model: Model, score: Score, width: WidthScorer, run: dict, save,
                      steps: int | None = None) -> None:
    """Fill *run*: the removed groups, and the size and the metric before the first and after every removal."""
    set_global_seeds(RAND_SEED)
    width_scorer = width.build()
    pruner = task.pruner(score.build(task, width_scorer), width_scorer)
    run.update(groups=[], candidates=[], params=[], macs=[], values=[], seconds=[])

    def measure() -> None:
        run["params"].append(parameter_count(pruner.model))
        run["macs"].append(task.macs(pruner.model))
        run["values"].append(task.evaluate(pruner))
        save()

    measure()
    print(f"  untouched: {task.category.metric} {run['values'][0]:.4f}, {run['params'][0]:,} parameters", flush=True)
    while not (end := end_of_run(run, model, steps)):
        start = time.perf_counter()
        calibrate(task, pruner, score, width)
        ranked = task.rank(pruner)
        check_trials([item.group for item in ranked])
        unscored = [item.group for item in ranked if not math.isfinite(item.importance)]
        if unscored and not run["groups"]:
            print(f"  {len(unscored)} of {len(ranked)} groups get no score. {unscored[0].label}: "
                  f"{unscored[0].unsupported_reason}", flush=True)
        group = remove_lowest(pruner, ranked)
        pruner.model.zero_grad(set_to_none=True)
        release_memory(task.device)
        if group is None:
            end = "no group left"
            break
        run["groups"].append(group)
        run["candidates"].append(len(finite(ranked)))
        run["seconds"].append(round(time.perf_counter() - start, 1))
        measure()
        print(f"  {len(run['groups']):2d}  {task.category.metric} {run['values'][-1]:.4f}, "
              f"{100 * (1 - run['params'][-1] / run['params'][0]):.1f}% removed, "
              f"{run['seconds'][-1]:.0f} s: {group}", flush=True)
    run["end"] = end


# The channels of one removal


def try_channel_choices(task: Task, width: WidthScorer, run: dict, save) -> None:
    """Fill *run* with every removal that must drop channels, each tried alone on the untouched model."""
    set_global_seeds(RAND_SEED)
    pruner = task.pruner(RandomGroups(0), width.build())
    calibrate(task, pruner, None, width)

    def measure(model) -> tuple[float, float]:
        return task.quality(model), task.measure(model, task.evaluation)

    run["groups"] = []
    run["calibration"], run["values"] = ([value] for value in pruner.measure(measure))  # first the untouched model
    for item in sorted(finite(task.rank(pruner)), key=lambda item: item.group.label):
        if not must_choose_channels(item.group):
            continue
        found = item.group.trial(measure)
        check_trials([item.group])
        if found is None:
            print(f"  {item.group.label} stays: {item.group.unsupported_reason}", flush=True)
            continue
        run["groups"].append(item.group.label)
        run["calibration"].append(found[0])
        run["values"].append(found[1])
        save()
        print(f"  {task.category.metric} {found[1]:.4f}: {item.group.label}", flush=True)


# Records


def settings(category: Category, calibration: int = 0, evaluation: int = 0, own_images: bool = False,
             steps: int | None = None) -> dict:
    """What a run is made with. The results pages hold only runs with the defaults."""
    return {"calibration": calibration or category.calibration, "evaluation": evaluation or category.evaluation,
            "seed": RAND_SEED, "own_images": own_images, "steps": steps}


def environment(device: str) -> dict:
    """The versions, the machine and the commit that a run was made with."""
    versions = {}
    for package in PACKAGES:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            pass
    commit = subprocess.run(["git", "describe", "--always", "--dirty", "--exclude", "*"],  # marks edits without a commit
                            cwd=Path(__file__).resolve().parent, capture_output=True, text=True)
    return {"device": device, "machine": platform.machine(), "system": platform.system(),
            "python": platform.python_version(), **versions,
            "commit": commit.stdout.strip() or None, "date": date.today().isoformat()}


def is_finished(path: Path, used: dict) -> bool:
    """Whether *path* holds a finished run. One that was made with other settings is an error."""
    if not path.is_file():
        return False
    run = json.loads(path.read_text())
    if run["settings"] != used:
        raise SystemExit(f"{path} was made with {run['settings']}, not with {used}. "
                         "Choose another --output, or delete the file.")
    return "end" in run


# The command


def parse_args(task: type[Task], description: str = "", argv=None):
    """Parse a comparison run with model and scorer choices for the selected task."""
    models = [model.name for model in MODELS.values() if model.category == task.category.name]
    scores = [name for name, score in SCORES.items() if task.category.name in score.categories]
    parser = example_parser(task, description)
    parser.add_argument("model", choices=models, metavar="MODEL", help=", ".join(models))
    parser.add_argument("--scores", nargs="+", choices=scores, metavar="SCORE", help=", ".join(scores))
    parser.add_argument("--width", choices=WIDTH_SCORERS, metavar="WIDTH",
                        help="Let another width scorer choose the channels in the runs of trial, order and random scores")
    parser.add_argument("--channels", nargs="+", choices=WIDTH_SCORERS, metavar="WIDTH",
                        help="Instead of runs, try each removal that must drop channels: " + ", ".join(WIDTH_SCORERS))
    parser.add_argument("--steps", type=positive, metavar="N", help="End each run after this many removals")
    parser.add_argument("--output", type=Path, default=Path("outputs/benchmarks"), help="Folder of the runs")
    args = parser.parse_args(argv)
    if args.scores is None and args.channels is None:
        args.scores = [name for name in scores if not SCORES[name].optional]
    for name in args.scores or ():
        if args.width and (SCORES[name].needs or SCORES[name].width != "aligned"):
            parser.error(f"{name} brings its own width scorer, so --width does not apply")
    return args


def main(task_class: type[Task], description: str, argv=None) -> None:
    """Make the runs that the command line asks for and that are not finished yet."""
    args = parse_args(task_class, description, argv)
    model = MODELS[args.model]
    used = settings(task_class.category, args.calib_size, args.eval_size, args.data is not None, args.steps)
    todo = []
    for name in args.scores or ():
        score = SCORES[name]
        width = WIDTH_SCORERS[args.width or score.width]
        # A run with another width scorer belongs to the comparison of the width scorers.
        path = (args.output / model.category / f"{model.stem}_{name}.json" if width.name == score.width else
                args.output / "channels" / f"{model.stem}_{name}_{width.name}.json")
        todo.append((path, score, width))
    for name in args.channels or ():
        todo.append((args.output / "channels" / f"{model.stem}_{name}.json", None, WIDTH_SCORERS[name]))

    unfinished = [entry for entry in todo if not is_finished(entry[0], used)]
    if not unfinished:
        print(f"{model.label}: all {len(todo)} runs are finished", flush=True)
        return
    own = {} if args.data is None else {"data": args.data}
    task = task_class(model.name, args.device, args.calib_size, args.eval_size, **own)
    for path, score, width in unfinished:
        print(f"{model.label}, {score.name if score else 'each removal alone'}, channels {width.name}", flush=True)
        run = {"model": model.name, "score": score.name if score else None, "width": width.name,
               "settings": used, "checkpoint": task.checkpoint, "data": task.data,
               "environment": environment(args.device)}

        def save():
            write_json(run, path)

        if score is None:
            try_channel_choices(task, width, run, save)
            run["end"] = "every removal"
        else:
            prune_and_measure(task, model, score, width, run, save, args.steps)
        save()
        release_memory(args.device)
