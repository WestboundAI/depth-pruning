"""Why addition groups? Remove each of them, or only a transform or custom group inside it.

A residual branch adds a correction to its input, ``x + f(x)``. Its addition group removes the whole
branch, so that the block computes ``x``. A part is a transform or custom group inside the branch:

    Branch          Inner part                                           Output part
    Attention       custom group q_proj, k_proj, v_proj with HeadUnit()  transform group o_proj
    MLP             custom group gate_proj, up_proj                      transform group down_proj
    ResNet block    transform group conv1                                transform group conv2

Install the ``vision`` and ``llm`` extras. Each run writes one JSON file under ``--output``.
Rerun the same command to skip completed runs::

    python examples/llms/whole_branch_vs_parts.py                  # every run
    python examples/llms/whole_branch_vs_parts.py alone_resnet18   # the runs whose names contain this
    python examples/llms/whole_branch_vs_parts.py --list           # the names of the runs

- ``alone``: each group of each branch is removed from the untouched model, measured, and put back.
  No score ranks anything.
- ``channels``: the same for the parts of six layers, with other width scorers choosing their channels.
- ``steps``: one group after the other, the cheapest per parameter first, ranked again before every
  removal, until the model is 12% smaller: addition groups, parts, or a free choice of both.

The parts choose their channels as a set, also where an MLP has more than the library's limit of
channel pairs: this file raises the limit for its runs, so that a poor choice does not handicap them.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
import zlib
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist, median

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch import nn

import depth_pruning as dp
from common.comparison import environment, must_choose_channels
from common.report import parameter_count, write_json
from common.results import ASSETS, PAGES, Drawing, fill, published, to_json
from common.runtime import RAND_SEED, release_memory, resolve_device, set_global_seeds
from common.scores import ACTIVATIONS, TRIAL, WEIGHTS, WIDTH_SCORERS, finite
from depth_pruning.custom import CustomRoot
from depth_pruning.pruning.importance.depth_scorers.trial import TrialRemovalImportance
from depth_pruning.pruning.roots import AdditionRootSpec
from depth_pruning.pruning.width import selection

WHOLE, INNER, OUTPUT = "whole", "inner", "output"
UNITS = (WHOLE, INNER, OUTPUT)
BRANCHES = ("attention", "mlp", "block")

OUTPUT_LAYERS = ("o_proj", "down_proj", "conv2")
"""The last layer of each kind of branch: its transform root is the output part, any other part is inner."""

MLP = CustomRoot("mlp", ("gate_proj", "up_proj"))
"""Each MLP's gate and up projections, removed together: the inner part of the MLP branch."""

PAIR_LIMIT = 1 << 23
"""Channel pairs up to which a part chooses its channels as a set. The library's 2**20 leaves out these MLPs."""

CHANNEL_LAYERS = (0, 1, 8, 14, 17, 27)
"""The layers whose parts the channel test tries with other width scorers."""

SMALLER = 12
"""``steps``: a run goes on until the model is this many percent smaller, so that parts can finish a branch."""

QWEN3 = "Qwen/Qwen3-0.6B"


# What a group is


def place(group: dp.PruningGroup) -> tuple[str, str]:
    """The block and the branch of *group*: ``("17", "attention")``, ``("17", "mlp")`` or ``("layer3.1", "block")``."""
    if found := re.search(r"layers\.(\d+)\.(self_attn|mlp)", group.label):
        return found[1], "attention" if found[2] == "self_attn" else "mlp"
    return re.search(r"layer\d\.\d+", group.label)[0], "block"


def unit_of(group: dp.PruningGroup) -> str:
    """Whether *group* is a whole branch, its inner part or its output part."""
    if isinstance(group.root_spec, AdditionRootSpec):
        return WHOLE
    return OUTPUT if group.label.rstrip("]").rsplit(".", 1)[-1] in OUTPUT_LAYERS else INNER


def in_order(key: tuple[str, str, str]) -> tuple:
    """A sort key for (block, branch, unit): blocks by their numbers, then the branches and units in order."""
    block, branch, unit = key
    return (tuple(int(part) if part.isdigit() else part for part in re.split(r"(\d+)", block)),
            BRANCHES.index(branch), UNITS.index(unit))


class Unranked(dp.DepthImportance):
    """Scores every group 0: a ranking with it only records each group's decision, channels included."""

    supports_addition_groups = True
    supports_addition_width = True

    def score_group(self, group) -> float:
        """Give every group equal priority so each can be tried independently."""
        return 0.0


class RandomChannels(dp.WidthActivationImportance):
    """The benchmark's random choice of channels, in a form that head units can use too."""

    aligns_channels = False

    def __init__(self, draw: int):
        super().__init__()
        self.draw = draw

    def calibrated_for(self, pruner) -> bool:
        """Random channel selection requires no calibration on any graph version."""
        return True

    def __call__(self, group) -> torch.Tensor:
        dependency, channels = group[0]
        seed = zlib.crc32(f"{self.draw} {dependency.target.name} {len(channels)}".encode())
        return torch.rand(len(channels), generator=torch.Generator().manual_seed(seed))


def width_scorer(name: str):
    """Build the named width scorer or reproduce a numbered random draw."""
    return RandomChannels(int(name[-1])) if name.startswith("random") else WIDTH_SCORERS[name].build()


@contextmanager
def pair_limit(limit: int):
    """Let the parts choose their channels as a set up to *limit* channel pairs."""
    before, selection.MAX_PAIR_COSTS = selection.MAX_PAIR_COSTS, limit
    try:
        yield
    finally:
        selection.MAX_PAIR_COSTS = before


def offered(pruner: dp.DepthPruner, whole: bool, scorer=None) -> list[dp.ScoredGroup]:
    """The whole branches, or the parts, ranked by *scorer*: by default the pruner's depth scorer."""
    pruner.residual_groups = whole
    groups = [group for group in dp.discover_pruning_groups(pruner)
              if isinstance(group.root_spec, AdditionRootSpec) == whole]
    return dp.score_pruning_groups(groups, scorer or pruner.depth_importance)


def calibrate_width(task, pruner: dp.DepthPruner, width: str) -> None:
    """Measure what the width scorer reads, if any part must choose channels."""
    pruner.residual_groups = False  # only parts choose channels
    if (width in WIDTH_SCORERS and WIDTH_SCORERS[width].needs == ACTIVATIONS
            and any(map(must_choose_channels, dp.discover_pruning_groups(pruner)))):
        pruner.calibrate_width(task.backward(pruner))


# The models


class LanguageModel:
    """A causal language model with both parts of every branch declared, measured by the loss of each C4 sequence.

    The first *calibration* sequences are what rankings may read, the next *evaluation* ones give the
    reported numbers.
    """

    def __init__(self, name: str, device: str, calibration: int = 16, evaluation: int = 32):
        from llms.runner import ATTENTION, LanguageModel as Text

        self.text = Text(name, device, calibration, evaluation, custom_roots=(ATTENTION, MLP))
        self.device, self.calibration, self.evaluation = device, self.text.calibration, self.text.evaluation
        self.probe = [batch["input_ids"] for batch in self.evaluation[:2]]
        self.checkpoint, self.data = self.text.checkpoint, self.text.data

    def pruner(self, depth, width) -> dp.DepthPruner:
        """Trace the language model with both attention and MLP groups declared."""
        return self.text.pruner(depth, width)

    def values(self, model: nn.Module, data: list | None = None) -> list[float]:
        """The loss of each sequence of *data*, by default of the evaluation."""
        return [self.text.measure(model, [batch]) for batch in (self.evaluation if data is None else data)]

    def metric(self, values: list[float]) -> float:
        """Average the losses of the evaluated token sequences."""
        return sum(values) / len(values)

    def quality(self, model: nn.Module) -> float:
        """What trial removal measures, higher is better: ``exp(-loss)`` on the calibration sequences."""
        return self.text.quality(model)

    def backward(self, pruner: dp.DepthPruner):
        """Return the language model's activation calibration callback."""
        return self.text.backward_pass(pruner)


class Classifier:
    """A torchvision classifier on the benchmark's ImageNet images, measured by top-1 in batches of 25."""

    def __init__(self, name: str, device: str, calibration: int = 512, evaluation: int = 4488):
        from cnns.runner import Classifier as Images

        self.images = Images(name, device, calibration, evaluation)
        self.device, self.evaluation = device, self.images.evaluation
        self.probe = [next(iter(self.evaluation))[0]]
        self.checkpoint, self.data = self.images.checkpoint, self.images.data

    def pruner(self, depth, width) -> dp.DepthPruner:
        """Trace a fresh classifier with the given group and channel scorers."""
        return self.images.pruner(depth, width)

    @torch.no_grad()
    def values(self, model: nn.Module, data=None) -> list[int]:
        """The number of right answers in each batch."""
        model.eval()
        return [int((model(images).argmax(1) == labels).sum()) for images, labels in data or self.evaluation]

    def metric(self, values: list[int]) -> float:
        """Divide the total number of correct predictions by the evaluation set size."""
        return sum(values) / len(self.evaluation)

    def backward(self, pruner: dp.DepthPruner):
        """Return the classifier's activation calibration callback."""
        return self.images.backward_pass(pruner)


def make_task(name: str, device: str):
    """Select the image or language benchmark for the requested model."""
    return Classifier(name, device) if name.startswith("resnet") else LanguageModel(name, device)


# What a branch adds


class Operands(torch.fx.Interpreter):
    """Runs a traced model up to one addition and returns the values that it adds."""

    def __init__(self, model: torch.fx.GraphModule, addition: str):
        super().__init__(model)
        self.addition, self.found = addition, None

    def run_node(self, node):
        """Keep the operands of the target addition and stop there."""
        if node.name == self.addition:
            self.found = {arg.name: self.env[arg].detach().float().cpu() for arg in node.args
                          if isinstance(arg, torch.fx.Node)}
            raise StopIteration
        return super().run_node(node)

    @classmethod
    def read(cls, model: torch.fx.GraphModule, addition: str, inputs: torch.Tensor) -> dict | None:
        """Return the named sum's operands on CPU, or ``None`` if unavailable."""
        runner = cls(model, addition)
        if not any(node.name == addition for node in model.graph.nodes):
            return None
        try:
            with torch.no_grad():
                runner.run(inputs)
        except StopIteration:
            pass
        return runner.found


class Corrections:
    """What each branch adds at its addition, and what a removal leaves of it, on the probe inputs."""

    def __init__(self, task, pruner: dp.DepthPruner):
        self.task, self.pruner, self.untouched = task, pruner, {}
        self.sites = {place(item.group): (item.group.root_spec.add_node_name, item.group.root_spec.measurement_pair[0])
                      for item in offered(pruner, True, Unranked())}  # the addition and its kept input, by name

    def _read(self, model: nn.Module, branch: tuple[str, str]) -> list[tuple[torch.Tensor, torch.Tensor]] | None:
        """The kept input and the correction at the branch's addition, for each probe input."""
        addition, kept = self.sites[branch]
        pairs = []
        for inputs in self.task.probe:
            found = Operands.read(model, addition, inputs)
            if found is None or kept not in found or len(found) != 2:
                return None
            pairs.append((found[kept], next(value for name, value in found.items() if name != kept)))
        return pairs

    def remember(self, branch: tuple[str, str]) -> None:
        """Read what *branch* adds on the model as it is. Call it before a trial; only the last branch is kept."""
        if branch in self.sites and branch not in self.untouched:
            self.untouched = {branch: self.pruner.measure(lambda model: self._read(model, branch))}

    def compare(self, model: nn.Module, branch: tuple[str, str]) -> dict | None:
        """``error`` = |f - g|²/|f|², ``left`` = |g|/|f| and their cosine, for the original correction f and what is left, g."""
        original = self.untouched.get(branch)
        now = None if original is None else self._read(model, branch)
        if original is None or now is None:
            return None
        error = size = dot = left = 0.0
        unchanged = True
        for (x, f), (y, g) in zip(original, now):
            unchanged &= torch.equal(x, y)
            error += float(((f - g) ** 2).sum())
            size += float((f ** 2).sum())
            dot += float((f * g).sum())
            left += float((g ** 2).sum())
        return {"error": error / size, "left": math.sqrt(left / size),
                "cosine": dot / math.sqrt(size * left) if left else None, "input_unchanged": unchanged}


# Test 1: each unit alone


def try_alone(task, pruner: dp.DepthPruner, group: dp.PruningGroup, corrections: Corrections | None) -> dict:
    """Remove *group* from the model as it is, measure, and put it back."""
    block, branch = place(group)
    unit = unit_of(group)
    row = {"block": block, "branch": branch, "unit": unit, "label": group.label}
    if group.unsupported_reason:
        return {**row, "refused": group.unsupported_reason}
    if corrections and unit != WHOLE:
        corrections.remember((block, branch))
    pruner.residual_groups = unit == WHOLE
    before, start = parameter_count(pruner.model), time.perf_counter()

    def measure(model):
        left = corrections.compare(model, (block, branch)) if corrections and unit != WHOLE else None
        return parameter_count(model), task.values(model), left

    found = group.trial(measure)
    row["seconds"] = round(time.perf_counter() - start, 1)
    if found is None:
        return {**row, "refused": group.unsupported_reason}
    return {**row, "regime": group.decision.regime.name, "freed": before - found[0], "values": found[1],
            **({"correction": found[2]} if found[2] else {})}


def pick(pruner: dp.DepthPruner, branch: tuple[str, str], unit: str) -> dp.ScoredGroup:
    """One unit of one branch, ranked alone: the other groups may need channels that nobody measured."""
    pruner.residual_groups = unit == WHOLE
    groups = [group for group in dp.discover_pruning_groups(pruner)
              if unit_of(group) == unit and place(group) == branch]
    [item] = dp.score_pruning_groups(groups, pruner.depth_importance)
    return item


def both_parts(task, width: str, branches: list[tuple[str, str]]) -> list[dict]:
    """Both parts of a branch, one after the other, against the whole branch, each on a fresh model.

    The last of *branches* loses its inner part first, the one before it its output part first.
    """
    rows = []
    for branch, order in zip(branches[-2:], ((OUTPUT, INNER), (INNER, OUTPUT))):
        pruner = task.pruner(Unranked(), width_scorer(width))
        whole = try_alone(task, pruner, pick(pruner, branch, WHOLE).group, None)
        calibrate_width(task, pruner, width)
        first, before = pick(pruner, branch, order[0]), parameter_count(pruner.model)
        pruner.residual_groups = False
        pruner.step(groups=[first])
        freed_first, after_first = before - parameter_count(pruner.model), pruner.measure(task.values)
        # The second part removes what is left of the branch, so it needs no channels and no calibration.
        second = try_alone(task, pruner, pick(pruner, branch, order[1]).group, None)
        rows.append({"block": branch[0], "branch": branch[1], "order": list(order), "whole": whole,
                     "freed_first": freed_first, "after_first": after_first, "second": second,
                     "same_values": second.get("values") == whole.get("values")})
        del pruner, first
        release_memory(task.device)
        both = f"{task.metric(second['values']):.4f}" if "values" in second else f"refused: {second.get('refused')}"
        print(f"  {branch[0]} {branch[1]}, {order[0]} then {order[1]} ({second.get('regime')}): {both}; "
              f"whole branch {task.metric(whole['values']):.4f}; the same values: {rows[-1]['same_values']}", flush=True)
    return rows


def run_alone(task, run: Run, record: dict, save) -> None:
    """Every unit of every branch, each removed alone from the untouched model and put back."""
    pruner = task.pruner(Unranked(), width_scorer(run.width))
    calibrate_width(task, pruner, run.width)
    record["parameters"] = parameter_count(pruner.model)
    record["untouched"] = pruner.measure(task.values)
    base = task.metric(record["untouched"])
    print(f"  untouched: {base:.4f}, {record['parameters']:,} parameters", flush=True)
    corrections = Corrections(task, pruner) if run.test == "alone" else None
    units = [item.group for whole in (True, False) for item in offered(pruner, whole)
             if run.test == "alone" or (not whole and int(place(item.group)[0]) in CHANNEL_LAYERS)]
    record["offered"] = {unit: sum(unit_of(group) == unit for group in units) for unit in UNITS}
    record["units"] = []
    for group in sorted(units, key=lambda group: in_order((*place(group), unit_of(group)))):
        row = try_alone(task, pruner, group, corrections)
        record["units"].append(row)
        save()
        change = f"{task.metric(row['values']) - base:+.4f}, frees {row['freed'] / 1e6:.2f} M" if "values" in row \
            else f"refused: {row['refused']}"
        print(f"  {row['block']:>8} {row['branch']:9} {row['unit']:6} {change}, {row.get('seconds', 0):.0f} s", flush=True)
    record["unchanged"] = pruner.measure(task.values) == record["untouched"]
    print(f"  the untouched model measured again gives the same values: {record['unchanged']}", flush=True)
    if run.test == "alone":
        measured = {}
        for row in record["units"]:
            if "values" in row:
                measured.setdefault((row["block"], row["branch"]), set()).add(row["unit"])
        branches = sorted((key for key, found in measured.items() if found == set(UNITS)),
                          key=lambda key: in_order((*key, WHOLE)))
        del pruner, corrections
        release_memory(task.device)
        record["both_parts"] = both_parts(task, run.width, branches)


# Test 2: one unit after the other


def freed(pruner: dp.DepthPruner, group: dp.PruningGroup, counted: dict) -> int | None:
    """The parameters that *group*'s removal frees, counted on the edited model.

    The count depends only on the group and how many channels it drops, so each is counted once.
    """
    decision = group.decision
    key = (group.label, decision.regime, tuple(len(edit.seed.indices) for edit in decision.edits))
    if key not in counted:
        before, after = parameter_count(pruner.model), group.trial(parameter_count)
        counted[key] = None if after is None else before - after
    return counted[key]


def run_steps(task, run: Run, record: dict, save) -> None:
    """Remove the cheapest unit per parameter, rank again, and repeat until the model is ``SMALLER`` % smaller.

    ``trial`` ranks by the calibration loss that each removal leaves, as trial removal per parameter does
    in the benchmark; a free choice ranks whole branches and parts together by the same rule.
    ``activation`` ranks by activation Taylor per parameter.
    """
    kinds = {"whole": (True,), "parts": (False,), "free": (True, False)}[run.units]
    width = width_scorer(run.width)
    if run.rank == "trial":
        scorers = {whole: TrialRemovalImportance(task.quality) for whole in kinds}
        pruner = task.pruner(scorers[kinds[0]], width)
    else:
        pruner = task.pruner(dp.DepthActivationImportance(width_scorer=width), width)
    start, counted = parameter_count(pruner.model), {}

    def measure() -> None:
        record["params"].append(parameter_count(pruner.model))
        record["calibration"].append(task.metric(pruner.measure(lambda model: task.values(model, task.calibration))))
        record["values"].append(pruner.measure(task.values))
        save()

    record.update(params=[], calibration=[], values=[], removed=[], candidates=[], offered=[], seconds=[])
    measure()
    while record["params"][-1] > start * (1 - SMALLER / 100):
        begin, options, counts = time.perf_counter(), [], {}
        if run.rank == "trial":
            if False in kinds:
                calibrate_width(task, pruner, run.width)
            trials = []
            for whole in kinds:
                ranked = {item.group.root_key: item for item in offered(pruner, whole, scorers[whole])}
                counts[WHOLE if whole else "parts"] = len(ranked)
                trials += [(whole, ranked[trial.root_key], trial) for trial in scorers[whole].trials
                           if trial.after is not None and math.isfinite(trial.after) and trial.freed and trial.freed > 0]
            best = max((trial.after for _, _, trial in trials), default=0.0)
            options = [(math.log(trial.before / trial.after) / trial.freed, whole, item)
                       for whole, item, trial in trials if best > 0 and trial.after >= best / 2]
        else:
            whole = kinds[0]
            pruner.residual_groups = whole
            pruner.calibrate(task.backward(pruner))
            ranked = offered(pruner, whole)
            counts[WHOLE if whole else "parts"] = len(ranked)
            for item in finite(ranked):
                if count := freed(pruner, item.group, counted):
                    options.append((item.importance / count, whole, item))
        removed = None
        for _, whole, item in sorted(options, key=lambda option: option[0]):
            name = [*place(item.group), unit_of(item.group), item.group.label]  # Save the label while the layer still exists.
            try:
                pruner.residual_groups = whole
                pruner.step(groups=[item])
                removed = name
                break
            except (RuntimeError, ValueError, IndexError) as error:
                if "out of memory" in str(error):
                    raise
                print(f"  {name[-1]} stays: {error}", flush=True)
        pruner.model.zero_grad(set_to_none=True)
        release_memory(task.device)
        if removed is None:
            record["end"] = "no group left"
            return
        record["removed"].append(removed)
        record["candidates"].append(len(options))
        record["offered"].append(counts)
        record["seconds"].append(round(time.perf_counter() - begin, 1))
        measure()
        print(f"  {len(record['removed']):2d}  {removed[0]:>3} {removed[1]:9} {removed[2]:6} "
              f"loss {task.metric(record['values'][-1]):.4f}, {100 * (1 - record['params'][-1] / start):.2f}% "
              f"removed, {record['seconds'][-1]:.0f} s", flush=True)
    record["end"] = "size"


# The runs


@dataclass(frozen=True)
class Run:
    """One run: its test, its model, the groups that may go and its scorers."""
    test: str
    model: str
    units: str = ""
    """``steps``: whole, parts or free."""
    rank: str = ""
    """``steps``: trial or activation."""
    width: str = "aligned"
    """The width scorer that chooses the channels of the parts."""

    @property
    def name(self) -> str:
        """Build a run identifier that distinguishes group, ranking and channel variants."""
        return "_".join(part for part in (self.test, self.model.rsplit("/", 1)[-1], self.units, self.rank,
                                          self.width if self.test == "channels" else "") if part)

    def settings(self, task) -> dict:
        """What the run is made with: a finished run with other settings is an error."""
        found = {"evaluation": len(task.evaluation), "seed": RAND_SEED, "pair_limit": PAIR_LIMIT}
        if isinstance(task, LanguageModel):
            found["calibration"] = len(task.calibration)
        if self.test == "channels":
            found["layers"] = list(CHANNEL_LAYERS)
        if self.test == "steps":
            found["smaller"] = SMALLER
        return found


RUNS = [
    Run("alone", QWEN3),
    Run("alone", "resnet18"),
    Run("alone", "Qwen/Qwen2.5-0.5B"),
    *(Run("steps", QWEN3, units, rank) for units, rank in (
        ("whole", "trial"), ("whole", "activation"), ("parts", "activation"), ("parts", "trial"), ("free", "trial"))),
    *(Run("channels", QWEN3, width=width) for width in ("one-by-one", "weight-magnitude", "random-1", "random-2")),
]


# The report

DOCUMENT = PAGES / "whole-branches-vs-parts.md"
RESULTS = ASSETS / "results" / "whole_branch_vs_parts.json"
FIGURES = {"alone": "whole-branch-vs-parts.svg", "steps": "whole-branch-vs-parts-steps.svg"}

LABELS = {QWEN3: "Qwen3-0.6B", "Qwen/Qwen2.5-0.5B": "Qwen2.5-0.5B", "resnet18": "ResNet-18"}
PART_NAMES = {("attention", INNER): "Custom: `q_proj`, `k_proj`, `v_proj`", ("attention", OUTPUT): "Transform: `o_proj`",
              ("mlp", INNER): "Custom: `gate_proj`, `up_proj`", ("mlp", OUTPUT): "Transform: `down_proj`",
              ("block", INNER): "Transform: `conv1`", ("block", OUTPUT): "Transform: `conv2`"}
"""Each part by the kind of its group."""
ARMS = {"whole": "Addition groups", "parts": "Transform and custom groups", "free": "Free choice"}
RANKS = {"trial": "Trial removal, per parameter", "activation": "Activation Taylor, per parameter"}
WIDTH_LABELS = {"aligned": "Activation Taylor, as a set (all other runs)",
                "one-by-one": "Activation Taylor, one by one (the library's choice for these MLPs)",
                "weight-magnitude": "Weight magnitude", "random-1": "Random, first draw", "random-2": "Random, second draw"}
SUPERSCRIPTS = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
SIZES = 200
"""``steps``: target sizes from 0 to 10% smaller, evenly spread."""


def table(head: list[str], rows: list[list[str]], words: int = 1) -> str:
    """A Markdown table whose first *words* columns hold words, and the others numbers."""
    return "\n".join("| " + " | ".join(row) + " |"
                     for row in (head, ["---"] * words + ["---:"] * (len(head) - words), *rows))


def name_of(record: dict) -> str:
    """The name of the run behind *record*. In ``alone`` and ``channels`` records, ``units`` holds the measured rows."""
    units = record["units"] if isinstance(record["units"], str) else ""
    return Run(record["test"], record["model"], units, record["rank"] or "", record["width"]).name


def collect(folder: Path) -> dict[str, dict]:
    """The finished runs in *folder*, by name."""
    found = {}
    for run in RUNS:
        path = folder / f"{run.name}.json"
        if path.is_file() and "end" in (record := json.loads(path.read_text())):
            found[run.name] = record
    return found


def committed() -> dict[str, dict]:
    """The runs behind the document."""
    return {name_of(record): record for record in json.loads(RESULTS.read_text())} if RESULTS.is_file() else {}


def t_quantile(freedom: int) -> float:
    """The two-sided 95% quantile of Student's t, from the normal one: within 0.003 from 10 degrees of freedom on."""
    z = NormalDist().inv_cdf(0.975)
    return z + (z ** 3 + z) / (4 * freedom) + (5 * z ** 5 + 16 * z ** 3 + 3 * z) / (96 * freedom ** 2)


def gap(record: dict, worse: list[float], better: list[float]) -> tuple[float, float]:
    """How much more *worse* hurts than *better*, measured on the same items, and the half width of its 95% interval.

    Items are sequences, with a loss each, or batches of images, with their right answers. The result is in
    loss, or in points of top-1.
    """
    count, sign, unit = (record["settings"]["evaluation"], -1, 100.0) if record["model"].startswith("resnet") else \
        (len(better), 1, 1.0)
    found = [sign * unit * (a - b) for a, b in zip(worse, better, strict=True)]
    centre = sum(found) / len(found)
    spread = sum((value - centre) ** 2 for value in found) / (len(found) - 1)
    return sum(found) / count, t_quantile(len(found) - 1) * math.sqrt(len(found) * spread) / count


def comparisons(record: dict) -> list[dict]:
    """Each measured part against its whole branch: what each costs, and which hurts less.

    The cost is the loss rise, or the drop of top-1 in points. A comparison whose interval holds zero is open.
    """
    measured = {(row["block"], row["branch"], row["unit"]): row for row in record["units"] if "values" in row}
    found = []
    for (block, branch, unit), part in measured.items():
        whole = measured.get((block, branch, WHOLE))
        if unit == WHOLE or whole is None:
            continue
        more, half = gap(record, part["values"], whole["values"])
        cost = {name: gap(record, row["values"], record["untouched"])[0] for name, row in ((unit, part), (WHOLE, whole))}
        found.append({"block": block, "branch": branch, "unit": unit, "part": cost[unit], "whole": cost[WHOLE],
                      "more": more, "half": half, "winner": WHOLE if more > half else unit if more < -half else None,
                      "part_freed": part["freed"], "whole_freed": whole["freed"],
                      "per_parameter": WHOLE if cost[WHOLE] / whole["freed"] < cost[unit] / part["freed"] else unit,
                      "correction": part.get("correction")})
    return sorted(found, key=lambda row: in_order((row["block"], row["branch"], row["unit"])))


def where(record: dict, row: dict) -> str:
    """Format a residual block name or decoder layer number for the report."""
    return f"`{row['block']}`" if record["model"].startswith("resnet") else f"layer {row['block']}"


def alone_table(runs: dict[str, dict]) -> str:
    """For each model and kind of part: how often the whole branch hurts less, the comparison is open, or the part hurts less."""
    rows = []
    for model, label in LABELS.items():
        if (record := runs.get(Run("alone", model).name)) is None:
            continue
        found = comparisons(record)
        for key, part in PART_NAMES.items():
            mine = [row for row in found if (row["branch"], row["unit"]) == key]
            if mine:
                rows.append([label, part, str(len(mine)), str(sum(row["winner"] == WHOLE for row in mine)),
                             str(sum(row["winner"] is None for row in mine)), str(sum(row["winner"] == key[1] for row in mine)),
                             str(sum(row["per_parameter"] == WHOLE for row in mine))])
    return table(["Model", "Removed instead of the addition group", "All", "Addition hurts less", "Open",
                  "Addition hurts more", "Addition hurts less per parameter"], rows, words=2)


def part_wins(runs: dict[str, dict]) -> str:
    """Every comparison that a part wins, and every open one: what each costs, and the difference with its interval."""
    rows = []
    for model, label in LABELS.items():
        if (record := runs.get(Run("alone", model).name)) is None:
            continue
        digits = 1 if model.startswith("resnet") else 3
        for row in comparisons(record):
            if row["winner"] != WHOLE:
                rows.append([label, where(record, row), PART_NAMES[row["branch"], row["unit"]],
                             "Addition hurts more" if row["winner"] else "Open", f"{row['part']:.{digits}f}",
                             f"{row['whole']:.{digits}f}", f"{row['more']:+.{digits}f} ± {row['half']:.{digits}f}"])
    if not rows:
        return "The addition group hurts less in every comparison."
    return table(["Model", "Where", "Group", "Result", "Its cost", "Addition cost", "Difference"], rows, words=4)


def corrections_table(runs: dict[str, dict]) -> str:
    """What a part leaves of the correction f that its branch added: the median error and cosine of what is left, g."""
    rows = []
    for model, label in LABELS.items():
        if (record := runs.get(Run("alone", model).name)) is None:
            continue
        found = comparisons(record)
        for key, part in PART_NAMES.items():
            left = [row["correction"] for row in found if (row["branch"], row["unit"]) == key and row["correction"]]
            if left:
                rows.append([label, part, f"{median(item['error'] for item in left):.2f}",
                             f"{median(item['left'] for item in left):.2f}",
                             f"{median(item['cosine'] for item in left if item['cosine'] is not None):+.2f}"])
    return table(["Model", "Group removed", "Median error, ‖f − g‖² / ‖f‖²", "Median size, ‖g‖ / ‖f‖",
                  "Median cosine of f and g"], rows, words=2)


def equal_size(record: dict, limit: float = 10) -> list[int] | None:
    """For each of ``SIZES`` targets up to *limit* % smaller: the model with the lowest calibration loss that is that small."""
    chosen = []
    for step in range(1, SIZES + 1):
        target = record["params"][0] * (1 - limit * step / SIZES / 100)
        small = [index for index, size in enumerate(record["params"]) if size <= target]
        if not small:
            return None
        chosen.append(min(small, key=lambda index: record["calibration"][index]))
    return chosen


def averaged(record: dict) -> list[float] | None:
    """The loss of each sequence, averaged over the target sizes."""
    chosen = equal_size(record)
    if chosen is None:
        return None
    return [sum(record["values"][index][item] for index in chosen) / len(chosen) for item in range(len(record["values"][0]))]


def half_removed(record: dict, count: int) -> int:
    """The branches that lost one part and not the rest in the first *count* removals."""
    parts, finished = {}, set()
    for block, branch, unit, _ in record["removed"][:count]:
        if unit == WHOLE:
            finished.add((block, branch))
        else:
            parts.setdefault((block, branch), set()).add(unit)
    return sum(units != {INNER, OUTPUT} and key not in finished for key, units in parts.items())


def steps_table(runs: dict[str, dict]) -> str:
    """The loss averaged over the sizes from 0 to 10% smaller, and the difference from whole branches with its interval."""
    rows = []
    for rank, title in RANKS.items():
        whole = runs.get(Run("steps", QWEN3, "whole", rank).name)
        cells = []
        for units in ("whole", "parts", "free"):
            record = runs.get(Run("steps", QWEN3, units, rank).name)
            if record is None or (mine := averaged(record)) is None:
                cells.append("–")
                continue
            text = f"{sum(mine) / len(mine):.3f}"
            if units != "whole" and whole is not None and record["removed"] == whole["removed"]:
                text += " (the same removals)"
            elif units != "whole" and whole is not None and (theirs := averaged(whole)) is not None:
                more, half = gap(record, mine, theirs)
                text += f" ({more:+.3f} ± {half:.3f})"
            cells.append(text)
        rows.append([title, *cells])
    return table(["Ranking", *(ARMS[units] for units in ("whole", "parts", "free"))], rows)


def removals_table(runs: dict[str, dict]) -> str:
    """What each run removed until it was 10% smaller: whole branches, parts, the branches left half removed,
    and the time as a multiple of that with whole branches alone."""
    rows = []
    for rank, title in RANKS.items():
        times = {}
        for units in ("whole", "parts", "free"):
            if (record := runs.get(Run("steps", QWEN3, units, rank).name)) is None or (chosen := equal_size(record)) is None:
                continue
            count = chosen[-1]
            removed = [unit for _, _, unit, _ in record["removed"][:count]]
            times[units] = sum(record["seconds"][:count])
            rows.append([title, ARMS[units], str(count), str(removed.count(WHOLE)), str(count - removed.count(WHOLE)),
                         str(half_removed(record, count)), f"{100 * (1 - record['params'][count] / record['params'][0]):.1f}%",
                         f"{times[units] / times['whole']:.1f}×" if "whole" in times else "–"])
    return table(["Ranking", "Offered", "Removals", "Addition", "Other", "Branches half removed", "Smaller by",
                  "Time"], rows, words=2)


def channels_table(runs: dict[str, dict]) -> str:
    """For each way of choosing channels: how often a part of the channel test's layers hurts less than its whole branch."""
    alone = runs.get(Run("alone", QWEN3).name)
    if alone is None:
        return "–"
    sources = {"aligned": alone, **{width: record for width in ("one-by-one", "weight-magnitude", "random-1", "random-2")
                                    if (record := runs.get(Run("channels", QWEN3, width=width).name)) is not None}}
    wholes = {(row["block"], row["branch"]): row["values"] for row in alone["units"] if row["unit"] == WHOLE and "values" in row}
    layers = {str(layer) for layer in CHANNEL_LAYERS}
    rows = []
    for width, record in sources.items():
        winners = []
        for row in record["units"]:
            if row["block"] in layers and row["unit"] != WHOLE and "values" in row and (row["block"], row["branch"]) in wholes:
                more, half = gap(record, row["values"], wholes[row["block"], row["branch"]])
                winners.append(WHOLE if more > half else row["unit"] if more < -half else None)
        rows.append([WIDTH_LABELS[width], str(len(winners)), str(winners.count(WHOLE)), str(winners.count(None)),
                     str(len(winners) - winners.count(WHOLE) - winners.count(None))])
    return table(["Width scorer", "Comparisons", "Addition hurts less", "Open", "Addition hurts more"], rows)


def channels_best(runs: dict[str, dict]) -> str:
    """How often the best channel choice still hurts more than the whole branch."""
    found = [record for record in (runs.get(Run("alone", QWEN3).name),
                                   *(runs.get(Run("channels", QWEN3, width=width).name)
                                     for width in ("one-by-one", "weight-magnitude", "random-1", "random-2"))) if record]
    if len(found) < 2:
        return "–"
    costs = {}
    for record in found:
        for row in record["units"]:
            if "values" in row and row["block"] in {str(layer) for layer in CHANNEL_LAYERS}:
                costs.setdefault((row["block"], row["branch"], row["unit"]), []).append(
                    gap(record, row["values"], record["untouched"])[0])
    wholes = {key[:2]: min(values) for key, values in costs.items() if key[2] == WHOLE}
    parts = {key: min(values) for key, values in costs.items() if key[2] != WHOLE and len(values) == len(found)}
    if not parts:
        return "–"
    beaten = sorted((key for key, best in parts.items() if best <= wholes[key[:2]]), key=in_order)
    text = (f"With the best of the {len(found)} choices for each group, picked after seeing these results, the addition group "
            f"still hurts less in {len(parts) - len(beaten)} of {len(parts)} comparisons.")
    if beaten:
        text += " The exceptions: " + "; ".join(f"{PART_NAMES[branch, unit].split(': ')[1]} in layer {block}"
                                               for block, branch, unit in beaten) + "."
    return text


def tables(runs: dict[str, dict]) -> dict[str, str]:
    """Every generated part of the document, by the name of its place."""
    return {"alone": alone_table(runs), "part wins": part_wins(runs), "corrections": corrections_table(runs),
            "steps": steps_table(runs), "removals": removals_table(runs), "channels": channels_table(runs),
            "channels best": channels_best(runs)}


# Figures


def decades(values: list[float]) -> tuple[int, int]:
    """The powers of ten around the positive *values*."""
    positive = [value for value in values if value > 0]
    return math.floor(math.log10(min(positive))), math.ceil(math.log10(max(positive)))


def vertical(drawing: Drawing, x: float, y: float, words: str) -> None:
    """Text that reads upwards, centred on (x, y)."""
    drawing.parts.append(f'<text x="{x:g}" y="{y:g}" font-size="12" text-anchor="middle" '
                         f'transform="rotate(-90 {x:g} {y:g})" {drawing.paint(fill="muted")}>{words}</text>')


def scatter(runs: dict[str, dict]) -> str:
    """One panel per model: what removing a part costs, against what removing its whole branch costs."""
    models = [model for model in LABELS if Run("alone", model).name in runs]
    wide, between, left, top = 216, 86, 72, 112
    drawing = Drawing("Each transform and custom group against the addition group around it: the cost of removing "
                      "the one, against the cost of removing the other",
                      left + len(models) * wide + (len(models) - 1) * between + 8, top + wide + 44)
    drawing.text(0, 12, "Each dot is one transform or custom group, removed alone from the untouched model.")
    drawing.text(0, 30, "Above the dashed line, removing it hurts more than removing the addition group around it.")
    for x, ink, words in ((0, ACTIVATIONS, "Transform: o_proj, down_proj, conv1, conv2"), (300, WEIGHTS, "Custom: Q/K/V, gate and up")):
        drawing.dot(x + 5, 55, 4, ink, "surface")
        drawing.text(x + 16, 59, words, ink="text")
    for index, model in enumerate(models):
        record, x0 = runs[Run("alone", model).name], left + index * (wide + between)
        found = comparisons(record)
        low, high = decades([value for row in found for value in (row["part"], row["whole"])])

        def at(value: float) -> float:
            return (math.log10(max(value, 10 ** low)) - low) / (high - low)

        for power in range(low, high + 1):
            place_ = at(10 ** power) * wide
            drawing.line([(x0 + place_, top), (x0 + place_, top + wide)], "grid")
            drawing.line([(x0, top + wide - place_), (x0 + wide, top + wide - place_)], "grid")
            words = f"{10 ** power:g}" if power >= -3 else f"10{str(power).translate(SUPERSCRIPTS)}"
            drawing.text(x0 + place_, top + wide + 16, words, anchor="middle")
            drawing.text(x0 - 6, top + wide - place_ + 4, words, anchor="end")
        drawing.line([(x0, top + wide), (x0 + wide, top)], "axis", dash="5 4")
        for row in found:
            drawing.dot(round(x0 + at(row["whole"]) * wide, 1), round(top + wide * (1 - at(row["part"])), 1), 3.5,
                        WEIGHTS if PART_NAMES[row["branch"], row["unit"]].startswith("Custom") else ACTIVATIONS, "surface")
        drawing.text(x0, top - 26, LABELS[model], 13, "text", weight=600)
        drawing.text(x0, top - 10, "Top-1 drop, points" if model.startswith("resnet") else "Loss rise")
        drawing.text(x0 + wide / 2, top + wide + 34, "Addition group removed", anchor="middle")
        vertical(drawing, x0 - 50, top + wide / 2, "Transform or custom group removed")
    return drawing.svg()


def curves(runs: dict[str, dict]) -> str:
    """One panel per ranking: the loss while the parameters go."""
    inks = {"whole": TRIAL, "parts": ACTIVATIONS, "free": WEIGHTS}
    dashes = {"free": "6 4"}  # free choice may take the very path of addition groups, which must show through
    panels = []
    for rank, title in RANKS.items():
        lines = {}
        for units in inks:
            if (record := runs.get(Run("steps", QWEN3, units, rank).name)) is not None:
                lines[units] = [(100 * (1 - size / record["params"][0]), sum(values) / len(values))
                                for size, values in zip(record["params"], record["values"])]
        if lines:
            panels.append((title, "Parameters removed, %", SMALLER + 2, lines))
    wide, high, between, left, top = 228, 170, 72, 48, 92
    drawing = Drawing("The loss of Qwen3-0.6B while it shrinks, for addition groups, transform and custom groups, and a free choice",
                      left + len(panels) * wide + (len(panels) - 1) * between + 8, top + high + 44)
    drawing.text(0, 12, "Held-out loss of Qwen3-0.6B, lower is better. Each dot is one model.")
    for units, x in (("whole", 0), ("free", 140), ("parts", 250)):
        drawing.line([(x, 37), (x + 24, 37)], inks[units], 2, dashes.get(units, ""))
        drawing.text(x + 30, 41, ARMS[units], ink="text")
    for index, (title, axis, last, lines) in enumerate(panels):
        x0 = left + index * (wide + between)
        values = [loss for points in lines.values() for x, loss in points if x <= last]
        low, high_ = math.floor(min(values) * 10) / 10, math.ceil(max(values) * 10) / 10
        step = next(step for step in (0.1, 0.2, 0.25, 0.5, 1.0, 2.0) if (high_ - low) / step <= 5)
        low, high_ = math.floor(low / step) * step, math.ceil(high_ / step) * step
        mark = low
        while mark <= high_ + 1e-9:
            y = top + high * (1 - (mark - low) / (high_ - low))
            drawing.line([(x0, y), (x0 + wide, y)], "grid" if mark > low else "axis")
            drawing.text(x0 - 6, y + 4, f"{mark:.2f}".rstrip("0").rstrip("."), anchor="end")
            mark += step
        for tick in range(0, last + 1, 5):
            drawing.text(x0 + wide * tick / last, top + high + 16, f"{tick}", anchor="middle")
        for units, points in lines.items():
            shown = [(round(x0 + wide * min(x, last) / last, 1), round(top + high * (1 - (loss - low) / (high_ - low)), 1))
                     for x, loss in points if x <= last + 1e-9]
            drawing.line(shown, inks[units], 2, dashes.get(units, ""))
            for x, y in shown:
                drawing.dot(x, y, 2.5, *(("surface", inks[units]) if units in dashes else (inks[units], "surface")))
        drawing.text(x0, top - 26, title, 13, "text", weight=600)
        drawing.text(x0 + wide / 2, top + high + 34, axis, anchor="middle")
    return drawing.svg()


def figures(runs: dict[str, dict]) -> dict[str, str]:
    """Every figure, by its file name."""
    drawn = {}
    if any(Run("alone", model).name in runs for model in LABELS):
        drawn[FIGURES["alone"]] = scatter(runs)
    if any(name.startswith("steps_") for name in runs):
        drawn[FIGURES["steps"]] = curves(runs)
    return drawn


def rounded(value):
    """*value* with every number rounded to six decimals, which the tables do not need."""
    if isinstance(value, float):
        return round(value, 6)
    if isinstance(value, list):
        return [rounded(item) for item in value]
    if isinstance(value, dict):
        return {key: rounded(item) for key, item in value.items()}
    return value


def write(runs: dict[str, dict]) -> None:
    """Put *runs* into the data file, beside the committed ones, and build the document's tables and figures from them."""
    found = {**committed(), **{name: published(rounded(record)) for name, record in runs.items()}}
    found = {run.name: found[run.name] for run in RUNS if run.name in found}
    RESULTS.parent.mkdir(exist_ok=True)
    RESULTS.write_text(to_json(list(found.values())))
    for name, svg in figures(found).items():
        (ASSETS / "figures" / name).write_text(svg)
    DOCUMENT.write_text(fill(DOCUMENT.read_text(), tables(found)))


def is_finished(path: Path, settings: dict) -> bool:
    """Return whether the file holds a completed run. Exit if it was made with other settings."""
    if not path.is_file():
        return False
    found = json.loads(path.read_text())
    if found["settings"] != settings:
        raise SystemExit(f"{path} was made with {found['settings']}, not with {settings}. "
                         "Choose another --output, or delete the file.")
    return "end" in found


def parse_args(argv=None):
    """Parse run filters, device options and report settings."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="*", metavar="RUN", help="Only the runs whose names contain one of these")
    parser.add_argument("--list", action="store_true", help="Print the names of the runs and stop")
    parser.add_argument("--device", type=resolve_device, default="auto", help="auto is cuda, else mps, else cpu")
    parser.add_argument("--output", type=Path, default=Path("outputs/benchmarks/whole_branch_vs_parts"),
                        help="Folder of the runs")
    parser.add_argument("--report", action="store_true",
                        help="Print the tables of the finished runs in --output, or of the committed ones, and stop")
    parser.add_argument("--write", action="store_true",
                        help="With --report: put the runs into the results page, its data file and its figures")
    args = parser.parse_args(argv)
    if args.write and not args.report:
        parser.error("--write goes with --report")
    return args


def main(argv=None) -> None:
    """List or make the selected runs, or print the tables of the finished ones with ``--report``."""
    args = parse_args(argv)
    runs = [run for run in RUNS if not args.runs or any(part in run.name for part in args.runs)]
    if args.list:
        print("\n".join(run.name for run in runs))
        return
    if args.report:
        found = collect(args.output) or committed()
        for name, part in tables(found).items():
            print(f"\n{name}\n\n{part}")
        if args.write:
            write(found)
        return
    for run in runs:
        path = args.output / f"{run.name}.json"
        if path.is_file() and "end" in json.loads(path.read_text()):
            print(f"{run.name}: finished", flush=True)
            continue
        print(f"{run.name}", flush=True)
        set_global_seeds(RAND_SEED)
        task = make_task(run.model, args.device)
        settings = run.settings(task)
        if is_finished(path, settings):
            continue
        record = {"test": run.test, "model": run.model, "units": run.units or None, "rank": run.rank or None,
                  "width": run.width, "settings": settings, "checkpoint": task.checkpoint, "data": task.data,
                  "environment": environment(args.device)}
        start = time.perf_counter()

        def save():
            write_json(record, path)

        with pair_limit(PAIR_LIMIT):
            if run.test in ("alone", "channels"):
                run_alone(task, run, record, save)
                record["end"] = "every unit"
            else:
                run_steps(task, run, record, save)
        record["minutes"] = round((time.perf_counter() - start) / 60, 1)
        save()
        print(f"{run.name}: done in {record['minutes']:.0f} min", flush=True)
        del task
        release_memory(args.device)


if __name__ == "__main__":
    main()
