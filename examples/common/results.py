"""The averages, tables and figures of the comparisons, and the results pages that show them.

Every ``compare_importance.py`` leaves one file per run. This file turns them into tables and figures::

    python examples/common/results.py                                     # tables of the committed runs
    python examples/common/results.py --runs outputs/benchmarks           # tables of your own runs
    python examples/common/results.py --runs outputs/benchmarks --write   # put your runs into the results pages
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections.abc import Callable
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.comparison import settings
from common.scores import ACTIVATIONS, NOTHING, SCORES, TRIAL, WEIGHTS, WIDTH_SCORERS
from common.task import CATEGORIES, MODELS, Category, Model

DOCS = Path(__file__).resolve().parents[2] / "docs"
PAGES = DOCS / "src/content/docs/benchmarks"
"""The results pages. Each table has its place in one of them."""
ASSETS = DOCS / "public/benchmarks"
"""What the results pages show: the runs in ``results/`` and their figures in ``figures/``."""


# Runs


def identity(run: dict) -> tuple[int, int, int]:
    """Which run this is, as its place in the tables. A removal tried alone has no score and comes first."""
    return ([*MODELS].index(run["model"]), [*SCORES].index(run["score"]) if run["score"] else -1,
            [*WIDTH_SCORERS].index(run["width"]))


def collect(folder: Path) -> dict[str, list[dict]]:
    """Finished runs for models still in the benchmark, in table order."""
    found = {}
    for part in (*CATEGORIES, "channels"):
        runs = [json.loads(path.read_text()) for path in (folder / part).glob("*.json")]
        found[part] = sorted((run for run in runs if "end" in run and run["model"] in MODELS), key=identity)
    return found


def committed() -> dict[str, list[dict]]:
    """The runs behind the document."""
    files = {part: ASSETS / "results" / f"{part}.json" for part in (*CATEGORIES, "channels")}
    return {part: json.loads(file.read_text()) if file.is_file() else [] for part, file in files.items()}


def merged(old: list[dict], new: list[dict]) -> list[dict]:
    """*old* with the runs of *new*, which replace the ones that they repeat."""
    return [run for _, run in sorted({identity(run): run for run in (*old, *new)}.items())]


def published(run: dict) -> dict:
    """*run* as the results files keep it: the device only as cpu or gpu, and neither machine nor system."""
    if "environment" not in run:
        return run
    environment = {key: value for key, value in run["environment"].items() if key not in ("machine", "system")}
    if "device" in environment:
        environment["device"] = "cpu" if environment["device"] == "cpu" else "gpu"
    return {**run, "environment": environment}


def to_json(runs: list[dict]) -> str:
    """One run per line, so that a rerun changes only its own lines."""
    return "[\n" + ",\n".join(json.dumps(run, allow_nan=False) for run in runs) + "\n]\n"


# Averages

SIZES = 200
"""Target sizes of an average, evenly spread."""


def over_sizes(run: dict, limit: float, number: Callable[[float], float]) -> float | None:
    """*number* of the metric, averaged over every size from 0 to *limit* percent smaller.

    For each target size the first model of the run that is small enough counts. A run that ended
    because its model was broken keeps its last value for the smaller sizes. ``None`` when a run
    ended for another reason before the last target.
    """
    sizes, values = run["params"][1:], run["values"][1:]
    reached = []
    for i in range(SIZES):
        target = run["params"][0] * (1 - limit * (i + 1) / SIZES / 100)
        value = next((value for size, value in zip(sizes, values) if size <= target), None)
        if value is None:
            if run["end"] != "quality":
                return None
            value = values[-1]
        reached.append(number(value))
    return mean(reached)


def over_removals(run: dict, count: int, number: Callable[[float], float]) -> float | None:
    """*number* of the metric, averaged over the first *count* removals. Broken runs count as above."""
    values = run["values"][1:count + 1]
    if len(values) < count:
        if run["end"] != "quality":
            return None
        values += values[-1:] * (count - len(values))
    return mean(map(number, values))


def gone_before(run: dict, share: float, key: str) -> tuple[float, bool]:
    """The percentage of *key*, parameters or MACs, that goes before the quality falls below *share* of the untouched one.

    The flag says whether the run ended while the quality was still above it.
    """
    quality = CATEGORIES[MODELS[run["model"]].category].quality
    gone = 0.0
    for size, value in zip(run[key], run["values"]):
        if quality(value) < share * quality(run["values"][0]):
            return gone, False
        gone = 100 * (1 - size / run[key][0])
    return gone, True


def by_label(runs: list[dict], model: Model, number: Callable[[dict], float | None]) -> dict[str, float | None]:
    """*number* of each score's run on *model*, averaged over the runs with one label."""
    found = {}
    for run in runs:
        if run["model"] == model.name:
            found.setdefault(SCORES[run["score"]].label, []).append(number(run))
    return {label: None if None in numbers else mean(numbers) for label, numbers in found.items()}


# Tables


def table(head: list[str], rows: list[list[str]]) -> str:
    """A Markdown table: names in the first column, numbers in the others."""
    return "\n".join("| " + " | ".join(row) + " |"
                     for row in (head, ["---"] + ["---:"] * (len(head) - 1), *rows))


def cells(values: dict[str, float | None], digits: int, best: Callable = max, unit: str = "") -> dict[str, str]:
    """One column as text, with the best value in bold, and every other value that looks the same."""
    texts = {name: "–" if value is None else f"{value:.{digits}f}{unit}" for name, value in values.items()}
    numbers = [value for value in values.values() if value is not None]
    winner = f"{best(numbers):.{digits}f}{unit}" if numbers else None
    return {name: f"**{text}**" if text == winner else text for name, text in texts.items()}


def grid(first: str, columns: dict[str, dict[str, str]], names: list[str]) -> str:
    """A table with one row for each of *names* that has a cell in some column."""
    return table([first, *columns], [[name, *(column.get(name, "") for column in columns.values())]
                                     for name in names if any(name in column for column in columns.values())])


LABELS = list(dict.fromkeys(score.label for score in SCORES.values()))
"""The rows of the tables, best idea first."""


def models_of(category: Category, runs: list[dict]) -> list[Model]:
    """The models of *category* that *runs* has."""
    present = {run["model"] for run in runs}
    return [model for model in MODELS.values() if model.category == category.name and model.name in present]


def glance(found: dict[str, list[dict]]) -> dict[str, dict[str, float | None]]:
    """The quality that each score keeps on average while the models shrink, in % of the untouched model's.

    One entry per category, named with the number of its models. A score that was not run on all of them is missing.
    """
    shares = {}
    for category in CATEGORIES.values():
        models = models_of(category, found[category.name])
        if not models:
            continue

        def share(run: dict) -> float | None:
            kept = over_sizes(run, MODELS[run["model"]].remove, category.quality)
            return None if kept is None else 100 * kept / category.quality(run["values"][0])

        kept = [by_label(found[category.name], model, share) for model in models]
        shares[f"{category.title} ({len(models)})"] = {
            label: None if None in numbers else mean(numbers) for label in LABELS
            if (numbers := [model[label] for model in kept if label in model]) and len(numbers) == len(models)}
    return shares


def glance_table(found: dict[str, list[dict]]) -> str:
    """Summarize mean quality retained by each scoring method across model families."""
    return grid("Score that picks the next removal",
                {title: cells(values, 0, unit="%") for title, values in glance(found).items()}, LABELS)


def averages_table(category: Category, runs: list[dict], average: Callable[[dict], float | None]) -> str:
    """One average per score and model, in the category's own metric, below the untouched model's value."""
    columns = {}
    for model in models_of(category, runs):
        untouched = next(run["values"][0] for run in runs if run["model"] == model.name)
        columns[model.label] = {"*Untouched model*": f"*{category.shown(untouched):.{category.digits}f}*",
                                **cells(by_label(runs, model, average), category.digits, category.best)}
    return grid("Score", columns, ["*Untouched model*", *LABELS])


def sizes_table(category: Category, runs: list[dict]) -> str:
    """Compare methods over the same range of parameter savings for each model."""
    return averages_table(category, runs, lambda run: over_sizes(run, MODELS[run["model"]].remove, category.shown))


def removals_table(category: Category, runs: list[dict]) -> str:
    """Average the task metric over the first removals, giving each step equal weight."""
    return averages_table(category, runs, lambda run: over_removals(run, category.removals, category.shown))


def models_table(category: Category, runs: list[dict]) -> str:
    """What each model is, and how far trial removal shrinks it before a tenth of the quality is lost."""
    counted = any(run["macs"][0] for run in runs)  # MACs, for CNNs and detectors
    columns = ["Model", "Parameters", "MACs", "Groups", f"Untouched {category.metric}",
               "Parameters removed at 90% quality", "MACs removed at 90% quality"]
    rows = []
    for model in models_of(category, runs):
        mine = {run["score"]: run for run in runs if run["model"] == model.name}
        first = mine.get("trial-per-parameter", next(iter(mine.values())))

        def shrinks_by(score: str, key: str) -> str:
            if score not in mine:
                return "–"
            gone, still_above = gone_before(mine[score], 0.9, key)
            return f"at least {math.floor(round(gone, 3))}%" if still_above else f"{gone:.0f}%"

        # A non-breaking space keeps each number and its unit on one line.
        rows.append([model.label, f"{first['params'][0] / 1e6:.1f}\u00a0M", f"{first['macs'][0] / 1e9:.2f}\u00a0G" if counted else "",
                     str(first["candidates"][0]) if first["candidates"] else "–",
                     f"{category.shown(first['values'][0]):.{category.digits}f}",
                     shrinks_by("trial-per-parameter", "params"), shrinks_by("trial-per-mac", "macs")])
    kept = [i for i, column in enumerate(columns) if counted or "MACs" not in column]
    return table([columns[i] for i in kept], [[row[i] for i in kept] for row in rows])


def time_table(found: dict[str, list[dict]]) -> str:
    """The time that one removal takes, as a multiple of activation Taylor's: measure what the score reads, rank every group, remove one.

    A model counts only if all its runs used one device. The large detectors have a column of their own.
    A column without activation Taylor is left out, and without any column the table is empty.
    """
    columns = {}
    for category in CATEGORIES.values():
        runs, sizes = found[category.name], {}
        for model in models_of(category, runs):
            if len({run["environment"]["device"] for run in runs if run["model"] == model.name}) == 1:
                times = by_label(runs, model, lambda run: mean(run["seconds"]) if run["seconds"] else None)
                sizes.setdefault(model.remove, []).append(times)
        for remove, models in sizes.items():
            title = category.title if len(sizes) == 1 else f"{category.title}, {'small' if remove == max(sizes) else 'large'}"
            seconds = {label: mean(known) for label in LABELS
                       if (known := [times[label] for times in models if times.get(label) is not None])}
            if unit := seconds.get(SCORES["activation-taylor"].label):
                columns[title] = {label: f"{number / unit:.1f}×" if number >= unit / 10 else "<0.1×"
                                  for label, number in seconds.items()}
    return grid("Score", columns, LABELS) if columns else ""


def steps_tables(category: Category, runs: list[dict]) -> str:
    """Every removal of every run: the metric, and the share of the parameters that is gone."""
    def cell(value, gone):
        return f"{category.shown(value):.{category.digits}f} <sub>−{gone:.{1 if gone < 9.95 else 0}f}%</sub>"

    parts = []
    for model in models_of(category, runs):
        mine = [run for run in runs if run["model"] == model.name]
        longest = max(len(run["values"]) for run in mine)
        rows = [[SCORES[run["score"]].label + (f" {run['score'][-1]}" if run["score"][-1].isdigit() else ""),
                 *(cell(value, 100 * (1 - size / run["params"][0]))
                   for value, size in zip(run["values"][1:], run["params"][1:]))] for run in mine]
        rows = [row + [""] * (longest - len(row)) for row in rows]
        untouched = f"{category.shown(mine[0]['values'][0]):.{category.digits}f}"
        parts.append(f"**{model.label}**, untouched {untouched}\n\n"
                     + table(["After removal", *map(str, range(1, longest))], rows))
    return "\n\n".join(parts)


# Figures

INKS = {
    "light": {"surface": "#ffffff", "text": "#191919", "muted": "#666666", "grid": "#e7e7e7", "axis": "#c2c2c2",
              TRIAL: "#257de0", ACTIVATIONS: "#f47230", WEIGHTS: "#00b894", NOTHING: "#b4b4b4"},
    "dark": {"surface": "#0d1117", "text": "#efefef", "muted": "#9c9c9c", "grid": "#2a2f36", "axis": "#474747",
             TRIAL: "#338ced", ACTIVATIONS: "#e76624", WEIGHTS: "#00a888", NOTHING: "#6a6a6a"},
}
"""Colour-blind safe on both backgrounds: the hue says what a score looks at, the dashes which variant it is."""

COLUMNS, PLOT, GAP, LEFT, RIGHT = 3, (228, 150), (46, 72), 46, 40
"""Panels per row, the size of a plot, the space between plots, and the room beside them."""


class Drawing:
    """An SVG on its own background. It is light, and dark where the reader's page is dark."""

    def __init__(self, title: str, width: float, height: float):
        self.title, self.width, self.height, self.parts = title, width, height, []

    @staticmethod
    def paint(**inks: str) -> str:
        """The light colours as attributes, and a class for each, which the style turns into the dark ones."""
        return (f'class="{" ".join(f"{place}-{ink}" for place, ink in inks.items())}" '
                + " ".join(f'{place}="{INKS["light"][ink]}"' for place, ink in inks.items()))

    def text(self, x: float, y: float, words: str, size: int = 12, ink: str = "muted", anchor: str = "start",
             weight: int = 400) -> None:
        """Place a label at the requested anchor in the SVG."""
        self.parts.append(f'<text x="{x:g}" y="{y:g}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" '
                          f'{self.paint(fill=ink)}>{words}</text>')

    def line(self, points: list[tuple[float, float]], ink: str, width: float = 1, dash: str = "", opacity: float = 1) -> None:
        """Draw a polyline through the supplied chart coordinates."""
        style = (f' stroke-dasharray="{dash}"' if dash else "") + (f' opacity="{opacity}"' if opacity < 1 else "")
        self.parts.append(f'<polyline points="{" ".join(f"{x:g},{y:g}" for x, y in points)}" {self.paint(stroke=ink)} '
                          f'fill="none" stroke-width="{width}" stroke-linejoin="round"{style}/>')

    def dot(self, x: float, y: float, radius: float, fill: str, edge: str, width: float = 1) -> None:
        """Draw a circular marker with a separate outline color."""
        self.parts.append(f'<circle cx="{x:g}" cy="{y:g}" r="{radius}" {self.paint(fill=fill, stroke=edge)} '
                          f'stroke-width="{width}"/>')

    def bar(self, x: float, y: float, length: float, height: float, ink: str) -> None:
        """A bar with a square start and a round end."""
        turn = min(4, length)
        self.parts.append(f'<path d="M{x:g},{y:g}h{length - turn:g}a{turn:g},4 0 0 1 {turn:g},4v{height - 8:g}'
                          f'a{turn:g},4 0 0 1 {-turn:g},4h{turn - length:g}z" {self.paint(fill=ink)}/>')

    def svg(self) -> str:
        """Render the chart with a margin around the drawing area."""
        edge = 12
        box = f'width="{self.width + 2 * edge:g}" height="{self.height + 2 * edge:g}"'
        dark = " ".join(f".fill-{ink} {{fill: {color}}} .stroke-{ink} {{stroke: {color}}}"
                        for ink, color in INKS["dark"].items())
        return (f'<svg xmlns="http://www.w3.org/2000/svg" {box} '
                f'viewBox="{-edge} {-edge} {self.width + 2 * edge:g} {self.height + 2 * edge:g}" role="img" '
                f'aria-label="{self.title}" font-family="system-ui, -apple-system, \'Segoe UI\', sans-serif">\n'
                f"<style>@media (prefers-color-scheme: dark) {{{dark}}}</style>\n"
                f'<rect x="{-edge}" y="{-edge}" {box} rx="6" {self.paint(fill="surface")}/>\n'
                + "\n".join(self.parts) + "\n</svg>\n")


def ticks(last: float) -> range:
    """Round marks from 0 to *last*, six at most."""
    step = next(step for step in (1, 2, 3, 5, 10, 20) if last / step <= 5)
    return range(0, int(last) + 1, step)


def path_of(run: dict, last: float, by_size: bool) -> list[tuple[float, float, bool]]:
    """The models of *run* as (position, quality kept, whether the position is past *last*).

    The first model past *last* ends the line. It stands at the edge, with its own quality.
    """
    quality, points = CATEGORIES[MODELS[run["model"]].category].quality, []
    for count, (size, value) in enumerate(zip(run["params"], run["values"])):
        position = 100 * (1 - size / run["params"][0]) if by_size else count
        points.append((min(position, last), quality(value) / quality(run["values"][0]), position > last))
        if position >= last:
            break
    return points


def figure(category: Category, runs: list[dict], by_size: bool = True) -> str:
    """One panel per model: the quality kept against the share of the parameters removed, or against the removals."""
    models, (wide, high), (gap_x, gap_y) = models_of(category, runs), PLOT, GAP
    present = {run["score"] for run in runs}
    legend = list({score.label: score for score in reversed(SCORES.values()) if score.name in present}.values())[::-1]
    beside = len(models) % COLUMNS != 0  # the legend fills the free panel, or stands above them all
    top = 66 if beside else 72 + 20 * math.ceil(len(legend) / COLUMNS)
    height = top + math.ceil(len(models) / COLUMNS) * (high + gap_y) - 18
    drawing = Drawing(f"{category.title}: the quality that each score keeps, against "
                      + ("the share of the parameters removed" if by_size else "the number of groups removed"),
                      LEFT + COLUMNS * wide + (COLUMNS - 1) * gap_x + RIGHT, height)

    def corner(index):
        row, column = divmod(index, COLUMNS)
        if len(models) == 4:  # Two rows of two, with the legend centered on the right.
            row, column = divmod(index, 2) if index < 4 else (0.5, 2)
        return LEFT + column * (wide + gap_x), top + row * (high + gap_y)

    def thickness(score):
        return 5 if score is legend[0] else 1.5 if score.looks_at == NOTHING else 2

    for index, score in enumerate(legend):
        x, y = corner(len(models)) if beside else (LEFT + index % COLUMNS * (wide + gap_x), 10 + 20 * (index // COLUMNS))
        y += 8 + 21 * index if beside else 0
        drawing.line([(x, y), (x + 28, y)], score.looks_at, thickness(score), score.dash)
        drawing.text(x + 36, y + 4, score.label, ink="text")
    drawing.text(0, top - 50, "Quality kept, in % of the untouched model")

    for index, model in enumerate(models):
        x0, y0 = corner(index)
        mine = [run for run in runs if run["model"] == model.name]
        last = model.remove if by_size else category.removals
        untouched = f"{category.shown(mine[0]['values'][0]):.{category.digits}f}"
        drawing.text(x0, y0 - 26, model.label, 13, "text", weight=600)
        drawing.text(x0, y0 - 10, f"100% = {category.metric} {untouched}")
        for percentage in (0, 25, 50, 75, 100):
            y = y0 + high * (1 - percentage / 100)
            drawing.line([(x0, y), (x0 + wide, y)], "grid" if percentage else "axis")
            if x0 == LEFT:
                drawing.text(x0 - 8, y + 4, f"{percentage}%", anchor="end")
        for tick in ticks(last):
            drawing.text(x0 + wide * tick / last, y0 + high + 17, f"{tick}%" if by_size else tick, anchor="middle")
        big = set()  # where the first score's dots are
        # Random orders lie at the bottom, then the broad first score, so that a line that equals it stays visible.
        for score in sorted(SCORES.values(), key=lambda score: (score.looks_at != NOTHING, score is not legend[0])):
            for run in mine:
                if run["score"] != score.name:
                    continue
                points = [(round(x0 + wide * x / last, 1), round(y0 + high * (1 - min(kept, 1.02)), 1), past)
                          for x, kept, past in path_of(run, last, by_size)]
                inside = [(x, y) for x, y, past in points if not past]
                if len(inside) > 1:
                    drawing.line(inside, score.looks_at, thickness(score), score.dash)
                if len(inside) < len(points):  # no model lies between the last one in the range and the one past it
                    drawing.line([inside[-1], points[-1][:2]], score.looks_at, thickness(score), score.dash, opacity=0.35)
                if score.looks_at == NOTHING:
                    continue
                for x, y, past in points[1:]:
                    # A ring sets a dot apart from the lines. On a big dot it would make that one look hollow.
                    fill, edge = ("surface", score.looks_at) if past else (score.looks_at, score.looks_at if (x, y) in big else "surface")
                    drawing.dot(x, y, 5 if score is legend[0] else 3, fill, edge, 1.5 if past else 1)
                if score is legend[0]:
                    big.update((x, y) for x, y, past in points if not past)
                if score is legend[0] and len(points) > 1 and points[-1][0] == x0 + wide:
                    kept = path_of(run, last, by_size)[-1][1]
                    drawing.text(x0 + wide + 9, points[-1][1] + 4, f"{100 * kept:.0f}%", ink="text", weight=600)

    drawing.text(LEFT, height - 4, "Parameters removed. Only the dots are models, and the averages count the next dot to the right. "
                 "A hollow dot lies past the range." if by_size else "Groups removed, one after the other")
    return drawing.svg()


def bars(title: str, note: str, columns: dict[str, dict[str, float | None]], inks: dict[str, str], counted: str,
         names: int, digits: int = 0, whole: float = 100) -> str:
    """A table drawn as bars, with a row for each of *inks* and a column for each of *columns*.

    A column's name ends with a number in brackets, and *counted* says of what. The rows' names get *names* pixels.
    A bar of *whole* % fills its place. At 100 that is the untouched model, and the rest of the place is grey.
    """
    rows = [label for label in inks if any(label in values for values in columns.values())]
    width, row, top = 862, 27, 70
    step = (width - names) / len(columns)
    full = step - 52 - 4 * digits  # beside room for the number
    drawing = Drawing(title, width, top + row * len(rows))
    drawing.text(0, 12, note)
    for i, label in enumerate(rows):
        drawing.line([(0, top + row * i), (width, top + row * i)], "grid")
        drawing.text(0, top + row * i + 18, label, ink="text", weight=600 if i == 0 else 400)
    for column, (head, values) in enumerate(columns.items()):
        x, (name, count) = names + step * column, head.removesuffix(")").split(" (")
        drawing.text(x, top - 26, name, 13, "text", weight=600)
        drawing.text(x, top - 10, f"{count} {counted}{'' if count == '1' else 's'}")
        texts = cells(values, digits, unit="%")
        for i, label in enumerate(rows):
            y, value, words = top + row * i, values.get(label), texts.get(label, "not run")
            if value is None:
                drawing.text(x, y + 18, words)
                continue
            length = full * min(value / whole, 1)
            if whole == 100:
                drawing.bar(x, y + 7, full, 13, "grid")
            if words.strip("*") != f"{0:.{digits}f}%":  # what rounds to 0 has no bar
                drawing.bar(x, y + 7, length, 13, inks[label])
            drawing.text(x + (full if whole == 100 else length) + 8, y + 18, words.strip("*"), ink="text",
                         weight=600 if words.startswith("**") else 400)
    return drawing.svg()


def overview(found: dict[str, list[dict]]) -> str:
    """The first table as bars."""
    return bars("The quality that each score keeps on average while the models shrink, for every category",
                "Quality kept on average while the models shrink, in % of the untouched model",
                glance(found), {score.label: score.looks_at for score in SCORES.values()}, "model", names=206)


# Which channels go


def survivors(runs: list[dict]) -> dict[str, list[str]]:
    """Each model's removals that leave a working model with some width scorer, judged on the calibration data.

    A removal counts only if it was tried with every width scorer.
    """
    found = {}
    for model in MODELS.values():
        tried = [dict(zip(run["groups"], (kept / run["calibration"][0] for kept in run["calibration"][1:])))
                 for run in runs if run["model"] == model.name and run["score"] is None]
        if tried:
            found[model.name] = [group for group in tried[0] if all(group in kept for kept in tried)
                                 and max(kept[group] for kept in tried) >= 0.02]
    return found


WIDTH_LABELS = {width.label: width.looks_at for width in WIDTH_SCORERS.values()}
"""The rows of the tables of width scorers, and their colours."""


def alone(runs: list[dict]) -> dict[str, dict[str, list[float]]]:
    """The quality left after each removal that must also drop channels, in % of the untouched model's.

    One entry per column, named with the number of its removals, and then one per width scorer. Each detector has
    its own column. The CNNs share one, because few of their removals leave a working model.
    """
    kept: dict[str, dict[str, list[float]]] = {}
    for name, groups in survivors(runs).items():
        model, draws = MODELS[name], {}
        category = CATEGORIES[model.category]
        for run in runs:
            if run["model"] == name and run["score"] is None:
                left = {group: 100 * category.quality(value) / category.quality(run["values"][0])
                        for group, value in zip(run["groups"], run["values"][1:])}
                draws.setdefault(WIDTH_SCORERS[run["width"]].label, []).append([left[group] for group in groups])
        column = kept.setdefault(model.label if category.name == "yolo" else category.title, {})
        for label, several in draws.items():  # the random choice has three draws, which count as their mean
            column.setdefault(label, []).extend(map(mean, zip(*several)))
    kept["All"] = {label: [number for column in kept.values() for number in column.get(label, [])]
                   for label in WIDTH_LABELS}
    found = {}
    for title, column in kept.items():
        total = max(map(len, column.values()))
        # A width scorer that was not run on every model has no fair average over all of them.
        if complete := {label: numbers for label, numbers in column.items() if numbers and len(numbers) == total}:
            found[f"{title} ({total})"] = complete
    return found


def alone_table(runs: list[dict]) -> str:
    """The average over the removals, and how often each width scorer does better than the random choice."""
    kept = alone(runs)
    columns = {title: cells({label: mean(numbers) for label, numbers in column.items()}, 1)
               for title, column in kept.items()}
    total = [*kept.values()][-1] if kept else {}
    if random_ones := total.get("Random"):
        columns["Better than random"] = {
            label: f"{sum(one > other for one, other in zip(numbers, random_ones))} of {len(numbers)}"
            for label, numbers in total.items() if label != "Random"}
    return grid("Width scorer", columns, list(WIDTH_LABELS))


def alone_figure(runs: list[dict]) -> str:
    """The averages of the same table as bars."""
    averages = {title: {label: mean(numbers) for label, numbers in column.items()} for title, column in alone(runs).items()}
    longest = max((value for column in averages.values() for value in column.values()), default=0)
    return bars("The quality left after one removal that must also drop channels, for every width scorer",
                "Quality left after one removal that must also drop channels, in % of the untouched model",
                averages, WIDTH_LABELS, "removal", names=176, digits=1, whole=10 * max(1, math.ceil(longest / 10)))


def whole_runs_table(found: dict[str, list[dict]]) -> str:
    """Runs ranked by trial removal that differ only in the width scorer: both averages of the metric."""
    category, columns = CATEGORIES["yolo"], {}
    runs = [run for run in found["channels"] if run["score"] is not None]
    for model in models_of(category, runs):
        mine = [run for run in found["yolo"] + runs if (run["model"], run["score"]) == (model.name, "trial-per-parameter")]
        for span, average, limit in ((f"to {model.remove:g}% smaller", over_sizes, model.remove),
                                     (f"{category.removals} removals", over_removals, category.removals)):
            values: dict[str, list] = {}
            for run in mine:
                values.setdefault(WIDTH_SCORERS[run["width"]].label, []).append(average(run, limit, category.shown))
            columns[f"{model.label}, {span}"] = cells({label: None if None in numbers else mean(numbers)
                                                       for label, numbers in values.items()}, category.digits)
    return grid("Width scorer", columns, list(WIDTH_LABELS))


# The pages


def tables(found: dict[str, list[dict]], section: str | None = None) -> dict[str, str]:
    """Every generated table, by the name of its place in the pages."""
    parts = {}
    if section is None:
        parts["at a glance"] = glance_table(found)
        if times := time_table(found):
            parts["time of one removal"] = times
    for category in CATEGORIES.values():
        runs = found[category.name]
        if runs and section in (None, category.name):
            parts[f"{category.name}: models"] = models_table(category, runs)
            parts[f"{category.name}: average over the sizes"] = sizes_table(category, runs)
            parts[f"{category.name}: average over the removals"] = removals_table(category, runs)
            parts[f"{category.name}: every removal"] = steps_tables(category, runs)
    if section in (None, "channels"):
        alone = [run["score"] is None for run in found["channels"]]
        if any(alone):
            parts["channels: one removal"] = alone_table(found["channels"])
        if not all(alone):
            parts["channels: whole runs"] = whole_runs_table(found)
    return parts


def figures(found: dict[str, list[dict]]) -> dict[str, str]:
    """Every figure, by its file name."""
    drawn = {f"{name}{'' if by_size else '-removals'}.svg": figure(category, found[name], by_size)
             for name, category in CATEGORIES.items() if found[name] for by_size in (True, False)}
    if drawn:
        drawn["overview.svg"] = overview(found)
    if any(run["score"] is None for run in found["channels"]):
        drawn["channels.svg"] = alone_figure(found["channels"])
    return drawn


def fill(document: str, parts: dict[str, str]) -> str:
    """*document* with each table in its place, between ``<!-- name -->`` and ``<!-- end -->``."""
    for name, part in parts.items():
        place = re.compile(rf"(<!-- {re.escape(name)} -->\n).*?(<!-- end -->)", re.S)
        document, count = place.subn(lambda match: f"{match[1]}\n{part}\n\n{match[2]}", document)
        if count != 1:
            raise ValueError(f"The document has {count} places for {name!r}")
    return document


def filled(parts: dict[str, str]) -> dict[Path, str]:
    """The results pages with each of *parts* in its place, which is in one of them."""
    pages = {page: page.read_text() for page in sorted(PAGES.glob("*.md"))}
    for name, part in parts.items():
        homes = [page for page, text in pages.items() if f"<!-- {name} -->\n" in text]
        if len(homes) != 1:
            raise ValueError(f"{len(homes)} pages have a place for {name!r}")
        pages[homes[0]] = fill(pages[homes[0]], {name: part})
    return pages


def write(new: dict[str, list[dict]]) -> None:
    """Merge *new* into the committed runs, and build the tables and figures of the pages from them."""
    for part, runs in new.items():
        for run in runs:
            if run["settings"] != settings(CATEGORIES[MODELS[run["model"]].category]):
                raise SystemExit(f"{run['model']}, {run['score']}: made with {run['settings']}, not with the defaults")
    found = {part: merged(runs, [published(run) for run in new[part]]) for part, runs in committed().items()}
    for folder in ("results", "figures"):
        (ASSETS / folder).mkdir(exist_ok=True)
    for part, runs in found.items():
        (ASSETS / "results" / f"{part}.json").write_text(to_json(runs))
    for name, svg in figures(found).items():
        (ASSETS / "figures" / name).write_text(svg)
    for page, text in filled(tables(found)).items():
        page.write_text(text)


def main(argv=None) -> None:
    """Print benchmark tables and regenerate the saved report only with ``--write``."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, help="The folder of your runs; the committed runs without it")
    parser.add_argument("--section", choices=(*CATEGORIES, "channels"), help="Print the tables of one section")
    parser.add_argument("--write", action="store_true",
                        help="Put the runs into the results pages, their data files and their figures, beside the ones that are there")
    args = parser.parse_args(argv)
    found = collect(args.runs) if args.runs else committed()
    for name, part in tables(found, args.section).items():
        if "every removal" not in name:
            print(f"\n{name}\n\n{part}")
    if args.write:
        write(found)


if __name__ == "__main__":
    main()
