"""The averages, tables and figures of the comparisons, on runs small enough to check by hand, and the results pages."""
from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ElementTree
from pathlib import Path

import pytest

from common import results as report
from common.comparison import settings
from common.scores import SCORES, WIDTH_SCORERS
from common.task import CATEGORIES, MODELS, Task, example_parser


def _run(params, values, end="size", model="resnet50", score="trial-per-parameter", **fields) -> dict:
    count = len(params) - 1
    return {"model": model, "score": score, "width": SCORES[score].width, "groups": [f"layer{i}" for i in range(count)],
            "candidates": [9 - i for i in range(count)], "params": params, "macs": [10 * size for size in params],
            "values": values, "seconds": [2.0] * count, "end": end, "environment": {"device": "mps"}, **fields}


def _alone(width, values, calibration=None, model="yolov8n") -> dict:
    """Removals tried alone. The first value is the untouched model's."""
    return {"model": model, "score": None, "width": width, "groups": [f"layer{i}" for i in range(len(values) - 1)],
            "values": values, "calibration": calibration or values, "end": "every removal"}


def _rows(table: str) -> dict[str, list[str]]:
    """A Markdown table as {first cell: the other cells}."""
    lines = [[cell.strip() for cell in line.strip("|").split("|")] for line in table.splitlines()]
    assert len({len(line) for line in lines}) == 1 and set(lines[1][1:]) == {"---:"}
    return {line[0]: line[1:] for line in lines if line[0] != "---"}


def same(value):
    return value


# -- Averages ----------------------------------------------------------------------------


def test_the_average_gives_every_size_the_same_weight():
    # 10 % go first, then 10 % more: each model stands for half of the sizes from 0 to 20 %.
    run = _run([100, 90, 80], [0.8, 0.6, 0.2])
    assert report.over_sizes(run, 20, same) == pytest.approx(0.4)
    assert report.over_sizes(run, 10, same) == pytest.approx(0.6)  # the second removal is past the last size
    # One large removal stands for every size that it passes, and the untouched model for none.
    assert report.over_sizes(_run([100, 70], [0.8, 0.5]), 20, same) == pytest.approx(0.5)


def test_a_broken_model_counts_for_the_sizes_that_its_run_did_not_reach():
    assert report.over_sizes(_run([100, 90], [0.8, 0.01], end="quality"), 20, same) == pytest.approx(0.01)
    assert report.over_removals(_run([100, 90], [0.8, 0.01], end="quality"), 4, same) == pytest.approx(0.01)


@pytest.mark.parametrize("end", ["steps", "no group left"])
def test_a_run_that_stopped_early_has_no_average(end):
    run = _run([100, 95], [0.8, 0.7], end=end)
    assert report.over_sizes(run, 20, same) is None and report.over_removals(run, 8, same) is None
    assert report.over_sizes(run, 5, same) == pytest.approx(0.7) == report.over_removals(run, 1, same)


def test_what_goes_before_a_tenth_of_the_quality_is_lost():
    run = _run([100, 95, 88, 80], [0.8, 0.79, 0.73, 0.6])
    assert report.gone_before(run, 0.9, "params") == (pytest.approx(12), False)
    assert report.gone_before(run, 0.5, "macs") == (pytest.approx(20), True)
    assert report.gone_before(_run([100, 95], [0.8, 0.1]), 0.9, "params") == (0, False)
    # A language model loses a tenth of its quality when its loss grows by 0.105.
    loss = _run([100, 97, 94], [3.0, 3.1, 3.11], model="Qwen/Qwen3-0.6B")
    assert report.gone_before(loss, 0.9, "params") == (pytest.approx(3), False)


# -- Tables ------------------------------------------------------------------------------


def test_the_best_value_is_bold_and_so_is_one_that_looks_the_same():
    assert report.cells({"a": 1.04, "b": 0.96, "c": 2.0, "d": None}, 1) == {"a": "1.0", "b": "1.0", "c": "**2.0**", "d": "–"}
    assert report.cells({"a": 1.04, "b": 0.96, "c": 2.0}, 1, min) == {"a": "**1.0**", "b": "**1.0**", "c": "2.0"}
    assert report.cells({"a": None, "b": 41.6}, 0, unit="%") == {"a": "–", "b": "**42%**"}


def test_the_main_table_shows_the_metric_and_the_mean_of_the_random_orders():
    runs = [_run([100, 90, 80], [0.8, 0.6, 0.2]),
            *(_run([100, 80], [0.8, value], score=f"random-{i}") for i, value in ((1, 0.1), (2, 0.2), (3, 0.3)))]
    rows = _rows(report.sizes_table(CATEGORIES["cnns"], runs))
    assert rows == {"Score": ["ResNet-50"], "*Untouched model*": ["*80.0*"],
                    "Trial removal, per parameter": ["**40.0**"], "Random": ["20.0"]}


def test_losses_and_word_error_rates_are_best_when_low():
    runs = [_run([100, 80], [3.0, 4.0], model="Qwen/Qwen3-0.6B"),
            _run([100, 80], [3.0, 3.5], model="Qwen/Qwen3-0.6B", score="angular")]
    rows = _rows(report.sizes_table(CATEGORIES["llms"], runs))
    assert rows["Angular distance"] == ["**3.50**"] and rows["Trial removal, per parameter"] == ["4.00"]
    runs = [_run([100, 80], [0.05, 1.7], model="openai/whisper-small")]
    assert _rows(report.sizes_table(CATEGORIES["speech"], runs))["Trial removal, per parameter"] == ["**100.0**"]


def test_at_a_glance_averages_the_kept_quality_over_the_models():
    found = {"cnns": [_run([100, 80], [0.8, 0.4]), _run([100, 80], [0.6, 0.6], model="mobilenet_v2"),
                      _run([100, 80], [0.8, 0.2], score="weight-taylor")],
             "yolo": [], "llms": [], "speech": [_run([100, 80], [0.0, 0.5], model="openai/whisper-small")]}
    rows = _rows(report.glance_table(found))
    assert rows["Score that picks the next removal"] == ["CNNs (2)", "Speech (1)"]
    assert rows["Trial removal, per parameter"] == ["**75%**", "**50%**"]
    assert "Weight Taylor" not in rows  # it has no run on MobileNetV2


def test_the_model_table_says_how_far_a_model_shrinks():
    runs = [_run([1_000_000, 900_000, 800_000], [0.8, 0.79, 0.4]),
            _run([1_000_000, 744_000], [0.8, 0.78], score="trial-per-mac"),  # 25.6%, with most of the quality left
            _run([2_000_000, 1_500_000], [0.5, 0.1], model="mobilenet_v2", score="weight-taylor")]
    rows = _rows(report.models_table(CATEGORIES["cnns"], runs))
    assert rows["Model"] == ["Parameters", "MACs", "Groups", "Untouched top-1", "Parameters removed at 90% quality",
                             "MACs removed at 90% quality"]
    assert rows["ResNet-50"] == ["1.0\u00a0M", "0.01\u00a0G", "9", "80.0", "10%", "at least 25%"]
    assert rows["MobileNetV2"] == ["2.0\u00a0M", "0.02\u00a0G", "9", "50.0", "–", "–"]
    loss = _run([1_000_000, 900_000], [3.0, 3.01], model="Qwen/Qwen3-0.6B", macs=[None, None])
    rows = _rows(report.models_table(CATEGORIES["llms"], [loss]))
    assert rows["Qwen3-0.6B"] == ["1.0\u00a0M", "9", "3.00", "at least 10%"]


def test_every_removal_has_its_cell():
    runs = [_run([100, 95, 90], [0.8, 0.7, 0.6]), _run([100, 99], [0.8, 0.001], end="quality", score="random-2")]
    text = report.steps_tables(CATEGORIES["cnns"], runs)
    assert text.startswith("**ResNet-50**, untouched 80.0\n\n")
    rows = _rows(text.split("\n\n", 1)[1])
    assert rows["After removal"] == ["1", "2"]
    assert rows["Trial removal, per parameter"] == ["70.0 <sub>−5.0%</sub>", "60.0 <sub>−10%</sub>"]
    assert rows["Random 2"] == ["0.1 <sub>−1.0%</sub>", ""]


def test_the_time_of_a_removal_is_averaged_over_the_models():
    found = {part: [] for part in CATEGORIES}
    found["cnns"] = [_run([100, 80], [0.8, 0.4], seconds=[30.0]),
                     _run([100, 90, 80], [0.8, 0.4, 0.3], model="mobilenet_v2", seconds=[8.0, 12.0]),
                     _run([100, 80], [0.8, 0.4], score="weight-magnitude", seconds=[0.4])]
    assert report.time_table(found) == ""  # the times are multiples of activation Taylor's
    found["cnns"] += [_run([100, 80], [0.8, 0.4], score="activation-taylor", seconds=[seconds], **fields)
                      for seconds, fields in ((6.0, {}), (4.0, {"model": "mobilenet_v2"}))]
    expected = {"Score": ["CNNs"], "Trial removal, per parameter": ["4.0×"], "Activation Taylor": ["1.0×"],
                "Weight magnitude": ["<0.1×"]}
    assert _rows(report.time_table(found)) == expected
    # A model with a run on another device does not count.
    found["cnns"] += [_run([100, 80], [0.8, 0.4], model="resnet50", seconds=[500.0], environment={"device": device},
                           score="weight-taylor") | {"model": "mobilenet_v3_small"} for device in ("cpu", "mps")]
    assert _rows(report.time_table(found)) == expected
    # The detectors whose runs end at 5% have their own column.
    found["yolo"] = [_run([100, 80], [0.4, 0.2], model=model, score=score, seconds=[seconds])
                     for model, trial, taylor in (("yolov8n", 60.0, 10.0), ("yolo11n", 70.0, 16.0), ("yolo11l", 400.0, 50.0))
                     for score, seconds in (("trial-per-parameter", trial), ("activation-taylor", taylor))]
    rows = _rows(report.time_table(found))
    assert rows["Score"] == ["CNNs", "YOLO, small", "YOLO, large"]
    assert rows["Trial removal, per parameter"] == ["4.0×", "5.0×", "8.0×"]


# -- The channels ------------------------------------------------------------------------


def test_removals_that_no_width_scorer_survives_are_left_out():
    runs = [_alone("aligned", [0.4, 0.2, 0.001]), _alone("weight-taylor", [0.4, 0.1, 0.0]),
            *(_alone(f"random-{i}", [0.4, value, 0.0]) for i, value in ((1, 0.06), (2, 0.12), (3, 0.18)))]
    assert report.survivors(runs) == {"yolov8n": ["layer0"]}
    rows = _rows(report.alone_table(runs))
    assert rows == {"Width scorer": ["YOLOv8n (1)", "All (1)", "Better than random"],
                    "Activation Taylor, aligned": ["**50.0**", "**50.0**", "1 of 1"],
                    "Weight Taylor": ["25.0", "25.0", "0 of 1"], "Random": ["30.0", "30.0", ""]}


def test_the_calibration_data_decide_which_removals_survive():
    runs = [_alone("aligned", [0.4, 0.2, 0.3], calibration=[0.5, 0.4, 0.001])]
    assert report.survivors(runs) == {"yolov8n": ["layer0"]}


def test_the_cnns_share_a_column_and_each_detector_has_its_own():
    runs = [_alone(width, values, model=model) for width, kept in (("aligned", 0.2), ("weight-taylor", 0.1))
            for model, values in (("mobilenet_v2", [0.4, kept]), ("mobilenet_v3_small", [0.8, kept, kept]),
                                  ("yolov8n", [0.4, kept]), ("yolo11n", [0.2, kept]))]
    rows = _rows(report.alone_table(runs))
    # 50%, 25% and 25% of the CNNs, 50% of YOLOv8n and 100% of YOLO11n: every removal counts the same.
    assert rows == {"Width scorer": ["CNNs (3)", "YOLOv8n (1)", "YOLO11n (1)", "All (5)"],
                    "Activation Taylor, aligned": ["**33.3**", "**50.0**", "**100.0**", "**50.0**"],
                    "Weight Taylor": ["16.7", "25.0", "50.0", "25.0"]}


def test_a_removal_counts_only_where_every_width_scorer_tried_it():
    runs = [_alone("aligned", [0.4, 0.2, 0.3]), _alone("weight-taylor", [0.4, 0.1])]  # its second removal failed
    assert report.survivors(runs) == {"yolov8n": ["layer0"]}
    assert _rows(report.alone_table(runs))["Weight Taylor"] == ["25.0", "25.0"]


def test_whole_runs_are_compared_with_the_run_of_the_category():
    sizes = [100, 90, *range(88, 74, -2)]
    found = {"yolo": [_run(sizes, [0.4, 0.3, *7 * [0.1]], model="yolov8n"), _run([100, 90], [0.4, 0.2], model="yolo11n")],
             "channels": [_run(sizes, [0.4, 0.25, *7 * [0.15]], model="yolov8n", width="weight-taylor"),
                          _alone("aligned", [0.4, 0.2])]}
    assert _rows(report.whole_runs_table(found)) == {
        "Width scorer": ["YOLOv8n, to 10% smaller", "YOLOv8n, 8 removals"],
        "Activation Taylor, aligned": ["**30.0**", "12.5"], "Weight Taylor": ["25.0", "**16.2**"]}


# -- Figures -----------------------------------------------------------------------------


def test_a_line_ends_at_the_edge_of_its_panel():
    run = _run([100, 95, 70, 60], [0.8, 0.4, 0.2, 0.1])
    assert report.path_of(run, 20, by_size=True) == [
        (0, 1, False), (pytest.approx(5), 0.5, False), (20, pytest.approx(0.25), True)]
    assert [x for x, _, _ in report.path_of(run, 2, by_size=False)] == [0, 1, 2]


SVG = "{http://www.w3.org/2000/svg}"


@pytest.mark.parametrize("by_size", [True, False])
def test_figures_are_valid_and_keep_every_mark_inside(by_size):
    runs = [_run([100, *range(98, 82, -2), 70], [0.8 - 0.05 * i for i in range(10)], model=model, score=score)
            for model in ("resnet50", "mobilenet_v2", "mobilenet_v3_large")
            for score in SCORES if "cnns" in SCORES[score].categories]
    runs.append(_run([100, 55], [0.8, 0.0], model="mobilenet_v3_small"))  # its first removal leaves the range
    root = ElementTree.fromstring(report.figure(CATEGORIES["cnns"], runs, by_size))
    left, top, width, height = map(float, root.get("viewBox").split())
    words = [element.text for element in root.iter(f"{SVG}text")]
    assert {"ResNet-50", "MobileNetV3 large", "Trial removal, per parameter", "100% = top-1 80.0"} <= set(words)
    assert words.count("Random") == 1  # three runs, one legend entry
    for element in root.iter(f"{SVG}polyline"):
        points = [tuple(map(float, point.split(","))) for point in element.get("points").split()]
        assert len(points) >= 2
        assert all(left <= x <= left + width and top <= y <= top + height for x, y in points)


def test_only_the_line_to_a_model_past_the_range_is_faint():
    runs = [_run([100, 90, 70], [0.8, 0.6, 0.4], score="trial-per-parameter"), _run([100, 95, 80], [0.8, 0.5, 0.3], score="weight-taylor")]
    by_size, by_removal = (ElementTree.fromstring(report.figure(CATEGORIES["cnns"], runs, by_size)) for by_size in (True, False))
    # 30% is past the range of 20%, and exactly 20% is not.
    [faint] = [line for line in by_size.iter(f"{SVG}polyline") if line.get("opacity")]
    assert faint.get("class") == "stroke-trial" and faint.get("stroke-width") == "5"
    assert [dot.get("class") for dot in by_size.iter(f"{SVG}circle")].count("fill-surface stroke-trial") == 1
    assert not any(line.get("opacity") for line in by_removal.iter(f"{SVG}polyline"))
    assert all(dot.get("class").endswith("stroke-surface") for dot in by_removal.iter(f"{SVG}circle"))


def _bars(root) -> list[tuple[str, float]]:
    """The colour and the length of every bar, from its straight part and the 4 pixels of its round end."""
    return [(path.get("class"), float(path.get("d").split("h")[1].split("a")[0]) + 4) for path in root.iter(f"{SVG}path")]


def test_the_overview_draws_the_first_table_as_bars():
    found = {"cnns": [_run([100, 80], [0.8, 0.4]), _run([100, 80], [0.8, 0.0], score="weight-magnitude", end="quality")],
             "yolo": [], "llms": [], "speech": [_run([100, 80], [0.0, 0.25], model="openai/whisper-small")], "channels": []}
    assert report.glance(found) == {
        "CNNs (1)": {"Trial removal, per parameter": 50, "Weight magnitude": pytest.approx(0.125)},  # 0 counts as 0.1%
        "Speech (1)": {"Trial removal, per parameter": pytest.approx(75)}}
    root = ElementTree.fromstring(report.overview(found))
    words = [element.text for element in root.iter(f"{SVG}text")]
    assert words[1:3] == ["Trial removal, per parameter", "Weight magnitude"]
    assert words[3:] == ["CNNs", "1 model", "50%", "0%", "Speech", "1 model", "75%", "not run"]
    bars = _bars(root)
    whole = bars[0][1]
    assert bars == [("fill-grid", whole), ("fill-trial", whole / 2), ("fill-grid", whole),  # 0% has no bar
                    ("fill-grid", whole), ("fill-trial", pytest.approx(0.75 * whole))]


def test_the_width_scorers_are_drawn_as_bars_without_a_grey_rest():
    runs = [_alone("aligned", [0.4, 0.08, 0.04]), _alone("weight-taylor", [0.4, 0.04, 0.04]), _alone("random-1", [0.4, 0.02, 0.02])]
    drawn = report.figures({"cnns": [], "yolo": [], "llms": [], "speech": [], "channels": runs})
    assert list(drawn) == ["channels.svg"]
    root = ElementTree.fromstring(drawn["channels.svg"])
    words = [element.text for element in root.iter(f"{SVG}text")]
    assert words[1:4] == ["Activation Taylor, aligned", "Weight Taylor", "Random"]
    assert words[4:] == ["YOLOv8n", "2 removals", "15.0%", "10.0%", "5.0%", "All", "2 removals", "15.0%", "10.0%", "5.0%"]
    bars = _bars(root)
    longest = bars[0][1]
    assert bars == 2 * [("fill-activations", longest), ("fill-weights", pytest.approx(longest * 2 / 3, abs=0.01)),
                        ("fill-nothing", pytest.approx(longest / 3, abs=0.01))]


def test_a_dot_on_a_big_dot_has_no_ring():
    runs = [_run([100, 90, 85], [0.8, 0.6, 0.4], score="trial-per-parameter"), _run([100, 90, 85], [0.8, 0.6, 0.3], score="weight-taylor")]
    root = ElementTree.fromstring(report.figure(CATEGORIES["cnns"], runs))
    edges = [(dot.get("r"), dot.get("class").split("stroke-")[1]) for dot in root.iter(f"{SVG}circle")]
    assert edges == [("5", "surface"), ("5", "surface"), ("3", "weights"), ("3", "surface")]


def test_every_colour_has_a_dark_one():
    found = {"cnns": [_run([100, 90, 70], [0.8, 0.6, 0.4], score=score) for score in SCORES if "cnns" in SCORES[score].categories],
             "yolo": [], "llms": [], "speech": [], "channels": [_alone("aligned", [0.4, 0.08]), _alone("random-1", [0.4, 0.04])]}
    assert sorted(report.figures(found)) == ["channels.svg", "cnns-removals.svg", "cnns.svg", "overview.svg"]
    for svg in report.figures(found).values():
        root = ElementTree.fromstring(svg)
        style = root.find(f"{SVG}style").text
        used = {name for element in root.iter() for name in (element.get("class") or "").split()}
        assert {"fill-surface", "fill-text"} <= used
        assert all(f".{name} {{" in style for name in used) and "prefers-color-scheme: dark" in style


def test_the_axes_have_round_marks():
    assert [[*report.ticks(last)] for last in (5, 8, 10, 12, 20, 30)] == [
        [0, 1, 2, 3, 4, 5], [0, 2, 4, 6, 8], [0, 2, 4, 6, 8, 10], [0, 3, 6, 9, 12], [0, 5, 10, 15, 20], [0, 10, 20, 30]]
    assert all(2 <= len(report.ticks(last)) <= 6 for last in range(2, 101))
    for model in MODELS.values():  # the last mark stands at the end of the range
        for last in (model.remove, CATEGORIES[model.category].removals):
            assert report.ticks(last)[-1] == last


# -- Files -------------------------------------------------------------------------------


def test_runs_are_collected_in_the_order_of_the_tables(tmp_path):
    made = {"cnns/b": _run([100, 80], [0.8, 0.4], score="weight-taylor"), "cnns/a": _run([100, 80], [0.8, 0.5], score="random-1"),
            "cnns/z": _run([100, 80], [0.8, 0.5]), "cnns/y": _run([100, 80], [0.8, 0.5], model="mobilenet_v2"),
            "channels/a": _alone("weight-taylor", [0.4, 0.1]), "channels/b": _alone("aligned", [0.4, 0.1])}
    unfinished = {key: value for key, value in _run([100], [0.8], score="trial-per-mac").items() if key != "end"}
    retired = _run([100, 80], [0.8, 0.5], model="former_classifier")
    for name, run in {**made, "cnns/c": unfinished, "cnns/old": retired}.items():
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / f"{name}.json").write_text(json.dumps(run))
    found = report.collect(tmp_path)
    assert [(run["model"], run["score"]) for run in found["cnns"]] == [
        ("resnet50", "trial-per-parameter"), ("resnet50", "weight-taylor"), ("resnet50", "random-1"),
        ("mobilenet_v2", "trial-per-parameter")]
    assert [run["width"] for run in found["channels"]] == ["aligned", "weight-taylor"] and found["yolo"] == []


def test_committed_runs_take_one_line_each():
    runs = [_run([100, 80], [0.8, 0.4]), _run([100, 80], [0.8, 0.5], score="random-1")]
    text = report.to_json(runs)
    assert json.loads(text) == runs and len(text.splitlines()) == len(runs) + 2


def test_the_results_name_no_machine():
    run = _run([100, 80], [0.8, 0.4], environment={"device": "mps", "machine": "arm64", "system": "Darwin", "torch": "2.10.0"})
    assert report.published(run)["environment"] == {"device": "gpu", "torch": "2.10.0"}
    assert report.published(report.published(run)) == report.published(run)
    assert report.published({**run, "environment": {"device": "cpu"}})["environment"] == {"device": "cpu"}
    for path in (report.ASSETS / "results").glob("*.json"):
        for run in json.loads(path.read_text()):
            assert run.get("environment") == report.published(run).get("environment"), path.name


def test_tables_go_to_their_places_in_the_document():
    document = "# Title\n<!-- one -->\nold\n<!-- end -->\ntext\n<!-- two -->\n<!-- end -->\n"
    filled = report.fill(document, {"one": "| new |", "two": "| \\1 |"})
    assert filled == "# Title\n<!-- one -->\n\n| new |\n\n<!-- end -->\ntext\n<!-- two -->\n\n| \\1 |\n\n<!-- end -->\n"
    assert report.fill(filled, {"one": "| new |", "two": "| \\1 |"}) == filled
    with pytest.raises(ValueError, match="0 places for 'three'"):
        report.fill(document, {"three": ""})


def test_every_table_has_its_place_in_one_of_the_pages(tmp_path, monkeypatch):
    monkeypatch.setattr(report, "PAGES", tmp_path)
    place = "<!-- {} -->\n<!-- end -->\n".format
    for name, text in (("first", place("one") + place("twice")), ("second", place("two") + place("twice")), ("third", "none\n")):
        (tmp_path / f"{name}.md").write_text(text)
    pages = {page.stem: text for page, text in report.filled({"one": "| 1 |", "two": "| 2 |"}).items()}
    assert "| 1 |" in pages["first"] and "| 2 |" not in pages["first"] and "| 2 |" in pages["second"] and pages["third"] == "none\n"
    for name, count in (("three", 0), ("twice", 2)):
        with pytest.raises(ValueError, match=f"{count} pages have a place for '{name}'"):
            report.filled({name: ""})


def test_new_runs_join_the_committed_ones_and_replace_those_they_repeat(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(report, "ASSETS", tmp_path)
    monkeypatch.setattr(report, "PAGES", tmp_path)
    for folder in ("runs/cnns", "runs/channels"):
        (tmp_path / folder).mkdir(parents=True)
    places = {"overview": ["at a glance"], "channels": ["channels: one removal"],
              "cnns": [f"cnns: {table}" for table in ("models", "average over the sizes", "average over the removals", "every removal")]}
    for page, names in places.items():
        (tmp_path / f"{page}.md").write_text("".join(f"<!-- {name} -->\n<!-- end -->\n" for name in names))
    standard = {"settings": settings(CATEGORIES["cnns"])}

    def write(*runs):
        for i, run in enumerate(runs):
            folder = "cnns" if run["score"] else "channels"
            (tmp_path / "runs" / folder / f"{i}.json").write_text(json.dumps(run))
        report.main(["--runs", str(tmp_path / "runs"), "--write"])

    first = _run([100, 80], [0.8, 0.4], **standard)
    write(first, _run([100, 80], [0.8, 0.3], score="weight-taylor", **standard),
          {**_alone("aligned", [0.4, 0.2]), "settings": settings(CATEGORIES["yolo"])})
    write(_run([100, 80], [0.8, 0.5], **standard))
    runs = report.committed()
    assert [(run["score"], run["values"][1]) for run in runs["cnns"]] == [
        ("trial-per-parameter", 0.5), ("weight-taylor", 0.3)]
    assert len(runs["channels"]) == 1 and runs["yolo"] == []
    assert {run["environment"]["device"] for run in runs["cnns"]} == {"gpu"}
    assert "| Trial removal, per parameter | **50.0** |" in (tmp_path / "cnns.md").read_text()
    assert "Activation Taylor, aligned" in (tmp_path / "channels.md").read_text()
    assert (tmp_path / "figures" / "cnns.svg").read_text() == report.figures(runs)["cnns.svg"]
    with pytest.raises(SystemExit, match="not with the defaults"):
        write(_run([100, 80], [0.8, 0.9], settings=settings(CATEGORIES["cnns"], steps=1)))
    assert report.committed() == runs


def test_the_command_prints_what_is_there(tmp_path, capsys):
    (tmp_path / "cnns").mkdir()
    (tmp_path / "cnns" / "run.json").write_text(json.dumps(_run([100, 80], [0.8, 0.4], score="weight-taylor")))
    report.main(["--runs", str(tmp_path), "--section", "cnns"])
    printed = capsys.readouterr().out
    assert "cnns: average over the sizes" in printed and "at a glance" not in printed and "every removal" not in printed
    report.main(["--runs", str(tmp_path)])
    assert "at a glance" in capsys.readouterr().out
    report.main(["--runs", str(tmp_path), "--section", "channels"])
    assert capsys.readouterr().out == ""


def test_every_width_scorer_and_score_has_a_row():
    assert len(report.LABELS) == len(SCORES) - 2 and "Random" in report.LABELS  # three random orders share one
    assert {SCORES[name].width for name in SCORES} <= set(WIDTH_SCORERS)


# -- The committed results ---------------------------------------------------------------


def test_the_committed_runs_are_those_of_the_scripts():
    found = report.committed()
    for part, category in CATEGORIES.items():
        assert [(run["model"], run["score"]) for run in found[part]] == [
            (model.name, score.name) for model in MODELS.values() if model.category == part
            for score in SCORES.values() if part in score.categories and not score.optional]
        assert all(run["settings"] == settings(category) for run in found[part])
    models, widths = ("yolov5nu", "yolov8n"), [*WIDTH_SCORERS]
    channels = [(run["model"], run["score"], run["width"]) for run in found["channels"]]
    assert {entry for entry in channels if entry[1]} == {
        (model, "trial-per-parameter", width) for model in models for width in widths if width != "aligned"}
    alone = [entry for entry in channels if not entry[1]]
    assert len(alone) == len(channels) - len(models) * (len(widths) - 1) == len({entry[0] for entry in alone}) * len(widths)


def test_runs_of_one_model_start_from_the_same_numbers():
    for part, runs in report.committed().items():
        for model in {run["model"] for run in runs}:
            mine = [run for run in runs if run["model"] == model]
            assert len({(run["checkpoint"], run["data"]) for run in mine}) == 1, (part, model)
            assert len({(run["params"][0], run["macs"][0]) for run in mine if run["score"]}) <= 1, (part, model)
            # One run used the CPU, which rounds a little differently.
            assert [run["values"][0] for run in mine] == pytest.approx([mine[0]["values"][0]] * len(mine), rel=1e-4)
            assert len({run["environment"]["torch"] for run in mine}) == 1


def figure_files() -> list:
    """The figure files of the scores and channels. Those named whole-branch-vs-parts* have their own tests."""
    return [path for path in (report.ASSETS / "figures").iterdir() if not path.name.startswith("whole-branch-vs-parts")]


def test_the_pages_show_the_committed_runs():
    found = report.committed()
    for page, text in report.filled(report.tables(found)).items():
        assert page.read_text() == text and "TODO" not in text, page.name
    assert {path.name: path.read_text() for path in figure_files()} == report.figures(found)


def test_the_pages_name_every_score_and_show_every_figure_once():
    pages = {page.name: page.read_text() for page in report.PAGES.glob("*.md")}
    for name, score in SCORES.items():
        assert f"`{name}`" in pages["importance-methods.md"] or score.optional or name in ("random-2", "random-3")
    for figure in figure_files():
        assert sum(text.count(f"/benchmarks/figures/{figure.name})") for text in pages.values()) == 1, figure.name


def test_the_overview_leads_to_every_page():
    links = re.findall(r"\]\(([\w-]+\.md)\)", (report.PAGES / "index.md").read_text())
    assert {*links, "index.md"} == {page.name for page in report.PAGES.glob("*.md")}


@pytest.mark.parametrize("category", CATEGORIES)
def test_the_page_of_a_model_type_names_its_command_and_its_data(category):
    text = page_of(category).read_text()
    assert f"bash examples/{GUIDES[category].parent.name}/run_importance.sh\n" in text
    assert text.count("\n**Data:**") + text.count("\n- **Data:**") == 1
    data = re.search(r"\*\*Data:\*\*(.+)", text)[1].replace(",", "")
    assert {CATEGORIES[category].calibration, CATEGORIES[category].evaluation} <= {int(number) for number in re.findall(r"\d+", data)}
    assert f"first {CATEGORIES[category].removals} removals" in text


# -- The guides and the pages of the site ------------------------------------------------

EXAMPLES = Path(report.__file__).resolve().parents[1]
ROOT = EXAMPLES.parent
LIBRARY = ROOT / "depth_pruning"
GUIDES = {category: EXAMPLES / folder / "README.md"
          for category, folder in (("cnns", "cnns"), ("yolo", "Yolov"), ("llms", "llms"), ("speech", "speech_models"))}
PAGES = [ROOT / "README.md", ROOT / "CONTRIBUTING.md", ROOT / "THIRD_PARTY.md", report.DOCS / "README.md", *GUIDES.values(),
         *(page for page in sorted((report.DOCS / "src/content/docs").rglob("*.md"))
           if "\n# Made from " not in page.read_text())]  # a build of the site leaves copies of the guides there


def page_of(category: str) -> Path:
    """The page with the results of a model type."""
    return report.PAGES / f"{CATEGORIES[category].title.lower().replace(' ', '-')}.md"


def _anchors(page) -> set[str]:
    """The names that GitHub gives the headings of *page*."""
    headings = re.findall(r"^#+ (.+)$", page.read_text(), re.M)
    return {re.sub(r"[^\w\- ]", "", heading.lower()).replace(" ", "-") for heading in headings}


@pytest.mark.parametrize("page", PAGES, ids=lambda page: f"{page.parent.name}/{page.stem}")
def test_every_link_and_every_command_of_a_page_leads_somewhere(page):
    text = re.sub(r"<!--.*?-->", "", page.read_text(), flags=re.S)
    links = [link for link in re.findall(r"\]\(([^)\s]+)\)", text) if not re.match(r"[a-z]+:", link)]
    assert links and "TODO" not in text and "@@" not in text
    for link in links:
        file, _, anchor = link.partition("#")
        target = (page.parent / file).resolve() if file else page
        if LIBRARY in (target, *target.parents) and not LIBRARY.is_dir():
            continue  # CI tests the wheel beside every file of the repository but the library
        assert target.exists(), link
        assert not anchor or anchor in _anchors(target), link
    for name in re.findall(r"(?:examples|tests)/[\w./-]+\.(?:py|sh)\b", text):
        assert (ROOT / name).is_file(), name


@pytest.mark.parametrize("category", GUIDES)
def test_each_guide_has_a_section_that_leads_to_its_results(category):
    _, rest = GUIDES[category].read_text().split("\n## Benchmark results\n")
    assert f"/benchmarks/{page_of(category).name})**" in rest.split("\n## ")[0]


@pytest.mark.parametrize("category", GUIDES)
def test_each_guide_gives_the_options_of_its_example_and_counts_the_scores(category):
    guide = GUIDES[category]
    model = re.search(r'model="(.+?)"', (guide.parent / "main.py").read_text()).group(1)
    parser = example_parser(type("Any", (Task,), {"category": CATEGORIES[category], "model_help": ""}), "", model)
    options = {"--" + name.replace("_", "-"): str(parser.get_default(name))
               for name in ("model", "steps", "device", "calib_size", "eval_size")}
    rows = dict(re.findall(r"^\| `(--[\w-]+)` \| `?([^|`]+?)`? \|", guide.read_text(), re.M))
    assert options.items() <= rows.items() and set(rows) - set(options) <= {"--images", "--data"}
    labels = {score.label for score in SCORES.values() if category in score.categories and not score.optional}
    assert f"{('seven', 'eight', 'nine')[len(labels) - 7]} scores" in guide.read_text()
