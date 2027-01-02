"""The code and the tables of the README and of the website, whose pages are in ``docs/``.

Every Python block of a page runs as it is printed, on small models. What a
page takes from its reader, such as ``model`` and ``forward_fn``, comes from
:func:`given`. The tables of the reference pages must equal what
``docs/tools/reference.py`` writes. ``docs/tools/check.py``, which checks the
built website in CI, must find each kind of fault.
"""
from __future__ import annotations

import ast
import importlib.util
import inspect
import math
import re
from collections import Counter
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
import torch_pruning as tp
from torch import nn

import depth_pruning as dp
from depth_pruning.errors import MissingGradients
from tests.helpers.qwen import tiny_language_model

pytest.importorskip("depth_pruning.custom")  # the pages describe it

ROOT = Path(__file__).resolve().parents[1]
PAGES = ROOT / "docs/src/content/docs"
REFERENCE = sorted((PAGES / "reference").glob("*.md"))
TOKENS = torch.randint(0, 64, (2, 16), generator=torch.Generator().manual_seed(0))


def blocks_of(text: str, language: str = "python") -> list[str]:
    return re.findall(rf"^```{language}\n(.*?)^```", text, re.DOTALL | re.MULTILINE)


def blocks(page: Path, language: str = "python") -> list[str]:
    return blocks_of(page.read_text(), language)


def tool(name: str):
    """A script of ``docs/tools/`` as a module."""
    spec = importlib.util.spec_from_file_location(f"docs_{name}", ROOT / f"docs/tools/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# -- The code -----------------------------------------------------------------------------

class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 16))

    def forward(self, x):
        return x + self.body(x)


class Small(nn.Sequential):
    """A layer that changes the width, three residual blocks and the output layer."""

    def __init__(self):
        torch.manual_seed(0)
        super().__init__()
        self.stem = nn.Linear(8, 16)
        self.blocks = nn.Sequential(Residual(), Residual(), Residual())
        self.head = nn.Linear(16, 4)


class Parallel(nn.Module):
    """The block of the addition policy: two convolutions side by side."""

    def __init__(self):
        super().__init__()
        self.conv3, self.conv1 = nn.Conv2d(3, 3, 3, padding=1), nn.Conv2d(3, 3, 1)
        self.head = nn.Linear(3, 4)

    def forward(self, x):
        return self.head((self.conv3(x) + self.conv1(x)).mean((2, 3)))


def given(page: Path) -> dict[str, object]:
    """What *page* takes from its reader.

    The labels are the small model's own answers, so its accuracy is 1. The
    pruner has the default scorers: a page that ranks with it must show the
    backward pass that they need.
    """
    images = torch.randn(16, 8, generator=torch.Generator().manual_seed(0))
    labels = Small()(images).argmax(1)
    data = list(zip(images.split(8), labels.split(8)))

    def forward_fn(model):
        for inputs, targets in data:
            F.cross_entropy(model(inputs.detach().requires_grad_()), targets).backward()

    return dict(
        x=images, images=torch.randn(2, 3, 8, 8) if page.stem == "extensions" else images, labels=labels,
        input_ids=TOKENS, calibration_data=data, training_data=data, calibration_tokens=[TOKENS],
        features=torch.randn(16, 16), dp=dp,
        forward_fn=forward_fn, loss_fn=F.cross_entropy,
        pruner=dp.DepthPruner(Small(), images, excluded={"head"}))


def run(page: Path, monkeypatch, tmp_path) -> dict[str, object]:
    """Run the Python blocks of *page* one after the other, and return the names that they leave."""
    monkeypatch.chdir(tmp_path)  # some pages save a model
    names = given(page)
    for code in blocks(page):
        # A pruned model shares its layers with the one that it came from, so each block gets a new one.
        names["model"] = {"custom-roots": lambda: tiny_language_model("Qwen3"), "extensions": Parallel}.get(page.stem, Small)()
        if "language_model" not in code:
            exec(compile(code, str(page), "exec"), names)
        else:  # an alternative to the block before it, so the page goes on without what it leaves
            exec(compile(code, str(page), "exec"), {**names, "language_model": tiny_language_model("Qwen3")})
    return names


@pytest.mark.parametrize("page", [page for page in sorted(PAGES.rglob("*.md")) if blocks(page)], ids=lambda page: page.stem)
def test_the_code_of_a_page_runs(page, monkeypatch, tmp_path):
    run(page, monkeypatch, tmp_path)


@pytest.mark.parametrize("page", [ROOT / "README.md", PAGES / "get-started/quick-start.md"], ids=lambda page: page.stem)
def test_the_first_example_prints_what_the_page_shows(page, capsys):
    exec(compile(blocks(page)[0], str(page), "exec"), {})
    assert capsys.readouterr().out == blocks(page, "text")[0]


def test_the_install_commands_fit_this_release():
    """The library comes from PyPI. A clone, which the examples need, has the version that the page describes."""
    project = (ROOT / "pyproject.toml").read_text()
    name, version = (re.search(rf'^{key} = "(.+)"$', project, re.MULTILINE)[1] for key in ("name", "version"))
    lines = [line for page in [ROOT / "README.md", *PAGES.rglob("*.md")] for code in blocks(page, "bash")
             for line in code.splitlines()]
    clone = f"git clone --branch v{version} https://github.com/WestboundAI/depth-pruning.git"
    assert dp.__version__ == version and lines.count(f"python -m pip install {name}") == 3
    assert [line for line in lines if "github.com/WestboundAI/depth-pruning" in line] == [clone]


def test_the_model_guide_stops_when_it_runs_out_of_groups():
    page = PAGES / "prune-your-model/your-own-model.md"
    model = Small()
    model.blocks = model.blocks[:1]  # one residual branch and the stem, fewer than three removals
    names = {**given(page), "model": model}
    for code in blocks(page):
        if "language_model" not in code:
            exec(compile(code, str(page), "exec"), names)
    assert names["ranked"] == []
    assert names["pruner"].model(names["x"]).shape == (16, 4)


def test_angular_distance_needs_only_a_forward_pass_and_skips_the_stem():
    names = given(PAGES / "guides/calibration.md")
    pruner = dp.DepthPruner(Small(), names["x"], excluded={"head"}, depth_importance=dp.DepthAngularImportance())
    pruner.calibrate(lambda model: model(names["x"]))
    ranked = pruner.get_pruning_groups()
    assert [math.isfinite(entry.importance) for entry in ranked] == [True, True, True, False]
    assert ranked[-1].group.label == "stem"
    before = pruner.graph_version
    with pytest.raises(ValueError, match="Cannot prune an unscored group"):
        pruner.step(groups=ranked, n=len(ranked))
    assert pruner.graph_version == before


def test_the_forward_function_for_token_ids_measures_a_language_model():
    page = PAGES / "guides/calibration.md"
    names = {"F": F, "calibration_tokens": [TOKENS]}
    exec(next(code for code in blocks(page) if "calibration_tokens" in code), names)
    channels = dp.WidthActivationImportance()
    pruner = dp.DepthPruner(tiny_language_model("Qwen3"), TOKENS, excluded={"lm_head", "embed_tokens"},
                            graph_builder_cls=dp.DynamoGraphBuilder, output_transform=lambda out: out.logits,
                            depth_importance=dp.DepthActivationImportance(width_scorer=channels), width_importance=channels)
    pruner.calibrate(names["forward_fn"])
    assert all(math.isfinite(entry.importance) for entry in pruner.get_pruning_groups())


def test_the_metric_of_a_page_counts_every_image_once(monkeypatch, tmp_path):
    names = run(PAGES / "guides/choose-a-score.md", monkeypatch, tmp_path)
    logits = torch.eye(4)
    names["calibration_data"] = [(logits, torch.arange(4)), (logits[:1], torch.tensor([3]))]
    assert names["accuracy"](nn.Identity()) == pytest.approx(4 / 5)  # four of four, then none of one


def test_the_page_says_how_its_trial_score_differs_from_that_of_the_examples(monkeypatch, tmp_path):
    page = PAGES / "guides/choose-a-score.md"
    examples = sorted((ROOT / "examples").glob("*/main.py"))
    assert len(examples) == 4 and all("quality, cost=None)" in example.read_text() for example in examples)
    assert run(page, monkeypatch, tmp_path)["pruner"].depth_importance.cost is not None  # it divides by the parameters
    assert "`main.py` of every example passes `cost=None`" in page.read_text()


MAGNITUDE = tp.importance.GroupMagnitudeImportance(p=2, group_reduction="sum", normalizer=None)
GROUPS = {
    "the default": lambda channels: None,
    "weight magnitude": lambda channels: dp.AggregateDepthImportance(scorer=MAGNITUDE),
    "trial removal": lambda channels: tool("reference").public()["TrialRemovalImportance"](lambda model: 1.0),
    "activation taylor for the groups": lambda channels: dp.DepthActivationImportance(width_scorer=channels),
}
CHANNELS = {
    "the default": lambda: None,
    "weight magnitude": lambda: MAGNITUDE,
    "activation taylor for the channels": dp.WidthActivationImportance,
}


def measure(pruner: dp.DepthPruner, call: str, names: dict[str, object]) -> None:
    """Do what a row of the calibration page says."""
    if call == "backward":
        F.cross_entropy(pruner.model(names["x"]), names["labels"]).backward()
    else:
        getattr(pruner, call)(names["forward_fn"])


@pytest.mark.parametrize("channels", CHANNELS)
@pytest.mark.parametrize("groups", GROUPS)
def test_the_calibration_page_says_what_two_scorers_need(groups, channels):
    """What the rows of both scorers say gives every group a score, and with less the ranking stops."""
    page = PAGES / "guides/calibration.md"
    names = given(page)
    rows = re.findall(r"^\| (.+?) \| (.+?) \|$", page.read_text().split("## Weight Taylor")[0].lower(), re.MULTILINE)

    def calls(scorer: str) -> list[str]:
        [needed] = [needed for name, needed in rows if scorer in name]
        return [call for call in ("backward", "calibrate_width", "calibrate") if re.search(rf"\b{call}\b", needed)]

    def scores(calls: list[str]) -> list[float]:
        width = CHANNELS[channels]()
        pruner = dp.DepthPruner(Small(), names["x"], excluded={"head"}, width_importance=width, depth_importance=GROUPS[groups](width))
        for call in calls:
            measure(pruner, call, names)
        return [entry.importance for entry in pruner.get_pruning_groups()]

    shared = groups.startswith("activation") and channels.startswith("activation")  # one scorer fills the other
    needed = sorted({*calls(groups), *([] if shared else calls(channels))})
    assert all(map(math.isfinite, scores(needed)))
    for call in needed:
        with pytest.raises(ValueError, match="^Cannot rank "):
            scores([other for other in needed if other != call])


@pytest.mark.parametrize("channels, call, expires, says", [
    ("the default", "backward", False, "weight Taylor chooses the channels"),
    ("activation taylor for the channels", "calibrate_width", True, "makes a calibration invalid"),
])
def test_channels_that_are_not_measured_stop_the_ranking(channels, call, expires, says):
    """What Calibration says about a measurement that is missing, or from before the last removal: here under trial removal."""
    names = given(PAGES / "guides/calibration.md")
    pruner = dp.DepthPruner(Small(), names["x"], excluded={"head"}, width_importance=CHANNELS[channels](),
                            depth_importance=GROUPS["trial removal"](None))
    for _ in range(2 if expires else 1):
        with pytest.raises(ValueError, match="stem: The width scorer"):
            pruner.step()
        measure(pruner, call, names)
        pruner.step()
    assert len(dp.discover_pruning_groups(pruner)) == (2 if expires else 3)
    assert says in (PAGES / "guides/calibration.md").read_text()


def test_choosing_a_score_names_the_default_for_the_channels():
    assert "If you leave it out, weight Taylor chooses" in (PAGES / "guides/choose-a-score.md").read_text()


class Recurrent(nn.Module):
    """One LSTM and its output layer."""

    def __init__(self):
        super().__init__()
        self.rnn, self.head = nn.LSTM(8, 16, batch_first=True), nn.Linear(16, 4)

    def forward(self, x):
        return self.head(self.rnn(x)[0][:, -1])


@pytest.mark.parametrize("builder", [dp.GraphBuilder, dp.DynamoGraphBuilder], ids=lambda builder: builder.__name__)
def test_a_model_can_be_traced_and_have_nothing_to_remove(builder):
    """The model that the FAQ of the README and Your own model name for this."""
    pruner = dp.DepthPruner(Recurrent(), torch.randn(2, 5, 8), excluded={"head"}, graph_builder_cls=builder)
    before = pruner.graph_version
    pruner.step()
    assert dp.discover_pruning_groups(pruner) == [] and pruner.graph_version == before


def test_the_scorer_that_a_page_writes_ranks_the_smallest_group_first(monkeypatch, tmp_path):
    names = run(PAGES / "reference/scorers.md", monkeypatch, tmp_path)
    pruner = dp.DepthPruner(Small(), names["x"], excluded={"head"}, depth_importance=names["FewestWeights"]())
    pruner.model(names["x"]).sum().backward()  # the default width scorer chooses the channels of the first layer
    assert [entry.importance for entry in pruner.get_pruning_groups()] == [8 * 16 + 16] + 3 * [2 * 16 * 32 + 32 + 16]


def test_the_policy_of_a_page_keeps_the_convolution_that_it_names(monkeypatch, tmp_path):
    names = run(PAGES / "reference/extensions.md", monkeypatch, tmp_path)
    [kept] = dp.discover_pruning_groups(names["pruner"])
    [usual] = dp.discover_pruning_groups(dp.DepthPruner(Parallel(), names["images"], excluded={"head"}))
    assert (kept.label, usual.label) == ("addition[conv1]", "addition[conv3]")


def test_the_page_on_problems_quotes_what_a_ranking_without_gradients_says():
    page = (PAGES / "reference/troubleshooting.md").read_text()
    assert f': {MissingGradients("weight", "depth")}. To rank the others, add to excluded: "layer1"\n' in page


def test_the_page_on_pypi_gives_full_addresses():
    """PyPI shows the README without the files around it, and never lets it be changed."""
    readme, repository = (ROOT / "README.md").read_text(), "https://github.com/WestboundAI/depth-pruning"
    text = tool("pypi").full(readme, repository, "v1.2.3")
    assert all(blocks_of(text, kind) == blocks_of(readme, kind) for kind in ("python", "bash", "text", "bibtex"))
    links = re.findall(r'\]\(([^)\s]+)\)|(?:href|src)="([^"]+)"', text)
    assert [link or other for link, other in links if not (link or other).startswith("https://")] == []
    named = set(re.findall(r"/WestboundAI/depth-pruning/(?:blob/)?v1\.2\.3/([^)\"#\s]+)", text))
    assert {"LICENSE", "README.md", "assets/video/depth-pruning.gif"} <= named
    assert [name for name in named if not (ROOT / name).is_file()] == []


# -- The tables of the reference ----------------------------------------------------------

@pytest.mark.parametrize("page", REFERENCE, ids=lambda page: page.stem)
def test_the_tables_of_a_page_are_up_to_date(page):
    assert tool("reference").filled(page) == page.read_text(), "run python docs/tools/reference.py"


@pytest.mark.parametrize("page", REFERENCE, ids=lambda page: page.stem)
def test_every_call_in_a_table_fits_its_signature(page):
    reference = tool("reference")
    for wanted, table in re.findall(r"<!-- names: (.+?) -->(.+?)<!-- end -->", page.read_text(), re.DOTALL):
        for name, shown in zip(wanted.split(), re.findall(r"^\| \[?`(.+?)`", table, re.MULTILINE), strict=True):
            call = ast.parse(shown, mode="eval").body
            if isinstance(call, ast.Call):
                bound = [name] if "." in name else []  # what a method is called on
                keywords = {keyword.arg: keyword.value for keyword in call.keywords}
                target = reference.find(name)
                assert not inspect.isabstract(target), f"{name} cannot be instantiated"
                inspect.signature(target).bind(*bound, *call.args, **keywords)


def test_public_api_has_docstrings():
    """Check the library's own definitions so an inherited docstring cannot hide a gap."""
    missing = []
    for name, value in tool("reference").public().items():
        if not (inspect.isclass(value) or inspect.isfunction(value)):
            continue
        if not value.__module__.startswith("depth_pruning"):
            continue
        if not value.__doc__:
            missing.append(name)
        if inspect.isclass(value):
            for member, target in vars(value).items():
                if member.startswith("_"):
                    continue
                target = getattr(target, "__func__", target)
                if (inspect.isfunction(target) or isinstance(target, property)) and not target.__doc__:
                    missing.append(f"{name}.{member}")
    assert not missing


def test_every_public_name_is_shown_exactly_once():
    text = "\n".join(page.read_text() for page in REFERENCE)
    rows = re.findall(r"^\| (.+?) \|", text, re.MULTILINE)
    shown = Counter(re.findall(r"<!-- arguments: (\w+) -->", text) + [name for row in rows for name in re.findall(r"`(\w+)", row)])
    assert {name: shown[name] for name in tool("reference").public() if shown[name] != 1} == {}


# -- The check of the built website -------------------------------------------------------

REPOSITORY = "https://github.com/someone/something"
SITE = {
    "docs/tools/pages.mjs": f"export const repository = '{REPOSITORY}';",
    "README.md": '# Start\n<a href="#start">Top</a> <img src="logo.svg"> [Guide](https://docs.example/base/guide/#one)',
    "CONTRIBUTING.md": "[Guide](https://docs.example/base/guide/) [Start](README.md#start)",
    "logo.svg": "<svg/>",
    "docs/dist/picture.svg": "<svg/>",
    "docs/dist/first.svg": "<svg/>",
    "docs/dist/index.html": '<link rel="canonical" href="https://docs.example/base/">'
                            '<nav class="sidebar"><a href="/base/">Home</a><a href="/base/guide/">Guide</a></nav>',
    "docs/dist/guide/index.html": f'<h2 id="one">One</h2><a href="#one">Up</a><a href="../">Home</a><img src="/base/picture.svg"><video poster="/base/first.svg"></video>'
                                  f'<a href="{REPOSITORY}/blob/main/README.md#start">Source</a><a href="https://other.example/x">Other</a>',
}


@pytest.mark.parametrize("file, old, new, problem", [
    ("README.md", "", "", None),
    ("README.md", "#start", "#stop", f"README.md: {REPOSITORY}/blob/main/README.md#stop names no heading of its page"),
    ("README.md", "logo.svg", "old.svg", f"README.md: {REPOSITORY}/blob/main/old.svg is no file of the repository"),
    ("README.md", "guide/#one", "guide/#two", "README.md: https://docs.example/base/guide/#two names no heading of its page"),
    ("CONTRIBUTING.md", "guide/", "old/", "CONTRIBUTING.md: https://docs.example/base/old/ leads nowhere"),
    ("docs/dist/guide/index.html", "#one", "#two", "/base/guide/: https://docs.example/base/guide/#two names no heading of its page"),
    ("docs/dist/guide/index.html", "../", "../old/", "/base/guide/: https://docs.example/base/old/ leads nowhere"),
    ("docs/dist/guide/index.html", "/base/picture.svg", "/picture.svg", "/base/guide/: https://docs.example/picture.svg leads nowhere"),
    ("docs/dist/guide/index.html", "/base/first.svg", "first.svg", "/base/guide/: https://docs.example/base/guide/first.svg leads nowhere"),
    ("docs/dist/guide/index.html", "README.md#", "OLD.md#", f"/base/guide/: {REPOSITORY}/blob/main/OLD.md#start is no file of the repository"),
    ("docs/dist/index.html", '<a href="/base/guide/">Guide</a>', "", "/base/guide/ is not in the menu"),
])
def test_the_check_of_the_website_finds_each_fault(file, old, new, problem, tmp_path):
    for name, text in {**SITE, file: SITE[file].replace(old, new)}.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text)
    checked, found = tool("check").check(tmp_path / "docs/dist", "/base/", tmp_path, {"README.md", "logo.svg"})
    assert found == ([problem] if problem else []) and checked.startswith("2 pages")
