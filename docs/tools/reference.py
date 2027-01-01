"""Generate reference tables from the library's docstrings.

    python docs/tools/reference.py

The script replaces the rows between markers like these in each reference page.

    <!-- names: ScoredGroup PruningGroup.trial -->
    <!-- end -->

``names`` lists required arguments and the first sentence of each docstring.
``arguments`` reads the ``Args:`` section of a single docstring. The documentation
tests check that tables are current and cover every public name.
"""
from __future__ import annotations

import enum
import importlib
import inspect
import os
import pkgutil
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PAGES = ROOT / "docs/src/content/docs/reference"
MARKED = re.compile(r"(<!-- (names|arguments): ([\w.\s]+?) -->\n).*?(<!-- end -->)", re.DOTALL)
SHOWN = 4
"""Maximum number of required arguments to show in a call."""


def public() -> dict[str, object]:
    """Collect package exports, metric functions and depth scorers for the reference."""
    import depth_pruning
    from depth_pruning import custom
    from depth_pruning.pruning.importance import depth_scorers
    from depth_pruning.utils import metrics

    found = {name: getattr(module, name) for module in (depth_pruning, custom) for name in module.__all__}
    modules = [metrics, *(importlib.import_module(f"{depth_scorers.__name__}.{module.name}")
                          for module in pkgutil.iter_modules(depth_scorers.__path__))]
    for module in modules:
        for name, value in vars(module).items():
            own = getattr(value, "__module__", None) == module.__name__ and not name.startswith("_")
            if own and (inspect.isfunction(value) if module is metrics else
                        inspect.isclass(value) and issubclass(value, depth_pruning.DepthImportance)):
                found[name] = value
    return found


def markdown(text: str) -> str:
    """Convert inline docstring markup to a single Markdown table cell."""
    text = re.sub(r":\w+:`(?:~[\w.]+\.|([^`<]*?)\s*<[^`]*>|)([\w.]*)`", r"``\1\2``", " ".join(text.split()))
    text = re.sub(r"(?<![\w*])\*(\w+)\*(?![\w*])", r"``\1``", text)
    return text.replace("``", "`").replace("|", r"\|")


def sentence(value: object) -> str:
    """Return the first sentence of a docstring as Markdown."""
    first = markdown((inspect.getdoc(value) or "").split("\n\n")[0])
    return re.split(r"(?<!e\.g\.)(?<!i\.e\.)(?<=\.)\s", first, maxsplit=1)[0]


def call(name: str, value: object) -> str:
    """Show a short call with required arguments when readers can call the object directly.

    Use ``=...`` for required keyword-only arguments and a bare name for long or open-ended constructors.
    """
    if isinstance(value, property) or inspect.isabstract(value):
        return name
    if inspect.isclass(value) and issubclass(value, (BaseException, enum.Enum)):
        return name
    given = [argument for argument in inspect.signature(value).parameters.values() if argument.name not in ("self", "cls")]
    open_ended = [argument for argument in given if argument.kind in (argument.VAR_POSITIONAL, argument.VAR_KEYWORD)]
    needed = [f"{argument.name}=..." if argument.kind is argument.KEYWORD_ONLY else argument.name
              for argument in given if argument.default is argument.empty and argument not in open_ended]
    if inspect.isclass(value) and (not given or open_ended) or len(needed) > SHOWN:
        return name
    return f"{name}({', '.join(needed)})"


def source(value: object, page: Path) -> str:
    """Return a path from the reference page to the source file defining the object."""
    import depth_pruning

    file = Path(sys.modules[value.__module__].__file__).relative_to(Path(depth_pruning.__file__).parents[1])
    return Path(os.path.relpath(ROOT / file, page.parent)).as_posix()


def find(name: str) -> object:
    """Resolve a public name or a ``Class.method`` reference without binding descriptors."""
    owner, _, method = name.partition(".")
    value = public()[owner]
    value = inspect.getattr_static(value, method) if method else value
    return getattr(value, "__func__", value)  # a class method shows its own arguments


def names(wanted: list[str], page: Path) -> str:
    """Build a Markdown table of public names or methods with their summaries."""
    rows, does = [], True
    for name in wanted:
        value, method = find(name), name.partition(".")[2]
        does = does and inspect.isfunction(value)
        text = f"`{call(method or name, value)}`"
        rows.append(f"| {text if method else f'[{text}]({source(value, page)})'} | {sentence(value)} |")
    return "\n".join([f"| Name | What it {'does' if does else 'is'} |", "|---|---|", *rows])


def arguments(name: str) -> str:
    """Build an argument table from the docstring and the signature defaults."""
    value = public()[name]
    section = re.search(r"^Args:\n(.*?)(?=^\S|\Z)", inspect.getdoc(value), re.DOTALL | re.MULTILINE)[1]
    rows = ["| Argument | Meaning |", "|---|---|"]
    for argument, text in re.findall(r"^    (\w+): (.*?)(?=^    \w|\Z)", section, re.DOTALL | re.MULTILINE):
        default = inspect.signature(value).parameters[argument].default
        shown = argument if default in (inspect.Parameter.empty, None, ()) else f"{argument}={default!r}"
        rows.append(f"| `{shown}` | {markdown(text)} |")
    return "\n".join(rows)


def filled(page: Path) -> str:
    """Return the page with all marked tables regenerated."""
    def table(match: re.Match) -> str:
        head, kind, wanted, end = match.groups()
        rows = names(wanted.split(), page) if kind == "names" else arguments(wanted)
        return f"{head}\n{rows}\n\n{end}"

    return MARKED.sub(table, page.read_text(encoding="utf-8"))


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    for page in sorted(PAGES.glob("*.md")):
        text = filled(page)
        if text != page.read_text(encoding="utf-8"):
            page.write_text(text, encoding="utf-8")
            print(f"updated {page.relative_to(ROOT)}")
