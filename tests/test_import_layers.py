"""Library imports point down a layer table and form no cycle.

:data:`LEVELS` gives every library module a level. An import may reach the
same or a lower level. Package ``__init__`` modules are facades that
re-export public names. Library code never imports a name through one, so a
low-level module cannot trigger a facade that imports it back. Imports under
``if TYPE_CHECKING:`` are exempt.

A scorer is a plug-in: one module in ``depth_scorers`` or ``width_scorers``
that nothing in the library imports, so deleting the module breaks no
import. :data:`ALLOWED_SCORER_IMPORTS` holds the imports of the scorers that
existed before that rule. A new scorer gets no entry.

The allow-lists hold the violations that remain. They may only shrink: an
entry that no longer occurs fails the test until it is removed, and so does
a function-level import count below :data:`FUNCTION_IMPORTS`.

Every module also starts with :data:`LICENSE_NOTE`, which stays with a file
that somebody copies on its own.
"""
from __future__ import annotations

import ast
from collections import defaultdict
from pathlib import Path

import depth_pruning

PACKAGE = Path(depth_pruning.__file__).resolve().parent

LICENSE_NOTE = "# Copyright 2027 Westbound AI\n# SPDX-License-Identifier: Apache-2.0\n"

LEVELS = {
    "custom": 14,
    "pruner": 13,
    "pruning.collection": 12,
    "pruning.importance.defaults": 11,
    "pruning.importance.depth_scorers": 10,
    "pruning.importance.width_scorers": 9,
    "pruning.importance": 8,
    "pruning.calibration": 8,
    "pruning.group": 7,
    "pruning.decision": 6,
    "pruning.discovery": 6,
    "pruning.transaction": 6,
    "pruning.roots": 5,
    "pruning.eligibility": 5,
    "pruning.width": 4,
    "pruning.calibration.planning": 4,
    "pruning.calibration.results": 4,
    "pruning.regime": 4,
    "graph.graph_builder": 3,
    "graph.export": 3,
    "graph.tracing": 3,
    "graph.addition": 2,
    "graph.rewrite": 2,
    "graph.dependency": 1,
    "graph.detach": 1,
    "graph.devices": 1,
    "graph.dropout": 1,
    "graph.ops": 1,
    "graph.second_trace": 1,
    "graph.taps": 1,
    "graph.chain_walk": 1,
    "graph.channel_check": 1,
    "graph.merge_handlers": 1,
    "graph.cat_ancestors": 1,
    "graph.fx_grouping": 1,
    "graph.with_blocks": 1,
    "errors": 0,
    "_types": 0,
    "custom_pruners": 0,
    "utils": 0,
}
"""Level of each module, or of every module in a package, without the ``depth_pruning.`` prefix."""

UPWARD: set[tuple[str, str]] = set()
"""Module pairs that still import a higher level."""

CYCLE: set[tuple[str, str]] = set()
"""Same-level imports that still close a cycle."""

FACADE: set[tuple[str, str, str]] = set()
"""(module, package, name) imports that still go through a package facade."""

FUNCTION_IMPORTS = 0
"""Library import statements placed inside functions."""

CUSTOM = "custom"
"""The custom package, which the rest of the library never imports, so that it can be deleted."""

INTO_CUSTOM: set[tuple[str, str]] = set()
"""(module, target) imports of the custom package from outside it that still remain."""

SCORER_PACKAGES = ("pruning.importance.depth_scorers", "pruning.importance.width_scorers")
"""The two role packages. Each of their modules is a scorer, apart from :data:`WIDTH_SUPPORT`."""

WIDTH_SUPPORT = (
    "pruning.importance.width_scorers.recorded_scores",
    "pruning.importance.width_scorers.terms",
    "pruning.importance.width_scorers.tp_adapter",
    "pruning.importance.width_scorers.unit_scorers",
)
"""What serves every width edit, whichever scorer ranks; the pruner, depth scorers and custom package import it."""

ALLOWED_SCORER_IMPORTS: set[tuple[str, str]] = {
    # Exported from the importance facade.
    ("pruning.importance", "pruning.importance.depth_scorers.activation"),
    ("pruning.importance", "pruning.importance.depth_scorers.aggregate"),
    ("pruning.importance", "pruning.importance.depth_scorers.angular"),
    ("pruning.importance", "pruning.importance.depth_scorers.weight_terms"),
    ("pruning.importance", "pruning.importance.width_scorers.activation"),
    # The pruner's default depth scorer.
    ("pruning.importance.defaults", "pruning.importance.depth_scorers.aggregate"),
    # A scorer's own other half.
    ("pruning.importance.depth_scorers.activation", "pruning.importance.width_scorers.activation"),
    ("pruning.importance.depth_scorers.aggregate", "pruning.importance.depth_scorers.weight_terms"),
}
"""(module, scorer module) imports that remain, all of scorers older than the rule."""


def _name(path: Path) -> str:
    parts = path.relative_to(PACKAGE).with_suffix("").parts
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


MODULES = {_name(path): path for path in PACKAGE.rglob("*.py")}
FACADES = {name for name, path in MODULES.items() if path.name == "__init__.py"}


def _level(module: str) -> int | None:
    parts = module.split(".")
    for end in range(len(parts), 0, -1):
        level = LEVELS.get(".".join(parts[:end]))
        if level is not None:
            return level
    return None


def _resolve(module: str, node: ast.ImportFrom) -> str | None:
    """The absolute name, without the package prefix, of a ``from`` import's module."""
    if node.level == 0:
        name = node.module or ""
        if name != "depth_pruning" and not name.startswith("depth_pruning."):
            return None
        return name.removeprefix("depth_pruning").removeprefix(".")
    parts = module.split(".") if module else []
    base = parts if module in FACADES else parts[:-1]
    base = base[:len(base) - node.level + 1]
    return ".".join(base + ([node.module] if node.module else []))


def _is_type_checking(node: ast.AST) -> bool:
    test = getattr(node, "test", None)
    return isinstance(node, ast.If) and (
        isinstance(test, ast.Name) and test.id == "TYPE_CHECKING"
        or isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING")


def _imports(module: str):
    """Yield ``(target, name, line, in_function)`` for each library import of *module*.

    *target* is a module, or a facade with *name* the name taken from it.
    """
    def visit(node, in_function):
        for child in ast.iter_child_nodes(node):
            if _is_type_checking(child):
                continue
            if isinstance(child, ast.Import):
                for alias in child.names:
                    if alias.name.startswith("depth_pruning."):
                        yield alias.name.removeprefix("depth_pruning."), None, child.lineno, in_function
            elif isinstance(child, ast.ImportFrom):
                target = _resolve(module, child)
                if target is not None:
                    for alias in child.names:
                        sub = f"{target}.{alias.name}".lstrip(".")
                        if sub in MODULES:
                            yield sub, None, child.lineno, in_function
                        else:
                            yield target, alias.name, child.lineno, in_function
            yield from visit(child, in_function or isinstance(
                child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)))

    yield from visit(ast.parse(MODULES[module].read_text()), False)


def _library_imports():
    """Imports made by modules that are not facades."""
    for module in sorted(set(MODULES) - FACADES):
        for target, name, line, in_function in _imports(module):
            yield module, target, name, line, in_function


def test_every_module_has_a_level():
    assert not [m for m in MODULES if m not in FACADES and _level(m) is None]


def test_every_module_starts_with_the_license_note():
    missing = [name or "__init__" for name, path in MODULES.items() if not path.read_text(encoding="utf-8").startswith(LICENSE_NOTE)]
    assert not missing, f"put LICENSE_NOTE on top of {sorted(missing)}"


def test_imports_point_down():
    found, upward = set(), []
    for module, target, name, line, _ in _library_imports():
        if target in FACADES or _level(target) <= _level(module):
            continue
        found.add((module, target))
        if (module, target) not in UPWARD:
            upward.append(f"{module}:{line} (L{_level(module)}) imports {target} (L{_level(target)})")
    assert not upward
    assert not UPWARD - found, f"remove resolved entries from UPWARD: {sorted(UPWARD - found)}"


def test_no_name_comes_through_a_facade():
    found, through = set(), []
    for module, target, name, line, _ in _library_imports():
        if target in FACADES and name is not None:
            found.add((module, target, name))
            if (module, target, name) not in FACADE:
                through.append(f"{module}:{line} takes {name} from the {target or 'depth_pruning'} facade")
    assert not through
    assert not FACADE - found, f"remove resolved entries from FACADE: {sorted(FACADE - found)}"


def test_facades_reexport_only_public_names():
    private = [f"{facade}:{line} {name}" for facade in FACADES
               for target, name, line, _ in _imports(facade)
               if name is not None and name.startswith("_")]
    assert not private


def test_no_import_cycle():
    graph = defaultdict(set)
    found = set()
    for module, target, name, _, _ in _library_imports():
        if target in FACADES or target == module or (module, target) in UPWARD:
            continue
        if (module, target) in CYCLE:
            found.add((module, target))
            continue
        graph[module].add(target)
    assert not CYCLE - found, f"remove resolved entries from CYCLE: {sorted(CYCLE - found)}"

    state: dict[str, int] = {}
    path: list[str] = []

    def visit(module):
        state[module] = 1
        path.append(module)
        for target in sorted(graph[module]):
            if state.get(target) == 1:
                cycle = path[path.index(target):] + [target]
                raise AssertionError("import cycle: " + " -> ".join(cycle))
            if target not in state:
                visit(target)
        path.pop()
        state[module] = 2

    for module in sorted(graph):
        if module not in state:
            visit(module)


def _in_custom(module: str) -> bool:
    return module == CUSTOM or module.startswith(f"{CUSTOM}.")


def _every_import(module: str):
    """Yield ``(target, line)`` for every library import of *module*, wherever it is.

    Unlike :func:`_imports`, this includes imports under ``if TYPE_CHECKING:``.
    """
    for node in ast.walk(ast.parse(MODULES[module].read_text())):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "depth_pruning" or alias.name.startswith("depth_pruning."):
                    yield alias.name.removeprefix("depth_pruning").removeprefix("."), node.lineno
        elif isinstance(node, ast.ImportFrom):
            target = _resolve(module, node)
            if target is not None:
                for alias in node.names:
                    sub = f"{target}.{alias.name}".lstrip(".")
                    yield (sub if sub in MODULES else target), node.lineno


def test_only_the_custom_package_imports_itself():
    found, into = set(), []
    for module in sorted(m for m in MODULES if not _in_custom(m)):
        for target, line in _every_import(module):
            if _in_custom(target):
                found.add((module, target))
                if (module, target) not in INTO_CUSTOM:
                    into.append(f"{module or 'depth_pruning'}:{line} imports {target}")
    assert not into
    assert not INTO_CUSTOM - found, f"remove resolved entries from INTO_CUSTOM: {sorted(INTO_CUSTOM - found)}"


def _is_scorer_module(module: str) -> bool:
    if module in FACADES or not any(module.startswith(f"{package}.") for package in SCORER_PACKAGES):
        return False
    return not any(module == support or module.startswith(f"{support}.") for support in WIDTH_SUPPORT)


def test_no_module_imports_a_scorer_module():
    assert any(map(_is_scorer_module, MODULES))
    found, importing = set(), []
    for module in sorted(MODULES):
        for target, line in _every_import(module):
            if target != module and _is_scorer_module(target):
                found.add((module, target))
                if (module, target) not in ALLOWED_SCORER_IMPORTS:
                    importing.append(f"{module or 'depth_pruning'}:{line} imports the scorer module {target}")
    assert not importing
    assert not ALLOWED_SCORER_IMPORTS - found, (
        f"remove resolved entries from ALLOWED_SCORER_IMPORTS: {sorted(ALLOWED_SCORER_IMPORTS - found)}")


def test_function_level_imports_only_shrink():
    statements = sorted((module, line) for module, _, _, line, in_function in _library_imports() if in_function)
    assert len(statements) <= FUNCTION_IMPORTS, f"function-level imports: {statements}"
    assert len(statements) == FUNCTION_IMPORTS, f"lower FUNCTION_IMPORTS to {len(statements)}"
