"""The core works without a scorer that is one module, so the module can be deleted on its own.

A scorer is a plug-in: one module in ``depth_scorers`` or ``width_scorers``
plus its tests. ``tests/test_import_layers.py`` forbids a library import of
such a module; this file shows the core running without it.

The optional scorer modules are those that ``import depth_pruning`` does
not load, so a scorer added later is covered without an edit here. For
each, a script runs in a subprocess that refuses the module, as if its
file were deleted. There, ``depth_pruning`` and every name in
``dp.__all__`` import, and a toy model is ranked and pruned: with the
default scorers, and with a scorer written in the script that tries each
removal. At most one test file names such a module, so deleting the
module with that file leaves no broken import in the suite.
"""

from __future__ import annotations

import ast
import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ("depth_pruning.pruning.importance.depth_scorers", "depth_pruning.pruning.importance.width_scorers")
NOT_WRITTEN = f"{PACKAGES[0]}.not_written_yet"
"""A scorer module that does not exist: the control, for which the script runs on the core as it is."""

REFUSE = '''
import sys

REFUSED = {refused!r}


class Deleted:
    """Refuse one module, as if its file were deleted."""

    def find_spec(self, name, path=None, target=None):
        if name == REFUSED or name.startswith(REFUSED + "."):
            raise ModuleNotFoundError(f"No module named {{name!r}}", name=name)
        return None


sys.meta_path.insert(0, Deleted())
'''

OPTIONAL = f'''
import importlib
import pkgutil
import sys

import depth_pruning

loaded = set(sys.modules)
for package in {PACKAGES!r}:
    for module in pkgutil.walk_packages(importlib.import_module(package).__path__, package + "."):
        if module.name not in loaded:
            print(module.name)
'''

CORE = '''
import importlib
import math

import torch
from torch import nn

import depth_pruning as dp

missing = [name for name in dp.__all__ if not hasattr(dp, name)]
loaded = sorted(name for name in sys.modules if name == REFUSED or name.startswith(REFUSED + "."))
try:
    importlib.import_module(REFUSED)
    refused = False
except ModuleNotFoundError:
    refused = True
print(missing, loaded, refused)


class MetricAfterRemoval(dp.DepthImportance):
    """A user's own scorer: the less of the metric a removal leaves, the higher its score."""

    scores_in_batch = True

    def __init__(self, metric):
        self.metric = metric

    def score_groups(self, groups):
        left = [group.trial(self.metric) for group in groups]
        return [math.inf if after is None else -after for after in left]

    def score_group(self, group):
        return self.score_groups([group])[0]


torch.manual_seed(0)
x = torch.randn(4, 8)
for own_scorer in (False, True):
    model = nn.Sequential(nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 2)).eval()
    target = model(x).detach()
    scorers = {"depth_importance": MetricAfterRemoval(lambda m: -(m(x) - target).abs().mean().item())}
    pruner = dp.DepthPruner(model, x, residual_groups=False, excluded={"0", "4"}, **(scorers if own_scorer else {}))
    pruner.model(x).square().sum().backward()  # the default scorers read weight gradients
    before = sum(p.numel() for p in pruner.model.parameters())
    ranked = pruner.get_pruning_groups()
    label = ranked[0].group.label
    pruner.step(groups=ranked)
    after = sum(p.numel() for p in pruner.model.parameters())
    print(label, math.isfinite(ranked[0].importance), before - after, tuple(pruner.model(x).shape))
'''


def _run(script: str, refused: str | None = None) -> list[str]:
    """Run *script* from the repository root, without the module *refused*, and return the lines it prints."""
    header = REFUSE.format(refused=refused) if refused else ""
    path = os.pathsep.join(filter(None, (str(ROOT), os.environ.get("PYTHONPATH"))))
    result = subprocess.run([sys.executable, "-c", header + textwrap.dedent(script)],
                            cwd=ROOT, env={**os.environ, "PYTHONPATH": path},
                            capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stderr
    return result.stdout.splitlines()


@pytest.fixture(scope="module")
def optional_modules() -> list[str]:
    """The scorer modules that ``import depth_pruning`` does not load."""
    return _run(OPTIONAL)


def _imports(path: Path) -> set[str]:
    """The modules that the file *path* imports; ``from a import b`` counts as ``a`` and as ``a.b``."""
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            names.add(node.module)
            names.update(f"{node.module}.{alias.name}" for alias in node.names)
    return names


def _names(path: Path, module: str) -> bool:
    """Whether the file *path* imports *module* or spells its dotted name, as an ``importorskip`` or a patch does."""
    spelled = re.search(rf"(?<![\w.]){re.escape(module)}(?!\w)", path.read_text())
    return bool(spelled) or any(name == module or name.startswith(module + ".") for name in _imports(path))


def test_the_core_runs_without_an_optional_scorer(optional_modules):
    """Also without :data:`NOT_WRITTEN`, the control: the same lines with every module in place."""
    for module in [NOT_WRITTEN, *optional_modules]:
        assert _run(CORE, refused=module) == [
            "[] [] True",  # every public name imports, the module was never loaded, and it is refused
            "2 True 72 (4, 2)",  # the default scorers
            "2 True 72 (4, 2)",  # a scorer of the user's own that tries removals
        ], module


def test_one_test_file_at_most_names_an_optional_scorer(optional_modules):
    tests = sorted((ROOT / "tests").rglob("*.py"))
    naming = {module: [str(path.relative_to(ROOT)) for path in tests if _names(path, module)]
              for module in optional_modules}
    assert not {module: files for module, files in naming.items() if len(files) > 1}


def test_the_search_for_a_module_name_finds_every_spelling(tmp_path):
    module = f"{PACKAGES[0]}.scorer"
    spellings = {
        "plain": f"import {module}\n",
        "names": f"from {module} import Scorer\n",
        "package": f"from {PACKAGES[0]} import (\n    other,\n    scorer,\n)\n",
        "string": f'import pytest\n\nscorer = pytest.importorskip("{module}")\n',
        "sibling": f"from {module}_helpers import Scorer\nimport {PACKAGES[0]}.other\n",
    }
    found = {}
    for name, source in spellings.items():
        path = tmp_path / f"{name}.py"
        path.write_text(source)
        found[name] = _names(path, module)
    assert found == {"plain": True, "names": True, "package": True, "string": True, "sibling": False}
