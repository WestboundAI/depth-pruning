"""The core works without the custom package, so the package can be deleted on its own.

Each test runs a script in a subprocess that refuses every import of
``depth_pruning.custom``, as if the package were deleted. There,
``depth_pruning`` and every name in ``dp.__all__`` import, a toy model is
ranked and pruned, and tiny Qwen3's output projection, whose heads no
declaration governs, is refused with the reason that names the fix.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

NO_CUSTOM_PACKAGE = '''
import sys


class NoCustomPackage:
    """Refuse the custom package, as if it were deleted."""

    def find_spec(self, name, path=None, target=None):
        if name == "depth_pruning.custom" or name.startswith("depth_pruning.custom."):
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
        return None


sys.meta_path.insert(0, NoCustomPackage())
'''


def _run(script: str) -> str:
    """Run *script* without the custom package from the repository root, and return what it prints."""
    path = os.pathsep.join(filter(None, (str(ROOT), os.environ.get("PYTHONPATH"))))
    result = subprocess.run([sys.executable, "-c", NO_CUSTOM_PACKAGE + textwrap.dedent(script)],
                            cwd=ROOT, env={**os.environ, "PYTHONPATH": path},
                            capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stderr
    return result.stdout


def test_every_public_name_imports():
    out = _run('''
        import depth_pruning as dp

        missing = [name for name in dp.__all__ if not hasattr(dp, name)]
        loaded = sorted(name for name in sys.modules
                        if name == "depth_pruning.custom" or name.startswith("depth_pruning.custom."))
        print(missing, loaded)
    ''')
    assert out.split() == ["[]", "[]"]


def test_a_toy_model_ranks_and_prunes():
    out = _run('''
        import torch
        import torch_pruning as tp
        from torch import nn

        import depth_pruning as dp

        torch.manual_seed(0)
        model = nn.Sequential(nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 2)).eval()
        x = torch.randn(4, 8)
        magnitude = tp.importance.GroupMagnitudeImportance()
        pruner = dp.DepthPruner(model, x, residual_groups=False, excluded={"0", "4"}, width_importance=magnitude,
                                depth_importance=dp.AggregateDepthImportance(scorer=magnitude))
        before = sum(p.numel() for p in pruner.model.parameters())
        ranked = pruner.get_pruning_groups()
        label = ranked[0].group.label
        pruner.step(groups=ranked)
        after = sum(p.numel() for p in pruner.model.parameters())
        print(label, before - after, tuple(pruner.model(x).shape))
    ''')
    assert out.split() == ["2", "72", "(4,", "2)"]


def test_undeclared_heads_are_refused_with_the_fix():
    pytest.importorskip("transformers")
    out = _run('''
        from tests.helpers.qwen import make_qwen3_pruner, tiny_qwen3

        pruner = make_qwen3_pruner(tiny_qwen3(), heads=False)
        ranked = {sg.group.label: sg for sg in pruner.get_pruning_groups()}
        o_proj = ranked["model.layers.0.self_attn.o_proj"]
        print(o_proj.importance)
        print(o_proj.group.unsupported_reason)
    ''')
    score, reason = out.strip().splitlines()
    root = "model.layers.0.self_attn.o_proj"
    assert score == "inf"
    assert re.fullmatch(
        re.escape(f"{root}: its channels cannot be removed one at a time. Its cascade reaches ")
        + r"model\.layers\.0\.self_attn\.[qkv]_proj, whose output channels a view splits into [42] × 8"
        + re.escape(". Declare these modules in a custom root with a width unit that removes whole groups, "
                    f"or exclude {root}."), reason)
