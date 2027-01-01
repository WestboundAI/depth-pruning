"""Parameter counts and JSON reports for the example scripts."""

from __future__ import annotations

import json
from pathlib import Path

from torch import nn


def parameter_count(model: nn.Module) -> int:
    """Count all parameters, including frozen ones, for the benchmark tables."""
    return sum(parameter.numel() for parameter in model.parameters())


def write_json(data, path) -> None:
    """Write *data* as JSON, replacing *path* in one step so readers never see half a file.

    A non-finite number raises instead of writing invalid JSON.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)
