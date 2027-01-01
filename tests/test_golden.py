"""Recorded rankings, decisions and edits that a refactor must reproduce.

Each fixture traces a seeded model and runs three rounds that rank every
pruning group and prune the least important one, as the examples do. The
rankings, decisions, edits and outputs must match the fixture's record in
``tests/golden/``. Discrete fields must match exactly and floats to
``rtol=1e-5``. On another platform or PyTorch version, weights and sums can
differ in the last bit and swap channels whose importance ties to that
precision, so there the selected channels are compared by count only, the
outputs after pruning are not compared, and the records in
:data:`PLATFORM_RTOL` get a wider tolerance.

``DP_REGEN_GOLDEN=1`` rewrites the records instead of comparing them. A
change that only moves code must leave them byte-identical on the machine
that wrote them (``git diff --exit-code tests/golden``).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import re
import sys
from pathlib import Path

import pytest
import torch
from torch.utils._pytree import tree_leaves

import depth_pruning as dp
from tests.helpers.fixtures import FIXTURES

GOLDEN = Path(__file__).with_name("golden")
REGEN = os.environ.get("DP_REGEN_GOLDEN") == "1"
RTOL, ATOL = 1e-5, 1e-6
PLATFORM_RTOL = {"qwen3-angular-additions": 2e-3}
"""The relative tolerance on another platform of the records whose scores need more than :data:`RTOL`.

The angular score is the arccosine of a float32 cosine. At the smallest
angles recorded, that cosine is within 1.1e-4 of 1 and one unit in its last
place moves the score by 2.9e-4.
"""
ROUNDS = 3
PLATFORM = hashlib.sha256(f"{sys.platform}-{platform.machine()} torch-{torch.__version__}".encode()).hexdigest()[:12]
"""Tells whether a record comes from this platform and PyTorch version, without naming them."""
SELECTION = re.compile(r"^\d+ (indices|actions)\b")
"""Channel selections and cascades, recorded as their count and contents."""
MIN_GAP = 4
"""Neighbouring finite scores differ by more than this many tolerances, so scores
that stay within one on another platform keep their order."""


# Recording ---------------------------------------------------------------------

def _summary(output) -> list:
    """Shape, absolute sum and absolute maximum of every output tensor."""
    leaves = [t.detach().double() for t in tree_leaves(output) if torch.is_tensor(t)]
    return [[list(t.shape), t.abs().sum().item(), t.abs().max().item()] for t in leaves]


def _digest(value) -> str:
    return hashlib.sha1(json.dumps(value).encode()).hexdigest()[:16]


def _indices(values) -> str:
    """The count of channel indices, then up to 16 of them or their digest."""
    values = list(values)
    shown = ",".join(map(str, values)) if len(values) <= 16 else _digest(values)
    return f"{len(values)} indices {shown}".rstrip()


def _actions(actions: list[list]) -> str:
    """The count and digest of a cascade, which can touch dozens of modules."""
    return f"{len(actions)} actions {_digest(actions)}"


def _decision(group: dp.PruningGroup) -> dict:
    """The regime, selected channels and width edits that pruning replays."""
    decision = group.decision
    if decision is None:
        return {}
    entry: dict = {"regime": decision.regime.name}
    edits = []
    for edit in decision.edits:
        seed = edit.seed
        record = {"seed": [seed.module, seed.direction, _indices(seed.indices)]}
        if seed.unit is not None and seed.unit.layout:
            # Sorted by module name: each planner lists the projections in its own order.
            record["heads"] = [list(head) for head in sorted(seed.unit.layout)]
        if seed.terminal_input:
            record["terminal_input"] = True
        record["actions"] = _actions([[a.module, a.direction, a.width, list(a.indices)]
                                      for a in edit.actions])
        edits.append(record)
    if edits:
        entry["edits"] = edits
    plan = decision.addition_plan
    if plan is not None:
        entry["removed"] = _indices(plan.removed)
        entry["actions"] = _actions([[a.module, a.direction, list(a.indices), list(a.roots)]
                                     for a in plan.actions])
    return entry


def _entry(scored: dp.ScoredGroup) -> dict:
    group = scored.group
    entry = {"label": group.label, "score": float(scored.importance)}
    if group.unsupported_reason:
        entry["unsupported"] = group.unsupported_reason
    entry.update(_decision(group))
    return entry


def record(name: str) -> dict:
    """Rank and prune one fixture for :data:`ROUNDS` rounds and summarize each."""
    setup = FIXTURES[name]()
    pruner = setup.pruner
    with torch.no_grad():
        outputs = _summary(setup.run(pruner.model))
    shapes = {n: list(p.shape) for n, p in pruner.model.named_parameters()}
    modules = {n for n, _ in pruner.model.named_modules()}
    rounds = []
    for _ in range(ROUNDS):
        if setup.calibrate is not None:
            setup.calibrate(pruner)
        ranked = pruner.get_pruning_groups()
        rounds.append([_entry(scored) for scored in ranked])
        pruner.step(groups=ranked)
    after = {n: list(p.shape) for n, p in pruner.model.named_parameters()}
    with torch.no_grad():
        pruned_outputs = _summary(setup.run(pruner.model))
    return {
        "platform": PLATFORM,
        "parameters": [sum(math.prod(s) for s in shapes.values()),
                       sum(math.prod(s) for s in after.values())],
        "outputs": outputs,
        "pruned": [ranking[0]["label"] for ranking in rounds],
        "deleted_modules": sorted(modules - {n for n, _ in pruner.model.named_modules()}),
        "resized_parameters": {n: [shapes[n], s] for n, s in after.items() if shapes.get(n) != s},
        "pruned_outputs": pruned_outputs,
        "rounds": rounds,
    }


def _inline(value) -> bool:
    return not isinstance(value, dict) and (
        not isinstance(value, list) or all(_inline(v) for v in value))


def dumps(value, indent: str = "") -> str:
    """JSON with one dict entry or list record per line and flat lists inline."""
    if _inline(value) or value == {}:
        return json.dumps(value)
    inner = indent + "  "
    if isinstance(value, dict):
        body = ",\n".join(f"{inner}{json.dumps(k)}: {dumps(v, inner)}" for k, v in value.items())
        return "{\n" + body + "\n" + indent + "}"
    return "[\n" + ",\n".join(inner + dumps(v, inner) for v in value) + "\n" + indent + "]"


# Comparison ------------------------------------------------------------------

def _compare(expected, actual, path: str = "$", *, exact: bool = True, rtol: float = RTOL) -> None:
    if not exact and isinstance(expected, str) and SELECTION.match(expected):
        assert isinstance(actual, str) and actual.split()[:2] == expected.split()[:2], \
            f"{path}: {actual!r} != {expected!r}"
    elif isinstance(expected, float) or isinstance(actual, float):
        assert isinstance(actual, (int, float)) and isinstance(expected, (int, float)), path
        if math.isfinite(expected) and math.isfinite(actual):
            assert math.isclose(actual, expected, rel_tol=rtol, abs_tol=ATOL), \
                f"{path}: {actual!r} != {expected!r}"
        else:
            assert actual == expected, f"{path}: {actual!r} != {expected!r}"
    elif isinstance(expected, dict):
        assert isinstance(actual, dict), f"{path}: {actual!r} is not a mapping"
        assert actual.keys() == expected.keys(), f"{path}: keys {sorted(actual)} != {sorted(expected)}"
        for key, value in expected.items():
            _compare(value, actual[key], f"{path}.{key}", exact=exact, rtol=rtol)
    elif isinstance(expected, list):
        assert isinstance(actual, list), f"{path}: {actual!r} is not a list"
        assert len(actual) == len(expected), f"{path}: length {len(actual)} != {len(expected)}"
        for index, (e, a) in enumerate(zip(expected, actual)):
            _compare(e, a, f"{path}[{index}]", exact=exact, rtol=rtol)
    else:
        assert actual == expected, f"{path}: {actual!r} != {expected!r}"


def _check_gaps(rounds: list[list[dict]], rtol: float) -> None:
    for ranking in rounds:
        scores = [entry["score"] for entry in ranking if math.isfinite(entry["score"])]
        assert scores, "no finite score to prune"
        for low, high in zip(scores, scores[1:]):
            assert high - low > MIN_GAP * rtol * max(abs(low), abs(high)), \
                f"near-tied scores {low!r} and {high!r} could swap on another platform"


@pytest.mark.parametrize("name", list(FIXTURES))
def test_golden(name):
    actual = record(name)
    path = GOLDEN / f"{name}.json"
    rtol = PLATFORM_RTOL.get(name, RTOL)
    if REGEN:
        _check_gaps(actual["rounds"], rtol)
        path.parent.mkdir(exist_ok=True)
        path.write_text(dumps(actual) + "\n")
        return
    assert path.exists(), f"no record for {name}; run with DP_REGEN_GOLDEN=1"
    expected = json.loads(path.read_text())
    exact = expected.pop("platform") == actual.pop("platform")
    if not exact:
        del expected["pruned_outputs"], actual["pruned_outputs"]
    _compare(expected, actual, exact=exact, rtol=RTOL if exact else rtol)
