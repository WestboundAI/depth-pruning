"""Tests for example calibration helpers (no HF dataset download)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

# Import from examples/ on path via conftest / pythonpath
import sys
from pathlib import Path

_EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
if str(_EXAMPLES) not in sys.path:
    sys.path.insert(0, str(_EXAMPLES))

from common.runtime import set_global_seeds  # noqa: E402
from llms.utils.dataset_utils import example_inputs_from_batch  # noqa: E402
from llms.utils.metric_utils import causal_lm_batch_loss, evaluate_mean_nll_dataloader  # noqa: E402


class _TinyLM(nn.Module):
    def __init__(self, vocab: int = 64, dim: int = 16) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, dim)
        self.head = nn.Linear(dim, vocab)

    def forward(self, input_ids, attention_mask=None, labels=None):
        logits = self.head(self.embed(input_ids))
        out = SimpleNamespace(logits=logits)
        if labels is not None:
            out.loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                labels.view(-1),
                ignore_index=-100,
            )
        return out


def _fake_calib_loader(vocab: int = 64, n: int = 8, seq: int = 12, batch: int = 2):
    ids = torch.randint(1, vocab, (n, seq))
    am = torch.ones(n, seq, dtype=torch.long)
    labels = ids.clone()
    labels[am == 0] = -100
    ds = TensorDataset(ids, am, labels)

    def _collate(batch):
        a, b, c = zip(*batch)
        return {
            "input_ids": torch.stack(a),
            "attention_mask": torch.stack(b),
            "labels": torch.stack(c),
        }

    return DataLoader(ds, batch_size=batch, shuffle=False, collate_fn=_collate)


def test_set_global_seeds_reproducible() -> None:
    set_global_seeds(0)
    a = torch.randint(0, 100, (3,))
    set_global_seeds(0)
    b = torch.randint(0, 100, (3,))
    assert torch.equal(a, b)


def test_example_inputs_from_batch_min_batch_two() -> None:
    batch = {"input_ids": torch.ones(4, 8, dtype=torch.long)}
    ex = example_inputs_from_batch(batch, example_batch=2)
    assert ex.shape[0] == 2


def test_evaluate_mean_nll_dataloader() -> None:
    dl = _fake_calib_loader()
    model = _TinyLM()
    metrics = evaluate_mean_nll_dataloader(model, dl)
    assert metrics.num_tokens > 0
    assert metrics.perplexity >= 1.0


def test_left_padding_leaves_nll_unchanged() -> None:
    """A row's first real token has no context, so it is never a target."""
    torch.manual_seed(0)
    model = _TinyLM().eval()
    ids = torch.randint(1, 64, (2, 8))
    mask = torch.tensor([[0, 0, 0, 1, 1, 1, 1, 1], [0, 1, 1, 1, 1, 1, 1, 1]])
    padded = ids * mask
    rows = [{"input_ids": ids[:1, 3:], "attention_mask": torch.ones(1, 5, dtype=torch.long)},
            {"input_ids": ids[1:, 1:], "attention_mask": torch.ones(1, 7, dtype=torch.long)}]

    plain = evaluate_mean_nll_dataloader(model, rows)
    left = evaluate_mean_nll_dataloader(model, [{"input_ids": padded, "attention_mask": mask}])
    assert left.num_tokens == plain.num_tokens == 4 + 6
    assert left.mean_nll == pytest.approx(plain.mean_nll, rel=1e-6)

    with torch.no_grad():
        loss = causal_lm_batch_loss(model, padded, mask, padded.masked_fill(mask == 0, -100))
    assert float(loss) == pytest.approx(plain.mean_nll, rel=1e-6)


def test_bfloat16_logits_give_a_float32_nll() -> None:
    torch.manual_seed(0)
    model = _TinyLM(vocab=4096).to(torch.bfloat16).eval()
    ids = torch.randint(0, 4096, (2, 64))
    mask = torch.ones_like(ids)
    with torch.no_grad():
        logits = model(ids).logits[:, :-1].float()
        expected = F.cross_entropy(logits.reshape(-1, 4096), ids[:, 1:].reshape(-1))
        loss = causal_lm_batch_loss(model, ids, mask, ids, left_padded=False)
    assert loss.dtype == torch.float32
    assert float(loss) == pytest.approx(float(expected), rel=1e-6)
    metrics = evaluate_mean_nll_dataloader(model, [{"input_ids": ids, "attention_mask": mask}])
    assert metrics.mean_nll == pytest.approx(float(expected), rel=1e-6)


def test_gradient_accumulation_over_calib_batches() -> None:
    model = _TinyLM()
    dl = _fake_calib_loader(n=4, batch=2)
    model.train()
    for p in model.parameters():
        p.requires_grad_(True)
    model.zero_grad(set_to_none=True)
    n_batches = 0
    for batch in dl:
        model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=batch["labels"],
        ).loss.backward()
        n_batches += 1
    assert n_batches == 2
    assert model.head.weight.grad is not None
    assert model.head.weight.grad.abs().sum().item() > 0
