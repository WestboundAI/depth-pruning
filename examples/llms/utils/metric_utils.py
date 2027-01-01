"""Perplexity / mean-NLL metrics for example scripts.

PPL = exp(mean NLL) on calibration batches; padded positions use ``ignore_index=-100``.
"""

from __future__ import annotations

import inspect
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.utils.data import DataLoader


def nll_to_perplexity(mean_nll: float) -> float:
    """Convert mean token negative log-likelihood in nats to perplexity."""
    return math.exp(mean_nll)


@dataclass(frozen=True)
class PerplexityMetrics:
    """Mean token loss, perplexity and number of scored target tokens."""
    mean_nll: float
    perplexity: float
    num_tokens: int


def _as_logits(out) -> torch.Tensor:
    return out if torch.is_tensor(out) else out.logits


def _forward_logits_left_padded(
    module: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """Run each unpadded suffix and restore its logits at the original positions.

    A padded position cannot predict the first real token. Use the same
    suffixes for the original model and its FX trace so the token losses
    are comparable.
    """
    sig = inspect.signature(module.forward)
    param_names = set(sig.parameters.keys())
    batch_size, seq_len = input_ids.shape
    rows: list[torch.Tensor] = []
    vocab = 0
    device = input_ids.device
    for b in range(batch_size):
        n_valid = int(attention_mask[b].sum().item())
        if n_valid <= 0:
            if vocab == 0:
                probe = input_ids[b : b + 1, :1]
                if "input_ids" in param_names:
                    vocab = _as_logits(module(input_ids=probe)).shape[-1]
                else:
                    vocab = _as_logits(module(probe)).shape[-1]
            rows.append(torch.zeros(1, seq_len, vocab, device=device))
            continue

        row_in = input_ids[b : b + 1, seq_len - n_valid :]
        row_mask = torch.ones_like(row_in)
        if "input_ids" in param_names and "attention_mask" in param_names:
            row_logits = _as_logits(
                module(input_ids=row_in, attention_mask=row_mask),
            )
        elif "input_ids" in param_names:
            row_logits = _as_logits(module(input_ids=row_in))
        else:
            row_logits = _as_logits(module(row_in))

        vocab = row_logits.shape[-1]
        full = torch.zeros(
            1, seq_len, vocab, device=row_logits.device, dtype=row_logits.dtype,
        )
        full[:, seq_len - n_valid :, :] = row_logits
        rows.append(full)
    return torch.cat(rows, dim=0)


def forward_logits(
    module: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None,
    *,
    left_padded: bool = True,
) -> torch.Tensor:
    """Run *module* and return ``(B, S, V)`` logits (HF or FX graph).

    When *left_padded* is False, the full padded tensor is forwarded in one
    call so FX trace shapes stay fixed (required for activation-Taylor calib).
    """
    if left_padded and attention_mask is not None:
        return _forward_logits_left_padded(module, input_ids, attention_mask)

    sig = inspect.signature(module.forward)
    param_names = set(sig.parameters.keys())
    if "input_ids" in param_names:
        if attention_mask is not None and "attention_mask" in param_names:
            return _as_logits(
                module(input_ids=input_ids, attention_mask=attention_mask),
            )
        return _as_logits(module(input_ids=input_ids))
    return _as_logits(module(input_ids))


def next_token_targets(
    labels: torch.Tensor,
    attention_mask: torch.Tensor | None,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Labels aligned with the logits that predict them (``logits[:, :-1]``).

    A target whose preceding position is padding is ignored: under left
    padding its logits come from a pad column, not from real context.
    """
    targets = labels[:, 1:].clone()
    if attention_mask is not None:
        targets[attention_mask[:, :-1] == 0] = ignore_index
    return targets


def shift_logits_float(logits: torch.Tensor) -> torch.Tensor:
    """Logits that predict the next token, as contiguous float32.

    Half-precision logits are upcast before the loss, as Hugging Face's own
    loss does: a bfloat16 loss is rounded to 8 significant bits, about 0.4%.
    """
    return logits[:, :-1, :].float().contiguous()


def causal_lm_batch_loss(
    module: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    labels: torch.Tensor,
    *,
    ignore_index: int = -100,
    left_padded: bool = True,
) -> torch.Tensor:
    """Scalar float32 causal-LM loss (mean over tokens), HF or FX ``GraphModule``."""
    logits = forward_logits(
        module, input_ids, attention_mask, left_padded=left_padded,
    )
    shift_logits = shift_logits_float(logits)
    shift_labels = next_token_targets(labels, attention_mask, ignore_index)
    return F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        ignore_index=ignore_index,
    )


def mean_nll(model: nn.Module, batches: list[dict[str, torch.Tensor]]) -> float:
    """Mean of one causal-LM loss per packed sequence.

    Each sequence is already a full unpadded row, so this average matches a
    token mean when every sequence has the same length. A non-finite result
    is rejected.
    """
    model.eval()
    total = 0.0
    with torch.inference_mode():
        for batch in batches:
            loss = causal_lm_batch_loss(
                model, batch["input_ids"], batch["attention_mask"], batch["labels"],
                left_padded=False,
            )
            total += float(loss.item())
    value = total / len(batches)
    if not math.isfinite(value):
        raise RuntimeError("Evaluation produced nonfinite NLL")
    return value


def nll_sum_from_logits(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    *,
    ignore_index: int = -100,
) -> tuple[float, int]:
    """Return the summed next-token loss and the number of valid target tokens."""
    labels = input_ids.masked_fill(attention_mask == 0, ignore_index)
    shift_logits = shift_logits_float(logits)
    shift_labels = next_token_targets(labels, attention_mask, ignore_index)
    loss_sum = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        ignore_index=ignore_index,
        reduction="sum",
    )
    valid = int((shift_labels.view(-1) != ignore_index).sum().item())
    return float(loss_sum.item()), valid


def evaluate_mean_nll_dataloader(
    module: nn.Module,
    dataloader: DataLoader,
) -> PerplexityMetrics:
    """Mean NLL over all batches of a left-padded ``input_ids``/``attention_mask`` loader."""
    module.eval()
    total_loss = 0.0
    total_valid = 0
    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"]
            attention_mask = batch["attention_mask"]
            logits = forward_logits(module, input_ids, attention_mask)
            batch_sum, batch_n = nll_sum_from_logits(logits, input_ids, attention_mask)
            total_loss += batch_sum
            total_valid += batch_n
    mean_nll = total_loss / max(total_valid, 1)
    return PerplexityMetrics(
        mean_nll=mean_nll,
        perplexity=nll_to_perplexity(mean_nll),
        num_tokens=total_valid,
    )
