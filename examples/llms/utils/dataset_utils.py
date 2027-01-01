"""Packed C4 sequences for the language model example."""

from __future__ import annotations

import hashlib
import json
import urllib.request
from collections.abc import Iterator
from pathlib import Path

import torch

_C4_URL = (
    "https://raw.githubusercontent.com/CASE-Lab-UMD/LLM-Drop/"
    "19d482a00a384e472e46fd263482c2b4dbe237eb/src/llmtuner/data/c4_val.json"
)
_C4_SHA256 = "26fea9664ab1661bc9832db5c3340ba8f095e1c824f82ff33ba210dc5962a791"
_C4_CACHE = Path.home() / ".cache" / "depth_pruning" / "llm_drop_c4_val.json"


def example_inputs_from_batch(
    batch: dict[str, torch.Tensor],
    example_batch: int,
) -> torch.Tensor:
    """Take contiguous token rows for tracing, using at least two rows when available."""
    n = min(max(2, example_batch), int(batch["input_ids"].shape[0]))
    return batch["input_ids"][:n].contiguous()


def documents() -> Iterator[str]:
    """Yield the documents of LLM-Drop's C4 sample, downloaded on first use (about 24 MB) and verified."""
    if not _C4_CACHE.is_file():
        _C4_CACHE.parent.mkdir(parents=True, exist_ok=True)
        partial = _C4_CACHE.with_suffix(".part")
        print(f"Downloading {_C4_URL}", flush=True)
        urllib.request.urlretrieve(_C4_URL, partial)
        partial.replace(_C4_CACHE)
    data = _C4_CACHE.read_bytes()
    if hashlib.sha256(data).hexdigest() != _C4_SHA256:
        raise RuntimeError(f"{_C4_CACHE} is not LLM-Drop's c4_val.json; delete it to download again.")
    for row in json.loads(data):
        yield row["text"]


def pack_sequences(tokenizer, n_sequences: int, seq_len: int) -> list[torch.Tensor]:
    """Concatenate document tokens in source order and cut ``seq_len`` sequences."""
    pieces: list[int] = []
    needed = n_sequences * seq_len
    for text in documents():
        pieces.extend(tokenizer(text, add_special_tokens=False)["input_ids"])
        if len(pieces) >= needed:
            break
    if len(pieces) < needed:
        raise RuntimeError(f"The C4 sample has {len(pieces)} tokens, and {needed} are needed.")
    return [
        torch.tensor(pieces[start : start + seq_len], dtype=torch.long).unsqueeze(0)
        for start in range(0, needed, seq_len)
    ]


def as_batches(sequences: list[torch.Tensor], device: str) -> list[dict[str, torch.Tensor]]:
    """Move packed sequences to the device and attach full attention masks and labels."""
    batches = []
    for cpu_ids in sequences:
        ids = cpu_ids.to(device)
        batches.append({"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": ids})
    return batches


__all__ = [
    "as_batches",
    "documents",
    "example_inputs_from_batch",
    "pack_sequences",
]
