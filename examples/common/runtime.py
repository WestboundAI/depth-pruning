"""Seeds and accelerator memory for the example scripts."""

from __future__ import annotations

import gc
import random

import numpy as np
import torch

RAND_SEED = 1234


def set_global_seeds(seed: int = RAND_SEED) -> None:
    """Seed Python, NumPy and PyTorch for repeatable example runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(name: str = "auto") -> str:
    """*name*, or for ``auto`` the first of cuda, mps and cpu that is there."""
    if name != "auto":
        return name
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def release_memory(device: str) -> None:
    """Collect garbage and empty the allocator cache of *device*'s accelerator."""
    gc.collect()
    kind = torch.device(device).type
    if kind == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif kind == "mps" and torch.backends.mps.is_available():
        torch.mps.empty_cache()
