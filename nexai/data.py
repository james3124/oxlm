"""Data loading + batching for the tiny Phase-1 corpus."""
from __future__ import annotations

import torch


def get_batch(data: torch.Tensor, block_size: int, batch_size: int,
              device: str, generator: torch.Generator | None = None):
    """Random (x, y) chunk pairs; y is x shifted by one token (the target)."""
    ix = torch.randint(0, len(data) - block_size - 1, (batch_size,), generator=generator)
    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])
    if device != "cpu":
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
    return x, y


def split_train_val(ids: torch.Tensor, val_frac: float = 0.1):
    n = int(len(ids) * (1 - val_frac))
    return ids[:n], ids[n:]
