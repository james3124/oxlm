"""Small shared helpers."""
from __future__ import annotations

import math

import torch

from .data import get_batch


def get_device(preference: str = "auto") -> str:
    if preference != "auto":
        return preference
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def get_lr(it: int, max_lr: float, min_lr: float, warmup: int, decay_steps: int) -> float:
    """Linear warmup, then cosine decay to min_lr."""
    if it < warmup:
        return max_lr * (it + 1) / max(warmup, 1)
    if it > decay_steps:
        return min_lr
    t = (it - warmup) / max(decay_steps - warmup, 1)
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * t))


@torch.no_grad()
def estimate_loss(model, train_data, val_data, block_size, batch_size, iters, device,
                  generator=None):
    model.eval()
    out = {}
    for name, data in [("train", train_data), ("val", val_data)]:
        losses = torch.zeros(iters)
        for k in range(iters):
            x, y = get_batch(data, block_size, batch_size, device, generator=generator)
            _, loss = model(x, y)
            losses[k] = loss.item()
        out[name] = losses.mean().item()
    return out
