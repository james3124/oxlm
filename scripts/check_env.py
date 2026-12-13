#!/usr/bin/env python3
"""Verify the Phase-0 setup: Python, PyTorch, device, and a tiny forward pass.

Exit code 0 = all good. Run this before anything else.
"""
import sys

import torch


def main():
    ok = True
    print(f"python : {sys.version.split()[0]}")
    print(f"torch  : {torch.__version__}")

    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        mem = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"device : cuda — {name} ({mem:.1f} GB)")
        device = "cuda"
    elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        print("device : mps (Apple Silicon)")
        device = "mps"
    else:
        print("device : cpu (fine for Phase 1 tiny runs; get a GPU for Phase 4+)")
        device = "cpu"

    # Real forward+backward smoke test on the detected device.
    sys.path.insert(0, ".")
    from nexai.model import GPT, GPTConfig

    cfg = GPTConfig(vocab_size=65, block_size=32, n_layer=2, n_head=2, n_embd=64, dropout=0.0)
    model = GPT(cfg).to(device)
    x = torch.randint(0, 65, (2, 32), device=device)
    logits, loss = model(x, x)
    loss.backward()
    n = sum(p.numel() for p in model.parameters())
    assert logits.shape == (2, 32, 65), logits.shape
    assert torch.isfinite(loss), "loss is not finite"
    print(f"model  : {n:,} params | forward/backward OK | loss={loss.item():.3f}")
    print("\nALL CHECKS PASSED — you can run:  python -m nexai.train --steps 200")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
