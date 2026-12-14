#!/usr/bin/env python3
"""Generate model oracle fixtures FROM the frozen Python implementation.

For each config: build the Python GPT with a fixed seed, save a legacy
.pt checkpoint in train.py's format, convert it with
scripts/pt_to_safetensors.py (the bridge), and record the Python logits
for fixed input ids. The Rust test `oracle_logits` loads the same
safetensors weights and must allclose-match these logits — this pins
weight-layout/param-name parity between the two implementations.

Run: .venv/bin/python tests/oracle/gen_model_fixtures.py
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from oxlm.model import GPT, GPTConfig  # noqa: E402
from oxlm.tokenizer_char import CharTokenizer  # noqa: E402

OUT = ROOT / "tests" / "oracle"
IDS = [[1, 5, 9, 2, 7, 7, 3, 11, 4, 6, 8, 10, 12, 0, 2, 3]]


def make(name: str, cfg_kwargs: dict):
    torch.manual_seed(4242)
    cfg = GPTConfig(vocab_size=65, block_size=32, n_layer=2, n_head=4,
                    n_embd=32, dropout=0.0, **cfg_kwargs)
    model = GPT(cfg).eval()
    tok = CharTokenizer((ROOT / "data" / "sample.txt").read_text(encoding="utf-8"))
    ckpt = {
        "model_state": model.state_dict(),
        "optimizer_state": None,
        "scaler_state": None,
        "config": cfg.__dict__,
        "tokenizer": tok.to_dict(),
        "step": 7,
        "best_val": 1.25,
    }
    pt_path = OUT / f"{name}.pt"
    torch.save(ckpt, pt_path)
    subprocess.run([sys.executable, str(ROOT / "scripts/pt_to_safetensors.py"),
                    "--pt", str(pt_path), "--out", str(OUT / name)], check=True)
    pt_path.unlink()
    idx = torch.tensor(IDS, dtype=torch.long)
    with torch.no_grad():
        logits, _ = model(idx)
    (OUT / f"{name}_logits.json").write_text(json.dumps(
        {"ids": IDS, "logits": logits.tolist()}), encoding="utf-8")
    print(f"{name}: wrote {name}.safetensors/.json + logits")


def main():
    make("model_legacy", {})
    make("model_modern_gqa", {
        "attn_type": "gqa", "n_kv_heads": 2, "norm_type": "rms",
        "pos_type": "rope", "rope_theta": 10000.0, "mlp_type": "swiglu",
        "qk_norm": True,
    })
    make("model_moe", {
        "mlp_type": "swiglu", "norm_type": "rms", "pos_type": "rope",
        "moe_experts": 4, "moe_topk": 2, "moe_shared_experts": 1,
    })
    make("model_mla", {
        "attn_type": "mla", "kv_latent_dim": 8, "q_latent_dim": 64,
        "norm_type": "rms", "pos_type": "rope", "mlp_type": "swiglu",
    })


if __name__ == "__main__":
    main()
