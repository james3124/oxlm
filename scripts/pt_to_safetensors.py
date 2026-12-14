#!/usr/bin/env python3
"""Bridge: convert a legacy PyTorch oxlm checkpoint (.pt) to the Rust
checkpoint format (safetensors weights + JSON sidecar).

This is the ONLY Python file added by the Rust rebuild. All existing
Python code is frozen and untouched; this script exists so checkpoints
trained by `python -m oxlm.train` can be loaded by the Rust binary
(`oxlm generate --checkpoint <prefix>`, SFT/GRPO/distill init, ...).

Layout written:
  <out>.safetensors   model weights (same key names as torch state_dict,
                      DDP/compile prefixes stripped; the tied lm_head.weight
                      duplicate is dropped — Rust re-ties it on load)
  <out>.json          {"config": {...}, "tokenizer": {...}, "step": int,
                       "best_val": float|null, "optimizer_state": null,
                       "source": "pt_to_safetensors.py"}

Optimizer/scaler state is NOT converted (torch optimizer state is keyed by
old param objects); resume-training from a legacy .pt therefore restarts
the optimizer fresh in Rust, exactly like a fresh SFT/GRPO init. Weights,
config and tokenizer convert exactly.

  python3 scripts/pt_to_safetensors.py --pt checkpoints/tiny.pt --out checkpoints/tiny_rs
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def strip_state_prefixes(state_dict: dict) -> dict:
    out = {}
    for k, v in state_dict.items():
        while k.startswith("_orig_mod.") or k.startswith("module."):
            k = k.split(".", 1)[1]
        out[k] = v
    return out


def convert(pt_path: Path, out_prefix: Path) -> Path:
    import torch
    from safetensors.torch import save_file

    ckpt = torch.load(pt_path, map_location="cpu", weights_only=False)
    sd = strip_state_prefixes(ckpt["model_state"])

    tensors = {}
    tied_dropped = []
    for k, v in sd.items():
        t = v.detach().cpu().contiguous()
        # safetensors refuses shared storages: the tied lm_head.weight is
        # the same tensor as token_embedding.weight in our GPT. Rust
        # rebuilds the tie on load, so drop the duplicate here.
        if k == "lm_head.weight" and "token_embedding.weight" in sd:
            other = sd["token_embedding.weight"]
            if t.data_ptr() == other.detach().cpu().data_ptr() and t.shape == other.shape:
                tied_dropped.append(k)
                continue
        tensors[k] = t

    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out_prefix) + ".safetensors", metadata={"format": "pt"})

    sidecar = {
        "config": ckpt.get("config"),
        "tokenizer": ckpt.get("tokenizer"),
        "step": ckpt.get("step", 0),
        "best_val": ckpt.get("best_val"),
        "optimizer_state": None,
        "source": "pt_to_safetensors.py",
        "tied_weights_dropped": tied_dropped,
    }
    Path(str(out_prefix) + ".json").write_text(
        json.dumps(sidecar, indent=2), encoding="utf-8")
    return out_prefix


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pt", required=True, help="legacy .pt checkpoint")
    p.add_argument("--out", required=True,
                   help="output prefix (writes <out>.safetensors + <out>.json)")
    args = p.parse_args()
    convert(Path(args.pt), Path(args.out))
    print(f"converted -> {args.out}.safetensors + {args.out}.json")


if __name__ == "__main__":
    main()
