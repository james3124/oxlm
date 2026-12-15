#!/usr/bin/env python3
"""Export an oxlm checkpoint to Hugging Face Llama format.

Maps a *modern-config* checkpoint (RMSNorm + RoPE + SwiGLU, MHA/GQA) onto
transformers' LlamaForCausalLM weights and save_pretrained()s it, so anyone
can load it with AutoModelForCausalLM.from_pretrained(out_dir).

Unsupported configs fail loudly instead of silently dropping weights:
MLA / SSA attention, MoE, MTP, learned positions, GELU MLP, LayerNorm.

  pip install -e .[export]        # transformers + safetensors
  python -m oxlm.train ... --norm-type rms --pos-type rope --mlp-type swiglu ...
  python3 scripts/export_hf.py --checkpoint checkpoints/pilot20m.pt --out exports/pilot20m-hf
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, ".")
import torch

from oxlm.model import GPT, GPTConfig
from oxlm.train import strip_state_prefixes


def build_hf_state_dict(model: GPT) -> dict:
    cfg = model.cfg
    if cfg.attn_type not in ("mha", "gqa"):
        raise ValueError(f"HF export does not support attn_type={cfg.attn_type!r} (use mha/gqa)")
    if cfg.pos_type != "rope":
        raise ValueError("HF export requires pos_type='rope' (Llama rotary embeddings)")
    if cfg.mlp_type != "swiglu":
        raise ValueError("HF export requires mlp_type='swiglu' (Llama silu MLP)")
    if cfg.norm_type != "rms":
        raise ValueError("HF export requires norm_type='rms' (Llama RMSNorm)")
    if cfg.moe_experts > 0:
        raise ValueError("HF export does not support MoE checkpoints")
    if cfg.mtp_depth > 0:
        raise ValueError("HF export does not support MTP checkpoints (aux weights would be dropped)")
    if cfg.cla_factor > 1:
        raise ValueError(
            "HF export does not support Cross-Layer Attention checkpoints "
            "(followers have no per-layer KV projection to map)")

    sd = strip_state_prefixes(model.state_dict())
    hd = cfg.n_embd // cfg.n_head
    out = {"model.embed_tokens.weight": sd["token_embedding.weight"]}
    for i in range(cfg.n_layer):
        p, hp = f"blocks.{i}.", f"model.layers.{i}."
        out[hp + "input_layernorm.weight"] = sd[p + "ln1.weight"]
        out[hp + "self_attn.q_proj.weight"] = sd[p + "attn.q_proj.weight"]
        kv = sd[p + "attn.kv_proj.weight"]
        out[hp + "self_attn.k_proj.weight"] = kv[: cfg.n_kv_heads * hd]
        out[hp + "self_attn.v_proj.weight"] = kv[cfg.n_kv_heads * hd:]
        out[hp + "self_attn.o_proj.weight"] = sd[p + "attn.proj.weight"]
        out[hp + "post_attention_layernorm.weight"] = sd[p + "ln2.weight"]
        out[hp + "mlp.gate_proj.weight"] = sd[p + "mlp.gate.weight"]
        out[hp + "mlp.up_proj.weight"] = sd[p + "mlp.up.weight"]
        out[hp + "mlp.down_proj.weight"] = sd[p + "mlp.down.weight"]
    out["model.norm.weight"] = sd["ln_f.weight"]
    return out


def export_checkpoint(ckpt_path: Path, out_dir: Path) -> Path:
    try:
        from transformers import LlamaConfig, LlamaForCausalLM
    except ImportError as e:
        raise SystemExit(
            "transformers is required for HF export: pip install -e .[export]") from e

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = GPTConfig(**ckpt["config"])
    model = GPT(cfg)
    missing, unexpected = model.load_state_dict(strip_state_prefixes(ckpt["model_state"]), strict=False)
    if missing or unexpected:
        raise SystemExit(f"checkpoint/model mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")

    hf_sd = build_hf_state_dict(model)
    intermediate = hf_sd["model.layers.0.mlp.gate_proj.weight"].shape[0]
    hf_cfg = LlamaConfig(
        vocab_size=cfg.vocab_size,
        hidden_size=cfg.n_embd,
        intermediate_size=intermediate,
        num_hidden_layers=cfg.n_layer,
        num_attention_heads=cfg.n_head,
        num_key_value_heads=cfg.n_kv_heads,
        hidden_act="silu",
        max_position_embeddings=cfg.block_size,
        rope_theta=cfg.rope_theta,
        tie_word_embeddings=True,
    )
    hf_model = LlamaForCausalLM(hf_cfg)
    missing, unexpected = hf_model.load_state_dict(hf_sd, strict=False)
    # lm_head is tied to embed_tokens; ignore its absence in the mapped dict.
    unexpected = [u for u in unexpected if u != "lm_head.weight"]
    if missing or unexpected:
        raise SystemExit(f"HF weight mapping incomplete: missing={missing[:5]} unexpected={unexpected[:5]}")
    hf_model.tie_weights()
    out_dir.mkdir(parents=True, exist_ok=True)
    hf_model.save_pretrained(out_dir, safe_serialization=True)
    # Keep our tokenizer alongside (custom BPE JSON; not an HF tokenizer file).
    (out_dir / "oxlm_tokenizer.json").write_text(
        json.dumps(ckpt["tokenizer"]), encoding="utf-8")
    (out_dir / "README.md").write_text(
        "# oxlm checkpoint (HF export)\n\n"
        "Llama-format weights exported from an oxlm checkpoint. Load with "
        "`AutoModelForCausalLM.from_pretrained(...)`. Tokenizer: `oxlm_tokenizer.json` "
        "(custom BPE, load via `oxlm.load_tokenizer`).\n", encoding="utf-8")
    return out_dir


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    out = export_checkpoint(Path(args.checkpoint), Path(args.out))
    print(f"exported -> {out}")


if __name__ == "__main__":
    main()
