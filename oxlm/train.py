"""Train the tiny GPT. CPU works; CUDA/MPS are picked up automatically.

Examples:
  # Smoke test: ~2 minutes on CPU, proves the whole loop
  python -m oxlm.train --data data/sample.txt --steps 200 --out checkpoints/tiny.pt

  # Real tiny-Shakespeare run (scripts/download_tinyshakespeare.py first)
  python -m oxlm.train --data data/tinyshakespeare.txt --steps 5000 \
      --out checkpoints/shakespeare.pt

  # Override anything from configs/tiny.json on the flag line, e.g. --n-layer 6
  # Phase 2: train with our BPE tokenizer instead of char-level
  python -m oxlm.train --data data/tinyshakespeare.txt --tokenizer bpe \
      --tokenizer-path tokenizer/shakespeare_bpe.json --steps 5000
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import torch

from .data import get_batch, split_train_val
from .model import GPT, GPTConfig
from .tokenizers import load_train_tokenizer
from .utils import get_device, get_lr, estimate_loss


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="data/sample.txt")
    p.add_argument("--config", default="configs/tiny.json")
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--out", default="checkpoints/tiny.pt")
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    p.add_argument("--tokenizer", default="char", choices=["char", "bpe", "bpe3"],
                   help="bpe/bpe3 auto-detect v2 vs v3 from the tokenizer file")
    p.add_argument("--tokenizer-path", default=None,
                   help="e.g. tokenizer/bpe.json (required for --tokenizer bpe)")
    p.add_argument("--data-bin", default=None,
                   help="packed corpus meta.json from scripts/pack_corpus.py "
                        "(overrides --data; still needs --tokenizer bpe --tokenizer-path)")
    p.add_argument("--threads", type=int, default=0,
                   help="torch CPU threads (0 = auto). Use 1-2 on hot/throttled devices.")
    p.add_argument("--amp-dtype", default="bf16", choices=["bf16", "fp16"],
                   help="CUDA autocast dtype: bf16 (Ampere+), fp16 (e.g. Kaggle T4)")
    p.add_argument("--save-every", type=int, default=0,
                   help="checkpoint to --out every N steps (0 = only at end). "
                        "A killed run then loses at most N steps of work.")
    # Optional overrides
    for name, typ in [("block-size", int), ("n-layer", int), ("n-head", int),
                      ("n-embd", int), ("batch-size", int), ("warmup-steps", int)]:
        p.add_argument(f"--{name}", type=typ, default=None)
    p.add_argument("--learning-rate", type=float, default=None)
    # DeepSeek-style architecture options (defaults from configs/tiny.json)
    p.add_argument("--attn-type", default=None, choices=["mha", "gqa", "mla", "ssa"])
    p.add_argument("--ssa-block-size", type=int, default=None)
    p.add_argument("--ssa-topk-blocks", type=int, default=None)
    p.add_argument("--ssa-local-window", type=int, default=None)
    p.add_argument("--ssa-sinks", type=int, default=None)
    p.add_argument("--n-kv-heads", type=int, default=None)
    p.add_argument("--kv-latent-dim", type=int, default=None)
    p.add_argument("--q-latent-dim", type=int, default=None)
    p.add_argument("--mtp-depth", type=int, default=None)
    p.add_argument("--mtp-weight", type=float, default=None)
    p.add_argument("--moe-experts", type=int, default=None)
    p.add_argument("--moe-topk", type=int, default=None)
    p.add_argument("--moe-shared-experts", type=int, default=None)
    p.add_argument("--moe-expert-dim", type=int, default=None)
    p.add_argument("--norm-type", default=None, choices=["layer", "rms"])
    p.add_argument("--pos-type", default=None, choices=["learned", "rope"])
    p.add_argument("--mlp-type", default=None, choices=["gelu", "swiglu"])
    p.add_argument("--mlp-hidden-dim", type=int, default=None)
    return p.parse_args()


def load_packed(meta_path: Path):
    """Load packed token shards (pack_corpus.py output) as a LongTensor."""
    from array import array

    meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
    code = "H" if meta["dtype"] == "uint16" else "I"
    arr = array(code)
    for f in meta["files"]:
        arr.frombytes((Path(meta_path).parent / f).read_bytes())
    dtype = torch.uint16 if code == "H" else torch.uint32
    data = torch.frombuffer(arr.tobytes(), dtype=dtype).long()
    assert len(data) == meta["tokens"], f"{len(data)} != meta tokens {meta['tokens']}"
    return data, meta


def main():
    args = parse_args()
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    device = get_device(args.device)
    cfgd = json.loads(Path(args.config).read_text()) if Path(args.config).exists() else {}

    def pick(flag, key, default):
        v = getattr(flag, key.replace("-", "_")) if flag else None
        return v if v is not None else cfgd.get(key.replace("-", "_"), default)

    if args.data_bin:
        if args.tokenizer == "char":
            raise SystemExit("--data-bin requires --tokenizer bpe --tokenizer-path <tokenizer.json>")
        tok = load_train_tokenizer(args.tokenizer, "", args.tokenizer_path)
        data, meta = load_packed(Path(args.data_bin))
        if tok.vocab_size != meta["vocab_size"]:
            raise SystemExit(
                f"packed corpus vocab {meta['vocab_size']} != tokenizer vocab {tok.vocab_size} "
                "(wrong tokenizer for this pack)")
        train_data, val_data = split_train_val(data)
        print(f"packed: {meta['tokens']:,} tok from {len(meta['files'])} shards "
              f"({meta['docs']:,} docs) | vocab: {tok.vocab_size} | "
              f"train: {len(train_data):,} tok | val: {len(val_data):,} tok | device: {device}")
    else:
        text = Path(args.data).read_text(encoding="utf-8")
        tok = load_train_tokenizer(args.tokenizer, text, args.tokenizer_path)
        data = torch.tensor(tok.encode(text), dtype=torch.long)
        train_data, val_data = split_train_val(data)
        print(f"data: {len(text):,} chars | vocab: {tok.vocab_size} | "
              f"train: {len(train_data):,} tok | val: {len(val_data):,} tok | device: {device}")

    def arch(key, val, default):
        return val if val is not None else cfgd.get(key, default)

    cfg = GPTConfig(
        vocab_size=tok.vocab_size,
        block_size=pick(args, "block-size", 128),
        n_layer=pick(args, "n-layer", 4),
        n_head=pick(args, "n-head", 4),
        n_embd=pick(args, "n-embd", 128),
        dropout=cfgd.get("dropout", 0.1),
        attn_type=arch("attn_type", args.attn_type, "mha"),
        n_kv_heads=arch("n_kv_heads", args.n_kv_heads, None),
        kv_latent_dim=arch("kv_latent_dim", args.kv_latent_dim, None),
        q_latent_dim=arch("q_latent_dim", args.q_latent_dim, None),
        mtp_depth=arch("mtp_depth", args.mtp_depth, 0),
        mtp_weight=arch("mtp_weight", args.mtp_weight, 0.3),
        moe_experts=arch("moe_experts", args.moe_experts, 0),
        moe_topk=arch("moe_topk", args.moe_topk, 2),
        moe_shared_experts=arch("moe_shared_experts", args.moe_shared_experts, 1),
        moe_expert_dim=arch("moe_expert_dim", args.moe_expert_dim, None),
        moe_balance_gamma=cfgd.get("moe_balance_gamma", 0.01),
        ssa_block_size=arch("ssa_block_size", args.ssa_block_size, 16),
        ssa_topk_blocks=arch("ssa_topk_blocks", args.ssa_topk_blocks, 2),
        ssa_local_window=arch("ssa_local_window", args.ssa_local_window, 32),
        ssa_sinks=arch("ssa_sinks", args.ssa_sinks, 4),
        norm_type=arch("norm_type", args.norm_type, "layer"),
        pos_type=arch("pos_type", args.pos_type, "learned"),
        mlp_type=arch("mlp_type", args.mlp_type, "gelu"),
        mlp_hidden_dim=arch("mlp_hidden_dim", args.mlp_hidden_dim, None),
    )
    model = GPT(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model: {n_params/1e6:.2f}M params | layers={cfg.n_layer} "
          f"heads={cfg.n_head} embd={cfg.n_embd} block={cfg.block_size}")
    print(f"arch : attn={cfg.attn_type} kv_heads={cfg.n_kv_heads} "
          f"kv_latent={cfg.kv_latent_dim} mtp_depth={cfg.mtp_depth} (w={cfg.mtp_weight}) "
          f"moe_experts={cfg.moe_experts} topk={cfg.moe_topk} shared={cfg.moe_shared_experts}")

    batch_size = pick(args, "batch-size", 32)
    lr = args.learning_rate or cfgd.get("learning_rate", 3e-3)
    min_lr = lr * cfgd.get("min_lr_ratio", 0.1)
    warmup = pick(args, "warmup-steps", 20)
    decay = cfgd.get("weight_decay", 0.1)
    clip = cfgd.get("grad_clip", 1.0)
    eval_every = cfgd.get("eval_every", 100)
    eval_iters = cfgd.get("eval_iters", 20)
    print(f"training: steps={args.steps} batch={batch_size} lr={lr} warmup={warmup}")

    # AdamW only on 2D weights (decay); no decay on biases/norms/embeddings-lite.
    decay_params = [p for n, p in model.named_parameters() if p.dim() >= 2]
    nodecay_params = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW(
        [{"params": decay_params, "weight_decay": decay},
         {"params": nodecay_params, "weight_decay": 0.0}],
        lr=lr, betas=(0.9, 0.95),
    )

    # fp16 autocast NEEDS a GradScaler (bf16 does not): without scaling, fp16
    # grads underflow then overflow -> the pilot run diverged (loss 9.7 -> 93).
    amp_dtype = torch.bfloat16 if args.amp_dtype == "bf16" else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda" and args.amp_dtype == "fp16"))
    best_val = [float("inf")]

    def save_ckpt(path, step):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model_state": model.state_dict(),
            "config": cfg.__dict__,
            "tokenizer": tok.to_dict(),
            "step": step,
        }, path)
        print(f"saved -> {path} (step {step})", flush=True)

    model.train()
    t0 = time.time()
    for step in range(args.steps + 1):
        cur_lr = get_lr(step, lr, min_lr, warmup, args.steps)
        for g in opt.param_groups:
            g["lr"] = cur_lr
        if step % eval_every == 0 or step == args.steps:
            losses = estimate_loss(model, train_data, val_data, cfg.block_size,
                                   batch_size, eval_iters, device)
            elapsed = time.time() - t0
            print(f"step {step:5d} | train {losses['train']:.4f} | val {losses['val']:.4f} "
                  f"| lr {cur_lr:.2e} | {elapsed:.1f}s")
            model.train()
            if losses["val"] < best_val[0]:  # best-val checkpoint survives later divergence
                best_val[0] = losses["val"]
                out_p = Path(args.out)
                save_ckpt(str(out_p.parent / f"{out_p.stem}_best{out_p.suffix}"), step)
        if args.save_every and 0 < step < args.steps and step % args.save_every == 0:
            save_ckpt(args.out, step)
            model.train()
        if step == args.steps:
            break
        x, y = get_batch(train_data, cfg.block_size, batch_size, device)
        with torch.autocast(device_type="cuda", dtype=amp_dtype) if device == "cuda" \
                else torch.autocast(device_type="cpu", enabled=False):
            _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        if clip:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        scaler.step(opt)
        scaler.update()

    save_ckpt(args.out, args.steps)

    ctx = torch.zeros((1, 1), dtype=torch.long, device=device)
    out = model.generate(ctx, max_new_tokens=300, temperature=0.8, top_k=40)
    print("\n--- sample generation ---\n" + tok.decode(out[0].tolist()) + "\n--- end ---")


if __name__ == "__main__":
    main()
