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
import builtins
import json
import math
import os
import time
from pathlib import Path

import torch

from .data import get_batch, split_train_val
from .model import GPT, Block, GPTConfig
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
    p.add_argument("--distributed", default="none", choices=["auto", "none", "ddp", "fsdp"],
                   help="multi-GPU/process training via torchrun. auto = on if WORLD_SIZE>1.")
    p.add_argument("--compile", action="store_true", help="wrap model with torch.compile")
    p.add_argument("--grad-checkpoint", action="store_true",
                   help="activation checkpointing per block (trades compute for memory)")
    p.add_argument("--max-disk-mb", type=float, default=0,
                   help="storage guard: skip checkpoint saves when the output dir "
                        "already uses more than this many MB (0 = off). Periodic and "
                        "best saves overwrite fixed paths, so normal use stays ~2 files.")
    p.add_argument("--resume", default=None,
                   help="checkpoint to resume from (weights+optimizer+scaler+step)")
    # Optional overrides
    for name, typ in [("block-size", int), ("n-layer", int), ("n-head", int),
                      ("n-embd", int), ("batch-size", int), ("warmup-steps", int)]:
        p.add_argument(f"--{name}", type=typ, default=None)
    p.add_argument("--learning-rate", type=float, default=None)
    # DeepSeek-style architecture options (defaults from configs/tiny.json)
    p.add_argument("--attn-type", default=None,
                   choices=["mha", "gqa", "mla", "ssa", "dsa", "hybrid", "hybrid_dsa"])
    p.add_argument("--ssa-block-size", type=int, default=None)
    p.add_argument("--ssa-topk-blocks", type=int, default=None)
    p.add_argument("--ssa-local-window", type=int, default=None)
    p.add_argument("--ssa-sinks", type=int, default=None)
    p.add_argument("--n-kv-heads", type=int, default=None)
    p.add_argument("--kv-latent-dim", type=int, default=None)
    p.add_argument("--q-latent-dim", type=int, default=None)
    p.add_argument("--mtp-depth", type=int, default=None)
    p.add_argument("--mtp-weight", type=float, default=None)
    p.add_argument("--jepa-weight", type=float, default=None,
                   help="JEPA latent aux-loss weight (0/absent = off)")
    p.add_argument("--jepa-horizon", type=int, default=None,
                   help="JEPA: predict target-encoder hidden at t+horizon")
    p.add_argument("--jepa-momentum", type=float, default=None,
                   help="JEPA EMA decay for target encoder (default 0.996)")
    p.add_argument("--jepa-loss", default=None, choices=["smooth_l1", "cosine", "mse", "stp"],
                   help="JEPA latent-space loss (default smooth_l1)")
    p.add_argument("--sigreg-kv-weight", type=float, default=None,
                   help="SIGReg-on-KV aux-loss weight (arXiv:2607.17019; 0/absent = off)")
    p.add_argument("--sigreg-kv-projections", type=int, default=None,
                   help="SIGReg sketch projections per step (default 128)")
    p.add_argument("--mtla-stride", type=int, default=None,
                   help="MTLA temporal KV compression stride (arXiv:2505.13544; "
                        "MLA-only, 1 = off)")
    p.add_argument("--cla-factor", type=int, default=None,
                   help="Cross-Layer Attention group size (arXiv:2405.12981; "
                        "MHA/GQA-only, 1 = off)")
    p.add_argument("--moe-experts", type=int, default=None)
    p.add_argument("--moe-topk", type=int, default=None)
    p.add_argument("--moe-shared-experts", type=int, default=None)
    p.add_argument("--moe-expert-dim", type=int, default=None)
    p.add_argument("--norm-type", default=None, choices=["layer", "rms"])
    p.add_argument("--pos-type", default=None, choices=["learned", "rope"])
    p.add_argument("--mlp-type", default=None, choices=["gelu", "swiglu", "situ"])
    p.add_argument("--attn-residuals", action="store_true", default=None,
                   help="Kimi K3 Attention Residuals (learned depth mixing)")
    p.add_argument("--moe-latent-dim", type=int, default=None,
                   help="Stable LatentMoE latent width (requires --moe-experts)")
    p.add_argument("--moe-balance-mode", default=None, choices=["bias", "quantile"])
    p.add_argument("--mlp-hidden-dim", type=int, default=None)
    p.add_argument("--ngram-vocab-size", type=int, default=None,
                   help="Qwen4-style hashed bigram/trigram embedding entries (0 = off)")
    p.add_argument("--dsa-index-heads", type=int, default=None)
    p.add_argument("--dsa-index-dim", type=int, default=None)
    p.add_argument("--dsa-topk-tokens", type=int, default=None)
    p.add_argument("--qk-norm", action="store_true", default=None,
                   help="RMSNorm on Q/K per head before RoPE")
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


def distributed_info(env=None) -> dict:
    """Parse torchrun env (WORLD_SIZE/RANK/LOCAL_RANK) into a plain dict."""
    env = os.environ if env is None else env
    rank = int(env.get("RANK", "0"))
    return {
        "world_size": int(env.get("WORLD_SIZE", "1")),
        "rank": rank,
        "local_rank": int(env.get("LOCAL_RANK", "0")),
        "is_main": rank == 0,
    }


def strip_state_prefixes(state_dict: dict) -> dict:
    """Remove DDP/FSDP/compile wrapper prefixes (_orig_mod./module.) from keys."""
    out = {}
    for k, v in state_dict.items():
        while k.startswith("_orig_mod.") or k.startswith("module."):
            k = k.split(".", 1)[1]
        out[k] = v
    return out


def save_checkpoint(path, model, optimizer, scaler, cfg, tok, step, best_val=None):
    """Save weights + optimizer + scaler (+best val) for exact resume."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict() if optimizer is not None else None,
        "scaler_state": scaler.state_dict() if scaler is not None else None,
        "config": cfg.__dict__,
        "tokenizer": tok.to_dict(),
        "step": step,
        "best_val": best_val,
    }, path)
    print(f"saved -> {path} (step {step})", flush=True)


def main():
    args = parse_args()
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    dist_info = distributed_info()
    use_dist = (args.distributed in ("ddp", "fsdp")
                or (args.distributed == "auto" and dist_info["world_size"] > 1))
    print = builtins.print if dist_info["is_main"] else (lambda *a, **k: None)  # noqa: A001
    if use_dist:
        import torch.distributed as dist

        want_cuda = args.device in ("auto", "cuda") and torch.cuda.is_available()
        dist.init_process_group("nccl" if want_cuda else "gloo",
                                rank=dist_info["rank"], world_size=dist_info["world_size"])
        device = f"cuda:{dist_info['local_rank']}" if want_cuda else "cpu"
        print(f"distributed: {args.distributed} world={dist_info['world_size']} "
              f"rank={dist_info['rank']} backend={dist.get_backend()} device={device}")
    else:
        device = get_device(args.device)
    torch.manual_seed(args.seed + dist_info["rank"])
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
        jepa_weight=arch("jepa_weight", args.jepa_weight, 0.0),
        jepa_horizon=arch("jepa_horizon", args.jepa_horizon, 4),
        jepa_momentum=arch("jepa_momentum", args.jepa_momentum, 0.996),
        jepa_loss=arch("jepa_loss", args.jepa_loss, "smooth_l1"),
        sigreg_kv_weight=arch("sigreg_kv_weight", args.sigreg_kv_weight, 0.0),
        sigreg_kv_projections=arch("sigreg_kv_projections", args.sigreg_kv_projections, 128),
        mtla_stride=arch("mtla_stride", args.mtla_stride, 1),
        cla_factor=arch("cla_factor", args.cla_factor, 1),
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
        rope_theta=cfgd.get("rope_theta", 10000.0),
        mlp_type=arch("mlp_type", args.mlp_type, "gelu"),
        mlp_hidden_dim=arch("mlp_hidden_dim", args.mlp_hidden_dim, None),
        attn_residuals=arch("attn_residuals", args.attn_residuals, False),
        moe_latent_dim=arch("moe_latent_dim", args.moe_latent_dim, None),
        moe_balance_mode=arch("moe_balance_mode", args.moe_balance_mode, "bias"),
        ngram_vocab_size=arch("ngram_vocab_size", args.ngram_vocab_size, 0),
        dsa_index_heads=arch("dsa_index_heads", args.dsa_index_heads, 4),
        dsa_index_dim=arch("dsa_index_dim", args.dsa_index_dim, 32),
        dsa_topk_tokens=arch("dsa_topk_tokens", args.dsa_topk_tokens, 64),
        qk_norm=arch("qk_norm", args.qk_norm, False),
    )
    model = GPT(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"model: {n_params/1e6:.2f}M trainable params ({n_total/1e6:.2f}M total incl. "
          f"frozen JEPA target) | layers={cfg.n_layer} "
          f"heads={cfg.n_head} embd={cfg.n_embd} block={cfg.block_size}")
    print(f"arch : attn={cfg.attn_type} kv_heads={cfg.n_kv_heads} "
          f"kv_latent={cfg.kv_latent_dim} mtp_depth={cfg.mtp_depth} (w={cfg.mtp_weight}) "
          f"jepa_weight={cfg.jepa_weight} jepa_horizon={cfg.jepa_horizon} "
          f"jepa_momentum={cfg.jepa_momentum} jepa_loss={cfg.jepa_loss} "
          f"sigreg_kv_w={cfg.sigreg_kv_weight} (m={cfg.sigreg_kv_projections}) "
          f"mtla_stride={cfg.mtla_stride} cla_factor={cfg.cla_factor} "
          f"moe_experts={cfg.moe_experts} topk={cfg.moe_topk} shared={cfg.moe_shared_experts}")

    is_cuda = str(device).startswith("cuda")
    amp_t = torch.bfloat16 if args.amp_dtype == "bf16" else torch.float16
    core_model = model
    if args.grad_checkpoint:
        core_model.enable_gradient_checkpointing()
    if use_dist:
        if args.distributed == "fsdp":
            from functools import partial

            from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, MixedPrecision
            from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy

            mp = MixedPrecision(param_dtype=amp_t, reduce_dtype=amp_t, buffer_dtype=amp_t) if is_cuda else None
            model = FSDP(
                model,
                auto_wrap_policy=partial(transformer_auto_wrap_policy,
                                         transformer_layer_cls={Block}),
                mixed_precision=mp,
                device_id=dist_info["local_rank"] if is_cuda else None,
            )
        else:
            from torch.nn.parallel import DistributedDataParallel as DDP

            model = DDP(model, device_ids=[dist_info["local_rank"]] if is_cuda else None)
        print(f"wrapped with {args.distributed}")
    if args.compile:
        model = torch.compile(model)
        print("wrapped with torch.compile")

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
    scaler = torch.amp.GradScaler("cuda", enabled=(is_cuda and args.amp_dtype == "fp16"))
    best_val = [float("inf")]
    start_step = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        missing, unexpected = core_model.load_state_dict(
            strip_state_prefixes(ckpt["model_state"]), strict=False)
        if missing:
            print(f"resume: missing keys {missing[:5]}{'...' if len(missing) > 5 else ''}")
        if unexpected:
            print(f"resume: unexpected keys {unexpected[:5]}{'...' if len(unexpected) > 5 else ''}")
        if ckpt.get("optimizer_state") is not None:
            opt.load_state_dict(ckpt["optimizer_state"])
        if ckpt.get("scaler_state") is not None:
            scaler.load_state_dict(ckpt["scaler_state"])
        start_step = int(ckpt.get("step", 0))
        if ckpt.get("best_val") is not None:
            best_val[0] = float(ckpt["best_val"])
        diffs = {k: (cfg.__dict__[k], v) for k, v in ckpt.get("config", {}).items()
                 if k in cfg.__dict__ and cfg.__dict__[k] != v}
        print(f"resumed from {args.resume} at step {start_step} (best_val={best_val[0]:.4f})"
              + (f" config diffs: {diffs}" if diffs else ""))

    def save_ckpt(path, step):
        if args.max_disk_mb > 0:
            import shutil as _sh
            out_dir = Path(path).parent
            try:
                used_mb = (sum(f.stat().st_size for f in out_dir.rglob("*") if f.is_file())
                           / 1e6)
            except OSError:
                used_mb = 0.0
            if used_mb > args.max_disk_mb:
                print(f"storage guard: {out_dir} at {used_mb:.0f}MB > "
                      f"{args.max_disk_mb:.0f}MB cap — skipping save at step {step}",
                      flush=True)
                return
        save_checkpoint(path, model, opt, scaler, cfg, tok, step, best_val[0])

    model.train()
    t0 = time.time()
    for step in range(start_step, args.steps + 1):
        cur_lr = get_lr(step, lr, min_lr, warmup, args.steps)
        for g in opt.param_groups:
            g["lr"] = cur_lr
        if step % eval_every == 0 or step == args.steps:
            losses = estimate_loss(model, train_data, val_data, cfg.block_size,
                                   batch_size, eval_iters, device,
                                   generator=torch.Generator().manual_seed(1234))
            elapsed = time.time() - t0
            print(f"step {step:5d} | train {losses['train']:.4f} | val {losses['val']:.4f} "
                  f"| lr {cur_lr:.2e} | {elapsed:.1f}s")
            model.train()
            if dist_info["is_main"] and losses["val"] < best_val[0]:  # best-val checkpoint survives divergence
                best_val[0] = losses["val"]
                out_p = Path(args.out)
                save_ckpt(str(out_p.parent / f"{out_p.stem}_best{out_p.suffix}"), step)
        if args.save_every and 0 < step < args.steps and step % args.save_every == 0:
            if dist_info["is_main"]:
                save_ckpt(args.out, step)
            model.train()
        if step == args.steps:
            break
        x, y = get_batch(train_data, cfg.block_size, batch_size, device)
        with torch.autocast(device_type="cuda", dtype=amp_dtype) if is_cuda \
                else torch.autocast(device_type="cpu", enabled=False):
            _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        if clip:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        scaler.step(opt)
        scaler.update()
        core_model.update_jepa_target()  # EMA target step (no-op when JEPA off)

    if dist_info["is_main"]:
        save_ckpt(args.out, args.steps)
        ctx = torch.zeros((1, 1), dtype=torch.long, device=device)
        out = core_model.generate(ctx, max_new_tokens=300, temperature=0.8, top_k=40)
        print("\n--- sample generation ---\n" + tok.decode(out[0].tolist()) + "\n--- end ---")
    if use_dist:
        import torch.distributed as dist

        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
