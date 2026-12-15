"""JEPA pilot: matched baseline vs Oxlm-JEPA training (docs/JEPA_RESEARCH_PAPER.md).

Trains the same tiny GPT (configs/tiny.json) twice with identical seed/init
and identical batch sequence: once vanilla (jepa_weight=0, the control) and
once with the JEPA latent aux loss. Reports PURE next-token cross-entropy
(computed from logits, JEPA term excluded) on fixed held-out batches, plus
the JEPA latent loss itself. Wall-clock includes the extra target forward.

Examples:
  .venv/bin/python scripts/jepa_pilot.py --steps 300
  .venv/bin/python scripts/jepa_pilot.py --data data/tinyshakespeare.txt --steps 500 --jepa-weight 0.5 --jepa-horizon 4
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

from oxlm.data import get_batch, split_train_val
from oxlm.model import GPT, GPTConfig
from oxlm.utils import get_lr


def run_once(data, cfg_base, steps, seed, jepa_weight, jepa_horizon, jepa_loss, device):
    torch.manual_seed(seed)
    cfg = GPTConfig(**cfg_base, jepa_weight=jepa_weight,
                    jepa_horizon=jepa_horizon, jepa_loss=jepa_loss)
    model = GPT(cfg).to(device)
    train_data, val_data = split_train_val(data)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg_base_lr, betas=(0.9, 0.95))
    gen = torch.Generator().manual_seed(seed + 999)  # identical batches both runs
    t0 = time.time()
    model.train()
    for step in range(steps):
        lr = get_lr(step, cfg_base_lr, cfg_base_lr * 0.1, 20, steps)
        for g in opt.param_groups:
            g["lr"] = lr
        x, y = get_batch(train_data, cfg.block_size, 32, device, generator=gen)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        model.update_jepa_target()
    wall = time.time() - t0

    model.eval()
    eval_gen = torch.Generator().manual_seed(1234)
    ces, jls = [], []
    with torch.no_grad():
        for _ in range(20):
            x, y = get_batch(val_data, cfg.block_size, 32, device, generator=eval_gen)
            logits, _ = model(x, y)
            ces.append(F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1)).item())
            if model.last_jepa_loss is not None:
                jls.append(model.last_jepa_loss.item())
    return {
        "jepa_weight": jepa_weight, "jepa_horizon": jepa_horizon, "jepa_loss": jepa_loss,
        "val_pure_ce": sum(ces) / len(ces),
        "val_jepa_loss": (sum(jls) / len(jls)) if jls else None,
        "wall_s": wall, "steps": steps,
        "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }


cfg_base_lr = 3e-3


def main():
    global cfg_base_lr
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="data/sample.txt")
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--jepa-weight", type=float, default=0.5)
    p.add_argument("--jepa-horizon", type=int, default=4)
    p.add_argument("--jepa-loss", default="smooth_l1",
                   choices=["smooth_l1", "cosine", "mse", "stp"])
    p.add_argument("--config", default="configs/tiny.json")
    args = p.parse_args()

    cfgd = json.loads(Path(args.config).read_text())
    cfg_base_lr = cfgd.get("learning_rate", 3e-3)
    cfg_base = {k: cfgd[k] for k in
                ("block_size", "n_layer", "n_head", "n_embd", "dropout") if k in cfgd}
    text = Path(args.data).read_text(encoding="utf-8")
    from oxlm.tokenizer_char import CharTokenizer
    tok = CharTokenizer(text)
    data = torch.tensor(tok.encode(text), dtype=torch.long)
    cfg_base["vocab_size"] = tok.vocab_size
    device = "cpu"

    base = run_once(data, cfg_base, args.steps, args.seed, 0.0,
                    args.jepa_horizon, args.jepa_loss, device)
    jepa = run_once(data, cfg_base, args.steps, args.seed, args.jepa_weight,
                    args.jepa_horizon, args.jepa_loss, device)
    print(json.dumps({"data": args.data, "chars": len(text), "seed": args.seed,
                      "baseline": base, "jepa": jepa,
                      "delta_val_ce_x1000": round((jepa["val_pure_ce"] - base["val_pure_ce"]) * 1000, 2)},
                     indent=2))


if __name__ == "__main__":
    main()
