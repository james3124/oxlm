"""Generate text from a checkpoint saved by oxlm.train.

  python -m oxlm.generate --checkpoint checkpoints/tiny.pt --prompt "ROMEO:"
  python -m oxlm.generate --checkpoint checkpoints/tiny.pt --tokens 500 --temperature 0.9
"""
from __future__ import annotations

import argparse

import torch

from .model import GPT, GPTConfig
from .tokenizers import tokenizer_from_checkpoint
from .utils import get_device


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="checkpoints/tiny.pt")
    p.add_argument("--prompt", default="")
    p.add_argument("--tokens", type=int, default=300)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    p.add_argument("--use-kv-cache", action="store_true",
                   help="incremental KV-cache decode (mha/gqa/mla; capped at block_size)")
    args = p.parse_args()

    device = get_device(args.device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    tok = tokenizer_from_checkpoint(ckpt["tokenizer"])
    model = GPT(GPTConfig(**ckpt["config"])).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    prompt_ids = tok.encode(args.prompt) if args.prompt else []
    if prompt_ids and len(prompt_ids) <= model.cfg.block_size:
        ctx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    elif prompt_ids:  # keep only the last block_size tokens of a long prompt
        ctx = torch.tensor([prompt_ids[-model.cfg.block_size:]], dtype=torch.long, device=device)
    else:
        ctx = torch.zeros((1, 1), dtype=torch.long, device=device)
    gen = model.generate_cached if args.use_kv_cache else model.generate
    out = gen(ctx, max_new_tokens=args.tokens,
              temperature=args.temperature, top_k=args.top_k or None)
    print(tok.decode(out[0].tolist()))


if __name__ == "__main__":
    main()
