"""Phase 6 SFT: supervised fine-tuning on chat-formatted examples.

Data: JSONL, one example per line. Accepted shapes:
  {"prompt": ..., "response": ..., "reasoning": <optional>, "system": <optional>}
  {"instruction": ..., "output": ...}                      (aliases)
  {"messages": [{"role": "system|user|assistant", "content": ...}, ...]}

Rendering (tokenizer must be a BPE tokenizer with our reserved specials):
  <|bos|><|system|>\n{system}<|endoftext|>\n          (system block only if given)
  <|user|>\n{user}<|endoftext|>
  <|assistant|>\n{assistant}<|endoftext|>

Assistant content with reasoning (default on):
  <think>\n{reasoning}\n</think>\n{response}

Thinking-mode fusion (Qwen3-style, data-level): an example may carry
"mode": "think" | "no_think". The user turn gets a `/think` / `/no_think`
suffix flag and non-thinking answers keep an *empty* think block, so one
model learns both modes from data alone (no architecture switch).

Loss is computed ONLY on assistant tokens (+ final EOS); prompt tokens are
label-masked (-100). Long examples are skipped (counted), never truncated.

  python -m oxlm.sft --checkpoint checkpoints/pilot20m.pt \
      --tokenizer-path tokenizer/code_bpe_v2_16k.json \
      --data data/sft/rust_instruct.jsonl --out checkpoints/sft1.pt \
      --epochs 2 --batch-size 8 --lr 0.0002 --amp-dtype fp16
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from .model import GPT, GPTConfig
from .tokenizers import load_tokenizer_file
from .train import save_checkpoint, strip_state_prefixes
from .utils import get_device, get_lr


def render_prompt(system: str, user: str, mode: str | None = None) -> str:
    parts = ["<|bos|>"]
    if system:
        parts.append(f"<|system|>\n{system}<|endoftext|>\n")
    flag = " /think" if mode == "think" else " /no_think" if mode == "no_think" else ""
    parts.append(f"<|user|>\n{user}{flag}<|endoftext|>\n<|assistant|>\n")
    return "".join(parts)


def render_assistant(response: str, reasoning: str | None = None,
                     include_reasoning: bool = True, mode: str | None = None) -> str:
    response = response.strip()
    if mode == "no_think":
        return f"<think>\n\n</think>\n{response}"
    think_text = reasoning.strip() if (include_reasoning and reasoning and reasoning.strip()) else ""
    if mode == "think":
        return f"<think>\n{think_text}\n</think>\n{response}"
    if think_text and "<think>" not in response:
        return f"<think>\n{think_text}\n</think>\n{response}"
    return response


def normalize_example(raw: dict) -> dict | None:
    if "messages" in raw:
        system, user, assistant = "", "", ""
        for m in raw["messages"]:
            role, content = m.get("role", ""), m.get("content", "")
            if role == "system":
                system = content
            elif role == "user" and not user:
                user = content
            elif role == "assistant":
                assistant = content
        reasoning = raw.get("reasoning")
    else:
        system = raw.get("system", "") or ""
        user = (raw.get("prompt") or raw.get("instruction") or raw.get("question")
                or raw.get("input") or "")
        assistant = (raw.get("response") or raw.get("output") or raw.get("completion")
                     or raw.get("answer") or "")
        reasoning = raw.get("reasoning") or raw.get("think") or raw.get("chain_of_thought")
    if not str(user).strip() or not str(assistant).strip():
        return None
    mode = raw.get("mode") if isinstance(raw, dict) else None
    if mode not in ("think", "no_think"):
        mode = None
    return {"system": str(system), "user": str(user), "assistant": str(assistant),
            "reasoning": None if reasoning is None else str(reasoning), "mode": mode}


def load_examples(path: Path) -> list[dict]:
    text = Path(path).read_text(encoding="utf-8")
    if text.lstrip().startswith("["):
        raws = json.loads(text)
    else:
        raws = [json.loads(l) for l in text.splitlines() if l.strip()]
    out = []
    for r in raws:
        ex = normalize_example(r)
        if ex:
            out.append(ex)
    return out


def _encode(tok, text: str) -> list[int]:
    try:
        return tok.encode(text, allowed_special=True)
    except TypeError:
        return tok.encode(text)


def build_example(example: dict, tok, include_reasoning: bool = True,
                  max_len: int | None = None) -> dict | None:
    mode = example.get("mode")
    prompt_text = render_prompt(example.get("system", ""), example["user"], mode)
    assistant_text = render_assistant(example["assistant"], example.get("reasoning"),
                                      include_reasoning, mode)
    prompt_ids = _encode(tok, prompt_text)
    eos_id = tok.special_to_id["<|eos|>"]
    assistant_ids = _encode(tok, assistant_text) + [eos_id]
    input_ids = prompt_ids + assistant_ids
    if max_len is not None and len(input_ids) > max_len:
        return None
    labels = [-100] * len(prompt_ids) + assistant_ids
    return {"input_ids": input_ids, "labels": labels, "prompt_len": len(prompt_ids)}


def collate(batch: list[dict], pad_id: int, device: str):
    maxlen = max(len(b["input_ids"]) for b in batch)
    input_ids = torch.full((len(batch), maxlen), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), maxlen), -100, dtype=torch.long)
    for i, b in enumerate(batch):
        n = len(b["input_ids"])
        input_ids[i, :n] = torch.tensor(b["input_ids"], dtype=torch.long)
        labels[i, :n] = torch.tensor(b["labels"], dtype=torch.long)
    if device != "cpu":
        input_ids, labels = input_ids.to(device), labels.to(device)
    return input_ids, labels


def train_sft(model, tok, examples: list[dict], *, out_path: str | Path,
              epochs: int = 1, max_steps: int = 0, batch_size: int = 8,
              lr: float = 2e-4, warmup_steps: int = 20, include_reasoning: bool = True,
              amp_dtype: str = "bf16", seed: int = 1337, verbose: bool = True) -> dict:
    """Full fine-tune `model` (already on its device) on normalized examples."""
    cfg = model.cfg
    device = next(model.parameters()).device
    enc = [e for e in (build_example(ex, tok, include_reasoning, cfg.block_size)
                       for ex in examples) if e is not None]
    skipped = len(examples) - len(enc)
    if not enc:
        raise ValueError("no usable examples (empty or all longer than block_size)")
    if verbose:
        print(f"sft data: {len(enc)} examples ({skipped} skipped too-long/empty) "
              f"| block={cfg.block_size} vocab={cfg.vocab_size}")
    pad_id = tok.special_to_id.get("<|pad|>", tok.special_to_id["<|eos|>"])
    steps_per_epoch = math.ceil(len(enc) / batch_size)
    total_steps = max_steps if max_steps > 0 else epochs * steps_per_epoch
    min_lr = lr * 0.1

    decay_params = [p for p in model.parameters() if p.dim() >= 2]
    nodecay_params = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW(
        [{"params": decay_params, "weight_decay": 0.1},
         {"params": nodecay_params, "weight_decay": 0.0}],
        lr=lr, betas=(0.9, 0.95))
    is_cuda = str(device).startswith("cuda")
    amp_t = torch.bfloat16 if amp_dtype == "bf16" else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(is_cuda and amp_dtype == "fp16"))

    model.train()
    step = 0
    last_loss = float("nan")
    t0 = time.time()
    stop = False
    for epoch in range(epochs if max_steps == 0 else epochs + 1):
        if stop:
            break
        order = list(range(len(enc)))
        random.Random(seed + epoch).shuffle(order)
        for bi in range(0, len(order), batch_size):
            if step >= total_steps:
                stop = True
                break
            cur_lr = get_lr(step, lr, min_lr, warmup_steps, total_steps)
            for g in opt.param_groups:
                g["lr"] = cur_lr
            batch = [enc[i] for i in order[bi:bi + batch_size]]
            input_ids, labels = collate(batch, pad_id, str(device))
            with torch.autocast(device_type="cuda", dtype=amp_t) if is_cuda \
                    else torch.autocast(device_type="cpu", enabled=False):
                logits = model(input_ids)[0]
                loss = F.cross_entropy(
                    logits[:, :-1].reshape(-1, logits.size(-1)),
                    labels[:, 1:].reshape(-1), ignore_index=-100)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            last_loss = float(loss.item())
            step += 1
            if verbose and (step % 20 == 0 or step == 1):
                print(f"step {step:5d} | loss {last_loss:.4f} | lr {cur_lr:.2e} "
                      f"| {time.time() - t0:.1f}s", flush=True)
    save_checkpoint(out_path, model, opt, scaler, cfg, tok, step, best_val=None)
    return {"steps": step, "final_loss": last_loss, "examples_used": len(enc),
            "examples_skipped": skipped, "out": str(out_path)}


def load_model_and_tokenizer(checkpoint: Path, tokenizer_path: Path, device: str):
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    tok = load_tokenizer_file(tokenizer_path)
    cfg = GPTConfig(**ckpt["config"])
    if cfg.vocab_size != tok.vocab_size:
        raise SystemExit(f"checkpoint vocab {cfg.vocab_size} != tokenizer vocab {tok.vocab_size}")
    model = GPT(cfg).to(device)
    miss, unexp = model.load_state_dict(strip_state_prefixes(ckpt["model_state"]), strict=False)
    if miss or unexp:
        print(f"load warnings: missing={miss[:5]} unexpected={unexp[:5]}")
    return model, tok, cfg, ckpt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--tokenizer-path", required=True)
    p.add_argument("--data", required=True, help="JSONL/JSON SFT examples")
    p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--steps", type=int, default=0, help="cap total steps (0 = epochs*data)")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--warmup-steps", type=int, default=20)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    p.add_argument("--amp-dtype", default="bf16", choices=["bf16", "fp16"])
    p.add_argument("--no-reasoning", action="store_true", help="train on response only, drop reasoning traces")
    args = p.parse_args()

    device = get_device(args.device)
    model, tok, cfg, _ = load_model_and_tokenizer(Path(args.checkpoint), Path(args.tokenizer_path), device)
    examples = load_examples(Path(args.data))
    print(f"loaded {len(examples)} examples from {args.data} | init step checkpoint={args.checkpoint}")
    hist = train_sft(model, tok, examples, out_path=args.out, epochs=args.epochs,
                     max_steps=args.steps, batch_size=args.batch_size, lr=args.lr,
                     warmup_steps=args.warmup_steps,
                     include_reasoning=not args.no_reasoning, amp_dtype=args.amp_dtype)
    print("done:", hist)
    # Sample generation from the first example's prompt
    ex = build_example(examples[0], tok, include_reasoning=not args.no_reasoning)
    prompt_ids = torch.tensor([ex["input_ids"][:ex["prompt_len"]]], dtype=torch.long, device=device)
    model.eval()
    with torch.no_grad():
        out = model.generate(prompt_ids, max_new_tokens=200, temperature=0.8, top_k=40)
    print("\n--- sample (prompt + continuation) ---\n" + tok.decode(out[0].tolist())[:1500] + "\n--- end ---")


if __name__ == "__main__":
    main()
