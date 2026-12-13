#!/usr/bin/env python3
"""MOPD-lite: multi-teacher on-policy distillation (Kimi K3 / Qwen3 style).

Student generates its own completions (on-policy rollouts) for each problem;
the matching teacher (selected by problem domain x effort, falling back to
--teacher-default) scores the same sequences; student minimizes per-token
forward KL to the teacher on completion tokens. This is the consolidation
step GLM/Qwen/Kimi all converge on: specialists -> one generalist.

Teachers must share the student's tokenizer/vocab (any architecture/dims).
Student checkpoints save in the standard oxlm format.

  python3 scripts/distill_on_policy.py --checkpoint checkpoints/student.pt \
      --tokenizer-path tokenizer/code_bpe_v2_16k.json \
      --teacher coding:high=checkpoints/teacher_coding.pt \
      --teacher-default checkpoints/teacher_general.pt \
      --problems eval/code_problems.jsonl --out checkpoints/distilled.pt \
      --iterations 20 --amp-dtype fp16
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
import torch
import torch.nn.functional as F

from oxlm.sft import load_model_and_tokenizer
from oxlm.train import save_checkpoint
from oxlm.utils import get_device
from rejection_sample import completion_prompt, extract_completion, sample_completions


def pick_teacher(teachers: dict, problem: dict, default_key: str = "default"):
    key = f"{problem.get('domain', 'general')}:{problem.get('effort', 'high')}"
    if key in teachers:
        return teachers[key]
    if default_key in teachers:
        return teachers[default_key]
    raise KeyError(f"no teacher for {key!r} and no {default_key!r} fallback; have {sorted(teachers)}")


def distillation_loss(student_logits: torch.Tensor, teacher_logits: torch.Tensor) -> torch.Tensor:
    """Token-mean forward KL(teacher || student) over completion positions.
    Both: (T, V) logits aligned to the same target tokens (already sliced)."""
    logp_s = F.log_softmax(student_logits.float(), dim=-1)
    logp_t = F.log_softmax(teacher_logits.float(), dim=-1)
    p_t = logp_t.exp()
    return (p_t * (logp_t - logp_s)).sum(dim=-1).mean()


def _completion_logits(model, ids: torch.Tensor, prompt_len: int) -> torch.Tensor:
    logits = model(ids)[0]
    return logits[0, prompt_len - 1:-1]


def train_distill(student, teachers: dict, tok, problems: list[dict], *, out_path,
                  iterations: int = 20, problems_per_iter: int = 4,
                  lr: float = 1e-4, temperature: float = 1.0, max_new_tokens: int = 256,
                  amp_dtype: str = "bf16", seed: int = 1337, verbose: bool = True) -> dict:
    device = str(next(student.parameters()).device)
    for t in teachers.values():
        t.eval()
        for p in t.parameters():
            p.requires_grad_(False)
    opt = torch.optim.AdamW(student.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
    is_cuda = device.startswith("cuda")
    amp_t = torch.bfloat16 if amp_dtype == "bf16" else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(is_cuda and amp_dtype == "fp16"))
    rng = torch.Generator().manual_seed(seed)
    history = []
    for it in range(iterations):
        idxs = torch.randperm(len(problems), generator=rng)[:problems_per_iter].tolist()
        losses = []
        student.train()
        for pi in idxs:
            prob = problems[pi]
            gen_prompt = completion_prompt(prob["prompt"])
            raw = sample_completions(student, tok, gen_prompt, 1, device,
                                     temperature, max_new_tokens)[0]
            completion = extract_completion(raw)
            if not completion:
                continue
            teacher = pick_teacher(teachers, prob)
            prompt_ids = tok.encode(gen_prompt, allowed_special=True)
            full_ids = prompt_ids + tok.encode(completion, allowed_special=True)
            ids = torch.tensor([full_ids], dtype=torch.long, device=device)
            with torch.autocast(device_type="cuda", dtype=amp_t) if is_cuda \
                    else torch.autocast(device_type="cpu", enabled=False):
                s_logits = _completion_logits(student, ids, len(prompt_ids))
                with torch.no_grad():
                    t_logits = _completion_logits(teacher, ids, len(prompt_ids))
                loss = distillation_loss(s_logits, t_logits)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            losses.append(float(loss.item()))
        mean_loss = sum(losses) / len(losses) if losses else float("nan")
        history.append({"iter": it, "kl_loss": mean_loss})
        if verbose:
            print(f"iter {it}: KL loss {mean_loss:.4f}", flush=True)
    save_checkpoint(out_path, student, opt, scaler, student.cfg, tok, iterations, best_val=None)
    return {"history": history, "out": str(out_path)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True, help="student init checkpoint")
    p.add_argument("--tokenizer-path", required=True)
    p.add_argument("--teacher", action="append", default=[],
                   help="KEY=PATH, key = domain:effort e.g. coding:high=path.pt (repeatable)")
    p.add_argument("--teacher-default", default=None, help="fallback teacher checkpoint path")
    p.add_argument("--problems", default="eval/code_problems.jsonl")
    p.add_argument("--out", required=True)
    p.add_argument("--iterations", type=int, default=20)
    p.add_argument("--problems-per-iter", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    p.add_argument("--amp-dtype", default="bf16", choices=["bf16", "fp16"])
    args = p.parse_args()

    device = get_device(args.device)
    student, tok, _cfg, _ = load_model_and_tokenizer(Path(args.checkpoint), Path(args.tokenizer_path), device)
    teachers = {}
    for item in args.teacher:
        key, path = item.split("=", 1)
        m, _t, _c, _ = load_model_and_tokenizer(Path(path), Path(args.tokenizer_path), device)
        teachers[key] = m
    if args.teacher_default:
        m, _t, _c, _ = load_model_and_tokenizer(Path(args.teacher_default), Path(args.tokenizer_path), device)
        teachers["default"] = m
    if not teachers:
        raise SystemExit("provide at least one --teacher or --teacher-default")
    problems = [json.loads(l) for l in Path(args.problems).read_text().splitlines() if l.strip()]
    hist = train_distill(student, teachers, tok, problems, out_path=args.out,
                         iterations=args.iterations, problems_per_iter=args.problems_per_iter,
                         lr=args.lr, temperature=args.temperature,
                         max_new_tokens=args.max_new_tokens, amp_dtype=args.amp_dtype)
    print("done:", hist["out"])


if __name__ == "__main__":
    main()
