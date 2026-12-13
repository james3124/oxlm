#!/usr/bin/env python3
"""Phase 6 GRPO (minimal, single-device): group-relative policy optimization
on verifiable Rust problems, after SFT + rejection sampling have plateaued.

Per iteration: for each problem, sample G completions from the current
policy, score by execution (compile + tests pass = 1, else 0), advantages are
group-normalized rewards, then one clipped-surrogate policy-gradient step.
No critic network (that's the point of GRPO). KL-to-reference is intentionally
omitted in this v1 (documented Phase-6 scope); add beta-KL before long runs.

  python -m scripts.grpo_train --checkpoint checkpoints/sft1.pt \
      --tokenizer-path tokenizer/code_bpe_v2_16k.json \
      --problems eval/code_problems.jsonl --out checkpoints/grpo1.pt \
      --iterations 20 --group-size 4 --amp-dtype fp16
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
from rejection_sample import build_program, completion_prompt, extract_completion, sample_completions, score_program


def length_penalized_rewards(rewards: list[float], lengths: list[int],
                             penalty: float = 0.5) -> list[float]:
    """Kimi k1.5 length shaping: within-group shortest correct gets a bonus
    up to +penalty/2, longest correct down to -penalty/2; incorrect answers
    get min(0, bonus) (never rewarded for being short-and-wrong)."""
    if penalty <= 0 or not lengths:
        return list(rewards)
    lo, hi = min(lengths), max(lengths)
    if hi == lo:
        return list(rewards)
    out = []
    for r, ln in zip(rewards, lengths):
        bonus = penalty * (0.5 - (ln - lo) / (hi - lo))
        out.append(r + bonus if r > 0 else r + min(0.0, bonus))
    return out


def problem_sampling_weights(stats: list[tuple[int, int]]) -> torch.Tensor:
    """Prioritized sampling (Kimi): weight ∝ 0.1 + (1 - success_rate).
    Unseen problems get s=0.5. All-fail problems keep weight (exploration),
    all-pass problems drop toward the floor (little left to learn)."""
    w = []
    for passes, tries in stats:
        s = (passes / tries) if tries > 0 else 0.5
        w.append(0.1 + (1.0 - s))
    t = torch.tensor(w, dtype=torch.float32)
    return t / t.sum()


def group_advantages(rewards: list[float]) -> torch.Tensor:
    r = torch.tensor(rewards, dtype=torch.float32)
    std = r.std(unbiased=False)
    if float(std) < 1e-4:
        return torch.zeros_like(r)
    return (r - r.mean()) / std


def clipped_surrogate_loss(new_logp: torch.Tensor, old_logp: torch.Tensor,
                           advantages: torch.Tensor, clip_eps: float = 0.2,
                           lengths: torch.Tensor | None = None) -> torch.Tensor:
    """new/old logp: (G,) summed completion logprobs. Returns scalar loss.

    With `lengths`, weighting is per-token (GLM-4.5's finding for coding RL:
    token-weighted mean converges faster and avoids length bias vs the
    default per-sequence mean)."""
    ratio = torch.exp(new_logp - old_logp)
    clipped = torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps)
    per_seq = torch.minimum(ratio * advantages, clipped * advantages)
    if lengths is None:
        return -torch.mean(per_seq)
    w = lengths.float() / lengths.float().sum()
    return -(w * per_seq).sum()


def completion_token_logps(model, tok, prompt_text: str, completion_text: str, device: str) -> torch.Tensor:
    prompt_ids = tok.encode(prompt_text, allowed_special=True)
    full_ids = prompt_ids + tok.encode(completion_text, allowed_special=True)
    ids = torch.tensor([full_ids], dtype=torch.long, device=device)
    logits = model(ids)[0]
    logp = F.log_softmax(logits[0, :-1].float(), dim=-1)
    targets = ids[0, 1:]
    token_logp = logp.gather(1, targets.unsqueeze(1)).squeeze(1)
    start = len(prompt_ids) - 1  # logits index predicting first completion token
    return token_logp[start:]


def completion_logprob(model, tok, prompt_text: str, completion_text: str, device: str) -> torch.Tensor:
    return completion_token_logps(model, tok, prompt_text, completion_text, device).sum()


def train_grpo(model, tok, problems: list[dict], *, out_path,
               iterations: int = 20, group_size: int = 4, problems_per_iter: int = 4,
               lr: float = 5e-6, temperature: float = 1.0, max_new_tokens: int = 256,
               clip_eps: float = 0.2, amp_dtype: str = "bf16", seed: int = 1337,
               scorer=score_program, verbose: bool = True,
               length_penalty: float = 0.0, token_budget: int = 0) -> dict:
    device = str(next(model.parameters()).device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
    is_cuda = device.startswith("cuda")
    amp_t = torch.bfloat16 if amp_dtype == "bf16" else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(is_cuda and amp_dtype == "fp16"))
    rng = torch.Generator().manual_seed(seed)
    succ_stats: list[tuple[int, int]] = [(0, 0)] * len(problems)  # (passes, tries) per problem
    history = []
    for it in range(iterations):
        if len(problems) <= problems_per_iter:
            idxs = list(range(len(problems)))
        else:
            weights = problem_sampling_weights(succ_stats)
            idxs = torch.multinomial(weights, problems_per_iter, replacement=False,
                                     generator=rng).tolist()
        batch_new, batch_old, batch_adv = [], [], []
        rewards_all: list[float] = []
        for pi in idxs:
            prob = problems[pi]
            gen_prompt = completion_prompt(prob["prompt"])
            raws = sample_completions(model, tok, gen_prompt, group_size, device,
                                      temperature, max_new_tokens)
            completions, rewards, comp_lengths = [], [], []
            for raw in raws:
                completion = extract_completion(raw)
                ok, _ = scorer(build_program(prob["prompt"], completion, prob["tests"]))
                comp_len = len(tok.encode(completion, allowed_special=True))
                completions.append((gen_prompt, completion))
                comp_lengths.append(comp_len)
                if token_budget > 0 and comp_len > token_budget:
                    rewards.append(-1.0)  # K3-style effort budget: over-budget = -1
                else:
                    rewards.append(1.0 if ok else 0.0)
            if length_penalty > 0:
                rewards = length_penalized_rewards(rewards, comp_lengths, length_penalty)
            p_, t_ = succ_stats[pi]
            succ_stats[pi] = (p_ + sum(1 for r in rewards if r > 0.5), t_ + len(rewards))
            rewards_all.extend(rewards)
            adv = group_advantages(rewards)
            model.eval()
            with torch.no_grad():
                for (gp, comp), a in zip(completions, adv):
                    batch_old.append(completion_logprob(model, tok, gp, comp, device))
                    batch_adv.append(a)
            batch_new.extend(completions)
        if not any(float(a) != 0.0 for a in batch_adv):
            if verbose:
                print(f"iter {it}: all rewards equal (mean={sum(rewards_all)/max(len(rewards_all),1):.2f}), skipping update", flush=True)
            history.append({"iter": it, "mean_reward": float(sum(rewards_all) / max(len(rewards_all), 1)), "skipped": True})
            continue
        model.train()
        new_logps = []
        with torch.autocast(device_type="cuda", dtype=amp_t) if is_cuda \
                else torch.autocast(device_type="cpu", enabled=False):
            for gp, comp in batch_new:
                new_logps.append(completion_logprob(model, tok, gp, comp, device))
        new_logp = torch.stack(new_logps)
        old_logp = torch.stack(batch_old).detach()
        adv_t = torch.tensor([float(a) for a in batch_adv], dtype=torch.float32, device=new_logp.device)
        lengths = torch.tensor([len(tok.encode(c, allowed_special=True)) for _, c in batch_new],
                               dtype=torch.float32, device=new_logp.device)
        loss = clipped_surrogate_loss(new_logp, old_logp, adv_t, clip_eps, lengths=lengths)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        mean_r = sum(rewards_all) / max(len(rewards_all), 1)
        history.append({"iter": it, "mean_reward": mean_r, "loss": float(loss.item())})
        if verbose:
            print(f"iter {it}: reward={mean_r:.2f} loss={float(loss.item()):.4f}", flush=True)
    save_checkpoint(out_path, model, opt, scaler, model.cfg, tok, iterations, best_val=None)
    return {"history": history, "out": str(out_path)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--tokenizer-path", required=True)
    p.add_argument("--problems", default="eval/code_problems.jsonl")
    p.add_argument("--out", required=True)
    p.add_argument("--iterations", type=int, default=20)
    p.add_argument("--group-size", type=int, default=4)
    p.add_argument("--problems-per-iter", type=int, default=4)
    p.add_argument("--lr", type=float, default=5e-6)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    p.add_argument("--amp-dtype", default="bf16", choices=["bf16", "fp16"])
    p.add_argument("--length-penalty", type=float, default=0.0,
                   help="k1.5 length shaping scale (0 = off)")
    p.add_argument("--token-budget", type=int, default=0,
                   help="if >0, completions over this many tokens get reward -1 (K3 effort budget)")
    args = p.parse_args()

    device = get_device(args.device)
    model, tok, _cfg, _ = load_model_and_tokenizer(Path(args.checkpoint), Path(args.tokenizer_path), device)
    problems = [json.loads(l) for l in Path(args.problems).read_text().splitlines() if l.strip()]
    hist = train_grpo(model, tok, problems, out_path=args.out, iterations=args.iterations,
                      group_size=args.group_size, problems_per_iter=args.problems_per_iter,
                      lr=args.lr, temperature=args.temperature,
                      max_new_tokens=args.max_new_tokens, amp_dtype=args.amp_dtype,
                      length_penalty=args.length_penalty, token_budget=args.token_budget)
    print("done:", hist["out"], f"({len(hist['history'])} iterations)")


if __name__ == "__main__":
    main()
