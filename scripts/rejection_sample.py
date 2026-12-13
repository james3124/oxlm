#!/usr/bin/env python3
"""Phase 6 rejection sampling (R1-style): sample k completions per verifiable
coding problem, keep only completions whose code compiles + passes the
problem's tests (execution in a sandbox via rustc), emit them as SFT data.

Problems file: eval/code_problems.jsonl rows {id, prompt, tests} where prompt
is a Rust fn skeleton containing `todo!()`. Generation continues after the
`todo!()` is removed; scoring splices the completion back and appends a
`fn main()` running the `tests` asserts.

  python3 scripts/rejection_sample.py --checkpoint checkpoints/pilot20m.pt \
      --tokenizer-path tokenizer/code_bpe_v2_16k.json \
      --problems eval/code_problems.jsonl --out data/sft/rejected_kept.jsonl --k 4

Needs rustc on PATH (skips scoring with a clear error otherwise in --strict).
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, ".")
import torch

from oxlm.sft import load_model_and_tokenizer


def completion_prompt(prompt: str) -> str:
    """Generation prompt: skeleton head (everything before todo!()), so the
    model generates the body *inside* the function, closing brace included."""
    head = prompt.split("todo!()")[0]
    return head.rstrip() + "\n    "


def extract_completion(generated: str) -> str:
    m = re.search(r"```rust(.*?)```", generated, re.S)
    body = m.group(1) if m else generated
    body = body.strip("\n")
    # Cut trailing junk after the function closes (first "\n}\n" at col 0).
    idx = body.find("\n}\n")
    if idx >= 0:
        body = body[:idx + 3]
    return body.strip()


def build_program(prompt: str, completion: str, tests: str) -> str:
    head = prompt.split("todo!()")[0]
    return (head.rstrip() + "\n" + completion.strip() +
            "\nfn main() {\n" + tests.strip() + "\n}\n")


def score_program(program: str, timeout: int = 15) -> tuple[bool, str]:
    rustc = shutil.which("rustc")
    if rustc is None:
        return False, "rustc not found on PATH"
    with tempfile.TemporaryDirectory() as d:
        src = Path(d) / "main.rs"
        exe = Path(d) / "prog"
        src.write_text(program, encoding="utf-8")
        c = subprocess.run([rustc, "--edition", "2021", str(src), "-o", str(exe)],
                           capture_output=True, text=True, timeout=timeout)
        if c.returncode != 0:
            return False, "compile: " + c.stderr.strip().splitlines()[-1][:200] if c.stderr.strip() else "compile failed"
        try:
            r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return False, "timeout"
        return r.returncode == 0, (r.stderr.strip()[:200] if r.returncode else "pass")


@torch.no_grad()
def sample_completions(model, tok, prompt_text: str, k: int, device: str,
                       temperature: float = 0.8, max_new_tokens: int = 256) -> list[str]:
    model.eval()
    prompt_ids = tok.encode(prompt_text, allowed_special=True)
    ctx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    outs = []
    for _ in range(k):
        out = model.generate(ctx.clone(), max_new_tokens=max_new_tokens,
                             temperature=temperature, top_k=40)
        outs.append(tok.decode(out[0].tolist()[len(prompt_ids):]))
    return outs


def select_kept(passes: list[str], keep_shortest: bool = False) -> list[str]:
    """Kimi shortest-rejection-sampling: optionally keep only the shortest
    passing completion per problem (same correctness, fewer tokens)."""
    if not passes:
        return []
    if keep_shortest:
        return [min(passes, key=len)]
    return list(passes)


def run_rejection(model, tok, problems: list[dict], *, k: int = 4,
                  temperature: float = 0.8, max_new_tokens: int = 256,
                  scorer=score_program, keep_shortest: bool = False) -> tuple[list[dict], dict]:
    kept: list[dict] = []
    stats = {}
    device = str(next(model.parameters()).device)
    for prob in problems:
        gen_prompt = completion_prompt(prob["prompt"])
        passes: list[str] = []
        seen: set[str] = set()
        for raw in sample_completions(model, tok, gen_prompt, k, device,
                                      temperature, max_new_tokens):
            completion = extract_completion(raw)
            if not completion or completion in seen:
                continue
            seen.add(completion)
            program = build_program(prob["prompt"], completion, prob["tests"])
            ok, _why = scorer(program)
            if ok:
                passes.append(completion)
        chosen = select_kept(passes, keep_shortest)
        for completion in chosen:
            kept.append({
                "prompt": gen_prompt.strip(),
                "response": completion,
                "source_problem": prob["id"],
                "format": "completion",
            })
        stats[prob["id"]] = {"tried": len(seen), "passed": len(passes), "kept": len(chosen)}
        print(f"{prob['id']:28} tried={len(seen)} passed={len(passes)} kept={len(chosen)}", flush=True)
    return kept, stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--tokenizer-path", required=True)
    p.add_argument("--problems", default="eval/code_problems.jsonl")
    p.add_argument("--out", required=True)
    p.add_argument("--k", type=int, default=4)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--keep-shortest", action="store_true",
                   help="keep only the shortest passing completion per problem (Kimi shortest rejection sampling)")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    args = p.parse_args()

    from oxlm.utils import get_device
    device = get_device(args.device)
    model, tok, _cfg, _ = load_model_and_tokenizer(Path(args.checkpoint), Path(args.tokenizer_path), device)
    problems = [json.loads(l) for l in Path(args.problems).read_text().splitlines() if l.strip()]
    kept, stats = run_rejection(model, tok, problems, k=args.k,
                                temperature=args.temperature,
                                max_new_tokens=args.max_new_tokens,
                                keep_shortest=args.keep_shortest)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for rec in kept:
            f.write(json.dumps(rec) + "\n")
    total_tried = sum(s["tried"] for s in stats.values())
    print(f"\nkept {len(kept)} passing completions of {total_tried} unique tries -> {out}")


if __name__ == "__main__":
    main()
