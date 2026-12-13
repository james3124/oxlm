#!/usr/bin/env python3
"""Distill frontier teachers (Kimi K3.1-Pro / Qwen4-35B-A3B) into oxlm SFT data.

For each verifiable Rust problem (eval/code_problems.jsonl: {id, prompt, tests}
with a `todo!()` skeleton), ask the teacher to complete the function, splice
the answer into the skeleton, compile + run the problem's tests with rustc,
and keep only passing completions as SFT records {prompt, response, reasoning}
— the exact format oxlm.sft consumes. Teacher reasoning traces (Kimi
`reasoning_content` / Qwen `reasoning`) are preserved into the record's
`reasoning` field for think-mode SFT, mirroring the labs' preserved-thinking
contracts.

Transport: any OpenAI-compatible chat-completions endpoint. Default is the
Hugging Face router (paid providers; needs HF_TOKEN in env):
  HF_TOKEN=hf_... python3 scripts/gen_teacher_data.py --teacher kimi \
      --problems eval/code_problems.jsonl --out data/sft/teacher_kimi.jsonl --k 2
Local alternative (e.g. vLLM/Ollama serving an open model on your GPU):
  python3 scripts/gen_teacher_data.py --teacher Qwen/Qwen3-32B \
      --endpoint http://localhost:8000/v1 --problems eval/code_problems.jsonl --out data/sft/teacher_local.jsonl

--dry-run prints the first request payload and exits (no network, no token).
Stdlib only — no torch needed. rustc on PATH is needed for verification.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

TEACHERS = {
    "kimi": "moonshotai/Kimi-K3.1-Pro",
    "qwen4": "Qwen/Qwen4-35B-A3B",
}

SYSTEM_MSG = (
    "You are an expert Rust programmer. Complete the function skeleton exactly: "
    "keep the given signature and doc comment, replace todo!() with a correct, "
    "simple implementation. Reply with ONLY one ```rust code block containing "
    "the complete function. No explanation."
)


def build_messages(problem: dict) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_MSG},
        {"role": "user", "content": problem["prompt"]},
    ]


def build_payload(model: str, messages: list[dict], *, temperature: float,
                  max_tokens: int, effort: str | None) -> dict:
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if effort:
        # Kimi: low|high|max; Qwen4: xhigh|high|low|none (router passthrough).
        payload["reasoning_effort"] = effort
    return payload


def chat_complete(payload: dict, *, endpoint: str, token: str | None,
                  timeout: float = 300, _opener=None) -> dict:
    """POST one chat completion; returns the parsed JSON response."""
    url = endpoint.rstrip("/") + "/chat/completions"
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, method="POST")
    req.add_header("Content-Type", "application/json")
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    opener = _opener or urllib.request.urlopen
    with opener(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def parse_response(resp: dict) -> tuple[str, str | None]:
    """(content, reasoning) from a chat-completions response. Reasoning lives
    in `reasoning_content` (Kimi) or `reasoning` (Qwen) message fields."""
    msg = resp["choices"][0]["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or None
    return content, (reasoning.strip() or None) if reasoning else None


def extract_code_block(text: str) -> str:
    m = re.search(r"```(?:rust)?(.*?)```", text, re.S)
    return (m.group(1) if m else text).strip()


def to_body(code: str, fn_name: str) -> str | None:
    """Teacher answer -> function body (text between the braces).

    Handles both full-function answers (signature present) and body-only
    answers. Brace matching is naive (ignores braces in strings/comments) —
    acceptable for these small functions; rustc verification is the real gate.
    """
    m = re.search(rf"\bfn\s+{re.escape(fn_name)}\s*\(", code)
    if m:
        brace = code.find("{", m.end())
        if brace < 0:
            return None
        depth = 0
        for i in range(brace, len(code)):
            if code[i] == "{":
                depth += 1
            elif code[i] == "}":
                depth -= 1
                if depth == 0:
                    return code[brace + 1:i].strip("\n")
        return None
    # Body-only answer: strip a possible outermost brace pair / leading junk.
    body = code.strip()
    if body.startswith("{") and body.endswith("}"):
        body = body[1:-1]
    return body.strip() or None


def fn_name_from_prompt(prompt: str) -> str:
    m = re.search(r"\bfn\s+([A-Za-z_][A-Za-z0-9_]*)", prompt)
    if not m:
        raise ValueError("no fn signature in problem prompt")
    return m.group(1)


def build_program(prompt: str, body: str, tests: str) -> str:
    head = prompt.split("todo!()")[0]
    return (head.rstrip() + "\n    " + body.strip() +
            "\n}\nfn main() {\n" + tests.strip() + "\n}\n")


def completed_function(prompt: str, body: str) -> str:
    """Full function text (signature head + body) for the SFT response."""
    head = prompt.split("todo!()")[0].rstrip()
    return f"{head}\n    {body.strip()}\n}}"


def score_program(program: str, timeout: int = 20) -> tuple[bool, str]:
    rustc = shutil.which("rustc")
    if rustc is None:
        return False, "rustc not found on PATH"
    with tempfile.TemporaryDirectory() as d:
        src = Path(d) / "main.rs"
        exe = Path(d) / "prog"
        src.write_text(program, encoding="utf-8")
        try:
            c = subprocess.run([rustc, "--edition", "2021", str(src), "-o", str(exe)],
                               capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return False, "compile timeout"
        if c.returncode != 0:
            tail = c.stderr.strip().splitlines()
            return False, "compile: " + (tail[-1][:200] if tail else "compile failed")
        try:
            r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return False, "timeout"
        return r.returncode == 0, (r.stderr.strip()[:200] if r.returncode else "pass")


def generate_records(problems: list[dict], *, model: str, k: int, temperature: float,
                     max_tokens: int, effort: str | None, endpoint: str,
                     token: str | None, keep_shortest: bool = False,
                     sleep_s: float = 0.0, scorer=score_program,
                     client=chat_complete, max_records: int = 0) -> tuple[list[dict], dict]:
    """max_records > 0: stop keeping after that many records (storage cap)."""
    kept: list[dict] = []
    stats: dict[str, dict] = {}
    for prob in problems:
        if max_records > 0 and len(kept) >= max_records:
            print(f"storage cap: reached --max-records={max_records}, stopping")
            break
        fn_name = fn_name_from_prompt(prob["prompt"])
        messages = build_messages(prob)
        passes: list[tuple[str, str | None]] = []  # (body, reasoning)
        seen: set[str] = set()
        errors: list[str] = []
        for _ in range(k):
            if sleep_s > 0:
                time.sleep(sleep_s)
            payload = build_payload(model, messages, temperature=temperature,
                                    max_tokens=max_tokens, effort=effort)
            try:
                resp = client(payload, endpoint=endpoint, token=token)
                content, reasoning = parse_response(resp)
            except Exception as e:  # HTTPError carries a useful body
                detail = ""
                if isinstance(e, urllib.error.HTTPError):
                    try:
                        detail = e.read().decode("utf-8", "replace")[:300]
                    except Exception:
                        pass
                errors.append(f"{type(e).__name__}: {e} {detail}".strip())
                continue
            body = to_body(extract_code_block(content), fn_name)
            if not body or body in seen:
                continue
            seen.add(body)
            ok, _why = scorer(build_program(prob["prompt"], body, prob["tests"]))
            if ok:
                passes.append((body, reasoning))
        chosen = passes
        if keep_shortest and passes:
            chosen = [min(passes, key=lambda br: len(br[0]))]
        for body, reasoning in chosen:
            kept.append({
                "prompt": prob["prompt"].strip(),
                "response": completed_function(prob["prompt"], body),
                "reasoning": reasoning,
                "source_problem": prob["id"],
                "teacher": model,
                "verified": True,
                "format": "chat",
            })
        stats[prob["id"]] = {"tried": len(seen), "passed": len(passes),
                             "kept": len(chosen), "errors": errors[:2]}
        print(f"{prob['id']:28} tried={len(seen)} passed={len(passes)} "
              f"kept={len(chosen)}" + (f" ERR {errors[0][:120]}" if errors else ""),
              flush=True)
    return kept, stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--teacher", default="kimi",
                   help="kimi | qwen4 | <any model id for the endpoint>")
    p.add_argument("--endpoint", default="https://router.huggingface.co/v1")
    p.add_argument("--token", default=None,
                   help="API token (default: $HF_TOKEN or $HUGGING_FACE_HUB_TOKEN)")
    p.add_argument("--problems", default="eval/code_problems.jsonl")
    p.add_argument("--out", required=True)
    p.add_argument("--k", type=int, default=2, help="samples per problem")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--max-tokens", type=int, default=2048)
    p.add_argument("--effort", default=None,
                   help="reasoning effort passthrough (kimi: low/high/max; qwen4: xhigh/high/low/none)")
    p.add_argument("--keep-shortest", action="store_true")
    p.add_argument("--limit", type=int, default=None, help="only first N problems (smoke)")
    p.add_argument("--sleep", type=float, default=0.0, help="seconds between requests")
    p.add_argument("--max-records", type=int, default=0,
                   help="storage cap: stop after keeping this many records (0 = no cap)")
    p.add_argument("--max-output-mb", type=float, default=1024,
                   help="storage cap: stop writing past this output size in MB (default 1024)")
    p.add_argument("--dry-run", action="store_true",
                   help="print the first request payload and exit (no network/token)")
    args = p.parse_args()

    model = TEACHERS.get(args.teacher, args.teacher)
    problems = [json.loads(l) for l in Path(args.problems).read_text().splitlines() if l.strip()]
    if args.limit:
        problems = problems[:args.limit]

    if args.dry_run:
        payload = build_payload(model, build_messages(problems[0]),
                                temperature=args.temperature,
                                max_tokens=args.max_tokens, effort=args.effort)
        print(json.dumps(payload, indent=2))
        return

    token = (args.token or os.environ.get("HF_TOKEN")
             or os.environ.get("HUGGING_FACE_HUB_TOKEN"))
    if not token and "huggingface.co" in args.endpoint:
        raise SystemExit(
            "No HF token found. Create one at https://huggingface.co/settings/tokens "
            "(read access is enough) and run with HF_TOKEN=hf_... — or serve a model "
            "locally and pass --endpoint http://localhost:<port>/v1.")

    kept, stats = generate_records(
        problems, model=model, k=args.k, temperature=args.temperature,
        max_tokens=args.max_tokens, effort=args.effort, endpoint=args.endpoint,
        token=token, keep_shortest=args.keep_shortest, sleep_s=args.sleep,
        max_records=args.max_records)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cap_bytes = int(args.max_output_mb * 1e6) if args.max_output_mb > 0 else None
    written = 0
    with open(out, "w", encoding="utf-8") as f:
        for rec in kept:
            line = json.dumps(rec) + "\n"
            if cap_bytes is not None and written + len(line.encode()) > cap_bytes:
                print(f"storage cap: --max-output-mb={args.max_output_mb:g} reached, "
                      f"truncating output at {written/1e6:.1f}MB")
                break
            f.write(line)
            written += len(line.encode())
    total_tried = sum(s["tried"] for s in stats.values())
    total_passed = sum(s["passed"] for s in stats.values())
    print(f"\nkept {len(kept)} verified completions ({total_passed}/{total_tried} "
          f"unique tries passed) -> {out}")
    print("next: train the student with oxlm.sft on this file (see scripts/gen_teacher_data.py header)")


if __name__ == "__main__":
    main()
