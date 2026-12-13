#!/usr/bin/env python3
"""Vocabulary-size sweep scored by bits-per-byte (TOKENIZER_DESIGN.md lever 3/7).

Trains tokenizers at several vocab sizes on a 90% line-split of the corpus,
evaluates intrinsically on the held-out 10% (bytes/token, fertility, Rényi
efficiency, never-emitted tokens), and optionally trains a tiny proxy GPT
per tokenizer (--proxy-steps) whose validation loss is converted to
**bits-per-byte** — the only fair cross-tokenizer quality metric:
    BPB = loss_nats_per_token / (bytes_per_token * ln 2)

  # Intrinsic only, v2 (fast):
  python3 scripts/vocab_sweep.py --input data/tinyshakespeare.txt \
      --vocab-sizes 1000,2000,4000,8000 --version 2

  # v3 at two sizes + 300-step proxy models scored in BPB:
  python3 scripts/vocab_sweep.py --input data/tinyshakespeare.txt \
      --vocab-sizes 2000,4000 --version 3 --proxy-steps 300

Writes tokenizer/sweep_results.json and prints a table. Proxy runs need
PyTorch (uses the .venv python if present); failures degrade to intrinsic.
"""
import argparse
import json
import math
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, ".")
from nexai.tokenizer_bpe import BPETokenizer
from nexai.tokenizer_v3 import BPETokenizerV3


def split_lines(text: str):
    lines = text.splitlines(True)
    train = "".join(l for i, l in enumerate(lines) if i % 10 != 9)
    val = "".join(l for i, l in enumerate(lines) if i % 10 == 9)
    return train, val


def renyi_efficiency(counts: Counter, alpha: float = 2.5) -> float:
    total = sum(counts.values())
    if total == 0 or len(counts) < 2:
        return 0.0
    s = sum((c / total) ** alpha for c in counts.values())
    h = math.log(s) / (1 - alpha)
    return h / math.log(len(counts))


def intrinsic(tok, val_text: str):
    ids = tok.encode(val_text)
    counts = Counter(ids)
    n_bytes = len(val_text.encode("utf-8"))
    words = max(len(re.findall(r"\S+", val_text)), 1)
    base = set(range(256 + len(tok.merges)))
    removed = getattr(tok, "removed_tokens", set()) or set()
    return {
        "val_tokens": len(ids),
        "bytes_per_token": n_bytes / max(len(ids), 1),
        "chars_per_token": len(val_text) / max(len(ids), 1),
        "fertility_tokens_per_word": len(ids) / words,
        "renyi_efficiency": renyi_efficiency(counts),
        "emitted_base_tokens": len([i for i in counts if i in base]),
        "never_emitted_active": len((base - removed) - set(counts)),
        "removed_holes": len(removed),
        "superwords": len(tok.superword_ids()) if hasattr(tok, "superword_ids") else 0,
    }


def proxy_bpb(tok_path: Path, input_path: str, steps: int, val_bytes_per_token: float):
    """Train tiny GPT with this tokenizer; return (val_loss, bpb) or (None, err)."""
    py = ".venv/bin/python" if Path(".venv/bin/python").exists() else sys.executable
    with tempfile.TemporaryDirectory() as d:
        ckpt = str(Path(d) / "m.pt")
        cmd = [py, "-m", "nexai.train", "--data", input_path, "--tokenizer", "bpe",
               "--tokenizer-path", str(tok_path), "--steps", str(steps),
               "--out", ckpt]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
        losses = re.findall(r"step\s+\d+ \| train ([\d.]+) \| val ([\d.]+)", r.stdout)
        if not losses:
            return None, (r.stderr or r.stdout)[-500:]
        val_loss = float(losses[-1][1])
        bpb = val_loss / (val_bytes_per_token * math.log(2))
        return (val_loss, bpb), None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", default="data/tinyshakespeare.txt")
    p.add_argument("--vocab-sizes", default="1000,2000,4000,8000")
    p.add_argument("--version", type=int, choices=[2, 3], default=2)
    p.add_argument("--picky-threshold", type=float, default=0.9)
    p.add_argument("--no-picky", action="store_true")
    p.add_argument("--no-superwords", action="store_true")
    p.add_argument("--stage1-fraction", type=float, default=0.7)
    p.add_argument("--min-frequency", type=int, default=2)
    p.add_argument("--proxy-steps", type=int, default=0,
                   help="if >0, train a tiny GPT per tokenizer and score bits-per-byte")
    p.add_argument("--out", default="tokenizer/sweep_results.json")
    p.add_argument("--keep-tokenizers", action="store_true",
                   help="save each tokenizer to tokenizer/sweep_v{V}_{size}.json")
    args = p.parse_args()

    text = Path(args.input).read_text(encoding="utf-8")
    train_text, val_text = split_lines(text)
    sizes = [int(s) for s in args.vocab_sizes.split(",") if s.strip()]
    print(f"corpus {args.input}: train {len(train_text):,} chars | held-out val {len(val_text):,} chars")
    print(f"version v{args.version} | sizes={sizes} | proxy_steps={args.proxy_steps}\n")

    rows = []
    for v in sizes:
        t0 = time.time()
        if args.version == 3:
            tok = BPETokenizerV3.train(
                train_text, vocab_size=v, min_frequency=args.min_frequency,
                picky_threshold=None if args.no_picky else args.picky_threshold,
                superwords=not args.no_superwords,
                stage1_fraction=args.stage1_fraction, verbose=False)
        else:
            tok = BPETokenizer.train(train_text, vocab_size=v,
                                     min_frequency=args.min_frequency, verbose=False)
        m = intrinsic(tok, val_text)
        row = {"vocab_size_target": v, "nominal_vocab": tok.vocab_size,
               "effective_vocab": getattr(tok, "effective_vocab_size", tok.vocab_size),
               "train_seconds": round(time.time() - t0, 1), **m}
        print(f"V={v:6d} ({row['train_seconds']:5.1f}s) {m['bytes_per_token']:.2f} B/tok "
              f"fert={m['fertility_tokens_per_word']:.2f} renyi={m['renyi_efficiency']:.3f} "
              f"never={m['never_emitted_active']} holes={m['removed_holes']} super={m['superwords']}")

        if args.proxy_steps > 0:
            tok_path = Path(f"tokenizer/sweep_v{args.version}_{v}.json") if args.keep_tokenizers \
                else Path(tempfile.gettempdir()) / f"sweep_v{args.version}_{v}.json"
            tok.save(tok_path)
            got, err = proxy_bpb(tok_path, args.input, args.proxy_steps, m["bytes_per_token"])
            if got:
                row["proxy_val_loss"], row["proxy_bits_per_byte"] = got
                print(f"         proxy {args.proxy_steps} steps: val loss {got[0]:.4f} "
                      f"-> {got[1]:.4f} bits/byte")
            else:
                row["proxy_error"] = err
                print(f"         proxy FAILED: {err.strip().splitlines()[-1] if err.strip() else '?'}")
        rows.append(row)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"input": args.input, "version": args.version,
                               "proxy_steps": args.proxy_steps, "rows": rows}, indent=2))
    print(f"\nsaved -> {out}")

    print("\n| target V | eff V | B/tok | fertility | Rényi | " +
          ("proxy BPB |" if args.proxy_steps else ""))
    for r in rows:
        line = (f"| {r['vocab_size_target']} | {r['effective_vocab']} | "
                f"{r['bytes_per_token']:.3f} | {r['fertility_tokens_per_word']:.3f} | "
                f"{r['renyi_efficiency']:.3f} |")
        if args.proxy_steps:
            line += f" {r.get('proxy_bits_per_byte', float('nan')):.4f} |"
        print(line)


if __name__ == "__main__":
    main()
