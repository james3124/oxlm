#!/usr/bin/env python3
"""Decontamination: find corpus docs containing eval-problem n-grams.

Tokenizes eval problems (eval/code_problems.jsonl: prompt+tests) and corpus
documents into word/punctuation tokens, hashes every word n-gram of the
problems, then streams the corpus docs (via manifest byte offsets) keeping
only docs that share NO n-gram with any problem. Whitespace differences are
normalized away by tokenization; code changes beyond an n-gram window are not.

Outputs: <out>.jsonl (one record per contaminated doc, for pack_corpus
--exclude-list) and a printed per-problem hit report.

  python3 scripts/decontaminate.py --corpus-dir data/code_corpus_dedup \
      --eval eval/code_problems.jsonl --out data/code_corpus_dedup/contaminated.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[^\w\s]")


def tokens_of(text: str) -> list[str]:
    return TOKEN_RE.findall(text)


def ngram_hashes(tokens: list[str], n: int) -> set[int]:
    return {hash(tuple(tokens[i:i + n])) for i in range(len(tokens) - n + 1)}


def load_eval_ngrams(eval_path: Path, n: int = 10):
    """Return (hash -> set(problem_id), {problem_id: ngram_count})."""
    index: dict[int, set[str]] = defaultdict(set)
    sizes: dict[str, int] = {}
    for line in Path(eval_path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        prob = json.loads(line)
        toks = tokens_of(prob.get("prompt", "") + "\n" + prob.get("tests", ""))
        hashes = ngram_hashes(toks, n)
        sizes[prob["id"]] = len(hashes)
        for h in hashes:
            index[h].add(prob["id"])
    return index, sizes


def find_contaminated(corpus_dir: Path, eval_path: Path, n: int = 10):
    """Stream docs via manifest offsets; return (contaminated_records, hits_per_problem)."""
    index, _sizes = load_eval_ngrams(eval_path, n)
    corpus_dir = Path(corpus_dir)
    manifest = [json.loads(l) for l in
                (corpus_dir / "manifest.jsonl").read_text().splitlines() if l.strip()]
    by_source: dict[str, bytes] = {}
    contaminated: list[dict] = []
    hits: Counter = Counter()
    for rec in manifest:
        src = rec["source"]
        if src not in by_source:
            by_source[src] = (corpus_dir / f"{src}.txt").read_bytes()
        raw = by_source[src][rec["offset"]: rec["offset"] + rec["length"]]
        toks = tokens_of(raw.decode("utf-8", errors="replace"))
        matched: dict[str, int] = defaultdict(int)
        for i in range(len(toks) - n + 1):
            pids = index.get(hash(tuple(toks[i:i + n])))
            if pids:
                for pid in pids:
                    matched[pid] += 1
        if matched:
            for pid in matched:
                hits[pid] += 1
            contaminated.append({
                "source": src, "path": rec["path"], "sha256": rec.get("sha256"),
                "problems": sorted(matched), "ngram_hits": dict(matched),
            })
    return contaminated, hits


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--corpus-dir", default="data/code_corpus_dedup")
    p.add_argument("--eval", default="eval/code_problems.jsonl")
    p.add_argument("--out", default=None, help="default: <corpus-dir>/contaminated.jsonl")
    p.add_argument("--n", type=int, default=10)
    args = p.parse_args()

    contaminated, hits = find_contaminated(Path(args.corpus_dir), Path(args.eval), n=args.n)
    out = Path(args.out) if args.out else Path(args.corpus_dir) / "contaminated.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        for rec in contaminated:
            f.write(json.dumps(rec) + "\n")
    problems = [json.loads(l)["id"] for l in Path(args.eval).read_text().splitlines() if l.strip()]
    print(f"eval problems: {len(problems)} (n={args.n})")
    print(f"contaminated docs: {len(contaminated)} -> {out}")
    for pid in problems:
        print(f"  {pid:28} docs={hits.get(pid, 0)}")
    clean = [pid for pid in problems if hits.get(pid, 0) == 0]
    print(f"problems with zero corpus hits: {len(clean)}/{len(problems)}")
    for rec in contaminated[:10]:
        print(f"  DROP {rec['path']} (problems={rec['problems']})")


if __name__ == "__main__":
    main()
