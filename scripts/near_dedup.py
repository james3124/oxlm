#!/usr/bin/env python3
"""MinHash-style near-dedup for a built corpus (Phase 3, step 2).

Reads a corpus dir from build_rust_corpus.py (manifest.jsonl with byte
offsets into <source>.txt) and drops near-duplicate documents:

- Shingles: normalized non-empty lines, hashed with blake2b-64 (cached per
  unique line — code corpora repeat lines heavily).
- Sketch: bottom-k smallest shingle hashes (k=64 default) — the standard
  KMV/bottom-k MinHash estimator; Jaccard estimated from the bottom-k
  hashes of the union.
- Greedy keep-first in manifest order: a doc is dropped if its estimated
  Jaccard with any already-kept doc sharing a sketch hash is >= threshold.

Output: <out>/<source>.txt (kept docs rejoined), manifest.jsonl (with fresh
offsets), stats.json. Pure stdlib.

  python3 scripts/near_dedup.py --corpus-dir data/code_corpus \
      --out-dir data/code_corpus_dedup --threshold 0.8
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path


def line_hashes(text: str, cache: dict) -> set[int]:
    out = set()
    for ln in text.splitlines():
        s = ln.strip()
        if not s:
            continue
        h = cache.get(s)
        if h is None:
            h = int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest(), "little")
            cache[s] = h
        out.add(h)
    return out


def bottom_k(hashes: set[int], k: int) -> set[int]:
    if len(hashes) <= k:
        return set(hashes)
    return set(sorted(hashes)[:k])


def estimate_jaccard(a: set[int], b: set[int], k: int) -> float:
    if not a or not b:
        return 0.0
    union = a | b
    if len(union) <= k:
        return len(a & b) / len(union)
    bottom = sorted(union)[:k]
    inter = sum(1 for h in bottom if h in a and h in b)
    return inter / k


def dedup_corpus(corpus_dir: Path, out_dir: Path, k: int = 64,
                 threshold: float = 0.8) -> dict:
    manifest = [json.loads(l) for l in (corpus_dir / "manifest.jsonl").read_text().splitlines() if l.strip()]
    # Group byte slices per source file, preserving manifest order globally
    # (greedy keep-first must compare across sources too: a doc page and a
    # source file can duplicate each other).
    by_source_bytes: dict[str, bytes] = {}
    for src in {m["source"] for m in manifest}:
        by_source_bytes[src] = (corpus_dir / f"{src}.txt").read_bytes()

    cache: dict = {}
    sketches: list[set[int]] = []
    texts: list[str] = []
    for m in manifest:
        raw = by_source_bytes[m["source"]][m["offset"]: m["offset"] + m["length"]]
        text = raw.decode("utf-8", errors="replace")
        texts.append(text)
        sketches.append(bottom_k(line_hashes(text, cache), k))

    kept: list[int] = []
    dropped: list[dict] = []
    index: dict[int, list[int]] = defaultdict(list)  # sketch hash -> kept doc idxs
    for idx, sk in enumerate(sketches):
        candidates: set[int] = set()
        for h in sk:
            candidates.update(index.get(h, ()))
        dup_of = None
        dup_sim = 0.0
        for c in candidates:
            sim = estimate_jaccard(sk, sketches[c], k)
            if sim >= threshold and sim > dup_sim:
                dup_of, dup_sim = c, sim
        if dup_of is None:
            kept.append(idx)
            for h in sk:
                index[h].append(idx)
        else:
            dropped.append({"index": idx, "dup_of": dup_of,
                            "path": manifest[idx]["path"],
                            "dup_path": manifest[dup_of]["path"],
                            "est_jaccard": round(dup_sim, 4)})

    out_dir.mkdir(parents=True, exist_ok=True)
    new_manifest: list[dict] = []
    per_source: dict[str, dict] = {m["source"]: {"kept": 0, "dropped": 0, "bytes_out": 0}
                                   for m in manifest}
    # Write per-source files in manifest order of kept docs.
    for src in per_source:
        kept_src = [i for i in kept if manifest[i]["source"] == src]
        chunks = [texts[i] for i in kept_src]
        body = "\n\n".join(chunks) + ("\n" if chunks else "")
        (out_dir / f"{src}.txt").write_text(body, encoding="utf-8")
        per_source[src]["kept"] = len(kept_src)
        per_source[src]["bytes_out"] = len(body.encode("utf-8"))
        offset = 0
        for i in kept_src:
            n = len(texts[i].encode("utf-8"))
            rec = dict(manifest[i])
            rec["offset"] = offset
            rec["length"] = n
            new_manifest.append(rec)
            offset += n + 2
    per_source_dropped = defaultdict(int)
    for d in dropped:
        per_source_dropped[manifest[d["index"]]["source"]] += 1
    for src, n in per_source_dropped.items():
        per_source[src]["dropped"] = n

    with open(out_dir / "manifest.jsonl", "w", encoding="utf-8") as f:
        for rec in new_manifest:
            f.write(json.dumps(rec) + "\n")
    stats = {"per_source": per_source, "total_docs_in": len(manifest),
             "total_kept": len(kept), "total_dropped": len(dropped),
             "k": k, "threshold": threshold,
             "dropped_examples": dropped[:20]}
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--corpus-dir", default="data/code_corpus")
    p.add_argument("--out-dir", default="data/code_corpus_dedup")
    p.add_argument("--k", type=int, default=64)
    p.add_argument("--threshold", type=float, default=0.8)
    args = p.parse_args()
    stats = dedup_corpus(Path(args.corpus_dir), Path(args.out_dir),
                         k=args.k, threshold=args.threshold)
    for src, s in stats["per_source"].items():
        print(f"{src:12} kept={s['kept']:6d} dropped={s['dropped']:5d} bytes={s['bytes_out']/1e6:.2f}MB")
    print(f"\nTOTAL: {stats['total_docs_in']:,} -> kept {stats['total_kept']:,}, "
          f"dropped {stats['total_dropped']:,} near-dups (k={args.k}, thr={args.threshold})")
    print(f"saved -> {args.out_dir} (manifest.jsonl + stats.json)")
    for d in stats["dropped_examples"][:5]:
        print(f"  drop {d['path']} ~= {d['dup_path']} (J~{d['est_jaccard']})")


if __name__ == "__main__":
    main()
