#!/usr/bin/env python3
"""Corpus statistics report (Phase 3 acceptance check, like the tinyshakespeare review).

  python3 scripts/corpus_stats.py data/code_corpus/cargo_rs.txt \
      data/code_corpus/rustdoc_src.txt data/code_corpus/rust_docs.txt
"""
import argparse
import re
import sys
from collections import Counter
from pathlib import Path


def stats_for(path: Path) -> dict:
    raw = path.read_bytes()
    text = raw.decode("utf-8", errors="replace")
    lines = text.splitlines()
    words = re.findall(r"\S+", text)
    chars = Counter(text)
    return {
        "bytes": len(raw),
        "chars": len(text),
        "lines": len(lines),
        "words": len(words),
        "unique_chars": len(chars),
        "charset": "".join(sorted(chars)),
        "digits": sum(c.isdigit() for c in text),
        "avg_line_len": (sum(len(l) for l in lines) / len(lines)) if lines else 0,
        "max_line_len": max((len(l) for l in lines), default=0),
        "blank_line_frac": (sum(1 for l in lines if not l.strip()) / len(lines)) if lines else 0,
        "unique_lines": len(set(lines)),
        "top_chars": chars.most_common(8),
        "top_words": Counter(words).most_common(8),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("files", nargs="+")
    args = p.parse_args()
    for f in args.files:
        s = stats_for(Path(f))
        print(f"\n== {f} ==")
        print(f"bytes={s['bytes']:,} chars={s['chars']:,} lines={s['lines']:,} words={s['words']:,}")
        print(f"unique_chars={s['unique_chars']} digits={s['digits']:,}")
        print(f"charset={s['charset']!r}")
        print(f"avg_line_len={s['avg_line_len']:.1f} max_line_len={s['max_line_len']} "
              f"blank={s['blank_line_frac']:.1%} unique_lines={s['unique_lines']:,}")
        print(f"top_chars={s['top_chars']}")
        print(f"top_words={s['top_words']}")


if __name__ == "__main__":
    main()
