#!/usr/bin/env python3
"""Download a Hugging Face dataset for in-kernel preprocessing (Kaggle).

The Vyber07/cyber-security repo is gated (~11.7 GB with many name-level
duplicates; 192 unique .json/.jsonl files ≈ 4.1 GB). This script:
  1. lists the repo tree (authenticated),
  2. collapses duplicate basenames (`cat__file.json`, `file__dup1.json` ...),
  3. skips single files above --max-file-mb when a cap is set,
  4. fills --max-total-mb smallest-first when a total cap is set; a cap of
     0 means unlimited, so `--max-total-mb 0 --max-file-mb 0` selects every
     unique file,
  5. downloads the selection with the bearer token.

Gated repos need a token from an account that accepted the dataset terms:
  export HF_TOKEN=hf_...          # or save to ~/.cache/huggingface/token
  python scripts/hf_download.py --repo Vyber07/cyber-security \
      --out /kaggle/working/hf_cybersec --max-total-mb 0 --max-file-mb 0

Then (no size cap — full corpus):
  python scripts/hf_to_corpus.py --in-dir /kaggle/working/hf_cybersec \
      --out-dir /kaggle/working/cyber_corpus --source cyber --max-mb 0
  python scripts/pack_corpus.py --corpus-dir /kaggle/working/cyber_corpus \
      --tokenizer oxlm/data/code_bpe_v2_16k.json \
      --out /kaggle/working/cyber_corpus/cyber_pack --shuffle-docs --workers 4
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

HF_API = "https://huggingface.co/api/datasets"
HF_RESOLVE = "https://huggingface.co/datasets"
DATA_SUFFIXES = (".json", ".jsonl")


def _token_from_env() -> str:
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if tok:
        return tok.strip()
    for p in (Path.home() / ".cache/huggingface/token",
              Path.home() / ".huggingface/token"):
        if p.is_file():
            return p.read_text().strip()
    return ""


def normalize_key(path: str) -> str:
    """Collapse `cat__name.json`, `name__dup1.json`, nested copies to one key."""
    base = path.rsplit("/", 1)[-1]
    stem, _, ext = base.rpartition(".")
    if not stem:  # no extension
        stem, ext = base, ""
    stem = re.sub(r"__dup\d+$", "", stem)
    for _ in range(2):  # tolerate double category prefixes
        stem = re.sub(r"^[a-z0-9][a-z0-9-]*__", "", stem)
    return (stem + ("." + ext if ext else "")).lower()


def select_files(tree: list, max_total_mb: float, max_file_mb: float) -> list:
    """Pick a deduplicated, size-bounded subset from a HF tree listing.

    A cap of 0 (or less) means unlimited, so `0, 0` selects every unique file.
    """
    files = [x for x in tree
             if x.get("type") == "file"
             and x.get("path", "").endswith(DATA_SUFFIXES)
             and (x.get("size") or 0) > 0]
    groups: dict[str, list] = {}
    for f in files:
        groups.setdefault(normalize_key(f["path"]), []).append(f)
    # One file per normalized group: prefer non-dup names, then the shortest
    # (least-prefixed) path.
    chosen = [min(g, key=lambda f: ("__dup" in f["path"], len(f["path"]), f["path"]))
              for g in groups.values()]
    max_total = max_total_mb * 1e6 if max_total_mb and max_total_mb > 0 else None
    max_file = max_file_mb * 1e6 if max_file_mb and max_file_mb > 0 else None
    # Diversity first: small files, then larger ones, all within the file cap.
    candidates = sorted((c for c in chosen
                         if max_file is None or c["size"] <= max_file),
                        key=lambda f: (f["size"], f["path"]))
    selected, total = [], 0
    for f in candidates:
        if max_total is not None and total + f["size"] > max_total:
            continue
        selected.append(f)
        total += f["size"]
    return sorted(selected, key=lambda f: f["path"])


def _get(url: str, token: str, timeout: int = 120) -> bytes:
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}",
                                               "User-Agent": "oxlm-hf-download/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def list_tree(repo: str, token: str, revision: str = "main") -> list:
    url = f"{HF_API}/{repo}/tree/{urllib.parse.quote(revision)}?recursive=true"
    return json.loads(_get(url, token))


def download_file(repo: str, item: dict, out_dir: Path, token: str,
                  revision: str = "main", retries: int = 3) -> int:
    dest = out_dir / item["path"]
    if dest.is_file() and dest.stat().st_size == item["size"]:
        return 0
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = (f"{HF_RESOLVE}/{repo}/resolve/{urllib.parse.quote(revision)}/"
           f"{urllib.parse.quote(item['path'])}")
    for attempt in range(1, retries + 1):
        tmp = dest.with_name(dest.name + ".part")
        try:
            req = urllib.request.Request(
                url, headers={"Authorization": f"Bearer {token}",
                              "User-Agent": "oxlm-hf-download/1.0"})
            got = 0
            with urllib.request.urlopen(req, timeout=600) as r, open(tmp, "wb") as f:
                while True:
                    chunk = r.read(8 << 20)  # stream: multi-GB files stay off RAM
                    if not chunk:
                        break
                    f.write(chunk)
                    got += len(chunk)
            if got != item["size"]:
                raise IOError(f"size mismatch: got {got} want {item['size']}")
            tmp.replace(dest)
            return got
        except Exception as exc:  # noqa: BLE001 - retry any transport error
            tmp.unlink(missing_ok=True)
            if attempt == retries:
                raise
            print(f"  retry {attempt}/{retries} {item['path']}: {exc}", flush=True)
            time.sleep(2 * attempt)
    return 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", default="Vyber07/cyber-security")
    ap.add_argument("--out", required=True, help="local download directory")
    ap.add_argument("--revision", default="main")
    ap.add_argument("--max-total-mb", type=float, default=1200)
    ap.add_argument("--max-file-mb", type=float, default=500)
    ap.add_argument("--token-env", default="HF_TOKEN")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    token = os.environ.get(args.token_env) or _token_from_env()
    if not token:
        sys.exit("no HF token: export HF_TOKEN=... (gated repo) ")
    out = Path(args.out)
    tree = list_tree(args.repo, token, args.revision)
    sel = select_files(tree, args.max_total_mb, args.max_file_mb)
    total = sum(x["size"] for x in sel)
    print(f"selected {len(sel)} files, {total / 1e6:.1f} MB "
          f"(caps: {args.max_total_mb:.0f} MB total, {args.max_file_mb:.0f} MB/file)")
    if args.dry_run:
        for x in sel:
            print(f"  {x['size'] / 1e6:8.2f} MB  {x['path']}")
        return
    done = 0
    for i, item in enumerate(sel, 1):
        n = download_file(args.repo, item, out, token, args.revision)
        done += n
        print(f"[{i}/{len(sel)}] {item['path']} ({n / 1e6:.2f} MB, "
              f"total {done / 1e6:.1f} MB)", flush=True)
    print(f"downloaded {done / 1e6:.1f} MB -> {out}")


if __name__ == "__main__":
    main()
