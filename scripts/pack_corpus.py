#!/usr/bin/env python3
"""Pack a built+deduped corpus into binary token shards for training.

Reads <corpus-dir>/manifest.jsonl (doc byte offsets into <source>.txt),
tokenizes each document with the given tokenizer file, appends the EOS id
after every doc, and writes fixed-size shards of uint16 (or uint32 for
vocab >= 65535) token ids plus a .meta.json sidecar.

  python3 scripts/pack_corpus.py --corpus-dir data/code_corpus_dedup \
      --tokenizer tokenizer/code_bpe_v2_16k.json --out data/code_corpus_dedup/pack

Outputs: pack-00000.bin, pack-00001.bin, ..., pack.meta.json
Verify:  python3 scripts/pack_corpus.py --verify data/code_corpus_dedup/pack.meta.json
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import struct
import sys
from array import array
from pathlib import Path

sys.path.insert(0, ".")
from build_rust_corpus import deterministic_order
from oxlm.tokenizers import load_tokenizer_file

_WORKER: dict = {}


def _init_worker(tokenizer_path: str, eos: int, dtype_code: str) -> None:
    _WORKER["tok"] = load_tokenizer_file(Path(tokenizer_path))
    _WORKER["eos"] = eos
    _WORKER["dtype"] = dtype_code


def _encode_task(raw: bytes) -> array:
    ids = _WORKER["tok"].encode(raw.decode("utf-8", errors="replace"))
    ids.append(_WORKER["eos"])
    out = array(_WORKER["dtype"])
    out.fromlist(ids)
    return out


def pack_corpus(corpus_dir: Path, tokenizer_path: Path, out_prefix: Path,
                shard_tokens: int = 4_000_000, exclude_paths: set | None = None,
                shuffle: bool = False, workers: int = 1) -> dict:
    tok = load_tokenizer_file(tokenizer_path)
    eos = tok.special_to_id["<|eos|>"]
    dtype_code = "H" if tok.vocab_size < 65535 else "I"
    manifest = [json.loads(l) for l in
                (corpus_dir / "manifest.jsonl").read_text().splitlines() if l.strip()]
    if shuffle:
        # Deterministic doc order across sources, so a last-10% val split is
        # a mix of cargo/src/docs instead of docs-only (builder groups by source).
        manifest = deterministic_order(
            manifest, key=lambda r: (r.get("sha256", ""), r["path"]))
    excluded = 0
    if exclude_paths:
        kept = [m for m in manifest if (m["source"], m["path"]) not in exclude_paths]
        excluded = len(manifest) - len(kept)
        manifest = kept

    # Read documents on demand instead of loading every source .txt: the full
    # cyber corpus is multi-GB and must not be duplicated into each worker.
    handles: dict[str, object] = {}

    def doc_bytes(rec: dict) -> bytes:
        src = rec["source"]
        h = handles.get(src)
        if h is None:
            h = open(corpus_dir / f"{src}.txt", "rb")
            handles[src] = h
        h.seek(rec["offset"])
        return h.read(rec["length"])

    files: list[str] = []
    buf = array(dtype_code)
    total_tokens = 0

    def flush():
        nonlocal buf
        if not buf:
            return
        name = f"{out_prefix.name}-{len(files):05d}.bin"
        (out_prefix.parent / name).write_bytes(buf.tobytes())
        files.append(name)
        buf = array(dtype_code)

    def tasks():
        for rec in manifest:
            raw = doc_bytes(rec)
            if workers > 1:
                yield raw
            else:
                ids = tok.encode(raw.decode("utf-8", errors="replace"))
                ids.append(eos)
                arr = array(dtype_code)
                arr.fromlist(ids)
                yield arr

    pool = None
    ok = False
    try:
        if workers > 1:
            methods = mp.get_all_start_methods()
            ctx = mp.get_context("fork") if "fork" in methods else mp.get_context()
            pool = ctx.Pool(workers, initializer=_init_worker,
                            initargs=(str(tokenizer_path), eos, dtype_code))
            encoded = pool.imap(_encode_task, tasks(), chunksize=8)
        else:
            encoded = tasks()
        for arr in encoded:
            buf.extend(arr)
            total_tokens += len(arr)
            if len(buf) >= shard_tokens:
                # Split exactly at shard boundary would cut a doc; fine for
                # training (we slice windows across the whole stream anyway in
                # the packed layout) — but keep it simple: flush whole buffer.
                flush()
        ok = True
    finally:
        if pool is not None:
            if ok:
                pool.close()
            else:
                pool.terminate()
            pool.join()
        for h in handles.values():
            h.close()
    flush()

    meta = {
        "files": files,
        "tokens": total_tokens,
        "docs": len(manifest),
        "vocab_size": tok.vocab_size,
        "dtype": "uint16" if dtype_code == "H" else "uint32",
        "eos_id": eos,
        "tokenizer": Path(tokenizer_path).name,
        "excluded_docs": excluded,
        "shuffled": shuffle,
    }
    meta_path = out_prefix.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def verify(meta_path: Path) -> dict:
    meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
    code = "H" if meta["dtype"] == "uint16" else "I"
    total = 0
    for f in meta["files"]:
        data = (meta_path.parent / f).read_bytes()
        assert len(data) % struct.calcsize(code) == 0, f"{f} misaligned for {code}"
        total += len(data) // struct.calcsize(code)
    assert total == meta["tokens"], f"{total} != meta tokens {meta['tokens']}"
    return meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--corpus-dir", default="data/code_corpus_dedup")
    p.add_argument("--tokenizer", default=None)
    p.add_argument("--out", default=None, help="shard prefix (default: <corpus-dir>/pack)")
    p.add_argument("--shard-tokens", type=int, default=4_000_000)
    p.add_argument("--exclude-list", default=None,
                   help="contaminated.jsonl from decontaminate.py: skip these (source,path) docs")
    p.add_argument("--shuffle-docs", action="store_true",
                   help="deterministic shuffle of doc order across sources")
    p.add_argument("--workers", type=int, default=1,
                   help="parallel encode processes (Kaggle: 4)")
    p.add_argument("--verify", default=None, help="verify a .meta.json and exit")
    args = p.parse_args()
    if args.verify:
        meta = verify(Path(args.verify))
        print(f"OK: {meta['tokens']:,} tokens in {len(meta['files'])} shards, "
              f"{meta['docs']:,} docs, vocab={meta['vocab_size']}")
        return
    if not args.tokenizer:
        p.error("--tokenizer is required unless --verify is given")
    out_prefix = Path(args.out) if args.out else Path(args.corpus_dir) / "pack"
    exclude_paths = None
    if args.exclude_list:
        exclude_paths = {(r["source"], r["path"]) for r in
                         (json.loads(l) for l in Path(args.exclude_list).read_text().splitlines() if l.strip())}
    meta = pack_corpus(Path(args.corpus_dir), Path(args.tokenizer), out_prefix,
                       shard_tokens=args.shard_tokens, exclude_paths=exclude_paths,
                       shuffle=args.shuffle_docs, workers=max(1, args.workers))
    print(f"packed {meta['docs']:,} docs -> {meta['tokens']:,} tokens "
          f"({len(meta['files'])} shards, {meta['dtype']})")
    print(f"meta -> {out_prefix.with_suffix('.meta.json')}")


if __name__ == "__main__":
    main()
