# Phase 3 — Rust Code Corpus (MVP slice built)

Local sources only (no downloads): `scripts/build_rust_corpus.py` → `data/code_corpus/`
(`cargo_rs.txt`, `rustdoc_src.txt`, `rust_docs.txt`, `manifest.jsonl`, `stats.json`).

## Sources (918MB of rustup docs on disk; 62,204 HTML files)

| Source | What | Extraction |
|---|---|---|
| `cargo_rs` | `~/.cargo/registry/src/**/*.rs` (24,923 files) | raw `.rs`, Cargo.toml **license filter** (permissive only: MIT/Apache/BSD/…; GPL-family/no-license skipped), **per-crate byte cap** (default 300KB) so generated bindings (`windows-*`, `linux-raw-sys`) can't dominate |
| `rustdoc_src` | `<docs>/src/**/*.rs.html` (std/core/alloc source views) | HTMLParser over `<pre>`, rustdoc line-number anchors stripped — clean stdlib `.rs` |
| `rust_docs` | mdBook: Book (current edition only), Reference, Rust by Example, Nomicon, Cargo book, edition-guide | `<main>` text + verbatim `<pre>` code; nav/sidebar/scripts dropped; `print.html`/SUMMARY/toc and translation appendices excluded |

No `rust-src` component installed (that's where clean stdlib `.rs` would live) — rustdoc `src/` HTML is the substitute and extracts cleanly.

## Ordering, dedup, provenance

- **Deterministic hash-shuffle** (`sha256(path)`) within each source before quota-filling — unbiased crate/topic mix, identical output every run (alphabetical order filled quotas with `a*` crates only; fixed).
- **Exact dedup** by SHA-256 of normalized content; blank-line runs collapsed to ≤1.
- **Manifest** (`manifest.jsonl`): one record per kept doc — source, path, sha256, bytes. License filtering is per-crate from its `Cargo.toml`.

## Slice v1 (shuffled rebuild, quotas 8/4/3MB → 14.45MB, 1,080 docs)

| Source | Docs | MB | Notes |
|---|---|---|---|
| cargo_rs | 317 (171 distinct crates) | 7.62 | top: windows 17 files, tokio/rustix 7–8; dup=1, small=32, license skipped=12 files |
| rustdoc_src | 60 | 3.83 | large std files, avg 64KB/doc |
| rust_docs | 703 | 2.99 | rust-by-example 457, book 93, reference 62, cargo 40, nomicon 27, edition-guide 24; dup=10, small=80 |

Corpus stats (`scripts/corpus_stats.py`): cargo 154 unique chars (full code ASCII + comment unicode), 292k digits, avg line 39 chars; rustdoc_src 109 chars; rust_docs 2,044 unique chars (unicode examples/diagrams in docs — byte-BPE handles it; consider it when training the production tokenizer: docs are ~20% of mix).

Tests: `tests/test_build_rust_corpus.py` (8 tests, pure stdlib).

## Known caveats

- **Generated bindings** (`windows-*`, `linux-raw-sys`, `ring` assembly tables) are real but low-diversity tokens; per-crate cap mitigates, an `@generated` file filter is a future refinement.
- **Near-dedup (MinHash) not yet implemented** — vendored/forked crates and copied boilerplate survive exact dedup. Required before any serious pretrain (full Phase 3 spec).
- **Disk is nearly full** (1.5GB free at slice time): a full default build (40/20/20MB quotas ≈ 80MB) fits, but multi-GB pretrain corpora do not fit on this device — plan cloud/GPU-box storage for scale runs.
- Slice is a *testbed* (pipeline + tokenizer experiments), not a pretrain mix.

## Status update (full build + dedup + code tokenizer v1)

- **Full build done** (40/20/20MB quotas): 5,482 docs, 65.7MB → near-dedup (bottom-k MinHash, k=64, J≥0.8) dropped 208 docs (cargo 73 — mostly per-arch `linux-raw-sys` copies; docs 133; rustdoc_src 2) → `data/code_corpus_dedup/` 5,274 docs, ~63MB.
- **Near-dedup caveat:** greedy keep-first in manifest order; threshold 0.8 on estimated Jaccard.
- **Code tokenizer v1 trained:** v2 BPE 8k vocab on a 3MB sample (1.5MB cargo + 1MB rustdoc_src + 0.5MB docs, hash-ordered) in 21s with the memory-safe heap trainer (batched pushes + periodic heap rebuild — the original per-update-push heap OOM-killed the 3.7GB device on an 11MB sample). In-sample 3.49 chars/token; **held-out code 2.68–3.12 chars/token vs Shakespeare tokenizer's 1.47–1.57** (~2× fewer tokens). Bundled in the package at `nexai/data/code_bpe_v2_8k.json` (bundled default).

## Status update 2 (16k tokenizer + packing + trainer support)

- **Code tokenizer 16k trained** (v2 BPE, 15MB sample, 90s): in-sample 3.61 chars/token; **held-out** cargo 3.45 / rustdoc_src 2.93 / rust_docs 3.45 chars/token vs 8k's 3.17/2.67/3.05 and Shakespeare-4k's 1.56/1.49/1.71. Bundled as package default (`nexai/data/code_bpe_v2_16k.json`).
- **Packed:** `data/code_corpus_dedup/pack-*.bin` via `scripts/pack_corpus.py` — 5,274 docs → **18,464,768 tokens**, 5 uint16 shards (~36MB), EOS after every doc, verify passes.
- **`train.py` now supports** `--data-bin <pack.meta.json>` (vocab-checked against `--tokenizer-path`), `--threads N`, and `--save-every N` periodic checkpointing. Smoke-verified: 2 steps on packed data, loss 9.72→9.62, checkpoints at steps 1 and 2.
- **Model-sizing warning:** at d_embd=128, vocab-16k embeddings are 2.05M of the 2.89M total params (71%). Before a real code pretrain, widen d_embd (384–512+) or drop vocab — don't train the toy width with a 16k vocab.

## Next in Phase 3

1. Decontaminate against code eval sets (HumanEval-style problems written by us) — n-gram overlap filter vs the packed corpus, before any eval numbers are trusted.
2. V3 (picky+superwords) code tokenizer variant; compare held-out chars/token + proxy BPB vs v2-16k. (V3 trainer needs the same heap treatment as v2 before it can eat 15MB.)
3. Decide first code-pretrain config (params/context/tokens within disk+CPU/cloud budget) using the packed stream; add doc-boundary-aware packing shuffle (current pack order groups by source, so the last-10% val split is docs-only).
