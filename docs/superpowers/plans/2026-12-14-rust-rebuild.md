# Rust Rebuild (OxLM → Rust, Full Parity) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Rebuild OxLM entirely in Rust (workspace + `oxlm` CLI binary) with full parity to the frozen Python implementation: byte-level BPE tokenizers v2/v3 (JSON-compatible with every `tokenizer/*.json`), the from-scratch GPT with all architecture variants (MHA/GQA/MLA/SSA/DSA/hybrid-KDA, MoE incl. latent+quantile, MTP, RMSNorm/RoPE/SwiGLU/SiTU, AttnRes, n-gram embeddings, QK-norm), pretrain/SFT/GRPO/rejection-sampling/distillation training loops, and all data-pipeline scripts (Rust corpus build, near-dedup, decontamination, pack, vocab sweep, audit, HF export, teacher-data generation).

**Architecture:** Cargo workspace under `crates/` (tokenizer / model / data / train libraries + one `oxlm` binary whose subcommands mirror the Python entry points 1:1, flags included). Model/training on **candle** (`candle-core`/`candle-nn` 0.11.x, CPU-first; CUDA via candle features); tokenizers are stdlib+-serde only (no candle) so `oxlm` tokenizer tools stay dependency-light. Python package is **frozen** and used only as the test oracle: Rust unit tests assert against expected values generated from Python, and cross-checks load identical weights in both implementations and allclose-compare logits. Rust checkpoints are safetensors + a JSON sidecar (config/tokenizer/step/best_val/optimizer state); a new, standalone Python bridge script (existing Python files untouched) converts legacy `.pt` checkpoints to that format for loading.

**Tech Stack:** Rust 1.100.0 (installed via rustup), candle-core/candle-nn 0.11.1, safetensors, serde/serde_json, clap 4 (derive), fancy-regex 0.2x (lookahead-capable; the v2 pre-tokenizer pattern contains `(?!\S)` which `regex` cannot express), rand 0.10, ureq (teacher HTTP client, sync), sha2/blake3 only if a Python hash must match (see Task 9). Tests: `cargo test` + Python oracle comparisons run under `cargo test -- --ignored oracle` or a `tests/oracle` harness (see Global Constraints).

**Spec:** `PLAN.md` (mission/phases), `README.md` (current-state table), `TOKENIZER_DESIGN.md`, plus the Python sources themselves under `oxlm/` and `scripts/` — the Python code is the specification wherever prose and code disagree.

## Global Constraints

- **Python is frozen:** no edits to existing `oxlm/*.py`, `scripts/*.py`, `tests/*.py`, `configs/*.json`, `tokenizer/*.json`. The only permitted Python addition is the checkpoint bridge `scripts/pt_to_safetensors.py` (new file), used by tests/tooling to feed legacy checkpoints to Rust — existing files stay byte-identical.
- **Tokenizer JSON is a hard compatibility boundary:** Rust must load every file in `tokenizer/` and `oxlm/data/` unchanged (v1? no — `bpe.json`, `bpe_v1.json` if loadable by Python v2, `shakespeare_bpe*.json`, `code_bpe_v2_*.json`, v3 files) and produce files Python can load. Encode/decode output must be **byte-identical** to Python on the test corpora (not just round-trip): same IDs for `data/sample.txt`, Shakespeare, Rust code snippets, emoji/CJK, digits, contractions, specials on/off.
- **CLI parity:** every Python entry point gets a subcommand with the same flag names/defaults (`train`, `generate`, `sft`, `train-tokenizer`, `tokenize-demo`, `audit-tokenizer`, `vocab-sweep`, `build-rust-corpus`, `corpus-stats`, `near-dedup`, `pack-corpus`, `decontaminate`, `check-env`, `download-tinyshakespeare`, `export-hf`, `rejection-sample`, `grpo`, `distill-on-policy`, `gen-teacher-data`). Config files `configs/*.json` must load unchanged (keys verbatim, incl. `_comment` ignored).
- **Docs first (GATELOCK §4):** official Rust 1.100.0 docs (rustup `rust-docs` component) and candle 0.11.1 docs.rs pages are downloaded to `docs/rust-1.100.0/` and `docs/candle-0.11.1/` and recorded in `docs/MANIFEST.md` **before** Task 1 code. No API is used that wasn't verified in those copies or in the vendored crate sources under `~/.cargo/registry/src/`.
- **Numeric parity criteria:** (a) tokenizer: exact ID equality; (b) model forward with identical weights (loaded from the same safetensors in Rust and Python): logits allclose (atol 1e-5 f32 CPU); (c) training: loss decreases and eval loss lands in the Python-observed band for the same config/steps/data (seeds/RNG streams differ — torch vs rand — so exact step-for-step loss equality is **not** required and must not be claimed); (d) greedy decoding matches Python given identical weights/tie-breaking.
- **candle adaptations (documented deviations, not silent):** manual SDPA with explicit causal mask (no flash-attn feature required for parity at toy scale); custom AdamW (two param groups, bias rotation-friendly, serializable state) instead of `candle_nn::AdamW`; dropout via candle ops with an explicit training flag on every module (candle has no `train()/eval()` mode); MoE expert-bias and DSA/SSA masks held in interior-mutable state updated in forward exactly as Python mutates buffers in training.
- **Known hard limits to state, not hide:** torch `.pt` (pickle) checkpoints are not read natively by Rust (bridge script converts); `--distributed ddp/fsdp`, `--compile`, and true activation checkpointing have no candle equivalent — flags are accepted, single-process execution proceeds, and a startup warning says so (Task 8/11 tests pin the warning). Gradient checkpointing flag likewise accepted-with-warning unless a recompute implementation lands.
- Rust edition 2021, `rust-version` unset (toolchain 1.100.0), warnings-denied in CI-style test runs (`RUSTFLAGS="-D warnings"` for the final verification task only).
- No new Python dependencies; no changes to `.github/` workflows in this plan (CI parity is out of scope, noted in README).

## Review Focus

- **Pretokenizer divergence on exotic Unicode** (emoji, combining marks, CJK, `\r\n`, trailing-whitespace runs): fancy-regex Unicode classes may not equal Python `re` semantics in edge cases; a mismatch silently changes IDs everywhere downstream. Every Task 2/3 test corpus includes these cases with Python-generated expected IDs.
- **Checkpoint weight-layout mismatch** (transposed Linear weights, tied embedding duplicated vs shared, RoPE buffers leaking into state dicts, MoE bias saved as buffer): forward allclose passes only if layouts align; Task 5 pins the exact safetensors key set against Python `state_dict` keys.
- **Causality leaks in reimplemented attention** (SSA block completion condition, DSA local-window/sink inclusion, KDA recurrent state order, MTP target shift): each variant gets a perturbation test (change token at t, assert logits ≤ t unchanged) ported from the Python test suites.
- **Training-instability regressions** (fp16 without loss scaling → the exact divergence the Python GradScaler guards against; QK-norm/RoPE order; MoE bias sign): Task 8 smoke-trains each amp dtype and asserts finite, decreasing loss; fp16 path must implement manual loss scaling if it diverges.
- **Hash-function mismatch in dedup/decontamination** (Python `hashlib` vs Rust hash choice): if IDs/hashes must match Python exactly to reproduce dedup decisions, Task 9/10 verify against Python outputs on fixture corpora, not just internal consistency.
- **Silent no-ops for unsupported flags** (`--distributed`, `--compile`, `--grad-checkpoint`): user believes they got DDP/FSDP; startup warning + README "Deviations" section are the mitigation, tested in Task 12.

## File Structure

```
Cargo.toml                      # workspace (members below), shared deps via [workspace.dependencies]
crates/
  oxlm-tokenizer/               # pure-Rust tokenizers (no candle)
    src/lib.rs                  # CharTokenizer, BPETokenizer (v2), BPETokenizerV3, factory fns
    src/pretokenize.rs          # fancy-regex wrapper over stored pattern; join-coverage assert helper
    src/train_v2.rs             # v2 trainer (lazy heap, batched pushes — memory-safe design ported)
    src/train_v3.rs             # v3 trainer (events, picky, superwords/stage transition)
    src/common.rs               # specials (256 reserved), merge_ids, token_bytes rebuild
  oxlm-model/                   # candle GPT (no CLI)
    src/config.rs               # GPTConfig (serde, Python-key-compatible), validation (__post_init__ port)
    src/norm.rs  src/attn.rs    # RMSNorm; CausalSelfAttention (mha/gqa/mla/ssa/dsa) + KDAAttention + RoPE
    src/mlp.rs   src/moe.rs     # MLP/SwiGLU/SiTU-GLU/Expert; MoE (bias+quantile, latent)
    src/block.rs src/ngram.rs   # Block (+AttnRes context), NgramEmbedding
    src/gpt.rs                  # GPT (tied head, MTP, DSA aux, generate/sampling)
    src/optim.rs                # AdamW 2-group + state save/load; LR schedule (get_lr)
    src/checkpoint.rs           # safetensors save/load + JSON sidecar; pt bridge format doc
    src/sampling.rs             # temperature/top-k/top-p/multinomial matching Python semantics
  oxlm-data/                    # data pipeline (no candle except batching glue in train crate)
    src/batch.rs                # get_batch, split_train_val (rand-based, seeded)
    src/packed.rs               # packed shards read/write (uint16/uint32 + meta.json compat)
    src/corpus_build.rs         # build_rust_corpus (HTML text extraction, license filter, quotas)
    src/dedup.rs  src/decontaminate.rs  src/stats.rs
  oxlm-train/                   # training loops
    src/pretrain.rs  src/sft.rs  src/grpo.rs  src/rejection.rs  src/distill.rs
    src/teacher.rs              # gen_teacher_data HTTP + payload/parse + program score helpers
    src/exec_scoring.rs         # build_program/score_program shared by rejection/grpo/teacher/distill
  oxlm/                         # the binary
    src/main.rs                 # clap subcommands (1:1 with Python entry points)
    src/cmd_*.rs                # one file per subcommand
scripts/pt_to_safetensors.py    # NEW bridge (only Python addition): .pt -> .safetensors + sidecar JSON
tests/oracle/                   # fixture expected-values generated FROM python (committed small files)
docs/rust-1.100.0/  docs/candle-0.11.1/  docs/MANIFEST.md   # GATELOCK doc downloads
```

---

### Task 0: Docs download + manifest (GATELOCK prerequisite)

**Files:**
- Create: `docs/rust-1.100.0/` (copied relevant pages from the rustup `rust-docs` component), `docs/candle-0.11.1/candle_core/*.html`, `docs/candle-0.11.1/candle_nn/*.html`, `docs/MANIFEST.md`

**Interfaces:**
- Consumes: nothing.
- Produces: verified local docs that Tasks 1–12 cite for every candle/std API used.

- [ ] **Step 1: Rust docs** — `rustup component add rust-docs` (official offline doc archive for the installed 1.100.0 toolchain); copy the pages/sections actually needed (std `collections::{HashMap, BinaryHeap}`, `path`, `fs`, `io`, plus the book chapters on ownership/error-handling if referenced) into `docs/rust-1.100.0/`. Record the full component path in the manifest note.
- [ ] **Step 2: candle docs** — download the docs.rs 0.11.1 pages for `candle_core::{Tensor, Var, Device, DType}` and `candle_nn::{AdamW (optim), Linear, Embedding, VarBuilder, VarMap, ops::cross_entropy, losses}` at their real module paths (resolve via the downloaded index pages' hrefs) into `docs/candle-0.11.1/`.
- [ ] **Step 3: Verify + manifest** — confirm each file is non-empty HTML whose `<title>` matches the expected item/version; write `docs/MANIFEST.md` rows (technology, installed/project version, version-specific URL, format = `Individual pages` for candle / `Official archive (rustup component)` for Rust, date, local path, measured size).
- [ ] **Step 4: Commit** — `git add docs/rust-1.100.0 docs/candle-0.11.1 docs/MANIFEST.md && git commit -m "docs: download official Rust 1.100 + candle 0.11.1 documentation"`

### Task 1: Workspace scaffold + char tokenizer + factory skeleton

**Files:**
- Create: `Cargo.toml`, `crates/oxlm-tokenizer/{Cargo.toml,src/lib.rs,src/common.rs}`, `crates/oxlm-tokenizer/tests/char_and_factory.rs`
- Test fixtures: `tests/oracle/char_expected.json` (generated by the frozen Python: vocab/encodings for sample texts)

**Interfaces:**
- Consumes: Task 0 docs.
- Produces: workspace that builds with `cargo test`; `oxlm_tokenizer::{CharTokenizer, TokenizerKind::{Char,BpeV2,BpeV3}, tokenizer_from_dict(&serde_json::Value), load_tokenizer_file(path)}` with `encode/decode/vocab_size/to_dict` mirroring Python (`oxlm/tokenizer_char.py`, `oxlm/tokenizers.py` dispatch order: `type` field → `"vocab"` legacy → `"events"` v3 fallback).

- [ ] **Step 1: Failing test** — port `tests/test_model.py::TestTokenizer` (roundtrip, unknown chars dropped) + factory dispatch cases (`{"vocab":[...]}` → char; v3-shaped dict with `events` but no `type` → v3 stub error until Task 3) to Rust tests reading `tests/oracle/char_expected.json`.
- [ ] **Step 2: Run** — `cargo test -p oxlm-tokenizer` → FAIL (unresolved imports).
- [ ] **Step 3: Implement** — `CharTokenizer { vocab: Vec<char>, stoi: HashMap<char,u32> }` with Python-identical semantics (`encode` drops unknown chars, **not** bytes); workspace `Cargo.toml` with `serde`, `serde_json` in `[workspace.dependencies]`.
- [ ] **Step 4: Run** — PASS.
- [ ] **Step 5: Commit.**

### Task 2: Pretokenizer + BPE v2 encode/decode (load existing files)

**Files:**
- Create: `crates/oxlm-tokenizer/src/pretokenize.rs`, `crates/oxlm-tokenizer/src/bpe_v2.rs`; modify `lib.rs`
- Test: `crates/oxlm-tokenizer/tests/bpe_v2.rs`; fixtures `tests/oracle/bpe_cases.json` (Python-generated: for each committed tokenizer file, encode outputs for a fixed probe corpus incl. digits/contractions/emoji/CJK/specials-on/off, plus `token_preview` samples and round-trip cases from `tests/test_tokenizer_bpe.py`)

**Interfaces:**
- Consumes: Task 1 factory; `PATTERN`/`NAMED_SPECIALS`/`build_default_specials` from `oxlm/tokenizer_bpe.py:47-69` (pattern string stored verbatim in JSON; compiled with fancy-regex at load).
- Produces: `BPETokenizer { merges, special_tokens, pattern }` with `encode(text, allowed_special)`, `decode`, `token_bytes`, `merge_ranks`, `vocab_size`; `save/load/to_dict/from_dict` byte-compatible with Python JSON (`type:"byte-level-bpe"`, merges as `[a,b]` lists).

- [ ] **Step 1: Failing tests** — all of `TestPretokenizerV2` (lossless join, ≤3-digit groups no space-glue, case-insensitive contractions, word/punct splits) + `TestBPE`/`TestReservedSpecials` encode cases against Python-generated expected IDs; assert Rust loads **every** `tokenizer/*.json` and `oxlm/data/*.json` v2 file and encodes the probe corpus identically.
- [ ] **Step 2: Run** — FAIL.
- [ ] **Step 3: Implement** — fancy-regex `find_iter` pretokenization; lowest-rank-first `_encode_chunk` (merge loop over the chunk's byte ids); specials split-regex exactly as Python when `allowed_special` is set; `decode` = concat token bytes → `String::from_utf8_lossy` (Python `errors="replace"` semantics).
- [ ] **Step 4: Run** — PASS, incl. the "regex covers everything" property on the probe corpus + `data/sample.txt`.
- [ ] **Step 5: Commit.**

### Task 3: BPE v3 encode/decode (event replay)

**Files:**
- Create: `crates/oxlm-tokenizer/src/bpe_v3.rs`
- Test: `crates/oxlm-tokenizer/tests/bpe_v3.rs`; fixtures `tests/oracle/v3_cases.json` (from `tests/test_tokenizer_v3.py` cases incl. the brute-force equivalence corpus)

**Interfaces:**
- Consumes: Task 2 (`_merge_ids`, paragraph splitter port of `split_paragraphs`, specials).
- Produces: `BPETokenizerV3 { events, superwords, stage1_merge_count, picky_threshold }` with heap event-replay `_apply_events`, `_expand_removed` safety net, unit cache (cap 200k), `superword_ids()`, nominal vs `effective_vocab_size`; JSON format identical to Python (`type:"byte-level-bpe-v3"`, events as lists).

- [ ] **Step 1: Failing tests** — port `TestSuperBPE`, `TestPickyBPE`, `TestEventReplayEquivalence` (heap == brute-force sequential replay on the fixture corpus), `TestV3PersistenceAndSafety` (save/load, factory dispatch, special-is-data); load committed `shakespeare_bpe_v3*.json` and match Python IDs on probes.
- [ ] **Step 2: Run** — FAIL.
- [ ] **Step 3: Implement** — direct port of `oxlm/tokenizer_v3.py:88-252` (heap of `(pos,pos)`, `last_passed` gating, removal expansion, final removed-token safety-net expansion).
- [ ] **Step 4: Run** — PASS.
- [ ] **Step 5: Commit.**

### Task 4: Tokenizer training (v2 + v3) & audit/sweep math

**Files:**
- Create: `crates/oxlm-tokenizer/src/train_v2.rs`, `train_v3.rs`, `audit.rs`
- Test: `crates/oxlm-tokenizer/tests/train_tokenizer.rs`

**Interfaces:**
- Consumes: Tasks 1–3.
- Produces: `BPETokenizer::train(text, vocab_size, specials, min_frequency)`, `BPETokenizerV3::train(text, vocab_size /*effective*/, picky_threshold, superwords, stage1_fraction, min_frequency, max_token_bytes)`; audit helpers (bytes/token, never-emitted token scan, digit-segmentation probe) used by Task 11 CLI.

- [ ] **Step 1: Failing tests** — exact-vocab-size honouring (v2: `256+merges+specials == vocab_size` when pairs suffice; v3 effective == target), determinism (same text → same merges/events JSON as Python on `data/sample.txt` at vocab 800 — compare against Python-generated expected merge list), picky removals occur at τ=0.9 and never at `None`, superwords form only with `superwords=true`, memory-safe heap behavior (no requirement to reproduce Python's heap internals, only its **outputs**: same tie-break `(-count, pair)`).
- [ ] **Step 2: Run** — FAIL.
- [ ] **Step 3: Implement** — port the training loops including the batched-touch lazy heap + 4× rebuild rule (`tokenizer_bpe.py:134-201`, `tokenizer_v3.py:301-490` incl. stage-2 transition re-encoding paragraphs through the stage-1 events).
- [ ] **Step 4: Run** — PASS; training on `data/sample.txt` reproduces Python's `tokenizer/bpe.json` merges exactly (or any residual diff is root-caused to a stated tie-break difference and pinned in the test).
- [ ] **Step 5: Commit.**

### Task 5: Model config + checkpoint bridge + core GPT (vanilla → modern)

**Files:**
- Create: `crates/oxlm-model/{Cargo.toml,src/{config,norm,attn,mlp,block,ngram,gpt,sampling,checkpoint}.rs}`, `scripts/pt_to_safetensors.py`
- Test: `crates/oxlm-model/tests/model_core.rs`, `tests/oracle/weights_tiny.json` manifest (how the fixture safetensors was produced)

**Interfaces:**
- Consumes: candle APIs verified in Task 0; Python `GPTConfig` field list/defaults/validation (`model.py:35-114`) — serde field names identical, unknown `_comment` key in config JSON ignored by the config loader, validation errors mirror the Python asserts (n_embd%n_head, attn_type enum, RoPE even head_dim, n_kv divisibility, moe/mtp/attnres/ngram constraints, MLA latent defaults filled in `validate()`).
- Produces: `GPT::new(cfg, device) -> Result<GPT>` built on a `VarMap` (param names pinned to Python `state_dict` keys: `token_embedding.weight`, `blocks.{i}.attn.q_proj.weight`, …, tied `lm_head.weight` = same Var **not** re-saved), `forward(idx, targets, training) -> (logits, Option<loss>, aux_logits)` with MTP/DSA-aux loss composition ported from `model.py:722-781`, `generate(...)` with temperature/top-k/top-p (Task 6 sampling tests may precede wiring).
- Checkpoint: `save_checkpoint(path, &gpt, optim_state, cfg, tokenizer_dict, step, best_val)` writes `<path>.safetensors` + `<path>.json` sidecar `{config, tokenizer, step, best_val, optimizer}`; `load_checkpoint` reverses it. Python bridge `scripts/pt_to_safetensors.py --pt X.pt --out Y` emits the same pair from a torch checkpoint (using `safetensors.torch.save_file`); Rust loads Python-produced pairs in tests.

- [ ] **Step 1: Failing tests** — port `test_model.py::TestModel` (forward shape/finite loss, causality, too-long rejection, generate shape, weight tying), `test_phase4_arch.py` (legacy defaults, RMSNorm scale-invariance + no bias, RoPE has no position table & buffers not in state dict, SwiGLU shape/params, invalid choices rejected) and `test_phase5.py::TestHFExportMapping` config-mapping cases (mapping function itself lands in Task 11; here pin `GPTConfig` serde round-trip for all four `configs/*.json` + the bridge: load a Python-saved tiny checkpoint converted to safetensors, allclose logits vs Python for the same input ids — fixture generated by the bridge script, expected logits in `tests/oracle/`).
- [ ] **Step 2: Run** — FAIL.
- [ ] **Step 3: Implement** — `RMSNorm`, manual SDPA (mater­ialized causal mask, `1/√d` scale), learned-pos + RoPE (interleaved-pair rotation exactly as `model.py:258-264`), GELU MLP, SwiGLU (`_default_hidden` rounding), SiTU-GLU (β caps), per-module `training: bool` passed explicitly; dropout implemented as inverted dropout on tensors (seeded via a passed `&mut impl Rng`).
- [ ] **Step 4: Run** — PASS incl. allclose vs Python oracle logits.
- [ ] **Step 5: Commit.**

### Task 6: Attention/MLP/MoE variants (GQA, MLA, SSA, DSA, KDA/hybrid, MoE, AttnRes, n-gram, QK-norm, MTP)

**Files:**
- Create/modify: `crates/oxlm-model/src/attn.rs`, `moe.rs`, `block.rs`, `ngram.rs`, `gpt.rs`
- Test: `crates/oxlm-model/tests/{deepseek_arch,kimi_k3_arch,qwen4_arch}.rs` (ports of the three Python suites)

**Interfaces:**
- Consumes: Task 5 core (`CausalSelfAttention` skeleton, `GPTConfig`).
- Produces: all variants with Python-identical math: GQA `repeat_interleave` expansion; MLA `kv_latents/expand_kv` helpers + latent-cache-size property; SSA completed-block selection mask (`model.py:324-373`, mask built on CPU from detached q/k summaries, applied as additive `-inf` mask); DSA lightning-indexer scores/top-k mask + training-only KL aux loss (`model.py:278-322`); KDA sequential delta-rule loop with α-bias init 3.0 (`model.py:132-181, 690-692`); hybrid layer pattern (every 4th + final = global); MoE sigmoid routing + bias/quantile balancing mutations in training forward (`model.py:543-583`) incl. latent down/up; AttnRes `forward_with_context` (AttnRes+MTP and AttnRes+n-gram rejections from config validation); n-gram hashed indices (exact integer hash constants); QK-norm order (norm → RoPE); MTP loss decomposition (`loss + mtp_weight·mean(aux)`, no aux without targets, depth-2 shapes).

- [ ] **Step 1: Failing tests** — port all three suites' test names 1:1 where candle semantics allow (shapes, causality perturbation per variant, MLA latent size + expand-vs-direct equivalence, MoE bias rotation direction + shared expert always active, MTP loss decomposition/causality, SSA mask causal+self-attending + content-selection picks matching block + dense-equivalence when window covers all, KDA causality + fixed-size state, AttnRes causality, SiTU bounded output + near-origin SwiGLU match, DSA aux present in train/absent in eval + mask has local window, hybrid patterns 3:1 and final-layer-global, n-gram indices deterministic/in-range + combo rejections, combined-config forward/backward/generate smoke per suite). Backward = `loss.backward()` runs and Vars receive grads (candle `Var` grads via `Tensor::backward` on the loss).
- [ ] **Step 2: Run** — FAIL (per variant as implemented).
- [ ] **Step 3: Implement** variant-by-variant in the order: GQA → MLA → MoE(bias) → MTP → SSA → RMS/RoPE combos already in Task 5 → KDA+hybrid → AttnRes → LatentMoE+quantile+SiTU → DSA+QK-norm+n-gram → sampling (temperature/top-k/top-p semantics of `model.py:783-806`, incl. top-p "keep crossing token" rule) wired into `generate`.
- [ ] **Step 4: Run** — full `cargo test -p oxlm-model` PASS; each variant also allclose-checked vs Python on one tiny config via bridge-produced weights (the fixture harness from Task 5 reused).
- [ ] **Step 5: Commit per variant-group** (separate commits: GQA/MLA, MoE/MTP, SSA, KDA/hybrid/AttnRes, DSA/n-gram/QK-norm).

### Task 7: Optimizer, LR schedule, batching, sampling RNG

**Files:**
- Create: `crates/oxlm-model/src/optim.rs`, `crates/oxlm-data/src/batch.rs`
- Test: `crates/oxlm-model/tests/optim.rs`; `crates/oxlm-data/tests/batch.rs` (port `test_model.py::TestLR` + `get_batch` shift semantics)

**Interfaces:**
- Produces: `AdamW2 { step(...), state_dict()/load_state_dict() }` (β=(0.9,0.95), ε=1e-8, decoupled wd only on ≥2D params, grad-clip by global norm, optional manual fp16 loss-scale state); `get_lr(it, max, min, warmup, decay_steps)` port; `get_batch(data:&[u32], block, batch, &mut impl Rng) -> (Tensor,Tensor)`; `split_train_val` 90/10.

- [ ] **Step 1: Failing tests** — LR warmup/cosine boundary values vs Python formula (exact, hand-computable), AdamW single-step vs a hand-computed expectation (fixed grads → fixed update), clip correctness, state save/load round-trip continues identically, batch shift property (y = x shifted by 1).
- [ ] **Step 2: Run** — FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** — PASS.
- [ ] **Step 5: Commit.**

### Task 8: Pretrain loop (`oxlm train`) incl. packed data, resume, best-val

**Files:**
- Create: `crates/oxlm-data/src/packed.rs`, `crates/oxlm-train/src/pretrain.rs`
- Test: `crates/oxlm-train/tests/pretrain_smoke.rs` (tiny config, sample.txt, ~60 steps CPU: loss finite + decreased vs step-0 eval; resume-from-checkpoint continues; `--data-bin` pack from Task 10 loads and vocab-mismatch errors match Python messages)

**Interfaces:**
- Consumes: Tasks 5–7, packed format from `scripts/pack_corpus.py` (meta.json keys verbatim: `dtype, files, tokens, vocab_size, docs`).
- Produces: `pretrain(args) -> Result<()>` mirroring `oxlm/train.py` console output lines (data/model/arch/training/step logs, `saved -> …`, sample generation block), incl. eval-every/best checkpoint (`{stem}_best{suffix}`), `--save-every`, `--max-disk-mb` storage guard, `--resume` (weights+optimizer+step+best_val, config-diff report), `--amp-dtype fp16|bf16` via dtype-cast compute with manual loss scaling for fp16 (enabled on CUDA; on CPU runs warn + f32), `--threads` ignored-with-note on candle CPU (or rayon threads if wired), `--device auto|cpu|cuda|mps` mapped to candle `Device` (mps → candle metal feature if available else CPU with warning), and accepted-but-warned `--distributed/--compile/--grad-checkpoint` (single-process + stderr warning, per Global Constraints).

- [ ] **Step 1: Failing tests** — smoke train on `data/sample.txt` (char) and on a packed fixture (bpe); storage-guard skip; resume equivalence (train 10 → save → resume → train 10 more ≈ uninterrupted within RNG tolerance band: assert finite + final-loss band only); packed vocab mismatch SystemExit-equivalent error message.
- [ ] **Step 2: Run** — FAIL.
- [ ] **Step 3: Implement** — loop port (`train.py:343-388`): LR per step, eval with fixed-seed estimate (seed 1234 semantics documented as Rust-side fixed seed), scaler/clip step order preserved (unscale → clip → step), sample generation at end.
- [ ] **Step 4: Run** — PASS on CPU (CI-feasible sizes only).
- [ ] **Step 5: Commit.**

### Task 9: Data pipeline libraries (corpus build, dedup, decontaminate, pack, stats)

**Files:**
- Create: `crates/oxlm-data/src/{corpus_build,dedup,decontaminate,packed,stats}.rs`
- Test: `crates/oxlm-data/tests/{build_rust_corpus,near_dedup,decontaminate,pack_corpus}.rs` (ports of the four Python suites)

**Interfaces:**
- Produces: `build_corpus(...)` (cargo `.rs` walk + license filter + rustdoc-src line-number stripping + mdBook HTML→text extraction preserving `<pre>`, quotas, deterministic order — port `scripts/build_rust_corpus.py` incl. its stable permutation, **not** sorted order), `dedup_corpus` (MinHash bottom-k sketch + Jaccard estimate; hash function pinned here: read `scripts/near_dedup.py` `line_hashes` implementation first — if it is a named standard hash (e.g. md5/sha1/fnv via hashlib), replicate exactly with the matching Rust crate; if it is Python's salted `hash()`, reproduce *decisions* via the same algorithm over a stable hash and document the divergence in the test), `find_contaminated` (n-gram-overlap vs `eval/code_problems.jsonl` — same stated hash caveat), `pack_corpus`/`verify` (shard × `--shard-tokens`, exclude list, doc shuffle seed = `--seed`-compatible documented mapping), `stats_for`.

- [ ] **Step 1: Failing tests** — the four suites ported: extractor (mdBook main-only + pre preserved), rustdoc line-number strip, blank-run normalization, stable permutation ≠ sorted, license allow/deny, end-to-end build + quota caps; sketch identical/disjoint + near-dup estimate high; dedup drops near-dup keeps distinct; decontaminate n-gram index + verbatim-despite-whitespace + short-fragment-not-flagged; pack+verify round-trip tokens/vocab/meta keys + exclude/shuffle behaviour.
- [ ] **Step 2: Run** — FAIL.
- [ ] **Step 3: Implement** — HTML extraction via a small hand-written tag/entity parser matching the Python `HTMLParser` subclass behavior on the fixture shapes (no `scraper` dep unless fixtures prove it necessary; decision recorded in code comment).
- [ ] **Step 4: Run** — PASS.
- [ ] **Step 5: Commit.**

### Task 10: SFT + rejection sampling + GRPO + on-policy distillation + teacher data

**Files:**
- Create: `crates/oxlm-train/src/{sft,grpo,rejection,distill,teacher,exec_scoring}.rs`
- Test: `crates/oxlm-train/tests/phase6.rs` (port `tests/test_phase6.py`), `crates/oxlm-train/tests/teacher_data.rs` (port `tests/test_teacher_data.py` offline parts)

**Interfaces:**
- Produces: SFT (`render_prompt/render_assistant/normalize_example/build_example/collate/train_sft` incl. think/no_think fusion, `-100` label masking, too-long skip counting, EOS append, sample-gen tail); execution scoring (`build_program` splice, `score_program` via `rustc` subprocess with timeout — shared by rejection/GRPO/teacher/distill exactly as Python duplicates it); rejection (`completion_prompt/extract_completion` fenced-rust extraction, `select_kept` incl. keep-shortest); GRPO core math (`group_advantages`, clipped surrogate with token-weighted loss, `completion_logps`, length-penalized rewards `1/(1+α·len)`-form per `grpo_train.py`, `(1−sᵢ)` sampling weights with frontier filtering per Kimi notes) + minimal single-device loop; distillation (`pick_teacher` routing, KL `distillation_loss`, `train_distill`); teacher-data (`build_messages/build_payload/chat_complete/parse_response/extract_code_block/to_body`, OpenAI-compatible HTTP via ureq with bearer token from env/flag, `generate_records` with verified-only retention + caps `--max-records/--max-output-mb`).

- [ ] **Step 1: Failing tests** — `TestSftRendering` (labels mask prompt only, think wrapping, normalize shapes incl. messages+aliases, too-long skipped), `TestSftTrainingSmoke` (2-step train + checkpoint loads + generates), `TestRejectionHelpers` (fenced extraction, program splice, score pass/fail with real snippets via rustc when available — skip-with-note if rustc absent in the test env), `TestGRPOCore` (advantages zero-mean, clipped loss at ratio 1, token-weighted loss value, completion logprob finite), `TestThinkingModeFusion`, `TestRejectionShortest`, `TestGRPOShaping` (length penalty, sampling weights), `TestDistillation` (KL=0 for identical distributions, teacher routing, one-iteration train), teacher-data offline tests (fn-name extraction, full→body conversion, payload shape/effort field, scripted-client `generate_records` keeps only verified, keep-shortest, client errors non-fatal, caps, record is SFT-consumable — feed output through Rust `normalize_example`).
- [ ] **Step 2: Run** — FAIL.
- [ ] **Step 3: Implement** in order: exec_scoring → sft → rejection → grpo math+loop → distill → teacher.
- [ ] **Step 4: Run** — PASS.
- [ ] **Step 5: Commit per component.**

### Task 11: `oxlm` binary — all subcommands + HF export

**Files:**
- Create: `crates/oxlm/{Cargo.toml,src/main.rs,src/cmd_*.rs}`, `crates/oxlm-model/src/hf_export.rs`
- Test: `crates/oxlm/tests/cli.rs` (spawn binary: `--help` per subcommand contains the Python flags; end-to-end tokenizer train→save→Python-loadable fixture check is done in Task 4 harness; here: `check-env`, `download-tinyshakespeare` dry behavior, `tokenize-demo` one-shot output vs Python oracle string, `corpus-stats` on sample tree, `export-hf` mapping tests ported from `test_phase5.py::TestHFExportMapping`)

**Interfaces:**
- Produces: clap derive CLI with subcommands/flags/defaults from Global Constraints; `export-hf` mapping (`build_hf_state_dict`: modern-config-only, MLA rejected, legacy rejected — exact error semantics from `scripts/export_hf.py` + tests, written as safetensors + HF `config.json`); `check-env` (Rust toolchain/candle device + tiny matmul/forward smoke, torch-version line replaced by candle version line — documented deviation); `download-tinyshakespeare` (same URL, ureq); `vocab-sweep` (bits-per-byte intrinsic + Rényi efficiency + optional proxy-BPB steps via Task 8 loop, `--keep-tokenizers`).

- [ ] **Step 1: Failing tests** — CLI help snapshots (flag presence, not full-text equality), one-shot commands' outputs vs oracle fixtures, HF mapping key-for-key vs Python-generated expected key set for a modern tiny config.
- [ ] **Step 2: Run** — FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** — PASS.
- [ ] **Step 5: Commit.**

### Task 12: Full verification, README/PLAN updates, freeze audit

**Files:**
- Modify: `README.md` (Rust build/run section, deviations list), `PLAN.md` (status note pointing at this plan — additive only), `docs/MANIFEST.md` if any doc page was added during implementation
- Test: whole-workspace runs

- [ ] **Step 1: Freeze audit** — `git status` proves no existing Python file changed (only `scripts/pt_to_safetensors.py` added); `git diff --stat` recorded in the completion report.
- [ ] **Step 2: Full tests** — `cargo test --workspace`, `cargo clippy --workspace -- -D warnings` (fix or explicitly waive items), plus the Python suites still pass untouched (`python3 -m unittest discover -s tests` where torch is available; tokenizer suites always).
- [ ] **Step 3: End-to-end smoke** — from a clean target dir: build release binary, train tokenizer on `data/sample.txt`, train tiny GPT 200 steps (char + bpe), generate, convert a Python checkpoint via bridge and generate from it in Rust, export HF and load it back. Capture outputs for the report.
- [ ] **Step 4: Docs** — README Rust section + "Deviations from Python" (checkpoint format, distributed/compile/grad-ckpt warnings, RNG/seed non-equivalence, hash caveats if any from Task 9); mark PLAN.md phases with Rust executables.
- [ ] **Step 5: Final commit.**

## Self-Review

- **Spec coverage:** every Python module maps to a task — `tokenizer_char/bpe/v3/tokenizers` → T1–4; `model` → T5–7; `data/utils` → T7–8; `train/generate` → T8/T11; `sft` → T10; scripts: `train_tokenizer/audit_tokenizer/vocab_sweep/tokenize_demo` → T4/T11, `build_rust_corpus/near_dedup/decontaminate/pack_corpus/corpus_stats` → T9, `export_hf` → T11, `rejection_sample/grpo_train/distill_on_policy/gen_teacher_data` → T10, `check_env/download_tinyshakespeare` → T11. Test suites: `test_tokenizer_bpe/v3` → T2–4, `test_model/phase4` → T5, `test_deepseek/kimi_k3/qwen4` → T6, `test_model::TestLR` → T7, `test_phase5` → T5/T8/T11, `test_phase6` → T10, `test_teacher_data` → T10, corpus suites → T9. No gaps found.
- **Step scan:** each task's steps are unambiguous (named test suites to port, exact expected behaviors, commands with expected results). Code bodies are intentionally not transcribed — signatures + Python source pointers pin the behavior.
- **Type consistency:** `GPTConfig` field names = Python dataclass fields throughout; `encode(text, allowed_special)` / `decode` / `vocab_size` / `to_dict` signatures consistent T1–T4/T10; checkpoint triple (safetensors + sidecar JSON keys `config/tokenizer/step/best_val/optimizer`) defined T5, consumed T8/T10/T11 unchanged. Subcommand names defined once in Global Constraints and used verbatim in T11.
- **Review Focus coverage:** pretokenizer Unicode → T2 oracle corpus; weight layout → T5 bridge allclose + key-set pin; causality leaks → T5/T6 perturbation tests; fp16 divergence → T8 smoke per dtype; hash mismatch → T9 pinning decision + fixture equality; silent no-op flags → T8 warnings + T12 README deviations.
- **Proportion:** plan is long because the parity surface is 14 test suites + 28 entry points; tasks carry signatures and test names, not code transcripts.

## Execution Handoff

Plan complete and saved to `docs/superpowers/plans/2026-12-14-rust-rebuild.md`. Please review the plan. Which execution approach would you prefer?

- **Subagent-driven** — fresh subagent per task + reviewer per task. Most thorough; costly across 13 tasks.
- **Native** — I implement task-by-task in this session, one review at the end (cheapest/fastest).

For this plan I recommend **Native**, because the tasks are heavily interface-coupled (tokenizer JSON → model config → checkpoint formats) and the Python oracle fixtures must stay consistent across tasks, which a single continuous implementer holds best; subagents fit T9/T10's more independent pipelines if you prefer.

Does the plan capture what you want, and which approach should we use?
