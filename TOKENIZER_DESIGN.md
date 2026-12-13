# Tokenizer Design — Research Notes & Our v2 Spec

_Sources gathered 2026-12-13. This doc records what frontier tokenizers do,
how it compares to our implemented tokenizer (`nexai/tokenizer_bpe.py`), and
the concrete v2 upgrades we apply before the first real training run._

## TL;DR

Our core is correct and production-standard: **byte-level BPE, merges ranked
and replayed in order, no `<unk>`**. Everything "powerful" in modern
tokenizer design is around that core:

1. **The pre-tokenizer regex is a design decision** (digit capping, case
   handling, CamelCase/script splits) — it silently bounds what tokens can exist.
2. **Reserve special tokens up front** (Llama 3: 256; Mistral Tekken: 1000
   control slots) so IDs are pinned for the model's whole life.
3. **Size the vocabulary with a scaling law**, not habit: bigger model /
   more languages → bigger vocab; compression gains diminish (Zipf).
4. **Prune junk intermediate tokens** (PickyBPE / Scaffold-BPE) that are
   barely ever emitted — they become under-trained "glitch tokens".
5. **Superwords** (SuperBPE / BoundlessBPE): after learning subwords, allow
   merges across whitespace (`" of the"` as one token) — up to ~33% fewer
   tokens at 200k vocab, better downstream at 8B, but riskier/sparser small.
6. **Evaluate with bits-per-byte, fertility, parity and rare-token audits** —
   compression alone does not predict downstream quality.
7. **Safety/artifact contract:** special-token strings in user text are
   *data*, not control, unless explicitly allowed; tokenizer + regex +
   template ship as one versioned, checksummed bundle.

## Frontier designs (what the docs/papers say)

| Tokenizer | Algorithm | Vocab | Notable design choices |
|---|---|---|---|
| GPT-2 (`p50k`) | byte-BPE | 50,257 | GPT-2 regex; unbounded digit runs → inconsistent number splits (`2020` one token, `2031` two) |
| GPT-4 (`cl100k_base`) | byte-BPE | 100,256 | digits capped at 1–3 chars, left-to-right; numbers segmented consistently |
| GPT-4o (`o200k_base`) | byte-BPE | 200,019 | ~200k vocab; CamelCase-aware word regex; punctuation+newline rules; better non-Latin compression |
| Llama 2 | SentencePiece BPE | 32,000 | small vocab, English-centric |
| Llama 3 | tiktoken-style byte-BPE | 128,256 | 100k tiktoken + 28k multilingual tokens; English compression 3.17 → 3.94 chars/token; **256 reserved specials** after base ranks; pattern `(?i:'s\|'t\|…)\|[^\r\n\p{L}\p{N}]?\p{L}+\|\p{N}{1,3}\| ?[^\s\p{L}\p{N}]+[\r\n]*\|\s*[\r\n]+\|\s+(?!\S)\|\s+` |
| Mistral (Tekken) | tiktoken byte-BPE | 130k + 1000 control slots = 131,072 (2¹⁷) | 14 real control tokens + 986 reserved fillers; **control tokens are never encoded from text** (anti prompt-injection); pre-tokenizer versioned in `tekken.json` |
| Qwen3 | byte-BPE | 151,646 | large multilingual vocab |
| Gemma | SentencePiece BPE | 256,000 | very large multilingual vocab |

## The seven design levers, with evidence

### 1. Pre-tokenizer regex (highest leverage, cheapest to fix)
BPE never merges across a pre-token boundary, so the regex decides the
token universe. Frontier changes vs GPT-2 (2019):
- **Digits: cap at 1–3** (`\p{N}{1,3}`, no leading space glued) or single
  digits (Llama/PaLM/Mistral). `2026` and `2031` then segment structurally
  identically — arithmetic stops depending on corpus frequency accidents.
- **Case-insensitive contractions** `(?i:'s|'t|'re|'ve|'m|'ll|'d)`.
- **CamelCase splits** in o200k (`latesAutoresizingMask...` no longer one token).
- **Script-aware splits:** cl100k/o200k patterns can split Thai/Hindi/Punjabi
  at diacritics (bad); SCRIPT-BPE (2025) constrains merges to respect Unicode
  character boundaries and matches/beats byte-BPE multilingual compression.
- **Lossy-regex trap:** if the alternation doesn't cover every character,
  `findall` silently drops text. Property test required:
  `assert "".join(findall(text)) == text`.

### 2. Reserved specials, pinned IDs
A tokenizer is frozen for the model's life. Reserve everything now
(BOS/EOS/EOT, chat roles, tool tokens, PAD, reserved fillers to a round
count) — retrofitting means new embedding rows that never trained, or a
retrain. Llama 3 reserves 256, Mistral 1000 slots. Exact `vocab_size` is
then padded with `<|reserved_special_token_i|>` fillers.

### 3. Vocabulary size scaling law
Compute per byte `C(V) = 6(A + Vd) / b̄(V)` (A = non-vocab params, d = width,
b̄ = bytes/token). Optimum where compression elasticity equals softmax share:
`V* = ε/(1−ε) · A/d`. Measured (Dive into Deep Learning, "Tokenizers at
Scale"): English wants ≈27–33k pieces for a ~300M-param backbone
(half/double costs only a few % — flat minimum); 10 languages want ≈51k.
NeurIPS 2024 "Scaling Laws with Vocabulary": optimal V grows with compute;
Llama-2-70B's 32k was predicted ≥7× too small. Rule: **don't copy 128k/200k
for a 1M-param toy** — vocab params `V·d` (tied) are the budget.

### 4. Pruning junk intermediates (PickyBPE, EMNLP 2024)
Vanilla BPE keeps every intermediate merge (`entucky` stays in vocab just to
build `Kentucky`). Such tokens are rarely emitted and under-trained
("glitch tokens"). PickyBPE removes a token when
`IoS(x) = freq(pair)/freq(x) ≥ τ` (τ≈0.9): equal compression, fewer
under-trained tokens. Scaffold-BPE/LiteToken pursue the same cleanup.
Related audit: **unreachable tokens** — ids whose decoded string re-encodes
to something else (check for config/regex mismatches).

### 5. Superwords: SuperBPE / BoundlessBPE (2025)
Stage 1: normal subword BPE. Stage 2: relax the whitespace boundary so
common phrases (`" of the"`) become single tokens. At 200k vocab:
up to 33% fewer tokens, +4.0 avg points over 30 downstream tasks on an 8B
from-scratch model, 27% less inference compute. BoundlessBPE adds Picky
pruning; SupraTok reports +17.5% compression vs BPE at 100k. Caveats:
more sparsity at small vocab/corpus, cross-sentence merges can distort
EOS probabilities — **a v3 experiment for us, not v1**.

### 6. BPE vs Unigram vs bytes-only
- 2026 disentangling study (2×2: objective × search): **search procedure
  dominates** — bottom-up (BPE-style merging) gives lower bits-per-byte than
  top-down pruning (Unigram) in nearly all settings; objective matters less,
  mostly at small vocab.
- Unigram aligns better with morphology (recovers `-ly`, `pre-`); BPE wins
  on simplicity/speed and most frontier adoption.
- Byte Latent Transformer (BLT, 2025): drop the fixed vocab entirely;
  entropy-based byte *patches* match token models at 8B/4T bytes — frontier
  research, not a v1 choice. "Compute-optimal tokenization" finds optimal
  bytes/token **decreases** as compute grows (finer units win at scale).

### 7. Evaluation & artifact contract
Compare tokenizers in **bits-per-byte** `loss_per_token / (bytes_per_token · ln2)`,
never raw perplexity. Also track fertility (tokens/word) per language/domain,
byte-fallback fraction, Rényi efficiency (token distribution uniformity),
rare/unreachable-token audits, and — decisively — a small downstream training
proxy: best compression ≠ best model. Ship tokenizer + regex + merges +
specials + chat template + checksum as one versioned bundle; expose
round-trip tests for unicode/emoji/code/control strings; never encode
specials from untrusted text by default (Mistral/tiktoken `allowed_special`
model) — framing code inserts control IDs, data stays bytes.

## Gap analysis: our v1 vs frontier practice

| Practice | Our v1 | Verdict |
|---|---|---|
| Byte-level BPE, ranked merge replay | ✅ implemented | keep |
| Inverted-index training (fast on 1MB+) | ✅ implemented | keep |
| Round-trip + reload tests | ✅ 8 tests | keep, extend |
| Digit handling | ❌ GPT-2 `\d+` unbounded, space glued | **fix (v2)** |
| Contractions case-sensitivity | ❌ case-sensitive | **fix (v2)** |
| Specials | ⚠️ only `<|endoftext|>`, at end | **reserve 256 (v2)** |
| Specials from user text | ❌ encoded wherever the string appears | **gate behind `allowed_special` (v2)** |
| Unreachable/rare-token audit | ❌ none | **add script (v2)** |
| Bits-per-byte / fertility eval | ⚠️ chars/token only | add to audit (v2) |
| PickyBPE pruning | ❌ vanilla merges kept | v3 experiment |
| SuperBPE superwords | ❌ whitespace boundary hard | v3 experiment |
| Unigram / BLT | ❌ BPE only | research only; BPE is the right v1 |

## Our v2 spec (applied now, before the 1000-step training)

1. **Pre-tokenizer → Llama-3-style** (stdlib `re`, Unicode-aware):
   `(?i:'s|'t|'re|'ve|'m|'ll|'d)| ?[^\W\d]+|\d{1,3}| ?[^\s\w]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
   — digits in fixed ≤3 groups, never glued to a leading space; contractions
   case-insensitive; punctuation runs absorb trailing newlines.
   Property test: pre-tokenization is lossless on every test string.
2. **256 reserved specials**: `<|bos|> <|eos|> <|pad|> <|eot|> <|system|>
   <|user|> <|assistant|> <|tool_call|> <|tool_result|> <|thinking|>
   <|endoftext|>` + `<|reserved_special_token_i|>` fillers, IDs after the
   byte+merge ranks (Llama-3 layout), exact vocab size honoured.
3. **`allowed_special=False` by default** in `encode()`: literal
   `<|endoftext|>` in data encodes as ordinary bytes; framing code passes
   `allowed_special=True`/list to insert control IDs (Mistral/tiktoken model).
4. **Audit script** (`scripts/audit_tokenizer.py`): bytes/token + fertility
   on a file, emitted-token histogram, never-emitted and rare-token lists,
   unreachable-token check (decode→re-encode ≠ id).
5. Retrain Shakespeare tokenizer as v2 (4000 vocab) with the v1 file kept
   as `tokenizer/shakespeare_bpe_v1.json` for comparison; compare
   compression + digit segmentation (`2026` vs `2031`) in the audit.

## v3 — implemented (`nexai/tokenizer_v3.py`)

The two deferred experiments are now implemented as one event-based tokenizer:

- **PickyBPE:** during training, after merge `(a,b)->c`, component `x∈{a,b}`
  is removed when `IoS = pair_freq/token_freq ≥ τ` (default 0.9, byte tokens
  never removed). Removal frees an effective-vocab slot, so useful merges
  continue past the nominal merge count. Guard: a token whose descendants
  include an already-removed token is not removed — this keeps removal
  events replayable (see below).
- **SuperBPE:** stage 1 learns subwords inside pre-tokens for
  `stage1_fraction` (default 0.7) of the effective merge budget; stage 2
  switches the corpus units to blank-line-separated paragraphs (lines would
  strand "\n\n" tokens as unreachable — caught by our audit) and merges may cross whitespace,
  forming superwords. Token byte-length capped (`max_token_bytes=64`).
- **Event-replay encoding:** merges + removals are one ordered event list
  (`{"type":"byte-level-bpe-v3","version":3,"events":[...]}`). Encoding
  replays events in order with a heap of currently-applicable events
  (events whose position has passed are never reconsidered), verified
  against brute-force sequential replay in tests. Removed IDs are holes:
  `vocab_size` (nominal, for the embedding table) vs
  `effective_vocab_size` (actually emittable) are both recorded.
- **Vocab sweep:** `scripts/vocab_sweep.py` trains v2/v3 tokenizers at many
  sizes on a 90% line split, reports held-out bytes/token, fertility and
  Rényi efficiency, and can optionally train a tiny proxy GPT per tokenizer
  and score **bits-per-byte** (`loss/(bytes_per_token·ln2)`).

Usage:
`python3 scripts/train_tokenizer.py --version 3 --input data/tinyshakespeare.txt --vocab-size 4000 --out tokenizer/shakespeare_bpe_v3.json`
(flags: `--picky-threshold`, `--no-picky`, `--no-superwords`, `--stage1-fraction`).
`--tokenizer bpe` in `nexai.train` auto-detects v2 vs v3 files. Tests:
`tests/test_tokenizer_v3.py` (12 tests, pure stdlib).

Measured on tiny Shakespeare (1,115,394 chars, effective vocab 4000 each):
v2 = 315,711 tokens (3.53 chars/token) → v3-lines = 286,655 (3.89) →
**v3-paragraphs = 272,867 tokens (4.09 chars/token)**, 3,704 merges,
216 picky removals, 541 active superwords (e.g. `' to the'`, `' in the'`,
`', and'`). Paragraph units beat line units on compression *and* keep
stage-1 `"\n\n"` tokens reachable (the lines version stranded 8).

Next (measure, don't guess): compare v2 vs v3 (+ picky-only / super-only
ablations) in the sweep with proxy BPB, and only then pick the tokenizer
for the first 1000-step training run.

## References

- Llama 3 paper §3.2 + `meta-llama/llama3/llama/tokenizer.py` (128,256 vocab, 256 specials, pattern) — https://arxiv.org/html/2407.21783v2
- Mistral Tekken docs & `mistral-common` (130k + 1000 control slots, specials never encoded from text) — https://docs.mistral.org.cn/guides/tokenization/
- Dive into Deep Learning §20.6 "Tokenizers at Scale" (V\* formula, measured optima, bits-per-byte) — https://d2l.ai/chapter_lm-data/tokenizers.html
- Scaling Laws with Vocabulary (NeurIPS 2024) — https://proceedings.neurips.cc/paper_files/paper/2024/file/cf5a019ae9c11b4be88213ce3f85d85c-Paper-Conference.pdf
- PickyBPE (EMNLP 2024): remove intermediates by IoS — https://arxiv.org/abs/2409.04599
- SuperBPE (2025): superwords, −33% tokens, +4.0 downstream — https://arxiv.org/abs/2503.13423
- BoundlessBPE (2025): superwords + Picky pruning — https://arxiv.org/abs/2504.00178
- Objective vs Search disentangling BPE/Unigram (2026): bottom-up wins BPB — https://aclanthology.org/2026.emnlp-main.2307.pdf
- Byte Latent Transformer (ACL 2025): entropy patches, no fixed vocab — https://aclanthology.org/2025.acl-long.453/
- GPT-4o unreachable tokens / o200k pre-tokenizer anatomy — https://tokencontributions.substack.com/p/unreachable-tokens-in-gpt-4o
- Tokenizer engineering / artifact bundles & threat model — https://coltmercer.github.io/open-llm-engineering/02-tokenization/04-tokenizer-engineering/
- Sebastian Raschka, "Implementing BPE From Scratch" (2025) — https://sebastianraschka.com/blog/2025/bpe-from-scratch.html
- Karpathy, `minbpe` (minimal byte-BPE reference, `allowed_special` footgun warning) — https://github.com/karpathy/minbpe
