# NexAi — Build Your Own LLM (starting small)

A from-scratch GPT in PyTorch, built in phases. See [`PLAN.md`](PLAN.md) for the full roadmap.

## Current state

| Phase | Status | What's here |
|---|---|---|
| 0. Setup | ✅ scaffold | repo layout, `pyproject.toml`, env checker |
| 1. Mini-GPT | ✅ code written | `nexai/model.py` (decoder-only GPT from scratch), `nexai/train.py`, `nexai/generate.py`, char tokenizer, tiny sample corpus, tests |
| 2. BPE tokenizer | ✅ code + trained on sample | `nexai/tokenizer_bpe.py` (byte-level BPE, pure stdlib), `scripts/train_tokenizer.py`, `tokenizer/bpe.json` (800 tokens from `data/sample.txt`) |
| 2b. BPE on Shakespeare | ✅ trained (v2) | `tokenizer/shakespeare_bpe.json` — 4000 vocab, 3.53 chars/token on 1.1MB corpus; v1 kept as `*_v1.json` (3.23) |
| 2c. Tokenizer research | ✅ done | `TOKENIZER_DESIGN.md` — frontier designs (Llama 3, Tekken, o200k, SuperBPE, PickyBPE) + our v2 spec; `scripts/audit_tokenizer.py` |
| 2d. BPE v3 | ✅ trained | `nexai/tokenizer_v3.py` — PickyBPE pruning + SuperBPE superwords (paragraph units), event-replay encoding; `tokenizer/shakespeare_bpe_v3.json` = **4.09 chars/token** (v2: 3.53), 216 removals, 541 superwords; `scripts/vocab_sweep.py` (bits-per-byte sweep); tests |
| 3. Rust code corpus | 🟡 build+dedup+tokenizer+packing done | `scripts/build_rust_corpus.py` → `data/code_corpus/` (65.7MB) → `scripts/near_dedup.py` → `data/code_corpus_dedup/` (63MB, 5,274 docs) → code BPE **16k** trained+bundled (held-out 2.93–3.45 ch/tok vs Shakespeare 1.49–1.71) → `scripts/pack_corpus.py` → packed shards (**18.46M tokens**, `train.py --data-bin` verified); see `docs/PHASE3_RUST_CORPUS.md`. Remaining: decontamination vs code evals, v3-code tokenizer comparison, first code-pretrain config |
| 3+. Data / pretrain / SFT / serving | ⬜ later | see PLAN.md |

## Layout

```
nexai/
  model.py            # GPT from scratch (attention, blocks, generate)
  tokenizer_char.py   # Phase 1 char tokenizer
  tokenizer_bpe.py    # Phase 2 byte-level BPE (our own, stdlib only)
  tokenizers.py       # factory: pick char | bpe, load from checkpoint
  data.py  utils.py   # batching, LR schedule, device, loss estimation
  train.py  generate.py
configs/tiny.json     # default tiny-model hyperparameters
data/sample.txt       # bundled 5.8KB corpus (smoke tests, works offline)
scripts/
  check_env.py            # verify Python/torch/device + forward pass
  download_tinyshakespeare.py
  train_tokenizer.py      # train BPE on any text file
  tokenize_demo.py        # interactive tokenizer playground
  build_rust_corpus.py    # Phase 3: Rust code corpus (cargo .rs + rustdoc src + docs)
  corpus_stats.py         # corpus statistics report
tokenizer/
  bpe.json                # trained on sample.txt
tests/                    # unittest suites (tokenizer tests need no torch)
checkpoints/              # gitignored training outputs
```

## Setup

```bash
# 1. venv + PyTorch (CPU wheel is fine for Phase 1/2; CUDA build on a GPU box)
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt        # or: pip install -e .

# 2. Verify environment (device auto-detected: cuda > mps > cpu)
python3 scripts/check_env.py

# 3. Tokenizer tests (pure stdlib, no torch needed)
python3 -m unittest tests.test_tokenizer_bpe -v
```

## Our BPE tokenizer (Phase 2)

Byte-level BPE written from scratch in `nexai/tokenizer_bpe.py` — no `tokenizers`/`tiktoken` dependency. Design rationale + frontier research (Llama 3, Mistral Tekken, GPT-4o o200k, SuperBPE, PickyBPE): see [`TOKENIZER_DESIGN.md`](TOKENIZER_DESIGN.md).

- **Vocab layout:** ids `0–255` = raw UTF-8 bytes (nothing is ever out-of-vocab, no `<unk>`), then merged tokens in the order learned, then **256 reserved specials** (11 named: `<|bos|>`, `<|eos|>`, `<|pad|>`, `<|eot|>`, chat/tool roles… + reserved fillers, Llama-3 style). Exact vocab size always honoured.
- **Pre-tokenizer (v2):** Llama-3-style — digits in fixed ≤3 groups with no leading-space glue (`2026`/`2031` segment identically), case-insensitive contractions, punctuation absorbing trailing newlines. The regex is stored *in* the tokenizer file and used on load.
- **Training:** count pre-tokens → iteratively merge the most frequent adjacent pair (inverted pair→chunk index, 1.1MB in ~40s).
- **Encoding:** merges lowest-rank-first; special-token strings are ordinary data unless `allowed_special=True` (framing inserts control IDs). **Decoding:** ids → bytes → UTF-8 (lossless round-trip, incl. emoji/CJK never seen in training).
- **Audit:** `python3 scripts/audit_tokenizer.py --file tokenizer/shakespeare_bpe.json` — bytes/token, never-emitted/rare (glitch-candidate) tokens, unreachable merged tokens, digit segmentation.

```bash
# Train on the bundled sample (offline, <1s) -> tokenizer/bpe.json
python3 scripts/train_tokenizer.py --input data/sample.txt --vocab-size 800

# v3 (PickyBPE + SuperBPE): effective vocab 4000 on Shakespeare
python3 scripts/train_tokenizer.py --version 3 --input data/tinyshakespeare.txt \
    --vocab-size 4000 --out tokenizer/shakespeare_bpe_v3.json

# Vocab-size sweep scored by bits-per-byte (add --proxy-steps 300 for proxy BPB)
python3 scripts/vocab_sweep.py --input data/tinyshakespeare.txt \
    --vocab-sizes 1000,2000,4000,8000 --version 3

# Train on tiny Shakespeare (1.1MB) -> tokenizer/shakespeare_bpe.json
python3 scripts/download_tinyshakespeare.py
python3 scripts/train_tokenizer.py --input data/tinyshakespeare.txt \
    --vocab-size 4000 --out tokenizer/shakespeare_bpe.json

# Play with it
python3 scripts/tokenize_demo.py "Hello world, tokenization is fun!"
python3 scripts/tokenize_demo.py --file tokenizer/shakespeare_bpe.json   # REPL
```

Sample-corpus result (v2): 5,811 chars → 2,485 tokens (2.34 chars/token), vocab 800 exact. Shakespeare result (v2): 1,115,394 chars → 315,711 tokens (**3.53 chars/token**, vs v1's 3.23). Audit of the Shakespeare v2 tokenizer: 3,328/3,744 base tokens emitted, 416 never-emitted (unused bytes + junk intermediates — PickyBPE candidates for v3), 0 unreachable merged tokens.

## Train the mini-GPT

```bash
# Phase 1 smoke test (char-level, CPU-friendly)
python3 -m nexai.train --data data/sample.txt --steps 200 --out checkpoints/tiny.pt
python3 scripts/check_env.py && python3 -m unittest discover -s tests -v

# Phase 1 on Shakespeare, char-level
python3 scripts/download_tinyshakespeare.py
python3 -m nexai.train --data data/tinyshakespeare.txt --steps 5000 \
    --out checkpoints/shakespeare_char.pt

# Phase 2: same model, trained on BPE tokens instead of characters
python3 -m nexai.train --data data/tinyshakespeare.txt --tokenizer bpe \
    --tokenizer-path tokenizer/shakespeare_bpe.json --steps 5000 \
    --out checkpoints/shakespeare_bpe.pt

# Generate (tokenizer kind is read from the checkpoint)
python3 -m nexai.generate --checkpoint checkpoints/shakespeare_bpe.pt \
    --prompt "ROMEO:" --tokens 300 --temperature 0.8
```

**Lock the tokenizer before a training run.** Changing it afterwards invalidates the checkpoint — that's the Phase-2 rule from PLAN.md.

### DeepSeek-style architecture options (all default off = vanilla baseline)

Implemented in `nexai/model.py` behind `GPTConfig` flags + CLI (see `TOKENIZER_DESIGN.md` for the tokenizer side and `PLAN.md` for the gating rationale):

```bash
# MTP: auxiliary heads predict t+2, t+3, ... (A/B against the vanilla baseline at same seed/steps)
python3 -m nexai.train --data data/tinyshakespeare.txt --tokenizer bpe \
    --tokenizer-path tokenizer/shakespeare_bpe_v3.json --steps 1000 --mtp-depth 1

# GQA: fewer KV heads (smaller KV cache)
python3 -m nexai.train ... --attn-type gqa --n-kv-heads 1

# MLA: latent KV compression (training form; production absorption is a serving-time optimization)
python3 -m nexai.train ... --attn-type mla --kv-latent-dim 32

# MoE: shared expert + routed experts, aux-loss-free bias balancing (no auxiliary loss)
python3 -m nexai.train ... --moe-experts 8 --moe-topk 2 --moe-shared-experts 1

# SSA-style sparse attention: dynamic top-k completed-block selection + local window + sinks
# (educational 1-level indexer; true subquadratic routing needs a hierarchical tree — see PLAN.md)
python3 -m nexai.train ... --attn-type ssa --ssa-block-size 16 --ssa-topk-blocks 2 \
    --ssa-local-window 32 --ssa-sinks 4
```

Tests: `.venv/bin/python -m unittest tests.test_deepseek_arch -v` (GQA/MLA/MoE-bias-rotation/MTP loss-decomposition + causality).

## Use as a package (for other people)

The tokenizer is pure stdlib — **zero required dependencies**. PyTorch is an optional extra:

```bash
pip install .            # tokenizer only (importable anywhere)
pip install .[train]     # + PyTorch for training / running the GPT
pip install .[hub]       # + Hugging Face Hub loading by repo id
```

```python
from nexai import load_bundled_tokenizer, load_tokenizer

tok = load_bundled_tokenizer()          # tokenizer JSON bundled in the wheel (nexai/data/)
ids = tok.encode('fn main() { println!("hi"); }')
assert tok.decode(ids) == 'fn main() { println!("hi"); }'

tok = load_tokenizer("tokenizer/code_bpe_v2_16k.json")  # local file; v2/v3 auto-detected
tok = load_tokenizer("nexai/code-bpe-16k")              # HF Hub repo id (once published)
```

Bundled today: `code_bpe_v2_8k.json` (8k vocab trained on the Rust code corpus, 3.49 chars/token in-sample, 2.68–3.12 on held-out code vs 1.47–1.57 for the Shakespeare tokenizer) — the loader prefers it automatically. `shakespeare_bpe_v3.json` is also bundled as a demo alternative (`load_bundled_tokenizer("shakespeare_bpe_v3")`).

**Publishing (when ready, needs accounts):**
- PyPI: `python -m pip install build twine && python -m build && twine upload dist/*`
- HF Hub: upload the tokenizer JSON as `tokenizer.json` to repo `nexai/code-bpe-16k`; `load_tokenizer("nexai/code-bpe-16k")` then works for anyone with `nexai[hub]`.

Verified locally: editable install + import from outside the repo, wheel contains `nexai/data/*.json`, round-trip encode/decode of Rust code.

## Notes / next steps

1. PyTorch isn't installed in every sandbox — `check_env.py` tells you exactly what's missing. On a GPU box install the CUDA wheel from https://pytorch.org/get-started/locally/
2. Phase 2 done (v2): Shakespeare BPE = 4000 vocab (256 bytes + 3488 merges + 256 reserved specials), 1,115,394 chars → 315,711 tokens (3.53 chars/token), lossless round-trip verified. Research: `TOKENIZER_DESIGN.md` (v3 candidates: PickyBPE pruning, SuperBPE superwords, vocab sweep by bits-per-byte).
3. Next per PLAN.md: either (a) smoke-train the mini-GPT on BPE tokens (`--tokenizer bpe --tokenizer-path tokenizer/shakespeare_bpe.json`), then Phase 3 data pipeline (FineWeb slice, dedup, tokenized shards), then the 125M pretrain.
