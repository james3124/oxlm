# First Code Pretrain — Config Decision (draft, pending GPU/data scale-up)

Written while Phase-3 decontamination/v3/packclean run. Corpus reality first:
our packed deduped corpus is **18.46M tokens**. That is a *pilot* corpus —
Chinchilla-optimal for it would be a ~1M-param model at 20 tok/param. Anything
bigger is intentionally over-parameterized for a pipeline pilot and needs
multi-epoch training + a data scale-up before it means more.

## Candidate configs (vocab 16k tied embeddings, GELU MLP 4×, MHA unless noted)

Non-embedding params ≈ `L × 12 × d²` (attn 4d² + MLP 8d²), embedding = `V × d`.

| Config | d | L | Ctx | Params (approx) | Embedding share | Role |
|---|---|---|---|---|---|---|
| Pilot-20M | 384 | 8 | 1024 | ~20.7M (emb 6.14M + pos 0.39M + blocks 14.2M) | 30% | First real code pretrain candidate |
| Mid-47M | 512 | 12 | 2048 | ~47M (emb 8.19M + blocks 37.7M) | 17% | After data scale-up starts |
| 100M-class | 768 | 12 | 2048 | ~99M (emb 12.3M + blocks 84.9M) | 12% | First "serious" run — needs ≥2B tokens to justify |

## Token budget vs corpus

- Pilot-20M, 5 epochs over 18.4M packed tokens = 92M tokens seen ≈ **1.1×10¹⁶ FLOPs** (`6·N·T`). 
  - GPU (H100-class, ~35% MFU): tens of minutes.
  - This CPU (2 threads): days. **CPU is for smoke steps only** (already verified: 1/2/10-step runs).
- Epochs beyond ~4 on 18M tokens mostly memorize; treat pilot quality as a floor/pipeline check, not a capability claim. Eval = held-out code perplexity/BPB + our 20 decontaminated problems (pass@1 will be near zero at this scale — informative, not discouraging).

## Gate before the 100M-class run: data scale-up

Target ≥1GB Rust text (~300M tokens) before exceeding ~50M params:
- Download more crates (crates.io `.crate` tarballs for popular Rust crates, same license filter + per-crate caps as `build_rust_corpus.py`), plus additional GitHub Rust repos if licensing allows.
- Re-run the same pipeline: build → exact dedup → near-dedup → decontaminate → pack (all scripts exist).

## Decisions locked for Pilot-20M (when a GPU is available)

- Tokenizer: `code_bpe_v2_16k` (bundled); v3-8k comparison pending in current chain — if v3 wins held-out chars/token + proxy BPB, revisit before pilot.
- Data: `packclean` shards (decontaminated, doc-shuffled), EOS-separated docs, last-10% val after shuffle = mixed sources.
- Objective: causal LM majority + FIM minority once FIM formatting is added to packing (specials already reserved).
- Training: AdamW (0.9/0.95), cosine schedule, bf16 + FlashAttention-2 on GPU, `--save-every` periodic checkpoints, `--threads` n/a on GPU.
- Success metrics: val BPB vs the 18M-token corpus baselines; generation samples compile-rate spot check; **not** HumanEval pass@1 expectations at 20M params.

## Explicit non-goals for the pilot

No MoE/MLA/SSA/MTP in the pilot architecture (flags exist; pilot is the dense control).
No RL/GRPO yet (Phase 6, after SFT exists). No multi-GB data before the pilot proves the loop.
