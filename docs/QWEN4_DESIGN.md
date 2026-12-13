# Qwen4-35B-A3B — Design Summary (research notes)

Source: HF model card `Qwen/Qwen4-35B-A3B` (studied 2026-12-13), architecture paper cited there:
*On the Design of Qwen3.8-Next Architecture* (Qwen Team, Aug 2026). Companion docs:
`docs/KIMI_K3.md`, `docs/GLM_POSTTRAINING.md`.

## Identity

- 35B total / **3B activated** (+20B n-gram embedding params + 2B MTP — safetensors ~57B stored), 40 layers, hidden 2048, vocab 248,320 (padded), **1,048,576 native context**, causal LM + vision encoder, Apache-2.0, post-trained release (MTP module updated 2026-12-07 for generation speed, main weights unchanged).

## Architecture (the interesting part)

```
10 blocks × [ 3 × (Gated DeltaNet → MoE) → 1 × (Qwen Sparse Attention → MoE) ]
```

- **Gated DeltaNet (linear attention, 30 of 40 layers):** 32 V heads / 16 QK heads, head_dim 128. Same gated-delta-rule family as Kimi KDA — fixed-size recurrent state, O(T) sequence mixing.
- **Qwen Sparse Attention (10 of 40 layers):** 16 Q heads, **2 KV heads** (extreme GQA), head_dim 256, RoPE on 64 of those dims (partial rotary), plus an **MQA indexer** (4 query heads, 1 shared key head, dim 128) that scores/selects **512 blocks / 2048 tokens** per query — i.e. DeepSeek-style sparse attention (DSA), not block-mean heuristics.
- **MoE:** 256 experts, **8 routed + 1 shared** active, expert intermediate dim 512 (fine-grained small experts).
- **Gated Residual:** 4 residual branches with bottleneck rank 256 — a learned, gated alternative to plain residual summation (conceptual cousin of Kimi AttnRes depth-mixing).
- **N-gram embeddings:** 10M-entry bigram/trigram embedding table injected at layer 2 — memorization capacity for common token sequences *without* extra compute/memory in attention/MLP. (MiniLM hashed n-gram embeddings in the literature show the same trick at small scale.)
- **MTP:** 1 layer trained with multiple prediction steps; the Dec 2026 update retrained just this module for speculative-decoding speed.

## Serving / usage design

- Reference tokenizer is a **tiktoken-based BPE with control tokens distinguished at ID level** (`trust_remote_code=True`); a Jinja `tokenizer-compat/` produces the same text but different IDs — text-identical ≠ token-identical.
- **Thinking control API-level:** `reasoning_effort ∈ {xhigh, high (default), low, off}` (+ legacy `enable_thinking=False` ≡ off), `preserve_thinking` on by default — multi-turn requires passing the full assistant message incl. `reasoning_content` back (same contract as Kimi K3.1).
- Recommended sampling differs by mode: thinking `temp=1.0, top_p=0.95`; non-thinking `temp=0.7, top_p=0.80, presence_penalty=1.5`.
- Long-output guidance: up to 262K reasoning tokens + 131K final-response tokens within the 1M window.

## Convergence across labs (the meta-lesson)

| | Kimi K3/K3.1 | Qwen4 | GLM-4.5/5 |
|---|---|---|---|
| Linear-attn layers | 69 KDA | 30 Gated DeltaNet | — (MLA full attn) |
| Global layers | 24 Gated MLA → **Gated DSA in 3.1** | 10 Qwen Sparse (DSA + indexer) | MLA everywhere |
| Ratio | 3:1 | 3:1 | — |
| Depth mixing | AttnRes (learned retrieval over blocks) | Gated Residual (4 branches) | standard residuals |
| Width | LatentMoE 896 experts, top-16 | MoE 256 experts, top-8+1 shared | MoE (DeepSeek-style routing) |
| Extra capacity | — | **n-gram embeddings (10M)** | — |
| Effort control | low/high/max trained budgets | reasoning_effort + preserve_thinking | hybrid thinking/non-thinking modes |

Independent labs converged on: **mostly linear attention + periodic sparse/global attention, fine-grained MoE, and trained effort budgets.** Kimi K3.1 even replaced its MLA quarters with Gated DSA — the same endpoint as Qwen4's sparse quarters.

## OxLM mapping

| Qwen4 element | OxLM status |
|---|---|
| 3:1 linear:global hybrid | ✅ Implemented analog: `attn_type="hybrid"` (3× KDA-lite delta-rule + 1× MLA) and `attn_type="hybrid_dsa"` (3× KDA + 1× DSA, the K3.1/Qwen4 endpoint), `tests/test_kimi_k3_arch.py` + `tests/test_qwen4_arch.py`. Ours is a sequential reference loop, not a chunkwise kernel |
| Gated DeltaNet | ✅ KDA-lite covers the gated delta-rule family (decay+write gates, delta error update, output gate); no short-conv (documented simplification) |
| Sparse attention w/ indexer (DSA) | ✅ Implemented lite: `attn_type="dsa"` — MQA lightning indexer (shared key head), shared top-k token selection per query (plus always-on local window + sinks reusing `ssa_*` fields), KL(main‖indexer) aux loss wired into GPT loss at `dsa_aux_weight`. Older block-mean `attn_type="ssa"` remains for comparison |
| Gated Residual | 🟡 Cousin implemented: `attn_residuals=True` (AttnRes softmax depth-mixing). Gated-residual branches are the alternative formulation |
| MoE 256/top-8+shared | ✅ Flags exist (`moe_experts/topk/shared`, bias or quantile balancing, latent option) |
| N-gram embeddings (layer 2) | ✅ Implemented lite: `ngram_vocab_size>0` — hashed bigram/trigram table (integer hashing, half/half split), summed and injected after block 0 (input of layer 2) with a learnable scale. Causal (position i sees tokens ≤ i). Rejected in combination with AttnRes (v1) |
| MTP 1 layer, multi-step | ✅ `mtp_depth` implemented (DeepSeek-style); Qwen's Dec-2026 MTP-only refresh is a serving optimization we can copy later (retrain just MTP heads for speculative decoding) |
| QK-norm / partial RoPE (64/256 dims) | ✅ QK-norm implemented: `qk_norm=True` applies RMSNorm per head to Q/K before RoPE. Partial rotary (rope on a dim subset) not yet implemented |
| Effort levels in API (`reasoning_effort`, preserve thinking) | ⏭️ Phase 6 chat-template work: our `/think`/`/no_think` fusion flags are the training-side equivalent; preserve-thinking = always round-trip `reasoning_content` in multi-turn inference |

**Bottom line:** our current flag set (hybrid KDA/MLA, AttnRes, LatentMoE+SiTU, SSA) already mirrors Qwen4/Kimi-K3's convergent design at toy scale. The two Qwen4-specific ideas — **n-gram embeddings** (quality per FLOP at small scale) and **DSA-style indexer selection** — are now implemented as lite reference versions (`ngram_vocab_size`, `attn_type="dsa"`/`"hybrid_dsa"`, `qk_norm`), covered by `tests/test_qwen4_arch.py`. Trainer flags: `--ngram-vocab-size`, `--dsa-index-heads/--dsa-index-dim/--dsa-topk-tokens`, `--qk-norm`, `--attn-type hybrid_dsa`.

## Code-level findings (studied 2026-12-13 from the HF repo itself)

Files in `Qwen/Qwen4-35B-A3B` (56 total): **no `modeling_*.py`** — architecture (`Qwen4MoeForConditionalGeneration`, `model_type=qwen4_moe`) is implemented in the `transformers` library. The repo ships config + tokenizer/processor code only.

`config.json → text_config` (exact values):
- `layer_types`: explicit 40-entry list — 30× `linear_attention`, 10× `full_attention`, pattern from index 3 repeating every 4 (`full_attention_interval=4`)
- Linear layers: `linear_num_key_heads=16`, `linear_num_value_heads=32`, key/value head_dim=128, `linear_conv_kernel_dim=4` (short conv, like KDA), `mamba_ssm_dtype=float32` (recurrent state in fp32)
- Sparse layers: 16 Q heads / **2 KV heads**, head_dim=256, `partial_rotary_factor=0.25` (rope on 64/256 dims), indexer: `indexer_n_heads=4`, `indexer_kv_heads=1` (MQA), `indexer_head_dim=128`, `indexer_budget=2048`, `indexer_compress_ratio=4`
- MoE: `num_experts=256`, `num_experts_per_tok` (sic, config key), `moe_intermediate_size=512`, `hidden_act=silu`, plus `shared_expert_intermediate_size`, `router_aux_loss_coef`, `scoring_func`, `routed_scaling_factor` fields
- **N-gram embeddings:** `ngram_size=3`, `ngram_vocab_size_base=10_000_000`, `make_ngram_vocab_size_divisible_by=512`, `heads_per_ngram=8`, `split_ngram_parts`, injected at layer 2 (`ple_layer_ids`, `ple_embed_dim`, `ple_conv_kernel_size` are the per-layer-embedding (PLE) fields around it)
- **Gated residual:** `hc_count=4`, `hc_lowrank=256` (HyperConnection-style gated residual branches, bottleneck rank 256)
- **MTP:** `mtp={hybrid: true, layer_types: [full_attention], num_hidden_layers: 1, rope_theta: 10_000_000}`, `mtp_use_dedicated_embeddings=false`
- Untied embeddings (`tie_word_embeddings=false`), vocab 248,320 padded

`encoding_qwen4.py` (814 lines) — the chat encoder is a **segment IR**: OpenAI messages (+tools) → `EncodeSegment(text, allow_special)` list → only protocol delimiters get `allow_special=True`, so user/tool data *cannot* inject control tokens. API includes `render_tokens_and_labels()` (training labels built into the encoder, exactly our SFT masking design) and assistant-body parsing. This validates our `allowed_special` gating + prompt-masked labels approach at industrial scale.

Tokenizer: reference tiktoken-based BPE (`tiktoken.model` + `tokenization_qwen4.py`, `trust_remote_code`); `tokenizer-compat/` (Jinja + vocab/merges/tokenizer.json) is text-identical but ID-different because the reference implementation distinguishes control tokens at the ID level.
