# Kimi K3 — Design Summary (research notes)

Sources (searched 2026-12-13): Kimi K3 tech report arXiv:2607.24653 (Jul/Aug 2026), Moonshot K3 repo/model card, K2.5 report arXiv:2602.02276 for the intervening RL changes. Companion: `docs/KIMI_DESIGN.md` (k1.5/K2 lineage).

## Headline numbers

- **2.8T total / 104B activated** MoE, 93 layers (1 dense + 92), hidden 7168, 96 heads, vocab 160K, **1,048,576-token context**, native vision (MoonViT-V2, 401M).
- Claimed **~2.5× scaling efficiency vs K2** — defined as horizontal gap in fitted scaling-law FLOPs at equal validation loss (not speed, not per-module attributed; total pretrain tokens/GPU-hours not disclosed in analyses).
- Still trails Claude Fable 5 / GPT-5.6 Sol in Moonshot's own suite; leads open models elsewhere.

## Architecture: three information-flow axes reworked at once

1. **Sequence — Hybrid Attention (69 KDA + 24 Gated MLA, repeating 3×KDA : 1×MLA, final layer MLA):**
   Kimi Delta Attention = linear attention with delta-rule state updates and a **fixed-size recurrent state** (128×128/head-class) instead of a growing KV cache — cheap long-sequence mixing; every 4th layer is global softmax MLA for exact retrieval. Gated MLA adds output gating.
2. **Depth — Attention Residuals (AttnRes):** instead of uniformly summing all previous block outputs (standard residual stream), each block *learns to attend over* embedding + previous block outputs (block size 12, learned pseudo-queries) — selective cross-depth retrieval.
3. **Width — Stable LatentMoE:** experts live in a 3584-dim latent space; **896 routed experts, top-16 active**, 2 shared; SiTU-GLU bounded activation (β₁=4, β₂=25) + Quantile Balancing keep ultra-sparse routing stable/balanced (replacing heuristic load-balancing knobs).

Plus: **Per-Head Muon** (MuonClip's successor — per-head optimizer adaptation), MoonViT-V2 trained from scratch with next-token prediction (no contrastive pretrain), MXFP4 weights / MXFP8 activations **quantization-aware training from the SFT stage onward**.

## Pre-training

- Native multimodal (text/image/video interleaved) next-token prediction from scratch — vision isn't bolted on.
- Re-fitted scaling law for the new architecture; progressive context extension **8K → 1M** (vs K2's 4K→32K anneal + YaRN-to-128K).

## Post-training: 9 experts → MOPD → 1 model

```
SFT cold start (XTML template, QAT from this stage)
  → RL: 3 domains × 3 effort levels = 9 expert models trained in parallel
       domains: general (reasoning/faithfulness/search/knowledge/vision),
                general agents (long-horizon assistant, deep research, writing),
                coding agents (SWE, coding experience, kernels, web dev)
       efforts: low / high / max (per-problem token budget trained in:
                reward = −1 if trajectory exceeds τ·b₀(x); max first, anneal τ down)
  → MOPD (Multi-teacher On-Policy Distillation): student generates own rollouts;
    per-token clipped log-ratio reward vs the matching domain×effort teacher
    consolidates all 9 into the single K3 model (low/high/max at inference)
```

RL system details that carry over from k1.5/K2.5:
- **Partial rollouts:** generation pauses when fraction λ of trajectories finish; paused rollouts resume next iteration (sandbox state persisted in AgentENV microVMs — 51M sandbox instances claimed); per-token regularization tolerates the resulting staleness/off-policyness.
- **Agentic GRM:** tournament-style pairwise comparisons with rubric scorepads for non-verifiable tasks (K2.5's mechanism, reused).
- **Environment Scaling (TaskSynth):** knowledge-graph-built task trees; five verifiable environment classes (programmatic QA, kernel opt with correctness+performance+hacking-detection, personal-assistant mock worlds, autonomous execution with public+hidden verifiers, web dev with deterministic checks); *white-box harness swapping* (train across different agent shells — Kimi Code/Claude Code/Codex-style interfaces — so capability is harness-invariant).
- Reasoning effort is a **trained budget**, not just inference truncation (contrast Qwen3's emergent budget).

## Infra (the other half of the paper)

FlashKDA kernels, MoonEP (perfectly-balanced expert-parallel comms, static shapes, no host sync on critical path), Mooncake serving, hybrid KDA/MLA prefix cache in vLLM, fleet scheduler; deployment recommended on 64+ accelerator supernodes.

## OxLM relevance

| K3 element | For us |
|---|---|
| Hybrid linear+softmax attention (KDA 3:1 MLA) | ⏭️ Phase 9 long-context blueprint: fixed-state layers for cheap length + periodic global layers for retrieval — the pattern to evaluate vs our `attn_type="ssa"` block selection at 32K+ |
| AttnRes (learned cross-depth retrieval) | ⏭️ Research note only; standard residuals until depth becomes our bottleneck |
| Stable LatentMoE + quantile balancing | ⏭️ When MoE experiment happens: bounded activation + quantile-based balancing beats aux-loss knobs; our current MoE uses DeepSeek-style bias balancing (GLM/DeepSeek recipe) |
| Per-Head Muon / MuonClip | ⏭️ Optimizer experiment candidate (see KIMI_DESIGN.md); QK-norm is the cheap first step if attention logits destabilize |
| 9 experts → MOPD | ✅ Concept adopted: our Phase-6 loop is the miniature (specialize by execution-verified coding → distill back via SFT). MOPD's per-token log-ratio reward ≈ our GRPO machinery + teacher logp |
| Effort budgets trained via reward −1 over budget | ⏭️ Cheap to add to our GRPO: per-problem token budget, −1 (or 0) reward if exceeded — combines with k1.5 length penalty |
| Partial rollouts + sandbox persistence | ⏭️ Only at long-horizon agent RL scale (Phase 9) |
| MXFP4 QAT from SFT | ❌ Skip: pilot-scale serving is bf16/fp16; revisit at deployment scale |

**Convergence note:** GLM (experts→self-distill), Qwen (strong→weak distill), and Kimi (9 experts→MOPD) all land on *specialize first, distill into one model second*. Our Phase 6 (single coding expert → rejection/GRPO → self-distillation loop) is the same shape at pilot scale.

## Implemented in oxlm (Phase 5 architecture options)

All behind `GPTConfig` flags, legacy defaults unchanged; see `tests/test_kimi_k3_arch.py` and `configs/k3lite.json`:

- **`attn_type="hybrid"`** — 3× `KDAAttention` (gated delta-rule linear attention, sequential reference implementation, fixed-size state) + 1× MLA (Gated-MLA-lite via our existing MLA branch), final layer always MLA. No short-conv (documented simplification vs K3).
- **`attn_type="hybrid_dsa"`** (K3.1/Qwen4 endpoint, added later) — same 3×KDA pattern with DSA indexer quarters instead of MLA; plus standalone `attn_type="dsa"`, `qk_norm=True`, and `ngram_vocab_size>0` hashed bigram/trigram embeddings. See `docs/QWEN4_DESIGN.md` and `tests/test_qwen4_arch.py`.
- **`attn_residuals=True`** — Attention Residuals: each block's input is a learned softmax-weighted mix of the embedding and all previous block outputs (per-block pseudo-query vector).
- **`moe_latent_dim`** — Stable LatentMoE-style shared down/up projections around routed+shared experts operating in latent space.
- **`mlp_type="situ"`** — exact SiTU-GLU: `β₁·tanh(g/β₁)·σ(g) ⊙ β₂·tanh(u/β₂)` with β₁=4, β₂=25 (bounded output ≤100, ≈SwiGLU near origin).
- **`moe_balance_mode="quantile"`** — per-expert score-quantile thresholds stored as the routing bias (vs DeepSeek-style `bias` nudging).

Not implemented (scale-gated): Per-Head Muon/MuonClip optimizer, MXFP4 QAT, FlashKDA-class kernels (our KDA is a correctness reference loop), 1M-context training.

## K3.1-Pro delta + code-level findings (studied 2026-12-13 from the HF repo)

`moonshotai/Kimi-K3.1-Pro` (113 files; implementation in `transformers` as `kimi_k31`, repo ships config/tokenizer/processor code only):

- **Gated DSA replaces Gated MLA** in the quarter layers: `dsa_config` lists 24 DSA layers (every 4th from layer 4, plus final 93), `index_topk=2048`, `index_head_dim=128`, `index_num_heads=32`, `index_rope_dim=0` — i.e. Kimi converged to the same sparse-attention endpoint as Qwen4 (indexer-selected tokens) for its global layers.
- **MLA split formulation** in the remaining config surface: separate `qk_nope_head_dim` / `qk_rope_head_dim` (partial rotary by construction), `q_lora_rank=1536`, `kv_lora_rank=512`, `mla_use_nope`, `mla_use_output_gate`.
- **MoE routing:** grouped top-k (`use_grouped_topk`, `num_expert_group`, `topk_group`), `moe_router_activation_func`, `moe_renormalize`, `routed_scaling_factor=1.0`, `latent_moe_use_norm=true`, `first_k_dense_replace=1`, `moe_layer_freq`.
- **Activation:** `hidden_act="situ"` at text-config level with `activation_situ_beta=4.0`, `activation_situ_linear_beta=25.0` — SiTU is the default activation, not just experts.
- **MTP:** `num_nextn_predict_layers` (next-N prediction heads, cf. Qwen4's 1-layer MTP).
- **`encoding_k3.py` (741 lines) — XTML chat encoding:** same segment IR pattern as Qwen4's encoder (`EncodeSegment(text, allow_special)`), structural markers as tiktoken specials (`<|open|>`, `<|close|>`, `<|sep|>`, `<|end_of_msg|>`, `<|kimi_image_placeholder|>`) while user/tool text stays ordinary; thinking efforts validated as `{low, high, max}` in the encoder itself. (`configuration_kimi_k3.py`, 277 lines, defines `KimiLinearConfig` defaults.)
- **Usage contract:** `reasoning_effort` (low/high/max, default max) + **preserved thinking history** — multi-turn calls must pass back the complete assistant message including `reasoning_content` and `tool_calls` verbatim.

**OxLM takeaways:** (1) our hybrid should grow a `hybrid_dsa` variant (DSA quarters instead of MLA) — config in `docs/QWEN4_DESIGN.md` has the indexer field shapes; (2) segment-IR chat encoding with labels is now confirmed by *both* labs' shipped code — our SFT rendering should keep protocol-only specials (already does); (3) preserve-thinking multi-turn is the serving contract to copy when we ship chat inference.
