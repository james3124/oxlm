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
