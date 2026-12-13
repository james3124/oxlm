# Kimi Design — Full-Stack Research Notes for oxlm

Sources (searched 2026-12-13): Kimi K2 report arXiv:2507.20534 · Kimi k1.5 report arXiv:2501.12599 · Kimi K2 blog · Moonlight/MuonClip lineage. Companion: `docs/GLM_POSTTRAINING.md`.

## 1. Architecture (K2)

- **MoE, DeepSeek-V3-shaped:** 1T total / 32B activated per token; 61 layers, **384 experts, 8 routed + 1 shared active** (sparsity 48), **MLA** attention (the DeepSeek-V2/V3 latent-KV design — same family as our `attn_type="mla"` flag), first layer dense.
- **Fewer attention heads than V3** (64): their scaling analysis found doubling heads bought little, and fewer heads is cheaper at long context — a deliberate long-context efficiency choice.
- K2.5/Thinking later: 256K context, interleaved reasoning↔tool cycles (200–300 sequential calls), INT4 quantization-aware training for MoE in post-training.

## 2. Pre-training — the MuonClip story (their headline contribution)

- **Data:** 15.5T tokens. Knowledge text *rewritten in varied styles* with chunk-wise rewriting + fidelity checks; math rewritten as "learning notes" — data quality via transformation, not just filtering.
- **Optimizer MuonClip** (Muon + QK-clip): Muon (orthogonalized momentum SGD) is more token-efficient than AdamW but explodes attention logits more often. QK-clip rescales each head's Q/K weights after the step when the batch max pre-softmax logit exceeds τ=100: `γ_h = min(1, τ/Smax_h)`, applied to both Q and K (split α/(1−α) in K2's formulation) — only offending heads are touched. Result claimed: **zero loss spikes over 15.5T tokens**.
- **Recipe:** WSD schedule — constant LR 2e-4 for 10T tokens (500-step warmup), cosine decay to 2e-5 over 5.5T, weight decay 0.1, global batch 67M tokens, BF16 params + FP32 grad accumulation, some activations FP8 (computation stays out of FP8).
- **Context:** pretrain at 4K → anneal (400B @4K, LR 2e-5→7e-6) → 60B @32K long-context activation → YaRN to 128K.

**OxLM relevance:** our pilot *diverged* (loss 9.7→93). Before blaming only fp16-scaler/LR, note the Kimi lesson: attention-logit explosion is a known instability mode — **QK-norm** (as in GLM-4.5/Qwen3) or QK-clip are the standard fixes to try if the rerun destabilizes again. Muon itself is a candidate optimizer experiment for pretraining (their claim: Muon-pretrained checkpoints also fine-tune best with Muon).

## 3. Post-training lineage

### k1.5 (the reasoning recipe K2 inherits)
```
multimodal pretrain (3-stage, context activated to 131K)
 → vanilla SFT (~1M text + ~1M image-text)
 → Long-CoT SFT warmup (small, verified traces via prompt-engineering + rejection sampling;
    teaches planning / evaluation / reflection / exploration)
 → RL: online mirror-descent variant (group-mean-centered rewards, relative-entropy
    regularization, squared log-ratio penalty — GRPO-like but NOT plain GRPO),
    NO critic / NO MCTS / NO process reward model — search flattened into one trajectory
 → Long2short (optional): model merging (weight average long+short), shortest rejection
    sampling, DPO (shortest-correct positive vs longer-correct>1.5× + wrong negatives),
    long2short RL (length penalty + reduced rollout cap; best accuracy/token Pareto)
```

K1.5 RL details worth copying:
- **Difficulty by pass rate:** sample SFT-completions ×10 at high temp → per-problem success rate = difficulty *relative to current policy*
- **Curriculum sampling** (easy→hard) + **prioritized sampling** (prob ∝ 1−sᵢ, focus on weak problems)
- **Anti-guessing filters:** exclude multiple-choice/true-false/proof formats; drop prompts the model can guess without CoT within 8 tries (verifier false-positives teach shortcuts)
- **CoT reward model** for free-form math equivalence: 98.5% spot-check accuracy vs 84.4% classic RM — verifier quality is a first-class component, not an afterthought
- **Length penalty:** correct-but-longest trajectories get −0.5, shortest correct +0.5 (relative within group) — accuracy-per-token, not accuracy at any cost
- **Partial rollouts:** reuse trajectory prefixes across iterations instead of regenerating long rollouts from scratch (the systems trick that makes 128K RL affordable)

### K2 post-training (agentic turn)
- **SFT with Muon** (their conclusion: Muon-pretrained → Muon fine-tune is best; we use AdamW — fine at our scale, Muon is a later experiment)
- **Large-scale agentic data synthesis:** 3,000+ real MCP tools (GitHub) + 20,000+ synthetic tools (evolved via WizardLM-style category→domain→tool generation) → thousands of agent configs (system prompt × tool subsets) → rubric-based tasks (success criteria + expected tool patterns + checkpoints) → multi-turn trajectories with simulated users + a stateful tool simulator ("world model" with controlled stochasticity) → LLM-judge filtering vs rubric. Real execution sandboxes (Kubernetes, 10k+ concurrent) for coding/SWE trajectories.
- **General RL framework = RLVR gym + self-critic:** binary verifiable rewards (math/STEM/logic/coding/SWE/instruction/faithfulness/safety) **plus** a *self-critique rubric reward* for open-ended tasks — the model pairwise-ranks its own outputs against core/anti-reward-hacking/human rubrics, and the critic is **continually refined on on-policy rollouts from verifiable prompts** (objective signals keep the judge honest).
- **Stabilizers:** task-dependent token budgets with over-budget penalties; an **auxiliary pretraining loss** during RL to limit forgetting/narrow overfitting; sampling-temperature schedule (explore early → reliability late); partial rollouts for long-horizon tasks; colocated train/inference + distributed checkpoint engine (1T-param update <30s claimed).

## 4. GLM vs Qwen vs Kimi — post-training compared

| | **GLM-4.5/5** (Z.ai) | **Qwen3** (Alibaba) | **Kimi K2** (Moonshot) |
|---|---|---|---|
| Signature move | 3 experts → self-distill into 1 hybrid | thinking/non-thinking **fusion in one checkpoint** + strong-to-weak distillation | agentic data synthesis at scale + self-critic RL |
| RL algorithm | GRPO (no KL), token-weighted code loss, IcePop (GLM-5) | GRPO + entropy control, huge batches/rollouts | k1.5 **mirror-descent** variant (not plain GRPO) |
| Difficulty handling | 2-stage curriculum, frontier pass@8=0/pass@512>0 | learnable+hard+held-out query-verifier pairs (3,995 only!) | pass-rate difficulty, curriculum + prioritized (1−sᵢ) sampling |
| Length control | single-stage at max length (64K) | thinking budget = inference truncation (emergent) | length-penalty reward + long2short suite (merge/shortest-RS/DPO/RL) |
| Rewards | rule + human + model hybrid, pathology RL | rule + reference-model judge + reward model | binary verifiers + self-critique rubric (refined on verifiable rollouts) |
| Distillation | experts → unified generalist (self-distillation) | flagship → small models (off-policy SFT + on-policy logit KL, ~1/10 GPU-hrs) | none needed at flagship scale; traces → SFT is the k1.5 warmup |
| Infra | slime (async, disaggregated rollouts) | — | colocated train/inference, partial rollouts |

Common to all three (and already our Phase 6): **cold-start SFT first → verifiable-reward RL → rejection-sampling/self-distillation loops; verifier quality and difficulty calibration are the whole game.**

## 5. OxLM adoption list (from Kimi specifically)

| Kimi element | OxLM status |
|---|---|
| MLA + ultra-sparse MoE arch | ✅ flags implemented (`attn_type=mla`, `moe_*`); dense pilot first by design |
| MuonClip / QK-clip stability | ⏭️ **Next if rerun destabilizes:** add QK-norm first (cheap), QK-clip/Muon as optimizer experiment |
| Pass-rate difficulty + prioritized sampling | ⏭️ Cheap: rejection stats already give per-problem pass rates → GRPO problem sampling ∝ (1−sᵢ), skip all-pass/all-fail groups |
| Length-penalized rewards | ⏭️ Add to GRPO rewards: correct-short bonus / long penalty within group (k1.5 formula) |
| Anti-guessing prompt filters | ✅ Partially: our eval problems are free-form code with specific asserts (no MCQ) |
| Partial rollouts | ⏭️ Only matters at long-context RL; skip until ctx ≥32K RL |
| Self-critic rubric reward | ❌ Skip at our scale — execution verification is stricter; revisit for open-ended chat |
| Agentic synthetic data (tools/agents/rubrics) | ⏭️ Phase 9 territory (tool-use coding agent); our rejection-sampling sandbox is the seed of it |
| Aux pretraining loss during RL | ⏭️ Cheap add later: mix a slice of packed corpus into GRPO batches if forgetting appears |
