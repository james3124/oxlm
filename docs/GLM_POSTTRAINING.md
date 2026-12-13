# GLM Post-Training Design — Research Notes for oxlm Phase 6

Sources (searched 2026-12-13):
- **GLM-4.5 technical report** — arXiv:2508.06471 (primary; §3 Post-Training: Expert Model Iteration)
- **GLM-5 report** — arXiv:2602.15763 (sequential Reasoning→Agentic→General RL + on-policy cross-stage distillation)
- ChatGLM/GLM-4 report — arXiv:2406.12793 (earlier SFT+RLHF recipe, authentic-data stance)
- **slime** — Z.ai's open RL framework (Megatron train + SGLang rollout + Data Buffer), used behind GLM-4.5→5.x

## The GLM-4.5 design in one picture

```
Base model (23T tokens: 15T general + 7T code/reasoning continual)
  + Mid-training (repo-level code 4K→32K, ~500B synthetic reasoning, long-context/agent →128K)
        │
STAGE 1 — EXPERT TRAINING (3 specialists, each: cold-start SFT → expert RL)
  ├─ Reasoning expert   (math/code/science, verifiable rewards)
  ├─ Agent expert       (search QA + SWE coding, execution/verifiable rewards)
  └─ General-chat expert (instruction following, function calling, pathology fixes)
        │
STAGE 2 — UNIFIED TRAINING
  Overall SFT: distill all experts' outputs (millions of samples, long-CoT +
  direct-answer mix = hybrid thinking/non-thinking modes) → General RL
        │
  Iterative self-distillation loops throughout: RL responses replace the
  cold-start SFT data → retrain SFT → resume RL on harder tasks.
```

## Stage 1 details worth stealing

**Cold-start SFT:** small, high-quality extended-CoT data per expert — just enough
chat/reasoning/tool basics *before* RL. RL without a cold start is R1-Zero's
path (works, but messy output); GLM deliberately cold-starts every expert.

**Rejection sampling (multi-stage filtering):** drop repetitive / too-short /
truncated / wrong-format samples → verify objective answers → reward-model
filter for subjective ones → tool-protocol + terminal-state checks for agents.
Plus two cheap wins measured by GLM:
- **Prompt selection:** dropping the bottom-50% shortest prompts gained +2–4% (math/science) on half the data
- **Response scaling:** ×4 samples on hard prompts gained another +1–2%

**Reasoning RL (GRPO-family, no KL term):**
- **Difficulty curriculum:** stage 1 medium problems (keep reward variance alive — all-pass/all-fail groups teach nothing), stage 2 *extremely hard* ones (`pass@8 = 0` but `pass@512 > 0` — solvable, barely). Staying on moderate problems plateaus.
- **Single-stage at max output length (64K):** progressive length ramps *irreversibly unlearned* long-context ability; train at the target length from the start.
- **Dynamic sampling temperature** (tracks policy entropy) and adaptive clipping.
- **Token-weighted loss for coding:** token-mean beats sequence-mean — finer-grained, stabler gradients, less length bias. ← adopted in our GRPO (see below)

**Agentic RL:** rewards are *verifiable* (search-answer accuracy, SWE test execution), never a bare reward model for agent tasks; malformed tool calls get **zero reward for the whole trace** (process/format penalty); gains transfer to adjacent tool use.

**General RL:** hybrid rewards (rule + human + model) over 7 categories / 33 dimensions / 139 attributes; instruction-following RL with anti-reward-hacking; function-calling RL in two modes (step-wise rules, then end-to-end multi-turn); a final **pathology RL** sweep for rare <1% failures (language mixing, repetition loops, format glitches).

**GLM-5 evolution:** sequential Reasoning RL → Agentic RL → General RL, glued by *on-policy cross-stage distillation* (MOPD) to stop catastrophic forgetting between stages; GRPO+IcePop for train/inference mismatch; erroneous trajectory segments are **masked out of the loss** (learn from corrections without reinforcing errors).

**Infra (slime):** colocated synchronous train+rollout for reasoning RL; disaggregated async (rollout engines + Docker envs keep generating SWE trajectories while trainers update) for agentic RL; BF16 training with block-wise FP8 rollouts; TITO (token-in-token-out) fidelity between rollout and training.

## Mapping to oxlm Phase 6 (scaled honestly)

| GLM element | oxlm adaptation |
|---|---|
| Cold-start SFT (small, extended CoT) | ✅ `oxlm/sft.py` — Tesslate `reasoning` fields rendered as `<think>…</think>` (filter to Rust-response subset first; sampled rows were mostly JS/React) |
| Rejection sampling, multi-filter | ✅ `scripts/rejection_sample.py` — ours filters by execution (compile+tests), stronger than format filters; dedup/short/format checks are the next adds |
| Prompt selection by difficulty | ⏭️ From rejection stats: frontier = problems with 1..k−1 passes (skip all-pass/all-fail for GRPO) |
| Difficulty curriculum (pass@8=0, pass@512>0) | ⏭️ GRPO stage 2: resample hard problems with larger G before declaring them unsolvable |
| Token-weighted code loss | ✅ Adopted in `scripts/grpo_train.py` (`clipped_surrogate_loss(..., lengths=)`) |
| Single-stage max-length RL | ✅ Fixed `max_new_tokens`; raise only via context training, never ramp during RL |
| Iterative self-distillation | ⏭️ Loop: rejection-SFT → GRPO → regenerate SFT data from GRPO model → SFT → GRPO harder set |
| Expert → unified distillation | ⏭️ Later only: our first "expert" is coding-only (the mission); general/reasoning experts are post-scale luxuries |
| Hybrid rewards / reward models | ❌ Not at our scale — execution pass/fail is our ORM; rule rewards only |
| Pathology RL | ⏭️ Cheap version: add repetition/language-mix checks to the rejection filter |
| slime async infra | ❌ Single-GPU colocated sequential rollouts (our `sample_completions` loop) is the honest analogue at this size |

**Key takeaway to copy:** define the data/verifier pipeline first (cold-start traces,
execution filters, difficulty frontier), then RL — GLM's gains came from that order, and it's exactly our Phase-6 sequence.
