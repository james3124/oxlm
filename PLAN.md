# Build Your Own LLM — Execution Plan

> **Status note (2026-12-14):** the toolkit has been rebuilt in Rust (candle,
> CPU-only) and pinned to the Python implementation by oracle tests. Python
> remains the reference and the active training stack — the Kaggle GPU runs
> use it — while the Rust port is parked as the future runnable. See the repo
> README ("Rust build") and `docs/superpowers/plans/2026-12-14-rust-rebuild.md`
> for the port plan and documented deviations. The phases below still describe
> the roadmap.

**Workspace:** `/home/Project/Oxlm` (currently empty — greenfield)
**Goal:** Train, fine-tune, evaluate, and serve your own LLM, in stages you can actually finish solo.

> **Mission (long-term): a coding AI.** Every phase decision below is filtered for that end-state:
> code-first tokenizer/data, fill-in-the-middle + repo-scale context, and post-training with
> *execution-verified* rewards (unit tests pass/fail — the perfect rule-based reward for
> R1-style rejection sampling / GRPO). The Shakespeare runs are Phase 1–2 *training wheels*
> for the pipeline, not the product. End-state shape: completion + chat + repo-aware coding
> assistant/agent, evaluated by test-pass rates (HumanEval/MBPP/SWE-style), not chat vibes.

---

## 0. First Decision: What "Build My Own LLM" Means

There are 3 different projects hiding behind that sentence. Pick your lane — the plan forks here:

| Lane | What you do | Time | Cost | Result |
|---|---|---|---|---|
| **A. Learn-from-scratch (recommended start)** | Write a GPT from scratch in PyTorch, train a tiny model on real text | 2–4 weeks | $0–100 (1 GPU) | You *understand* LLMs end-to-end |
| **B. Fine-tune an open base** | Take Llama/Qwen/Mistral base, SFT + DPO on your data | 2–6 weeks | $0–500 | A useful specialized chatbot fast |
| **C. Pretrain your own (true from-scratch)** | Your own tokenizer + architecture + pretraining run at 1B+ | 3–6 months | $2k–50k+ cloud GPU | A genuinely independent base model |

**Recommended path for solo:** A → B → C (only if you still want C after A). Do not start at C. Everyone who starts at C quits at data/tokenizer week 3.

### Target specs by stage

| Stage | Params | Context | Training tokens (Chinchilla ~20 tok/param) | Trains on |
|---|---|---|---|---|
| NanoGPT toy | 10–50M | 512–1024 | 0.2–1B | 1× RTX 4090 / 3090 |
| Small real model | 125M | 2048 | 2.5B | 1× A100/H100, days |
| MVP own LLM | 1B | 2048–4096 | 20B | 4–8× H100, ~4–7 days |
| Serious own LLM | 3B | 4096 | 60B | 8× H100 cluster, ~2–3 weeks |
| 7B-class | 7B | 4096+ | 140B | Cluster / big budget — not a solo v1 |

Rule of thumb: `training FLOPs ≈ 6 × params × tokens`. Undertrain a big model and a smaller well-trained one beats it every time.

---

## Phase 0 — Foundations & Setup (Week 1)

**Deliverable:** Working GPU dev env + repo skeleton.

- [ ] Machine: Linux, Python 3.11/3.12, PyTorch 2.x (CUDA), `uv` or `conda`
- [ ] GPU check: `nvidia-smi`, PyTorch sees CUDA, pin versions in `pyproject.toml`
- [ ] Cloud fallback ready: RunPod / Lambda / Vast.ai (H100 ~$2–4/hr, A100 ~$1–2/hr — verify at booking time)
- [ ] Experiment tracking: Weights & Biases (or local CSV logs to start)
- [ ] Repo layout (create now, fill in later):

```
Oxlm/
├── data/            # raw + processed datasets (gitignored)
├── tokenizer/       # BPE training + vocab files
├── model/           # architecture code
├── training/
│   ├── pretrain.py
│   ├── sft.py
│   └── dpo.py
├── inference/
│   ├── generate.py
│   └── serve.py     # OpenAI-compatible API
├── eval/            # benchmarks + harness
├── configs/         # YAML per run (never hardcode)
└── scripts/         # data download / prep
```

**Learn (just enough, in parallel):** backprop + AdamW, attention intuition, causal LM objective (next-token prediction), why scaling laws matter. Karpathy's *Neural Networks: Zero to Hero* is the fastest path — build along, don't just watch.

## Phase 1 — Mini-GPT From Scratch (Weeks 1–3) [Lane A]

**Deliverable:** A character/word-level GPT written by you, generating coherent-ish text. No HuggingFace `GPT2LMHeadModel` shortcut yet — write it once, understand every line.

Implement in order:
1. Token embedding + positional embedding (start learned; swap to RoPE later)
2. Multi-head causal self-attention (with mask — prove no future leakage)
3. Transformer blocks: pre-norm (RMSNorm), MLP (prefer SwiGLU later), residual stream
4. Final LM head, cross-entropy loss, AdamW + cosine schedule + warmup
5. Sampling: temperature / top-k / top-p generation loop

**Acceptance test:** Loss visibly drops, samples go from gibberish → words → sentences → on-topic paragraphs. Save a checkpoint, reload it, generate. If you can't debug vanishing loss / NaNs here, don't scale yet.

## Phase 2 — Real Tokenizer (Week 3–4)

**Deliverable:** Your own BPE tokenizer trained on your corpus.

- [ ] Use `tiktoken` or HuggingFace `tokenizers` to train BPE, vocab 32k–50k for small models (64k–128k at 3B+)
- [ ] Lock the vocab/meme merges — changing tokenizer later invalidates training
- [ ] Add special tokens: `<|endoftext|>`, BOS/EOS, chat roles (`<system>`, `<user>`, `<assistant>`) if you plan chat later
- [ ] Test: round-trip encode/decode is lossless; ≥3.5 chars/token on English prose

## Phase 3 — Data Pipeline (Weeks 3–5, overlaps Phase 2)

**Deliverable:** Clean, deduped, packed token stream ready for training. *This is 60% of the real work.*

Sources (pick licensing you can live with) — **code-first mix for the coding mission:**
- **Code (majority of tokens):** The Stack v2 / permissively-licensed subsets (license flags are the point — filter to MIT/BSD/Apache for training + any future public release), StarCoder-derived sets, OpenCoder-style mixes; quality-filter for parseable, non-generated, non-minified files, dedup at file level
- **Code-adjacent text:** docs, READMEs, issues/PRs, StackOverflow-style Q&A — teaches mapping between intent and code
- **General text (minority, keeps chat/instruction ability):** FineWeb / FineWeb-Edu slices, SlimPajama slice
- **Synthetic verifiable tasks (built by us, Phase 6 fuel):** function-completion problems with unit tests, bug-fix pairs, FIM examples — generated + execution-filtered, never scraped unverified
- Tokenizer note: our v3 BPE must be *retrained on the code mix* before the first code pretrain (indent runs, `snake_case`/`camelCase` identifiers, repeated boilerplate, digits in literals). Shakespeare v3 stays a pipeline testbed only.

Pipeline steps, in order:
1. Download → language ID filter (fastText) → drop boilerplate/nav junk
2. Quality filters: repetition, length, symbol ratio (FineWeb-style heuristics)
3. **Exact + near dedup** (MinHash) — duplicates = wasted compute + memorization
4. Decontaminate against your eval sets (n-gram overlap removal)
5. Tokenize → pack into fixed-length sequences (2048) → store as `.bin` memmap / shards for fast loading

**Acceptance test:** Print 20 random decoded training chunks by eye. If they read like SEO spam, stop and fix the filter before training anything.

## Phase 4 — Pretraining Run #1: Small Real Model (Weeks 5–8)

**Deliverable:** 125M model trained on ~2.5B tokens that completes text sensibly.
Coding-mission note: mix in **fill-in-the-middle (FIM)** format (prefix/suffix/middle special tokens — already reserved in our tokenizer) at a minority rate from the first code pretrain, so completion-in-editor works natively; keep plain causal LM as the majority objective.

Architecture v1 (modern defaults, don't invent novel ones yet):
- Decoder-only transformer, pre-norm RMSNorm, RoPE, SwiGLU MLP, FlashAttention-2, tied embeddings (small models), bf16 mixed precision, gradient checkpointing if memory-bound
- **DeepSeek-V3 techniques — evaluated, gated by scale** (Epoch AI summary 2025-01-17 of arXiv:2412.19437; MLA from V2 arXiv:2405.04434):
  - **MTP (multi-token prediction): usable now.** Auxiliary depth modules predict t+2 (DeepSeek: 85–90% acceptance, ~2× speculative-decoding speed). Plan: after the baseline 1000-step run, A/B it as `--mtp` (same seed/steps/tokenizer, score val bits-per-byte). Inference path unchanged.
  - **MoE (aux-loss-free bias balancing + shared experts): Phase 9 experiment.** Shared expert (always on) + routed experts balanced by non-gradient bias nudges, no auxiliary loss. Only pays when params ≫ active FLOPs pays — at ≤1B dense first; test at matched active FLOPs vs dense, in bits-per-byte.
  - **MLA (multi-head latent attention): serving/long-context only (Phase 9).** Low-rank KV compression (cache the latent, absorb up-projections into Q/O) beats GQA on KV-cache size without quality loss, but needs decoupled RoPE and absorption math, and its benefit is KV memory bandwidth at 100k+ context — irrelevant at our early scale. GQA first; MLA as a matched ablation vs GQA later.

Training config:
- Optimizer AdamW (β 0.9/0.95, wd 0.1 on matrices only), LR ~3e-4 → cosine to 10%, warmup 2%, batch sized to fill GPU
- Log: loss, grad norm, tokens/sec, MFU % (healthy: >35–45%), LR — every 20–50 steps
- Checkpoint every N tokens + on best val loss; keep val set held out from day 1

**Acceptance test:** Perplexity sane on held-out text, generations stay on-topic for 200+ tokens, no loss spikes/NaNs across the run.

## Phase 5 — Scale to MVP LLM: ~1B (Weeks 8–14) [only if Phase 4 worked]

**Deliverable:** 1B model on ~20B tokens, 2048–4096 context.

- [ ] Scale batch/GPU count: single GPU → `torchrun` DDP → **FSDP** (or DeepSpeed) when model+optimizer states exceed one card
- [ ] 1B AdamW states alone ≈ 16GB+ (params+grads+optimizer in fp32/bf16 mix) — budget VRAM before renting GPUs
- [ ] Sequence packing, fused kernels, torch.compile — squeeze MFU, it's pure money
- [ ] Mid-training checkpoint evals: don't discover a broken run at token 19B
- [ ] Save tokenizer + config + checkpoint in HF format so `transformers` can load it

**Cost reality check (1B / 20B tokens):** ~1.2×10²⁰ FLOPs ≈ 5–10 days on a single H100 at realistic MFU, less on a small node. Rent by the week, checkpoint to persistent disk, never train on spot without resume-from-checkpoint.

## Phase 6 — Post-Training: Make It a Chatbot (Weeks 12–16)

A raw pretrained model completes text; it does not follow instructions. Two stages:

1. **SFT (Supervised Fine-Tuning):** instruction/response pairs in chat template
   - Data: open sets (Tulu, OpenAssistant, UltraChat) and/or your own domain examples — quality > quantity, 10k great examples beat 200k mediocre
   - Full fine-tune ≤1B own model; for borrowed 7B bases (Lane B), **QLoRA** (4-bit + LoRA) fits one 24GB card
   - Tools: HF TRL `SFTTrainer`, or Axolotl / Unsloth for one-config runs
2. **Preference tuning:** DPO on chosen/rejected pairs (simpler + stabler than full RLHF/PPO; do PPO only later if needed)
   - Tools: TRL `DPOTrainer`
3. **R1-style self-improvement (DeepSeek-R1, arXiv:2501.12948 — primary source; ResearchGate surveys of it are secondary):**
   - **Rejection sampling (best-of-n SFT):** sample k completions per verifiable prompt from the SFT model, keep only correct traces, SFT on them. Cheapest R1 lesson, works at our scale, no RL infra. Iterate rounds. **For the coding mission the verifier is execution:** generated code must compile/run and pass unit tests in a sandbox — binary, objective, ungameable-ish reward, no human labels needed. This is our highest-value post-training loop.
   - **GRPO:** group-relative policy optimization (no critic/value net; advantage = reward normalized within a sampled group) with outcome rewards on verifiable tasks (same execution pass/fail, plus partial credit for tests passed). Only after SFT + rejection sampling plateau — R1-Zero's pure-RL-from-base emergent CoT came with language mixing/unreadable output; the production R1 recipe is cold-start SFT → RL → rejection-sampling round → RL.
   - **Distillation:** R1's scaled-down win came from distilling large-model reasoning traces into small students via SFT (beating direct RL on the small model). Our analogue: generate traces with the best available teacher (larger checkpoint / Lane-B base), SFT our model on them.
   - Architecture note: R1-the-model adds nothing over V3 architecturally (MoE + MLA + MTP base) — its contribution is this training recipe. Our V3-style flags already cover the architecture side.
   - **GLM-4.5/5 additions** (details: `docs/GLM_POSTTRAINING.md`): cold-start SFT with extended CoT → expert RL → unified self-distillation; difficulty curriculum (frontier = `pass@8=0, pass@512>0`, skip all-pass/all-fail groups); token-weighted loss for code RL (adopted in `grpo_train.py`); single-stage RL at max output length (no progressive ramp); iterative self-distillation (RL responses replace cold-start SFT data, retrain, resume RL harder); multi-filter rejection sampling (dedup/short/format + correctness + protocol checks).
   - **Kimi k1.5/K2 additions** (details: `docs/KIMI_DESIGN.md`): pass-rate difficulty estimation (sample ×10, track sᵢ) + curriculum/prioritized sampling ∝ (1−sᵢ); length-penalized rewards (k1.5 formula); anti-guessing prompt filters (drop prompts solvable without CoT); partial rollouts for long-horizon RL (later); self-critic rubric rewards refined on verifiable rollouts (skip at our scale — execution only); auxiliary pretraining loss during RL against forgetting (later); agentic synthetic data (tools/agents/rubrics/sandboxes) is Phase-9 tool-use territory. Note k1.5's optimizer is a mirror-descent variant, not plain GRPO — our GRPO is the simpler sibling.

**Acceptance test:** Model follows format instructions, refuses/redirects appropriately on your test prompts, doesn't collapse into repeating phrases after DPO.

## Phase 7 — Evaluation (continuous, formalize Week 14+)

**Deliverable:** Scorecard you trust, not vibes.

- Perplexity / bits-per-byte on held-out domain text (pretraining health)
- **Code evals (primary scorecard for the mission):** pass@1 on HumanEval/MBPP-style held-out problems (decontaminated from training data!), execution-verified; FIM exact-match/edit-similarity; compile rate. General benchmarks via `lm-eval-harness` (ARC/HellaSwag/MMLU) are secondary sanity checks — expect honest small numbers at 125M/1B, that's scaling not failure
- Custom eval: 50–100 prompts *you* care about, graded blind A/B vs a reference model
- Chat eval (post-SFT): instruction following, repetition, hallucination spot-checks
- Regression-set every checkpoint so a "better" run can't silently break chat

## Phase 8 — Inference & Serving (Weeks 14–18)

**Deliverable:** Fast local/API inference anyone can call.

- [ ] Baseline generation script (your Phase 1 loop, productionized)
- [ ] **vLLM** for serving — PagedAttention, continuous batching, OpenAI-compatible API (`/v1/chat/completions`) essentially free
- [ ] Quantization: GGUF (llama.cpp) for local/CPU use, AWQ/GPTQ for GPU — 4-bit typically ~lossless for chat
- [ ] Optimize: KV-cache sizing, max context, batch limits; measure tok/sec + time-to-first-token, not just "feels fast"
- [ ] Ship weights + tokenizer + chat template + README with exact load/generate example
- [ ] Coding surface: FIM completion endpoint (prefix/suffix) + chat endpoint; this is where repo-scale context (Phase 9 sparse-attention decision) gets exercised — whole-repo prompts are the *reason* to pay for 128k+

## Phase 9 — Iterate (ongoing)

- Train longer on better data > architecture novelty (data quality is the highest-ROI lever)
- Curriculum: general pretrain → domain mid-train → SFT → DPO, re-eval at each stage
- Only then consider: longer context (32k+, RoPE scaling / YaRN), MoE, distillation from a bigger teacher, tool-use training
- **Long-context attention (only at 32k+):** dense attention is `O(n²)` — at 128 tokens (our start) it costs nothing, at 4M it's the whole budget. Evaluate before committing: FlashAttention (exact, IO-optimal, still quadratic FLOPs), sliding-window + global tokens, sparse selection (NSA-style / retrieval attention / Subquadratic's SSA — dynamic content-based token selection, claimed linear `O(n)`; see Defapi/SubQ Savant 1.4 writeup, vendor-reported, **no SSA/Savant paper found on arXiv as of 2026-12-13** — closest primary sources: DeepSeek NSA arXiv:2502.11089, ZHA "Subquadratic Attention with a Hierarchical Tree-Structured Indexer" arXiv:2610.42112), and linear-attention/Mamba hybrids. Rule: context length is a *training-data + post-training* problem (multi-hop long-context data, length curriculum) as much as a kernel problem — don't buy a 4M window you haven't trained to use.

---

## Stack (locked defaults — deviate only with a reason)

| Layer | Choice |
|---|---|
| Language / DL | Python 3.11+, PyTorch 2.x, CUDA |
| Attention / speed | FlashAttention-2, torch.compile, bf16 |
| Distributed | FSDP (in PyTorch) → DeepSpeed if needed |
| Tokenizer | HF `tokenizers` / tiktoken (BPE) |
| Data | HF `datasets`; code-first mix (The Stack v2 permissive subsets + docs/Q&A + FineWeb slice) |
| Post-training | TRL (SFT/DPO), PEFT/QLoRA for borrowed bases |
| Serving | vLLM (+ llama.cpp/GGUF for local) |
| Tracking | Weights & Biases |

## Timeline Summary

| Weeks | Milestone |
|---|---|
| 1 | GPU env + repo + Zero-to-Hero alongside |
| 1–3 | Mini-GPT from scratch generating text |
| 3–4 | Own BPE tokenizer locked |
| 3–5 | Clean deduped dataset (`.bin` shards) |
| 5–8 | 125M pretrained on ~2.5B tokens |
| 8–14 | (Optional) 1B MVP on ~20B tokens |
| 12–16 | SFT + DPO chat model |
| 14+ | Eval scorecard formalized |
| 14–18 | vLLM serving + quantized local build |
| 18+ | Iterate: data, context, distillation |

## Pitfalls That Kill Solo LLM Projects

1. **Starting at 7B.** You will run out of money/time before the run finishes; a finished 1B beats an unfinished 7B.
2. **Dirty data.** No dedup/filtering = expensive memorization of nav bars and duplicate spam.
3. **Changing tokenizer mid-flight.** Pick once, lock it, version it.
4. **No evals until the end.** You can't tell a good checkpoint from a lucky one.
5. **No checkpoint/resume.** A 6-day run without resume *will* die on day 5.
6. **Watching tutorials instead of building.** Every concept above is learned by typing the code and watching loss curves.
7. **Novel architecture before baseline.** Standard decoder + RoPE + SwiGLU works; novelty is a research project, not v1.

## Day-1 Checklist (do this week)

- [ ] Confirm GPU (local card model/VRAM, or cloud budget ~$200–500 for Phases 1–4)
- [ ] Install Python + PyTorch CUDA, verify with a 10-line matmul timing test
- [ ] Create repo layout above, `.gitignore` for `data/` + `checkpoints/`
- [ ] Start Karpathy Zero-to-Hero (build nanoGPT alongside)
- [ ] Download a *small* FineWeb slice (≤10GB) and eyeball 100 random samples

**First concrete deliverable:** Mini-GPT from Phase 1 generating paragraph text + loss curve screenshot. Everything else scales from that.
