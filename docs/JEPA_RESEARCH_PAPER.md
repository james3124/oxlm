# JEPA in Oxlm: Latent Prediction as an Auxiliary Objective for a From-Scratch GPT

## Integrating Joint-Embedding Predictive Architectures into the Oxlm LLM Codebase — Literature Study, Method, Implementation, and Pilot Evidence

**Evidence rule for this document.** Every design choice below is traced to a
peer-reviewed/preprint result on arXiv (see References, 30 papers, all
downloaded locally to `docs/jepa-papers/<arxiv-id>.pdf` and verified; full
per-paper study notes in `research/jepa/STUDY_NOTES.md`, metadata/hashes in
`research/jepa/SOURCES.tsv`). Where the literature disagrees or a choice is
untested at Oxlm scale, we say so explicitly instead of hypothesizing. If a
future Oxlm-JEPA problem appears (collapse, loss trade-off, compute), the
prescribed response is: search arXiv for the published solution first
(Section 9 lists the known remedies per failure mode), then verify locally.

---

## Abstract

Oxlm is a from-scratch GPT toolkit (Python/PyTorch oracle + Rust/candle port,
byte-level BPE tokenizers, packed Rust-code corpus) whose training objective
has so far been purely next-token cross-entropy (CE), with optional multi-token
prediction (MTP). Following the JEPA line of work — I-JEPA [1], V-JEPA [2,3,6],
LLM-JEPA [4] and its successors [7,8,9] — we integrate a Joint-Embedding
Predictive Architecture into Oxlm's pretraining path: an EMA target encoder
(stop-gradient) produces future latent targets; a small MLP predictor maps the
online hidden state at position *t* to the target latent at *t+Δ*; the loss is
CE + *w*·(latent-space distance), with a zero-extra-forward Semantic Tube
Prediction (STP) variant [9] selectable by config. The default remains the
vanilla CE baseline (all flags off, byte-compatible with existing checkpoints).
We present a 30-paper evidence base, a codebase audit, the exact implementation
mapping (`oxlm/model.py`, `oxlm/train.py`), 15 unit tests, and a matched-seed
pilot comparison on the bundled sample corpus. <!-- PILOT_HEADLINE -->

**Keywords:** JEPA, self-supervised learning, language modelling, representation
learning, latent prediction, EMA target encoder, Oxlm.

---

## 1. Introduction

Next-token prediction optimizes P(token_{t+1} | tokens_{≤t}) in *input space*.
Three independent lines of evidence suggest this is an incomplete training
signal for representation quality:

1. **Reconstruction ≠ perception.** Balestriero & LeCun [29] show the subspace
   that minimizes reconstruction (top 90% of variance → 45% TinyImageNet
   accuracy) is *less* useful for perception than the bottom subspace
   (20% of variance → 55%); perception-relevant features are learned last.
2. **NTP does not implicitly minimize a latent-prediction objective.**
   Huang et al. [4] (LLM-JEPA, Fig. 3) monitor the JEPA loss during plain
   fine-tuning: it stays constant while accuracy lags; adding the explicit
   latent term leaves the CE curve unchanged but closes the accuracy gap
   (NL-RX-SYNTH Llama-3.2-1B: 51.95% → 71.10% in their Fig. 3 setting).
3. **Representation-space targets beat pixel/token targets at matched compute**
   in vision: I-JEPA's ablation [1] drops low-shot linear probing from 66.9
   to 40.7 when targets move from representation space to pixels.

JEPA [1–16] replaces input-space reconstruction with *latent-space prediction*:
predict the embedding of an unseen part/future/view from a seen context,
with an asymmetric predictor and a stop-gradient EMA target encoder to avoid
collapse. LLM-JEPA [4] ported this to LLMs with paired views (e.g. text↔code),
but at +100% training FLOPs and only where paired data exists. Successors
attack exactly those costs: DLLM-JEPA [8] (+33% FLOPs, automatic views via
masking rates), STP [9] (+0% FLOPs, no views, identity predictor), ER-JEPA [7]
(episodic replay on top of LLM-JEPA).

**Contribution of this work.** (i) A verified 30-paper evidence base for JEPA
in language models, downloaded and studied in full text
(`research/jepa/STUDY_NOTES.md`); (ii) JEPA integrated into Oxlm's pretraining
path in two variants (EMA-predictor and STP), default-off and checkpoint-compatible;
(iii) 15 unit tests pinning loss decomposition, EMA semantics, causality, and
the STP variant; (iv) a reproducible matched-seed pilot (`scripts/jepa_pilot.py`)
reporting *pure* CE (JEPA term excluded) so any CE/JEPA trade-off is visible,
not hidden inside a composite loss.

## 2. Related work (30 papers, arXiv-verified)

Full per-paper notes: `research/jepa/STUDY_NOTES.md`. Grouped taxonomy
(following the PRL taxonomy of Dutta et al. [30]: alignment / reconstruction /
predictive representation learning):

| Group | Papers | Anti-collapse mechanism | Relevance to Oxlm |
|---|---|---|---|
| JEPA core (vision/video) | I-JEPA [1], V-JEPA [2], V-JEPA 2 [3], V-JEPA 2.1 [6], A-JEPA [14], D-JEPA [13] | EMA target + stop-grad predictor; V-JEPA 2.1 adds dense+deep supervision | EMA recipe, cost model, multi-layer targets (v2) |
| JEPA for language | LLM-JEPA [4], ER-JEPA [7], DLLM-JEPA [8], Semantic Tube [9], VL-JEPA [15] | shared encoder + predictor (cosine); STP: identity predictor | two-view SFT design; view-free horizon design; replay |
| JEPA theory/variants | LeJEPA [5], S-JEPA [11], VJEPA [10], Slow Features [12], JEPA-RL [16] | SIGReg isotropic Gaussian [5]; KL bottleneck [11]; variational [10] | principled v2 (SIGReg); known failure mode [12] |
| Alignment foundations | BYOL [17], SimCLR [18], VICReg [19], Barlow Twins [20], DINO [21], MSN [24], Dimensional Collapse [27] | EMA+predictor [17]; negatives [18]; variance/covariance [19,20]; centering+sharpening [21]; prototypes [24] | why EMA+predictor; rank/variance diagnostics |
| Latent prediction neighbours | data2vec [22], data2vec 2.0 [23], SPR [25], MAE [26], LCM [28] | EMA teacher latents [22,23,25]; pixel reconstruction (contrast) [26] | cross-modal language evidence [22]; teacher amortization [23] |
| Why latent > reconstruction | Reconstruction paper [29], PRL taxonomy [30] | — (diagnosis) | motivation; robustness metric [30] |

Key quantitative anchors used for design decisions (all from the papers above):

- **LLM-JEPA ablations [4]:** cosine distance 71.46% > MSE 70.64% ≫ L2-norm 2.22%;
  InfoNCE 34.40% (worse than the 57.29% baseline); prepend-[PRED] 68.07% <
  append 71.46%; Text→Code 71.46% > Code→Text 65.70%. ⇒ Oxlm default latent
  losses are cosine/SmoothL1/MSE-selectable, never raw-L2-norm, never InfoNCE.
- **DLLM-JEPA ablations [8]:** symmetric views (t_L=t_H) collapse *below* the
  no-JEPA baseline; removing the predictor loses most of the 4-shot gain;
  effective rank 42–44 (base 42–43) ⇒ no dimensional collapse detected there.
  ⇒ Oxlm keeps context/target asymmetric (past vs future latent) and keeps a
  predictor in the EMA variant.
- **STP ablations [9]:** identity predictor beats learned projector (P5);
  λ* ∈ [0.01, 0.08] across tasks; 1/16-data efficiency on NL-RX-SYNTH.
  ⇒ Oxlm-STP uses identity predictor and a small default weight range.
- **V-JEPA 2.1 ablations [6]:** context-token loss alone trades global for dense
  quality (SSv2 72.8→62.5, ADE20K 22.2→33.9); deep (multi-layer) supervision
  restores global (SSv2 72.0) while keeping dense gains (38.6). ⇒ multi-layer
  JEPA targets are the documented v2 direction, not adopted blindly in v1.
- **Slow-features failure [12]:** VICReg/SimCLR-JEPA encode only the static dot
  and fail when distractor noise is fixed. ⇒ Oxlm-JEPA is auxiliary-only
  (CE always present) with a short horizon.

## 3. Codebase audit: where JEPA can attach in Oxlm

Oxlm today (verified by inspection; `README.md`, `PLAN.md`):

- **Python oracle** (`oxlm/`): `model.py` — decoder-only GPT from scratch
  (`GPTConfig` flags, all default-off: GQA/MLA/SSA/DSA/hybrid attention, MoE,
  MTP heads, RMSNorm/LayerNorm, learned/RoPE positions, GELU/SwiGLU/SiTU MLPs,
  KDA linear attention, n-gram embeddings, AttnRes); `train.py` pretraining
  loop (AdamW, warmup+cosine LR, fp16/bf16 autocast, DDP/FSDP, grad-checkpoint,
  resume, best-val checkpointing); `sft.py` SFT on prompt/response JSONL with
  loss only on assistant tokens; byte-level BPE tokenizers v2/v3.
- **Data:** packed corpus shards (18.46M tokens from the public Rust corpus,
  `scripts/pack_corpus.py` → `train.py --data-bin`) — a single token stream,
  *no paired views*. This rules out LLM-JEPA's two-view form for pretraining
  and motivates the within-sequence (horizon) form; paired views exist only
  in SFT (prompt vs response), treated as an extension in §8.
- **Rust port** (`crates/`, candle): full-parity reimplementation, 19 CLI
  subcommands; checkpoint/config/shard formats byte-compatible with Python.
  JEPA is therefore implemented Python-side first (the oracle), with Rust
  parity specified in §8 — following the repo's established Python→Rust order.
- **Tests:** `tests/test_model.py`, `test_deepseek_arch.py` (MTP loss
  decomposition pattern), `test_phase4/5/6`, `test_qwen4/kimi_k3_arch`, …
  JEPA tests mirror `TestMTP`'s style.

Attachment point: `GPT.forward` already computes `hidden` (final-norm states)
and optionally adds MTP aux losses to CE. JEPA attaches at exactly that seam —
no changes to attention, tokenizer, data pipeline, or inference (`generate`
never touches JEPA modules).

## 4. Method: Oxlm-JEPA (v1)

### 4.1 EMA-predictor variant (default latent loss: SmoothL1)

Let `h_t` be the online trunk hidden state at position *t* (after `ln_f`),
`f_θ̄` the EMA target encoder (deep copy of embedding+pos+blocks+`ln_f`,
parameters frozen, `θ̄ ← m·θ̄ + (1−m)·θ` after each optimizer step, default
m = 0.996 — the value DLLM-JEPA [8] and I-JEPA-lineage work use), and
`g_φ` a 2-layer MLP predictor with a learned horizon vector. For horizon Δ
(default 4):

```
L_JEPA = d( g_φ(h_t),  sg[ f_θ̄(x)_{t+Δ} ] )        for t = 0 … T−1−Δ
L_total = CE_next-token + w_mtp·L_MTP (if any) + w_jepa·L_JEPA
```

with `d` ∈ {SmoothL1 (default), 1−cosine, MSE} by `jepa_loss`. Target hidden
states come from a *causal* trunk over the full sequence, so position t+Δ's
target legitimately summarizes tokens ≤ t+Δ — no leakage into the context
side (tested). Cost accounting follows DLLM-JEPA [8]: one gradient forward
(online) + one no-grad forward (EMA target) ≈ 4F vs 3F baseline (+33%),
vs LLM-JEPA's 6F (+100%, two gradient forwards).

Anti-collapse (evidence-traced): EMA target + stop-gradient + predictor
(BYOL [17], I-JEPA [1], DLLM-JEPA [8] — DLLM-JEPA additionally verifies
effective rank ≈ base); plus the always-present CE anchor, which both
DLLM-JEPA [8] and D-JEPA [13] credit with preventing trivial solutions, and
which guards the slow-features failure mode [12].

### 4.2 STP variant (`jepa_loss="stp"`, weight ≈ 0.01–0.08)

Semantic Tube Prediction [9] with identity predictor, consecutive-triple form:

```
L_STP = mean_i [ 1 − cos( h_{i+1}−h_i , h_i−h_{i−1} ) ],   L_total = CE + w·L_STP
```

No target encoder, no predictor, no extra forward. (The paper samples random
s<r<t triples; consecutive triples are its local case — documented divergence,
tested for exact loss decomposition.) STP's evidence: identity > learned
projector in ablations [9]; λ* range as above.

### 4.3 What v1 deliberately does *not* do

- No paired-view LLM-JEPA term in pretraining (no paired data in packed corpus).
- No replay buffer (ER-JEPA [7]: §8), no SIGReg (LeJEPA [5]: §8), no stochastic
  latent (S-JEPA [11]/VJEPA [10]), no multi-layer targets (V-JEPA 2.1 [6]: §8).
  Each is a literature-backed v2, listed with its triggering evidence rather
  than hypothesized fixes.

## 5. Implementation mapping

| File | Change |
|---|---|
| `oxlm/model.py` | `GPTConfig`: `jepa_weight=0.0` (off), `jepa_horizon=4`, `jepa_momentum=0.996`, `jepa_loss∈{smooth_l1,cosine,mse,stp}` (+validation; JEPA×AttnRes and JEPA×n-gram rejected in v1 with asserts). `JEPAPredictor` (2-layer MLP + horizon vector). Target encoder deep-copied from the initialized trunk, frozen (`requires_grad=False`), eval-mode, no-grad. `GPT.update_jepa_target(m)` EMA over params+float buffers. `forward`: adds `w·L_JEPA` when targets given and T>Δ; exposes `model.last_jepa_loss`. STP branch skips predictor/target entirely. |
| `oxlm/train.py` | flags `--jepa-weight/-horizon/-momentum/-loss`; config plumbing; trainable-vs-total param print (target is frozen); `core_model.update_jepa_target()` after each optimizer step. |
| `scripts/jepa_pilot.py` | matched-seed baseline-vs-JEPA pilot reporting *pure* CE from logits + JEPA loss + wall time + trainable params. |
| `tests/test_jepa_arch.py` | 15 tests (below). |

Checkpoint compatibility: JEPA modules exist only when `jepa_weight>0`
(and the EMA variant), and `GPTConfig` is serialized in checkpoints, so
`generate.py` reconstructs identical modules; JEPA-off checkpoints load
strictly as before (same pattern as MTP blocks). Inference cost is unchanged.

## 6. Verification (unit tests)

`tests/test_jepa_arch.py` — 15 tests, mirroring `test_deepseek_arch.TestMTP`:

- defaults off; default loss ≡ plain CE; invalid-config asserts;
- shapes/finiteness/backward: predictor + online trunk get gradients, frozen
  target params get none (`grad is None`, `requires_grad=False`);
- exact loss decomposition `L = CE + w·L_JEPA` (EMA and STP variants);
- no JEPA loss without targets; short sequences (T≤Δ) skip gracefully;
- cosine/MSE/STP losses finite + backward; STP ∈ [0,2], no predictor/target;
- target-hidden causality (changing token T−1 leaves targets <T−1 identical);
- fresh target ≡ online trunk; EMA semantics (m=1: frozen; m=0: exact copy;
  no-op when off); `generate` unchanged; JEPA+MTP combined backward.

Result: **15/15 pass** (`.venv/bin/python -m unittest tests.test_jepa_arch`).

## 7. Pilot experiment

Protocol (`scripts/jepa_pilot.py`): char-level tiny GPT (`configs/tiny.json`),
same seed/init/data order for baseline and JEPA runs; 250 steps on the bundled
sample corpus; held-out pure CE over 20 fixed eval batches (JEPA term excluded,
so CE/JEPA trade-offs are not masked). This is a *smoke-scale* pilot for
behaviour verification, not a claim of downstream superiority — LLM-JEPA-scale
evidence (§2) is the external validity argument; Oxlm-scale downstream evals
(code CE on the packed corpus, SFT tasks) are future work (§8).

<!-- PILOT_RESULTS -->

Reading guidance (from the literature, §2): LLM-JEPA [4] reports JEPA training
leaves the CE curve ≈unchanged while improving downstream accuracy — i.e.
*pure-CE parity* with a decreasing latent loss is the expected healthy pilot
signature; a pure-CE regression would trigger the §9 remedies (lower w, cosine
loss, loss dropout [4]), not ad-hoc tuning.

## 8. Extensions specified from the literature (not yet implemented)

1. **Two-view SFT-JEPA** (LLM-JEPA [4] form): `Enc(prompt)` → predictor →
   `Enc(response)` cosine loss added to SFT CE in `oxlm/sft.py` (prompt/response
   pairs already exist there). Evidence: [4] ablations (append-[PRED], cosine).
2. **Multi-layer (deep) JEPA targets** ([6], [22]): predict EMA targets averaged
   over the last K blocks / at intermediate blocks. Evidence: V-JEPA 2.1 deep
   supervision ablation; data2vec last-K averaging.
3. **SIGReg anti-collapse** (LeJEPA [5]): replace/augment EMA+stop-grad with
   sketched isotropic-Gaussian regularization on predictor outputs (single
   trade-off hyperparameter, no teacher). Trigger: measured rank/variance
   shrinkage in JEPA diagnostics.
4. **Episodic replay** (ER-JEPA [7]): replay buffer of past batches with
   β-weighted JEPA+CE loss. Trigger: correct→wrong prediction churn in SFT evals.
5. **Loss dropout** (LLM-JEPA §5.2 [4]): drop JEPA term on a fraction of batches
   (keep λ·(1−α) ≈ const) to reclaim compute. Trigger: pilot wall-time cost.
6. **Stochastic predictor** ([11], [10]): sampled horizon latents + KL, for
   uncertainty-aware prediction. Trigger: need for predictive uncertainty.
7. **Rust parity** (`crates/oxlm-model`): mirror config/EMA/predictor in candle;
   checkpoint keys already namespaced (`jepa_*`) for a compatible port.

## 9. Failure modes → published remedies (search-arXiv-first protocol)

| Symptom | Likely cause | Published remedy (evidence) |
|---|---|---|
| Latent loss → 0, representations constant | total collapse | EMA+predictor+stop-grad [17,1,8]; variance term VICReg [19]; SIGReg [5]; monitor effective rank [8,27] |
| Pure CE regresses when JEPA on | w too large / wrong `d` | cosine not L2-norm [4]; small w (STP λ* 0.01–0.08 [9]); loss dropout [4] |
| JEPA gains absent on paired data | views symmetric/uninformative | asymmetric views load-bearing [8]; masking scale matters [1]; curriculum masking [14] |
| Model ignores fast signal | slow-feature latch [12] | keep CE anchor; shorten horizon; add reconstruction/MTP term [12,26] |
| Accuracy churn over training | forgetting between visits | episodic replay [7]; best-val checkpointing (already in `train.py`) |
| Cost too high | target forward per step | no-grad EMA forward [8]; teacher amortization [23]; STP +0% variant [9] |

## 10. Limitations

Pilot scale is tiny (sample corpus, 250 steps, CPU): it verifies mechanics and
CE behaviour, not downstream gains. v1 JEPA×AttnRes and JEPA×n-gram are
assert-rejected. The EMA target duplicates trunk parameters in checkpoints
(training-only; stripped at inference by construction). Rust parity, SFT
two-view form, SIGReg, replay, and multi-layer targets are specified (§8) but
not implemented. Several cited 2026 preprints (ER-JEPA, DLLM-JEPA, STP,
V-JEPA 2.1, S-JEPA) are recent arXiv versions as downloaded 2026-12-15;
numbers quoted are from those versions.

## 11. Conclusion

JEPA integrates cleanly into Oxlm's existing auxiliary-loss seam (the MTP
pattern): two evidence-traced variants (EMA-predictor, +33% FLOPs; STP, +0%),
default-off, checkpoint-compatible, unit-tested, with a matched-seed pilot
harness that reports pure CE separately from the latent loss. The 30-paper
evidence base (`docs/jepa-papers/`, `research/jepa/`) determines every v1
choice and prescribes the v2 path per failure mode — solutions are looked up
in the literature first, not hypothesized.

## References (30, all arXiv; local PDFs in `docs/jepa-papers/`)

[1] Assran et al. Self-Supervised Learning from Images with a Joint-Embedding
Predictive Architecture (I-JEPA). arXiv:2301.08243, 2023.
[2] Bardes et al. Revisiting Feature Prediction for Learning Visual
Representations from Video (V-JEPA). arXiv:2404.08471, 2024.
[3] Assran et al. V-JEPA 2: Self-Supervised Video Models Enable Understanding,
Prediction and Planning. arXiv:2506.09985, 2025.
[4] Huang, LeCun & Balestriero. LLM-JEPA: Large Language Models Meet Joint
Embedding Predictive Architectures. arXiv:2509.14252, 2025.
[5] Balestriero & LeCun. LeJEPA: Provable and Scalable Self-Supervised Learning
Without the Heuristics. arXiv:2511.08544, 2025.
[6] Mur-Labadia et al. V-JEPA 2.1: Unlocking Dense Features in Video
Self-Supervised Learning. arXiv:2603.14482, 2026.
[7] Pu, Fan & Lian. ER-JEPA: Experience Replay Improves Joint-Embedding
Predictive Learning in Language Models. arXiv:2609.36952, 2026.
[8] Nam. DLLM-JEPA: Joint Embedding Predictive Architectures for Masked
Diffusion Language Models. arXiv:2606.00091, 2026.
[9] Huang, LeCun & Balestriero. Semantic Tube Prediction: Beating LLM Data
Efficiency with JEPA. arXiv:2602.22617, 2026.
[10] Huang. VJEPA: Variational Joint Embedding Predictive Architectures as
Probabilistic World Models. arXiv:2601.14354, 2026.
[11] Giakoumoglou et al. A Stochastic Latent Variable Generalization of
Joint-Embedding Predictive Architectures (S-JEPA). arXiv:2611.09302, 2026.
[12] Sobal et al. Joint Embedding Predictive Architectures Focus on Slow
Features. arXiv:2211.10831, 2022.
[13] Chen et al. Denoising with a Joint-Embedding Predictive Architecture
(D-JEPA). arXiv:2410.03755, 2024.
[14] Fei, Fan & Huang. A-JEPA: Joint Embedding Predictive Architecture Can
Listen. arXiv:2311.15830, 2023.
[15] Chen et al. VL-JEPA: Joint Embedding Predictive Architecture for
Vision-language. arXiv:2512.10942, 2025.
[16] Kenneweg et al. JEPA for RL: Investigating Joint-Embedding Predictive
Architectures for Reinforcement Learning. arXiv:2504.16591, 2025.
[17] Grill et al. Bootstrap Your Own Latent (BYOL). arXiv:2006.07733, 2020.
[18] Chen et al. A Simple Framework for Contrastive Learning of Visual
Representations (SimCLR). arXiv:2002.05709, 2020.
[19] Bardes, Ponce & LeCun. VICReg: Variance-Invariance-Covariance
Regularization for Self-Supervised Learning. arXiv:2105.04906, 2021.
[20] Zbontar et al. Barlow Twins: Self-Supervised Learning via Redundancy
Reduction. arXiv:2103.03230, 2021.
[21] Caron et al. Emerging Properties in Self-Supervised Vision Transformers
(DINO). arXiv:2104.14294, 2021.
[22] Baevski et al. data2vec: A General Framework for Self-supervised Learning
in Speech, Vision and Language. arXiv:2202.03555, 2022.
[23] Baevski et al. Efficient Self-supervised Learning with Contextualized
Target Representations for Vision, Speech and Language (data2vec 2.0).
arXiv:2212.07525, 2022.
[24] Assran et al. Masked Siamese Networks for Label-Efficient Learning (MSN).
arXiv:2204.07141, 2022.
[25] Schwarzer et al. Data-Efficient Reinforcement Learning with
Self-Predictive Representations (SPR). arXiv:2007.05929, 2020.
[26] He et al. Masked Autoencoders Are Scalable Vision Learners (MAE).
arXiv:2111.06377, 2021.
[27] Jing et al. Understanding Dimensional Collapse in Contrastive
Self-supervised Learning. arXiv:2110.09348, 2021.
[28] Barrault et al. (LCM team). Large Concept Models: Language Modeling in a
Sentence Representation Space. arXiv:2412.08821, 2024.
[29] Balestriero & LeCun. Learning by Reconstruction Produces Uninformative
Features for Perception. arXiv:2402.11337, 2024.
[30] Dutta, Vyas & Roy. From Alignment to Prediction: A Study of
Self-Supervised Learning and Predictive Representation Learning.
arXiv:2604.13518, 2026.

## Appendix: reproducibility

- Papers: `docs/jepa-papers/<id>.pdf` (30 PDFs, `%PDF`-verified, sizes/hashes
  in `research/jepa/SOURCES.tsv`); study notes `research/jepa/STUDY_NOTES.md`;
  abstracts `research/jepa/ABSTRACTS.md`; extracted text `research/jepa/text/`.
- Code: `oxlm/model.py` (`jepa_*`), `oxlm/train.py` (`--jepa-*`),
  `scripts/jepa_pilot.py`, `tests/test_jepa_arch.py`.
- Official docs (GateLock): Python 3.12 dataclasses page and PyTorch 2.15
  Module/autograd pages in `docs/python-3.12/`, `docs/pytorch-2.15.0/`
  (see `docs/MANIFEST.md`).
- Commands:
  `.venv/bin/python -m unittest tests.test_jepa_arch -v`
  `.venv/bin/python scripts/jepa_pilot.py --steps 250 --jepa-weight 0.5 --jepa-loss smooth_l1`
  `.venv/bin/python -m oxlm.train --jepa-weight 0.5 --jepa-horizon 4 --steps 2000`
