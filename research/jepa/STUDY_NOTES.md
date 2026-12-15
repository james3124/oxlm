# JEPA Study Notes — 30 arXiv PDFs (docs/jepa-papers/)

Method: every PDF downloaded from arXiv (`https://arxiv.org/pdf/<id>`), verified
`%PDF`, metadata (title/authors/date) from the arXiv API (`SOURCES.tsv`, with
SHA-256 prefixes and byte sizes), full text extracted locally with pypdf
(`research/jepa/text/<id>.txt`, page/word counts in `text/EXTRACTION.tsv`).
The 5 core papers were studied in full HTML/text first (I-JEPA, V-JEPA,
V-JEPA 2, LLM-JEPA, LeJEPA). The other 25 below were then studied from their
extracted PDF text (method, loss, anti-collapse mechanism, headline results,
stated limitations) plus abstracts (`ABSTRACTS.md`). Numbers are quoted only
where they appear in the extracted text/abstract.

Format per paper: **Problem → Method/loss → Anti-collapse → Key result → Limitation → Oxlm implication.**

---

## A. The other 25 — JEPA-direct variants (11)

### 1. V-JEPA 2.1 — arXiv:2603.14482 (2026-03-15) — studied in full HTML
- **Problem:** V-JEPA 2 features are fragmented for dense tasks (ADE20K 22.2 mIoU,
  NYUv2 0.682 RMSE linear probe) because loss applies only to masked tokens;
  context tokens become global aggregators.
- **Method:** Dense Predictive Loss = masked L1 + weighted *context* L1
  (λ_i = λ/√dmin(i,M), warmed up epochs 50–100); Deep Self-Supervision (concat
  intermediate-block outputs + MLP fuse, loss at 4 levels); multi-modal
  tokenizer (2D image / 3D video conv); VisionMix-163M data; ViT-G (2B) +
  high-res cool-down; distillation with frozen teacher.
- **Anti-collapse:** stop-gradient EMA target encoder (as V-JEPA 2).
- **Result:** ablation ViT-L: ADE20K 22.2→47.9 mIoU, NYUv2 0.682→0.307 RMSE,
  SSv2 72.8→77.7, IN1K 82.2→85.5 through the recipe steps; Ego4D STA 7.71 mAP;
  EK100 anticipation 40.8 R@5; +20pt robot grasping vs V-JEPA 2-AC. Context loss
  alone *hurt* global tasks (SSv2 72.8→62.5) until deep supervision restored them.
- **Limitation:** dense/global trade-off needs both fixes; scale (1–2B params).
- **Oxlm:** our JEPA loss already applies at *all* positions (dense in time);
  deep (multi-layer) latent supervision is the natural Oxlm v2 — predict target
  hidden from intermediate block outputs too.

### 2. ER-JEPA — arXiv:2609.36952 (2026-09-29) — studied in full HTML
- **Problem:** LLM-JEPA alignment converges (cos≈1) yet predictions stay wrong
  and previously-correct answers are lost during training.
- **Method:** LLM-JEPA objective + episodic replay path: store (source,target)
  pairs, replay up to R/step with β-weighted LLM-JEPA loss recomputed by the
  current model. Three selection rules (content/uniform/hard) share one path.
- **Anti-collapse:** inherited LLM-JEPA (shared encoder + predictor, cosine).
- **Result (Llama-3.2-1B, SYNTH, matched PFLOPs):** content replay 83.65±1.48%
  vs LLM-JEPA 68.75±4.92% at 240 PFLOPs; beats token-matched (62.25%) and
  current-batch controls; correction rate on baseline over-generation errors
  53.07%→84.51%; fewer correct→wrong flips (8.85%→6.65%); zero inference cost.
- **Limitation:** inherits paired-view requirement; β needs grid search.
- **Oxlm:** replay is orthogonal to our within-sequence JEPA — a training-loop
  add-on (replay buffer of batches) for a later phase; not implemented in v1.

### 3. DLLM-JEPA — arXiv:2606.00091 (2026-05-24) — studied in full HTML
- **Problem:** LLM-JEPA needs explicit view pairs and 2 gradient forwards (+100% FLOPs).
- **Method:** masked-diffusion LM gives two views by noise level (context
  t_L=0.2, target t_H=0.7); 1 grad forward (diffusion logits + pooled JEPA
  embedding), 1 no-grad EMA forward (τ=0.996) for target; predictor = k
  transformer layers; loss = ℒ_diff + λ(1−cos(sg(z_H), ĝ(z_L))).
- **Anti-collapse:** EMA + stop-grad + predictor + simultaneous denoising loss;
  verified empirically: effective rank 42–44 ≈ base 42–43, per-dim std 0.73–0.95.
- **Result (4-shot, task-optimal λ,k):** every cell improves — LLaDA-8B GSM8K
  42.61→61.33 (+18.73pp, but baseline seed spread ±8.9pp → ±3.9pp), Dream-7B
  GSM8K +11.38pp, NL-RX/Spider/Django all positive; Wide-t config: GSM8K
  67.07 vs 65.23 baseline *and* Wikitext loss below base (L2-anchor: no gain).
  Ablations: *symmetric* views (t_L=t_H) fall below baseline; removing predictor
  collapses 4-shot gain (−16.9pp). Cost 4F/step = +33% vs baseline (vs +100% LLM-JEPA).
- **Limitation:** diffusion substrate only; no head-to-head vs LLM-JEPA claimed;
  preservation rows single-seed.
- **Oxlm:** validates our cost shape (1 grad + 1 no-grad EMA forward) and two
  design rules: context/target asymmetry is load-bearing; predictor is not optional.

### 4. Semantic Tube Prediction (STP) — arXiv:2602.22617 (2026-02-26) — studied in full HTML
- **Problem:** NTP plateaus while trajectory error ε_t≠0 remains; LLM-JEPA needs pairs+extra forwards.
- **Method:** Geodesic Hypothesis (error-free hidden trajectories locally linear).
  ℒ = ℒ_NTP + λ·ℒ_STP, ℒ_STP = 1−cos(h_t−h_r, h_r−h_s) for random s<r<t.
  Identity predictor (P5: learned projector *degrades* results). λ*≈0.01–0.08.
- **Anti-collapse:** no target/predictor; CE term anchors semantics; tube only
  straightens direction, tolerates magnitude diversity (SVD "polymorphism").
- **Result:** matches full-data fine-tuning with 1/16 data on NL-RX-SYNTH
  (Llama-3 1B/3B/8B); beats LLM-JEPA on datasets/families/sizes; preserves the
  rare ".*.*" suffix pattern (68.0% vs LLM-JEPA 32.0%) where LLM-JEPA mode-collapses.
- **Limitation:** geodesic assumption is a hypothesis (ODE/Picard–Lindelöf argument);
  λ tuning per task.
- **Oxlm:** implemented as `jepa_loss="stp"` (consecutive-triple form, zero extra
  forward) alongside the EMA-predictor variant in v1.

### 5. S-JEPA (stochastic JEPA) — arXiv:2611.09302 (2026-11-06)
- **Problem:** JEPA's conditioning variable z was always a fixed deterministic
  token, collapsing the genuinely multi-modal distribution over completions.
- **Method:** z as proper stochastic latent: learned posterior q(z|context,target)
  in training, learned context-conditioned prior p(z|context) at inference;
  CVAE-style ELBO (prediction term + KL). Deterministic limit = I-JEPA loss.
- **Anti-collapse:** KL bounds information leaking through z (information bottleneck).
- **Result:** under matched architecture/schedule improves over deterministic
  I-JEPA and exceeds LeJEPA, plus error-correlated predictive uncertainty maps
  and diverse completions (neither deterministic predictor produces).
- **Limitation:** image masked-prediction setting; adds posterior/prior networks.
- **Oxlm:** stochastic predictor (sampled horizon latent) is a v2 option; v1
  point-prediction is the deterministic limit the paper itself recovers.

### 6. VJEPA (variational JEPA) — arXiv:2601.14354 (2026-01-20)
- **Problem:** deterministic regression masks probabilistic semantics; unusable
  for stochastic control/uncertainty.
- **Method:** predictive distribution over future latents via variational
  objective ℒ = −log p(Z_T|Z_C) + β·KL(q(Z_T|x_T)‖p(Z_T)); BJEPA extension
  factorizes belief into dynamics expert × prior expert (Product of Experts)
  for goal/constraint conditioning and zero-shot transfer.
- **Anti-collapse:** formal guarantees claimed when target evolves slower than
  predictor; KL-to-prior term.
- **Result:** toy noisy-environment study: VJEPA/BJEPA filter high-variance
  nuisance distractors that collapse generative baselines; credible intervals
  by sampling. Unifies JEPA with Predictive State Representations / Bayesian filtering.
- **Limitation:** largely theoretical + toy empirics (77-page manuscript).
- **Oxlm:** uncertainty-aware latent prediction is future work; v1 documents
  the deterministic objective as its Dirac limit (paper's own reduction).

### 7. D-JEPA (denoising JEPA) — arXiv:2410.03755 (2024-10-02)
- **Problem:** JEPA is representation-only; can it *generate*?
- **Method:** JEPA reinterpreted as generalized next-token prediction (masked
  image modelling → autoregressive generation); per-token diffusion loss (or
  flow matching) on predicted embeddings models p(x_i|z_i); predictor γ +
  2-layer MLP denoiser.
- **Anti-collapse:** diffusion loss prevents collapse (paper §: prediction and
  diffusion losses "do not conflict"; diffusion "effectively prevents" collapse).
- **Result:** ImageNet conditional generation SOTA at all scales in its table:
  D-JEPA-L FID 2.32 / IS 233.5, D-JEPA-H FID 2.04 / IS 239.3; matches MAR-B
  quality in far fewer epochs (600 vs MAR's schedule); flow matching faster,
  diffusion better when fully converged.
- **Limitation:** generation benchmarked on images; long training still needed.
- **Oxlm:** confirms latent-space prediction + a distributional head is viable;
  Oxlm's CE head already plays the "distributional anchor" role diffusion plays here.

### 8. JEPA Focus on Slow Features — arXiv:2211.10831 (2022-11-20)
- **Problem:** do JEPA (VICReg/SimCLR losses, offline, no reward) world models
  beat reconstruction? (moving dot + distractors)
- **Method:** JEPA-VICReg ℒ=αℒ_pred+βℒ_var+ℒ_cov; JEPA-SimCLR InfoNCE per step.
- **Anti-collapse:** VICReg variance/covariance terms; InfoNCE negatives.
- **Result:** JEPA ≥ reconstruction when distractor noise changes each step;
  **both fail when noise is fixed/static** — loss is minimized by encoding only
  the static (slowest) dot, ignoring moving ones. Reconstruction succeeds in all settings.
- **Limitation:** toy moving-dot dataset; only VICReg/SimCLR JEPA losses tested.
- **Oxlm (important caveat):** latent prediction can ignore fast-varying but
  task-relevant signal if it is unpredictable/static-nuisance-like. Mitigations
  in Oxlm v1: JEPA is *auxiliary* to CE (never replaces it), horizon is short (4).

### 9. A-JEPA — arXiv:2311.15830 (2023-11-27)
- **Problem:** port I-JEPA to audio spectrograms (locally highly correlated in time/frequency).
- **Method:** I-JEPA recipe (context encoder, EMA target encoder, predictor)
  + curriculum masking: random blocks → time-frequency-aware masking annealed
  over training; regularized masking (not zero/drop) fine-tuning.
- **Result:** ViT A-JEPA sets SOTA on multiple audio/speech classification tasks,
  beating models with externally supervised pretraining (paper Table 1).
- **Limitation:** masking must be modality-aware; naive random masking suboptimal.
- **Oxlm:** masking/view design is modality-specific — for causal text the
  "mask" is the horizon split (context ≤t, target >t), which is the analogue.

### 10. VL-JEPA — arXiv:2512.10942 (2025-12-11)
- **Problem:** VLMs generate token-by-token even when only an embedding is needed
  (classification/retrieval), wasting compute.
- **Method:** predict continuous target-text embeddings (JEPA) instead of tokens;
  lightweight text decoder invoked only when text is required (selective decoding,
  2.85× fewer decoding ops at similar performance).
- **Result:** controlled comparison (same vision encoder+data): stronger than
  token-space VLM with 50% fewer trainable params; classification avg 52.5 vs 44.7,
  retrieval R@1 63.7 vs 58.1 (8 datasets each) vs CLIP-style baselines; comparable
  to InstructBLIP/QwenVL on GQA/TallyQA/POPE at 1.6B params.
- **Limitation:** generation quality bounded by the small decoder.
- **Oxlm:** supports the paper's thesis — predict latents when the task is
  understanding/reasoning, decode tokens only when text output is required.

### 11. JEPA for RL — arXiv:2504.16591 (2025-04-23)
- **Problem:** adapt JEPA to RL from pixels (Cart Pole).
- **Method:** ViT context/target encoders, shallow 2-layer MLP predictor
  conditioned on the agent's action, Euclidean latent loss; collapse discussed
  explicitly (constant encoder + identity predictor = perfect loss).
- **Anti-collapse:** predictor asymmetry + direct regularization loss options;
  diagnostic: batch-wise embedding variance (~1e-7 signals collapse).
- **Result:** with collapse prevented (variance maintained), JEPA representations
  support the Cart Pole policy and reward rises without plateau; without it,
  encoder collapses and return never increases.
- **Limitation:** toy task; collapse prevention needs the extra regularizer.
- **Oxlm:** motivates monitoring representation variance/effective rank in our
  pilot diagnostics (future) — collapse is silent in the CE loss alone.

## B. The other 25 — foundations & neighbours (14)

### 12. BYOL — arXiv:2006.07733 (2020-06-13)
Online net (encoder+projector+predictor) predicts EMA target net (stop-grad)
representation of another augmented view; symmetrized MSE on ℓ2-normalized
outputs. *No negatives.* ImageNet linear 74.3% (ResNet-50) / 79.6% (large).
Collapse avoided by predictor + slow EMA (τ→1); optimal-predictor analysis in
paper. **Oxlm:** direct ancestor of our EMA+predictor+stop-grad design.

### 13. SimCLR — arXiv:2002.05709 (2020-02-13)
Two augmented views → encoder + MLP projection head → NT-Xent contrastive loss
with in-batch negatives; large batch/steps matter; projection head discarded
after pretraining. Linear eval 76.5% top-1 (≈ supervised ResNet-50).
**Oxlm:** contrastive needs negatives + augmentation-defined views; JEPA avoids
both — the reason Oxlm-JEPA uses prediction, not InfoNCE (LLM-JEPA also found
InfoNCE harmful: 34.40% vs 71.46% cosine).

### 14. VICReg — arXiv:2105.04906 (2021-05-11)
Invariance (MSE between twin embeddings) + variance hinge per dimension +
covariance decorrelation, applied to *both* branches independently.
Explicit anti-collapse without asymmetry/stop-grad tricks.
**Oxlm:** LeJEPA's SIGReg is the theoretical successor; a VICReg-style variance
term is a candidate v2 anti-collapse add-on if pilot shows rank shrinkage.

### 15. Barlow Twins — arXiv:2103.03230 (2021-03-04)
Cross-correlation matrix of twin outputs → identity (on-diagonal invariance +
off-diagonal redundancy reduction). No negatives, no asymmetry, no stop-grad,
no EMA; benefits from very high-dim outputs. **Oxlm:** redundancy-reduction
view of collapse; complementary diagnostic (embedding covariance spectrum).

### 16. DINO — arXiv:2104.14294 (2021-04-29)
Self-distillation: student vs momentum-encoder teacher, centering + sharpening
of teacher outputs (either alone vs collapse tested), multi-crop.
ViT-B linear eval 80.1% top-1, k-NN 77.4%(ViT-B/8 table); features expose
semantic segmentation. **Oxlm:** momentum encoder + centering are alternative
collapse controls; DINO's teacher is EMA like ours.

### 17. data2vec — arXiv:2202.03555 (2022-02-07)
Same objective for speech/vision/language: student sees masked input, predicts
*contextualized* teacher latents (average of K teacher layers, EMA teacher) —
not tokens/units. Predicts only masked positions. **Oxlm:** closest cross-modal
proof that latent-target prediction works for *language*; target = average of
last-K layers is a variant worth testing vs our final-layer target.

### 18. data2vec 2.0 (Efficient SSL) — arXiv:2212.07525 (2022-12-14)
Efficiency fixes: don't encode masked tokens, fast convolutional decoder,
amortize teacher representations across multiple masked views. Matches MAE
accuracy in 16.4× less pretraining time (ImageNet), wav2vec-2.0 quality in
10.6× less (LibriSpeech); ViT-L 86.8% @150 epochs trading speed for accuracy.
**Oxlm:** teacher forward is the cost to amortize — Oxlm v1 recomputes it per
batch (no-grad, +33% FLOPs à la DLLM-JEPA); amortization is a scaling v2.

### 19. MSN (Masked Siamese Networks) — arXiv:2204.07141 (2022-04-14)
Masked view matched to unmasked target via learnable prototypes (1024×256),
cross-entropy over prototype assignments + entropy (MeMax) term using full
prototype set; encoder processes only unmasked patches. 72.4% top-1 with
5k labels; 75.7% with 1% ImageNet labels. **Oxlm:** prototype/clustering
collapse-avoidance is the road not taken; prediction (JEPA) needs no prototypes.

### 20. SPR (Self-Predictive Representations) — arXiv:2007.05929 (2020-07-12)
RL agent predicts its own EMA-encoder latent states K steps ahead via a learned
action-conditioned transition model (+ optional augmentation consistency).
Atari 100k: median human-normalized 0.415 (55% relative ↑ over prior SOTA).
**Oxlm:** earliest clear "predict future latents through a dynamics/predictor
with EMA target" recipe — our horizon predictor is SPR's transition model
specialized to text (no actions).

### 21. MAE — arXiv:2111.06377 (2021-11-11)
Generative counterpoint: asymmetric encoder (visible patches only) + light
decoder reconstructs masked *pixels* at 75% masking. ViT-H 87.8% fine-tuned.
I-JEPA ablation: same task in pixel space drops low-shot linear eval
66.9→40.7 vs representation space. **Oxlm:** the input-space baseline JEPA
argues against; Balestriero & LeCun (next) explain why.

### 22. Dimensional Collapse — arXiv:2110.09348 (2021-10-18)
Embeddings can span a low-dim subspace even in contrastive learning; two
mechanisms identified; DirectCLR (optimize representation directly, no
trainable projector) beats SimCLR+linear projector. **Oxlm:** collapse in
JEPA is usually *dimensional*, not total — pilot should report effective rank,
not just loss (future diagnostic, cf. DLLM-JEPA rank check).

### 23. Large Concept Models — arXiv:2412.08821 (2024-12-11)
Language modelling in *sentence-embedding* (SONAR, ≤200 langs) space:
autoregressive next-concept prediction via MSE regression / diffusion /
quantized space; 1.6B models on ~1.3T tokens, scaled variant 7B/~2.7T;
strong zero-shot multilingual summarization/expansion. **Oxlm:** existence
proof that latent-space LM (not just JEPA aux loss) works at scale — but needs
a frozen external embedding space, unlike JEPA which learns its target space.

### 24. Learning by Reconstruction Produces Uninformative Features — arXiv:2402.11337 (2024-02-17)
Theory+experiments: top-90%-variance subspace (best for reconstruction) → 45%
TinyImageNet accuracy; bottom-20%-variance subspace → 55%. Useful-for-perception
features are learned *last* (explains long MAE training). Masking provably
helps; additive Gaussian noise provably does not. **Oxlm:** the "why JEPA"
paper — token CE alone spends capacity on high-variance surface detail; a
latent aux loss re-weights capacity toward predictable structure.

### 25. From Alignment to Prediction (PRL taxonomy) — arXiv:2604.13518 (2026-04-15)
Taxonomy: contrastive alignment / non-contrastive alignment / reconstruction /
**Predictive Representation Learning** (JEPA as exemplar). Own reimplementations:
BYOL acc 0.988±0.007 robustness 0.750±0.046; I-JEPA 0.950±0.027 / 0.788±0.045;
MAE similarity 1.00 but robustness 0.55. Claim: prediction trades a little
similarity for robustness. **Oxlm:** framing for the paper's related-work table;
robustness (not similarity) is the right JEPA metric to report downstream.

---

## Cross-cutting synthesis (what the 25 change about Oxlm-JEPA v1)

1. **Asymmetry is load-bearing** (DLLM-JEPA ablation; BYOL/SimSiam lineage):
   context ≠ target view. Oxlm: past hidden (≤t) → future EMA latent (t+Δ). ✓
2. **Predictor matters** (DLLM-JEPA no-predictor ablation; STP is the deliberate
   exception with identity predictor + geodesic justification). Oxlm implements both. ✓
3. **Cost shape:** 1 grad forward + 1 no-grad EMA forward ≈ +33% FLOPs (DLLM-JEPA
   accounting), not LLM-JEPA's +100%. STP variant: +0%. ✓
4. **Anti-collapse is the central risk** (BYOL/VICReg/Barlow/DINO/MSN/dim-collapse/
   LeJEPA): v1 relies on EMA+stop-grad+predictor+CE anchor; monitor variance/rank.
   LeJEPA/SIGReg (no EMA, isotropic-Gaussian embeddings) is the principled v2.
5. **Latent targets > input reconstruction for semantics** (I-JEPA ablation,
   reconstruction paper, LLM-JEPA Fig.3: NTP does not implicitly minimize JEPA loss).
6. **Known failure mode:** JEPA can ignore fast/unpredictable signal and latch
   onto static/slow features (Slow Features paper) — hence aux-only, short horizon.
7. **Language-specific:** paired views (LLM-JEPA/ER-JEPA) help when available
   (Oxlm SFT prompt→response is a future two-view instantiation); view-free
   variants (STP, DLLM masking, Oxlm horizon) work on raw streams (packed corpus).
8. **Deep supervision & dense loss** (V-JEPA 2.1): multi-layer latent targets and
   all-position losses improve locality — Oxlm v2 candidates.
