# Graph Report - oxlm  (2026-12-15)

## Corpus Check
- 164 files · ~1,115,886 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 18 file(s) not represented in the graph (top: .ipynb 5, .safetensors 4, .tsv 3)

## Summary
- 2029 nodes · 4369 edges · 108 communities (83 shown, 25 thin omitted)
- Extraction: 93% EXTRACTED · 7% INFERRED · 0% AMBIGUOUS · INFERRED: 284 edges (avg confidence: 0.86)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `b251415e`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- mk
- teacher_data.rs
- grpo_train.py
- GPTConfig
- gen_teacher_data.py
- build_rust_corpus.py
- Build Your Own LLM — Execution Plan
- config.rs
- .train
- phase6.rs
- BPETokenizer
- corpus_build.rs
- grpo.rs
- GPT
- sft.py
- mk
- cli.rs
- attn.rs
- CharTokenizer
- arch_variants.rs
- mk
- GPT
- AnyTokenizer
- pretrain.rs
- near_dedup.py
- tokenizer_v3.py
- BPETokenizerV3
- Ctx
- sft.rs
- train_v3
- json
- block.rs
- test
- test_phase4_arch.py
- data_pipeline.rs
- tests/kv_cache.rs
- mk
- common.rs
- BPETokenizerV3
- Pretokenizer
- decontaminate.py
- KVCache
- AdamW
- BPETokenizer
- tokenizer_oracle.rs
- pack_corpus.py
- model_core.rs
- LinearVar
- File Structure
- train_v2.rs
- extract_html_text
- audit.rs
- ABSTRACTS.md
- dedup.rs
- hashmap
- B. The other 25 — foundations & neighbours (14)
- attn_sparse.rs
- LayerField
- CharTokenizer
- Training on Kaggle (GPU)
- Norm
- oracle_logits.rs
- checkpoint.rs
- Kimi Design — Full-Stack Research Notes for oxlm
- Phase 3 — Rust Code Corpus (MVP slice built)
- ngram.rs
- Qwen4-35B-A3B — Design Summary (research notes)
- small_model
- First Code Pretrain — Config Decision (draft, pending GPU/data scale-up)
- Data Review — `data/tinyshakespeare.txt`
- Block
- GLM Post-Training Design — Research Notes for oxlm Phase 6
- oxlm-train
- MANIFEST.md
- CausalSelfAttention
- Command
- sgf_field.rs
- mk
- pathbuf
- hf_to_corpus.py
- device
- JEPA in Oxlm: Latent Prediction as an Auxiliary Objective for a From-Scratch GPT
- model.py
- cmd_tokenizer.rs
- hashset
- grpo.rs
- MED v1 — Multi-Encoder-Decoder for OxLM
- select_files
- convert_dir
- decontaminate.rs
- .forward
- Kimi K3 — Design Summary (research notes)
- TestBPE
- .train
- pretokenize
- Task 3: BPE v3 encode/decode (event replay)
- MoE
- NgramEmbedding
- TestV3PersistenceAndSafety
- Task 2: Pretokenizer + BPE v2 encode/decode (load existing files)
- build_kaggle_zip.py
- TestRenderMoreShapes
- TestPickyBPE
- doc_text
- TestSuperBPE

## God Nodes (most connected - your core abstractions)
1. `GPTConfig` - 82 edges
2. `GPT` - 52 edges
3. `AnyTokenizer` - 42 edges
4. `Command` - 39 edges
5. `Ctx` - 36 edges
6. `BPETokenizerV3` - 34 edges
7. `GPT` - 29 edges
8. `BPETokenizer` - 29 edges
9. `mk()` - 25 edges
10. `LayerField` - 22 edges

## Surprising Connections (you probably didn't know these)
- `DeepSeek-style architecture options (all default off = vanilla baseline)` --references--> `GPTConfig`  [INFERRED]
  README.md → oxlm/model.py
- `V1 scope (locked)` --references--> `Block`  [INFERRED]
  docs/MED_DESIGN.md → oxlm/model.py
- `Mapping to oxlm Phase 6 (scaled honestly)` --references--> `sample_completions()`  [INFERRED]
  docs/GLM_POSTTRAINING.md → scripts/rejection_sample.py
- `3. Codebase audit: where JEPA can attach in Oxlm` --references--> `GPTConfig`  [INFERRED]
  docs/JEPA_RESEARCH_PAPER.md → oxlm/model.py
- `Implemented in oxlm (Phase 5 architecture options)` --references--> `GPTConfig`  [INFERRED]
  docs/KIMI_K3.md → oxlm/model.py

## Import Cycles
- 2-file cycle: `crates/oxlm-model/src/attn.rs -> crates/oxlm-model/src/sgf.rs -> crates/oxlm-model/src/attn.rs`

## Communities (108 total, 25 thin omitted)

### Community 0 - "mk"
Cohesion: 0.18
Nodes (7): batch(), mk(), TestCombinedQwen4Lite, TestDSAAttention, TestHybridDSA, TestNgramEmbeddings, TestQKNorm

### Community 1 - "teacher_data.rs"
Cohesion: 0.07
Nodes (37): COUNTER, find_rustc(), run_with_timeout(), score_program(), build_messages(), build_payload(), chat_complete(), completed_function() (+29 more)

### Community 2 - "grpo_train.py"
Cohesion: 0.07
Nodes (31): Task 10: SFT + rejection sampling + GRPO + on-policy distillation + teacher data, load_model_and_tokenizer(), save_ckpt(), save_checkpoint(), get_device(), _completion_logits(), distillation_loss(), main() (+23 more)

### Community 3 - "GPTConfig"
Cohesion: 0.11
Nodes (11): 5. Implementation mapping, Task 5: Model config + checkpoint bridge + core GPT (vanilla → modern), _default_hidden(), Expert, GPTConfig, JEPAPredictor, SiTUGLU, SwiGLU (+3 more)

### Community 4 - "gen_teacher_data.py"
Cohesion: 0.08
Nodes (18): build_messages(), build_payload(), build_program(), chat_complete(), completed_function(), extract_code_block(), fn_name_from_prompt(), generate_records() (+10 more)

### Community 5 - "build_rust_corpus.py"
Cohesion: 0.07
Nodes (18): build_corpus(), take(), crate_license(), default_docs_root(), deterministic_order(), extract_html_text(), _Extractor, iter_cargo_rs() (+10 more)

### Community 6 - "Build Your Own LLM — Execution Plan"
Cohesion: 0.04
Nodes (45): 0. First Decision: What "Build My Own LLM" Means, Build Your Own LLM — Execution Plan, Day-1 Checklist (do this week), Phase 0 — Foundations & Setup (Week 1), Phase 1 — Mini-GPT From Scratch (Weeks 1–3) [Lane A], Phase 2 — Real Tokenizer (Week 3–4), Phase 3 — Data Pipeline (Weeks 3–5, overlaps Phase 2), Phase 4 — Pretraining Run #1: Small Real Model (Weeks 5–8) (+37 more)

### Community 8 - ".train"
Cohesion: 0.31
Nodes (5): add_contrib(), expand_active(), rebuild_heap(), replace_seq(), transition_to_stage2()

### Community 9 - "phase6.rs"
Cohesion: 0.10
Nodes (21): build_program(), distill_train_one_iteration(), ex(), grpo_clipped_loss_at_ratio_one(), grpo_completion_logprob_finite(), grpo_group_advantages(), grpo_length_penalty(), grpo_sampling_weights() (+13 more)

### Community 11 - "corpus_build.rs"
Cohesion: 0.15
Nodes (23): add_bytes(), ALLOW_LICENSE, BLOCK_TAGS, build_corpus(), BuildArgs, crate_license(), DENY_LICENSE, deterministic_order() (+15 more)

### Community 12 - "grpo.rs"
Cohesion: 0.12
Nodes (15): completion_logits(), distillation_loss(), encode(), pick_teacher(), train_distill(), completion_prompt(), extract_completion(), load_problems() (+7 more)

### Community 13 - "GPT"
Cohesion: 0.06
Nodes (19): Task 7: Optimizer, LR schedule, batching, sampling RNG, Task 6: Training CLI wiring + smoke, get_batch(), split_train_val(), GPT, load_train_tokenizer(), distributed_info(), load_packed() (+11 more)

### Community 14 - "sft.py"
Cohesion: 0.14
Nodes (14): build_example(), collate(), _encode(), load_examples(), main(), normalize_example(), render_assistant(), render_prompt() (+6 more)

### Community 15 - "mk"
Cohesion: 0.08
Nodes (11): Task 11: `oxlm` binary — all subcommands + HF export, build_hf_state_dict(), cached_logits(), mk(), TestCLA, TestKVCacheParity, TestMTLA, TestSIGRegKV (+3 more)

### Community 16 - "cli.rs"
Cohesion: 0.13
Nodes (22): build_hf_state_dict(), export_checkpoint(), hf_intermediate_size(), bin(), check_env_passes(), corpus_stats_on_sample(), gen_teacher_defaults_match_python(), help_lists_all_subcommands() (+14 more)

### Community 17 - "attn.rs"
Cohesion: 0.20
Nodes (11): Attention, AttnKind, Mla, Standard, causal_additive_mask(), QkNorm, repeat_heads(), rms_norm_head() (+3 more)

### Community 18 - "CharTokenizer"
Cohesion: 0.11
Nodes (13): Task 1: Workspace scaffold + char tokenizer + factory skeleton, main(), __getattr__(), CharTokenizer, load_bundled_tokenizer(), load_tokenizer(), tokenizer_from_checkpoint(), tokenizer_from_dict() (+5 more)

### Community 19 - "arch_variants.rs"
Cohesion: 0.22
Nodes (19): assert_causal(), attnres_causality_and_mtp_conflict(), base(), cfg_from(), dsa_forward_backward_generate(), gqa_shapes_and_fewer_params(), hybrid_dsa_pattern_and_aux(), hybrid_pattern_and_kda_causality() (+11 more)

### Community 20 - "mk"
Cohesion: 0.14
Nodes (8): 6. Verification (unit tests), batch(), mk(), TestCombined, TestGQA, TestMLA, TestMTP, TestSSA

### Community 21 - "GPT"
Cohesion: 0.15
Nodes (5): cross_entropy_mean(), GPT, sample_row(), LayerStats, SgfStats

### Community 22 - "AnyTokenizer"
Cohesion: 0.16
Nodes (9): AnyTokenizer, Bpe, BpeV3, Char, bundled_candidates(), load_bundled_tokenizer(), load_tokenizer_file(), load_train_tokenizer() (+1 more)

### Community 23 - "pretrain.rs"
Cohesion: 0.12
Nodes (7): get_batch(), split_train_val(), get_lr(), lr_schedule_python_values(), estimate_loss(), PretrainArgs, run_pretrain()

### Community 24 - "near_dedup.py"
Cohesion: 0.32
Nodes (6): bottom_k(), dedup_corpus(), estimate_jaccard(), line_hashes(), main(), TestSketch

### Community 25 - "tokenizer_v3.py"
Cohesion: 0.21
Nodes (3): _merge_ids(), split_paragraphs(), brute_force_encode()

### Community 28 - "sft.rs"
Cohesion: 0.21
Nodes (15): ckpt_prefix(), build_example(), collate(), encode(), EncodedExample, Example, first_str(), load_examples() (+7 more)

### Community 29 - "train_v3"
Cohesion: 0.20
Nodes (10): ChunkKey, Seq, Text, train_v3(), V3State, repo_root(), v2_training_reproduces_bundled_sample_tokenizer(), v3_no_picky_means_no_removals() (+2 more)

### Community 30 - "json"
Cohesion: 0.06
Nodes (20): load_tokenizer_file(), main(), main(), stats_for(), download_file(), _get(), list_tree(), main() (+12 more)

### Community 31 - "block.rs"
Cohesion: 0.18
Nodes (7): Block, BlockAttn, Kda, Soft, FeedForward, Dense, Moe

### Community 32 - "test"
Cohesion: 0.10
Nodes (20): jobs, test, python-version, name, on, pull_request, push, workflow_dispatch (+12 more)

### Community 33 - "test_phase4_arch.py"
Cohesion: 0.16
Nodes (5): RMSNorm, mk(), TestDefaultsLegacy, TestModernModel, TestRMSNorm

### Community 34 - "data_pipeline.rs"
Cohesion: 0.29
Nodes (11): license_allowed(), build_corpus_end_to_end_and_quota(), DECON_PROBLEM, decon_setup(), decontaminate_flags_verbatim_despite_whitespace(), decontaminate_ngram_index(), decontaminate_short_fragment_not_flagged(), dedup_drops_near_keeps_distinct() (+3 more)

### Community 35 - "tests/kv_cache.rs"
Cohesion: 0.28
Nodes (15): assert_close(), assert_generate_equivalent(), base(), cache_overflow_raises_but_exact_fit_works(), cat2(), cfg_from(), forward_kv_incremental_steps_match_full_recompute(), forward_kv_prefill_matches_full_forward() (+7 more)

### Community 36 - "mk"
Cohesion: 0.20
Nodes (7): batch(), mk(), moe_input(), TestAttentionResiduals, TestCombinedK3Lite, TestHybridAttention, TestLatentMoE

### Community 37 - "common.rs"
Cohesion: 0.15
Nodes (14): active_specials(), AllowedSpecial, All, List, None, build_default_specials(), default_specials(), NAMED_SPECIALS (+6 more)

### Community 38 - "BPETokenizerV3"
Cohesion: 0.12
Nodes (6): BPETokenizerV3, Event, Merge, Remove, save_json_value(), split_paragraphs()

### Community 39 - "Pretokenizer"
Cohesion: 0.17
Nodes (12): CONTRACTIONS, is_nd(), is_py_space(), is_word(), pretokenize(), Pretokenizer, Repr, Fancy (+4 more)

### Community 40 - "decontaminate.py"
Cohesion: 0.22
Nodes (6): find_contaminated(), load_eval_ngrams(), main(), ngram_hashes(), tokens_of(), TestDecontaminate

### Community 41 - "KVCache"
Cohesion: 0.19
Nodes (3): check_cache_support(), KVCache, LayerCache

### Community 42 - "AdamW"
Cohesion: 0.20
Nodes (4): AdamW, clip_grad_norm(), device_of(), ParamRef

### Community 43 - "BPETokenizer"
Cohesion: 0.18
Nodes (3): BPETokenizer, merge_ids(), token_preview()

### Community 44 - "tokenizer_oracle.rs"
Cohesion: 0.26
Nodes (10): all_committed_tokenizers_match_python(), bundled_loader_prefers_code_16k(), cases(), char_matches_python(), factory_dispatch_legacy_shapes(), oracle(), pretokenizer_matches_python(), repo_root() (+2 more)

### Community 45 - "pack_corpus.py"
Cohesion: 0.21
Nodes (8): Task 9: Data pipeline libraries (corpus build, dedup, decontaminate, pack, stats), _encode_task(), _init_worker(), main(), pack_corpus(), doc_bytes(), tasks(), verify()

### Community 46 - "model_core.rs"
Cohesion: 0.27
Nodes (9): backward_produces_grads_and_step_reduces_loss(), batch_ids(), causal_no_future_leakage(), cfg_small(), forward_shape_and_finite_loss(), generate_shape_and_greedy_deterministic(), modern_config_rms_rope_swiglu(), rejects_too_long() (+1 more)

### Community 47 - "LinearVar"
Cohesion: 0.15
Nodes (7): default_hidden(), Mlp, Gelu, Glu, MoE, quantile(), LinearVar

### Community 48 - "File Structure"
Cohesion: 0.14
Nodes (12): Execution Handoff, File Structure, Global Constraints, Review Focus, Rust Rebuild (OxLM → Rust, Full Parity) Implementation Plan, Self-Review, Task 0: Docs download + manifest (GATELOCK prerequisite), Task 12: Full verification, README/PLAN updates, freeze audit (+4 more)

### Community 49 - "train_v2.rs"
Cohesion: 0.20
Nodes (5): TrainTokenizerArgs, HeapEntry, train_v2(), V2Trainer, v2_training_honours_exact_vocab_and_roundtrips()

### Community 50 - "extract_html_text"
Cohesion: 0.29
Nodes (6): decode_charrefs(), extract_html_text(), Extractor, parse_attrs(), extractor_mdbook_main_only_and_pre_preserved(), extractor_rustdoc_line_numbers_stripped()

### Community 51 - "audit.rs"
Cohesion: 0.23
Nodes (5): audit(), AuditReport, intrinsic(), load_v2(), load_v3()

### Community 52 - "ABSTRACTS.md"
Cohesion: 0.06
Nodes (30): 2002.05709 — A Simple Framework for Contrastive Learning of Visual Representations, 2006.07733 — Bootstrap your own latent: A new approach to self-supervised Learning, 2007.05929 — Data-Efficient Reinforcement Learning with Self-Predictive Representations, 2103.03230 — Barlow Twins: Self-Supervised Learning via Redundancy Reduction, 2104.14294 — Emerging Properties in Self-Supervised Vision Transformers, 2105.04906 — VICReg: Variance-Invariance-Covariance Regularization for Self-Supervised Learning, 2110.09348 — Understanding Dimensional Collapse in Contrastive Self-supervised Learning, 2111.06377 — Masked Autoencoders Are Scalable Vision Learners (+22 more)

### Community 53 - "dedup.rs"
Cohesion: 0.29
Nodes (7): blake2b64(), bottom_k(), dedup_corpus(), estimate_jaccard(), line_hashes(), read_manifest(), sketch_identical_disjoint_and_near()

### Community 54 - "hashmap"
Cohesion: 0.29
Nodes (5): load_packed(), pack_corpus(), verify(), stats_for(), pack_and_verify_roundtrip()

### Community 55 - "B. The other 25 — foundations & neighbours (14)"
Cohesion: 0.07
Nodes (29): 10. VL-JEPA — arXiv:2512.10942 (2025-12-11), 11. JEPA for RL — arXiv:2504.16591 (2025-04-23), 12. BYOL — arXiv:2006.07733 (2020-06-13), 13. SimCLR — arXiv:2002.05709 (2020-02-13), 14. VICReg — arXiv:2105.04906 (2021-05-11), 15. Barlow Twins — arXiv:2103.03230 (2021-03-04), 16. DINO — arXiv:2104.14294 (2021-04-29), 17. data2vec — arXiv:2202.03555 (2022-02-07) (+21 more)

### Community 56 - "attn_sparse.rs"
Cohesion: 0.35
Nodes (4): causal_mask_cpu(), dsa_scores_and_mask(), KdaAttention, mask_tensor_from_additive()

### Community 57 - "LayerField"
Cohesion: 0.15
Nodes (10): check_sgf_support(), Entry, FrameRead, LayerField, merge_wells(), rotate_positions(), SgfConfig, spacing_pass() (+2 more)

### Community 59 - "Training on Kaggle (GPU)"
Cohesion: 0.17
Nodes (11): 1. Prepare the upload (from this machine, once packclean exists), 2. Notebook setup (GPU accelerator on, internet optional), 3. Get the code + data, 4. Smoke test on GPU (2 steps, ~1 min), 5. Pilot-20M run (the real first code pretrain), 6. Save outputs, 7. Full cyber-security run (Vyber07/cyber-security, gated), Google Colab alternative (recommended first try) (+3 more)

### Community 60 - "Norm"
Cohesion: 0.29
Nodes (3): Norm, Layer, Rms

### Community 61 - "oracle_logits.rs"
Cohesion: 0.43
Nodes (6): check(), legacy_matches_python(), mla_matches_python(), modern_gqa_matches_python(), moe_matches_python(), root()

### Community 62 - "checkpoint.rs"
Cohesion: 0.44
Nodes (3): load_checkpoint(), LoadedCheckpoint, save_checkpoint()

### Community 63 - "Kimi Design — Full-Stack Research Notes for oxlm"
Cohesion: 0.22
Nodes (8): 1. Architecture (K2), 2. Pre-training — the MuonClip story (their headline contribution), 3. Post-training lineage, 4. GLM vs Qwen vs Kimi — post-training compared, 5. OxLM adoption list (from Kimi specifically), k1.5 (the reasoning recipe K2 inherits), K2 post-training (agentic turn), Kimi Design — Full-Stack Research Notes for oxlm

### Community 64 - "Phase 3 — Rust Code Corpus (MVP slice built)"
Cohesion: 0.22
Nodes (8): Known caveats, Next in Phase 3, Ordering, dedup, provenance, Phase 3 — Rust Code Corpus (MVP slice built), Slice v1 (shuffled rebuild, quotas 8/4/3MB → 14.45MB, 1,080 docs), Sources (918MB of rustup docs on disk; 62,204 HTML files), Status update 2 (16k tokenizer + packing + trainer support), Status update (full build + dedup + code tokenizer v1)

### Community 66 - "Qwen4-35B-A3B — Design Summary (research notes)"
Cohesion: 0.25
Nodes (7): Architecture (the interesting part), Code-level findings (studied 2026-12-13 from the HF repo itself), Convergence across labs (the meta-lesson), Identity, OxLM mapping, Qwen4-35B-A3B — Design Summary (research notes), Serving / usage design

### Community 68 - "First Code Pretrain — Config Decision (draft, pending GPU/data scale-up)"
Cohesion: 0.29
Nodes (6): Candidate configs (vocab 16k tied embeddings, GELU MLP 4×, MHA unless noted), Decisions locked for Pilot-20M (when a GPU is available), Explicit non-goals for the pilot, First Code Pretrain — Config Decision (draft, pending GPU/data scale-up), Gate before the 100M-class run: data scale-up, Token budget vs corpus

### Community 69 - "Data Review — `data/tinyshakespeare.txt`"
Cohesion: 0.33
Nodes (5): Character/word stats, Data Review — `data/tinyshakespeare.txt`, Quality verdict, Recommendation, What it is

### Community 70 - "Block"
Cohesion: 0.11
Nodes (12): Global Constraints, MED (Multi-Encoder-Decoder) Implementation Plan, Review Focus, Self-review, Task 2: Bidirectional MED encoder, Task 3: Cross-attention decoder + `forward_med`, Task 5: Dataset and batch collation, Task 7: MED generation (+4 more)

### Community 71 - "GLM Post-Training Design — Research Notes for oxlm Phase 6"
Cohesion: 0.40
Nodes (4): GLM Post-Training Design — Research Notes for oxlm Phase 6, Mapping to oxlm Phase 6 (scaled honestly), Stage 1 details worth stealing, The GLM-4.5 design in one picture

### Community 72 - "oxlm-train"
Cohesion: 0.80
Nodes (5): oxlm, oxlm-data, oxlm-model, oxlm-tokenizer, oxlm-train

### Community 77 - "Command"
Cohesion: 0.08
Nodes (23): ExportHfArgs, GenerateArgs, GenTeacherDataArgs, Command, AuditTokenizer, BuildRustCorpus, CheckEnv, CorpusStats (+15 more)

### Community 78 - "sgf_field.rs"
Cohesion: 0.20
Nodes (17): de_rotate(), rotate_to(), assert_conservation(), base(), cfg_from(), flat(), flatf(), frame_cfg() (+9 more)

### Community 79 - "mk"
Cohesion: 0.17
Nodes (4): batch(), mk(), TestBaselineUnchanged, TestJEPA

### Community 80 - "pathbuf"
Cohesion: 0.14
Nodes (8): DistillOnPolicyArgs, GrpoArgs, RejectionSampleArgs, TrainArgs, Cli, warn_amp(), warn_device(), warn_threads()

### Community 81 - "hf_to_corpus.py"
Cohesion: 0.16
Nodes (9): _content_text(), _get(), _render_conversations(), _render_instruction_io(), _render_messages(), render_record(), _render_single_turn(), _render_text_chunk() (+1 more)

### Community 82 - "device"
Cohesion: 0.15
Nodes (4): check_env(), download_tinyshakespeare(), SftArgs, main()

### Community 83 - "JEPA in Oxlm: Latent Prediction as an Auxiliary Objective for a From-Scratch GPT"
Cohesion: 0.12
Nodes (16): 10. Limitations, 11. Conclusion, 1. Introduction, 2. Related work (30 papers, arXiv-verified), 4.1 EMA-predictor variant (default latent loss: SmoothL1), 4.2 STP variant (`jepa_loss="stp"`, weight ≈ 0.01–0.08), 4.3 What v1 deliberately does *not* do, 4. Method: Oxlm-JEPA (v1) (+8 more)

### Community 84 - "model.py"
Cohesion: 0.14
Nodes (4): Implemented in oxlm (Phase 5 architecture options), _cla_plan(), KDAAttention, _make_attn()

### Community 85 - "cmd_tokenizer.rs"
Cohesion: 0.18
Nodes (6): AuditTokenizerArgs, proxy_bpb(), show(), TokenizeDemoArgs, VocabSweepArgs, split_lines()

### Community 86 - "hashset"
Cohesion: 0.15
Nodes (5): BuildRustCorpusArgs, CorpusStatsArgs, DecontaminateArgs, NearDedupArgs, PackCorpusArgs

### Community 87 - "grpo.rs"
Cohesion: 0.33
Nodes (8): clipped_surrogate_loss(), completion_logprob(), encode(), group_advantages(), length_penalized_rewards(), problem_sampling_weights(), sample_without_replacement(), train_grpo()

### Community 88 - "MED v1 — Multi-Encoder-Decoder for OxLM"
Cohesion: 0.17
Nodes (10): Acceptance criteria, Architecture, Config surface, Data mapping (`scripts/pack_med.py`), Inference API (v1, no cache), MED v1 — Multi-Encoder-Decoder for OxLM, Motivation, Non-goals (v1) (+2 more)

### Community 89 - "select_files"
Cohesion: 0.22
Nodes (3): normalize_key(), select_files(), TestSelectAndBudget

### Community 90 - "convert_dir"
Cohesion: 0.24
Nodes (5): Task 4: MED packer, convert_dir(), _iter_file_records(), main(), TestConvertDir

### Community 91 - "decontaminate.rs"
Cohesion: 0.42
Nodes (5): find_contaminated(), hash_tuple(), load_eval_ngrams(), ngram_hashes(), tokens_of()

### Community 93 - "Kimi K3 — Design Summary (research notes)"
Cohesion: 0.22
Nodes (8): Architecture: three information-flow axes reworked at once, Headline numbers, Infra (the other half of the paper), K3.1-Pro delta + code-level findings (studied 2026-12-13 from the HF repo), Kimi K3 — Design Summary (research notes), OxLM relevance, Post-training: 9 experts → MOPD → 1 model, Pre-training

### Community 101 - "Task 2: Pretokenizer + BPE v2 encode/decode (load existing files)"
Cohesion: 0.33
Nodes (3): Task 2: Pretokenizer + BPE v2 encode/decode (load existing files), build_default_specials(), TestReservedSpecials

## Knowledge Gaps
- **33 isolated node(s):** `Standard`, `Mla`, `Train`, `Generate`, `Sft` (+28 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 590 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **25 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `GPTConfig` connect `GPTConfig` to `mk`, `grpo_train.py`, `Build Your Own LLM — Execution Plan`, `GPT`, `sft.py`, `mk`, `CharTokenizer`, `mk`, `test_phase4_arch.py`, `mk`, `File Structure`, `small_model`, `Block`, `mk`, `model.py`, `MED v1 — Multi-Encoder-Decoder for OxLM`, `.forward`, `MoE`, `NgramEmbedding`?**
  _High betweenness centrality (0.120) - this node is a cross-community bridge._
- **Are the 20 inferred relationships involving `GPTConfig` (e.g. with `3. Codebase audit: where JEPA can attach in Oxlm` and `5. Implementation mapping`) actually correct?**
  _`GPTConfig` has 20 INFERRED edges - model-reasoned connections that need verification._
- **What connects `Standard`, `Mla`, `Train` to the rest of the system?**
  _33 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `teacher_data.rs` be split into smaller, more focused modules?**
  _Cohesion score 0.06836055656382335 - nodes in this community are weakly interconnected._
- **Why does `GPT` connect `GPT` to `mk`, `test_phase4_arch.py`, `grpo_train.py`, `GPTConfig`, `mk`, `small_model`, `Block`, `sft.py`, `mk`, `mk`, `CharTokenizer`, `model.py`, `mk`, `.forward`?**
  _High betweenness centrality (0.062) - this node is a cross-community bridge._
- **Are the 4 inferred relationships involving `GPT` (e.g. with `Task 3: Cross-attention decoder + `forward_med`` and `__getattr__()`) actually correct?**
  _`GPT` has 4 INFERRED edges - model-reasoned connections that need verification._
- **Should `grpo_train.py` be split into smaller, more focused modules?**
  _Cohesion score 0.06994535519125683 - nodes in this community are weakly interconnected._