# Book-to-project map

**Source PDF:** `/storage/emulated/0/Download/Build-a-large-language-models.pdf`  
**Book:** Sebastian Raschka, *Build a Large Language Model (From Scratch)*  
**PDF length:** 299 pages  
**Mapping date:** 2026-12-18

## How this map was made

The PDF's text layer and table of contents (PDF pages 7–12) were read with `pypdf`. Project status was checked against the code graph and the relevant files in `oxlm/` and `scripts/`. Some pages contain figures or image-only content; those details were **not OCR-verified** and are not treated as confirmed project requirements.

## Current position

The main pretraining track is at **Chapter 5: Pretraining on unlabeled data**. Chapters 1–4 have substantial implementations, while Chapters 6–7 are later fine-tuning stages. Some post-training experiments (basic SFT, GRPO, distillation, and teacher-data scripts) already exist beyond the book's main sequence.

The existing `checkpoints/tiny_best.pt` is at step 0, not a verified long-pretraining checkpoint. A two-step local smoke test reduced training loss from `4.0531` to `3.9661`, but its generated text was gibberish, as expected for severe undertraining.

## Chapter-by-chapter mapping

### Chapter 1 — Understanding large language models

- **Book focus:** LLM concepts, applications, transformer architecture, datasets, and GPT architecture.
- **Project evidence:** `README.md`, `PLAN.md`, `oxlm/model.py`, and the model configuration docs.
- **Status:** Conceptual groundwork and architecture documentation are present. This chapter is primarily reading/conceptual rather than a single implementation deliverable.

### Chapter 2 — Working with text data

- **Book focus:** word embeddings, tokenization, token IDs, special context tokens, BPE, sliding-window sampling, token embeddings, and positional encoding.
- **Project evidence:** `oxlm/tokenizer_char.py`, `oxlm/tokenizer_bpe.py`, `oxlm/tokenizer_v3.py`, `oxlm/data.py`, and embedding/position code in `oxlm/model.py`.
- **Status:** Mostly implemented at the project level: character and byte-level BPE tokenizers, special tokens, train/validation splitting, sliding-window batches, and token/position embeddings. The book's individual exercises are not a one-to-one checklist.

### Chapter 3 — Coding attention mechanisms

- **Book focus:** self-attention, trainable attention weights, causal masking, attention dropout, and multi-head attention.
- **Project evidence:** `CausalSelfAttention` and related attention implementations in `oxlm/model.py`.
- **Status:** Core self-attention, causal masking, and multi-head attention are implemented. GQA, MLA, and other architecture options go beyond the book's core chapter. Exact exercise-by-exercise coverage has not been audited.

### Chapter 4 — Implementing a GPT model from scratch to generate text

- **Book focus:** LLM architecture, layer normalization, GELU feed-forward networks, residual connections, transformer blocks, the GPT model, and text generation.
- **Project evidence:** `oxlm/model.py` (`RMSNorm`, `MLP`/`SwiGLU`, `Block`, `GPT`, `generate`, and `generate_cached`).
- **Status:** Core architecture and generation are implemented, including temperature, top-k, and top-p sampling in the model. The `oxlm/generate.py` CLI currently exposes temperature and top-k but not top-p.

### Chapter 5 — Pretraining on unlabeled data

- **Book focus:** evaluating generative text models, generation loss, training/validation loss, the training loop, decoding strategies, checkpoint save/load, and loading pretrained weights.
- **Project evidence:** `oxlm/train.py`, `oxlm/utils.py`, `oxlm/generate.py`, `oxlm/model.py`, and checkpoint helpers.
- **Status:** **Current chapter.** Training/validation loss, warmup/cosine scheduling, checkpointing, and sampling are present. A real pretraining run, robust held-out evaluation, and the book's OpenAI-pretrained-weight workflow are not complete. The generation CLI's missing top-p option is a small concrete gap.

### Chapter 6 — Fine-tuning for classification

- **Book focus:** classification datasets, data loaders, pretrained-weight initialization, a classification head, classification loss/accuracy, and fine-tuning.
- **Project evidence:** no classification head or Chapter 6 training pipeline was found.
- **Status:** **Not started.** This is the next major book chapter after completing Chapter 5.

### Chapter 7 — Fine-tuning to follow instructions

- **Project evidence:** `oxlm/sft.py` provides basic instruction/response normalization, batching, SFT training, and checkpointing.
- **Book focus:** instruction dataset preparation, data loaders, loading a pretrained LLM, instruction fine-tuning, response extraction, and evaluation.
- **Status:** **Partial.** Basic SFT exists, but the complete instruction-following workflow and evaluation are not finished.

## Appendices

- **Appendix A — Introduction to PyTorch:** background reading, not a separate project deliverable.
- **Appendix D — Adding bells and whistles to the training loop:** the project has AMP, gradient checkpointing, distributed training, and compilation options, but these are not a verified one-to-one match to the book's appendix exercises.
- **Appendix E — Parameter-efficient fine-tuning with LoRA:** no LoRA implementation was found; `PLAN.md` mentions it as future work.

## Gaps and next actions

1. Complete a meaningful Chapter 5 pretraining run with held-out evaluation and persistent checkpoints.
2. Add the missing top-p argument to `oxlm/generate.py` if CLI parity with the model is desired.
3. Use a larger corpus/BPE tokenizer and enough training steps before expecting readable generations.
4. Implement Chapter 6 classification fine-tuning after the base pretraining track is validated.
5. Finish Chapter 7's response extraction and instruction-following evaluation; later DPO/LoRA/serving work remains separate.

## Colab notebook

The notebook is at `notebooks/oxlm_colab.ipynb`. It clones GitHub and downloads Tiny Shakespeare automatically. It now includes an explicit from-scratch pretraining stage (`STEPS = 2000`) followed by cyber-security SFT fine-tuning. Short runs are still only smoke tests; use a larger corpus and more steps for production-quality generations.

## Verification limitation

This is a code-and-text-layer mapping, not a claim that every page or figure in the PDF was visually reviewed. Figure-only details require visual review or OCR with orientation correction.
