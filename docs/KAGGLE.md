# Training on Kaggle (GPU)

Our code already supports CUDA (`--device auto` → CUDA when present, autocast,
batches moved to device). Kaggle gives free T4-class GPUs — enough for the
Pilot-20M config in `docs/PRETRAIN_CONFIG.md`. Plan: finish the tokenizer
(v2-16k is done + bundled; v3-8k comparison + clean repack are the remaining
optional steps), upload the packed shards as a Kaggle Dataset, train in a
GPU notebook.

## Google Colab alternative (recommended first try)

Colab's GPU image ships a CUDA PyTorch build and allows `git clone`, which
avoids both Kaggle kernel failures we hit (no internet/DNS for clone, CPU
torch wheel). Open directly in Colab:
**https://colab.research.google.com/github/james3124/oxlm/blob/main/colab_pilot.ipynb**

1. Runtime → Change runtime type → **GPU (T4)**.
2. Secrets (🔑 left sidebar): add `KAGGLE_API_TOKEN` — the notebook pulls the
   private `cideagino/oxlm-packclean` dataset via `kagglehub`.
   Fallback if the secret isn't set: download `data/colab_upload/packclean.zip`
   (built locally, gitignored) and upload/unzip it in Colab's Files panel.
3. Run cells top-to-bottom: GPU check → clone + `pip install -e .` → dataset
   download → 2-step smoke → Pilot-20M. Download `pilot20m.pt` from the Files
   panel before disconnecting (Colab disk is ephemeral, sessions drop when idle).

The Kaggle path below remains supported (dataset + kernel push via API).

**v3 status (2026-12-13):** dataset `cideagino/oxlm-packclean` v3 uploaded (code zip from oxlm `463cfb5` + unchanged packclean shards), kernel `cideagino/oxlm-pilot-training` **version 4** pushed (QUEUED at push time). Fixed recipe: GradScaler+fp16, LR 0.0006, RMSNorm/RoPE/SwiGLU/QK-norm, best-val checkpointing — v2 diverged (loss 9.76→92.85) under fp16 without scaler and its checkpoint is unusable. Watch at https://www.kaggle.com/code/cideagino/oxlm-pilot-training ; checkpoints land in the kernel Output (`pilot20m.pt` + `pilot20m_best.pt` + log). Download outputs when complete, then evaluate before any Phase 6 (SFT/GRPO) work.

**v4 status (2026-12-15):** the notebooks now train with **JEPA + SIGReg-on-KV** (`--jepa-weight 0.1 --sigreg-kv-weight 0.01 --sigreg-kv-projections 128`; the regularizer is λ=0.01 per arXiv:2607.17019 and costs <0.35% perplexity) and the after-training cell generates with the **incremental KV cache** (`oxlm.generate --use-kv-cache`). Rebuild the code zip from the working tree (`python scripts/build_kaggle_zip.py`), upload it as a new version of `cideagino/oxlm-packclean`, and push kernel `cideagino/oxlm-pilot-training`. MTLA/CLA stay out of this recipe (MTLA needs MLA+learned positions; CLA is a separate matched ablation).

## 1. Prepare the upload (from this machine, once packclean exists)

Upload a Kaggle Dataset containing:

- `packclean-*.bin` + `packclean.meta.json` (from `scripts/pack_corpus.py`, decontaminated + doc-shuffled) — ~36MB, trivial for a Dataset
- `oxlm-code.zip` — the training code, rebuilt per code version. Build it deterministically from the working tree (uncommitted work included) and upload it with the shards:

```bash
python scripts/build_kaggle_zip.py          # -> oxlm-code.zip (~0.24 MB, 39 files)
```

The tokenizer needs **no upload**: `code_bpe_v2_16k.json` is bundled in the
repo package (`oxlm/data/`), so in the notebook it's just
`from oxlm import load_bundled_tokenizer` after `pip install -e .`.

## 2. Notebook setup (GPU accelerator on, internet optional)

**Fastest path:** open the prepared notebook [`notebooks/kaggle_pilot.ipynb`](../notebooks/kaggle_pilot.ipynb)
in this repo — copy its cells into a new Kaggle notebook (GPU T4 x2, internet
on), attach the shards dataset, run top-to-bottom: GPU check → clone +
`pip install -e .` → locate `packclean.meta.json` under `/kaggle/input/` →
bundled-tokenizer check → 2-step GPU smoke → Pilot-20M training cell.
The manual steps below are the same thing spelled out.

```python
import torch
print(torch.__version__, torch.cuda.is_available())
print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU ONLY - enable GPU")
```

⚠️ **Do not pip-install torch in the notebook** — Kaggle ships a GPU build.
`pip install -e .` is enough (package has zero required deps; the `[train]`
extra would pull a CPU/default wheel and break CUDA).

## 3. Get the code + data

```bash
!git clone https://github.com/james3124/oxlm.git
%cd Oxlm
# packed shards + tokenizer uploaded as a Kaggle Dataset appear under /kaggle/input/<dataset>/
!ls /kaggle/input/
```

## 4. Smoke test on GPU (2 steps, ~1 min)

```bash
!OMP_NUM_THREADS=4 python -u -m oxlm.train \
    --data-bin /kaggle/input/<dataset>/packclean.meta.json \
    --tokenizer bpe --tokenizer-path /kaggle/input/<dataset>/code_bpe_v2_16k.json \
    --steps 2 --batch-size 16 --block-size 1024 \
    --n-embd 384 --n-layer 8 --n-head 6 \
    --amp-dtype fp16 \
    --out /kaggle/working/smoke.pt
```

Verify: `device: cuda` in the packed-data log line, loss starts ≈ ln(16000) ≈ 9.68.

## 5. Pilot-20M run (the real first code pretrain)

Config from `docs/PRETRAIN_CONFIG.md`: d384 · L8 · H6 · ctx1024 · vocab16k ≈ 20.7M params.
At batch 32 × 1024 = 32k tokens/step, one epoch over ~18.4M tokens ≈ 560 steps;
5 epochs ≈ 2,800 steps. T4-friendly settings: `--amp-dtype fp16` (T4 has no
native bf16 tensor cores), gradient checkpointing on if OOM (add via config
later if needed), periodic saves so a session timeout loses ≤250 steps.

```bash
!python -u -m oxlm.train \
    --data-bin /kaggle/input/<dataset>/packclean.meta.json \
    --tokenizer bpe --tokenizer-path /kaggle/input/<dataset>/code_bpe_v2_16k.json \
    --steps 2800 --batch-size 32 --block-size 1024 \
    --n-embd 384 --n-layer 8 --n-head 6 \
    --learning-rate 0.001 --warmup-steps 50 \
    --amp-dtype fp16 --save-every 250 \
    --out /kaggle/working/pilot20m.pt 2>&1 | tee /kaggle/working/pilot20m.log
```

## 6. Save outputs

Checkpoints/logs land in `/kaggle/working/` — download them from the
notebook's Output tab (or save as a new Dataset version) before the session
ends. Kaggle sessions time out (~12h) and `/kaggle/working` is wiped between
versions — `--save-every` + frequent manual downloads are the safety net.

## 7. Full cyber-security run (Vyber07/cyber-security, gated)

The dedicated kernel is `cideagino/oxlm-cybersec-training`
(`notebooks/kaggle_cybersec.ipynb`, copy in `notebooks/kaggle_kernel/cybersec.ipynb`),
GPU T4 x2, Internet on, code dataset `cideagino/oxlm-packclean` attached.

1. Accept the terms at
   https://huggingface.co/datasets/Vyber07/cyber-security and add your
   `hf_...` token as a Kaggle Secret named **`HF_TOKEN`**
   (Add-ons → Secrets). The notebook reads it through `kaggle_secrets`.
2. Run all cells. Everything stays on Kaggle's disk:
   - the repo is ~11.7 GB including duplicate copies; `hf_download.py`
     collapses name-level duplicates and downloads every unique file
     (**~4.1 GB**, 192 files, caps `0 0`);
   - `.jsonl` is read line by line and `hf_to_corpus.py` streams the full
     corpus to disk (no 250 MB cap, no multi-GB RAM blob); the raw download
     is then deleted. The converter covers every record shape in the tree:
     ShareGPT, Instruction/IO, OpenAI `messages`, flat
     `system`/`user`/`assistant`, and plain `text` PDF chunks (the 660 MB
     `aws_pdf_chunks.json` and 626 MB single-turn files used to be skipped);
   - `pack_corpus.py --workers 4` packs the full corpus (measured 9.7 →
     28.0 MB/min locally, ~120k tokens/s; ~1h45m for a 3 GB text corpus).
3. The training step count is computed from the packed token count:
   `2 * tokens / (32 * 1024)`, clamped to 2,000–30,000 to stay inside the
   ~12 h session. Checkpoints every 1,000 steps, `--max-disk-mb 5120`.

Publish the kernel without burning a GPU run until the secret exists:

```bash
kaggle kernels push -p notebooks/kaggle_kernel --no-run
```

After the secret is set, open the kernel on Kaggle and **Run All** (or push
again without `--no-run`). Rebuild the code dataset first whenever the
working tree changes:

```bash
python scripts/build_kaggle_zip.py
cp oxlm-code.zip <dataset-upload-dir>/oxlm-code.zip
kaggle datasets version -p <dataset-upload-dir> -m "code update" -r skip
```

## Storage budget (Kaggle working/dataset quotas)

Everything is sized to stay far under the quota; periodic saves **overwrite**
fixed paths (never per-step files):

| Artifact | Size | Notes |
|---|---|---|
| Dataset: packclean shards (4×.bin + meta) | ~31MB | uploaded once |
| Dataset: `oxlm-code.zip` | ~0.2MB | rebuilt per code version |
| Kernel working: `pilot20m.pt` (periodic, overwritten) | ~250MB | weights + Adam state + scaler |
| Kernel working: `pilot20m_best.pt` (overwritten on improvement) | ~250MB | best-val protection |
| Kernel working: log (`tee`) | a few MB | 2,800 steps |

Total training footprint ≈ **0.5GB**. Trainer also has `--max-disk-mb` (storage
guard: skips a save when the output dir exceeds the cap) — set it in the
notebook command for belt-and-braces on larger future runs. Teacher-data
generation (`scripts/gen_teacher_data.py`) caps output with `--max-records`
and `--max-output-mb` (default 1GB).

## Notes / gotchas

- **T4 vs bf16:** Turing T4 lacks bf16 tensor cores; use `--amp-dtype fp16`.
  On A100/L4/H100 Kaggle accelerators use the default bf16.
- **CPU torch wheel trap:** never `pip install torch --index-url .../whl/cpu`
  inside Kaggle — it overwrites the GPU build and `cuda.is_available()` goes False.
- **Val split caveat:** packed docs are shuffled, so last-10% val is mixed-source ✓.
  (The older non-clean `pack.*` shards are source-grouped — don't train eval-critical runs on them.)
- **Expectations:** 20M params × 5 epochs on 18M tokens is a pipeline pilot —
  watch val loss/BPB go down and sample generations become Rust-shaped. Real
  capability needs the ≥1GB data scale-up in `docs/PRETRAIN_CONFIG.md`.
