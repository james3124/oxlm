# MED (Multi-Encoder-Decoder) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `@subagent-driven-development` or `@executing-plans` to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a default-off MED v1 to OxLM: two bidirectional encoders (instruction, context) feeding the existing decoder through per-block cross-attention.

**Architecture:** One decoder stack + two small bidirectional encoder trunks. Memory is the concatenation of both encoder outputs plus a learned segment embedding; each decoder block gains a pre-norm cross-attention sub-layer. Training uses teacher forcing on `[bos] + out[:-1]`; targets are padded with `-100`. Encoders support padding masks; empty context streams are padded to width 1 and fully masked.

**Tech Stack:** Python 3.12, PyTorch 2.15 (`F.scaled_dot_product_attention`), unittest.

**Spec:** `docs/MED_DESIGN.md` (paper: `docs/papers/2006.10414-multi-encoder-decoder.pdf`)

## Global Constraints

- MED is **default off**. `med_enabled=False` must leave parameters, logits, and checkpoint keys identical to the current baseline.
- v1 supports only `attn_type` in `{"mha","gqa"}`, `pos_type="rope"`, dense MLP (`gelu`/`swiglu`/`situ`).
- v1 rejects `mla`, `ssa`, `dsa`, `hybrid`, `attn_residuals`, `ngram_vocab_size>0`, `moe_experts>0`, `mtp_depth>0`, `cla_factor>1`, `mtla_stride>1`, `jepa_weight>0`, `sigreg_kv_weight>0`.
- No new dependencies. Tests: `.venv/bin/python -m unittest <module>`. Full suite: `.venv/bin/python -m unittest discover -s tests`.
- Never add special tokens inside packed `inst`/`ctx`/`out` fields; the loader adds BOS/EOS.
- Checkpoints keep the existing `config` dict; MED fields persist automatically.

## Review Focus

- **Empty context:** records with no `Input` must batch and train without NaNs. Test: `test_loader_empty_ctx`, `test_forward_med_empty_ctx`.
- **Padding leakage:** padded encoder positions must not change valid-position outputs or logits. Test: `test_encoder_ignores_padding`, `test_forward_med_ignores_ctx_padding`.
- **Decoder causality:** cross-attention must not let future decoder tokens affect earlier logits. Test: `test_forward_med_is_causal`.
- **Target masking:** `-100` padded targets must not contribute to the loss. Test: `test_med_batch_targets_masked`.
- **Default-off parity:** baseline state-dict keys and logits unchanged. Test: `test_med_off_adds_no_params` plus the full suite.

---

### Task 1: Config surface and validation

**Files:**
- Modify: `oxlm/model.py` (`GPTConfig` fields + `__post_init__`)
- Test: `tests/test_med.py` (new)

**Interfaces:**
- Produces: `GPTConfig.med_enabled: bool = False`, `GPTConfig.med_encoder_layers: int = 2`

- [ ] **Step 1: Write the failing tests**

```python
import unittest
from oxlm.model import GPTConfig

def cfg(**kw):
    base = dict(vocab_size=64, block_size=32, n_layer=2, n_head=2, n_embd=16,
                dropout=0.0)
    base.update(kw)
    return GPTConfig(**base)

class TestMEDConfig(unittest.TestCase):
    def test_med_off_by_default(self):
        c = cfg()
        self.assertFalse(c.med_enabled)
        self.assertEqual(c.med_encoder_layers, 2)

    def test_valid_med_config(self):
        c = cfg(med_enabled=True, med_encoder_layers=2,
                pos_type="rope", attn_type="mha")
        self.assertTrue(c.med_enabled)

    def test_med_rejects_incompatible_features(self):
        for kw in ({"pos_type": "learned"}, {"cla_factor": 2},
                   {"mtla_stride": 2}, {"jepa_weight": 0.1},
                   {"sigreg_kv_weight": 0.01}, {"mtp_depth": 1},
                   {"moe_experts": 2}, {"attn_type": "mla"},
                   {"attn_type": "ssa"}):
            with self.assertRaises(AssertionError, msg=str(kw)):
                cfg(med_enabled=True, **kw)
```

- [ ] **Step 2: Run to verify RED**

Run: `.venv/bin/python -m unittest tests.test_med -v`
Expected: FAIL — `TypeError: __init__() got an unexpected keyword argument 'med_enabled'`.

- [ ] **Step 3: Add fields and asserts**

Add to `GPTConfig` after `cla_factor`:

```python
    # --- MED (arXiv:2006.10414); default off ---
    med_enabled: bool = False
    med_encoder_layers: int = 2      # layers per encoder (two encoders total)
```

In `__post_init__`, before the `moe_experts` block:

```python
        assert self.med_encoder_layers >= 1
        if self.med_enabled:
            assert self.attn_type in ("mha", "gqa"), (
                "MED v1 requires attn_type='mha' or 'gqa'")
            assert self.pos_type == "rope", "MED v1 requires pos_type='rope'"
            assert not self.attn_residuals
            assert self.ngram_vocab_size == 0
            assert self.moe_experts == 0
            assert self.mtp_depth == 0
            assert self.cla_factor == 1
            assert self.mtla_stride == 1
            assert self.jepa_weight == 0.0, "MED + JEPA not supported (v1)"
            assert self.sigreg_kv_weight == 0.0, "MED + SIGReg not supported (v1)"
```

- [ ] **Step 4: Verify GREEN**

Run: `.venv/bin/python -m unittest tests.test_med -v`
Expected: PASS (3 tests).

- [ ] **Step 5: Commit**

```bash
git add oxlm/model.py tests/test_med.py
git commit -m "med: add default-off config surface"
```

---

### Task 2: Bidirectional MED encoder

**Files:**
- Modify: `oxlm/model.py` (add `MEDSelfAttention`, `MEDEncoderBlock`, `MEDEncoder`; extract `_make_mlp`)
- Test: `tests/test_med.py`

**Interfaces:**
- Produces: `MEDEncoder(cfg).forward(idx: LongTensor[B,T], attention_mask: BoolTensor[B,T] | None = None) -> FloatTensor[B,T,C]`
- Produces: module-level `_make_mlp(cfg) -> nn.Module` (used by `Block` and `MEDEncoderBlock`; must preserve `Block` behavior)

- [ ] **Step 1: Write the failing tests**

```python
import torch
from oxlm.model import MEDEncoder

class TestMEDEncoder(unittest.TestCase):
    def test_shape_and_padding(self):
        c = cfg(med_enabled=True)
        enc = MEDEncoder(c)
        idx = torch.randint(0, c.vocab_size, (2, 5))
        mask = torch.ones(2, 5, dtype=torch.bool)
        mask[1, 3:] = False
        out = enc(idx, attention_mask=mask)
        self.assertEqual(out.shape, (2, 5, c.n_embd))
        padded = torch.cat([idx, torch.zeros(2, 2, dtype=torch.long)], dim=1)
        pmask = torch.cat([mask, torch.zeros(2, 2, dtype=torch.bool)], dim=1)
        out2 = enc(padded, attention_mask=pmask)
        self.assertTrue(torch.allclose(out, out2[:, :5], atol=1e-5))

    def test_is_bidirectional(self):
        c = cfg(med_enabled=True)
        enc = MEDEncoder(c).eval()
        x = torch.randint(0, c.vocab_size, (1, 6))
        x2 = x.clone()
        x2[:, -1] = (x2[:, -1] + 1) % c.vocab_size
        a = enc(x)
        b = enc(x2)
        self.assertFalse(torch.allclose(a[:, 0], b[:, 0], atol=1e-6))

    def test_empty_sequence(self):
        c = cfg(med_enabled=True)
        out = MEDEncoder(c)(torch.zeros(2, 0, dtype=torch.long))
        self.assertEqual(out.shape, (2, 0, c.n_embd))
```

- [ ] **Step 2: Verify RED**

Run: `.venv/bin/python -m unittest tests.test_med -v`
Expected: FAIL — `ImportError: cannot import name 'MEDEncoder'`.

- [ ] **Step 3: Implement the encoder**

- Extract the MLP-selection block from `Block.__init__` into `_make_mlp(cfg)` and call it from both `Block` and `MEDEncoderBlock` (same `moe_experts`/`situ`/`swiglu`/`gelu` order).
- `MEDSelfAttention`: MHA/GQA (`n_kv_heads`), RoPE with the same interleaved-pair math as `CausalSelfAttention._apply_rope`, `qk_norm` if `cfg.qk_norm`, **no causal mask**. Use `F.scaled_dot_product_attention` with `attn_mask=attention_mask[:, None, None, :]` (bool, `True` = keep). Return all-zero output for `T == 0`.
- `MEDEncoderBlock`: pre-norm `x = x + attn(ln1(x)); x = x + mlp(ln2(x))`.
- `MEDEncoder`: token embedding + `med_encoder_layers` blocks + `ln_f`; no position table (RoPE only). For `T == 0`, return a `(B,0,C)` tensor.

- [ ] **Step 4: Verify GREEN**

Run: `.venv/bin/python -m unittest tests.test_med -v`
Expected: PASS (6 tests).

- [ ] **Step 5: Verify the MLP refactor did not change the baseline**

Run: `.venv/bin/python -m unittest tests.test_model tests.test_model_modern`
Expected: PASS (existing suites).

- [ ] **Step 6: Commit**

```bash
git add oxlm/model.py tests/test_med.py
git commit -m "med: add bidirectional encoders"
```

---

### Task 3: Cross-attention decoder + `forward_med`

**Files:**
- Modify: `oxlm/model.py` (`MEDCrossAttention`; `Block` cross-attn option; `GPT` MED modules + `forward_med`)
- Test: `tests/test_med.py`

**Interfaces:**
- Produces: `Block(cfg, layer_idx=0, cross_attn: bool = False)`; attributes `cross_attn` and `ln_cross` are `None` when off.
- Produces: `Block.forward(x, past_kv=None, position_offset=0, return_kv=False, shared_kv=None, memory=None, memory_mask=None)`
- Produces: `GPT.encode_med(idx_inst, idx_ctx, inst_mask=None, ctx_mask=None) -> (memory, memory_mask)`
- Produces: `GPT.forward_med(idx_inst, idx_ctx, decoder_idx, targets=None, inst_mask=None, ctx_mask=None) -> (logits, loss)`

- [ ] **Step 1: Write the failing tests**

```python
from oxlm.model import GPT

def med_model(**kw):
    c = cfg(med_enabled=True, **kw)
    return GPT(c).eval()

class TestMEDForward(unittest.TestCase):
    def test_med_off_adds_no_params(self):
        c = cfg()
        m = GPT(c)
        self.assertIsNone(m.med_encoder_inst)
        self.assertIsNone(m.med_encoder_ctx)
        self.assertIsNone(m.med_type_embedding)
        self.assertTrue(all(b.cross_attn is None for b in m.blocks))

    def test_forward_med_loss_and_grads(self):
        m = med_model()
        inst = torch.randint(0, 64, (2, 6))
        ctx = torch.randint(0, 64, (2, 4))
        dec = torch.randint(0, 64, (2, 5))
        tgt = torch.randint(0, 64, (2, 5))
        logits, loss = m.forward_med(inst, ctx, dec, tgt)
        self.assertEqual(logits.shape, (2, 5, 64))
        self.assertTrue(torch.isfinite(loss))
        m.train()
        _, loss = m.forward_med(inst, ctx, dec, tgt)
        loss.backward()
        self.assertIsNotNone(m.med_encoder_inst.token_embedding.weight.grad)
        self.assertIsNotNone(m.blocks[0].cross_attn.q_proj.weight.grad)

    def test_forward_med_is_causal(self):
        m = med_model()
        inst = torch.randint(0, 64, (1, 5))
        ctx = torch.randint(0, 64, (1, 3))
        dec = torch.randint(0, 64, (1, 5))
        dec2 = dec.clone()
        dec2[:, -1] = (dec2[:, -1] + 1) % 64
        a, _ = m.forward_med(inst, ctx, dec)
        b, _ = m.forward_med(inst, ctx, dec2)
        self.assertTrue(torch.allclose(a[:, :-1], b[:, :-1], atol=1e-5))
        self.assertFalse(torch.allclose(a[:, -1], b[:, -1]))

    def test_forward_med_empty_ctx(self):
        m = med_model()
        inst = torch.randint(0, 64, (2, 5))
        dec = torch.randint(0, 64, (2, 4))
        tgt = torch.randint(0, 64, (2, 4))
        logits, loss = m.forward_med(inst, torch.zeros(2, 0, dtype=torch.long), dec, tgt)
        self.assertEqual(logits.shape, (2, 4, 64))
        self.assertTrue(torch.isfinite(loss))

    def test_forward_med_ignores_ctx_padding(self):
        m = med_model()
        inst = torch.randint(0, 64, (2, 5))
        ctx = torch.randint(0, 64, (2, 4))
        dec = torch.randint(0, 64, (2, 4))
        tgt = torch.randint(0, 64, (2, 4))
        a, _ = m.forward_med(inst, ctx, dec, tgt)
        ctx2 = torch.cat([ctx, torch.zeros(2, 3, dtype=torch.long)], dim=1)
        mask = torch.ones(2, 7, dtype=torch.bool)
        mask[:, 4:] = False
        b, _ = m.forward_med(inst, ctx2, dec, tgt, ctx_mask=mask)
        self.assertTrue(torch.allclose(a, b, atol=1e-5))
```

- [ ] **Step 2: Verify RED**

Run: `.venv/bin/python -m unittest tests.test_med -v`
Expected: FAIL — `AttributeError: 'GPT' object has no attribute 'med_encoder_inst'`.

- [ ] **Step 3: Implement**

- `MEDCrossAttention`: pre-norm applied by the caller; `q_proj` on decoder states, `k_proj`/`v_proj` on memory, `out_proj`; `F.scaled_dot_product_attention` with `memory_mask[:, None, None, :]` (bool, `True` = keep); no causal mask.
- `Block`: add `cross_attn=False`; when true create `ln_cross` and `cross_attn`. In `_forward_inner`, after the self-attention residual and before the MLP:
  `if self.cross_attn is not None and memory is not None: x = x + self.cross_attn(self.ln_cross(x), memory, memory_mask)`.
  Skip gradient checkpointing when `cross_attn is not None` (v1) so memory is not dropped.
- `GPT.__init__`: when `cfg.med_enabled`, create `med_encoder_inst = MEDEncoder(cfg)`, `med_encoder_ctx = MEDEncoder(cfg)`, `med_type_embedding = nn.Embedding(2, cfg.n_embd)`; otherwise all three are `None`. Build trunk blocks with `cross_attn=cfg.med_enabled`.
- `GPT.encode_med`: encode both streams (skip `ctx` when `T == 0`), add type embeddings (`0` for inst, `1` for ctx), concat along dim 1, concat boolean masks; default masks are all-true.
- `GPT.forward_med`: `memory, mask = self.encode_med(...)`; `x = token_embedding(decoder_idx)` + dropout; run each block with `memory`/`memory_mask`; `ln_f` + `lm_head`; CE with `targets` if given. No JEPA/SIGReg/MTP terms (config asserts them off). Return `(logits, loss)`.

- [ ] **Step 4: Verify GREEN**

Run: `.venv/bin/python -m unittest tests.test_med -v`
Expected: PASS (11 tests).

- [ ] **Step 5: Verify baseline default-off parity**

Run: `.venv/bin/python -m unittest tests.test_model tests.test_model_modern tests.test_kv_cache_mtla`
Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add oxlm/model.py tests/test_med.py
git commit -m "med: add cross-attention decoder and forward_med"
```

---

### Task 4: MED packer

**Files:**
- Create: `scripts/pack_med.py`
- Test: `tests/test_med_pack.py` (new)

**Interfaces:**
- Produces: `extract_example(rec) -> tuple[str, str, str] | None`
- Produces: `pack_med(in_dir: Path, out_prefix: Path, tokenizer_path: Path, source_name: str = "cyber_med", max_examples: int | None = None) -> dict`
- Outputs: `<prefix>-inst.bin`, `<prefix>-ctx.bin`, `<prefix>-out.bin`, `<prefix>.meta.json`

- [ ] **Step 1: Write the failing tests**

```python
import json, sys, tempfile, unittest
from pathlib import Path
sys.path.insert(0, "scripts")
from pack_med import extract_example, pack_med

class TestExtract(unittest.TestCase):
    def test_instruction_io(self):
        self.assertEqual(
            extract_example({"Instruction": "Q", "Input": "C", "Output": "A"}),
            ("Q", "C", "A"))
        self.assertEqual(
            extract_example({"Instruction": "Q", "Output": "A"}), ("Q", "", "A"))
        self.assertIsNone(extract_example({"Instruction": "Q", "Input": "", "Output": ""}))

    def test_sharegpt_last_assistant_turn(self):
        rec = {"conversations": [
            {"from": "system", "value": "S"},
            {"from": "human", "value": "H1"},
            {"from": "gpt", "value": "A1"},
            {"from": "human", "value": "H2"},
            {"from": "gpt", "value": "A2"},
        ]}
        self.assertEqual(extract_example(rec), ("H2", "### System:\nS\n### User:\nH1\n### Assistant:\nA1", "A2"))

    def test_sharegpt_without_assistant(self):
        self.assertIsNone(extract_example({"conversations": [
            {"from": "human", "value": "H"}]}))

class TestPack(unittest.TestCase):
    def test_round_trip_meta_and_bins(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); src = root / "in"; src.mkdir()
            with open(src / "d.jsonl", "w") as f:
                for i in range(3):
                    f.write(json.dumps({"Instruction": f"Q{i}", "Input": "",
                                        "Output": f"A{i}"}) + "\n")
                f.write(json.dumps({"Instruction": "Q0", "Input": "",
                                    "Output": "A0"}) + "\n")  # duplicate
            meta = pack_med(src, root / "med", Path("oxlm/data/code_bpe_v2_16k.json"))
            self.assertEqual(meta["docs"], 3)
            for suffix, field in (("-inst.bin", "inst"), ("-ctx.bin", "ctx"),
                                  ("-out.bin", "out")):
                data = (root / f"med{suffix}").read_bytes()
                total = sum(ex[{"inst": 0, "ctx": 1, "out": 2}[field]]
                            for ex in meta["examples"])
                self.assertEqual(len(data) // 2, total)
            self.assertEqual(meta["bos_id"] < meta["vocab_size"], True)
```

- [ ] **Step 2: Verify RED**

Run: `.venv/bin/python -m unittest tests.test_med_pack -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'pack_med'`.

- [ ] **Step 3: Implement `scripts/pack_med.py`**

Reuse `_iter_file_records` from `scripts/hf_to_corpus.py`. `extract_example` rules exactly as in `docs/MED_DESIGN.md` ("Data mapping"): Instruction/IO and ShareGPT (one example per assistant turn, context = system + earlier turns rendered with `### System:` / `### User:` / `### Assistant:` headers, instruction = latest human turn). Strip whitespace; return `None` if instruction or output is empty. Deduplicate by SHA-256 of `(inst, ctx, out)`. Tokenize each field with `load_tokenizer_file`; write uint16 (`H`) if `vocab_size < 65535` else uint32 (`I`). `meta["examples"]` is a list of `[len_inst, len_ctx, len_out]`, `meta["tokens"]` the total; include `bos_id`, `eos_id`, `pad_id`, `dtype`, `vocab_size`, `tokenizer`, `docs`, `source`.

CLI: `--in-dir`, `--out`, `--tokenizer`, `--source`, `--max-examples`.

- [ ] **Step 4: Verify GREEN**

Run: `.venv/bin/python -m unittest tests.test_med_pack -v`
Expected: PASS (5 tests).

- [ ] **Step 5: Commit**

```bash
git add scripts/pack_med.py tests/test_med_pack.py
git commit -m "med: add paired corpus packer"
```

---

### Task 5: Dataset and batch collation

**Files:**
- Modify: `oxlm/data.py`
- Test: `tests/test_med_data.py` (new)

**Interfaces:**
- Produces: `MEDPackedDataset(prefix: Path, block_size: int)`; `__getitem__(i) -> (inst, ctx, dec_in, target)` LongTensors.
- Produces: `get_med_batch(dataset, batch_size: int, device: str, generator=None) -> dict` with keys `inst`, `ctx`, `inst_mask`, `ctx_mask`, `dec_in`, `target`.

- [ ] **Step 1: Write the failing tests**

```python
import json, sys, tempfile, unittest
from pathlib import Path
import torch
sys.path.insert(0, "scripts")
from oxlm.data import MEDPackedDataset, get_med_batch

def tiny_pack(root, examples):
    # examples: list of (inst_ids, ctx_ids, out_ids)
    meta = {"source": "t", "dtype": "uint16", "vocab_size": 32,
            "bos_id": 1, "eos_id": 2, "pad_id": 0,
            "tokenizer": "t.json", "examples": [], "tokens": 0, "docs": len(examples)}
    blobs = {"inst": [], "ctx": [], "out": []}
    for inst, ctx, out in examples:
        meta["examples"].append([len(inst), len(ctx), len(out)])
        for k, ids in (("inst", inst), ("ctx", ctx), ("out", out)):
            blobs[k].extend(ids)
    for k, ids in blobs.items():
        import array
        a = array.array("H", ids)
        (root / f"m-{k}.bin").write_bytes(a.tobytes())
    (root / "m.meta.json").write_text(json.dumps(meta))
    return root / "m.meta.json"

class TestMEDData(unittest.TestCase):
    def test_dataset_shifts_and_appends_eos(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tiny_pack(root, [([3, 4], [5, 6], [7, 8])])
            ds = MEDPackedDataset(root / "m.meta.json", block_size=16)
            inst, ctx, dec_in, target = ds[0]
            self.assertEqual(inst.tolist(), [3, 4])
            self.assertEqual(ctx.tolist(), [5, 6])
            self.assertEqual(dec_in.tolist(), [1, 7])      # bos + out[:-1]
            self.assertEqual(target.tolist(), [7, 8, 2])   # out + eos

    def test_loader_empty_ctx(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tiny_pack(root, [([3], [], [7])])
            ds = MEDPackedDataset(root / "m.meta.json", block_size=16)
            inst, ctx, _, _ = ds[0]
            self.assertEqual(ctx.tolist(), [])
            b = get_med_batch(ds, batch_size=1, device="cpu")
            self.assertEqual(b["ctx"].shape[1], 1)
            self.assertFalse(b["ctx_mask"].any())

    def test_med_batch_targets_masked(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tiny_pack(root, [([3], [], [7]), ([4, 5], [6], [8, 9, 10])])
            ds = MEDPackedDataset(root / "m.meta.json", block_size=16)
            b = get_med_batch(ds, batch_size=2, device="cpu")
            self.assertTrue((b["target"][b["target"] == -100].numel() >= 1))
            self.assertTrue((b["inst_mask"].any(dim=1)).all())
```

- [ ] **Step 2: Verify RED**

Run: `.venv/bin/python -m unittest tests.test_med_data -v`
Expected: FAIL — `ImportError: cannot import name 'MEDPackedDataset'`.

- [ ] **Step 3: Implement**

`MEDPackedDataset` loads the three `.bin` files and meta, keeps cumulative offsets. `__getitem__`: clip inst to its first `block_size` ids, ctx to its last `block_size` ids, out to `block_size - 1` ids then append `eos_id` (total `<= block_size`); `dec_in = [bos_id] + out[:-1]`. Return LongTensors.

`get_med_batch`: sample `batch_size` indices (with `generator`), pad `inst`/`ctx`/`dec_in` to the batch max with `pad_id`, pad `target` with `-100`; masks are bool `True` = valid; guarantee `inst`/`ctx` width >= 1 (all-false mask when the whole batch is empty); move to `device` when not CPU.

- [ ] **Step 4: Verify GREEN**

Run: `.venv/bin/python -m unittest tests.test_med_data -v`
Expected: PASS (3 tests).

- [ ] **Step 5: Commit**

```bash
git add oxlm/data.py tests/test_med_data.py
git commit -m "med: add packed dataset and batch collation"
```

---

### Task 6: Training CLI wiring + smoke

**Files:**
- Modify: `oxlm/train.py`
- Test: `tests/test_med_train.py` (new; subprocess smoke)

**Interfaces:**
- Produces CLI flags: `--med`, `--med-data <prefix>`, `--med-encoder-layers N`
- Consumes: `GPT.forward_med`, `MEDPackedDataset`, `get_med_batch`

- [ ] **Step 1: Write the failing test**

```python
import subprocess, sys, tempfile, unittest
from pathlib import Path
import torch

class TestMEDTrain(unittest.TestCase):
    def test_one_step_med_smoke(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "in"; src.mkdir()
            (src / "d.jsonl").write_text(
                '{"Instruction": "Q1", "Input": "C1", "Output": "A1"}\n'
                '{"Instruction": "Q2", "Output": "A2"}\n', encoding="utf-8")
            subprocess.run([sys.executable, "scripts/pack_med.py",
                            "--in-dir", str(src), "--out", str(root / "med"),
                            "--tokenizer", "oxlm/data/code_bpe_v2_16k.json"],
                           check=True, capture_output=True)
            out = root / "med_smoke.pt"
            r = subprocess.run([sys.executable, "-m", "oxlm.train",
                "--med", "--med-data", str(root / "med.meta.json"),
                "--tokenizer", "bpe", "--tokenizer-path", "oxlm/data/code_bpe_v2_16k.json",
                "--steps", "1", "--batch-size", "2", "--block-size", "32",
                "--n-embd", "32", "--n-layer", "2", "--n-head", "2",
                "--med-encoder-layers", "1", "--norm-type", "rms",
                "--pos-type", "rope", "--mlp-type", "swiglu",
                "--out", str(out)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr[-2000:])
            self.assertTrue(out.exists())
            ckpt = torch.load(out, map_location="cpu", weights_only=False)
            self.assertTrue(ckpt["config"]["med_enabled"])

    def test_med_requires_med_data(self):
        r = subprocess.run([sys.executable, "-m", "oxlm.train", "--med",
                            "--steps", "1", "--data", "data/tinyshakespeare.txt"],
                           capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0)
```

- [ ] **Step 2: Verify RED**

Run: `.venv/bin/python -m unittest tests.test_med_train -v`
Expected: FAIL — `--med` is an unrecognized argument.

- [ ] **Step 3: Implement**

- Parser: add `--med` (`action="store_true"`), `--med-data`, `--med-encoder-layers` (`type=int`, default `None`).
- Validation in `main`: `--med` requires `--med-data`; `--med-data` requires `--med`; mutually exclusive with `--data-bin` and `--data`.
- When `--med`: `tok = load_tokenizer_file(args.tokenizer_path)`; `dataset = MEDPackedDataset(Path(args.med_data), block_size)`; check `tok.vocab_size == dataset.meta["vocab_size"]`; split indices into train/val (last 10% val, at least 1 example); print counts.
- Config: pass `med_enabled=args.med`, `med_encoder_layers=args.med_encoder_layers or 2`.
- Training step: if `cfg.med_enabled`, `b = get_med_batch(train_ds, batch_size, device)` and `_, loss = model.forward_med(b["inst"], b["ctx"], b["dec_in"], b["target"], b["inst_mask"], b["ctx_mask"])`; else the existing `get_batch` path.
- Add `estimate_med_loss(model, ds, block_size, batch_size, eval_iters, device, generator)` mirroring `estimate_loss` but calling `get_med_batch` + `forward_med`; use it in the eval branch.
- Post-training sample: when MED, take `ds[0]`, call `model.generate_med(inst.unsqueeze(0), ctx.unsqueeze(0), max_new_tokens=100, bos_id=tok.special_to_id["<|bos|>"], eos_id=tok.special_to_id["<|eos|>"])`, decode; wrap in `try/except` so a sample failure does not fail the run.
- Skip `update_jepa_target()` when MED (no-op anyway).

- [ ] **Step 4: Verify GREEN**

Run: `.venv/bin/python -m unittest tests.test_med_train -v`
Expected: PASS (2 tests), ~20–40 s.

- [ ] **Step 5: Run the baseline smoke unchanged**

Run: `.venv/bin/python -m oxlm.train --steps 1 --batch-size 2 --block-size 32 --n-embd 32 --n-layer 2 --n-head 2 --data data/tinyshakespeare.txt --out /tmp/base_smoke.pt`
Expected: exit 0, architecture line unchanged by MED.

- [ ] **Step 6: Commit**

```bash
git add oxlm/train.py tests/test_med_train.py
git commit -m "med: wire training CLI"
```

---

### Task 7: MED generation

**Files:**
- Modify: `oxlm/model.py` (`generate_med`)
- Test: `tests/test_med.py`

**Interfaces:**
- Produces: `GPT.generate_med(idx_inst, idx_ctx, max_new_tokens, bos_id, eos_id=None, temperature=1.0, top_k=None, top_p=None, generator=None) -> LongTensor[B, T_new]`

- [ ] **Step 1: Write the failing tests**

```python
class TestMEDGenerate(unittest.TestCase):
    def test_generate_med_stops_at_eos(self):
        m = med_model()
        # Force EOS (id 63) to dominate the logits at every step.
        with torch.no_grad():
            m.lm_head.weight.zero_()
            m.lm_head.weight[m.cfg.vocab_size - 1].fill_(1.0)
        inst = torch.randint(0, 64, (1, 4))
        ctx = torch.randint(0, 64, (1, 3))
        out = m.generate_med(inst, ctx, max_new_tokens=10, bos_id=1,
                             eos_id=63, temperature=0.01)
        self.assertEqual(out.shape, (1, 1))
        self.assertEqual(out[0, 0].item(), 63)

    def test_generate_med_caps_at_block_size(self):
        m = med_model(block_size=8)
        inst = torch.randint(0, 64, (1, 3))
        ctx = torch.randint(0, 64, (1, 2))
        out = m.generate_med(inst, ctx, max_new_tokens=20, bos_id=1,
                             temperature=0.01)
        self.assertLessEqual(out.shape[1], 8)
```

- [ ] **Step 2: Verify RED**

Run: `.venv/bin/python -m unittest tests.test_med -v`
Expected: FAIL — `AttributeError: 'GPT' object has no attribute 'generate_med'`.

- [ ] **Step 3: Implement**

Encode memory once (`encode_med`), start `decoder_seq = [[bos_id]]`, loop up to `block_size - 1` tokens: `logits = _decode_med(decoder_seq, memory, mask)[:, -1]`; sample via `_sample_next`; stop when every row is EOS or the cap is reached. Return only the generated tokens (not the prompt).

- [ ] **Step 4: Verify GREEN**

Run: `.venv/bin/python -m unittest tests.test_med -v`
Expected: PASS (13 tests).

- [ ] **Step 5: Commit**

```bash
git add oxlm/model.py tests/test_med.py
git commit -m "med: add generate_med"
```

---

### Task 8: HF export rejection, README, full verification

**Files:**
- Modify: `scripts/export_hf.py` (pure helper + call)
- Modify: `README.md` (MED flags + limits)
- Test: `tests/test_med_export.py` (new)

- [ ] **Step 1: Write the failing test**

```python
import sys, unittest
sys.path.insert(0, "scripts")
from export_hf import reject_unsupported_config

class TestMEDExport(unittest.TestCase):
    def test_rejects_med(self):
        with self.assertRaises(SystemExit) as cm:
            reject_unsupported_config({"med_enabled": True})
        self.assertIn("MED", str(cm.exception))
```

- [ ] **Step 2: Verify RED**

Run: `.venv/bin/python -m unittest tests.test_med_export -v`
Expected: FAIL — `ImportError`.

- [ ] **Step 3: Implement**

Add `reject_unsupported_config(cfg: dict) -> None` to `scripts/export_hf.py`; call it where the existing CLA/MoE/MTP rejections happen. Message: `"HF export does not support MED checkpoints (v1)"`. Add a README subsection: MED flags, supported combinations, default-off, no HF export, no JEPA/SIGReg/CLA/MTLA, full-recompute generation.

- [ ] **Step 4: Verify GREEN**

Run: `.venv/bin/python -m unittest tests.test_med_export -v`
Then: `.venv/bin/python -m unittest discover -s tests`
Expected: all green (the existing suite plus the new MED tests).

- [ ] **Step 5: Commit**

```bash
git add scripts/export_hf.py README.md tests/test_med_export.py
git commit -m "med: reject HF export and document v1"
```

---

## Self-review

- **Spec coverage:** config (Task 1), encoders (Task 2), cross-attention/forward (Task 3), data mapping/pack (Task 4), loader/batches (Task 5), training (Task 6), generation (Task 7), export/docs (Task 8). Cached decode is explicitly a non-goal.
- **Type consistency:** `MEDEncoder.forward(idx, attention_mask)`, `Block.forward(..., memory, memory_mask)`, `forward_med(idx_inst, idx_ctx, decoder_idx, targets, inst_mask, ctx_mask)`, `get_med_batch(...) -> dict`, `MEDPackedDataset(meta_path, block_size)` are used consistently across tasks.
- **Review Focus:** every listed failure mode has a named test in its owning task (empty ctx, padding, causality, `-100` masking, default-off parity).
- **Proportion:** tests are shown; implementation bodies are signatures plus the few decisions (mask shape, concat order, EOS clipping) the tests do not determine.
