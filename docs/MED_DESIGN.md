# MED v1 — Multi-Encoder-Decoder for OxLM

**Status:** proposed (not implemented)
**Paper:** [arXiv:2006.10414](https://arxiv.org/abs/2006.10414) —
`docs/papers/2006.10414-multi-encoder-decoder.pdf` (MED Transformer: two
language-specific encoders + a decoder whose layers attend to both encoders).
**Plan:** `docs/superpowers/plans/2026-12-15-med-multi-encoder.md`

## Motivation

OxLM is a decoder-only LM. The cyber-security corpus already has a natural
two-stream shape:

```
Instruction: explain how SSRF works
Input:       web app with internal API access
Output:      ...
```

MED lets the instruction and the optional context be encoded separately
(bidirectional), then conditions the existing decoder on both through
cross-attention. Unlike ME-MD, it keeps **one decoder**, so generation stays a
single path and can be KV-cached later.

## V1 scope (locked)

- Two encoders with **separate parameters** (`inst`, `ctx`), shared tokenizer.
- Decoder = the existing `Block` stack plus one **cross-attention** sub-layer
  per block. Memory = `concat(enc_inst, enc_ctx)` with a learned segment
  embedding (0 = instruction, 1 = context).
- Supported: `attn_type` in `{mha, gqa}`, `pos_type="rope"`, dense MLP
  (`gelu` / `swiglu` / `situ`), `dropout` as configured.
- Rejected in v1 (assert at config time): `mla`, `ssa`, `dsa`, `hybrid`,
  `attn_residuals`, `ngram_vocab_size>0`, `moe_experts>0`, `mtp_depth>0`,
  `cla_factor>1`, `mtla_stride>1`, `jepa_weight>0`, `sigreg_kv_weight>0`.
  JEPA/SIGReg/CLA/MTLA remain baseline features; MED is a separate ablation.
- **Default off.** With `med_enabled=False` the model's parameters, logits,
  and checkpoint keys are unchanged.
- HF export rejects MED (custom architecture; no exporter contract yet).
- Generation v1 = full decoder recompute per token (max 200-ish tokens).
  Cached cross-attention is a follow-up.

## Architecture

```
idx_inst (B,Ti) ── MEDEncoder(inst, 2 layers, bidirectional) ─┐
                                                             ├─ concat + segment emb ─ memory (B,Ti+Tc,C)
idx_ctx  (B,Tc) ── MEDEncoder(ctx,  2 layers, bidirectional) ─┘         │
                                                                       │ cross-attn (per decoder block)
decoder_idx (B,Td) ── tok_emb ── Block×n (self-attn + cross-attn + MLP) ─┘
                                                                       │
                                                                  ln_f + lm_head
```

- Encoder self-attention is **bidirectional**; padding uses a boolean mask
  (`True` = valid) added as `-inf` to attention scores.
- RoPE positions restart at 0 for each stream. Encoder length is capped at
  `block_size`; decoder length is capped at `block_size`.
- Cross-attention queries come from the decoder, keys/values from `memory`;
  `memory_mask` prevents attending to padding.
- Segment embedding is added **after** each encoder's final norm, before the
  concat.
- Empty `ctx` is allowed: the loader pads it to width 1 with `pad_id` and an
  all-false mask, so a record with no `Input` still batches.
- Decoder input for teacher forcing: `[bos] + out[:-1]`; target is `out`
  (with EOS appended, clipped to `block_size`). Targets are padded with `-100`
  and `cross_entropy` keeps its default `ignore_index=-100`.

## Data mapping (`scripts/pack_med.py`)

Reads the same HF `.json`/`.jsonl` files as `scripts/hf_to_corpus.py`.

- **Instruction/IO record** `{Instruction, Input, Output}`:
  - `inst` = `Instruction`
  - `ctx` = `Input` (may be empty)
  - `out` = `Output`
- **ShareGPT record** `{conversations:[{from,value}]}`:
  - one example per `gpt`/`assistant` turn;
  - `inst` = the most recent `human`/`user` turn before it;
  - `ctx` = `system` turn (if any) + all earlier turns, rendered with the
    same role headers as `hf_to_corpus.py`;
  - `out` = that assistant turn.
- Records whose `out` is empty are skipped. Duplicate `(inst, ctx, out)`
  triples are dropped by SHA-256.
- Fields are tokenized with the bundled BPE; **no** special tokens inside
  fields. The loader adds BOS/EOS.
- Files: `<prefix>-inst.bin`, `<prefix>-ctx.bin`, `<prefix>-out.bin`
  (uint16/uint32, concatenated) and `<prefix>.meta.json`:

```json
{
  "source": "cyber_med", "dtype": "uint16", "vocab_size": 16384,
  "bos_id": 1, "eos_id": 2, "pad_id": 0,
  "tokenizer": "code_bpe_v2_16k.json",
  "examples": [[12, 0, 240], [9, 40, 180]],
  "tokens": 1234567, "docs": 2
}
```

`examples[i] = [len_inst, len_ctx, len_out]`; offsets are cumulative.

## Config surface

```python
med_enabled: bool = False
med_encoder_layers: int = 2          # per encoder (two encoders)
```

CLI: `--med`, `--med-data <prefix>`, `--med-encoder-layers N`.
`--med` without `--med-data` is an error. `--med` with JEPA/SIGReg/MLA/CLA/
MTLA/MoE/MTP flags is an error (assert in `GPTConfig.__post_init__`).

## Inference API (v1, no cache)

```python
GPT.encode_med(idx_inst, idx_ctx, inst_mask=None, ctx_mask=None) -> (memory, memory_mask)
GPT.forward_med(idx_inst, idx_ctx, decoder_idx, targets=None,
                inst_mask=None, ctx_mask=None) -> (logits, loss)
GPT.generate_med(idx_inst, idx_ctx, max_new_tokens, bos_id, eos_id=None,
                 temperature=1.0, top_k=None, top_p=None, generator=None) -> LongTensor
```

`generate_med` encodes once, then recomputes the decoder for the growing
sequence each step (O(T²), acceptable for the ablation). It stops at `eos_id`
or `max_new_tokens`, and never exceeds `block_size` total decoder positions.

## Acceptance criteria

1. `med_enabled=False` → baseline test suite green; state-dict keys and
   logits identical to today.
2. MED tests: encoder shape/bidirectionality/padding; cross-attn gradient
   flow; decoder causality; empty-ctx batch; loader round-trip; 2-step train
   smoke; generation stops at EOS.
3. Full Python suite green (`206 + new` tests).
4. HF export test asserts a clear rejection for MED checkpoints.
5. No new dependencies.

## Non-goals (v1)

- Cached cross-attention decode (follow-up: static cross K/V + growing self
  K/V).
- Per-token routing / more than two encoders.
- JEPA or SIGReg on MED encoders.
- HF export of MED.
- Multimodal encoders.
