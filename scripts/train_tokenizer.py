#!/usr/bin/env python3
"""Train our BPE tokenizer (Phase 2, v2) or v3 (PickyBPE + SuperBPE).

  # v2, small corpus bundled in repo:
  python3 scripts/train_tokenizer.py --input data/sample.txt --vocab-size 800

  # v2, real corpus (download first: scripts/download_tinyshakespeare.py):
  python3 scripts/train_tokenizer.py --input data/tinyshakespeare.txt \
      --vocab-size 4000 --out tokenizer/shakespeare_bpe.json

  # v3: picky pruning (IoS>=0.9) + superwords after 70% of merges.
  # --vocab-size is the EFFECTIVE vocab (active tokens + specials):
  python3 scripts/train_tokenizer.py --version 3 \
      --input data/tinyshakespeare.txt --vocab-size 4000 \
      --out tokenizer/shakespeare_bpe_v3.json

  # v3 variants: --picky-threshold 0.95 | --no-picky | --no-superwords
  #              --stage1-fraction 0.5

Saves the tokenizer JSON and prints a compression report + round-trip check.
Pure stdlib — no pip install needed for this step.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, ".")
from nexai.tokenizer_bpe import BPETokenizer
from nexai.tokenizer_v3 import BPETokenizerV3
from nexai.tokenizers import load_tokenizer_file


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", default="data/sample.txt")
    p.add_argument("--vocab-size", type=int, default=800)
    p.add_argument("--out", default="tokenizer/bpe.json")
    p.add_argument("--min-frequency", type=int, default=2)
    p.add_argument("--version", type=int, choices=[2, 3], default=2)
    p.add_argument("--picky-threshold", type=float, default=0.9)
    p.add_argument("--no-picky", action="store_true", help="v3: disable PickyBPE pruning")
    p.add_argument("--no-superwords", action="store_true", help="v3: disable SuperBPE stage 2")
    p.add_argument("--stage1-fraction", type=float, default=0.7,
                   help="v3: fraction of merge budget learned within pre-tokens")
    args = p.parse_args()

    text = Path(args.input).read_text(encoding="utf-8")
    print(f"input : {args.input}  ({len(text):,} chars, {len(text.encode('utf-8')):,} bytes)")
    print(f"target: version=v{args.version} vocab_size={args.vocab_size}\n")
    t0 = time.time()
    if args.version == 3:
        tok = BPETokenizerV3.train(
            text, vocab_size=args.vocab_size, min_frequency=args.min_frequency,
            picky_threshold=None if args.no_picky else args.picky_threshold,
            superwords=not args.no_superwords, stage1_fraction=args.stage1_fraction)
    else:
        tok = BPETokenizer.train(text, vocab_size=args.vocab_size,
                                 min_frequency=args.min_frequency)
    elapsed = time.time() - t0

    ids = tok.encode(text)
    print(f"\ntraining took {elapsed:.1f}s")
    eff = getattr(tok, "effective_vocab_size", tok.vocab_size)
    print(f"vocab : {tok.vocab_size} nominal / {eff} effective tokens "
          f"(256 bytes + {len(tok.merges)} merges + {len(tok.special_tokens)} special)")
    if args.version == 3:
        print(f"v3    : picky removals={len(tok.removed_tokens)} "
              f"stage1 merges={tok.stage1_merge_count} "
              f"superwords(active crossing whitespace)={len(tok.superword_ids())}")
        print(f"        examples: {[tok.token_preview(i) for i in tok.superword_ids()[:8]]}")
    print(f"encode: {len(text):,} chars -> {len(ids):,} tokens "
          f"= {len(text)/max(len(ids),1):.2f} chars/token "
          f"({len(text.encode('utf-8'))/max(len(ids),1):.2f} bytes/token)")

    # Round-trip must be lossless.
    sample = "Hello world! Café — naïve résumé 12345 <|endoftext|> done.\nNew line here."
    assert tok.decode(tok.encode(sample)) == sample, "ROUND-TRIP FAILED"
    print(f"round-trip: OK  e.g. {sample[:40]!r}... -> {tok.encode(sample)[:12]}...")

    print(f"\nfirst merged tokens (id 256+): {[t for _, t in tok.vocab_preview(256, 15)]}")
    print(f"named specials: "
          f"{[tok.token_preview(tok.special_to_id[s]) for s in tok.special_tokens[:6]]} ... "
          f"({len(tok.special_tokens)} reserved total)")
    print(f"examples:")
    for s in ["Hello world", " the quick brown fox", "tokenization", "12345"]:
        e = tok.encode(s)
        print(f"  {s!r:30} -> {e}  {[tok.token_preview(i) for i in e]}")

    out = tok.save(args.out)
    print(f"\nsaved -> {out}")
    # Verify the saved file loads identically (factory auto-detects v2/v3).
    tok2 = load_tokenizer_file(out)
    assert tok2.encode(sample) == tok.encode(sample)
    print("reload check: OK")


if __name__ == "__main__":
    main()
