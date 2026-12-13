#!/usr/bin/env python3
"""Audit a trained BPE tokenizer on a corpus (TOKENIZER_DESIGN.md lever 7).

Reports: bytes/token + fertility, token-usage histogram (never-emitted and
rare = glitch-token candidates), unreachable tokens (decode -> re-encode
does not return the same id), and digit-segmentation consistency.

  python3 scripts/audit_tokenizer.py --file tokenizer/shakespeare_bpe.json \
      --input data/tinyshakespeare.txt [--rare-threshold 10]
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, ".")
from nexai.tokenizers import load_tokenizer_file


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--file", default="tokenizer/shakespeare_bpe.json")
    p.add_argument("--input", default="data/tinyshakespeare.txt")
    p.add_argument("--rare-threshold", type=int, default=10)
    args = p.parse_args()

    tok = load_tokenizer_file(args.file)
    text = Path(args.input).read_text(encoding="utf-8")
    ids = tok.encode(text)
    counts = Counter(ids)
    n_bytes = len(text.encode("utf-8"))

    print(f"tokenizer : {args.file}")
    print(f"pattern   : {tok.pattern}")
    print(f"vocab     : {tok.vocab_size} nominal / "
          f"{getattr(tok, 'effective_vocab_size', tok.vocab_size)} effective "
          f"(256 bytes + {len(tok.merges)} merges + {len(tok.special_tokens)} specials)")
    if getattr(tok, "removed_tokens", None):
        print(f"v3 picky  : {len(tok.removed_tokens)} tokens removed during training; "
              f"superwords={len(tok.superword_ids())} active tokens cross whitespace")
    print(f"corpus    : {args.input}  {n_bytes:,} bytes / {len(text):,} chars")
    print(f"encoded   : {len(ids):,} tokens = {n_bytes/len(ids):.2f} bytes/token, "
          f"{len(text)/len(ids):.2f} chars/token")

    base_ids = set(range(256 + len(tok.merges)))
    removed = getattr(tok, "removed_tokens", set()) or set()
    active_ids = base_ids - removed  # v3 picky-removed ids are holes by design
    emitted = {i for i in counts if i in base_ids}
    never = sorted(active_ids - emitted)
    rare = sorted((i for i in emitted if counts[i] < args.rare_threshold),
                  key=lambda i: counts[i])
    never_merged = [i for i in never if i >= 256]
    never_bytes = [i for i in never if i < 256]
    print(f"\nusage     : {len(emitted)}/{len(base_ids)} base tokens emitted "
          f"({len(removed)} picky-removed holes excluded)")
    print(f"  never emitted        : {len(never_merged)} merged "
          f"({len(never_bytes)} unused byte values)"
          + (f"  e.g. {[tok.token_preview(i) for i in never_merged[:10]]}" if never_merged else ""))
    print(f"  rare (<{args.rare_threshold})       : {len(rare)}"
          + (f"  e.g. {[(tok.token_preview(i), counts[i]) for i in rare[:10]]}" if rare else ""))
    print(f"  most frequent        : {[(tok.token_preview(i), c) for i, c in counts.most_common(8)]}")

    # Unreachable-token audit: a merged token whose own string doesn't
    # re-encode to it can never be produced by the encoder (config/regex
    # mismatch symptom). Single bytes >= 0x80 are excluded: alone they are
    # partial UTF-8 (byte fallback by design), so they can't round-trip solo.
    # Context matters for superword (v3) tokenizers: a token starting with
    # '\n' sits at a line start *inside* a paragraph in real text, but
    # standalone at text start that '\n' is a paragraph boundary, so the
    # piece splits into two units. Such tokens are reachable in context —
    # retry with a one-char in-paragraph prefix before declaring unreachable.
    def reachable(tid, piece):
        return tok.encode(piece) == [tid] or tid in tok.encode("a" + piece)

    unreachable = []
    for tid in sorted(i for i in active_ids if i >= 256):
        piece = tok.token_preview(tid)
        if not reachable(tid, piece):
            unreachable.append(tid)
    print(f"\nunreachable: {len(unreachable)} merged tokens"
          + (f"  e.g. {[tok.token_preview(i) for i in unreachable[:10]]}" if unreachable else ""))

    # Digit segmentation must be structural, not frequency-driven.
    print("\ndigit segmentation (fixed <=3 groups expected):")
    for s in ["2026", "2031", "1234567", "in 2026 it cost 100000"]:
        e = tok.encode(s)
        print(f"  {s!r:28} -> {[tok.token_preview(i) for i in e]}")

    # Specials must be data by default, control only when explicitly allowed.
    s = "literal <|endoftext|> here"
    assert tok.decode(tok.encode(s)) == s
    assert tok.special_to_id["<|endoftext|>"] not in tok.encode(s)
    assert tok.special_to_id["<|endoftext|>"] in tok.encode(s, allowed_special=True)
    print("\nspecial-token safety   : OK (literal by default, control on request)")


if __name__ == "__main__":
    main()
