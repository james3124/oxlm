#!/usr/bin/env python3
"""Play with our BPE tokenizer interactively / from the command line.

  python3 scripts/tokenize_demo.py "Hello world, tokenization is fun!"
  python3 scripts/tokenize_demo.py --file tokenizer/bpe.json   # interactive REPL

Pure stdlib.
"""
import argparse
import sys

sys.path.insert(0, ".")
from nexai.tokenizers import load_tokenizer_file


def show(tok, s):
    ids = tok.encode(s)
    pieces = [tok.token_preview(i) for i in ids]
    print(f"  text   : {s!r}")
    print(f"  ids    : {ids}")
    print(f"  tokens : {pieces}")
    print(f"  decode : {tok.decode(ids)!r}  ({len(s)} chars -> {len(ids)} tokens)")
    print()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("text", nargs="?", default=None)
    p.add_argument("--file", default="tokenizer/bpe.json")
    args = p.parse_args()
    tok = load_tokenizer_file(args.file)
    print(f"loaded {args.file}: vocab={tok.vocab_size} merges={len(tok.merges)}"
          + (f" removed={len(tok.removed_tokens)} superwords={len(tok.superword_ids())}"
             if hasattr(tok, "removed_tokens") else "") + "\n")
    if args.text is not None:
        show(tok, args.text)
        return
    print("Interactive: type text, Enter to tokenize, Ctrl-C/D to quit.\n")
    try:
        while True:
            show(tok, input(">>> "))
    except (EOFError, KeyboardInterrupt):
        print("\nbye")


if __name__ == "__main__":
    main()
