# Data Review — `data/tinyshakespeare.txt`

Reviewed 2026-12-13. File: canonical tiny-Shakespeare (`karpathy/char-rnn` `input.txt`, downloaded via `scripts/download_tinyshakespeare.py`).

**SHA256:** `86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed` · 1,115,394 bytes · 40,000 lines · 202,651 words

## What it is

- Concatenated Shakespeare play text, dialogue only: no title page, no Gutenberg boilerplate, no act/scene headers, no play-boundary separators. Starts mid-*Coriolanus* ("First Citizen:") and ends mid-*Tempest*.
- Formatting is pre-wrapped source lines: avg 26.9 chars, **max 63 chars** — line breaks are typesetting artifacts as much as verse structure.
- Speaker labels (`ROMEO:`, `GLOUCESTER:` …) appear as their own lines: ~7,805 speaker-like lines.

## Character/word stats

| Metric | Value |
|---|---|
| Unique chars | **65** — space, `! $ & ' , - . 3 : ; ?`, A–Z, a–z, `\n` |
| Digits present | **only `3`** (27 occurrences). No `0,1,2,4–9`, no `()[]{}<>_=/\|@"` at all |
| Non-ASCII / tabs / CR | 0 / 0 / 0 — pure clean ASCII, LF endings |
| Char entropy | 4.78 bits/char |
| Vocabulary (lowercased) | 23,641 unique words; 13,529 hapax (57%) |
| Top words | the 6,279 · and 5,479 · to 4,723 · i 4,403 · of 3,721 |
| Blank lines | 7,223 (18.1%) — speech/paragraph separators |
| Duplicate lines | 14,278 instances (35.7%), dominated by blanks (7,223) and repeated speaker labels (`GLOUCESTER:` ×229) — structural repetition, not bulk content duplication |
| Trailing-whitespace lines | 2 (negligible) |

## Quality verdict

**Excellent pipeline testbed, poor proxy for the real mission.**

Strengths: perfectly clean encoding, zero junk/boilerplate, ideal size (1.1MB) for fast tokenizer + smoke-training iterations, rich enough structure (dialogue turns, verse) to verify a model actually learned formatting.

Limitations for general/code use:
1. **Symbol blindness:** the corpus cannot teach digits (only `3` exists), brackets, operators, quotes, underscores, or any code syntax. Our byte-level BPE still *encodes* those bytes (base-256 fallback), but merges/embeddings for them are essentially untrained — audit confirmed digits encode as single bytes.
2. **Archaic distribution:** thou/thy/hath/-eth forms, inverted syntax — perplexity/loss here says nothing about modern English or code quality.
3. **Wrapped lines (≤63 chars)** teach the model hard line-break habits at typesetting positions, not natural code/text line structure.
4. **No play boundaries:** concatenated plays with no separator; our trainer's last-10%-chars validation split therefore val-on-*different-plays* (good generalization test, but loss isn't comparable to a random split, and tail plays have mostly unseen speaker names).
5. **Speaker-label repetition** inflates counts of a few hundred label tokens (handled fine by BPE/picky, just note it).

## Recommendation

- Keep exactly as-is for Phase 1/2 pipeline tests and tokenizer A/B comparisons (v2 vs v3 numbers in TOKENIZER_DESIGN.md are on this file).
- Do **not** train the production tokenizer or any code model on it.
- Phase 3 code corpus should instead be: license-filtered code files (keep natural line lengths, full ASCII/punctuation range), file-level dedup, per-language stats reported like the table above (charset coverage, digit/operator frequency, line-length distribution, duplicate fraction) before any tokenizer training.
