"""Byte-level BPE tokenizer, written from scratch (Phase 2 of PLAN.md).

Why byte-level?
  The initial vocabulary is the 256 possible bytes of UTF-8. Every string
  in every language can be encoded losslessly — there is no <unk> problem,
  no out-of-vocab failure, and unseen characters simply fall back to bytes.

v2 design (see TOKENIZER_DESIGN.md for the research):
  - Llama-3-style pre-tokenizer: digits in fixed groups of <=3 (so 2026 and
    2031 segment identically), case-insensitive contractions.
  - 256 reserved special tokens (11 named + reserved fillers), IDs pinned
    after the byte+merge ranks, exact vocab size always honoured.
  - encode() treats special-token *strings* as ordinary data by default
    (allowed_special=False) — framing code inserts control IDs explicitly
    (Mistral Tekken / tiktoken security model). Pass allowed_special=True
    or a list to opt in.

How training works (classic BPE, e.g. Sennrich et al. / GPT-2 style):
  1. Pre-tokenize with a regex (keeps words / numbers / punctuation apart,
     so merges never cross those boundaries).
  2. Count pre-token frequencies; each distinct pre-token starts as bytes.
  3. Repeatedly: find the most frequent adjacent pair, merge it into a new
     token, record the merge. Stop at the target vocab size.

Encoding applies the learned merges in the order they were learned
(lowest rank first). Decoding maps ids back to bytes and UTF-8-decodes.

IDs layout (deterministic, saved/loaded exactly):
  0..255            byte tokens (id == byte value)
  256..256+len(merges)-1   merged tokens, in merge order
  rest              special tokens (<|endoftext|>, ...)
"""
from __future__ import annotations

import heapq
import json
import re
from collections import Counter
from pathlib import Path

# Llama-3-style pre-tokenizer (stdlib `re` rendering of the \p{L}/\p{N}
# pattern used by Llama 3 / cl100k): case-insensitive contractions; words
# (Unicode letters/underscore, optional leading space); digits in fixed
# groups of 1-3 with NO leading space glued on; punctuation runs absorbing
# trailing newlines; newline/whitespace runs. Property (tested): the
# alternation covers every character, so "".join(findall(t)) == t always.
PATTERN = r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)| ?[^\W\d]+|\d{1,3}| ?[^\s\w]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"""
_PRE_TOKENIZER = re.compile(PATTERN)

NAMED_SPECIALS = [
    "<|bos|>", "<|eos|>", "<|pad|>", "<|eot|>",
    "<|system|>", "<|user|>", "<|assistant|>",
    "<|tool_call|>", "<|tool_result|>", "<|thinking|>",
    "<|endoftext|>",
]
NUM_RESERVED_SPECIALS = 256


def build_default_specials(total: int = NUM_RESERVED_SPECIALS) -> list[str]:
    """Named specials first, then reserved fillers to `total` (Llama-3 style)."""
    if total < len(NAMED_SPECIALS):
        raise ValueError(f"total={total} cannot fit {len(NAMED_SPECIALS)} named specials")
    return NAMED_SPECIALS + [
        f"<|reserved_special_token_{i}|>"
        for i in range(total - len(NAMED_SPECIALS))
    ]


DEFAULT_SPECIALS = build_default_specials()


def pretokenize(text: str) -> list[str]:
    return _PRE_TOKENIZER.findall(text)


def _merge_ids(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """Merge every non-overlapping occurrence of pair in ids, left to right."""
    out, i = [], 0
    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class BPETokenizer:
    def __init__(self, merges: list[tuple[int, int]] | None = None,
                 special_tokens: list[str] | None = None,
                 pattern: str = PATTERN):
        self.merges: list[tuple[int, int]] = list(merges or [])
        self.special_tokens: list[str] = list(
            DEFAULT_SPECIALS if special_tokens is None else special_tokens
        )
        # The regex is part of the artifact: a loaded tokenizer must encode
        # with the pattern it was trained under, not today's global default.
        self.pattern = pattern
        self._rebuild()

    # -- derived tables -----------------------------------------------------
    def _rebuild(self):
        self._pre = re.compile(self.pattern)
        self.merge_ranks = {pair: rank for rank, pair in enumerate(self.merges)}
        # id -> raw bytes, for decoding
        self.token_bytes: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        for rank, (a, b) in enumerate(self.merges):
            self.token_bytes[256 + rank] = self.token_bytes[a] + self.token_bytes[b]
        self.special_to_id = {
            tok: 256 + len(self.merges) + i for i, tok in enumerate(self.special_tokens)
        }
        self.id_to_special = {v: k for k, v in self.special_to_id.items()}
        for tid, tok in self.id_to_special.items():
            self.token_bytes[tid] = tok.encode("utf-8")
        self.vocab_size = 256 + len(self.merges) + len(self.special_tokens)

    # -- training -----------------------------------------------------------
    @classmethod
    def train(cls, text: str, vocab_size: int = 1000,
              special_tokens: list[str] | None = None,
              min_frequency: int = 2, verbose: bool = True) -> "BPETokenizer":
        """Learn merges from text until vocab_size or no frequent pair remains."""
        specials = list(DEFAULT_SPECIALS if special_tokens is None else special_tokens)
        max_merges = max(vocab_size - 256 - len(specials), 0)

        # Stage 1: pre-tokenize (strip specials out first so they never merge)
        for s in specials:
            if s in text:
                text = text.replace(s, " ")
        freq = Counter(pretokenize(text))
        chunks: dict[str, list[int]] = {c: list(c.encode("utf-8")) for c in freq}

        # Inverted index + lazy max-heap for speed: pair -> chunks containing
        # it, pair counts, and a heap of (-count, pair) refreshed whenever a
        # pair's count changes (increments AND decrements — a decrement-only
        # stale entry would otherwise silently lose that pair forever, the
        # classic lazy-deletion pitfall). Selection pops until an entry
        # matches the live count; heap order (-count, pair) preserves the old
        # deterministic tie-break exactly.
        # MEMORY-SAFE on small devices (this trainer OOM-killed a 3.7GB
        # machine on an 11MB code sample): pushes are batched — add_pairs
        # only records touched pairs in a set, flushed to the heap once per
        # merge step with final counts — and the heap is rebuilt from live
        # counts whenever stale entries outgrow 4x the live pair table.
        pair_counts: Counter[tuple[int, int]] = Counter()
        pair_to_chunks: dict[tuple[int, int], set[str]] = {}
        heap: list[tuple[int, tuple[int, int]]] = []
        use_heap = [False]  # enabled after the initial bulk build (heapify)
        touched: set[tuple[int, int]] = set()

        def add_pairs(chunk: str, ids: list[int], sign: int):
            w = freq[chunk] * sign
            for pair in zip(ids, ids[1:]):
                pair_counts[pair] += w
                if sign > 0:
                    pair_to_chunks.setdefault(pair, set()).add(chunk)
                elif pair_counts[pair] <= 0:
                    del pair_counts[pair]
                if use_heap[0]:
                    touched.add(pair)

        for chunk, ids in chunks.items():
            add_pairs(chunk, ids, sign=+1)
        heap = [(-c, p) for p, c in pair_counts.items()]
        heapq.heapify(heap)
        use_heap[0] = True

        merges: list[tuple[int, int]] = []
        for step in range(max_merges):
            if len(heap) > max(4096, 4 * len(pair_counts)):
                heap = [(-c, p) for p, c in pair_counts.items()]
                heapq.heapify(heap)
            best_pair = best_count = None
            while heap:
                negc, pair = heapq.heappop(heap)
                cur = pair_counts.get(pair, 0)
                if cur > 0 and -negc == cur:  # valid = matches live count
                    best_pair, best_count = pair, cur
                    break
            if best_pair is None or best_count < min_frequency:
                break
            new_id = 256 + step
            merges.append(best_pair)
            for chunk in list(pair_to_chunks.get(best_pair, ())):
                old = chunks[chunk]
                if best_pair not in list(zip(old, old[1:])):
                    continue
                add_pairs(chunk, old, sign=-1)
                chunks[chunk] = _merge_ids(old, best_pair, new_id)
                add_pairs(chunk, chunks[chunk], sign=+1)
            pair_to_chunks.pop(best_pair, None)
            for pair in touched:  # one heap push per touched pair, final count
                cur = pair_counts.get(pair, 0)
                if cur > 0:
                    heapq.heappush(heap, (-cur, pair))
            touched.clear()
            if verbose and (step < 5 or (step + 1) % 200 == 0):
                a, b = best_pair
                print(f"  merge {step+1:5d}: count={best_count:7d}  "
                      f"{bytes([a]) if a < 256 else a!r} + {bytes([b]) if b < 256 else b!r}")
        if verbose:
            print(f"  learned {len(merges)} merges -> vocab "
                  f"{256 + len(merges) + len(specials)} (256 bytes + {len(merges)} merges "
                  f"+ {len(specials)} special)")
        return cls(merges=merges, special_tokens=specials)

    # -- encode -------------------------------------------------------------
    def _encode_chunk(self, chunk: str) -> list[int]:
        ids = list(chunk.encode("utf-8"))
        while len(ids) >= 2:
            pairs = zip(ids, ids[1:])
            ranked = [(self.merge_ranks[p], p) for p in pairs if p in self.merge_ranks]
            if not ranked:
                break
            _, best = min(ranked)
            ids = _merge_ids(ids, best, 256 + self.merge_ranks[best])
        return ids

    def _active_specials(self, allowed_special) -> list[str]:
        if allowed_special is True or allowed_special == "all":
            return list(self.special_tokens)
        if not allowed_special:
            return []
        if isinstance(allowed_special, str):
            allowed_special = [allowed_special]
        return [s for s in allowed_special if s in self.special_to_id]

    def encode(self, text: str, allowed_special=False) -> list[int]:
        """Encode text. Special-token strings are ordinary data unless
        allowed_special=True / "all" / [list of tokens] opts them in as
        control IDs (framing code should insert those IDs itself)."""
        active = self._active_specials(allowed_special)
        if not active:
            return [i for c in self._pre.findall(text) for i in self._encode_chunk(c)]
        pattern = "(" + "|".join(re.escape(s) for s in active) + ")"
        out: list[int] = []
        for part in re.split(pattern, text):
            if not part:
                continue
            if part in self.special_to_id and part in active:
                out.append(self.special_to_id[part])
            else:
                for chunk in self._pre.findall(part):
                    out.extend(self._encode_chunk(chunk))
        return out

    # -- decode -------------------------------------------------------------
    def decode(self, ids) -> str:
        buf = b"".join(self.token_bytes[int(i)] for i in ids)
        return buf.decode("utf-8", errors="replace")

    def token_preview(self, token_id: int) -> str:
        """Human-readable view of a token, e.g. ' the' / b'\\xc3\\xa9'."""
        try:
            return self.token_bytes[token_id].decode("utf-8")
        except UnicodeDecodeError:
            return repr(self.token_bytes[token_id])

    def vocab_preview(self, start: int = 0, count: int = 40) -> list[tuple[int, str]]:
        return [(i, self.token_preview(i)) for i in range(start, min(start + count, self.vocab_size))]

    # -- persistence --------------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "type": "byte-level-bpe",
            "pattern": self.pattern,
            "merges": [list(p) for p in self.merges],
            "special_tokens": self.special_tokens,
            "vocab_size": self.vocab_size,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "BPETokenizer":
        return cls(merges=[tuple(p) for p in d["merges"]],
                   special_tokens=d["special_tokens"],
                   pattern=d.get("pattern", PATTERN))

    def save(self, path: str | Path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)
