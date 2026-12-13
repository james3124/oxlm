"""Tokenizer v3: PickyBPE pruning + SuperBPE superwords (TOKENIZER_DESIGN.md).

Two frontier upgrades over the v2 byte-BPE, unified in one event-based design:

1. **PickyBPE** (EMNLP 2024): after a merge (a, b) -> c, if a component token
   occurs almost only inside this pair (IoS = pair_freq / token_freq >= tau,
   default 0.9), the component is *removed* from the vocabulary. Those junk
   intermediates are rarely emitted and become under-trained "glitch tokens";
   removing them frees vocab slots for useful tokens at the same budget.
   Guard: a token is only removed if none of its descendants were removed
   earlier — this keeps removal events cleanly replayable at encode time.

2. **SuperBPE** (2025): stage 1 learns ordinary subwords inside pre-tokens;
   stage 2 (after `stage1_fraction` of the merge budget) relaxes the
   pre-tokenizer boundary to whole paragraphs, so merges can cross
   whitespace and form superwords like " of the". Paragraphs (blank-line
   separated) are the unit — no cross-paragraph merges, the boundary
   mitigation from the literature. (Lines would strand stage-1 tokens
   containing "\n\n" as unreachable; paragraphs keep every token reachable.)

Encoding is **event replay**: merges and removals are recorded in one ordered
event list. Encoding a unit starts from bytes and applies events in order,
using a heap of currently-applicable events (an event whose position has
been passed is never reconsidered — exactly sequential replay, but fast).
Removed token IDs keep their byte strings for decoding but never appear in
encoded output; ID space therefore has "holes" (nominal > effective vocab).

File format: {"type": "byte-level-bpe-v3", "version": 3, "events": [...],
"pattern": ..., "special_tokens": [...], "vocab_size": <nominal>,
"effective_vocab_size": ..., "superwords": bool, "stage1_merge_count": int,
"picky_threshold": float|null}
"""
from __future__ import annotations

import heapq
import re
from collections import Counter
from pathlib import Path

from .tokenizer_bpe import (DEFAULT_SPECIALS, PATTERN, _merge_ids,
                            build_default_specials, pretokenize)


def split_paragraphs(text: str) -> list[str]:
    """Split into blank-line-separated paragraphs, delimiters kept attached.
    Consecutive blank lines stay in the same paragraph (so a "\n\n" token
    formed in stage 1 remains reachable in stage-2 encoding)."""
    lines = text.splitlines(True)
    units: list[str] = []
    cur: list[str] = []
    for i, line in enumerate(lines):
        cur.append(line)
        if line.strip() == "" and (i == len(lines) - 1 or lines[i + 1].strip() != ""):
            units.append("".join(cur)); cur = []
    if cur:
        units.append("".join(cur))
    return units


class BPETokenizerV3:
    """Byte-level BPE with picky removals and optional superwords.

    Deliberately standalone (not a BPETokenizer subclass): the ID layout,
    encoding algorithm and file format differ enough that an explicit class
    is clearer than fighting the v2 _rebuild. Same public interface:
    encode(text, allowed_special=False) / decode(ids) / vocab_size / save/load.
    """

    def __init__(self, events=None, merges=None, special_tokens=None,
                 pattern: str = PATTERN, superwords: bool = False,
                 stage1_merge_count: int = 0, picky_threshold=None):
        if events is None:
            events = []
            nid = 256
            for a, b in (merges or []):
                events.append(("merge", int(a), int(b), nid))
                nid += 1
        self.events: list[tuple] = [tuple(e) for e in events]
        self.superwords = bool(superwords)
        self.stage1_merge_count = int(stage1_merge_count)
        self.picky_threshold = picky_threshold
        self.special_tokens: list[str] = list(
            DEFAULT_SPECIALS if special_tokens is None else special_tokens
        )
        self.pattern = pattern
        self._rebuild()

    # -- derived tables -----------------------------------------------------
    def _rebuild(self):
        self._pre = re.compile(self.pattern)
        self.token_bytes: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        self.merges: list[tuple[int, int]] = []
        self.merge_children: dict[int, tuple[int, int]] = {}
        self._merge_pos: dict[tuple[int, int], int] = {}
        self._removal_pos: dict[int, int] = {}
        n_merges = 0
        for pos, ev in enumerate(self.events):
            if ev[0] == "merge":
                _, a, b, new_id = ev
                self.token_bytes[new_id] = self.token_bytes[a] + self.token_bytes[b]
                self.merges.append((a, b))
                self.merge_children[new_id] = (a, b)
                self._merge_pos[(a, b)] = pos
                n_merges += 1
            elif ev[0] == "remove":
                self._removal_pos[ev[1]] = pos
        self.removed_tokens: set[int] = set(self._removal_pos)
        self.active_token_ids: set[int] = set(self.token_bytes) - self.removed_tokens
        base = 256 + n_merges  # specials start after ALL merge ids (holes included)
        self.special_to_id = {t: base + i for i, t in enumerate(self.special_tokens)}
        self.id_to_special = {v: k for k, v in self.special_to_id.items()}
        for tid, tok in self.id_to_special.items():
            self.token_bytes[tid] = tok.encode("utf-8")
        self.vocab_size = base + len(self.special_tokens)          # nominal (with holes)
        self.effective_vocab_size = len(self.active_token_ids) + len(self.special_tokens)
        self._cache: dict[str, list[int]] = {}

    # -- expansion helpers --------------------------------------------------
    def _expand_removed(self, token: int) -> list[int]:
        """Active-token expansion of a (possibly removed) token, recursively."""
        if token not in self.removed_tokens:
            return [token]
        a, b = self.merge_children[token]
        return self._expand_removed(a) + self._expand_removed(b)

    def _has_removed_descendant(self, token: int) -> bool:
        stack = list(self.merge_children.get(token, ()))
        seen = set()
        while stack:
            t = stack.pop()
            if t in self.removed_tokens:
                return True
            if t not in seen:
                seen.add(t)
                stack.extend(self.merge_children.get(t, ()))
        return False

    # -- event-replay encoding ----------------------------------------------
    def _apply_events(self, ids: list[int]) -> list[int]:
        """Replay merge/remove events over a byte-id sequence (heap-optimized
        sequential replay; events are considered strictly in order)."""
        if len(ids) < 2 or not self.events:
            return list(ids)
        ids = list(ids)
        heap: list[tuple[int, int]] = []  # (event_pos, tiebreak)
        queued: set[int] = set()
        last_passed = -1

        def push_applicable(after: int):
            for tok in set(ids):
                pos = self._removal_pos.get(tok)
                if pos is not None and pos > after and pos not in queued:
                    heapq.heappush(heap, (pos, pos)); queued.add(pos)
            for pair in zip(ids, ids[1:]):
                pos = self._merge_pos.get(pair)
                if pos is not None and pos > after and pos not in queued:
                    heapq.heappush(heap, (pos, pos)); queued.add(pos)

        push_applicable(-1)
        while heap:
            pos, _ = heapq.heappop(heap)
            if pos <= last_passed:
                continue
            ev = self.events[pos]
            last_passed = pos
            if ev[0] == "merge":
                _, a, b, new_id = ev
                if any(x == a and y == b for x, y in zip(ids, ids[1:])):
                    ids = _merge_ids(ids, (a, b), new_id)
                    push_applicable(last_passed)
            else:  # remove
                tok = ev[1]
                if tok in ids:
                    ca, cb = self.merge_children[tok]
                    out: list[int] = []
                    for t in ids:
                        out.extend((ca, cb) if t == tok else (t,))
                    ids = out
                    push_applicable(last_passed)
        # Safety net: a removed token whose removal event was passed before it
        # was (re)created by an expansion can still linger in exotic cases.
        # Expand any remainder to active tokens (deterministic, lossless).
        if any(t in self.removed_tokens for t in ids):
            out = []
            for t in ids:
                out.extend(self._expand_removed(t))
            ids = out
        return ids

    def _encode_unit(self, unit: str) -> list[int]:
        hit = self._cache.get(unit)
        if hit is None:
            hit = self._apply_events(list(unit.encode("utf-8")))
            if len(self._cache) < 200_000:
                self._cache[unit] = hit
        return list(hit)

    def _split_super_units(self, text: str) -> list[str]:
        return split_paragraphs(text)

    def _encode_plain(self, text: str) -> list[int]:
        if self.superwords:
            chunks = self._split_super_units(text)
        else:
            chunks = self._pre.findall(text)
        out: list[int] = []
        for c in chunks:
            out.extend(self._encode_unit(c))
        return out

    def _active_specials(self, allowed_special) -> list[str]:
        if allowed_special is True or allowed_special == "all":
            return list(self.special_tokens)
        if not allowed_special:
            return []
        if isinstance(allowed_special, str):
            allowed_special = [allowed_special]
        return [s for s in allowed_special if s in self.special_to_id]

    def encode(self, text: str, allowed_special=False) -> list[int]:
        active = self._active_specials(allowed_special)
        if not active:
            return self._encode_plain(text)
        pattern = "(" + "|".join(re.escape(s) for s in active) + ")"
        out: list[int] = []
        for part in re.split(pattern, text):
            if not part:
                continue
            if part in self.special_to_id and part in active:
                out.append(self.special_to_id[part])
            else:
                out.extend(self._encode_plain(part))
        return out

    def decode(self, ids) -> str:
        buf = b"".join(self.token_bytes[int(i)] for i in ids)
        return buf.decode("utf-8", errors="replace")

    def token_preview(self, token_id: int) -> str:
        try:
            return self.token_bytes[token_id].decode("utf-8")
        except UnicodeDecodeError:
            return repr(self.token_bytes[token_id])

    def vocab_preview(self, start: int = 0, count: int = 40) -> list[tuple[int, str]]:
        return [(i, self.token_preview(i))
                for i in range(start, min(start + count, self.vocab_size))]

    def superword_ids(self) -> list[int]:
        """Active merged tokens containing an interior space (cross-word)."""
        return [i for i in sorted(self.active_token_ids)
                if i >= 256 and b" " in self.token_bytes[i][1:]]

    # -- persistence --------------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "type": "byte-level-bpe-v3",
            "version": 3,
            "pattern": self.pattern,
            "events": [list(e) for e in self.events],
            "special_tokens": self.special_tokens,
            "vocab_size": self.vocab_size,
            "effective_vocab_size": self.effective_vocab_size,
            "superwords": self.superwords,
            "stage1_merge_count": self.stage1_merge_count,
            "picky_threshold": self.picky_threshold,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "BPETokenizerV3":
        return cls(events=[tuple(e) for e in d["events"]],
                   special_tokens=d["special_tokens"],
                   pattern=d.get("pattern", PATTERN),
                   superwords=d.get("superwords", False),
                   stage1_merge_count=d.get("stage1_merge_count", 0),
                   picky_threshold=d.get("picky_threshold"))

    def save(self, path):
        import json
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path) -> "BPETokenizerV3":
        import json
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    # -- training -----------------------------------------------------------
    @classmethod
    def train(cls, text: str, vocab_size: int = 4000,
              special_tokens: list[str] | None = None,
              picky_threshold: float | None = 0.9,
              superwords: bool = True, stage1_fraction: float = 0.7,
              min_frequency: int = 2, max_token_bytes: int = 64,
              verbose: bool = True) -> "BPETokenizerV3":
        """Train v3 BPE. `vocab_size` is the EFFECTIVE target (active tokens
        + specials); removals free slots, so total merges may exceed it."""
        specials = list(DEFAULT_SPECIALS if special_tokens is None else special_tokens)
        budget = max(vocab_size - 256 - len(specials), 0)  # active merges wanted
        stage1_target = int(budget * stage1_fraction) if superwords else budget

        stage_text = text
        for s in specials:
            if s in stage_text:
                stage_text = stage_text.replace(s, " ")

        events: list[tuple] = []
        token_bytes: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        creation_pair: dict[int, tuple[int, int]] = {}
        active_merges: set[int] = set()
        removed: set[int] = set()
        banned_pairs: set[tuple[int, int]] = set()
        next_id = 256
        stage1_merge_count = 0
        in_stage2 = False

        # Corpus state: chunk key (str in stage 1, tuple[int] in stage 2) -> ids
        freq: dict = {}
        seqs: dict = {}
        pair_counts: Counter = Counter()
        pair_to_chunks: dict[tuple[int, int], set] = {}
        token_counts: Counter = Counter()
        token_to_chunks: dict[int, set] = {}
        # Memory-safe lazy heap (same design as tokenizer_bpe.train): batched
        # touched-pair pushes + periodic rebuild, so heap stays O(live pairs).
        heap: list[tuple[int, tuple[int, int]]] = []
        touched: set[tuple[int, int]] = set()
        use_heap = [False]

        def add_contrib(key, sign):
            ids = seqs[key]
            w = freq[key] * sign
            for tok in ids:
                token_counts[tok] += w
                if sign > 0:
                    token_to_chunks.setdefault(tok, set()).add(key)
                elif token_counts[tok] <= 0:
                    del token_counts[tok]
                    if tok in token_to_chunks:
                        token_to_chunks[tok].discard(key)
            for pair in zip(ids, ids[1:]):
                pair_counts[pair] += w
                if sign > 0:
                    pair_to_chunks.setdefault(pair, set()).add(key)
                elif pair_counts[pair] <= 0:
                    del pair_counts[pair]
                if use_heap[0]:
                    touched.add(pair)

        def rebuild_heap():
            nonlocal heap
            heap = [(-c, p) for p, c in pair_counts.items()]
            heapq.heapify(heap)

        def flush_touched():
            for pair in touched:
                cur = pair_counts.get(pair, 0)
                if cur > 0:
                    heapq.heappush(heap, (-cur, pair))
            touched.clear()

        def replace_seq(key, new_ids):
            add_contrib(key, -1)
            seqs[key] = new_ids
            add_contrib(key, +1)

        def expand_active(token: int) -> list[int]:
            if token not in removed:
                return [token]
            a, b = creation_pair[token]
            return expand_active(a) + expand_active(b)

        def has_removed_descendant(token: int) -> bool:
            stack = list(creation_pair.get(token, ()))
            seen = set()
            while stack:
                t = stack.pop()
                if t in removed:
                    return True
                if t not in seen:
                    seen.add(t)
                    stack.extend(creation_pair.get(t, ()))
            return False

        def transition_to_stage2():
            nonlocal in_stage2, freq, seqs, pair_counts, pair_to_chunks, token_counts, token_to_chunks
            tmp = cls(events=list(events), special_tokens=[], superwords=False)
            new_freq: Counter = Counter()
            for unit in split_paragraphs(stage_text):
                ids = tmp._apply_events(list(unit.encode("utf-8")))
                if ids:
                    new_freq[tuple(ids)] += 1
            freq = dict(new_freq)
            seqs = {k: list(k) for k in freq}
            pair_counts = Counter(); pair_to_chunks = {}
            token_counts = Counter(); token_to_chunks = {}
            for key in seqs:
                add_contrib(key, +1)
            touched.clear()
            rebuild_heap()
            in_stage2 = True
            if verbose:
                print(f"  [stage 2] superword merges across whitespace "
                      f"(units={len(seqs):,} paragraphs)")

        # Stage-1 corpus: distinct pre-tokens.
        freq = dict(Counter(pretokenize(stage_text)))
        seqs = {c: list(c.encode("utf-8")) for c in freq}
        for key in seqs:
            add_contrib(key, +1)
        rebuild_heap()
        use_heap[0] = True

        step = 0
        while len(active_merges) < budget:
            if superwords and not in_stage2 and len(active_merges) >= stage1_target:
                transition_to_stage2()
            if len(heap) > max(4096, 4 * len(pair_counts)):
                rebuild_heap()
            best = None
            while heap:
                negc, pair = heapq.heappop(heap)
                cur = pair_counts.get(pair, 0)
                if cur <= 0 or -negc != cur:
                    continue  # stale entry
                if pair in banned_pairs:
                    continue  # permanently ineligible (picky-banned pair)
                if len(token_bytes[pair[0]]) + len(token_bytes[pair[1]]) > max_token_bytes:
                    continue  # permanently too long for these token ids
                best = (pair, cur)
                break
            if best is None or best[1] < min_frequency:
                if superwords and not in_stage2:
                    transition_to_stage2()
                    continue
                break
            (a, b), fp = best
            ft = {a: token_counts[a], b: token_counts[b]}  # pre-merge frequencies
            new_id = next_id; next_id += 1
            token_bytes[new_id] = token_bytes[a] + token_bytes[b]
            creation_pair[new_id] = (a, b)
            events.append(("merge", a, b, new_id))
            active_merges.add(new_id)
            if not in_stage2:
                stage1_merge_count += 1
            for key in list(pair_to_chunks.get((a, b), ())):
                old = seqs[key]
                if (a, b) in list(zip(old, old[1:])):
                    replace_seq(key, _merge_ids(old, (a, b), new_id))
            step += 1
            if verbose and (step <= 5 or step % 500 == 0):
                print(f"  merge {step:6d}: fp={fp:7d}  {token_bytes[a]!r:.40} + {token_bytes[b]!r:.40}")

            # PickyBPE: remove component tokens that live almost only here.
            if picky_threshold is not None:
                for x in dict.fromkeys((a, b)):
                    if x < 256 or x not in active_merges or x not in creation_pair:
                        continue
                    if ft.get(x, 0) <= 0 or fp / ft[x] < picky_threshold:
                        continue
                    if has_removed_descendant(x):
                        continue  # keep replay clean (see module docstring)
                    events.append(("remove", x))
                    active_merges.discard(x)
                    removed.add(x)
                    banned_pairs.add(creation_pair[x])
                    for key in list(token_to_chunks.get(x, ())):
                        old = seqs[key]
                        if x in old:
                            new_seq: list[int] = []
                            for t in old:
                                new_seq.extend(expand_active(t) if t == x else (t,))
                            replace_seq(key, new_seq)
                    if verbose and step <= 20:
                        print(f"    picky: removed {x} {token_bytes[x]!r:.40} "
                              f"(IoS={fp/ft[x]:.2f})")
            flush_touched()

        if verbose:
            print(f"  v3 trained: {len(events)} events "
                  f"({sum(1 for e in events if e[0]=='merge')} merges, "
                  f"{len(removed)} picky removals, stage1 merges={stage1_merge_count}, "
                  f"superwords={superwords}) -> effective vocab "
                  f"{256 + len(active_merges) + len(specials)} "
                  f"(nominal {next_id + len(specials)})")
        return cls(events=events, special_tokens=specials, superwords=superwords,
                   stage1_merge_count=stage1_merge_count,
                   picky_threshold=picky_threshold)
