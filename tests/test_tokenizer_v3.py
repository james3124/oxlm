"""Pure-stdlib tests (no torch needed):  python3 -m unittest tests.test_tokenizer_v3 -v"""
import re
import unittest

from nexai.tokenizer_bpe import _merge_ids
from nexai.tokenizer_v3 import BPETokenizerV3, split_paragraphs

ONE_SPECIAL = ["<|endoftext|>"]

SUPER_TEXT = "the cat sat on the mat. the cat sat on the mat and the cat sat. " * 30
PICKY_TEXT = (" Kentucky Kentucky Kentucky. The Kentucky town. Kentucky is a state. " * 40
              + "The cat sat. A dog ran fast. " * 40)
BOTH_TEXT = " Kentucky! The cat sat on the mat. Kentucky cat sat. " * 40


def brute_force_encode(tok, text):
    """Independent sequential event replay (the definition heap search must match)."""
    units = split_paragraphs(text) if tok.superwords else re.findall(tok.pattern, text)
    out = []
    for unit in units:
        ids = list(unit.encode("utf-8"))
        for ev in tok.events:
            if ev[0] == "merge":
                ids = _merge_ids(ids, (ev[1], ev[2]), ev[3])
            elif ev[1] in ids:
                x = ev[1]
                ca, cb = tok.merge_children[x]
                ids = [t for cur in ids for t in ((ca, cb) if cur == x else (cur,))]
        for t in ids:
            out.extend(tok._expand_removed(t))
    return out


class TestSuperBPE(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = BPETokenizerV3.train(
            SUPER_TEXT, vocab_size=400, special_tokens=ONE_SPECIAL,
            picky_threshold=None, superwords=True, stage1_fraction=0.5, verbose=False)

    def test_superwords_form(self):
        sw = [self.tok.token_preview(i) for i in self.tok.superword_ids()]
        self.assertGreater(len(sw), 0)
        self.assertTrue(any(" cat" in s for s in sw), sw)

    def test_cross_whitespace_encoding(self):
        ids = self.tok.encode("the cat sat on the mat")
        pieces = [self.tok.token_preview(i) for i in ids]
        self.assertTrue(any(" cat sat" in p or "the cat" in p for p in pieces), pieces)
        self.assertEqual(self.tok.decode(ids), "the cat sat on the mat")

    def test_paragraph_units_keep_double_newline_reachable(self):
        self.assertEqual(split_paragraphs("a\n\nb\nc\n\n\nd"),
                         ["a\n\n", "b\nc\n\n\n", "d"])
        self.assertEqual(split_paragraphs(""), [])
        self.assertEqual(split_paragraphs("no newline"), ["no newline"])
        text = "the cat sat.\n\nthe cat sat.\n\nthe dog ran.\n\n" * 20
        tok = BPETokenizerV3.train(text, vocab_size=400, special_tokens=ONE_SPECIAL,
                                   picky_threshold=None, superwords=True,
                                   stage1_fraction=0.5, verbose=False)
        for s in ["the cat sat.\n\n", "\n\n", "the dog ran.\n\nthe cat sat."]:
            self.assertEqual(tok.decode(tok.encode(s)), s, repr(s))
        # Every active merged token should be reachable from its own string
        # (except single bytes >= 0x80, partial UTF-8 by design).
        unreachable = [i for i in tok.active_token_ids if i >= 256
                       and tok.encode(tok.token_preview(i)) != [i]]
        self.assertEqual(unreachable, [],
                         [tok.token_preview(i) for i in unreachable])

    def test_no_superwords_when_disabled(self):
        tok = BPETokenizerV3.train(SUPER_TEXT, vocab_size=400,
                                   special_tokens=ONE_SPECIAL, picky_threshold=None,
                                   superwords=False, verbose=False)
        self.assertEqual(tok.superword_ids(), [])
        for i in tok.encode("the cat sat on the mat"):
            self.assertNotIn(b" ", tok.token_bytes[i][1:])


class TestPickyBPE(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = BPETokenizerV3.train(
            PICKY_TEXT, vocab_size=500, special_tokens=ONE_SPECIAL,
            picky_threshold=0.9, superwords=False, verbose=False)

    def test_removals_happen(self):
        self.assertGreater(len(self.tok.removed_tokens), 0)
        self.assertTrue(all(i >= 256 for i in self.tok.removed_tokens))  # bytes never removed

    def test_output_never_contains_removed(self):
        for s in [" Kentucky", "Kentucky", "entucky", "The Kentucky town is a state.",
                  "hello world, the cat sat"]:
            ids = self.tok.encode(s)
            self.assertTrue(all(i not in self.tok.removed_tokens for i in ids), s)
            self.assertEqual(self.tok.decode(ids), s, s)

    def test_no_picky_means_no_removals(self):
        tok = BPETokenizerV3.train(PICKY_TEXT, vocab_size=500,
                                   special_tokens=ONE_SPECIAL, picky_threshold=None,
                                   superwords=False, verbose=False)
        self.assertEqual(tok.removed_tokens, set())

    def test_effective_vocab_honoured(self):
        self.assertLessEqual(self.tok.effective_vocab_size, 500)
        # Nominal id space includes removed-token holes.
        self.assertGreaterEqual(self.tok.vocab_size, self.tok.effective_vocab_size)


class TestEventReplayEquivalence(unittest.TestCase):
    """Heap encoder must reproduce brute-force sequential replay exactly."""

    @classmethod
    def setUpClass(cls):
        cls.toks = {
            "super": BPETokenizerV3.train(SUPER_TEXT, vocab_size=400, special_tokens=ONE_SPECIAL,
                                          picky_threshold=0.9, superwords=True,
                                          stage1_fraction=0.5, verbose=False),
            "picky": BPETokenizerV3.train(PICKY_TEXT, vocab_size=500, special_tokens=ONE_SPECIAL,
                                          picky_threshold=0.9, superwords=False, verbose=False),
            "both": BPETokenizerV3.train(BOTH_TEXT, vocab_size=500, special_tokens=ONE_SPECIAL,
                                         picky_threshold=0.9, superwords=True,
                                         stage1_fraction=0.6, verbose=False),
        }
        cls.strings = ["the cat sat on the mat", " Kentucky", "Kentucky", "hello world",
                       "the the the", "cat sat", "entucky", "a Kentucky cat",
                       "line one\nthe cat sat\nnext line", "Café — naïve 12345"]

    def test_heap_matches_bruteforce(self):
        for name, tok in self.toks.items():
            for s in self.strings:
                self.assertEqual(tok.encode(s), brute_force_encode(tok, s), f"{name}: {s!r}")
                self.assertEqual(tok.decode(tok.encode(s)), s, f"{name}: {s!r}")

    def test_both_features_together(self):
        tok = self.toks["both"]
        self.assertGreater(len(tok.removed_tokens), 0)
        self.assertGreater(len(tok.superword_ids()), 0)


class TestV3PersistenceAndSafety(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = BPETokenizerV3.train(BOTH_TEXT, vocab_size=500, special_tokens=ONE_SPECIAL,
                                       picky_threshold=0.9, superwords=True,
                                       stage1_fraction=0.6, verbose=False)

    def test_save_load(self):
        import os, tempfile
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "v3.json")
            self.tok.save(path)
            tok2 = BPETokenizerV3.load(path)
        self.assertEqual(tok2.events, self.tok.events)
        self.assertEqual(tok2.vocab_size, self.tok.vocab_size)
        self.assertEqual(tok2.effective_vocab_size, self.tok.effective_vocab_size)
        self.assertEqual(tok2.encode("the cat sat"), self.tok.encode("the cat sat"))

    def test_factory_dispatch(self):
        from nexai.tokenizers import tokenizer_from_dict
        tok2 = tokenizer_from_dict(self.tok.to_dict())
        self.assertIsInstance(tok2, BPETokenizerV3)

    def test_special_is_data_by_default(self):
        s = "literal <|endoftext|> here"
        ids = self.tok.encode(s)
        self.assertNotIn(self.tok.special_to_id["<|endoftext|>"], ids)
        self.assertEqual(self.tok.decode(ids), s)
        ids2 = self.tok.encode(s, allowed_special=True)
        self.assertIn(self.tok.special_to_id["<|endoftext|>"], ids2)


if __name__ == "__main__":
    unittest.main()
