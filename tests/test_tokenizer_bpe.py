"""Pure-stdlib tests (no torch needed):  python3 -m unittest tests.test_tokenizer_bpe -v"""
import unittest

from nexai.tokenizer_bpe import (DEFAULT_SPECIALS, NAMED_SPECIALS,
                                 BPETokenizer, pretokenize)

TEXT = ("the quick brown fox jumps over the lazy dog. " * 20
        + "Hello world! Café, naïve, résumé — 12345.\n" * 10)

# Small explicit specials keep these unit tests about merges, not the
# 256-reserved layout (tested separately below).
ONE_SPECIAL = ["<|endoftext|>"]


class TestPretokenizerV2(unittest.TestCase):
    def test_lossless_on_all_cases(self):
        for s in ["", "Hello world, it's 12345!", "2026 and 2031",
                  "tabs\tand\nnewlines\r\n", "under_score CamelCase",
                  "café — naïve… résumé", "   trailing   ", "a_b-c_d"]:
            self.assertEqual("".join(pretokenize(s)), s, repr(s))

    def test_digits_capped_at_three_no_space_glue(self):
        self.assertEqual(pretokenize("1234567"), ["123", "456", "7"])
        self.assertEqual(pretokenize("in 2026"), ["in", " ", "202", "6"])
        self.assertEqual(pretokenize("2026"), ["202", "6"])
        self.assertEqual(pretokenize("2031"), ["203", "1"])

    def test_contractions_case_insensitive(self):
        self.assertEqual("".join(pretokenize("IT'S we're")), "IT'S we're")
        self.assertIn("'S", pretokenize("IT'S"))

    def test_splits_words_and_punctuation(self):
        parts = pretokenize("Hello world, it's 12345!")
        self.assertEqual("".join(parts), "Hello world, it's 12345!")
        self.assertIn(" world", parts)
        self.assertIn("'s", parts)


class TestBPE(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = BPETokenizer.train(TEXT, vocab_size=400,
                                     special_tokens=ONE_SPECIAL, verbose=False)

    def test_vocab_layout(self):
        self.assertEqual(self.tok.vocab_size, 256 + len(self.tok.merges) + 1)
        self.assertLessEqual(self.tok.vocab_size, 400)
        self.assertGreater(len(self.tok.merges), 10)

    def test_roundtrip_lossless(self):
        for s in ["", "a", "Hello world!", "Café — naïve résumé",
                  "line1\nline2\ttab", "emoji: 🐉🔥", "12345 + 67890 = ?"]:
            self.assertEqual(self.tok.decode(self.tok.encode(s)), s, repr(s))

    def test_special_is_data_by_default(self):
        ids = self.tok.encode("hi<|endoftext|>there")
        self.assertNotIn(self.tok.special_to_id["<|endoftext|>"], ids)
        self.assertEqual(self.tok.decode(ids), "hi<|endoftext|>there")

    def test_special_opt_in(self):
        ids = self.tok.encode("hi<|endoftext|>there", allowed_special=True)
        self.assertIn(self.tok.special_to_id["<|endoftext|>"], ids)
        self.assertEqual(self.tok.decode(ids), "hi<|endoftext|>there")
        ids2 = self.tok.encode("hi<|endoftext|>there",
                               allowed_special=["<|endoftext|>"])
        self.assertEqual(ids2, ids)

    def test_common_word_is_single_or_few_tokens(self):
        self.assertLessEqual(len(self.tok.encode(" the")), 2)

    def test_compression(self):
        ids = self.tok.encode(TEXT)
        self.assertLess(len(ids), len(TEXT) / 2)

    def test_unseen_unicode_falls_back_to_bytes(self):
        s = "日本語 テスト"
        self.assertEqual(self.tok.decode(self.tok.encode(s)), s)

    def test_save_load_roundtrip(self):
        import tempfile, os
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "tok.json")
            self.tok.save(path)
            tok2 = BPETokenizer.load(path)
        self.assertEqual(tok2.vocab_size, self.tok.vocab_size)
        self.assertEqual(tok2.pattern, self.tok.pattern)
        self.assertEqual(tok2.encode("hello world"), self.tok.encode("hello world"))


class TestReservedSpecials(unittest.TestCase):
    def test_default_is_256_reserved(self):
        self.assertEqual(len(DEFAULT_SPECIALS), 256)
        self.assertEqual(DEFAULT_SPECIALS[:len(NAMED_SPECIALS)], NAMED_SPECIALS)
        tok = BPETokenizer(merges=[])
        self.assertEqual(tok.vocab_size, 512)
        self.assertEqual(tok.special_to_id["<|bos|>"], 256)
        self.assertEqual(tok.special_to_id["<|endoftext|>"], 256 + 10)

    def test_train_honours_exact_vocab_size(self):
        words = [a + b + c
                 for a in ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel"]
                 for b in ["one", "two", "three", "four", "five", "six"]
                 for c in ["red", "blue", "green", "fast", "slow"]]
        text = (" ".join(words) + ". ") * 2  # rich enough to fill 88 merges
        tok = BPETokenizer.train(text, vocab_size=600, verbose=False)
        self.assertEqual(tok.vocab_size, 600)  # 256 bytes + 88 merges + 256 specials


if __name__ == "__main__":
    unittest.main()
