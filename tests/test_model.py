"""Runnable with plain unittest (no pytest needed):  python -m unittest discover -s tests -v"""
import unittest

import torch

from nexai.model import GPT, GPTConfig
from nexai.tokenizer_char import CharTokenizer
from nexai.utils import get_lr


def small_model(vocab=20, **kw):
    cfg = GPTConfig(vocab_size=vocab, block_size=16, n_layer=2, n_head=2,
                    n_embd=32, dropout=0.0, **kw)
    return GPT(cfg), cfg


class TestTokenizer(unittest.TestCase):
    def test_roundtrip(self):
        tok = CharTokenizer("hello world\nhello")
        self.assertEqual(tok.decode(tok.encode("hello world")), "hello world")
        self.assertEqual(tok.vocab_size, len(set("hello world\n")))

    def test_unknown_chars_dropped(self):
        tok = CharTokenizer("abc")
        self.assertEqual(tok.decode(tok.encode("aXb")), "ab")


class TestModel(unittest.TestCase):
    def test_forward_shape_and_finite_loss(self):
        model, cfg = small_model()
        x = torch.randint(0, cfg.vocab_size, (3, 16))
        logits, loss = model(x, x)
        self.assertEqual(logits.shape, (3, 16, cfg.vocab_size))
        self.assertTrue(torch.isfinite(loss))
        loss.backward()  # gradients flow

    def test_causal_no_future_leakage(self):
        """Changing a future token must not change earlier logits."""
        torch.manual_seed(0)
        model, cfg = small_model()
        model.eval()
        x = torch.randint(0, cfg.vocab_size, (1, 16))
        y = x.clone(); y[0, -1] = (y[0, -1] + 1) % cfg.vocab_size
        with torch.no_grad():
            lx, _ = model(x)
            ly, _ = model(y)
        # All positions before the changed one are identical.
        self.assertTrue(torch.allclose(lx[0, :-1], ly[0, :-1], atol=1e-5))

    def test_rejects_too_long(self):
        model, _ = small_model()
        with self.assertRaises(ValueError):
            model(torch.randint(0, 20, (1, 17)))

    def test_generate_shape(self):
        model, cfg = small_model()
        out = model.generate(torch.zeros((1, 1), dtype=torch.long), max_new_tokens=10)
        self.assertEqual(out.shape, (1, 11))
        self.assertTrue(((out >= 0) & (out < cfg.vocab_size)).all())

    def test_weight_tying(self):
        model, _ = small_model()
        self.assertIs(model.lm_head.weight, model.token_embedding.weight)


class TestLR(unittest.TestCase):
    def test_warmup_and_decay(self):
        self.assertAlmostEqual(get_lr(0, 1.0, 0.1, 10, 100), 0.1)
        self.assertAlmostEqual(get_lr(9, 1.0, 0.1, 10, 100), 1.0)
        self.assertAlmostEqual(get_lr(100, 1.0, 0.1, 10, 100), 0.1)
        self.assertGreater(get_lr(50, 1.0, 0.1, 10, 100), 0.4)


if __name__ == "__main__":
    unittest.main()
