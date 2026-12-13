"""Phase 4 modern architecture: RMSNorm / RoPE / SwiGLU (legacy = defaults).

Needs torch (.venv):  .venv/bin/python -m unittest tests.test_phase4_arch -v
"""
import unittest

import torch

from oxlm.model import GPT, GPTConfig, RMSNorm, SwiGLU


def mk(vocab=32, **kw):
    cfg = GPTConfig(vocab_size=vocab, block_size=16, n_layer=2, n_head=4,
                    n_embd=64, dropout=0.0, **kw)
    return GPT(cfg), cfg


MODERN = dict(norm_type="rms", pos_type="rope", mlp_type="swiglu")


class TestDefaultsLegacy(unittest.TestCase):
    def test_defaults_are_legacy(self):
        cfg = GPTConfig(vocab_size=10)
        self.assertEqual((cfg.norm_type, cfg.pos_type, cfg.mlp_type), ("layer", "learned", "gelu"))

    def test_invalid_choices_rejected(self):
        with self.assertRaises(AssertionError):
            mk(norm_type="bogus")
        with self.assertRaises(AssertionError):
            mk(pos_type="bogus")
        with self.assertRaises(AssertionError):
            mk(mlp_type="bogus")


class TestRMSNorm(unittest.TestCase):
    def test_shape_and_scale_invariance(self):
        norm = RMSNorm(32)
        x = torch.randn(2, 5, 32)
        self.assertEqual(norm(x).shape, x.shape)
        # RMSNorm is scale-invariant (positive scaling cancels), LayerNorm-ish property.
        self.assertTrue(torch.allclose(norm(x), norm(x * 7.5), atol=1e-5))

    def test_has_no_bias_param(self):
        norm = RMSNorm(16)
        self.assertEqual(sum(p.numel() for p in norm.parameters()), 16)  # weight only


class TestSwiGLU(unittest.TestCase):
    def test_shape_and_params(self):
        cfg = GPTConfig(vocab_size=32, n_embd=64, mlp_type="swiglu")
        mlp = SwiGLU(cfg)
        x = torch.randn(2, 4, 64)
        self.assertEqual(mlp(x).shape, x.shape)
        # hidden = round_up(8*64/3 /8)*8 = 176; 3 matrices of 64x176, no biases
        self.assertEqual(sum(p.numel() for p in mlp.parameters()), 3 * 64 * 176)


class TestModernModel(unittest.TestCase):
    def test_forward_backward_generate(self):
        model, cfg = mk(**MODERN)
        x = torch.randint(0, 32, (2, 16)); y = torch.randint(0, 32, (2, 16))
        logits, loss = model(x, y)
        self.assertEqual(logits.shape, (2, 16, 32))
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        out = model.generate(x[:, :1], max_new_tokens=4)
        self.assertEqual(out.shape, (2, 5))

    def test_rope_has_no_position_table(self):
        model, cfg = mk(**MODERN)
        self.assertIsNone(model.pos_embedding)
        legacy, _ = mk()
        self.assertIsNotNone(legacy.pos_embedding)

    def test_rope_causality(self):
        torch.manual_seed(0)
        model, cfg = mk(**MODERN)
        model.eval()
        x = torch.randint(0, 32, (1, 16))
        x2 = x.clone(); x2[:, -1] = (x2[:, -1] + 1) % 32
        with torch.no_grad():
            l1, _ = model(x); l2, _ = model(x2)
        self.assertTrue(torch.allclose(l1[:, :-1], l2[:, :-1], atol=1e-5))

    def test_rope_buffers_not_in_state_dict(self):
        model, cfg = mk(**MODERN)
        self.assertNotIn("blocks.0.attn.rope_cos", model.state_dict())
        self.assertTrue(hasattr(model.blocks[0].attn, "rope_cos"))

    def test_modern_with_moe_and_mtp(self):
        model, cfg = mk(moe_experts=4, moe_topk=2, mtp_depth=1, **MODERN)
        x = torch.randint(0, 32, (2, 16)); y = torch.randint(0, 32, (2, 16))
        logits, loss, aux = model(x, y, return_aux=True)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(len(aux), 1)
        loss.backward()


if __name__ == "__main__":
    unittest.main()
