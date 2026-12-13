"""Qwen4/K3.1 architecture axes: DSA indexer attention, hybrid_dsa, QK-norm,
hashed n-gram embeddings.

Needs torch (.venv):  .venv/bin/python -m unittest tests.test_qwen4_arch -v
All axes default OFF; legacy configs keep working.
"""
import unittest

import torch

from oxlm.model import GPT, GPTConfig, KDAAttention, NgramEmbedding, CausalSelfAttention


def mk(vocab=32, **kw):
    params = dict(block_size=16, n_layer=4, n_head=4, n_embd=64, dropout=0.0,
                  norm_type="rms", pos_type="rope", mlp_type="swiglu")
    params.update(kw)
    cfg = GPTConfig(vocab_size=vocab, **params)
    return GPT(cfg), cfg


def batch(B=2, T=16):
    g = torch.Generator().manual_seed(0)
    return torch.randint(0, 32, (B, T), generator=g), torch.randint(0, 32, (B, T), generator=g)


class TestDSAAttention(unittest.TestCase):
    def test_forward_backward_generate(self):
        model, cfg = mk(attn_type="dsa", dsa_topk_tokens=4)
        x, y = batch()
        logits, loss = model(x, y)
        self.assertEqual(logits.shape, (2, 16, 32))
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        # Indexer projections receive gradients via the KL aux loss.
        self.assertIsNotNone(model.blocks[0].attn.index_q_proj.weight.grad)
        out = model.generate(x[:, :1], max_new_tokens=4)
        self.assertEqual(out.shape, (2, 5))

    def test_causality(self):
        torch.manual_seed(0)
        model, cfg = mk(attn_type="dsa", dsa_topk_tokens=4)
        model.eval()
        x, _ = batch(B=1)
        x2 = x.clone(); x2[:, -1] = (x2[:, -1] + 5) % 32
        with torch.no_grad():
            l1, _ = model(x); l2, _ = model(x2)
        self.assertTrue(torch.allclose(l1[:, :-1], l2[:, :-1], atol=1e-5))

    def test_aux_loss_present_in_train_only(self):
        model, cfg = mk(attn_type="dsa", dsa_topk_tokens=4)
        x, y = batch()
        model.train()
        _, loss = model(x, y)
        self.assertIsNotNone(model.blocks[0].attn.last_aux_loss)
        self.assertTrue(torch.isfinite(model.blocks[0].attn.last_aux_loss))
        model.eval()
        with torch.no_grad():
            model(x)
        self.assertIsNone(model.blocks[0].attn.last_aux_loss)

    def test_mask_is_causal_and_has_local_window(self):
        model, cfg = mk(attn_type="dsa", dsa_topk_tokens=2, ssa_local_window=3, ssa_sinks=1)
        attn = model.blocks[0].attn
        x, _ = batch(B=1)
        mask = attn._dsa_allowed_mask(model.token_embedding(x))  # hidden states (B,T,C)
        T = x.shape[1]
        pos = torch.arange(T)
        causal = pos[None, :] <= pos[:, None]
        # No future positions allowed.
        self.assertFalse(bool((mask[0, 0] & ~causal).any()))
        # Local window: position 10 attends to 8,9,10.
        self.assertTrue(bool(mask[0, 0, 10, 8]) and bool(mask[0, 0, 10, 10]))
        # Sink: position 10 attends to token 0.
        self.assertTrue(bool(mask[0, 0, 10, 0]))
        # Diagonal always allowed.
        self.assertTrue(bool(torch.diagonal(mask[0, 0]).all()))


class TestHybridDSA(unittest.TestCase):
    def test_pattern_3_kda_1_dsa(self):
        model, cfg = mk(attn_type="hybrid_dsa", n_layer=8)
        kinds = []
        for blk in model.blocks:
            kinds.append("kda" if isinstance(blk.attn, KDAAttention) else blk.attn.attn_type)
        self.assertEqual(kinds, ["kda", "kda", "kda", "dsa", "kda", "kda", "kda", "dsa"])

    def test_final_layer_is_dsa(self):
        model, cfg = mk(attn_type="hybrid_dsa", n_layer=6)
        self.assertEqual(model.blocks[-1].attn.attn_type, "dsa")

    def test_forward_backward_generate(self):
        model, cfg = mk(attn_type="hybrid_dsa", dsa_topk_tokens=4)
        x, y = batch()
        logits, loss = model(x, y)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        out = model.generate(x[:, :1], max_new_tokens=4)
        self.assertEqual(out.shape, (2, 5))


class TestQKNorm(unittest.TestCase):
    def test_qk_norm_modules_and_forward(self):
        model, cfg = mk(qk_norm=True)
        attn = model.blocks[0].attn
        self.assertTrue(hasattr(attn, "q_norm") and hasattr(attn, "k_norm"))
        x, y = batch()
        logits, loss = model(x, y)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(attn.q_norm.weight.grad)

    def test_qk_norm_with_dsa(self):
        model, cfg = mk(attn_type="dsa", qk_norm=True, dsa_topk_tokens=4)
        x, y = batch()
        logits, loss = model(x, y)
        self.assertTrue(torch.isfinite(loss))


class TestNgramEmbeddings(unittest.TestCase):
    def test_indices_in_range_and_deterministic(self):
        cfg = GPTConfig(vocab_size=32, n_embd=32, ngram_vocab_size=1000)
        emb = NgramEmbedding(cfg)
        g = torch.Generator().manual_seed(1)
        idx = torch.randint(0, 32, (2, 16), generator=g)
        b1, t1 = emb.indices(idx)
        b2, t2 = emb.indices(idx)
        self.assertTrue(torch.equal(b1, b2) and torch.equal(t1, t2))
        self.assertGreaterEqual(int(b1.min()), 0)
        self.assertLess(int(b1.max()), 500)
        self.assertGreaterEqual(int(t1.min()), 500)
        self.assertLess(int(t1.max()), 1000)

    def test_forward_backward_generate(self):
        model, cfg = mk(ngram_vocab_size=512)
        self.assertIsNotNone(model.ngram_embedding)
        x, y = batch()
        logits, loss = model(x, y)
        self.assertEqual(logits.shape, (2, 16, 32))
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(model.ngram_embedding.embedding.weight.grad)
        out = model.generate(x[:, :1], max_new_tokens=4)
        self.assertEqual(out.shape, (2, 5))

    def test_causality(self):
        torch.manual_seed(0)
        model, cfg = mk(ngram_vocab_size=512)
        model.eval()
        x, _ = batch(B=1)
        x2 = x.clone(); x2[:, -1] = (x2[:, -1] + 5) % 32
        with torch.no_grad():
            l1, _ = model(x); l2, _ = model(x2)
        self.assertTrue(torch.allclose(l1[:, :-1], l2[:, :-1], atol=1e-5))

    def test_ngram_changes_output_vs_no_ngram_same_seed(self):
        # Same seed/init for shared weights; n-gram table must actually
        # perturb the logits (it's wired into the residual stream).
        torch.manual_seed(3)
        m1, _ = mk(ngram_vocab_size=512)
        torch.manual_seed(3)
        m2, _ = mk(ngram_vocab_size=0)
        m1.eval(); m2.eval()
        x, _ = batch(B=1)
        with torch.no_grad():
            l1, _ = m1(x); l2, _ = m2(x)
        self.assertFalse(torch.allclose(l1, l2, atol=1e-4))

    def test_attnres_combo_rejected(self):
        with self.assertRaises(AssertionError):
            mk(ngram_vocab_size=512, attn_residuals=True)

    def test_single_layer_rejected(self):
        with self.assertRaises(AssertionError):
            mk(ngram_vocab_size=512, n_layer=1)


class TestCombinedQwen4Lite(unittest.TestCase):
    def test_hybrid_dsa_ngram_qknorm(self):
        model, cfg = mk(attn_type="hybrid_dsa", qk_norm=True,
                        ngram_vocab_size=512, dsa_topk_tokens=4,
                        moe_experts=4, moe_topk=2, moe_shared_experts=1)
        x, y = batch()
        logits, loss = model(x, y)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        out = model.generate(x[:, :1], max_new_tokens=4)
        self.assertEqual(out.shape, (2, 5))


if __name__ == "__main__":
    unittest.main()
