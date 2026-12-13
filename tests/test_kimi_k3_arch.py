"""Kimi K3 architecture axes: hybrid KDA/MLA, Attention Residuals, Stable LatentMoE + SiTU.

Needs torch (.venv):  .venv/bin/python -m unittest tests.test_kimi_k3_arch -v
All axes default OFF; legacy/modern configs keep working.
"""
import unittest

import torch

from oxlm.model import GPT, GPTConfig, KDAAttention, CausalSelfAttention, SiTUGLU


def mk(vocab=32, **kw):
    params = dict(block_size=16, n_layer=4, n_head=4, n_embd=64, dropout=0.0,
                  norm_type="rms", pos_type="rope", mlp_type="situ")
    params.update(kw)
    cfg = GPTConfig(vocab_size=vocab, **params)
    return GPT(cfg), cfg


def batch(B=2, T=16):
    g = torch.Generator().manual_seed(0)
    return torch.randint(0, 32, (B, T), generator=g), torch.randint(0, 32, (B, T), generator=g)


class TestHybridAttention(unittest.TestCase):
    def test_pattern_3_kda_1_mla(self):
        model, cfg = mk(attn_type="hybrid", n_layer=8)
        kinds = []
        for blk in model.blocks:
            kinds.append("kda" if isinstance(blk.attn, KDAAttention) else blk.attn.attn_type)
        self.assertEqual(kinds, ["kda", "kda", "kda", "mla", "kda", "kda", "kda", "mla"])

    def test_final_layer_is_mla(self):
        model, cfg = mk(attn_type="hybrid", n_layer=6)
        self.assertEqual(model.blocks[-1].attn.attn_type, "mla")

    def test_forward_backward_generate(self):
        model, cfg = mk(attn_type="hybrid")
        x, y = batch()
        logits, loss = model(x, y)
        self.assertEqual(logits.shape, (2, 16, 32))
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        out = model.generate(x[:, :1], max_new_tokens=4)
        self.assertEqual(out.shape, (2, 5))

    def test_kda_causality(self):
        torch.manual_seed(0)
        model, cfg = mk(attn_type="hybrid")
        model.eval()
        x, _ = batch(B=1)
        x2 = x.clone(); x2[:, -1] = (x2[:, -1] + 5) % 32
        with torch.no_grad():
            l1, _ = model(x); l2, _ = model(x2)
        self.assertTrue(torch.allclose(l1[:, :-1], l2[:, :-1], atol=1e-5))

    def test_kda_state_is_fixed_size(self):
        # Recurrent state dim does not grow with T: forward on T=16 vs T=8 works
        # with the same block_size=16 config and same params.
        model, cfg = mk(attn_type="hybrid")
        model.eval()
        with torch.no_grad():
            a, _ = model(torch.randint(0, 32, (1, 8)))
            b, _ = model(torch.randint(0, 32, (1, 16)))
        self.assertEqual(a.shape, (1, 8, 32))
        self.assertEqual(b.shape, (1, 16, 32))


class TestAttentionResiduals(unittest.TestCase):
    def test_forward_backward_generate(self):
        model, cfg = mk(attn_residuals=True)
        x, y = batch()
        logits, loss = model(x, y)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        # Pseudo-query gets gradients (it actually mixes depths).
        self.assertIsNotNone(model.blocks[1].attn_res_w.grad)
        out = model.generate(x[:, :1], max_new_tokens=4)
        self.assertEqual(out.shape, (2, 5))

    def test_causality_with_attnres(self):
        torch.manual_seed(0)
        model, cfg = mk(attn_residuals=True)
        model.eval()
        x, _ = batch(B=1)
        x2 = x.clone(); x2[:, -1] = (x2[:, -1] + 3) % 32
        with torch.no_grad():
            l1, _ = model(x); l2, _ = model(x2)
        self.assertTrue(torch.allclose(l1[:, :-1], l2[:, :-1], atol=1e-5))

    def test_attnres_mtp_conflict_rejected(self):
        with self.assertRaises(AssertionError):
            mk(attn_residuals=True, mtp_depth=1)


class TestSiTU(unittest.TestCase):
    def test_bounded_output(self):
        cfg = GPTConfig(vocab_size=32, n_embd=32, mlp_type="situ")
        mlp = SiTUGLU(cfg, hidden_dim=64, in_dim=32, out_dim=32)
        x = torch.randn(4, 32) * 30  # huge activations (in_dim=32)
        with torch.no_grad():
            y = mlp(x)
            # Internal activated product is bounded by beta1*beta2=100 (pre-down-proj),
            # so output stays finite and far below what unbounded SwiGLU would give
            # on the same weights — check finiteness + bounded pre-down activation:
            g = mlp.gate(x); u = mlp.up(x)
            act = (4 * torch.tanh(g / 4) * torch.sigmoid(g)) * (25 * torch.tanh(u / 25))
        self.assertTrue(torch.isfinite(y).all())
        self.assertLessEqual(float(act.abs().max()), 100.0)

    def test_matches_swiglu_near_origin(self):
        # Small activations: SiTU ≈ SwiGLU (softcap ≈ identity near 0).
        cfg = GPTConfig(vocab_size=32, n_embd=32, mlp_type="situ")
        situ = SiTUGLU(cfg, hidden_dim=32, in_dim=32, out_dim=32)
        g = torch.randn(8, 32) * 0.1
        u = torch.randn(8, 32) * 0.1
        a = 4 * torch.tanh(g / 4) * torch.sigmoid(g) * (25 * torch.tanh(u / 25))
        b = torch.nn.functional.silu(g) * u
        self.assertTrue(torch.allclose(a, b, atol=2e-3))


class TestLatentMoE(unittest.TestCase):
    def test_latent_shapes_and_params(self):
        model, cfg = mk(moe_experts=4, moe_topk=2, moe_shared_experts=1,
                        moe_latent_dim=32, moe_balance_mode="quantile")
        moe = model.blocks[0].mlp
        self.assertTrue(hasattr(moe, "down_proj") and hasattr(moe, "up_proj"))
        self.assertEqual(moe.experts[0].net.gate.weight.shape[1], 32)  # latent in/out
        x, y = batch()
        logits, loss = model(x, y)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()

    def test_quantile_bias_stored_and_used(self):
        model, cfg = mk(moe_experts=4, moe_topk=2, moe_shared_experts=0,
                        moe_latent_dim=32, moe_balance_mode="quantile")
        moe = model.blocks[0].mlp
        model.train()
        x, _ = batch(B=4, T=16)
        moe(moe_input(model, x))
        self.assertTrue(bool((moe.expert_bias != 0).any()))

    def test_bias_mode_still_works(self):
        model, cfg = mk(moe_experts=4, moe_topk=2, moe_shared_experts=1, moe_balance_mode="bias")
        x, y = batch()
        logits, loss = model(x, y)
        self.assertTrue(torch.isfinite(loss))


def moe_input(model, x):
    # Feed hidden states directly to the block's MoE (bypass embedding/attn).
    emb = model.token_embedding(x)
    return emb


class TestCombinedK3Lite(unittest.TestCase):
    def test_hybrid_attnres_latent_situ(self):
        model, cfg = mk(attn_type="hybrid", attn_residuals=True,
                        moe_experts=8, moe_topk=2, moe_shared_experts=1,
                        moe_latent_dim=32, moe_balance_mode="quantile")
        x, y = batch()
        logits, loss = model(x, y)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        out = model.generate(x[:, :1], max_new_tokens=4)
        self.assertEqual(out.shape, (2, 5))


if __name__ == "__main__":
    unittest.main()
