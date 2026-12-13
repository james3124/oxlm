"""DeepSeek-style architecture options (GQA / MLA / MoE / MTP).

Needs torch (.venv):  .venv/bin/python -m unittest tests.test_deepseek_arch -v
All options default OFF in GPTConfig; the vanilla model is the control.
"""
import unittest

import torch
import torch.nn.functional as F

from nexai.model import GPT, GPTConfig, MoE


def mk(vocab=32, **kw):
    cfg = GPTConfig(vocab_size=vocab, block_size=16, n_layer=2, n_head=4,
                    n_embd=64, dropout=0.0, **kw)
    return GPT(cfg), cfg


def batch(vocab=32, B=2, T=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(0, vocab, (B, T), generator=g)
    y = torch.randint(0, vocab, (B, T), generator=g)
    return x, y


class TestBaselineUnchanged(unittest.TestCase):
    def test_defaults(self):
        cfg = GPTConfig(vocab_size=10)
        self.assertEqual((cfg.attn_type, cfg.mtp_depth, cfg.moe_experts), ("mha", 0, 0))
        self.assertEqual(cfg.n_kv_heads, cfg.n_head)


class TestGQA(unittest.TestCase):
    def test_shapes_and_generate(self):
        model, cfg = mk(attn_type="gqa", n_kv_heads=1)
        x, y = batch()
        logits, loss = model(x, y)
        self.assertEqual(logits.shape, (2, 16, 32))
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        out = model.generate(x[:, :1], max_new_tokens=4)
        self.assertEqual(out.shape, (2, 5))

    def test_fewer_kv_params_than_mha(self):
        mha, _ = mk(attn_type="mha")
        gqa, _ = mk(attn_type="gqa", n_kv_heads=1)
        n_mha = sum(p.numel() for p in mha.parameters())
        n_gqa = sum(p.numel() for p in gqa.parameters())
        self.assertLess(n_gqa, n_mha)

    def test_invalid_kv_heads(self):
        with self.assertRaises(AssertionError):
            mk(attn_type="gqa", n_kv_heads=3)  # 4 heads % 3 != 0


class TestMLA(unittest.TestCase):
    def test_shapes_and_loss(self):
        model, cfg = mk(attn_type="mla", kv_latent_dim=16, q_latent_dim=32)
        x, y = batch()
        logits, loss = model(x, y)
        self.assertEqual(logits.shape, (2, 16, 32))
        self.assertTrue(torch.isfinite(loss))
        loss.backward()

    def test_cacheable_state_is_the_latent(self):
        model, cfg = mk(attn_type="mla", kv_latent_dim=16)
        x, _ = batch()
        attn = model.blocks[0].attn
        inp = torch.randn(2, 16, cfg.n_embd)
        q_lat, kv_lat = attn.kv_latents(inp)
        self.assertEqual(kv_lat.shape, (2, 16, 16))       # cache this
        k, v = attn.expand_kv(kv_lat)
        self.assertEqual(k.shape, (2, 4, 16, 16))          # expanded per-head K/V
        # vs full MHA KV state per token: 2 * n_head * head_dim = 128 floats
        self.assertLess(kv_lat.size(-1), 2 * cfg.n_head * (cfg.n_embd // cfg.n_head))

    def test_expand_kv_matches_direct_projection(self):
        model, cfg = mk(attn_type="mla", kv_latent_dim=16)
        attn = model.blocks[0].attn
        inp = torch.randn(1, 8, cfg.n_embd)
        _, kv_lat = attn.kv_latents(inp)
        k, v = attn.expand_kv(kv_lat)
        k_manual = attn.k_up(kv_lat).view(1, 8, cfg.n_head, attn.head_dim).transpose(1, 2)
        self.assertTrue(torch.allclose(k, k_manual))

    def test_generate(self):
        model, cfg = mk(attn_type="mla")
        out = model.generate(torch.zeros((1, 1), dtype=torch.long), max_new_tokens=5)
        self.assertEqual(out.shape, (1, 6))


class TestMoE(unittest.TestCase):
    def test_shapes_loss_generate(self):
        model, cfg = mk(moe_experts=4, moe_topk=2, moe_shared_experts=1)
        x, y = batch()
        logits, loss = model(x, y)
        self.assertEqual(logits.shape, (2, 16, 32))
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        out = model.generate(x[:, :1], max_new_tokens=4)
        self.assertEqual(out.shape, (2, 5))

    def test_bias_balancing_rotates_experts(self):
        """Zero router weights -> scores are bias-only; the aux-loss-free
        bias nudges must rotate selections so every expert gets picked."""
        cfg = GPTConfig(vocab_size=32, block_size=16, n_layer=1, n_head=4,
                        n_embd=32, dropout=0.0, moe_experts=4, moe_topk=2,
                        moe_shared_experts=0, moe_balance_gamma=0.05)
        moe = MoE(cfg)
        with torch.no_grad():
            moe.router.weight.zero_()
        moe.train()
        cumulative = torch.zeros(4, dtype=torch.long)
        x = torch.randn(8, 16, 32)
        for _ in range(30):
            moe(x)
            cumulative += moe.last_expert_counts
        self.assertTrue((cumulative > 0).all(), cumulative.tolist())

    def test_shared_expert_always_active(self):
        cfg = GPTConfig(vocab_size=32, block_size=16, n_layer=1, n_head=4,
                        n_embd=32, dropout=0.0, moe_experts=4, moe_topk=1,
                        moe_shared_experts=1)
        torch.manual_seed(0)
        moe = MoE(cfg)
        moe.eval()
        x = torch.randn(2, 8, 32)
        out = moe(x)
        manual = moe.shared_experts[0](x.view(-1, 32))
        # Output is shared + routed contribution, so it differs from shared
        # alone, but with routed experts zeroed it must equal shared alone.
        with torch.no_grad():
            for p in moe.experts.parameters():
                p.zero_()
        out2 = moe(x).view(-1, 32)
        self.assertTrue(torch.allclose(out2, manual, atol=1e-5))


class TestMTP(unittest.TestCase):
    def test_loss_decomposition(self):
        model, cfg = mk(mtp_depth=1, mtp_weight=0.3)
        model.eval()
        x = torch.randint(0, 32, (2, 16))
        y = torch.randint(0, 32, (2, 16))
        logits, loss, aux = model(x, y, return_aux=True)
        main = F.cross_entropy(logits.view(-1, 32), y.view(-1))
        aux_loss = F.cross_entropy(aux[0][:, :-1].reshape(-1, 32),
                                   torch.cat([x, y[:, -1:]], 1)[:, 2:].reshape(-1))
        self.assertAlmostEqual(loss.item(), (main + 0.3 * aux_loss).item(), places=5)

    def test_depth2_shapes(self):
        model, cfg = mk(mtp_depth=2)
        x, y = batch()
        logits, loss, aux = model(x, y, return_aux=True)
        self.assertEqual(len(aux), 2)
        for a in aux:
            self.assertEqual(a.shape, (2, 16, 32))
        self.assertTrue(torch.isfinite(loss))

    def test_no_aux_when_targets_missing(self):
        model, cfg = mk(mtp_depth=2)
        x, _ = batch()
        logits, loss, aux = model(x, return_aux=True)
        self.assertIsNone(loss)
        self.assertEqual(aux, [])

    def test_causality_depth1(self):
        """Aux (t+2) logits at position t must not depend on tokens after t+1."""
        torch.manual_seed(0)
        model, cfg = mk(mtp_depth=1)
        model.eval()
        x, y = batch()
        with torch.no_grad():
            _, _, aux1 = model(x, y, return_aux=True)
            x2 = x.clone(); y2 = y.clone()
            x2[:, -1] = (x2[:, -1] + 1) % 32
            y2[:, -1] = (y2[:, -1] + 1) % 32
            _, _, aux2 = model(x2, y2, return_aux=True)
        self.assertTrue(torch.allclose(aux1[0][:, :-2], aux2[0][:, :-2], atol=1e-5))

    def test_generate_unchanged(self):
        model, cfg = mk(mtp_depth=2)
        out = model.generate(torch.zeros((1, 1), dtype=torch.long), max_new_tokens=5)
        self.assertEqual(out.shape, (1, 6))


class TestSSA(unittest.TestCase):
    def test_shapes_loss_generate(self):
        model, cfg = mk(attn_type="ssa", ssa_block_size=4, ssa_topk_blocks=2,
                        ssa_local_window=8, ssa_sinks=2)
        x, y = batch()
        logits, loss = model(x, y)
        self.assertEqual(logits.shape, (2, 16, 32))
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        out = model.generate(x[:, :1], max_new_tokens=4)
        self.assertEqual(out.shape, (2, 5))

    def test_mask_is_causal_sparse_and_self_attending(self):
        model, cfg = mk(attn_type="ssa", ssa_block_size=4, ssa_topk_blocks=1,
                        ssa_local_window=3, ssa_sinks=2)
        model.eval()
        attn = model.blocks[0].attn
        x = torch.randn(1, 16, cfg.n_embd)
        # Build q/k exactly as forward does for the (non-MLA) path.
        B, T = 1, 16
        q = attn.q_proj(x).view(B, T, attn.n_head, attn.head_dim).transpose(1, 2)
        kv = attn.kv_proj(x).chunk(2, dim=-1)
        k = kv[0].view(B, T, attn.n_kv, attn.head_dim).transpose(1, 2)
        mask = attn._ssa_allowed_mask(q, k)
        self.assertEqual(mask.shape, (1, cfg.n_head, 16, 16))
        pos = torch.arange(16)
        causal = pos[None, :] <= pos[:, None]
        self.assertTrue((~mask[0, 0] | causal).all())          # nothing attends to future
        self.assertTrue(mask[0, 0].diagonal().all())           # self always allowed (local)
        self.assertTrue(mask[0, 0, 1:, :2].all())              # sinks visible to all later queries
        self.assertFalse(bool(mask[0, 0, 0, 1]))               # ...but query 0 cannot see the future
        counts = mask[0, 0].sum(-1)
        # Upper bound: sinks(2) + window(3) + top1 block(4), overlaps aside.
        self.assertTrue((counts <= 2 + 3 + 4).all(), counts.tolist())

    def test_content_selection_picks_matching_block(self):
        # 1 head, identity Q/K/V: block0 = e0 tokens, block1 = e1 tokens,
        # query at last position = e0 -> block0 must be selected, block1 not.
        cfg = GPTConfig(vocab_size=32, block_size=16, n_layer=1, n_head=1,
                        n_embd=16, dropout=0.0, attn_type="ssa",
                        ssa_block_size=4, ssa_topk_blocks=1,
                        ssa_local_window=1, ssa_sinks=0)
        model = GPT(cfg).eval()
        attn = model.blocks[0].attn
        eye = torch.eye(16)
        with torch.no_grad():
            attn.q_proj.weight.copy_(eye)
            attn.kv_proj.weight.copy_(torch.cat([eye, eye], 0))
        x = torch.zeros(1, 16, 16)
        x[0, 0:4] = eye[0] * 10      # block 0: e0
        x[0, 4:8] = eye[1] * 10      # block 1: e1
        x[0, 8:12] = eye[2] * 10     # block 2: e2
        x[0, 12:16] = eye[3] * 10    # block 3 (current block at t=15): e3 keys...
        x[0, 15] = eye[0] * 10       # ...but the query itself matches block 0
        q = attn.q_proj(x).view(1, 16, 1, 16).transpose(1, 2)
        kv = attn.kv_proj(x).chunk(2, dim=-1)
        k = kv[0].view(1, 16, 1, 16).transpose(1, 2)
        mask = attn._ssa_allowed_mask(q, k)
        self.assertTrue(mask[0, 0, 15, 0:4].all())    # matching block selected
        self.assertFalse(mask[0, 0, 15, 4:8].any())   # non-matching block not selected
        self.assertTrue(mask[0, 0, 15, 15])           # self via local window

    def test_dense_equivalence_when_window_covers_all(self):
        # local_window >= T makes SSA attend to everything causal == dense.
        torch.manual_seed(0)
        ssa, cfg = mk(attn_type="ssa", ssa_block_size=4, ssa_topk_blocks=1,
                      ssa_local_window=64, ssa_sinks=0)
        dense, _ = mk(attn_type="mha")
        dense.load_state_dict(ssa.state_dict(), strict=True)
        ssa.eval(); dense.eval()
        x, _ = batch()
        with torch.no_grad():
            a, _ = ssa(x)
            b, _ = dense(x)
        self.assertTrue(torch.allclose(a, b, atol=1e-5))

    def test_causality_end_to_end(self):
        torch.manual_seed(0)
        model, cfg = mk(attn_type="ssa", ssa_block_size=4, ssa_topk_blocks=2,
                        ssa_local_window=4, ssa_sinks=1)
        model.eval()
        x, _ = batch()
        x2 = x.clone(); x2[:, -1] = (x2[:, -1] + 1) % 32
        with torch.no_grad():
            l1, _ = model(x)
            l2, _ = model(x2)
        self.assertTrue(torch.allclose(l1[:, :-1], l2[:, :-1], atol=1e-5))


class TestCombined(unittest.TestCase):
    def test_gqa_moe_mtp_together(self):
        model, cfg = mk(attn_type="gqa", n_kv_heads=2, moe_experts=4,
                        moe_topk=2, mtp_depth=1)
        x, y = batch()
        logits, loss = model(x, y)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        n = sum(p.numel() for p in model.parameters())
        self.assertGreater(n, 0)


if __name__ == "__main__":
    unittest.main()
