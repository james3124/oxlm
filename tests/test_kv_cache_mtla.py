"""KV-cache / RoPE-offset / MTLA / SIGReg-on-KV tests (Python model).

- Cached step-by-step decode must match full-forward logits exactly (same
  model instance, eval mode, dropout=0).
- MTLA training forward (stride-aware mask over cumulative partial merges)
  must match token-by-token cached decode (the paper's train/inference
  consistency requirement).
- SIGReg-on-KV (arXiv:2607.17019): off by default (baseline unchanged);
  when on, loss decomposes as CE + weight * sigreg and gradients reach kv_proj.
"""
import unittest

import torch
import torch.nn.functional as F

from oxlm.model import GPT, GPTConfig


def mk(seed=0, vocab=32, **kw):
    torch.manual_seed(seed)
    base = dict(vocab_size=vocab, block_size=64, n_layer=2, n_head=4,
                n_embd=64, dropout=0.0)
    base.update(kw)
    cfg = GPTConfig(**base)
    m = GPT(cfg)
    m.eval()
    return m, cfg


def cached_logits(model, ids):
    """Token-by-token cached decode; returns (T, vocab) logits per position."""
    outs = []
    cache = None
    for t in range(ids.shape[1]):
        logits, _, cache = model(ids[:, t:t + 1], kv_cache=cache,
                                 position_offset=t, return_kv=True)
        outs.append(logits[:, -1])
    return torch.cat(outs, dim=0), cache


class TestKVCacheParity(unittest.TestCase):
    def test_rope_offset_chunked_matches_full(self):
        model, _ = mk(attn_type="mha", pos_type="rope")
        ids = torch.randint(0, 32, (1, 9))
        with torch.no_grad():
            full, _ = model(ids)
            first, _loss, cache = model(ids[:, :4], return_kv=True)
            rest, _, cache = model(ids[:, 4:], kv_cache=cache,
                                   position_offset=4, return_kv=True)
        self.assertTrue(torch.allclose(first, full[:, :4], atol=1e-5))
        self.assertTrue(torch.allclose(rest, full[:, 4:], atol=1e-5))

    def test_mha_cached_decode_matches_full_logits(self):
        model, _ = mk(attn_type="mha", pos_type="rope")
        ids = torch.randint(0, 32, (1, 11))
        with torch.no_grad():
            full, _ = model(ids)
            step, cache = cached_logits(model, ids)
        self.assertTrue(torch.allclose(step, full[0], atol=1e-5))
        self.assertEqual(cache[0][0].shape[2], 11)  # cached seq len grows

    def test_gqa_cache_matches_full(self):
        model, _ = mk(attn_type="gqa", n_kv_heads=2, pos_type="rope")
        ids = torch.randint(0, 32, (1, 10))
        with torch.no_grad():
            full, _ = model(ids)
            step, cache = cached_logits(model, ids)
        self.assertTrue(torch.allclose(step, full[0], atol=1e-5))
        # GQA cache stores the small per-group heads, not expanded heads.
        self.assertEqual(cache[0][0].shape[1], 2)

    def test_mla_latent_cache_matches_full_and_is_small(self):
        model, cfg = mk(attn_type="mla", pos_type="learned")
        ids = torch.randint(0, 32, (1, 10))
        with torch.no_grad():
            full, _ = model(ids)
            step, cache = cached_logits(model, ids)
        self.assertTrue(torch.allclose(step, full[0], atol=1e-5))
        # Cache holds latents: last dim = kv_latent_dim (head_dim default 16),
        # not the expanded 2*n_head*head_dim.
        self.assertEqual(cache[0].shape, (1, 10, cfg.kv_latent_dim))

    def test_learned_pos_cache_matches_full(self):
        model, _ = mk(attn_type="mha", pos_type="learned")
        ids = torch.randint(0, 32, (1, 8))
        with torch.no_grad():
            full, _ = model(ids)
            step, _cache = cached_logits(model, ids)
        self.assertTrue(torch.allclose(step, full[0], atol=1e-5))

    def test_generate_cached_matches_generate_greedy(self):
        model, _ = mk(attn_type="gqa", n_kv_heads=2, pos_type="rope")
        prompt = torch.randint(0, 32, (1, 3))
        with torch.no_grad():
            a = model.generate(prompt.clone(), max_new_tokens=12, top_k=1)
            b = model.generate_cached(prompt.clone(), max_new_tokens=12, top_k=1)
        self.assertTrue(torch.equal(a, b))

    def test_generate_cached_respects_block_size(self):
        model, cfg = mk(attn_type="mha", pos_type="rope", block_size=8)
        prompt = torch.randint(0, 32, (1, 3))
        with torch.no_grad():
            out = model.generate_cached(prompt, max_new_tokens=50, top_k=1)
        self.assertLessEqual(out.shape[1], cfg.block_size)

    def test_cache_unsupported_attn_raises(self):
        for at in ("ssa", "dsa", "hybrid"):
            model, _ = mk(attn_type=at, pos_type="learned")
            with self.assertRaises(ValueError):
                model.generate_cached(torch.zeros((1, 2), dtype=torch.long),
                                      max_new_tokens=2)


class TestMTLA(unittest.TestCase):
    def test_mtla_train_matches_cached_decode(self):
        model, _ = mk(attn_type="mla", pos_type="learned", mtla_stride=2)
        ids = torch.randint(0, 32, (1, 9))
        with torch.no_grad():
            full, _ = model(ids)  # parallel stride-aware-mask path
            step, _cache = cached_logits(model, ids)  # incremental merged cache
        self.assertTrue(torch.allclose(step, full[0], atol=1e-5),
                        msg=f"max diff {(step - full[0]).abs().max()}")

    def test_mtla_cache_compresses_temporal_dim(self):
        model, cfg = mk(attn_type="mla", pos_type="learned", mtla_stride=2)
        ids = torch.randint(0, 32, (1, 8))
        with torch.no_grad():
            _step, cache = cached_logits(model, ids)
        self.assertEqual(cache[0].shape[1], 4)  # ceil(8/2) merged latents
        self.assertEqual(cache[0].shape[2], cfg.kv_latent_dim)

    def test_mtla_stride3_train_decode_parity(self):
        model, _ = mk(attn_type="mla", pos_type="learned", mtla_stride=3)
        ids = torch.randint(0, 32, (1, 10))  # ragged final chunk
        with torch.no_grad():
            full, _ = model(ids)
            step, cache = cached_logits(model, ids)
        self.assertTrue(torch.allclose(step, full[0], atol=1e-5))
        self.assertEqual(cache[0].shape[1], 4)  # ceil(10/3)

    def test_mtla_generate_cached_greedy(self):
        model, _ = mk(attn_type="mla", pos_type="learned", mtla_stride=2)
        prompt = torch.randint(0, 32, (1, 3))
        with torch.no_grad():
            a = model.generate(prompt.clone(), max_new_tokens=10, top_k=1)
            b = model.generate_cached(prompt.clone(), max_new_tokens=10, top_k=1)
        self.assertTrue(torch.equal(a, b))

    def test_mtla_config_validation(self):
        with self.assertRaises(AssertionError):
            GPTConfig(vocab_size=32, attn_type="mha", mtla_stride=2)
        with self.assertRaises(AssertionError):
            GPTConfig(vocab_size=32, attn_type="mla", pos_type="rope",
                      mtla_stride=2, n_embd=64, n_head=4)
        with self.assertRaises(AssertionError):
            GPTConfig(vocab_size=32, attn_type="mla", mtla_stride=0)


class TestSIGRegKV(unittest.TestCase):
    def test_off_by_default_baseline_unchanged(self):
        model, _ = mk(attn_type="mha", pos_type="rope")
        ids = torch.randint(0, 32, (2, 16))
        model.train()
        logits, loss = model(ids, ids)
        ce = F.cross_entropy(logits.view(-1, logits.size(-1)), ids.view(-1))
        self.assertIsNone(model.last_sigreg_kv_loss)
        self.assertTrue(torch.allclose(loss, ce))

    def test_on_loss_decomposition_and_gradient(self):
        model, cfg = mk(attn_type="mha", pos_type="rope",
                        sigreg_kv_weight=0.1, sigreg_kv_projections=16)
        ids = torch.randint(0, 32, (2, 16))
        model.train()
        logits, loss = model(ids, ids)
        ce = F.cross_entropy(logits.view(-1, logits.size(-1)), ids.view(-1))
        sig = model.last_sigreg_kv_loss
        self.assertIsNotNone(sig)
        self.assertTrue(torch.isfinite(sig) and sig.item() >= 0)
        self.assertTrue(torch.allclose(loss, ce + cfg.sigreg_kv_weight * sig, atol=1e-6))
        loss.backward()
        g = model.blocks[0].attn.kv_proj.weight.grad
        self.assertIsNotNone(g)
        self.assertGreater(g.norm().item(), 0.0)

    def test_on_mla_uses_latent(self):
        model, _ = mk(attn_type="mla", pos_type="learned",
                      sigreg_kv_weight=0.1, sigreg_kv_projections=16)
        ids = torch.randint(0, 32, (2, 12))
        model.train()
        _logits, loss = model(ids, ids)
        self.assertIsNotNone(model.last_sigreg_kv_loss)
        self.assertTrue(torch.isfinite(loss))

    def test_config_validation(self):
        with self.assertRaises(AssertionError):
            GPTConfig(vocab_size=32, sigreg_kv_weight=-0.1)
        with self.assertRaises(AssertionError):
            GPTConfig(vocab_size=32, sigreg_kv_projections=0)


class TestCLA(unittest.TestCase):
    """Cross-Layer Attention (arXiv:2405.12981): layer groups share one KV
    projection's activations; only leaders own kv_proj / cache entries."""

    def test_leader_pattern_and_param_sharing(self):
        model, _ = mk(attn_type="gqa", n_kv_heads=1, pos_type="rope",
                      cla_factor=2, n_layer=4)
        leaders = [i for i, b in enumerate(model.blocks) if b.attn.cla_leader]
        self.assertEqual(leaders, [0, 2])
        self.assertTrue(hasattr(model.blocks[0].attn, "kv_proj"))
        self.assertFalse(hasattr(model.blocks[1].attn, "kv_proj"))
        # Remainder rule (paper Fig. 2): first group takes the remainder.
        m2, _ = mk(attn_type="mha", pos_type="rope", cla_factor=3, n_layer=10)
        leaders2 = [i for i, b in enumerate(m2.blocks) if b.attn.cla_leader]
        self.assertEqual(leaders2, [0, 1, 4, 7])

    def test_follower_reuses_leader_kv(self):
        model, _ = mk(attn_type="mha", pos_type="rope", cla_factor=2, n_layer=2)
        x = torch.randn(1, 6, 64)
        leader, follower = model.blocks[0].attn, model.blocks[1].attn
        with torch.no_grad():
            _y0, kv = leader(x, return_kv=True)
            y1 = follower(x, shared_kv=kv)
            q = follower.q_proj(x).view(1, 6, follower.n_head, follower.head_dim).transpose(1, 2)
            q = follower._apply_rope(q, 0)
            k, v = kv
            ym = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            ym = follower.proj(ym.transpose(1, 2).contiguous().view(1, 6, 64))
        self.assertTrue(torch.allclose(y1, ym, atol=1e-5))

    def test_cached_decode_matches_full(self):
        model, _ = mk(attn_type="gqa", n_kv_heads=2, pos_type="rope",
                      cla_factor=2, n_layer=4)
        ids = torch.randint(0, 32, (1, 10))
        with torch.no_grad():
            full, _ = model(ids)
            step, cache = cached_logits(model, ids)
        self.assertTrue(torch.allclose(step, full[0], atol=1e-5))
        # Group leaders share one cache object per group.
        self.assertIs(cache[0], cache[1])
        self.assertIs(cache[2], cache[3])

    def test_generate_cached_greedy_parity(self):
        model, _ = mk(attn_type="mha", pos_type="rope", cla_factor=2, n_layer=4)
        prompt = torch.randint(0, 32, (1, 3))
        with torch.no_grad():
            a = model.generate(prompt.clone(), max_new_tokens=10, top_k=1)
            b = model.generate_cached(prompt.clone(), max_new_tokens=10, top_k=1)
        self.assertTrue(torch.equal(a, b))

    def test_backward_reaches_leader_kv(self):
        model, _ = mk(attn_type="mha", pos_type="rope", cla_factor=2, n_layer=4)
        ids = torch.randint(0, 32, (2, 12))
        model.train()
        _logits, loss = model(ids, ids)
        loss.backward()
        g0 = model.blocks[0].attn.kv_proj.weight.grad
        self.assertIsNotNone(g0)
        self.assertGreater(g0.norm().item(), 0.0)

    def test_sigreg_with_cla(self):
        model, _ = mk(attn_type="mha", pos_type="rope", cla_factor=2, n_layer=4,
                      sigreg_kv_weight=0.1, sigreg_kv_projections=16)
        ids = torch.randint(0, 32, (2, 12))
        model.train()
        _logits, loss = model(ids, ids)
        self.assertIsNotNone(model.last_sigreg_kv_loss)
        self.assertTrue(torch.isfinite(loss))

    def test_config_validation(self):
        with self.assertRaises(AssertionError):
            GPTConfig(vocab_size=32, attn_type="mla", cla_factor=2)
        with self.assertRaises(AssertionError):
            GPTConfig(vocab_size=32, attn_type="ssa", cla_factor=2)
        with self.assertRaises(AssertionError):
            GPTConfig(vocab_size=32, attn_type="mha", cla_factor=0)
        with self.assertRaises(AssertionError):
            GPTConfig(vocab_size=32, attn_type="mha", cla_factor=2,
                      attn_residuals=True)

    def test_hf_export_rejected(self):
        import sys
        sys.path.insert(0, "scripts")
        from export_hf import build_hf_state_dict
        model, _ = mk(attn_type="gqa", n_kv_heads=2, pos_type="rope",
                      norm_type="rms", mlp_type="swiglu", cla_factor=2, n_layer=2)
        with self.assertRaises(ValueError) as cm:
            build_hf_state_dict(model)
        self.assertIn("Cross-Layer", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
