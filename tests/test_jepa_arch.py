"""JEPA latent-prediction auxiliary loss (oxlm/model.py, jepa_* config).

Design: docs/JEPA_RESEARCH_PAPER.md (I-JEPA arXiv:2301.08243 EMA target
encoder + predictor; LLM-JEPA arXiv:2509.14252 CE + lambda * latent loss).
All JEPA options default OFF; the vanilla model is the control.

Needs torch (.venv):  .venv/bin/python -m unittest tests.test_jepa_arch -v
"""
import unittest

import torch
import torch.nn.functional as F

from oxlm.model import GPT, GPTConfig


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
    def test_defaults_off(self):
        cfg = GPTConfig(vocab_size=10)
        self.assertEqual((cfg.jepa_weight, cfg.jepa_horizon, cfg.jepa_loss),
                         (0.0, 4, "smooth_l1"))
        model, _ = mk()
        self.assertIsNone(model.jepa_predictor)
        self.assertIsNone(model.jepa_target_blocks)

    def test_default_loss_is_plain_ce(self):
        model, _ = mk()
        model.eval()
        x, y = batch()
        logits, loss = model(x, y)
        ce = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
        self.assertAlmostEqual(loss.item(), ce.item(), places=6)
        self.assertIsNone(model.last_jepa_loss)

    def test_invalid_configs(self):
        for kw in (dict(jepa_weight=-1.0), dict(jepa_weight=0.5, jepa_horizon=0),
                   dict(jepa_weight=0.5, jepa_momentum=1.0),
                   dict(jepa_weight=0.5, jepa_loss="l1"),
                   dict(jepa_weight=0.5, attn_residuals=True),
                   dict(jepa_weight=0.5, ngram_vocab_size=64)):
            with self.assertRaises(AssertionError, msg=str(kw)):
                mk(**kw)


class TestJEPA(unittest.TestCase):
    def test_shapes_loss_and_backward(self):
        model, _ = mk(jepa_weight=0.5, jepa_horizon=4)
        x, y = batch()
        logits, loss = model(x, y)
        self.assertEqual(logits.shape, (2, 16, 32))
        self.assertTrue(torch.isfinite(loss))
        self.assertIsNotNone(model.last_jepa_loss)
        loss.backward()
        # Predictor and online trunk receive JEPA gradients...
        self.assertIsNotNone(model.jepa_predictor.net[0].weight.grad)
        self.assertGreater(model.jepa_predictor.net[0].weight.grad.abs().sum(), 0)
        self.assertIsNotNone(model.token_embedding.weight.grad)
        # ...target encoder is frozen (EMA only, stop-gradient).
        for p in model._jepa_target_modules_parameters():
            self.assertFalse(p.requires_grad)
            self.assertIsNone(p.grad)

    def test_loss_decomposition(self):
        model, cfg = mk(jepa_weight=0.7, jepa_horizon=3)
        model.eval()
        x, y = batch()
        logits, loss = model(x, y)
        ce = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
        self.assertAlmostEqual(
            loss.item(), (ce + 0.7 * model.last_jepa_loss).item(), places=5)

    def test_no_jepa_loss_without_targets(self):
        model, _ = mk(jepa_weight=1.0)
        x, _ = batch()
        logits, loss = model(x)
        self.assertIsNone(loss)
        self.assertIsNone(model.last_jepa_loss)

    def test_short_sequence_skips_horizon(self):
        model, _ = mk(jepa_weight=1.0, jepa_horizon=8)
        x = torch.randint(0, 32, (1, 8))
        y = torch.randint(0, 32, (1, 8))
        logits, loss = model(x, y)
        self.assertTrue(torch.isfinite(loss))
        self.assertIsNone(model.last_jepa_loss)

    def test_cosine_and_mse_losses(self):
        for kind in ("cosine", "mse"):
            model, _ = mk(jepa_weight=1.0, jepa_loss=kind)
            x, y = batch()
            _, loss = model(x, y)
            self.assertTrue(torch.isfinite(loss), kind)
            self.assertTrue(torch.isfinite(model.last_jepa_loss), kind)
            loss.backward()

    def test_target_hidden_is_causal(self):
        """Target latent at t must not depend on tokens after t."""
        torch.manual_seed(0)
        model, _ = mk(jepa_weight=1.0)
        model.eval()
        x, _ = batch()
        with torch.no_grad():
            h1 = model._jepa_target_hidden(x)
            x2 = x.clone()
            x2[:, -1] = (x2[:, -1] + 1) % 32
            h2 = model._jepa_target_hidden(x2)
        self.assertTrue(torch.allclose(h1[:, :-1], h2[:, :-1], atol=1e-5))

    def test_target_starts_identical_to_online(self):
        """Fresh JEPA model: target encoder == online trunk representations."""
        torch.manual_seed(0)
        model, cfg = mk(jepa_weight=1.0)
        model.eval()
        x, _ = batch()
        with torch.no_grad():
            # Online trunk (plain path: no AttnRes/ngram with JEPA in v1).
            h = model.token_embedding(x) + model.pos_embedding(
                torch.arange(x.shape[1]))
            for block in model.blocks:
                h = block(h)
            online = model.ln_f(h)
            target = model._jepa_target_hidden(x)
        self.assertTrue(torch.allclose(online, target, atol=1e-5))

    def test_ema_update(self):
        model, _ = mk(jepa_weight=1.0)
        with torch.no_grad():
            before = model.jepa_target_embedding.weight.clone()
            # momentum=1 would be rejected by config (must be <1) but the
            # method itself must honour an explicit override: no movement.
            model.update_jepa_target(momentum=1.0)
            self.assertTrue(torch.equal(before, model.jepa_target_embedding.weight))
            # Perturb online, then momentum=0 copies exactly.
            model.token_embedding.weight.add_(1.0)
            model.update_jepa_target(momentum=0.0)
            self.assertTrue(torch.allclose(
                model.jepa_target_embedding.weight,
                model.token_embedding.weight, atol=1e-6))

    def test_ema_update_noop_when_off(self):
        model, _ = mk()
        model.update_jepa_target()  # must not raise

    def test_generate_unchanged(self):
        model, _ = mk(jepa_weight=1.0, jepa_horizon=2)
        out = model.generate(torch.zeros((1, 1), dtype=torch.long), max_new_tokens=5)
        self.assertEqual(out.shape, (1, 6))

    def test_stp_variant(self):
        """STP: no predictor/target encoder; loss on hidden-step directions."""
        model, _ = mk(jepa_weight=0.05, jepa_loss="stp")
        self.assertIsNone(model.jepa_predictor)
        self.assertIsNone(model.jepa_target_blocks)
        model.eval()
        x, y = batch()
        logits, loss = model(x, y)
        ce = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
        self.assertAlmostEqual(
            loss.item(), (ce + 0.05 * model.last_jepa_loss).item(), places=5)
        # 1 - cosine is in [0, 2].
        self.assertGreaterEqual(model.last_jepa_loss.item(), 0.0)
        self.assertLessEqual(model.last_jepa_loss.item(), 2.0)
        loss.backward()
        model.update_jepa_target()  # no-op for STP, must not raise

    def test_combined_with_mtp(self):
        model, _ = mk(jepa_weight=0.5, jepa_horizon=2, mtp_depth=1)
        x, y = batch()
        logits, loss, aux = model(x, y, return_aux=True)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(len(aux), 1)
        self.assertIsNotNone(model.last_jepa_loss)
        loss.backward()


if __name__ == "__main__":
    unittest.main()
