"""Phase 5 scaling features: distributed info, checkpoint/resume, grad ckpt, HF export mapping.

CPU-light (no torchrun/GPU needed):  .venv/bin/python -m unittest tests.test_phase5 -v
"""
import sys
import tempfile
import unittest
from pathlib import Path

import torch

sys.path.insert(0, "scripts")
from oxlm.model import GPT, GPTConfig
from oxlm.tokenizer_char import CharTokenizer
from oxlm.train import distributed_info, save_checkpoint, strip_state_prefixes
from export_hf import build_hf_state_dict

MODERN = dict(norm_type="rms", pos_type="rope", mlp_type="swiglu")


def mk(vocab=32, **kw):
    cfg = GPTConfig(vocab_size=vocab, block_size=16, n_layer=2, n_head=4,
                    n_embd=64, dropout=0.0, **kw)
    return GPT(cfg), cfg


class TestDistributedInfo(unittest.TestCase):
    def test_defaults(self):
        self.assertEqual(distributed_info({}),
                         {"world_size": 1, "rank": 0, "local_rank": 0, "is_main": True})

    def test_torchrun_env(self):
        d = distributed_info({"WORLD_SIZE": "4", "RANK": "2", "LOCAL_RANK": "2"})
        self.assertEqual(d, {"world_size": 4, "rank": 2, "local_rank": 2, "is_main": False})


class TestStripPrefixes(unittest.TestCase):
    def test_strips_ddp_and_compile_prefixes(self):
        sd = {"module._orig_mod.blocks.0.ln1.weight": 1, "model.weight": 2}
        self.assertEqual(set(strip_state_prefixes(sd)), {"blocks.0.ln1.weight", "model.weight"})


class TestCheckpointResume(unittest.TestCase):
    def test_save_load_roundtrip(self):
        model, cfg = mk(**MODERN)
        tok = CharTokenizer("hello world")
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        scaler = torch.amp.GradScaler("cpu", enabled=False)
        x = torch.randint(0, 32, (2, 16))
        _, loss = model(x, x)
        scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        with tempfile.TemporaryDirectory() as d:
            path = str(Path(d) / "ck.pt")
            save_checkpoint(path, model, opt, scaler, cfg, tok, step=7, best_val=3.25)
            ck = torch.load(path, map_location="cpu", weights_only=False)
            self.assertEqual(ck["step"], 7)
            self.assertEqual(ck["best_val"], 3.25)
            self.assertIsNotNone(ck["optimizer_state"])
            model2, _ = mk(**MODERN)
            missing, unexpected = model2.load_state_dict(ck["model_state"], strict=False)
            self.assertEqual(missing, [])
            for (k1, v1), (k2, v2) in zip(sorted(model.state_dict().items()),
                                         sorted(model2.state_dict().items())):
                self.assertTrue(torch.equal(v1, v2), k1)


class TestGradCheckpoint(unittest.TestCase):
    def test_outputs_match_without_grad_ckpt_in_eval(self):
        torch.manual_seed(0)
        model, cfg = mk(**MODERN)
        model.eval()
        x = torch.randint(0, 32, (2, 16))
        with torch.no_grad():
            a, _ = model(x)
            model.enable_gradient_checkpointing()
            b, _ = model(x)
        self.assertTrue(torch.allclose(a, b, atol=1e-5))

    def test_backward_flows_with_grad_ckpt(self):
        model, cfg = mk(**MODERN)
        model.train()
        model.enable_gradient_checkpointing()
        x = torch.randint(0, 32, (2, 16))
        _, loss = model(x, x)
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        self.assertTrue(grads and all(torch.isfinite(g).all() for g in grads))


class TestHFExportMapping(unittest.TestCase):
    def test_modern_config_maps(self):
        model, cfg = mk(attn_type="gqa", n_kv_heads=2, **MODERN)
        out = build_hf_state_dict(model)
        for key in ["model.embed_tokens.weight", "model.norm.weight",
                    "model.layers.0.self_attn.q_proj.weight",
                    "model.layers.0.self_attn.k_proj.weight",
                    "model.layers.0.self_attn.v_proj.weight",
                    "model.layers.0.self_attn.o_proj.weight",
                    "model.layers.0.mlp.gate_proj.weight",
                    "model.layers.0.mlp.up_proj.weight",
                    "model.layers.0.mlp.down_proj.weight",
                    "model.layers.1.input_layernorm.weight"]:
            self.assertIn(key, out)
        # GQA: k/v projections are half the Q width (2 KV heads vs 4 Q heads)
        self.assertEqual(out["model.layers.0.self_attn.k_proj.weight"].shape[0],
                         out["model.layers.0.self_attn.q_proj.weight"].shape[0] // 2)

    def test_legacy_config_rejected(self):
        model, cfg = mk()  # layer/learned/gelu defaults
        with self.assertRaises(ValueError):
            build_hf_state_dict(model)

    def test_mla_rejected(self):
        model, cfg = mk(attn_type="mla", **MODERN)
        with self.assertRaises(ValueError):
            build_hf_state_dict(model)


if __name__ == "__main__":
    unittest.main()
