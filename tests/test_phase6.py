"""Phase 6: SFT rendering/labels, rejection scoring helpers, GRPO core math.

Needs torch (.venv):  .venv/bin/python -m unittest tests.test_phase6 -v
(rustc scoring test auto-skips when rustc is unavailable.)
"""
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import torch

sys.path.insert(0, "scripts")
from oxlm.model import GPT, GPTConfig
from oxlm.sft import build_example, load_examples, normalize_example, train_sft
from oxlm.tokenizer_bpe import BPETokenizer
from grpo_train import (clipped_surrogate_loss, completion_logprob, group_advantages,
                        length_penalized_rewards, problem_sampling_weights)
from rejection_sample import build_program, extract_completion, score_program, select_kept
from distill_on_policy import distillation_loss, pick_teacher, train_distill


def tiny_tok():
    text = ("pub fn clamp_score(value: i32) -> i32 { value } fn main() { println!(\"hi\"); }\n" * 30)
    # 800 = 256 bytes + 288 merges + 256 reserved specials (400 would leave
    # a negative merge budget -> pure byte tokenizer -> examples > block_size)
    return BPETokenizer.train(text, vocab_size=800, verbose=False)


def tiny_model(tok):
    cfg = GPTConfig(vocab_size=tok.vocab_size, block_size=256, n_layer=2, n_head=4,
                    n_embd=64, dropout=0.0, norm_type="rms", pos_type="rope", mlp_type="swiglu")
    return GPT(cfg), cfg


class TestSftRendering(unittest.TestCase):
    def test_labels_mask_prompt_only(self):
        tok = tiny_tok()
        ex = {"system": "Be precise.", "user": "Write clamp_score.", "assistant": "pub fn clamp_score(value: i32) -> i32 { value }"}
        built = build_example(ex, tok)
        self.assertIsNotNone(built)
        masked = built["labels"][:built["prompt_len"]]
        trained = built["labels"][built["prompt_len"]:]
        self.assertTrue(all(t == -100 for t in masked))
        self.assertTrue(all(t != -100 for t in trained))
        self.assertEqual(built["input_ids"][:built["prompt_len"]],
                         tok.encode("<|bos|><|system|>\nBe precise.<|endoftext|>\n<|user|>\nWrite clamp_score.<|endoftext|>\n<|assistant|>\n",
                                    allowed_special=True))

    def test_reasoning_wrapped_in_think(self):
        tok = tiny_tok()
        ex = {"user": "q", "assistant": "the answer", "reasoning": "because reasons"}
        built = build_example(ex, tok, include_reasoning=True)
        text = tok.decode(built["input_ids"])
        self.assertIn("<think>\nbecause reasons\n</think>\nthe answer", text)
        built2 = build_example(ex, tok, include_reasoning=False)
        self.assertNotIn("because reasons", tok.decode(built2["input_ids"]))

    def test_normalize_shapes(self):
        a = normalize_example({"prompt": "p", "response": "r", "reasoning": "th"})
        self.assertEqual(a, {"system": "", "user": "p", "assistant": "r", "reasoning": "th", "mode": None})
        b = normalize_example({"messages": [
            {"role": "system", "content": "s"}, {"role": "user", "content": "u"},
            {"role": "assistant", "content": "a"}]})
        self.assertEqual(b["user"], "u")
        self.assertIsNone(normalize_example({"prompt": "", "response": ""}))

    def test_too_long_skipped(self):
        tok = tiny_tok()
        ex = {"user": "word " * 500, "assistant": "response " * 500}
        self.assertIsNone(build_example(ex, tok, max_len=64))


class TestSftTrainingSmoke(unittest.TestCase):
    def test_train_sft_two_steps_and_checkpoint(self):
        tok = tiny_tok()
        model, _ = tiny_model(tok)
        examples = [{"user": f"Write fn number {i}.", "assistant": "pub fn clamp_score(value: i32) -> i32 { value }"}
                    for i in range(4)]
        with tempfile.TemporaryDirectory() as d:
            out = str(Path(d) / "sft.pt")
            hist = train_sft(model, tok, examples, out_path=out, epochs=1,
                             max_steps=2, batch_size=2, lr=1e-3, verbose=False)
            self.assertEqual(hist["steps"], 2)
            self.assertTrue(Path(out).exists())
            ck = torch.load(out, map_location="cpu", weights_only=False)
            self.assertEqual(ck["step"], 2)
            self.assertEqual(ck["tokenizer"]["type"], "byte-level-bpe")


class TestRejectionHelpers(unittest.TestCase):
    def test_extract_fenced_rust(self):
        raw = "Here:\n```rust\nfn x() -> i32 { 1 }\n```\ntrailing junk"
        self.assertEqual(extract_completion(raw), "fn x() -> i32 { 1 }")

    def test_build_program_splices_body(self):
        prompt = "pub fn clamp_score(value: i32) -> i32 {\n    todo!()\n}\n"
        prog = build_program(prompt, "value", "assert_eq!(clamp_score(3), 3);")
        self.assertIn("fn main()", prog)
        self.assertIn("assert_eq!(clamp_score(3), 3);", prog)
        self.assertNotIn("todo!()", prog)

    @unittest.skipUnless(shutil.which("rustc"), "rustc not available")
    def test_score_program_pass_and_fail(self):
        good = build_program(
            "pub fn clamp_score(value: i32) -> i32 {\n    todo!()\n}\n",
            "value\n}", "assert_eq!(clamp_score(3), 3);")
        ok, why = score_program(good)
        self.assertTrue(ok, why)
        bad = build_program(
            "pub fn clamp_score(value: i32) -> i32 {\n    todo!()\n}\n",
            "value + 1\n}", "assert_eq!(clamp_score(3), 3);")
        ok2, _ = score_program(bad)
        self.assertFalse(ok2)


class TestGRPOCore(unittest.TestCase):
    def test_group_advantages(self):
        adv = group_advantages([1.0, 0.0, 1.0, 0.0])
        self.assertEqual(float(adv.mean()), 0.0)
        self.assertGreater(float(adv[0]), 0)
        self.assertLess(float(adv[1]), 0)
        same = group_advantages([1.0, 1.0, 1.0])
        self.assertTrue(torch.allclose(same, torch.zeros(3)))

    def test_clipped_loss_at_ratio_one(self):
        logp = torch.tensor([-2.0, -3.0], requires_grad=False)
        adv = torch.tensor([1.0, -1.0])
        loss = clipped_surrogate_loss(logp, logp.clone(), adv, clip_eps=0.2)
        self.assertAlmostEqual(float(loss), float(-(adv.mean())), places=6)

    def test_token_weighted_loss(self):
        logp = torch.tensor([-2.0, -3.0])
        adv = torch.tensor([1.0, -1.0])
        loss = clipped_surrogate_loss(logp, logp.clone(), adv, lengths=torch.tensor([10.0, 1.0]))
        self.assertAlmostEqual(float(loss), -9 / 11, places=6)

    def test_completion_logprob_finite(self):
        tok = tiny_tok()
        model, _ = tiny_model(tok)
        model.eval()
        lp = completion_logprob(model, tok, "pub fn clamp_score(value: i32) -> i32 {", " value }", "cpu")
        self.assertTrue(torch.isfinite(lp))
        self.assertLess(float(lp), 0.0)


class TestThinkingModeFusion(unittest.TestCase):
    def test_think_mode_flag_and_block(self):
        tok = tiny_tok()
        ex = {"user": "Write clamp.", "assistant": "the code", "reasoning": "because", "mode": "think"}
        built = build_example(ex, tok)
        text = tok.decode(built["input_ids"])
        self.assertIn("Write clamp. /think", text)
        self.assertIn("<think>\nbecause\n</think>\nthe code", text)

    def test_no_think_mode_empty_block(self):
        tok = tiny_tok()
        ex = {"user": "Write clamp.", "assistant": "the code", "mode": "no_think"}
        built = build_example(ex, tok)
        text = tok.decode(built["input_ids"])
        self.assertIn("Write clamp. /no_think", text)
        self.assertIn("<think>\n\n</think>\nthe code", text)


class TestRejectionShortest(unittest.TestCase):
    def test_select_kept(self):
        passes = ["longer passing completion here", "short one", "mid length pass"]
        self.assertEqual(select_kept(passes, keep_shortest=True), ["short one"])
        self.assertEqual(select_kept(passes), passes)
        self.assertEqual(select_kept([], keep_shortest=True), [])


class TestGRPOShaping(unittest.TestCase):
    def test_length_penalty(self):
        r = length_penalized_rewards([1.0, 1.0, 0.0], [10, 100, 100], penalty=0.5)
        self.assertAlmostEqual(r[0], 1.25)   # shortest correct: +0.25
        self.assertAlmostEqual(r[1], 0.75)   # longest correct: -0.25
        self.assertAlmostEqual(r[2], -0.25)  # longest wrong: min(0, bonus) = -0.25
        self.assertEqual(length_penalized_rewards([1.0, 0.0], [5, 9], penalty=0.0), [1.0, 0.0])

    def test_sampling_weights(self):
        w = problem_sampling_weights([(9, 10), (0, 10), (0, 0)])  # easy, hard, unseen
        self.assertLess(float(w[0]), float(w[1]))  # all-pass gets less weight than all-fail
        self.assertAlmostEqual(float(w.sum()), 1.0)


class TestDistillation(unittest.TestCase):
    def test_kl_loss_zero_for_identical(self):
        logits = torch.randn(12, 50)
        self.assertAlmostEqual(float(distillation_loss(logits, logits.clone())), 0.0, places=5)
        other = torch.randn(12, 50)
        self.assertGreater(float(distillation_loss(logits, other)), 0.0)

    def test_pick_teacher_routing(self):
        a, b, d = object(), object(), object()
        teachers = {"coding:high": a, "general:high": b, "default": d}
        self.assertIs(pick_teacher(teachers, {"domain": "coding", "effort": "high"}), a)
        self.assertIs(pick_teacher(teachers, {"domain": "coding", "effort": "low"}), d)
        self.assertIs(pick_teacher(teachers, {}), b)  # defaults general:high

    def test_train_distill_one_iteration(self):
        tok = tiny_tok()
        student, _ = tiny_model(tok)
        teacher, _ = tiny_model(tok)
        problems = [{"id": "p1", "domain": "coding", "effort": "high",
                     "prompt": "pub fn clamp_score(value: i32) -> i32 {\n    todo!()\n}",
                     "tests": "assert_eq!(clamp_score(3), 3);"}]
        with tempfile.TemporaryDirectory() as td:
            out = str(Path(td) / "distilled.pt")
            hist = train_distill(student, {"coding:high": teacher, "default": teacher}, tok,
                                 problems, out_path=out, iterations=1, problems_per_iter=1,
                                 max_new_tokens=16, verbose=False)
            self.assertTrue(Path(out).exists())
            self.assertEqual(len(hist["history"]), 1)


if __name__ == "__main__":
    unittest.main()
