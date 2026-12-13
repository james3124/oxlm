"""Teacher-distillation data generation (scripts/gen_teacher_data.py): offline.

No network: the HTTP client is faked. One real rustc compile+run checks the
verification path end to end (skipped if rustc is absent).

Run: .venv/bin/python -m unittest tests.test_teacher_data -v
"""
import json
import shutil
import sys
import unittest
from pathlib import Path

sys.path.insert(0, "scripts")
sys.path.insert(0, ".")

from gen_teacher_data import (build_messages, build_payload, build_program,
                              completed_function, extract_code_block,
                              fn_name_from_prompt, generate_records,
                              parse_response, score_program, to_body)

PROBLEM = {
    "id": "clamp_score_kestrel",
    "prompt": ("/// Clamp `value` into the inclusive range [lo, hi].\n"
               "pub fn clamp_score_kestrel(value: i32, lo: i32, hi: i32) -> i32 {\n"
               "    todo!()\n}\n"),
    "tests": ("assert_eq!(clamp_score_kestrel(5, 1, 3), 3);\n"
              "assert_eq!(clamp_score_kestrel(-2, 0, 9), 0);\n"
              "assert_eq!(clamp_score_kestrel(4, 1, 9), 4);\n"),
}

GOOD_FULL = ("```rust\n/// Clamp `value` into the inclusive range [lo, hi].\n"
             "pub fn clamp_score_kestrel(value: i32, lo: i32, hi: i32) -> i32 {\n"
             "    if value < lo { lo } else if value > hi { hi } else { value }\n"
             "}\n```\n")
GOOD_BODY = "    value.clamp(lo, hi)\n"
BAD_WRONG = "```rust\npub fn clamp_score_kestrel(value: i32, lo: i32, hi: i32) -> i32 { lo }\n```"
BAD_BROKEN = "```rust\npub fn clamp_score_kestrel(value: i32, lo: i32, hi: i32) -> i32 { value. }\n```"


def fake_resp(content, reasoning=None, reasoning_key="reasoning_content"):
    msg = {"content": content}
    if reasoning is not None:
        msg[reasoning_key] = reasoning
    return {"choices": [{"message": msg}]}


def scripted_client(responses):
    """Returns a chat_complete stand-in yielding responses in order."""
    it = iter(responses)

    def client(payload, *, endpoint, token):
        return next(it)

    return client


class TestExtraction(unittest.TestCase):
    def test_fn_name(self):
        self.assertEqual(fn_name_from_prompt(PROBLEM["prompt"]), "clamp_score_kestrel")

    def test_full_function_to_body(self):
        body = to_body(extract_code_block(GOOD_FULL), "clamp_score_kestrel")
        self.assertIn("if value < lo", body)
        self.assertNotIn("pub fn", body)

    def test_body_only_passthrough(self):
        self.assertEqual(to_body(GOOD_BODY, "clamp_score_kestrel"), "value.clamp(lo, hi)")

    def test_completed_function_roundtrip(self):
        full = completed_function(PROBLEM["prompt"], "value.clamp(lo, hi)")
        self.assertIn("pub fn clamp_score_kestrel", full)
        self.assertTrue(full.rstrip().endswith("}"))
        self.assertNotIn("todo!()", full)

    def test_parse_response_reasoning_keys(self):
        c, r = parse_response(fake_resp("hi", "thoughts", "reasoning_content"))
        self.assertEqual((c, r), ("hi", "thoughts"))
        c, r = parse_response(fake_resp("hi", "thoughts", "reasoning"))
        self.assertEqual((c, r), ("hi", "thoughts"))


class TestPayload(unittest.TestCase):
    def test_payload_shape_and_effort(self):
        p = build_payload("moonshotai/Kimi-K3.1-Pro", build_messages(PROBLEM),
                          temperature=0.7, max_tokens=99, effort="high")
        self.assertEqual(p["reasoning_effort"], "high")
        self.assertEqual(p["messages"][1]["role"], "user")
        self.assertIn("clamp_score_kestrel", p["messages"][1]["content"])


class TestGenerateRecords(unittest.TestCase):
    def test_only_verified_kept(self):
        client = scripted_client([
            fake_resp(GOOD_FULL, "clamp both ends"),
            fake_resp(BAD_WRONG),
            fake_resp(BAD_BROKEN),
            fake_resp(GOOD_BODY),  # duplicate-correct body variant
        ])
        kept, stats = generate_records(
            [PROBLEM], model="Qwen/Qwen4-35B-A3B", k=4, temperature=0.7,
            max_tokens=512, effort=None, endpoint="http://fake/v1", token="x",
            client=client)
        self.assertEqual(stats["clamp_score_kestrel"]["passed"], 2)
        self.assertEqual(len(kept), 2)
        rec = kept[0]
        self.assertEqual(rec["teacher"], "Qwen/Qwen4-35B-A3B")
        self.assertTrue(rec["verified"])
        self.assertEqual(rec["reasoning"], "clamp both ends")
        self.assertIn("pub fn clamp_score_kestrel", rec["response"])
        self.assertNotIn("todo!()", rec["response"])

    def test_keep_shortest(self):
        client = scripted_client([fake_resp(GOOD_FULL), fake_resp(GOOD_BODY)])
        kept, _ = generate_records(
            [PROBLEM], model="m", k=2, temperature=0.7, max_tokens=512,
            effort=None, endpoint="http://fake/v1", token="x",
            keep_shortest=True, client=client)
        self.assertEqual(len(kept), 1)
        self.assertIn("value.clamp(lo, hi)", kept[0]["response"])

    def test_client_error_recorded_not_fatal(self):
        def boom(payload, *, endpoint, token):
            raise RuntimeError("HTTP 401 Unauthorized")

        kept, stats = generate_records(
            [PROBLEM], model="m", k=1, temperature=0.7, max_tokens=64,
            effort=None, endpoint="http://fake/v1", token="x", client=boom)
        self.assertEqual(kept, [])
        self.assertIn("401", stats["clamp_score_kestrel"]["errors"][0])

    def test_max_records_cap(self):
        probs = [dict(PROBLEM, id=f"p{i}") for i in range(3)]
        client = scripted_client([fake_resp(GOOD_FULL)] * 3)
        kept, stats = generate_records(
            probs, model="m", k=1, temperature=0.7, max_tokens=512,
            effort=None, endpoint="http://fake/v1", token="x",
            max_records=1, client=client)
        self.assertEqual(len(kept), 1)
        self.assertEqual(len(stats), 1)  # stopped before problems 2 and 3

    def test_record_is_sft_consumable(self):
        from oxlm.sft import normalize_example
        client = scripted_client([fake_resp(GOOD_FULL, "because")])
        kept, _ = generate_records(
            [PROBLEM], model="m", k=1, temperature=0.7, max_tokens=512,
            effort=None, endpoint="http://fake/v1", token="x", client=client)
        ex = normalize_example(kept[0])
        self.assertIsNotNone(ex)
        self.assertEqual(ex["reasoning"], "because")


@unittest.skipUnless(shutil.which("rustc"), "rustc not on PATH")
class TestRealVerification(unittest.TestCase):
    def test_score_program_real_rustc(self):
        good = build_program(PROBLEM["prompt"], "value.clamp(lo, hi)", PROBLEM["tests"])
        ok, why = score_program(good)
        self.assertTrue(ok, why)
        bad = build_program(PROBLEM["prompt"], "lo", PROBLEM["tests"])
        ok, _ = score_program(bad)
        self.assertFalse(ok)


if __name__ == "__main__":
    unittest.main()
