"""HF cyber-security corpus conversion tests (no network).

The Vyber07/cyber-security dataset (gated) stores records in two formats:
- ShareGPT: {"conversations": [{"from": ..., "value": ...}, ...]}
- Instruction/IO: {"Instruction": ..., "Input": ..., "Output": ...}

scripts/hf_to_corpus.py renders both to plain training text and writes the
manifest.jsonl layout that scripts/pack_corpus.py consumes (byte offsets into
<source>.txt, docs joined by "\\n\\n").
"""
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, "scripts")
from hf_to_corpus import convert_dir, render_record
from pack_corpus import pack_corpus

TOKENIZER = Path("oxlm/data/code_bpe_v2_16k.json")


class TestRenderRecord(unittest.TestCase):
    def test_sharegpt(self):
        rec = {"conversations": [
            {"from": "system", "value": "You are a cybersecurity expert."},
            {"from": "human", "value": "How do I test SQL injection?"},
            {"from": "gpt", "value": "Use a lab target first."},
        ]}
        text = render_record(rec)
        self.assertIn("### System:", text)
        self.assertIn("You are a cybersecurity expert.", text)
        self.assertIn("### User:", text)
        self.assertIn("How do I test SQL injection?", text)
        self.assertIn("### Assistant:", text)
        self.assertIn("Use a lab target first.", text)

    def test_instruction_io(self):
        rec = {"Instruction": "Explain SSRF", "Input": "Internal API",
               "Output": "## SSRF\nUse metadata checks.", "Metadata": {"domain": "web"}}
        text = render_record(rec)
        self.assertTrue(text.startswith("### Instruction:\nExplain SSRF"))
        self.assertIn("### Input:\nInternal API", text)
        self.assertIn("### Output:\n## SSRF", text)

    def test_instruction_without_input(self):
        rec = {"Instruction": "What is a sink?", "Input": "", "Output": "A flow endpoint."}
        text = render_record(rec)
        self.assertNotIn("### Input:", text)
        self.assertIn("### Output:\nA flow endpoint.", text)

    def test_unknown_record_returns_none(self):
        self.assertIsNone(render_record({"foo": "bar"}))
        self.assertIsNone(render_record({"conversations": []}))
        self.assertIsNone(render_record("not a dict"))


class TestRenderMoreShapes(unittest.TestCase):
    """Shapes present in the full Vyber07 tree beyond the two chat formats."""

    def test_text_chunks(self):
        # aws_pdf_chunks.json: {id, source, chunk_id, text}
        rec = {"id": "a2c-ug-001", "source": "a2c-ug.pdf",
               "chunk_id": 1, "text": "  AWS App2Container User Guide\n\nWhat is it?  "}
        self.assertEqual(render_record(rec), "AWS App2Container User Guide\n\nWhat is it?")
        self.assertIsNone(render_record({"id": "x", "text": "   "}))
        self.assertIsNone(render_record({"id": "x", "text": 123}))

    def test_system_user_assistant(self):
        # 220426-CyberSec-Dataset_escaped.jsonl
        rec = {"system": "You are a cyber analyst.",
               "user": "Analyse CVE-2024-1.", "assistant": "It is an SSRF."}
        text = render_record(rec)
        self.assertEqual(text, "### System:\nYou are a cyber analyst.\n"
                               "### User:\nAnalyse CVE-2024-1.\n"
                               "### Assistant:\nIt is an SSRF.")
        self.assertNotIn("### System:", render_record(
            {"system": "", "user": "U", "assistant": "A"}))
        self.assertIsNone(render_record({"system": "S", "user": "U", "assistant": ""}))
        self.assertIsNone(render_record({"system": "S", "user": "U"}))

    def test_openai_messages(self):
        # real_*_expansion.jsonl: {messages, metadata}
        rec = {"messages": [
            {"role": "system", "content": "S"},
            {"role": "user", "content": "U"},
            {"role": "assistant", "content": [
                {"type": "text", "text": "A1"}, {"type": "text", "text": "A2"}]},
        ], "metadata": {"x": 1}}
        text = render_record(rec)
        self.assertIn("### System:\nS", text)
        self.assertIn("### User:\nU", text)
        self.assertIn("### Assistant:\nA1\nA2", text)
        self.assertIsNone(render_record({"messages": []}))
        self.assertIsNone(render_record({"messages": [
            {"role": "user", "content": "U"},
            {"role": "assistant", "content": ""}]}))

    def test_convert_dir_covers_all_shapes(self):
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "in"
            src.mkdir()
            (src / "mixed.jsonl").write_text(
                json.dumps({"text": "plain document body"}) + "\n"
                + json.dumps({"system": "S", "user": "U", "assistant": "A"}) + "\n"
                + json.dumps({"messages": [{"role": "user", "content": "Q"},
                                           {"role": "assistant", "content": "R"}]}) + "\n"
                + json.dumps({"description": "no usable text"}) + "\n",
                encoding="utf-8")
            out = Path(td) / "corpus"
            stats = convert_dir(src, out, source_name="cyber")
            self.assertEqual(stats["docs"], 3)
            self.assertEqual(stats["skipped"], 1)
            blob = (out / "cyber.txt").read_text(encoding="utf-8")
            self.assertIn("plain document body", blob)
            self.assertIn("### Assistant:\nA", blob)


class TestConvertDir(unittest.TestCase):
    def test_manifest_offsets_match_text(self):
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "in"
            src.mkdir()
            (src / "a.jsonl").write_text(
                json.dumps({"conversations": [
                    {"from": "human", "value": "Q1"}, {"from": "gpt", "value": "A1"}]}) + "\n"
                + json.dumps({"Instruction": "I2", "Output": "O2"}) + "\n",
                encoding="utf-8")
            (src / "b.json").write_text(json.dumps([
                {"Instruction": "I3", "Input": "X", "Output": "O3"},
                {"Instruction": "I3", "Input": "X", "Output": "O3"},  # duplicate
            ]), encoding="utf-8")
            out = Path(td) / "out"
            stats = convert_dir(src, out, source_name="cyber")
            self.assertEqual(stats["docs"], 3)
            self.assertEqual(stats["duplicates"], 1)
            blob = (out / "cyber.txt").read_bytes()
            manifest = [json.loads(l) for l in
                        (out / "manifest.jsonl").read_text().splitlines() if l.strip()]
            self.assertEqual(len(manifest), 3)
            for rec in manifest:
                doc = blob[rec["offset"]:rec["offset"] + rec["length"]]
                self.assertEqual(len(doc), rec["bytes"])
                self.assertEqual(hashlib.sha256(doc).hexdigest(), rec["sha256"])
                self.assertEqual(rec["source"], "cyber")
            # Docs are separated by exactly one blank line.
            self.assertEqual(blob.count(b"\n\n"), 2)

    def test_pack_corpus_consumes_converted_dir(self):
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "in"
            src.mkdir()
            (src / "c.jsonl").write_text(
                "\n".join(json.dumps({"Instruction": f"Q{i}", "Output": f"A{i}"})
                          for i in range(20)), encoding="utf-8")
            out = Path(td) / "corpus"
            convert_dir(src, out, source_name="cyber")
            meta = pack_corpus(out, TOKENIZER, out / "pack", shard_tokens=4096)
            self.assertGreater(meta["tokens"], 0)
            self.assertGreaterEqual(len(meta["files"]), 1)
            for f in meta["files"]:
                self.assertTrue((out / f).is_file())


if __name__ == "__main__":
    unittest.main()


class TestSelectAndBudget(unittest.TestCase):
    def test_select_files_dedupes_and_skips_oversized(self):
        sys.path.insert(0, "scripts")
        from hf_download import select_files
        tree = [
            {"type": "file", "path": "a/big.jsonl", "size": 600_000_000},
            {"type": "file", "path": "a/big__dup1.jsonl", "size": 600_000_000},
            {"type": "file", "path": "small/q1.json", "size": 1_000_000},
            {"type": "file", "path": "q1__dup1.json", "size": 1_000_000},
            {"type": "file", "path": "mid/x.jsonl", "size": 50_000_000},
            {"type": "file", "path": "README.md", "size": 10_000},
        ]
        sel = select_files(tree, max_total_mb=100, max_file_mb=70)
        paths = [x["path"] for x in sel]
        self.assertEqual(paths, ["mid/x.jsonl", "small/q1.json"])

    def test_select_files_respects_total_budget(self):
        sys.path.insert(0, "scripts")
        from hf_download import select_files
        tree = [
            {"type": "file", "path": "a.jsonl", "size": 30_000_000},
            {"type": "file", "path": "b.jsonl", "size": 20_000_000},
            {"type": "file", "path": "c.jsonl", "size": 10_000_000},
        ]
        sel = select_files(tree, max_total_mb=35, max_file_mb=100)
        total = sum(x["size"] for x in sel)
        self.assertLessEqual(total, 35_000_000)
        self.assertEqual(len(sel), 2)  # 10 MB first, then 20 MB

    def test_zero_caps_means_unlimited(self):
        sys.path.insert(0, "scripts")
        from hf_download import select_files
        tree = [
            {"type": "file", "path": "big/master.jsonl", "size": 2_680_000_000},
            {"type": "file", "path": "vuln/master__dup1.jsonl", "size": 2_680_000_000},
            {"type": "file", "path": "small/s.json", "size": 10},
        ]
        sel = select_files(tree, max_total_mb=0, max_file_mb=0)
        paths = sorted(x["path"] for x in sel)
        self.assertEqual(paths, ["big/master.jsonl", "small/s.json"])

    def test_jsonl_is_streamed_by_line(self):
        """A .jsonl file must never be parsed as one giant JSON document."""
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "in"
            src.mkdir()
            # Two records with a blank line and a malformed line in between.
            (src / "x.jsonl").write_text(
                json.dumps({"Instruction": "Q1", "Output": "A1"}) + "\n\n"
                + "{not json}\n"
                + json.dumps({"Instruction": "Q2", "Output": "A2"}) + "\n",
                encoding="utf-8")
            out = Path(td) / "corpus"
            stats = convert_dir(src, out, source_name="cyber")
            self.assertEqual(stats["docs"], 2)
            self.assertEqual(stats["skipped"], 1)

    def test_convert_dir_max_mb_caps_corpus(self):
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "in"
            src.mkdir()
            with open(src / "d.jsonl", "w") as f:
                for i in range(50):
                    f.write(json.dumps({"Instruction": f"Q{i}",
                                        "Output": "x" * 4000}) + "\n")
            out = Path(td) / "corpus"
            stats = convert_dir(src, out, source_name="cyber", max_mb=0.1)
            self.assertLessEqual(stats["bytes"], 100_000 + 5000)
            self.assertLess(stats["docs"], 50)
            blob = (out / "cyber.txt").read_bytes()
            self.assertEqual(blob.count(b"\n\n"), stats["docs"] - 1)
