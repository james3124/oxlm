"""Pure-stdlib tests:  python3 -m unittest tests.test_decontaminate -v"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, "scripts")
from decontaminate import find_contaminated, load_eval_ngrams, tokens_of

PROBLEM = {
    "id": "demo_kestrel",
    "prompt": "pub fn clamp_score_kestrel(value: i32, lo: i32, hi: i32) -> i32 { todo!() }",
    "tests": "assert_eq!(clamp_score_kestrel(5, 1, 3), 3);",
}


class TestDecontaminate(unittest.TestCase):
    def _setup(self, root: Path, docs: dict):
        corpus = root / "corpus"; corpus.mkdir()
        manifest, offset = [], 0
        body = "\n\n".join(docs.values()) + "\n"
        (corpus / "cargo_rs.txt").write_text(body, encoding="utf-8")
        for path, text in docs.items():
            n = len(text.encode())
            manifest.append({"source": "cargo_rs", "path": path, "sha256": "x",
                             "bytes": n, "offset": offset, "length": n})
            offset += n + 2
        (corpus / "manifest.jsonl").write_text(
            "\n".join(json.dumps(m) for m in manifest) + "\n")
        eval_path = root / "eval.jsonl"
        eval_path.write_text(json.dumps(PROBLEM) + "\n")
        return corpus, eval_path

    def test_ngram_index(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "e.jsonl"; p.write_text(json.dumps(PROBLEM) + "\n")
            index, sizes = load_eval_ngrams(p, n=10)
            self.assertEqual(sizes["demo_kestrel"], len(tokens_of(PROBLEM["prompt"] + "\n" + PROBLEM["tests"])) - 9)
            self.assertTrue(index)

    def test_flags_verbatim_despite_whitespace(self):
        with tempfile.TemporaryDirectory() as d:
            docs = {
                "a.rs": "fn other() {}\n" + PROBLEM["prompt"].replace("value: i32", "value:   i32") + "\nfn end() {}",
                "b.rs": "pub fn totally_different_function_name(x: u32) -> u32 { x + 1 }",
                "c.rs": "short",
            }
            corpus, eval_path = self._setup(Path(d), docs)
            contaminated, hits = find_contaminated(corpus, eval_path, n=10)
            flagged = {c["path"] for c in contaminated}
            self.assertEqual(flagged, {"a.rs"})
            self.assertEqual(hits["demo_kestrel"], 1)

    def test_short_fragment_below_ngram_not_flagged(self):
        with tempfile.TemporaryDirectory() as d:
            docs = {"a.rs": "clamp_score_kestrel(5, 1"}  # 6 tokens: forms no 10-gram at all
            corpus, eval_path = self._setup(Path(d), docs)
            contaminated, _ = find_contaminated(corpus, eval_path, n=10)
            self.assertEqual(contaminated, [])


if __name__ == "__main__":
    unittest.main()
