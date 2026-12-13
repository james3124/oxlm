"""Pure-stdlib tests:  python3 -m unittest tests.test_near_dedup -v"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, "scripts")
from near_dedup import bottom_k, dedup_corpus, estimate_jaccard, line_hashes


def doc_text(prefix, n=100):
    return "\n".join(f"{prefix} line number {i} with some code content {i * 7}" for i in range(n))


class TestSketch(unittest.TestCase):
    def test_identical_and_disjoint(self):
        cache = {}
        a = bottom_k(line_hashes(doc_text("alpha"), cache), 64)
        b = bottom_k(line_hashes(doc_text("alpha"), cache), 64)
        c = bottom_k(line_hashes(doc_text("omega"), cache), 64)
        self.assertEqual(estimate_jaccard(a, b, 64), 1.0)
        self.assertEqual(estimate_jaccard(a, c, 64), 0.0)

    def test_near_dup_estimate_high(self):
        cache = {}
        base = [f"shared line {i} xyz" for i in range(90)]
        a = bottom_k(line_hashes("\n".join(base + [f"only a {i}" for i in range(10)]), cache), 64)
        b = bottom_k(line_hashes("\n".join(base + [f"only b {i}" for i in range(10)]), cache), 64)
        est = estimate_jaccard(a, b, 64)
        self.assertGreater(est, 0.65)  # true J = 90/110 = 0.82, estimator has variance


class TestDedupCorpus(unittest.TestCase):
    def _corpus(self, root: Path):
        docs = {
            "cargo_rs": [
                ("index/demo-0.1/src/lib.rs", doc_text("alpha")),
                ("index/demo-0.1/src/copy.rs", doc_text("alpha")),       # exact near-dup
                ("index/other-0.1/src/lib.rs", doc_text("omega")),       # distinct
            ],
        }
        (root).mkdir(parents=True, exist_ok=True)
        manifest = []
        for src, items in docs.items():
            body = "\n\n".join(t for _, t in items) + "\n"
            (root / f"{src}.txt").write_text(body, encoding="utf-8")
            offset = 0
            for path, text in items:
                n = len(text.encode())
                manifest.append({"source": src, "path": path, "sha256": "x",
                                 "bytes": n, "offset": offset, "length": n})
                offset += n + 2
        (root / "manifest.jsonl").write_text(
            "\n".join(json.dumps(m) for m in manifest) + "\n")
        return root

    def test_drops_near_dup_keeps_distinct(self):
        with tempfile.TemporaryDirectory() as d:
            corpus = self._corpus(Path(d) / "corpus")
            out = Path(d) / "out"
            stats = dedup_corpus(corpus, out, k=64, threshold=0.8)
            self.assertEqual(stats["total_docs_in"], 3)
            self.assertEqual(stats["total_kept"], 2)
            self.assertEqual(stats["total_dropped"], 1)
            kept_paths = [json.loads(l)["path"] for l in (out / "manifest.jsonl").read_text().splitlines()]
            self.assertEqual(len(kept_paths), 2)
            self.assertNotIn("copy.rs", kept_paths[1])  # first alpha kept, copy dropped
            # Offsets in the new manifest slice correctly into the new txt.
            rec = json.loads((out / "manifest.jsonl").read_text().splitlines()[0])
            txt = (out / "cargo_rs.txt").read_bytes()
            self.assertEqual(txt[rec["offset"]:rec["offset"] + rec["length"]].decode(),
                             doc_text("alpha"))


if __name__ == "__main__":
    unittest.main()
