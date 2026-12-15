"""Pure-stdlib tests:  python3 -m unittest tests.test_pack_corpus -v"""
import json
import sys
import tempfile
import unittest
from array import array
from pathlib import Path

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
from oxlm.tokenizer_bpe import BPETokenizer
from pack_corpus import pack_corpus, verify


class TestPackCorpus(unittest.TestCase):
    def test_pack_and_verify(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            corpus = root / "corpus"; corpus.mkdir()
            docs = ["fn main() { let x = 1; }", "pub struct Foo { x: u32 }"]
            body = "\n\n".join(docs) + "\n"
            (corpus / "cargo_rs.txt").write_text(body, encoding="utf-8")
            manifest, offset = [], 0
            for i, doc in enumerate(docs):
                n = len(doc.encode())
                manifest.append({"source": "cargo_rs", "path": f"doc{i}.rs",
                                 "sha256": "x", "bytes": n, "offset": offset, "length": n})
                offset += n + 2
            (corpus / "manifest.jsonl").write_text(
                "\n".join(json.dumps(m) for m in manifest) + "\n")

            tok = BPETokenizer.train("fn main() { let x = 1; } pub struct Foo { x: u32 }\n" * 30,
                                     vocab_size=400, verbose=False)
            tok_path = root / "tok.json"; tok.save(tok_path)

            out_prefix = root / "pack"
            meta = pack_corpus(corpus, tok_path, out_prefix, shard_tokens=20)
            self.assertEqual(meta["docs"], 2)
            self.assertGreaterEqual(len(meta["files"]), 1)

            verify(out_prefix.with_suffix(".meta.json"))

            tokens = array("H")
            for f in meta["files"]:
                tokens.frombytes((root / f).read_bytes())
            expected = tok.encode(docs[0]) + [tok.special_to_id["<|eos|>"]] \
                + tok.encode(docs[1]) + [tok.special_to_id["<|eos|>"]]
            self.assertEqual(list(tokens), expected)
            self.assertEqual(meta["tokens"], len(expected))

    def test_workers_match_single_process(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            corpus = root / "corpus"; corpus.mkdir()
            docs = [f"fn doc{i}() {{ let x = {i}; }}" for i in range(40)]
            body = "\n\n".join(docs) + "\n"
            (corpus / "cargo_rs.txt").write_text(body, encoding="utf-8")
            manifest, offset = [], 0
            for i, doc in enumerate(docs):
                n = len(doc.encode())
                manifest.append({"source": "cargo_rs", "path": f"doc{i}.rs",
                                 "sha256": f"h{i}", "bytes": n,
                                 "offset": offset, "length": n})
                offset += n + 2
            (corpus / "manifest.jsonl").write_text(
                "\n".join(json.dumps(m) for m in manifest) + "\n")
            tok = BPETokenizer.train(body * 5, vocab_size=400, verbose=False)
            tok_path = root / "tok.json"; tok.save(tok_path)

            single = pack_corpus(corpus, tok_path, root / "single", shard_tokens=20)
            multi = pack_corpus(corpus, tok_path, root / "multi", shard_tokens=20,
                                workers=2)
            self.assertEqual(single["tokens"], multi["tokens"])
            self.assertEqual(len(single["files"]), len(multi["files"]))
            for name, mname in zip(single["files"], multi["files"]):
                self.assertEqual((root / name).read_bytes(),
                                 (root / mname).read_bytes())

    def test_exclude_and_shuffle(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            corpus = root / "corpus"; corpus.mkdir()
            docs = {"a.rs": "fn alpha() { let x = 1; }", "b.rs": "fn beta() { let y = 2; }"}
            body = "\n\n".join(docs.values()) + "\n"
            (corpus / "cargo_rs.txt").write_text(body, encoding="utf-8")
            manifest, offset = [], 0
            for path, text in docs.items():
                n = len(text.encode())
                manifest.append({"source": "cargo_rs", "path": path, "sha256": path,
                                 "bytes": n, "offset": offset, "length": n})
                offset += n + 2
            (corpus / "manifest.jsonl").write_text(
                "\n".join(json.dumps(m) for m in manifest) + "\n")
            tok = BPETokenizer.train("fn alpha() { let x = 1; } fn beta() { let y = 2; }\n" * 20,
                                     vocab_size=400, verbose=False)
            tok_path = root / "tok.json"; tok.save(tok_path)
            meta = pack_corpus(corpus, tok_path, root / "pack", shard_tokens=1000,
                               exclude_paths={("cargo_rs", "a.rs")}, shuffle=True)
            self.assertEqual(meta["excluded_docs"], 1)
            self.assertTrue(meta["shuffled"])
            self.assertEqual(meta["docs"], 1)
            tokens = array("H")
            for f in meta["files"]:
                tokens.frombytes((root / f).read_bytes())
            self.assertEqual(list(tokens),
                             tok.encode(docs["b.rs"]) + [tok.special_to_id["<|eos|>"]])


if __name__ == "__main__":
    unittest.main()
