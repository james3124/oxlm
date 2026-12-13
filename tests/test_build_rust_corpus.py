"""Pure-stdlib tests:  python3 -m unittest tests.test_build_rust_corpus -v"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, "scripts")
from build_rust_corpus import (build_corpus, deterministic_order,
                               extract_html_text, license_allowed,
                               normalize_text)

BOOK_HTML = """<html><head><title>Ch 4</title><script>evil()</script></head><body>
<nav><a href="#">Sidebar Nav Junk</a></nav>
<main><div><h1>Understanding Ownership</h1><p>Ownership is Rust's
most unique feature.</p><pre><code>let s1 = String::from("hello");
let s2 = s1;</code></pre><p>After this, s1 is invalid.</p></div></main>
</body></html>"""

SRC_HTML = """<html><head><title>x.rs</title></head><body><main><pre><code><a href=#1 id=1 data-nosnippet>1</a><span class="kw">pub </span><span class="ident">fn</span> main() {}
<a href=#2 id=2 data-nosnippet>2</a>let x = 1 &lt; 2;
</code></pre></main></body></html>"""


class TestExtractor(unittest.TestCase):
    def test_mdbook_main_only_and_pre_preserved(self):
        out = extract_html_text(BOOK_HTML)
        self.assertIn("Understanding Ownership", out)
        self.assertIn('let s1 = String::from("hello");', out)   # code verbatim
        self.assertNotIn("Sidebar Nav Junk", out)               # nav dropped
        self.assertNotIn("evil", out)                           # script dropped
        self.assertNotIn("Ch 4", out)                           # <head> dropped

    def test_rustdoc_src_line_numbers_stripped(self):
        out = extract_html_text(SRC_HTML, src_mode=True)
        self.assertIn("pub fn main() {}", out)
        self.assertIn("let x = 1 < 2;", out)                    # entities decoded
        self.assertNotIn(">1<", out.replace("let x = 1 < 2;", ""))
        self.assertFalse(any(ln.strip().isdigit() for ln in out.splitlines()))

    def test_normalize_collapses_blank_runs(self):
        self.assertEqual(normalize_text("a\n\n\n\n\nb\n"), "a\n\nb")


class TestDeterministicOrder(unittest.TestCase):
    def test_stable_permutation_not_sorted(self):
        items = [f"crate-{c}/src/lib.rs" for c in "abcdefghij"]
        out1 = deterministic_order(items, key=lambda s: s)
        self.assertEqual(out1, deterministic_order(items, key=lambda s: s))
        self.assertEqual(sorted(out1), items)          # a permutation
        self.assertNotEqual(out1, items)               # not alphabetical


class TestLicenseFilter(unittest.TestCase):
    def test_allowed(self):
        for lic in ["MIT", "Apache-2.0", "MIT OR Apache-2.0", "BSD-3-Clause",
                    "Unlicense", "Apache-2.0 WITH LLVM-exception"]:
            self.assertTrue(license_allowed(lic), lic)

    def test_denied(self):
        for lic in [None, "", "GPL-3.0", "LGPL-2.1", "AGPL-3.0-only",
                    "MIT OR GPL-2.0", "proprietary"]:
            self.assertFalse(license_allowed(lic), lic)


class TestBuildCorpus(unittest.TestCase):
    def _tree(self, root: Path):
        # Fake cargo registry: one MIT crate, one GPL crate, one duplicate file pair
        crate = root / "cargo" / "index.crates.io-x" / "demo-0.1.0"
        (crate / "src").mkdir(parents=True)
        (crate / "Cargo.toml").write_text('[package]\nname = "demo"\nlicense = "MIT"\n')
        body = "pub fn answer() -> u32 {\n    42\n}\n" * 20
        (crate / "src" / "lib.rs").write_text(body)
        (crate / "src" / "copy.rs").write_text(body)  # exact dup -> skipped
        gpl = root / "cargo" / "index.crates.io-x" / "gplcrate-0.1.0" / "src"
        gpl.mkdir(parents=True)
        (gpl.parent / "Cargo.toml").write_text('[package]\nlicense = "GPL-3.0"\n')
        (gpl / "lib.rs").write_text(body)
        # Fake rustup docs tree
        docs = root / "docs"
        (docs / "book").mkdir(parents=True)
        (docs / "book" / "ch04.html").write_text(BOOK_HTML)
        (docs / "book" / "print.html").write_text(BOOK_HTML)      # excluded name
        (docs / "book" / "appendix-06-translation.html").write_text(BOOK_HTML)  # excluded
        (docs / "book" / "first-edition").mkdir()
        (docs / "book" / "first-edition" / "old.html").write_text(BOOK_HTML)
        (docs / "src" / "std").mkdir(parents=True)
        (docs / "src" / "std" / "lib.rs.html").write_text(SRC_HTML)
        return root / "cargo", docs

    def test_build_end_to_end(self):
        with tempfile.TemporaryDirectory() as d:
            cargo_root, docs_root = self._tree(Path(d))
            out = Path(d) / "out"
            stats = build_corpus(out, cargo_root, docs_root,
                                 {"cargo_rs": 1.0, "rustdoc_src": 1.0, "rust_docs": 1.0},
                                 min_bytes=20)
            cargo_txt = (out / "cargo_rs.txt").read_text()
            self.assertIn("pub fn answer()", cargo_txt)
            self.assertEqual(cargo_txt.count("pub fn answer()"), 20)  # dup file removed
            self.assertEqual(stats["cargo_rs"]["skipped_dup"], 1)
            self.assertEqual(stats["cargo_rs"]["skipped_license"], 1)  # GPL crate file
            docs_txt = (out / "rust_docs.txt").read_text()
            self.assertIn("Understanding Ownership", docs_txt)
            self.assertNotIn("Sidebar Nav Junk", docs_txt)
            src_txt = (out / "rustdoc_src.txt").read_text()
            self.assertIn("pub fn main() {}", src_txt)
            manifest = [json.loads(l) for l in (out / "manifest.jsonl").read_text().splitlines()]
            self.assertEqual({m["source"] for m in manifest},
                             {"cargo_rs", "rustdoc_src", "rust_docs"})
            self.assertFalse(any("translation" in m["path"] for m in manifest))
            # Manifest offsets must slice back to the exact doc text.
            for m in manifest:
                raw = (out / f"{m['source']}.txt").read_bytes()
                seg = raw[m["offset"]: m["offset"] + m["length"]].decode()
                self.assertTrue(seg.strip(), m["path"])
                self.assertNotIn("Sidebar", seg)
            self.assertTrue((out / "stats.json").exists())

    def test_quota_caps_output(self):
        with tempfile.TemporaryDirectory() as d:
            cargo_root, docs_root = self._tree(Path(d))
            out = Path(d) / "out"
            stats = build_corpus(out, cargo_root, docs_root,
                                 {"cargo_rs": 0.0002, "rustdoc_src": 0, "rust_docs": 0},
                                 min_bytes=20)
            self.assertLessEqual(stats["cargo_rs"]["bytes_out"], 200 + 700)


if __name__ == "__main__":
    unittest.main()
