#!/usr/bin/env python3
"""Phase 3 (code-first data pipeline): build a Rust corpus from local sources.

Sources, in value order:
  1. cargo_rs    ~/.cargo/registry/src/**/**/*.rs   real .rs files, license-filtered
                                                    via each crate's Cargo.toml
  2. rustdoc_src <docs>/src/**/*.rs.html            stdlib source (rustdoc HTML ->
                                                    recovered .rs text, line-number
                                                    anchors stripped)
  3. rust_docs   Book (current edition only) + Reference + Rust by Example +
                 Nomicon + Cargo book + edition-guide: <main> text + code blocks
                 extracted from mdBook HTML (nav/sidebar/scripts excluded)

Exact-duplicate removal by SHA-256 of normalized content; per-source byte
quotas (output text bytes); a JSONL provenance manifest (one record per kept
document: source, path, sha256, bytes). Pure stdlib; single-threaded and
quota-capped so it stays light on a hot CPU.

Examples:
  # Dry inventory (counts/sizes only, writes nothing):
  python3 scripts/build_rust_corpus.py --dry-run

  # Small slice to eyeball (~15MB total):
  python3 scripts/build_rust_corpus.py --cargo-mb 8 --src-mb 4 --docs-mb 3

  # Default slice (~80MB):
  python3 scripts/build_rust_corpus.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path

# --------------------------------------------------------------------------
# HTML -> text extraction (mdBook docs + rustdoc source pages)
# --------------------------------------------------------------------------

_BLOCK_TAGS = {"p", "div", "li", "h1", "h2", "h3", "h4", "h5", "h6", "tr",
               "blockquote", "section", "article", "ul", "ol", "table"}


class _Extractor(HTMLParser):
    """Collect <main> text; <pre> blocks preserved verbatim (minus rustdoc
    line-number anchors in src mode). Chrome outside <main> is dropped."""

    def __init__(self, src_mode: bool = False, main_only: bool = True):
        super().__init__(convert_charrefs=True)
        self.src_mode = src_mode
        self.main_only = main_only
        self.main_depth = 0
        self.skip_depth = 0        # script/style/head/svg (+ chrome outside main)
        self.pre_depth = 0
        self.anchor_skip = 0       # inside a line-number <a> in rustdoc src pages
        self.blocks: list[str] = []
        self._para: list[str] = []
        self._pre: list[str] = []

    # -- helpers ------------------------------------------------------------
    def _active(self):
        return self.skip_depth == 0 and (not self.main_only or self.main_depth > 0)

    def _flush_para(self):
        if self._para:
            text = " ".join("".join(self._para).split())
            if text:
                self.blocks.append(text)
            self._para = []

    def _flush_pre(self):
        raw = "".join(self._pre)
        self._pre = []
        lines = [ln.rstrip() for ln in raw.splitlines()]
        while lines and not lines[0].strip():
            lines.pop(0)
        while lines and not lines[-1].strip():
            lines.pop()
        if lines:
            self.blocks.append("\n".join(lines))

    # -- parser events ------------------------------------------------------
    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style", "head", "svg"):
            self.skip_depth += 1
            return
        if tag in ("nav", "aside") or (tag in ("header", "footer") and self.main_depth == 0):
            self.skip_depth += 1
            return
        if tag == "main":
            self.main_depth += 1
            return
        if not self._active():
            return
        if tag == "pre":
            self._flush_para()
            self.pre_depth += 1
            self._pre = []
        elif tag == "a" and self.src_mode and self.pre_depth > 0:
            ad = dict(attrs)
            if ad.get("data-nosnippet") is not None or re.fullmatch(r"#\d+", ad.get("href", "")):
                self.anchor_skip += 1
        elif tag == "br":
            (self._pre if self.pre_depth else self._para).append("\n")
        elif tag in _BLOCK_TAGS and not self.pre_depth:
            self._flush_para()

    def handle_endtag(self, tag):
        if tag in ("script", "style", "head", "svg", "nav", "aside") or (
                tag in ("header", "footer") and self.skip_depth > 0 and self.main_depth == 0):
            if self.skip_depth > 0:
                self.skip_depth -= 1
            return
        if tag == "main":
            self._flush_para()
            self.main_depth = max(0, self.main_depth - 1)
            return
        if not self._active():
            return
        if tag == "pre" and self.pre_depth:
            self.pre_depth -= 1
            if self.pre_depth == 0:
                self._flush_pre()
        elif tag == "a" and self.anchor_skip:
            self.anchor_skip -= 1
        elif tag in _BLOCK_TAGS and not self.pre_depth:
            self._flush_para()

    def handle_data(self, data):
        if not self._active():
            return
        if self.pre_depth:
            if self.anchor_skip:
                return  # rustdoc line-number anchor text
            self._pre.append(data)
        elif self.main_depth > 0 or not self.main_only:
            self._para.append(data)

    def close(self):
        super().close()
        self._flush_para()
        if self._pre:
            self._flush_pre()


def extract_html_text(html_text: str, src_mode: bool = False) -> str:
    ex = _Extractor(src_mode=src_mode, main_only=("<main" in html_text))
    ex.feed(html_text)
    ex.close()
    return "\n\n".join(ex.blocks)


# --------------------------------------------------------------------------
# Corpus building
# --------------------------------------------------------------------------

def normalize_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [ln.rstrip() for ln in text.splitlines()]
    out: list[str] = []
    blank_run = 0
    for ln in lines:
        if ln.strip():
            blank_run = 0
            out.append(ln)
        else:
            blank_run += 1
            if blank_run <= 1:  # at most one consecutive blank line
                out.append("")
    return "\n".join(out).strip("\n")


_DENY_LICENSE = ("GPL", "AGPL", "LGPL")
_ALLOW_LICENSE = ("MIT", "APACHE", "BSD", "UNLICENSE", "ZLIB", "CC0", "MPL-2.0")


def license_allowed(license_str: str | None) -> bool:
    """Permissive-only filter for Cargo.toml `license` strings."""
    if not license_str:
        return False
    up = license_str.upper()
    if any(d in up for d in _DENY_LICENSE):
        return False
    return any(a in up for a in _ALLOW_LICENSE)


_LICENSE_RE = re.compile(r'(?m)^license\s*=\s*"([^"]+)"')


def crate_license(crate_root: Path, cache: dict) -> str | None:
    if crate_root not in cache:
        toml = crate_root / "Cargo.toml"
        lic = None
        try:
            m = _LICENSE_RE.search(toml.read_text(encoding="utf-8", errors="replace"))
            lic = m.group(1) if m else None
        except OSError:
            lic = None
        cache[crate_root] = lic
    return cache[crate_root]


def deterministic_order(items, key):
    """Sort by sha256(key) — same order every run, but unbiased by path
    alphabetics (so a quota slice is a mix of crates/topics, not crate 'a*')."""
    return sorted(items, key=lambda it: hashlib.sha256(str(key(it)).encode()).hexdigest())


def iter_cargo_rs(registry_root: Path):
    """Yield (crate_root, rs_path) sorted, deterministic."""
    if not registry_root.exists():
        return
    for p in sorted(registry_root.glob("*/*/**/*.rs")):
        rel = p.relative_to(registry_root).parts
        if len(rel) >= 3:
            yield registry_root / rel[0] / rel[1], p


def iter_rustdoc_src(docs_root: Path):
    src = docs_root / "src"
    if src.exists():
        yield from sorted(src.glob("**/*.rs.html"))


_DOCS_EXCLUDE = {"print.html", "SUMMARY.html", "toc.html"}


def iter_docs_html(docs_root: Path):
    """(relative_label_path, html_path) for mdBook docs, current editions only."""
    groups = [
        ("book", docs_root / "book", False),          # top-level = current edition
        ("reference", docs_root / "reference", True),
        ("rust-by-example", docs_root / "rust-by-example", True),
        ("nomicon", docs_root / "nomicon", True),
        ("cargo", docs_root / "cargo", True),
        ("edition-guide", docs_root / "edition-guide", True),
        ("cargo-book", docs_root / "cargo" / "book", True),
    ]
    seen_docs = set()
    for label, root, recursive in groups:
        if not root.exists():
            continue
        pattern = "**/*.html" if recursive else "*.html"
        for p in sorted(root.glob(pattern)):
            if p.name in _DOCS_EXCLUDE or "translation" in p.name.lower() or p in seen_docs:
                continue  # translation appendices: huge rare-unicode charset, no code value
            seen_docs.add(p)
            yield label, p


def read_rs_file(path: Path) -> str | None:
    try:
        raw = path.read_bytes()
    except OSError:
        return None
    if b"\x00" in raw:
        return None
    return raw.decode("utf-8", errors="replace")


def build_corpus(out_dir: Path, cargo_root: Path, docs_root: Path,
                 quotas_mb: dict, max_file_mb: float = 2.0, min_bytes: int = 200,
                 license_filter: bool = True, dry_run: bool = False,
                 per_crate_kb: float = 300.0) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    stats: dict = {}
    manifest: list[dict] = []
    seen_hashes: set[str] = set()
    max_file_bytes = int(max_file_mb * 1e6)

    def new_stats():
        return {"docs_considered": 0, "docs_written": 0, "bytes_out": 0,
                "skipped_dup": 0, "skipped_small": 0, "skipped_large": 0,
                "skipped_license": 0, "skipped_unreadable": 0, "skipped_crate_cap": 0}

    def take(source: str, rel_path: str, text: str | None, chunks: list,
             st: dict, quota: int, offset_counter: list[int] | None = None) -> bool:
        """Normalize/dedup/quota-check one doc. Returns False when quota full."""
        st["docs_considered"] += 1
        if text is None:
            st["skipped_unreadable"] += 1
            return True
        text = normalize_text(text)
        n = len(text.encode("utf-8"))
        if n < min_bytes:
            st["skipped_small"] += 1
            return True
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if digest in seen_hashes:
            st["skipped_dup"] += 1
            return True
        if chunks and st["bytes_out"] + n > quota:
            return False
        seen_hashes.add(digest)
        offset = offset_counter[0] if offset_counter is not None else 0
        chunks.append(text)
        st["docs_written"] += 1
        st["bytes_out"] += n
        if offset_counter is not None:
            offset_counter[0] = offset + n + 2  # + "\n\n" join separator
        if not dry_run:
            manifest.append({"source": source, "path": rel_path,
                             "sha256": digest, "bytes": n,
                             "offset": offset, "length": n})
        return st["bytes_out"] < quota

    # --- 1. Cargo registry .rs sources -----------------------------------
    st = new_stats(); chunks: list[str] = []
    quota = int(quotas_mb.get("cargo_rs", 0) * 1e6)
    lic_cache: dict = {}
    crate_bytes: dict[str, int] = {}
    cargo_offset = [0]
    per_crate_cap = int(per_crate_kb * 1e3)
    if quota > 0:
        for crate_root, p in deterministic_order(
                list(iter_cargo_rs(cargo_root)), key=lambda cp: cp[1].as_posix()):
            if license_filter and not license_allowed(crate_license(crate_root, lic_cache)):
                st["docs_considered"] += 1; st["skipped_license"] += 1
                continue
            sz = p.stat().st_size
            if sz > max_file_bytes:
                st["docs_considered"] += 1; st["skipped_large"] += 1
                continue
            crate_name = crate_root.name
            if crate_bytes.get(crate_name, 0) + sz > per_crate_cap:
                st["docs_considered"] += 1; st["skipped_crate_cap"] += 1
                continue
            rel = str(p.relative_to(cargo_root))
            written_before = st["docs_written"]
            if dry_run:
                st["docs_considered"] += 1; st["bytes_out"] += sz
                st["docs_written"] += 1
                crate_bytes[crate_name] = crate_bytes.get(crate_name, 0) + sz
                if st["bytes_out"] >= quota:
                    break
                continue
            full = take("cargo_rs", rel, read_rs_file(p), chunks, st, quota, cargo_offset)
            if st["docs_written"] > written_before:
                crate_bytes[crate_name] = crate_bytes.get(crate_name, 0) + sz
            if not full:
                break
    stats["cargo_rs"] = st
    if not dry_run and chunks:
        (out_dir / "cargo_rs.txt").write_text("\n\n".join(chunks) + "\n", encoding="utf-8")

    # --- 2. rustdoc source pages (stdlib .rs in HTML) ---------------------
    st = new_stats(); chunks = []
    src_offset = [0]
    quota = int(quotas_mb.get("rustdoc_src", 0) * 1e6)
    if quota > 0:
        for p in deterministic_order(list(iter_rustdoc_src(docs_root)),
                                     key=lambda p: p.as_posix()):
            if p.stat().st_size > max_file_bytes * 4:
                st["docs_considered"] += 1; st["skipped_large"] += 1
                continue
            rel = str(p.relative_to(docs_root / "src"))[:-len(".html")]
            if dry_run:
                st["docs_considered"] += 1; st["bytes_out"] += p.stat().st_size
                st["docs_written"] += 1
                if st["bytes_out"] >= quota:
                    break
                continue
            try:
                html = p.read_text(encoding="utf-8", errors="replace")
            except OSError:
                st["docs_considered"] += 1; st["skipped_unreadable"] += 1
                continue
            if not take("rustdoc_src", rel, extract_html_text(html, src_mode=True),
                        chunks, st, quota, src_offset):
                break
    stats["rustdoc_src"] = st
    if not dry_run and chunks:
        (out_dir / "rustdoc_src.txt").write_text("\n\n".join(chunks) + "\n", encoding="utf-8")

    # --- 3. mdBook docs (prose + code blocks) ------------------------------
    st = new_stats(); chunks = []
    docs_offset = [0]
    quota = int(quotas_mb.get("rust_docs", 0) * 1e6)
    if quota > 0:
        for label, p in deterministic_order(list(iter_docs_html(docs_root)),
                                            key=lambda lp: lp[1].as_posix()):
            if p.stat().st_size > max_file_bytes:
                st["docs_considered"] += 1; st["skipped_large"] += 1
                continue
            rel = f"{label}/{p.relative_to(docs_root).as_posix()}"
            if dry_run:
                st["docs_considered"] += 1; st["bytes_out"] += p.stat().st_size
                st["docs_written"] += 1
                if st["bytes_out"] >= quota:
                    break
                continue
            try:
                html = p.read_text(encoding="utf-8", errors="replace")
            except OSError:
                st["docs_considered"] += 1; st["skipped_unreadable"] += 1
                continue
            if not take("rust_docs", rel, extract_html_text(html), chunks, st, quota, docs_offset):
                break
    stats["rust_docs"] = st
    if not dry_run and chunks:
        (out_dir / "rust_docs.txt").write_text("\n\n".join(chunks) + "\n", encoding="utf-8")

    if not dry_run:
        with open(out_dir / "manifest.jsonl", "w", encoding="utf-8") as f:
            for rec in manifest:
                f.write(json.dumps(rec) + "\n")
    _vals = list(stats.values())
    stats["_total_bytes_out"] = sum(s["bytes_out"] for s in _vals)
    stats["_total_docs"] = sum(s["docs_written"] for s in _vals)
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def default_docs_root() -> Path:
    candidates = sorted(Path.home().glob(
        ".rustup/toolchains/*/share/doc/rust/html"))
    return candidates[0] if candidates else Path()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", default="data/code_corpus")
    p.add_argument("--cargo-root", default=str(Path.home() / ".cargo/registry/src"))
    p.add_argument("--docs-root", default=None, help="default: auto-detect rustup docs")
    p.add_argument("--cargo-mb", type=float, default=40)
    p.add_argument("--src-mb", type=float, default=20)
    p.add_argument("--docs-mb", type=float, default=20)
    p.add_argument("--max-file-mb", type=float, default=2.0)
    p.add_argument("--min-bytes", type=int, default=200)
    p.add_argument("--no-license-filter", action="store_true")
    p.add_argument("--per-crate-kb", type=float, default=300,
                   help="max extracted bytes per Cargo crate (diversity cap)")
    p.add_argument("--dry-run", action="store_true", help="inventory only: sizes/counts, no extraction")
    args = p.parse_args()

    docs_root = Path(args.docs_root) if args.docs_root else default_docs_root()
    quotas = {"cargo_rs": args.cargo_mb, "rustdoc_src": args.src_mb,
              "rust_docs": args.docs_mb}
    print(f"cargo root : {args.cargo_root}")
    print(f"docs root  : {docs_root}")
    print(f"quotas (MB): {quotas} dry_run={args.dry_run}\n")
    stats = build_corpus(Path(args.out_dir), Path(args.cargo_root), docs_root,
                         quotas, max_file_mb=args.max_file_mb,
                         min_bytes=args.min_bytes,
                         license_filter=not args.no_license_filter,
                         dry_run=args.dry_run, per_crate_kb=args.per_crate_kb)
    for src, st in stats.items():
        if src.startswith("_"):
            continue
        print(f"{src:12} docs={st['docs_written']:6d} bytes={st['bytes_out']/1e6:8.2f}MB "
              f"dup={st['skipped_dup']} small={st['skipped_small']} "
              f"large={st['skipped_large']} license={st['skipped_license']} "
              f"crate_cap={st.get('skipped_crate_cap', 0)} unreadable={st['skipped_unreadable']}")
    print(f"\nTOTAL: {stats['_total_docs']:,} docs, "
          f"{stats['_total_bytes_out']/1e6:.2f} MB -> {args.out_dir} "
          f"({'dry-run, nothing written except stats' if args.dry_run else 'manifest.jsonl + stats.json written'})")


if __name__ == "__main__":
    main()
