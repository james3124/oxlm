#!/usr/bin/env python3
"""Build `oxlm-code.zip` for the Kaggle dataset (see docs/KAGGLE.md).

The Kaggle notebook extracts this zip to /kaggle/working/oxlm_src and runs
`pip install -e .` there, so the archive root must contain pyproject.toml
(plus README.md, which pyproject.toml references as the readme).

Packages the working tree — not git HEAD — so uncommitted feature work is
included. Only what the training/generation cells need: the package (with
its bundled tokenizer JSONs), configs/, scripts/, pyproject.toml, README.md.
docs/, data/, tests/ and checkpoints are excluded (size / not needed).

Deterministic: sorted entries, fixed timestamps, fixed permissions — the
same tree always produces the same zip, so dataset versions diff cleanly.

Usage:
    python scripts/build_kaggle_zip.py            # -> oxlm-code.zip
    python scripts/build_kaggle_zip.py --out /tmp/oxlm-code.zip

Then upload as a new version of the Kaggle dataset and push the kernel
(docs/KAGGLE.md sections 1-2).
"""
from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INCLUDE_DIRS = ["oxlm", "configs", "scripts"]
INCLUDE_FILES = ["pyproject.toml", "README.md"]
SKIP_PARTS = {"__pycache__", ".pytest_cache", ".mypy_cache"}
SKIP_SUFFIXES = {".pyc", ".pyo"}


def _entries() -> list[Path]:
    files = [Path(f) for f in INCLUDE_FILES]
    for d in INCLUDE_DIRS:
        for p in (ROOT / d).rglob("*"):
            rel = p.relative_to(ROOT)
            if not p.is_file():
                continue
            if SKIP_PARTS & set(rel.parts) or p.suffix in SKIP_SUFFIXES:
                continue
            files.append(rel)
    return sorted(files, key=lambda p: p.as_posix())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="oxlm-code.zip", help="output zip path")
    args = ap.parse_args()
    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out

    entries = _entries()
    missing = [str(p) for p in entries if not (ROOT / p).is_file()]
    if missing:
        raise SystemExit(f"missing expected files: {missing}")

    stamp = (2026, 1, 1, 0, 0, 0)  # fixed: reproducible archive
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for rel in entries:
            info = zipfile.ZipInfo(rel.as_posix(), date_time=stamp)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            zf.writestr(info, (ROOT / rel).read_bytes())

    names = {p.as_posix() for p in entries}
    for required in ("pyproject.toml", "README.md", "oxlm/model.py",
                     "oxlm/data/code_bpe_v2_16k.json", "configs/tiny.json"):
        if required not in names:
            raise SystemExit(f"archive is missing required entry: {required}")
    print(f"wrote {out} ({len(entries)} files, {out.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
