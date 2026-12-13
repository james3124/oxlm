"""Tokenizer factory shared by train.py / generate.py.

All tokenizers expose the same interface: encode(str)->list[int],
decode(list[int])->str, vocab_size. Char is Phase 1, BPE v2 is Phase 2,
BPE v3 (PickyBPE + SuperBPE events) is Phase 2c. The saved file's "type"
field selects the implementation, so `--tokenizer bpe` loads v2 or v3
files interchangeably; `bpe3` is accepted as an explicit alias.
"""
from __future__ import annotations

import json
from pathlib import Path

from .tokenizer_char import CharTokenizer
from .tokenizer_bpe import BPETokenizer
from .tokenizer_v3 import BPETokenizerV3


def tokenizer_from_dict(saved: dict):
    kind = saved.get("type", "char")
    if kind == "byte-level-bpe-v3":
        return BPETokenizerV3.from_dict(saved)
    if kind == "byte-level-bpe":
        return BPETokenizer.from_dict(saved)
    if kind == "char":
        return CharTokenizer.from_dict(saved)
    if "vocab" in saved:  # legacy checkpoints stored just {"vocab": [...]}
        return CharTokenizer.from_dict(saved)
    if "events" in saved:  # v3 dict without type field
        return BPETokenizerV3.from_dict(saved)
    raise ValueError(f"unknown saved tokenizer type: {kind!r}")


def load_tokenizer_file(path) -> object:
    """Load a tokenizer JSON file (v2 or v3) by inspecting its type."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return tokenizer_from_dict(data)


def load_train_tokenizer(kind: str, text: str, bpe_path: str | None = None):
    if kind == "char":
        return CharTokenizer(text)
    if kind in ("bpe", "bpe3"):
        if not bpe_path:
            raise ValueError("--tokenizer bpe requires --tokenizer-path tokenizer/bpe.json")
        return load_tokenizer_file(bpe_path)
    raise ValueError(f"unknown tokenizer: {kind}")


def tokenizer_from_checkpoint(saved: dict):
    """Rebuild a tokenizer from the dict stored inside a checkpoint."""
    return tokenizer_from_dict(saved)


def load_tokenizer(source: str):
    """Load a tokenizer by local path OR Hugging Face repo id.

    >>> from nexai import load_tokenizer
    >>> tok = load_tokenizer("tokenizer/code_bpe_v2_16k.json")   # local file
    >>> tok = load_tokenizer("nexai/code-bpe-16k")               # HF Hub (needs: pip install nexai[hub])
    >>> ids = tok.encode("fn main() { println!(\\"hi\\"); }")
    >>> text = tok.decode(ids)
    """
    p = Path(source)
    if p.exists() or source.endswith(".json"):
        return load_tokenizer_file(p)
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as e:
        raise RuntimeError(
            f"{source!r} is not a local file, and huggingface_hub is not installed. "
            "Install the hub extra (`pip install nexai[hub]`) to load tokenizers by repo id."
        ) from e
    local = hf_hub_download(repo_id=source, filename="tokenizer.json")
    return load_tokenizer_file(local)


def load_bundled_tokenizer(name: str | None = None):
    """Load a tokenizer JSON bundled inside the installed package (nexai/data/).

    >>> from nexai import load_bundled_tokenizer
    >>> tok = load_bundled_tokenizer()            # code tokenizer if present, else Shakespeare v3 demo
    >>> tok = load_bundled_tokenizer("shakespeare_bpe_v3")
    """
    from importlib.resources import files

    data_dir = files("nexai") / "data"
    if name:
        filename = name if name.endswith(".json") else f"{name}.json"
    else:
        filename = next(
            (c for c in ("code_bpe_v2_16k.json", "code_bpe_v2_8k.json",
                         "shakespeare_bpe_v3.json")
             if (data_dir / c).is_file()),
            "code_bpe_v2_16k.json")
    text = (data_dir / filename).read_text(encoding="utf-8")
    return tokenizer_from_dict(json.loads(text))
