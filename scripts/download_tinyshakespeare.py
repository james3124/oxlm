#!/usr/bin/env python3
"""Download tiny Shakespeare (~1MB, the classic Karpathy nanoGPT corpus)."""
import urllib.request
from pathlib import Path

URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
OUT = Path("data/tinyshakespeare.txt")

if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {URL} -> {OUT}")
    urllib.request.urlretrieve(URL, OUT)
    print(f"done: {OUT.stat().st_size:,} bytes")
