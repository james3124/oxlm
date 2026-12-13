"""Character-level tokenizer: the Phase-1 starting point.

One token per character. Terrible compression, perfect for learning:
you can *see* exactly what the model consumes. BPE arrives in Phase 2.
"""
from __future__ import annotations


class CharTokenizer:
    def __init__(self, text: str):
        chars = sorted(set(text))
        self.vocab = chars
        self.stoi = {ch: i for i, ch in enumerate(chars)}
        self.itos = {i: ch for ch, i in self.stoi.items()}
        self.vocab_size = len(chars)

    def encode(self, s: str) -> list[int]:
        return [self.stoi[c] for c in s if c in self.stoi]

    def decode(self, ids) -> str:
        return "".join(self.itos[int(i)] for i in ids)

    def to_dict(self) -> dict:
        return {"type": "char", "vocab": self.vocab}

    @classmethod
    def from_dict(cls, d: dict) -> "CharTokenizer":
        obj = cls.__new__(cls)
        obj.vocab = d["vocab"]
        obj.stoi = {ch: i for i, ch in enumerate(obj.vocab)}
        obj.itos = {i: ch for ch, i in obj.stoi.items()}
        obj.vocab_size = len(obj.vocab)
        return obj
