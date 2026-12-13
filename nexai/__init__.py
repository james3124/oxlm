"""NexAi — build your own LLM, starting small.

Lazy imports: the tokenizer is pure stdlib and must work before
PyTorch is installed, so GPT is only imported on demand.
"""
__all__ = ["GPT", "GPTConfig", "CharTokenizer", "BPETokenizer", "BPETokenizerV3",
           "load_tokenizer", "load_bundled_tokenizer"]
__version__ = "0.1.0"


def __getattr__(name):
    if name in ("load_tokenizer", "load_bundled_tokenizer"):
        from .tokenizers import load_bundled_tokenizer, load_tokenizer
        return {"load_tokenizer": load_tokenizer,
                "load_bundled_tokenizer": load_bundled_tokenizer}[name]
    if name in ("BPETokenizerV3",):
        from .tokenizer_v3 import BPETokenizerV3
        return BPETokenizerV3
    if name in ("BPETokenizer",):
        from .tokenizer_bpe import BPETokenizer
        return BPETokenizer
    if name in ("CharTokenizer",):
        from .tokenizer_char import CharTokenizer
        return CharTokenizer
    if name in ("GPT", "GPTConfig"):
        from .model import GPT, GPTConfig
        return {"GPT": GPT, "GPTConfig": GPTConfig}[name]
    raise AttributeError(f"module 'nexai' has no attribute {name!r}")
