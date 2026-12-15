#!/usr/bin/env python3
"""Convert a Hugging Face JSON/JSONL dataset into oxlm packing layout.

Targets datasets that ship records in the common chat and document shapes:
- ShareGPT: {"conversations": [{"from": "system|human|gpt", "value": ...}]}
- Instruction/IO: {"Instruction": ..., "Input": ..., "Output": ...}
- OpenAI messages: {"messages": [{"role": ..., "content": ...}]}
- Flat single turn: {"system": ..., "user": ..., "assistant": ...}
- Text chunks: {"text": ...} (e.g. PDF chunk dumps)

Each record is rendered to plain text with section headers (no special
tokens), deduplicated by content hash, and written as <source>.txt plus
manifest.jsonl (byte offsets, exactly the layout scripts/pack_corpus.py
reads). Feed the result to pack_corpus.py to get trainable shards.

Usage:
  python scripts/hf_to_corpus.py --in-dir /path/to/hf/files \
      --out-dir data/cyber_corpus --source cyber
  python scripts/pack_corpus.py --corpus-dir data/cyber_corpus \
      --tokenizer oxlm/data/code_bpe_v2_16k.json \
      --out data/cyber_corpus/pack --shuffle-docs

Gated datasets need an accepted HF gate + token; download with:
  hf download Vyber07/cyber-security --repo-type dataset --local-dir <dir>
(or any other authenticated download method).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

SECTION_SYSTEM = "### System:"
SECTION_USER = "### User:"
SECTION_ASSISTANT = "### Assistant:"
SECTION_INSTRUCTION = "### Instruction:"
SECTION_INPUT = "### Input:"
SECTION_OUTPUT = "### Output:"

_ROLE_HEADERS = {
    "system": SECTION_SYSTEM,
    "human": SECTION_USER,
    "user": SECTION_USER,
    "gpt": SECTION_ASSISTANT,
    "assistant": SECTION_ASSISTANT,
}


def _get(rec: dict, *names: str):
    for n in names:
        if n in rec and rec[n] is not None:
            return rec[n]
    return None


def _render_conversations(turns) -> str | None:
    if not isinstance(turns, list) or not turns:
        return None
    blocks = []
    for turn in turns:
        if not isinstance(turn, dict):
            continue
        role = str(turn.get("from", "")).strip().lower()
        value = turn.get("value")
        if not isinstance(value, str) or not value.strip():
            continue
        header = _ROLE_HEADERS.get(role, f"### {role.title() if role else 'Turn'}:")
        blocks.append(f"{header}\n{value.strip()}")
    return "\n".join(blocks) if blocks else None


def _render_instruction_io(rec: dict) -> str | None:
    instruction = _get(rec, "Instruction", "instruction")
    output = _get(rec, "Output", "output", "Response", "response")
    inp = _get(rec, "Input", "input")
    if not isinstance(instruction, str) and not isinstance(output, str):
        return None
    blocks = []
    if isinstance(instruction, str) and instruction.strip():
        blocks.append(f"{SECTION_INSTRUCTION}\n{instruction.strip()}")
    if isinstance(inp, str) and inp.strip():
        blocks.append(f"{SECTION_INPUT}\n{inp.strip()}")
    if isinstance(output, str) and output.strip():
        blocks.append(f"{SECTION_OUTPUT}\n{output.strip()}")
    return "\n".join(blocks) if blocks else None


def render_record(rec) -> str | None:
    """Render one dataset record to training text, or None if unsupported."""
    if not isinstance(rec, dict):
        return None
    conv = _get(rec, "conversations", "Conversations")
    if conv is not None:
        return _render_conversations(conv)
    messages = _get(rec, "messages", "Messages")
    if messages is not None:
        return _render_messages(messages)
    if "user" in rec or "assistant" in rec:
        single = _render_single_turn(rec)
        if single:
            return single
    instruction_io = _render_instruction_io(rec)
    if instruction_io:
        return instruction_io
    return _render_text_chunk(rec)


def _content_text(value) -> str | None:
    """Flatten OpenAI-style message content: str or a list of text parts."""
    if isinstance(value, str):
        return value.strip() or None
    if isinstance(value, list):
        parts = []
        for part in value:
            text = part if isinstance(part, str) else (
                part.get("text") if isinstance(part, dict) else None)
            if isinstance(text, str) and text.strip():
                parts.append(text.strip())
        return "\n".join(parts) if parts else None
    return None


def _render_messages(messages) -> str | None:
    """Render {"role", "content"} message lists (OpenAI shape)."""
    if not isinstance(messages, list) or not messages:
        return None
    blocks = []
    has_user = has_assistant = False
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role", "")).strip().lower()
        content = _content_text(msg.get("content"))
        if not content:
            continue
        header = _ROLE_HEADERS.get(
            role, f"### {role.title() if role else 'Turn'}:")
        has_user = has_user or role in ("user", "human")
        has_assistant = has_assistant or role in ("assistant", "gpt")
        blocks.append(f"{header}\n{content}")
    if not blocks or not has_user or not has_assistant:
        return None
    return "\n".join(blocks)


def _render_single_turn(rec: dict) -> str | None:
    """Render flat {"system", "user", "assistant"} records."""
    user = rec.get("user")
    assistant = rec.get("assistant")
    if not isinstance(user, str) or not user.strip():
        return None
    if not isinstance(assistant, str) or not assistant.strip():
        return None
    blocks = []
    system = rec.get("system")
    if isinstance(system, str) and system.strip():
        blocks.append(f"{SECTION_SYSTEM}\n{system.strip()}")
    blocks.append(f"{SECTION_USER}\n{user.strip()}")
    blocks.append(f"{SECTION_ASSISTANT}\n{assistant.strip()}")
    return "\n".join(blocks)


def _render_text_chunk(rec: dict) -> str | None:
    """Render plain text chunks, e.g. {"id", "source", "text"}."""
    text = _get(rec, "text", "Text")
    if not isinstance(text, str):
        return None
    return text.strip() or None


def _iter_file_records(path: Path):
    """Yield records from a .json/.jsonl file.

    .jsonl is streamed line-by-line so a multi-GB file never has to sit in
    RAM as one string. A malformed line yields None (the caller counts it as
    skipped); a malformed .json document falls back to the same line scan.
    """
    if path.suffix.lower() == ".jsonl":
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    yield None
        return

    text = path.read_text(encoding="utf-8", errors="replace")
    stripped = text.lstrip()
    if stripped.startswith("[") or stripped.startswith("{"):
        try:
            obj = json.loads(text)
        except json.JSONDecodeError:
            obj = None
        if obj is not None:
            if isinstance(obj, list):
                yield from obj
                return
            if isinstance(obj, dict):
                # Unwrap common single-key containers ({"data": [...]}).
                for key in ("data", "records", "rows"):
                    inner = obj.get(key)
                    if isinstance(inner, list):
                        yield from inner
                        return
                yield obj
                return
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            yield json.loads(line)
        except json.JSONDecodeError:
            yield None


def convert_dir(in_dir: Path, out_dir: Path, source_name: str = "cyber",
                max_mb: float | None = None) -> dict:
    """Render every record under in_dir into <out_dir>/<source_name>.txt +
    manifest.jsonl. max_mb caps the corpus text size (None = no cap). Returns
    stats (docs, records, duplicates, skipped, over_budget, bytes).

    Documents are written as they are converted (bounded memory), joined by
    exactly one blank line, so the output matches b"\\n\\n".join(docs).
    """
    files = sorted(p for p in in_dir.rglob("*") if p.suffix.lower() in (".json", ".jsonl"))
    if not files:
        raise SystemExit(f"no .json/.jsonl files under {in_dir}")
    manifest: list[dict] = []
    seen: set[str] = set()
    max_bytes = int(max_mb * 1e6) if max_mb else None
    stats = {"records": 0, "docs": 0, "duplicates": 0, "skipped": 0,
             "over_budget": 0, "bytes": 0}
    out_dir.mkdir(parents=True, exist_ok=True)
    txt_path = out_dir / f"{source_name}.txt"
    pos = 0
    with open(txt_path, "wb") as out:
        for path in files:
            rel = path.relative_to(in_dir).as_posix()
            for idx, rec in enumerate(_iter_file_records(path)):
                stats["records"] += 1
                rendered = render_record(rec)
                if not rendered:
                    stats["skipped"] += 1
                    continue
                doc = rendered.encode("utf-8")
                digest = hashlib.sha256(doc).hexdigest()
                if digest in seen:
                    stats["duplicates"] += 1
                    continue
                seen.add(digest)
                sep = 2 if manifest else 0
                if (max_bytes is not None and manifest
                        and pos + sep + len(doc) > max_bytes):
                    stats["over_budget"] += 1
                    continue
                if sep:
                    out.write(b"\n\n")
                    pos += sep
                manifest.append({
                    "source": source_name,
                    "path": f"{rel}#{idx}",
                    "sha256": digest,
                    "bytes": len(doc),
                    "offset": pos,
                    "length": len(doc),
                })
                out.write(doc)
                pos += len(doc)
    if not manifest:
        txt_path.unlink(missing_ok=True)
        raise SystemExit("no supported records (ShareGPT or Instruction/IO) found")

    with open(out_dir / "manifest.jsonl", "w", encoding="utf-8") as f:
        for rec in manifest:
            f.write(json.dumps(rec) + "\n")
    stats["docs"] = len(manifest)
    stats["bytes"] = pos
    stats["files"] = len(files)
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(f"converted {stats['records']:,} records from {stats['files']} files -> "
          f"{stats['docs']:,} docs, {stats['bytes']:,} bytes "
          f"({stats['duplicates']} dups, {stats['skipped']} skipped, "
          f"{stats['over_budget']} over budget)")
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in-dir", required=True, help="directory of .json/.jsonl files")
    ap.add_argument("--out-dir", required=True, help="corpus dir (txt + manifest)")
    ap.add_argument("--source", default="cyber", help="source name (default: cyber)")
    ap.add_argument("--max-mb", type=float, default=None,
                    help="cap corpus text size in MB (default: no cap)")
    args = ap.parse_args()
    convert_dir(Path(args.in_dir), Path(args.out_dir), args.source, max_mb=args.max_mb)


if __name__ == "__main__":
    main()
