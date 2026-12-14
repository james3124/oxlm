//! Shared constants/helpers ported from `oxlm/tokenizer_bpe.py`.
//!
//! The regex pattern string is part of the on-disk tokenizer format: files
//! store the pattern they were trained under, and loading must use the
//! stored pattern, not today's default (same rule as Python).

/// Llama-3-style pre-tokenizer pattern (Python `re` rendering). Stored
/// verbatim in tokenizer JSON; compiled with fancy-regex here (the pattern
/// contains the lookahead `(?!\S)`, which the plain `regex` crate rejects).
pub const PATTERN: &str =
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)| ?[^\W\d]+|\d{1,3}| ?[^\s\w]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

pub const NAMED_SPECIALS: &[&str] = &[
    "<|bos|>",
    "<|eos|>",
    "<|pad|>",
    "<|eot|>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<|tool_call|>",
    "<|tool_result|>",
    "<|thinking|>",
    "<|endoftext|>",
];

pub const NUM_RESERVED_SPECIALS: usize = 256;

/// Named specials first, then reserved fillers to `total` (Llama-3 style).
pub fn build_default_specials(total: usize) -> Result<Vec<String>, String> {
    if total < NAMED_SPECIALS.len() {
        return Err(format!(
            "total={total} cannot fit {} named specials",
            NAMED_SPECIALS.len()
        ));
    }
    let mut out: Vec<String> = NAMED_SPECIALS.iter().map(|s| s.to_string()).collect();
    for i in 0..(total - NAMED_SPECIALS.len()) {
        out.push(format!("<|reserved_special_token_{i}|>"));
    }
    Ok(out)
}

pub fn default_specials() -> Vec<String> {
    build_default_specials(NUM_RESERVED_SPECIALS).expect("256 >= named specials")
}

/// Which special-token strings `encode` should treat as control tokens.
/// Mirrors the Python `allowed_special` argument:
/// `False` -> None, `True`/`"all"` -> All, `"tok"` or `["tok", ...]` -> List.
#[derive(Debug, Clone, PartialEq)]
pub enum AllowedSpecial {
    None,
    All,
    List(Vec<String>),
}

impl Default for AllowedSpecial {
    fn default() -> Self {
        AllowedSpecial::None
    }
}

/// Merge every non-overlapping occurrence of `pair` in `ids`, left to right
/// (Python `_merge_ids`).
pub fn merge_ids(ids: &[u32], pair: (u32, u32), new_id: u32) -> Vec<u32> {
    let mut out = Vec::with_capacity(ids.len());
    let mut i = 0;
    while i < ids.len() {
        if i + 1 < ids.len() && ids[i] == pair.0 && ids[i + 1] == pair.1 {
            out.push(new_id);
            i += 2;
        } else {
            out.push(ids[i]);
            i += 1;
        }
    }
    out
}

/// Resolve the active special strings for an encode call, in tokenizer
/// special-token order (Python `_active_specials`).
pub fn active_specials(
    allowed: &AllowedSpecial,
    special_tokens: &[String],
    special_to_id: &std::collections::HashMap<String, u32>,
) -> Vec<String> {
    match allowed {
        AllowedSpecial::All => special_tokens.to_vec(),
        AllowedSpecial::None => Vec::new(),
        AllowedSpecial::List(list) => {
            list.iter().filter(|s| special_to_id.contains_key(*s)).cloned().collect()
        }
    }
}

/// One segment of `split_specials` output.
#[derive(Debug, Clone, PartialEq)]
pub enum SplitSegment {
    Plain(String),
    Special(String),
}

/// Scan `text` left-to-right, splitting out active special strings exactly
/// like the Python `re.split("(" + "|".join(escape(s)) + ")", text)` does:
/// earliest occurrence wins; ties broken by order in `active`.
pub fn split_specials(text: &str, active: &[String]) -> Vec<SplitSegment> {
    if active.is_empty() {
        return vec![SplitSegment::Plain(text.to_string())];
    }
    let mut out: Vec<SplitSegment> = Vec::new();
    let mut pos = 0usize;
    while pos < text.len() {
        // Find earliest match of any active special at or after pos.
        let mut best: Option<(usize, usize)> = None; // (byte_idx, active_order)
        for (order, s) in active.iter().enumerate() {
            if let Some(rel) = text[pos..].find(s.as_str()) {
                let idx = pos + rel;
                let better = match best {
                    None => true,
                    Some((bidx, border)) => idx < bidx || (idx == bidx && order < border),
                };
                if better {
                    best = Some((idx, order));
                }
            }
        }
        match best {
            None => {
                out.push(SplitSegment::Plain(text[pos..].to_string()));
                break;
            }
            Some((idx, order)) => {
                if idx > pos {
                    out.push(SplitSegment::Plain(text[pos..idx].to_string()));
                }
                let s = active[order].clone();
                pos = idx + s.len();
                out.push(SplitSegment::Special(s));
            }
        }
    }
    out
}

/// Human-readable token view like Python `token_preview`: the decoded
/// string when valid UTF-8, else a Python-style `b'\\xNN'` repr.
pub fn token_preview(bytes: &[u8]) -> String {
    match std::str::from_utf8(bytes) {
        Ok(s) => s.to_string(),
        Err(_) => {
            let mut out = String::from("b'");
            for &b in bytes {
                if b == b'\'' {
                    out.push_str("\\'");
                } else if b == b'\\' {
                    out.push_str("\\\\");
                } else if (0x20..0x7f).contains(&b) {
                    out.push(b as char);
                } else {
                    out.push_str(&format!("\\x{b:02x}"));
                }
            }
            out.push('\'');
            out
        }
    }
}

/// Split text into blank-line-separated paragraphs, delimiters attached.
/// Consecutive blank lines stay in the same paragraph (Python
/// `tokenizer_v3.split_paragraphs`): a paragraph ends after a blank line
/// that is the last line or is followed by a non-blank line.
pub fn split_paragraphs(text: &str) -> Vec<String> {
    let lines: Vec<&str> = text.split_inclusive('\n').collect();
    // split_inclusive('\n') differs from Python splitlines(True) only for
    // exotic line boundaries (\r, \x0b, ...). Handle \r\n already covered
    // (line includes \r\n). Acceptable parity boundary, pinned by tests.
    let is_blank = |l: &str| l.trim().is_empty();
    let mut units = Vec::new();
    let mut cur = String::new();
    for (i, line) in lines.iter().enumerate() {
        cur.push_str(line);
        if is_blank(line) && (i + 1 == lines.len() || !is_blank(lines[i + 1])) {
            units.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        units.push(cur);
    }
    units
}
