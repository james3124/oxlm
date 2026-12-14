//! Pre-tokenization over the *stored* pattern.
//!
//! Python: `re.compile(pattern).findall(text)` — the pattern covers every
//! character, so `"".join(findall(t)) == t`.
//!
//! Why a hand-written scanner for the two shipped patterns instead of
//! fancy-regex? Python's `\w` is `str.isalnum() or '_'` — combining marks
//! (category Mn) are NOT word chars, so `"e\u0301"` splits as `"e"` +
//! `"\u0301"`. Rustregex/fancy-regex `\w` follows UAX#29 and *includes*
//! Mn, silently changing token boundaries. The scanner below implements
//! the exact alternation order/priority of the patterns with
//! Python-like char classes:
//!   - word  = `c.is_alphanumeric() || c == '_'` (Rust std approx. of
//!     Python `isalnum`, also excludes Mn marks)
//!   - digit = ASCII `0-9` (Python `\d` is Unicode Nd; non-ASCII decimal
//!     digits are classified as word-nondigit here — documented approx.,
//!     irrelevant for code/English corpora, pinned by oracle tests)
//!   - space = Rust `White_Space` plus U+001C..U+001F (Python `isspace`)
//! Unknown patterns fall back to fancy-regex (the pattern contains a
//! lookahead, so the plain `regex` crate cannot compile it).

use fancy_regex::Regex;

/// The v1 pattern carried by `bpe_v1.json` / `shakespeare_bpe_v1.json`.
pub const V1_PATTERN: &str =
    r"'(?:s|t|re|ve|m|ll|d)| ?\w+| ?\d+| ?[^\s\w]+|\s+(?!\S)|\s+";

const CONTRACTIONS: [&str; 7] = ["s", "t", "re", "ve", "m", "ll", "d"];

#[derive(Clone)]
enum Repr {
    Fancy(Regex),
    ScanV2,
    ScanV1,
}

#[derive(Clone)]
pub struct Pretokenizer {
    repr: Repr,
    pub pattern: String,
}

impl std::fmt::Debug for Pretokenizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Pretokenizer").field("pattern", &self.pattern).finish()
    }
}

fn is_py_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}
fn is_word(c: char) -> bool {
    c == '_' || c.is_alphanumeric()
}
fn is_nd(c: char) -> bool {
    c.is_ascii_digit()
}

impl Pretokenizer {
    pub fn new(pattern: &str) -> Result<Self, String> {
        let repr = if pattern == crate::common::PATTERN {
            Repr::ScanV2
        } else if pattern == V1_PATTERN {
            Repr::ScanV1
        } else {
            Repr::Fancy(
                Regex::new(pattern)
                    .map_err(|e| format!("invalid pre-tokenizer pattern: {e}"))?,
            )
        };
        Ok(Self { repr, pattern: pattern.to_string() })
    }

    pub fn findall(&self, text: &str) -> Vec<String> {
        match &self.repr {
            Repr::ScanV2 => scan(text, false),
            Repr::ScanV1 => scan(text, true),
            Repr::Fancy(re) => {
                let mut out = Vec::new();
                for m in re.find_iter(text) {
                    match m {
                        Ok(m) => out.push(m.as_str().to_string()),
                        Err(_) => break,
                    }
                }
                out
            }
        }
    }
}

/// Alternation-order scanner. `v1=true` selects the v1 pattern's
/// alternatives; `false` the v2 (Llama-3-style) pattern.
fn scan(text: &str, v1: bool) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let mut byte_pos: Vec<usize> = text.char_indices().map(|(i, _)| i).collect();
    byte_pos.push(text.len());
    let slice = |a: usize, b: usize| text[byte_pos[a]..byte_pos[b]].to_string();

    let n = chars.len();
    let mut out: Vec<String> = Vec::new();
    let mut i = 0usize;
    while i < n {
        let start = i;
        // Alt 1: contractions (v2 case-insensitive, v1 case-sensitive).
        if chars[i] == '\'' {
            let mut matched: Option<usize> = None;
            for suf in CONTRACTIONS {
                let slen = suf.len();
                if i + 1 + slen <= n {
                    let cand: String = chars[i + 1..i + 1 + slen].iter().collect();
                    let ok = if v1 {
                        cand == suf
                    } else {
                        cand.eq_ignore_ascii_case(suf)
                    };
                    if ok {
                        matched = Some(1 + slen);
                        break;
                    }
                }
            }
            if let Some(len) = matched {
                i += len;
                out.push(slice(start, i));
                continue;
            }
        }
        // Alt 2: optional space + word run (v2 excludes digits, v1 includes).
        {
            let mut j = i;
            if chars[j] == ' ' {
                j += 1;
            }
            let mut k = j;
            while k < n && is_word(chars[k]) && (v1 || !is_nd(chars[k])) {
                k += 1;
            }
            if k > j {
                i = k;
                out.push(slice(start, i));
                continue;
            }
        }
        // Alt 3: digits (v2: `\d{1,3}` no leading space; v1: ` ?\d+`).
        {
            let mut j = i;
            if v1 && chars[j] == ' ' {
                j += 1;
            }
            let mut k = j;
            while k < n && is_nd(chars[k]) && (v1 || k - j < 3) {
                k += 1;
            }
            if k > j {
                i = k;
                out.push(slice(start, i));
                continue;
            }
        }
        // Alt 4: optional space + punctuation run (v2 absorbs trailing newlines).
        {
            let mut j = i;
            if chars[j] == ' ' {
                j += 1;
            }
            let mut k = j;
            while k < n && !is_py_space(chars[k]) && !is_word(chars[k]) {
                k += 1;
            }
            if k > j {
                if !v1 {
                    while k < n && (chars[k] == '\r' || chars[k] == '\n') {
                        k += 1;
                    }
                }
                i = k;
                out.push(slice(start, i));
                continue;
            }
        }
        // Whitespace alternatives.
        if is_py_space(chars[i]) {
            let mut run_end = i;
            while run_end < n && is_py_space(chars[run_end]) {
                run_end += 1;
            }
            let end = if !v1 {
                // `\s*[\r\n]+`: up to and including the last CR/LF in the run.
                match (i..run_end).rev().find(|&k| chars[k] == '\r' || chars[k] == '\n') {
                    Some(last_nl) => last_nl + 1,
                    None => {
                        if run_end == n || run_end - i < 2 {
                            run_end
                        } else {
                            run_end - 1
                        }
                    }
                }
            } else if run_end == n || run_end - i < 2 {
                run_end
            } else {
                // `\s+(?!\S)`: all but the last whitespace char.
                run_end - 1
            };
            i = end;
            out.push(slice(start, i));
            continue;
        }
        // Coverage fallback (unreachable for the shipped patterns).
        i += 1;
        out.push(slice(start, i));
    }
    out
}

pub fn pretokenize(text: &str) -> Vec<String> {
    // Callers that loop should hold a `Pretokenizer`; this convenience
    // mirrors Python's module-level `pretokenize()` for one-off use.
    match Pretokenizer::new(crate::common::PATTERN) {
        Ok(p) => p.findall(text),
        Err(_) => vec![text.to_string()],
    }
}
