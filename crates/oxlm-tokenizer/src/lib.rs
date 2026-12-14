//! OxLM tokenizers in Rust: char (Phase 1), byte-level BPE v2 (Phase 2),
//! and BPE v3 with PickyBPE + SuperBPE events. Pure stdlib+serde/fancy-regex
//! — no ML framework dependency, like the Python tokenizer.
//!
//! On-disk JSON formats are byte-compatible with the Python implementation:
//! every file in `tokenizer/` / `oxlm/data/` loads here, and files saved
//! here load in Python.

pub mod bpe_v2;
pub mod bpe_v3;
pub mod char_tok;
pub mod common;
pub mod pretokenize;
pub mod train_v2;
pub mod train_v3;

pub use bpe_v2::BPETokenizer;
pub use bpe_v3::{BPETokenizerV3, Event};
pub use char_tok::CharTokenizer;
pub use common::{AllowedSpecial, PATTERN};

use serde_json::Value;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// Any of the three tokenizer kinds behind one interface (the Rust port of
/// the Python factory in `oxlm/tokenizers.py`).
#[derive(Debug)]
pub enum AnyTokenizer {
    Char(CharTokenizer),
    Bpe(BPETokenizer),
    BpeV3(BPETokenizerV3),
}

impl AnyTokenizer {
    pub fn vocab_size(&self) -> u32 {
        match self {
            AnyTokenizer::Char(t) => t.vocab_size(),
            AnyTokenizer::Bpe(t) => t.vocab_size,
            AnyTokenizer::BpeV3(t) => t.vocab_size,
        }
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        self.encode_with_specials(text, &AllowedSpecial::None)
    }

    pub fn encode_with_specials(&self, text: &str, allowed: &AllowedSpecial) -> Vec<u32> {
        match self {
            AnyTokenizer::Char(t) => t.encode_with_specials(text, allowed),
            AnyTokenizer::Bpe(t) => t.encode_with_specials(text, allowed),
            AnyTokenizer::BpeV3(t) => t.encode_with_specials(text, allowed),
        }
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        match self {
            AnyTokenizer::Char(t) => t.decode(ids),
            AnyTokenizer::Bpe(t) => t.decode(ids),
            AnyTokenizer::BpeV3(t) => t.decode(ids),
        }
    }

    /// Special-token name -> id, for BPE kinds (char has none).
    pub fn special_to_id(&self) -> Option<&HashMap<String, u32>> {
        match self {
            AnyTokenizer::Char(_) => None,
            AnyTokenizer::Bpe(t) => Some(&t.special_to_id),
            AnyTokenizer::BpeV3(t) => Some(&t.special_to_id),
        }
    }

    pub fn special_id(&self, tok: &str) -> Option<u32> {
        self.special_to_id().and_then(|m| m.get(tok).copied())
    }

    pub fn special_tokens(&self) -> Option<&Vec<String>> {
        match self {
            AnyTokenizer::Char(_) => None,
            AnyTokenizer::Bpe(t) => Some(&t.special_tokens),
            AnyTokenizer::BpeV3(t) => Some(&t.special_tokens),
        }
    }

    pub fn to_dict(&self) -> Value {
        match self {
            AnyTokenizer::Char(t) => t.to_dict(),
            AnyTokenizer::Bpe(t) => t.to_dict(),
            AnyTokenizer::BpeV3(t) => t.to_dict(),
        }
    }

    pub fn token_preview(&self, token_id: u32) -> String {
        match self {
            AnyTokenizer::Char(t) => t
                .vocab
                .get(token_id as usize)
                .map(|c| c.to_string())
                .unwrap_or_default(),
            AnyTokenizer::Bpe(t) => t.token_preview(token_id),
            AnyTokenizer::BpeV3(t) => t.token_preview(token_id),
        }
    }
}

/// Build a tokenizer from a saved dict — dispatch order mirrors Python
/// `tokenizer_from_dict`: `type` field first, then legacy `{"vocab": ...}`
/// (char), then v3-shaped dicts with `events` but no `type`.
pub fn tokenizer_from_dict(saved: &Value) -> Result<AnyTokenizer, String> {
    let kind = saved.get("type").and_then(|v| v.as_str()).unwrap_or("char");
    match kind {
        "byte-level-bpe-v3" => {
            return Ok(AnyTokenizer::BpeV3(BPETokenizerV3::from_dict(saved)?));
        }
        "byte-level-bpe" => {
            return Ok(AnyTokenizer::Bpe(BPETokenizer::from_dict(saved)?));
        }
        "char" => {
            return Ok(AnyTokenizer::Char(CharTokenizer::from_dict(saved)?));
        }
        _ => {}
    }
    if saved.get("vocab").is_some() {
        return Ok(AnyTokenizer::Char(CharTokenizer::from_dict(saved)?));
    }
    if saved.get("events").is_some() {
        return Ok(AnyTokenizer::BpeV3(BPETokenizerV3::from_dict(saved)?));
    }
    Err(format!("unknown saved tokenizer type: '{kind}'"))
}

pub fn load_tokenizer_file<P: AsRef<Path>>(path: P) -> Result<AnyTokenizer, String> {
    let text = std::fs::read_to_string(path.as_ref()).map_err(|e| e.to_string())?;
    let data: Value =
        serde_json::from_str(&text).map_err(|e| format!("invalid tokenizer JSON: {e}"))?;
    tokenizer_from_dict(&data)
}

/// `kind` is `char`, `bpe`, or `bpe3` (bpe/bpe3 auto-detect v2 vs v3 from
/// the file). Mirrors Python `load_train_tokenizer`. For `char`, the
/// vocabulary is built from `text`.
pub fn load_train_tokenizer(
    kind: &str,
    text: &str,
    bpe_path: Option<&Path>,
) -> Result<AnyTokenizer, String> {
    match kind {
        "char" => Ok(AnyTokenizer::Char(CharTokenizer::new(text))),
        "bpe" | "bpe3" => {
            let p = bpe_path.ok_or_else(|| {
                "--tokenizer bpe requires --tokenizer-path tokenizer/bpe.json".to_string()
            })?;
            load_tokenizer_file(p)
        }
        other => Err(format!("unknown tokenizer: {other}")),
    }
}

/// Directories searched for the bundled tokenizers (the repo's `oxlm/data/`).
fn bundled_candidates() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Ok(manifest) = std::env::var("CARGO_MANIFEST_DIR") {
        dirs.push(PathBuf::from(manifest).join("../../oxlm/data"));
    }
    // Compile-time manifest dir works even when the env var is absent.
    dirs.push(
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../oxlm/data"),
    );
    dirs.push(PathBuf::from("oxlm/data"));
    dirs.push(PathBuf::from("../oxlm/data"));
    dirs.push(PathBuf::from("../../oxlm/data"));
    dirs
}

/// Load a tokenizer bundled in `oxlm/data/`. With no name, prefers
/// `code_bpe_v2_16k.json`, then `code_bpe_v2_8k.json`, then
/// `shakespeare_bpe_v3.json` (Python `load_bundled_tokenizer` order).
pub fn load_bundled_tokenizer(name: Option<&str>) -> Result<AnyTokenizer, String> {
    let filename = match name {
        Some(n) if n.ends_with(".json") => n.to_string(),
        Some(n) => format!("{n}.json"),
        None => "code_bpe_v2_16k.json".to_string(),
    };
    let fallbacks = [
        "code_bpe_v2_16k.json",
        "code_bpe_v2_8k.json",
        "shakespeare_bpe_v3.json",
    ];
    for dir in bundled_candidates() {
        if name.is_some() {
            let p = dir.join(&filename);
            if p.is_file() {
                return load_tokenizer_file(p);
            }
        } else {
            for cand in fallbacks {
                let p = dir.join(cand);
                if p.is_file() {
                    return load_tokenizer_file(p);
                }
            }
        }
    }
    Err(format!(
        "bundled tokenizer '{filename}' not found (looked in oxlm/data/ relative to the repo)"
    ))
}
