//! Character-level tokenizer (Phase 1), ported from `oxlm/tokenizer_char.py`.
//! One token per character; unknown chars are dropped on encode (not an error).

use crate::common::AllowedSpecial;
use serde_json::{json, Value};
use std::collections::HashMap;

#[derive(Debug, Clone)]
pub struct CharTokenizer {
    pub vocab: Vec<char>,
    stoi: HashMap<char, u32>,
}

impl CharTokenizer {
    pub fn new(text: &str) -> Self {
        let mut chars: Vec<char> = text.chars().collect();
        chars.sort_unstable();
        chars.dedup();
        Self::from_vocab(chars)
    }

    pub fn from_vocab(vocab: Vec<char>) -> Self {
        let stoi = vocab.iter().enumerate().map(|(i, &c)| (c, i as u32)).collect();
        Self { vocab, stoi }
    }

    pub fn vocab_size(&self) -> u32 {
        self.vocab.len() as u32
    }

    pub fn encode(&self, s: &str) -> Vec<u32> {
        s.chars().filter_map(|c| self.stoi.get(&c).copied()).collect()
    }

    /// CharTokenizer has no specials; `allowed` is accepted for interface
    /// parity with the BPE tokenizers and ignored (as in Python, where
    /// `encode` takes no such argument — callers branch on type).
    pub fn encode_with_specials(&self, s: &str, _allowed: &AllowedSpecial) -> Vec<u32> {
        self.encode(s)
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        ids.iter()
            .filter_map(|&i| self.vocab.get(i as usize).copied())
            .collect()
    }

    pub fn to_dict(&self) -> Value {
        json!({
            "type": "char",
            "vocab": self.vocab.iter().map(|c| c.to_string()).collect::<Vec<_>>(),
        })
    }

    pub fn from_dict(d: &Value) -> Result<Self, String> {
        let vocab_arr = d
            .get("vocab")
            .and_then(|v| v.as_array())
            .ok_or_else(|| "char tokenizer dict missing 'vocab'".to_string())?;
        let mut vocab = Vec::with_capacity(vocab_arr.len());
        for v in vocab_arr {
            let s = v.as_str().ok_or_else(|| "char vocab entries must be strings".to_string())?;
            let mut it = s.chars();
            let ch = it.next().ok_or_else(|| "empty char vocab entry".to_string())?;
            // Python stores one-char strings; tolerate multi-char by taking
            // the first char only if the rest is empty, else error.
            if it.next().is_some() {
                return Err(format!("char vocab entry longer than one char: {s:?}"));
            }
            vocab.push(ch);
        }
        Ok(Self::from_vocab(vocab))
    }
}
