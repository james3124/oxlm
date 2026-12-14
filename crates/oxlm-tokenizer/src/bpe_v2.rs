//! Byte-level BPE tokenizer v2, ported from `oxlm/tokenizer_bpe.py`.
//! IDs: 0..256 raw bytes, then merges in learned order, then specials.

use crate::common::*;
use crate::pretokenize::Pretokenizer;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct BPETokenizer {
    pub merges: Vec<(u32, u32)>,
    pub special_tokens: Vec<String>,
    pub pattern: String,
    pre: Pretokenizer,
    merge_ranks: HashMap<(u32, u32), u32>,
    pub token_bytes: Vec<Vec<u8>>,
    pub special_to_id: HashMap<String, u32>,
    id_to_special: HashMap<u32, String>,
    pub vocab_size: u32,
}

impl BPETokenizer {
    pub fn new(
        merges: Vec<(u32, u32)>,
        special_tokens: Option<Vec<String>>,
        pattern: Option<String>,
    ) -> Result<Self, String> {
        let pattern = pattern.unwrap_or_else(|| PATTERN.to_string());
        let special_tokens = special_tokens.unwrap_or_else(default_specials);
        let pre = Pretokenizer::new(&pattern)?;
        let mut tok = Self {
            merges,
            special_tokens,
            pattern,
            pre,
            merge_ranks: HashMap::new(),
            token_bytes: Vec::new(),
            special_to_id: HashMap::new(),
            id_to_special: HashMap::new(),
            vocab_size: 0,
        };
        tok.rebuild();
        Ok(tok)
    }

    fn rebuild(&mut self) {
        self.merge_ranks =
            self.merges.iter().enumerate().map(|(r, &p)| (p, r as u32)).collect();
        self.token_bytes = (0u32..256).map(|i| vec![i as u8]).collect();
        for (rank, &(a, b)) in self.merges.iter().enumerate() {
            let bytes = [
                self.token_bytes[a as usize].clone(),
                self.token_bytes[b as usize].clone(),
            ]
            .concat();
            self.token_bytes.push(bytes);
            let _ = rank;
        }
        self.special_to_id = self
            .special_tokens
            .iter()
            .enumerate()
            .map(|(i, t)| (t.clone(), 256 + self.merges.len() as u32 + i as u32))
            .collect();
        self.id_to_special =
            self.special_to_id.iter().map(|(k, &v)| (v, k.clone())).collect();
        for (&tid, tok) in &self.id_to_special {
            let bytes = tok.as_bytes().to_vec();
            if (tid as usize) == self.token_bytes.len() {
                self.token_bytes.push(bytes);
            } else if (tid as usize) < self.token_bytes.len() {
                self.token_bytes[tid as usize] = bytes;
            } else {
                // Should not happen (specials are contiguous after merges),
                // but keep indices aligned defensively.
                while self.token_bytes.len() < tid as usize {
                    self.token_bytes.push(Vec::new());
                }
                self.token_bytes.push(bytes);
            }
        }
        self.vocab_size = 256 + self.merges.len() as u32 + self.special_tokens.len() as u32;
    }

    fn encode_chunk(&self, chunk: &str) -> Vec<u32> {
        let mut ids: Vec<u32> = chunk.bytes().map(|b| b as u32).collect();
        while ids.len() >= 2 {
            // Lowest-rank adjacent pair present (Python `_encode_chunk`).
            let mut best: Option<(u32, (u32, u32))> = None;
            for w in ids.windows(2) {
                if let Some(&rank) = self.merge_ranks.get(&(w[0], w[1])) {
                    let better = match best {
                        None => true,
                        Some((br, _)) => rank < br,
                    };
                    if better {
                        best = Some((rank, (w[0], w[1])));
                    }
                }
            }
            match best {
                None => break,
                Some((rank, pair)) => {
                    ids = merge_ids(&ids, pair, 256 + rank);
                }
            }
        }
        ids
    }

    fn encode_plain(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        for chunk in self.pre.findall(text) {
            out.extend(self.encode_chunk(&chunk));
        }
        out
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        self.encode_with_specials(text, &AllowedSpecial::None)
    }

    pub fn encode_with_specials(&self, text: &str, allowed: &AllowedSpecial) -> Vec<u32> {
        let active = active_specials(allowed, &self.special_tokens, &self.special_to_id);
        if active.is_empty() {
            return self.encode_plain(text);
        }
        let mut out = Vec::new();
        for seg in split_specials(text, &active) {
            match seg {
                SplitSegment::Plain(p) => out.extend(self.encode_plain(&p)),
                SplitSegment::Special(s) => {
                    if let Some(&id) = self.special_to_id.get(&s) {
                        out.push(id);
                    }
                }
            }
        }
        out
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut buf: Vec<u8> = Vec::new();
        for &i in ids {
            if let Some(b) = self.token_bytes.get(i as usize) {
                buf.extend_from_slice(b);
            }
        }
        String::from_utf8_lossy(&buf).into_owned()
    }

    pub fn token_preview(&self, token_id: u32) -> String {
        match self.token_bytes.get(token_id as usize) {
            Some(b) => token_preview(b),
            None => String::new(),
        }
    }

    pub fn vocab_preview(&self, start: u32, count: u32) -> Vec<(u32, String)> {
        let end = (start + count).min(self.vocab_size);
        (start..end).map(|i| (i, self.token_preview(i))).collect()
    }

    pub fn to_dict(&self) -> Value {
        json!({
            "type": "byte-level-bpe",
            "pattern": self.pattern,
            "merges": self.merges.iter().map(|&(a, b)| json!([a, b])).collect::<Vec<_>>(),
            "special_tokens": self.special_tokens,
            "vocab_size": self.vocab_size,
        })
    }

    pub fn from_dict(d: &Value) -> Result<Self, String> {
        let merges_arr = d
            .get("merges")
            .and_then(|v| v.as_array())
            .ok_or_else(|| "bpe dict missing 'merges'".to_string())?;
        let mut merges = Vec::with_capacity(merges_arr.len());
        for m in merges_arr {
            let pair = m
                .as_array()
                .ok_or_else(|| "merge entries must be [a, b] arrays".to_string())?;
            if pair.len() != 2 {
                return Err("merge entries must have exactly 2 elements".to_string());
            }
            merges.push((
                pair[0].as_u64().ok_or("merge id must be a number")? as u32,
                pair[1].as_u64().ok_or("merge id must be a number")? as u32,
            ));
        }
        let specials = d
            .get("special_tokens")
            .and_then(|v| v.as_array())
            .map(|a| {
                a.iter()
                    .filter_map(|x| x.as_str().map(|s| s.to_string()))
                    .collect::<Vec<_>>()
            })
            .unwrap_or_else(default_specials);
        let pattern = d.get("pattern").and_then(|v| v.as_str()).map(|s| s.to_string());
        Self::new(merges, Some(specials), pattern)
    }

    pub fn save<P: AsRef<Path>>(&self, path: P) -> Result<(), String> {
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
        }
        let text = serde_json::to_string_pretty(&self.to_dict())
            .map_err(|e| e.to_string())?;
        std::fs::write(path, text).map_err(|e| e.to_string())
    }

    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let text =
            std::fs::read_to_string(path.as_ref()).map_err(|e| e.to_string())?;
        let data: Value =
            serde_json::from_str(&text).map_err(|e| format!("invalid tokenizer JSON: {e}"))?;
        Self::from_dict(&data)
    }

    /// Pre-tokenize with this tokenizer's stored pattern (exposed for tests/tools).
    pub fn pretokenize(&self, text: &str) -> Vec<String> {
        self.pre.findall(text)
    }
}
