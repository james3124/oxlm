//! Byte-level BPE v3 (PickyBPE removals + SuperBPE superwords), ported from
//! `oxlm/tokenizer_v3.py`. Encoding is **event replay**: merges/removals
//! recorded in one ordered list, replayed over each unit with a heap.

use crate::common::*;
use crate::pretokenize::Pretokenizer;
use serde_json::{json, Value};
use std::cell::RefCell;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::cmp::Reverse;
use std::path::Path;

#[derive(Debug, Clone, PartialEq)]
pub enum Event {
    Merge { a: u32, b: u32, new_id: u32 },
    Remove { token: u32 },
}

impl Event {
    pub fn to_value(&self) -> Value {
        match self {
            Event::Merge { a, b, new_id } => json!(["merge", a, b, new_id]),
            Event::Remove { token } => json!(["remove", token]),
        }
    }
    pub fn from_value(v: &Value) -> Result<Self, String> {
        let arr = v.as_array().ok_or_else(|| "event must be an array".to_string())?;
        match arr.first().and_then(|x| x.as_str()) {
            Some("merge") if arr.len() == 4 => Ok(Event::Merge {
                a: arr[1].as_u64().ok_or("merge a must be number")? as u32,
                b: arr[2].as_u64().ok_or("merge b must be number")? as u32,
                new_id: arr[3].as_u64().ok_or("merge new_id must be number")? as u32,
            }),
            Some("remove") if arr.len() == 2 => Ok(Event::Remove {
                token: arr[1].as_u64().ok_or("remove token must be number")? as u32,
            }),
            other => Err(format!("unknown event shape: {other:?}")),
        }
    }
}

#[derive(Debug)]
pub struct BPETokenizerV3 {
    pub events: Vec<Event>,
    pub superwords: bool,
    pub stage1_merge_count: usize,
    pub picky_threshold: Option<f64>,
    pub special_tokens: Vec<String>,
    pub pattern: String,
    pre: Pretokenizer,
    pub token_bytes: Vec<Vec<u8>>,
    pub merges: Vec<(u32, u32)>,
    merge_children: HashMap<u32, (u32, u32)>,
    merge_pos: HashMap<(u32, u32), usize>,
    removal_pos: HashMap<u32, usize>,
    pub removed_tokens: HashSet<u32>,
    pub active_token_ids: HashSet<u32>,
    pub special_to_id: HashMap<String, u32>,
    id_to_special: HashMap<u32, String>,
    pub vocab_size: u32, // nominal (with holes)
    pub effective_vocab_size: u32,
    cache: RefCell<HashMap<String, Vec<u32>>>,
}

impl BPETokenizerV3 {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        events: Option<Vec<Event>>,
        merges: Option<Vec<(u32, u32)>>,
        special_tokens: Option<Vec<String>>,
        pattern: Option<String>,
        superwords: bool,
        stage1_merge_count: usize,
        picky_threshold: Option<f64>,
    ) -> Result<Self, String> {
        let events = match events {
            Some(e) => e,
            None => {
                let mut ev = Vec::new();
                let mut nid = 256u32;
                for (a, b) in merges.unwrap_or_default() {
                    ev.push(Event::Merge { a, b, new_id: nid });
                    nid += 1;
                }
                ev
            }
        };
        let pattern = pattern.unwrap_or_else(|| PATTERN.to_string());
        let special_tokens = special_tokens.unwrap_or_else(default_specials);
        let pre = Pretokenizer::new(&pattern)?;
        let mut tok = Self {
            events,
            superwords,
            stage1_merge_count,
            picky_threshold,
            special_tokens,
            pattern,
            pre,
            token_bytes: Vec::new(),
            merges: Vec::new(),
            merge_children: HashMap::new(),
            merge_pos: HashMap::new(),
            removal_pos: HashMap::new(),
            removed_tokens: HashSet::new(),
            active_token_ids: HashSet::new(),
            special_to_id: HashMap::new(),
            id_to_special: HashMap::new(),
            vocab_size: 0,
            effective_vocab_size: 0,
            cache: RefCell::new(HashMap::new()),
        };
        tok.rebuild();
        Ok(tok)
    }

    fn rebuild(&mut self) {
        self.token_bytes = (0u32..256).map(|i| vec![i as u8]).collect();
        self.merges.clear();
        self.merge_children.clear();
        self.merge_pos.clear();
        self.removal_pos.clear();
        let mut n_merges = 0usize;
        for (pos, ev) in self.events.iter().enumerate() {
            match *ev {
                Event::Merge { a, b, new_id } => {
                    let bytes = [
                        self.token_bytes[a as usize].clone(),
                        self.token_bytes[b as usize].clone(),
                    ]
                    .concat();
                    if (new_id as usize) == self.token_bytes.len() {
                        self.token_bytes.push(bytes);
                    } else if (new_id as usize) < self.token_bytes.len() {
                        self.token_bytes[new_id as usize] = bytes;
                    } else {
                        while self.token_bytes.len() < new_id as usize {
                            self.token_bytes.push(Vec::new());
                        }
                        self.token_bytes.push(bytes);
                    }
                    self.merges.push((a, b));
                    self.merge_children.insert(new_id, (a, b));
                    self.merge_pos.insert((a, b), pos);
                    n_merges += 1;
                }
                Event::Remove { token } => {
                    self.removal_pos.insert(token, pos);
                }
            }
        }
        self.removed_tokens = self.removal_pos.keys().copied().collect();
        let all_ids: HashSet<u32> = (0..self.token_bytes.len() as u32).collect();
        self.active_token_ids = all_ids.difference(&self.removed_tokens).copied().collect();
        let base = 256 + n_merges as u32;
        self.special_to_id = self
            .special_tokens
            .iter()
            .enumerate()
            .map(|(i, t)| (t.clone(), base + i as u32))
            .collect();
        self.id_to_special = self.special_to_id.iter().map(|(k, &v)| (v, k.clone())).collect();
        for (&tid, tok) in &self.id_to_special {
            while self.token_bytes.len() <= tid as usize {
                self.token_bytes.push(Vec::new());
            }
            self.token_bytes[tid as usize] = tok.as_bytes().to_vec();
        }
        self.vocab_size = base + self.special_tokens.len() as u32;
        self.effective_vocab_size =
            self.active_token_ids.len() as u32 + self.special_tokens.len() as u32;
    }

    fn expand_removed(&self, token: u32) -> Vec<u32> {
        if !self.removed_tokens.contains(&token) {
            return vec![token];
        }
        match self.merge_children.get(&token) {
            Some(&(a, b)) => {
                let mut out = self.expand_removed(a);
                out.extend(self.expand_removed(b));
                out
            }
            None => vec![token],
        }
    }

    #[allow(dead_code)]
    fn has_removed_descendant(&self, token: u32) -> bool {
        let mut stack: Vec<u32> = self
            .merge_children
            .get(&token)
            .map(|&(a, b)| vec![a, b])
            .unwrap_or_default();
        let mut seen: HashSet<u32> = HashSet::new();
        while let Some(t) = stack.pop() {
            if self.removed_tokens.contains(&t) {
                return true;
            }
            if seen.insert(t) {
                if let Some(&(a, b)) = self.merge_children.get(&t) {
                    stack.push(a);
                    stack.push(b);
                }
            }
        }
        false
    }

    fn push_applicable(
        &self,
        ids: &[u32],
        after: i64,
        heap: &mut BinaryHeap<Reverse<(usize, usize)>>,
        queued: &mut HashSet<usize>,
    ) {
        let uniq: HashSet<u32> = ids.iter().copied().collect();
        for tok in uniq {
            if let Some(&pos) = self.removal_pos.get(&tok) {
                if (pos as i64) > after && queued.insert(pos) {
                    heap.push(Reverse((pos, pos)));
                }
            }
        }
        for w in ids.windows(2) {
            if let Some(&pos) = self.merge_pos.get(&(w[0], w[1])) {
                if (pos as i64) > after && queued.insert(pos) {
                    heap.push(Reverse((pos, pos)));
                }
            }
        }
    }

    fn apply_events(&self, ids_in: &[u32]) -> Vec<u32> {
        if ids_in.len() < 2 || self.events.is_empty() {
            return ids_in.to_vec();
        }
        let mut ids: Vec<u32> = ids_in.to_vec();
        let mut heap: BinaryHeap<Reverse<(usize, usize)>> = BinaryHeap::new();
        let mut queued: HashSet<usize> = HashSet::new();
        let mut last_passed: i64 = -1;
        self.push_applicable(&ids, -1, &mut heap, &mut queued);
        while let Some(Reverse((pos, _))) = heap.pop() {
            if (pos as i64) <= last_passed {
                continue;
            }
            last_passed = pos as i64;
            match self.events[pos].clone() {
                Event::Merge { a, b, new_id } => {
                    if ids.windows(2).any(|w| w[0] == a && w[1] == b) {
                        ids = merge_ids(&ids, (a, b), new_id);
                        self.push_applicable(&ids, last_passed, &mut heap, &mut queued);
                    }
                }
                Event::Remove { token } => {
                    if ids.contains(&token) {
                        if let Some(&(ca, cb)) = self.merge_children.get(&token) {
                            let mut out = Vec::with_capacity(ids.len());
                            for &t in &ids {
                                if t == token {
                                    out.push(ca);
                                    out.push(cb);
                                } else {
                                    out.push(t);
                                }
                            }
                            ids = out;
                            self.push_applicable(&ids, last_passed, &mut heap, &mut queued);
                        }
                    }
                }
            }
        }
        if ids.iter().any(|t| self.removed_tokens.contains(t)) {
            let mut out = Vec::new();
            for &t in &ids {
                out.extend(self.expand_removed(t));
            }
            ids = out;
        }
        ids
    }

    fn encode_unit(&self, unit: &str) -> Vec<u32> {
        if let Some(hit) = self.cache.borrow().get(unit) {
            return hit.clone();
        }
        let bytes: Vec<u32> = unit.bytes().map(|b| b as u32).collect();
        let hit = self.apply_events(&bytes);
        {
            let mut cache = self.cache.borrow_mut();
            if cache.len() < 200_000 {
                cache.insert(unit.to_string(), hit.clone());
            }
        }
        hit
    }

    fn encode_plain(&self, text: &str) -> Vec<u32> {
        let chunks = if self.superwords {
            split_paragraphs(text)
        } else {
            self.pre.findall(text)
        };
        let mut out = Vec::new();
        for c in &chunks {
            out.extend(self.encode_unit(c));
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

    /// Active merged tokens containing an interior space (cross-word).
    pub fn superword_ids(&self) -> Vec<u32> {
        let mut ids: Vec<u32> = self
            .active_token_ids
            .iter()
            .copied()
            .filter(|&i| {
                i >= 256
                    && self
                        .token_bytes
                        .get(i as usize)
                        .map(|b| b.len() > 1 && b[1..].contains(&b' '))
                        .unwrap_or(false)
            })
            .collect();
        ids.sort_unstable();
        ids
    }

    pub fn to_dict(&self) -> Value {
        json!({
            "type": "byte-level-bpe-v3",
            "version": 3,
            "pattern": self.pattern,
            "events": self.events.iter().map(|e| e.to_value()).collect::<Vec<_>>(),
            "special_tokens": self.special_tokens,
            "vocab_size": self.vocab_size,
            "effective_vocab_size": self.effective_vocab_size,
            "superwords": self.superwords,
            "stage1_merge_count": self.stage1_merge_count,
            "picky_threshold": self.picky_threshold,
        })
    }

    pub fn from_dict(d: &Value) -> Result<Self, String> {
        let events_arr = d
            .get("events")
            .and_then(|v| v.as_array())
            .ok_or_else(|| "v3 dict missing 'events'".to_string())?;
        let mut events = Vec::with_capacity(events_arr.len());
        for e in events_arr {
            events.push(Event::from_value(e)?);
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
        let superwords = d.get("superwords").and_then(|v| v.as_bool()).unwrap_or(false);
        let stage1 = d
            .get("stage1_merge_count")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize;
        let picky = d.get("picky_threshold").and_then(|v| v.as_f64());
        Self::new(Some(events), None, Some(specials), pattern, superwords, stage1, picky)
    }

    pub fn save<P: AsRef<Path>>(&self, path: P) -> Result<(), String> {
        save_json_value(path, &self.to_dict())
    }

    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let text = std::fs::read_to_string(path.as_ref()).map_err(|e| e.to_string())?;
        let data: Value =
            serde_json::from_str(&text).map_err(|e| format!("invalid tokenizer JSON: {e}"))?;
        Self::from_dict(&data)
    }

    /// Replay events over a byte-id sequence (exposed for training stage
    /// transitions and parity tests; Python `_apply_events`).
    pub fn apply_events_pub(&self, ids: &[u32]) -> Vec<u32> {
        self.apply_events(ids)
    }
}

pub fn save_json_value<P: AsRef<Path>>(path: P, value: &Value) -> Result<(), String> {
    let path = path.as_ref();
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
    }
    let text = serde_json::to_string_pretty(value).map_err(|e| e.to_string())?;
    std::fs::write(path, text).map_err(|e| e.to_string())
}
