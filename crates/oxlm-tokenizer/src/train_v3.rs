//! v3 BPE trainer, ported from `BPETokenizerV3.train` in
//! `oxlm/tokenizer_v3.py`: stage-1 subword merges inside pre-tokens,
//! PickyBPE removals (IoS >= threshold), then stage-2 SuperBPE merges
//! across paragraphs. Same memory-safe lazy heap and tie-breaks as Python,
//! so trained event lists match Python's on the same corpus.

use crate::bpe_v3::{BPETokenizerV3, Event};
use crate::common::*;
use crate::pretokenize::Pretokenizer;
use crate::train_v2::HeapEntry;
use std::collections::{BinaryHeap, HashMap, HashSet};

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum ChunkKey {
    Text(String),
    Seq(Vec<u32>),
}

struct V3State {
    freq: HashMap<ChunkKey, u64>,
    seqs: HashMap<ChunkKey, Vec<u32>>,
    pair_counts: HashMap<(u32, u32), u64>,
    pair_to_chunks: HashMap<(u32, u32), HashSet<ChunkKey>>,
    token_counts: HashMap<u32, u64>,
    token_to_chunks: HashMap<u32, HashSet<ChunkKey>>,
    heap: BinaryHeap<HeapEntry>,
    touched: HashSet<(u32, u32)>,
    use_heap: bool,
}

impl V3State {
    fn new() -> Self {
        Self {
            freq: HashMap::new(),
            seqs: HashMap::new(),
            pair_counts: HashMap::new(),
            pair_to_chunks: HashMap::new(),
            token_counts: HashMap::new(),
            token_to_chunks: HashMap::new(),
            heap: BinaryHeap::new(),
            touched: HashSet::new(),
            use_heap: false,
        }
    }

    fn add_contrib(&mut self, key: &ChunkKey, sign: i64) {
        let ids = match self.seqs.get(key) {
            Some(s) => s.clone(),
            None => return,
        };
        let w = self.freq.get(key).copied().unwrap_or(0) as i64 * sign;
        for &tok in &ids {
            let e = self.token_counts.entry(tok).or_insert(0);
            *e = (*e as i64 + w).max(0) as u64;
            if sign > 0 {
                self.token_to_chunks.entry(tok).or_default().insert(key.clone());
            } else if self.token_counts.get(&tok).copied().unwrap_or(0) == 0 {
                self.token_counts.remove(&tok);
                if let Some(s) = self.token_to_chunks.get_mut(&tok) {
                    s.remove(key);
                }
            }
        }
        for win in ids.windows(2) {
            let pair = (win[0], win[1]);
            let e = self.pair_counts.entry(pair).or_insert(0);
            *e = (*e as i64 + w).max(0) as u64;
            if sign > 0 {
                self.pair_to_chunks.entry(pair).or_default().insert(key.clone());
            } else if self.pair_counts.get(&pair).copied().unwrap_or(0) == 0 {
                self.pair_counts.remove(&pair);
            }
            if self.use_heap {
                self.touched.insert(pair);
            }
        }
    }

    fn rebuild_heap(&mut self) {
        self.heap = self
            .pair_counts
            .iter()
            .map(|(&p, &c)| HeapEntry { count: c, pair: p })
            .collect();
    }

    fn flush_touched(&mut self) {
        let touched: Vec<(u32, u32)> = self.touched.drain().collect();
        for pair in touched {
            let cur = self.pair_counts.get(&pair).copied().unwrap_or(0);
            if cur > 0 {
                self.heap.push(HeapEntry { count: cur, pair });
            }
        }
    }

    fn replace_seq(&mut self, key: &ChunkKey, new_ids: Vec<u32>) {
        self.add_contrib(key, -1);
        self.seqs.insert(key.clone(), new_ids);
        self.add_contrib(key, 1);
    }
}

#[allow(clippy::too_many_arguments)]
pub fn train_v3(
    text: &str,
    vocab_size: usize,
    special_tokens: Option<Vec<String>>,
    picky_threshold: Option<f64>,
    superwords: bool,
    stage1_fraction: f64,
    min_frequency: u64,
    max_token_bytes: usize,
    verbose: bool,
) -> Result<BPETokenizerV3, String> {
    let specials = special_tokens.unwrap_or_else(default_specials);
    let budget = vocab_size.saturating_sub(256 + specials.len());
    let stage1_target = if superwords {
        (budget as f64 * stage1_fraction) as usize
    } else {
        budget
    };

    let mut stage_text = text.to_string();
    for s in &specials {
        if stage_text.contains(s.as_str()) {
            stage_text = stage_text.replace(s.as_str(), " ");
        }
    }

    let mut events: Vec<Event> = Vec::new();
    let mut token_bytes: Vec<Vec<u8>> = (0u32..256).map(|i| vec![i as u8]).collect();
    let mut creation_pair: HashMap<u32, (u32, u32)> = HashMap::new();
    let mut active_merges: HashSet<u32> = HashSet::new();
    let mut removed: HashSet<u32> = HashSet::new();
    let mut banned_pairs: HashSet<(u32, u32)> = HashSet::new();
    let mut next_id: u32 = 256;
    let mut stage1_merge_count: usize = 0;
    let mut in_stage2 = false;

    let expand_active = |token: u32,
                          removed: &HashSet<u32>,
                          creation_pair: &HashMap<u32, (u32, u32)>|
     -> Vec<u32> {
        fn go(
            token: u32,
            removed: &HashSet<u32>,
            creation_pair: &HashMap<u32, (u32, u32)>,
        ) -> Vec<u32> {
            if !removed.contains(&token) {
                return vec![token];
            }
            match creation_pair.get(&token) {
                Some(&(a, b)) => {
                    let mut out = go(a, removed, creation_pair);
                    out.extend(go(b, removed, creation_pair));
                    out
                }
                None => vec![token],
            }
        }
        go(token, removed, creation_pair)
    };

    let has_removed_descendant = |token: u32,
                                  removed: &HashSet<u32>,
                                  creation_pair: &HashMap<u32, (u32, u32)>|
     -> bool {
        let mut stack: Vec<u32> = creation_pair
            .get(&token)
            .map(|&(a, b)| vec![a, b])
            .unwrap_or_default();
        let mut seen: HashSet<u32> = HashSet::new();
        while let Some(t) = stack.pop() {
            if removed.contains(&t) {
                return true;
            }
            if seen.insert(t) {
                if let Some(&(a, b)) = creation_pair.get(&t) {
                    stack.push(a);
                    stack.push(b);
                }
            }
        }
        false
    };

    let mut st = V3State::new();

    // Stage-1 corpus: distinct pre-tokens.
    let pre = Pretokenizer::new(PATTERN)?;
    for chunk in pre.findall(&stage_text) {
        *st.freq.entry(ChunkKey::Text(chunk.clone())).or_insert(0) += 1;
        st.seqs
            .entry(ChunkKey::Text(chunk.clone()))
            .or_insert_with(|| chunk.bytes().map(|b| b as u32).collect());
    }
    let keys1: Vec<ChunkKey> = st.seqs.keys().cloned().collect();
    for k in &keys1 {
        st.add_contrib(k, 1);
    }
    st.rebuild_heap();
    st.use_heap = true;

    let mut step: usize = 0;
    while active_merges.len() < budget {
        if superwords && !in_stage2 && active_merges.len() >= stage1_target {
            // transition_to_stage2
            let tmp = BPETokenizerV3::new(
                Some(events.clone()),
                None,
                Some(Vec::new()),
                None,
                false,
                0,
                None,
            )?;
            let mut new_freq: HashMap<ChunkKey, u64> = HashMap::new();
            for unit in split_paragraphs(&stage_text) {
                let bytes: Vec<u32> = unit.bytes().map(|b| b as u32).collect();
                let ids = tmp.apply_events_pub(&bytes);
                if !ids.is_empty() {
                    *new_freq.entry(ChunkKey::Seq(ids.clone())).or_insert(0) += 1;
                }
            }
            st = V3State::new();
            st.freq = new_freq;
            st.seqs = st.freq.keys().map(|k| (k.clone(), match k {
                ChunkKey::Seq(ids) => ids.clone(),
                ChunkKey::Text(s) => s.bytes().map(|b| b as u32).collect(),
            })).collect();
            let keys: Vec<ChunkKey> = st.seqs.keys().cloned().collect();
            for k in &keys {
                st.add_contrib(k, 1);
            }
            st.touched.clear();
            st.rebuild_heap();
            st.use_heap = true;
            in_stage2 = true;
            if verbose {
                println!(
                    "  [stage 2] superword merges across whitespace (units={} paragraphs)",
                    st.seqs.len()
                );
            }
        }
        if st.heap.len() > std::cmp::max(4096, 4 * st.pair_counts.len()) {
            st.rebuild_heap();
        }
        // Select best pair (skipping banned / too-long permanently-ineligible pairs).
        let mut best: Option<((u32, u32), u64)> = None;
        while let Some(entry) = st.heap.pop() {
            let cur = st.pair_counts.get(&entry.pair).copied().unwrap_or(0);
            if cur == 0 || entry.count != cur {
                continue;
            }
            if banned_pairs.contains(&entry.pair) {
                continue;
            }
            let la = token_bytes.get(entry.pair.0 as usize).map(|v| v.len()).unwrap_or(0);
            let lb = token_bytes.get(entry.pair.1 as usize).map(|v| v.len()).unwrap_or(0);
            if la + lb > max_token_bytes {
                continue;
            }
            best = Some((entry.pair, cur));
            break;
        }
        let ((a, b), fp) = match best {
            Some(v) => v,
            None => {
                if superwords && !in_stage2 {
                    // Force stage-2 transition on next loop iteration by
                    // marking stage1 complete: temporarily set target met.
                    // Mirror Python: it calls transition_to_stage2() then
                    // continues. We emulate by jumping: set stage1_target
                    // condition true via a flag — simplest: perform the
                    // transition inline by setting active count check.
                    // Python transitions immediately here.
                    // Implement by setting a sentinel: reuse loop-top logic
                    // by pretending budget stage1 done.
                    // (Handled below with `force_stage2`.)
                    // To keep code simple, transition now:
                    let tmp = BPETokenizerV3::new(
                        Some(events.clone()),
                        None,
                        Some(Vec::new()),
                        None,
                        false,
                        0,
                        None,
                    )?;
                    let mut new_freq: HashMap<ChunkKey, u64> = HashMap::new();
                    for unit in split_paragraphs(&stage_text) {
                        let bytes: Vec<u32> = unit.bytes().map(|x| x as u32).collect();
                        let ids = tmp.apply_events_pub(&bytes);
                        if !ids.is_empty() {
                            *new_freq.entry(ChunkKey::Seq(ids.clone())).or_insert(0) += 1;
                        }
                    }
                    st = V3State::new();
                    st.freq = new_freq;
                    st.seqs = st.freq.keys().map(|k| (k.clone(), match k {
                        ChunkKey::Seq(ids) => ids.clone(),
                        ChunkKey::Text(s) => s.bytes().map(|b| b as u32).collect(),
                    })).collect();
                    let keys: Vec<ChunkKey> = st.seqs.keys().cloned().collect();
                    for k in &keys {
                        st.add_contrib(k, 1);
                    }
                    st.touched.clear();
                    st.rebuild_heap();
                    st.use_heap = true;
                    in_stage2 = true;
                    if verbose {
                        println!(
                            "  [stage 2] superword merges across whitespace (units={} paragraphs)",
                            st.seqs.len()
                        );
                    }
                    continue;
                }
                break;
            }
        };
        if fp < min_frequency {
            if superwords && !in_stage2 {
                // Python: best exists but below min_frequency in stage 1
                // also transitions and continues.
                let tmp = BPETokenizerV3::new(
                    Some(events.clone()),
                    None,
                    Some(Vec::new()),
                    None,
                    false,
                    0,
                    None,
                )?;
                let mut new_freq: HashMap<ChunkKey, u64> = HashMap::new();
                for unit in split_paragraphs(&stage_text) {
                    let bytes: Vec<u32> = unit.bytes().map(|x| x as u32).collect();
                    let ids = tmp.apply_events_pub(&bytes);
                    if !ids.is_empty() {
                        *new_freq.entry(ChunkKey::Seq(ids.clone())).or_insert(0) += 1;
                    }
                }
                st = V3State::new();
                st.freq = new_freq;
                st.seqs = st.freq.keys().map(|k| (k.clone(), match k {
                    ChunkKey::Seq(ids) => ids.clone(),
                    ChunkKey::Text(s) => s.bytes().map(|b| b as u32).collect(),
                })).collect();
                let keys: Vec<ChunkKey> = st.seqs.keys().cloned().collect();
                for k in &keys {
                    st.add_contrib(k, 1);
                }
                st.touched.clear();
                st.rebuild_heap();
                st.use_heap = true;
                in_stage2 = true;
                if verbose {
                    println!(
                        "  [stage 2] superword merges across whitespace (units={} paragraphs)",
                        st.seqs.len()
                    );
                }
                continue;
            }
            break;
        }

        let ft_a = st.token_counts.get(&a).copied().unwrap_or(0);
        let ft_b = st.token_counts.get(&b).copied().unwrap_or(0);
        let new_id_cur = next_id;
        next_id += 1;
        let bytes = [
            token_bytes[a as usize].clone(),
            token_bytes[b as usize].clone(),
        ]
        .concat();
        if (new_id_cur as usize) == token_bytes.len() {
            token_bytes.push(bytes);
        } else {
            while token_bytes.len() < new_id_cur as usize {
                token_bytes.push(Vec::new());
            }
            token_bytes.push(bytes);
        }
        creation_pair.insert(new_id_cur, (a, b));
        events.push(Event::Merge { a, b, new_id: new_id_cur });
        active_merges.insert(new_id_cur);
        if !in_stage2 {
            stage1_merge_count += 1;
        }
        let affected: Vec<ChunkKey> = st
            .pair_to_chunks
            .get(&(a, b))
            .map(|s| s.iter().cloned().collect())
            .unwrap_or_default();
        for key in affected {
            let old = match st.seqs.get(&key) {
                Some(s) => s.clone(),
                None => continue,
            };
            if old.windows(2).any(|w| w[0] == a && w[1] == b) {
                let merged = merge_ids(&old, (a, b), new_id_cur);
                st.replace_seq(&key, merged);
            }
        }
        step += 1;
        if verbose && (step <= 5 || step % 500 == 0) {
            println!("  merge {step:6}: fp={fp:7}  {:?}", (a, b));
        }

        // PickyBPE removals.
        if let Some(tau) = picky_threshold {
            for (x, ftx) in [(a, ft_a), (b, ft_b)] {
                if x < 256 || !active_merges.contains(&x) || !creation_pair.contains_key(&x) {
                    continue;
                }
                if ftx == 0 || (fp as f64) / (ftx as f64) < tau {
                    continue;
                }
                if has_removed_descendant(x, &removed, &creation_pair) {
                    continue;
                }
                events.push(Event::Remove { token: x });
                active_merges.remove(&x);
                removed.insert(x);
                if let Some(cp) = creation_pair.get(&x).copied() {
                    banned_pairs.insert(cp);
                }
                let affected: Vec<ChunkKey> = st
                    .token_to_chunks
                    .get(&x)
                    .map(|s| s.iter().cloned().collect())
                    .unwrap_or_default();
                for key in affected {
                    let old = match st.seqs.get(&key) {
                        Some(s) => s.clone(),
                        None => continue,
                    };
                    if old.contains(&x) {
                        let mut new_seq: Vec<u32> = Vec::new();
                        for &t in &old {
                            if t == x {
                                new_seq.extend(expand_active(t, &removed, &creation_pair));
                            } else {
                                new_seq.push(t);
                            }
                        }
                        st.replace_seq(&key, new_seq);
                    }
                }
                if verbose && step <= 20 {
                    println!("    picky: removed {x} (IoS={:.2})", fp as f64 / ftx as f64);
                }
            }
        }
        st.flush_touched();
    }

    if verbose {
        let n_removed = events.iter().filter(|e| matches!(e, Event::Remove { .. })).count();
        let n_merges = events.iter().filter(|e| matches!(e, Event::Merge { .. })).count();
        println!(
            "  v3 trained: {} events ({n_merges} merges, {n_removed} picky removals, stage1 merges={stage1_merge_count}, superwords={superwords}) -> effective vocab {} (nominal {})",
            events.len(),
            256 + active_merges.len() + specials.len(),
            next_id as usize + specials.len()
        );
    }
    BPETokenizerV3::new(
        Some(events),
        None,
        Some(specials),
        None,
        superwords,
        stage1_merge_count,
        picky_threshold,
    )
}
