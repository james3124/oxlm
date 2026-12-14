//! v2 BPE trainer, ported from `BPETokenizer.train` in
//! `oxlm/tokenizer_bpe.py`: count pre-tokens, iteratively merge the most
//! frequent adjacent pair. Memory-safe lazy heap (batched touched-pair
//! pushes + periodic rebuild) exactly as in Python — same deterministic
//! tie-break `(-count, pair)` and therefore identical merge lists.

use crate::bpe_v2::BPETokenizer;
use crate::common::*;
use crate::pretokenize::Pretokenizer;
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet};

/// Heap entry ordered like Python's `(-count, pair)` min-heap: highest
/// count pops first, ties broken by the smallest pair.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HeapEntry {
    pub count: u64,
    pub pair: (u32, u32),
}

impl Ord for HeapEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        self.count
            .cmp(&other.count)
            .then_with(|| other.pair.cmp(&self.pair))
    }
}
impl PartialOrd for HeapEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

pub struct V2Trainer {
    freq: HashMap<String, u64>,
    chunks: HashMap<String, Vec<u32>>,
    pair_counts: HashMap<(u32, u32), u64>,
    pair_to_chunks: HashMap<(u32, u32), HashSet<String>>,
    heap: BinaryHeap<HeapEntry>,
    use_heap: bool,
    touched: HashSet<(u32, u32)>,
}

impl V2Trainer {
    fn add_pairs(&mut self, chunk: &str, ids: &[u32], sign: i64) {
        let w = self.freq.get(chunk).copied().unwrap_or(0) as i64 * sign;
        for pair in ids.windows(2) {
            let pair = (pair[0], pair[1]);
            let entry = self.pair_counts.entry(pair).or_insert(0);
            *entry = (*entry as i64 + w).max(0) as u64;
            if sign > 0 {
                self.pair_to_chunks.entry(pair).or_default().insert(chunk.to_string());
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
}

pub fn train_v2(
    text: &str,
    vocab_size: usize,
    special_tokens: Option<Vec<String>>,
    min_frequency: u64,
    verbose: bool,
) -> Result<BPETokenizer, String> {
    let specials = special_tokens.unwrap_or_else(default_specials);
    let max_merges = vocab_size.saturating_sub(256 + specials.len());

    // Strip specials so they never merge (Python replaces with a space).
    let mut stage_text = text.to_string();
    for s in &specials {
        if stage_text.contains(s.as_str()) {
            stage_text = stage_text.replace(s.as_str(), " ");
        }
    }

    let pre = Pretokenizer::new(PATTERN)?;
    let mut freq: HashMap<String, u64> = HashMap::new();
    for chunk in pre.findall(&stage_text) {
        *freq.entry(chunk).or_insert(0) += 1;
    }
    let chunks: HashMap<String, Vec<u32>> = freq
        .keys()
        .map(|c| (c.clone(), c.bytes().map(|b| b as u32).collect()))
        .collect();

    let mut tr = V2Trainer {
        freq,
        chunks,
        pair_counts: HashMap::new(),
        pair_to_chunks: HashMap::new(),
        heap: BinaryHeap::new(),
        use_heap: false,
        touched: HashSet::new(),
    };
    for (chunk, ids) in tr.chunks.clone() {
        tr.add_pairs(&chunk, &ids, 1);
    }
    tr.rebuild_heap();
    tr.use_heap = true;

    let mut merges: Vec<(u32, u32)> = Vec::new();
    for step in 0..max_merges {
        if tr.heap.len() > std::cmp::max(4096, 4 * tr.pair_counts.len()) {
            tr.rebuild_heap();
        }
        let mut best: Option<((u32, u32), u64)> = None;
        while let Some(entry) = tr.heap.pop() {
            let cur = tr.pair_counts.get(&entry.pair).copied().unwrap_or(0);
            if cur > 0 && entry.count == cur {
                best = Some((entry.pair, cur));
                break;
            }
        }
        let (best_pair, best_count) = match best {
            Some(v) => v,
            None => break,
        };
        if best_count < min_frequency {
            break;
        }
        let new_id = 256 + step as u32;
        merges.push(best_pair);
        let affected: Vec<String> = tr
            .pair_to_chunks
            .get(&best_pair)
            .map(|s| s.iter().cloned().collect())
            .unwrap_or_default();
        for chunk in affected {
            let old = match tr.chunks.get(&chunk) {
                Some(o) => o.clone(),
                None => continue,
            };
            if !old.windows(2).any(|w| w[0] == best_pair.0 && w[1] == best_pair.1) {
                continue;
            }
            tr.add_pairs(&chunk, &old, -1);
            let merged = merge_ids(&old, best_pair, new_id);
            tr.chunks.insert(chunk.clone(), merged.clone());
            tr.add_pairs(&chunk, &merged, 1);
        }
        tr.pair_to_chunks.remove(&best_pair);
        let touched: Vec<(u32, u32)> = tr.touched.drain().collect();
        for pair in touched {
            let cur = tr.pair_counts.get(&pair).copied().unwrap_or(0);
            if cur > 0 {
                tr.heap.push(HeapEntry { count: cur, pair });
            }
        }
        if verbose && (step < 5 || (step + 1) % 200 == 0) {
            println!(
                "  merge {:5}: count={best_count:7}  pair={best_pair:?}",
                step + 1
            );
        }
    }
    if verbose {
        println!(
            "  learned {} merges -> vocab {} (256 bytes + {} merges + {} special)",
            merges.len(),
            256 + merges.len() + specials.len(),
            merges.len(),
            specials.len()
        );
    }
    BPETokenizer::new(merges, Some(specials), None)
}
