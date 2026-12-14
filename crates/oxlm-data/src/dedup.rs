//! MinHash-style near-dedup (`scripts/near_dedup.py`): blake2b-64 line
//! hashes (byte-identical to Python's `hashlib.blake2b(digest_size=8)`),
//! bottom-k sketch, greedy keep-first.

use blake2::digest::consts::U8;
use blake2::{Blake2b, Digest};
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::path::Path;

pub fn blake2b64(data: &[u8]) -> u64 {
    // BLAKE2b with 8-byte output parameter == Python
    // hashlib.blake2b(data, digest_size=8).digest()
    let mut h = Blake2b::<U8>::new();
    h.update(data);
    let out = h.finalize();
    u64::from_le_bytes(out.into())
}

pub fn line_hashes(text: &str, cache: &mut HashMap<String, u64>) -> HashSet<u64> {
    let mut out = HashSet::new();
    for ln in text.lines() {
        let s = ln.trim();
        if s.is_empty() {
            continue;
        }
        let h = match cache.get(s) {
            Some(&h) => h,
            None => {
                let h = blake2b64(s.as_bytes());
                cache.insert(s.to_string(), h);
                h
            }
        };
        out.insert(h);
    }
    out
}

pub fn bottom_k(hashes: &HashSet<u64>, k: usize) -> HashSet<u64> {
    if hashes.len() <= k {
        return hashes.clone();
    }
    let mut v: Vec<u64> = hashes.iter().copied().collect();
    v.sort_unstable();
    v.truncate(k);
    v.into_iter().collect()
}

pub fn estimate_jaccard(a: &HashSet<u64>, b: &HashSet<u64>, k: usize) -> f64 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let union: HashSet<&u64> = a.union(b).collect();
    if union.len() <= k {
        return a.intersection(b).count() as f64 / union.len() as f64;
    }
    let mut bottom: Vec<u64> = union.iter().map(|&&x| x).collect();
    bottom.sort_unstable();
    bottom.truncate(k);
    let inter = bottom.iter().filter(|h| a.contains(h) && b.contains(h)).count();
    inter as f64 / k as f64
}

fn read_manifest(corpus_dir: &Path) -> Result<Vec<Value>, String> {
    let text = std::fs::read_to_string(corpus_dir.join("manifest.jsonl")).map_err(|e| e.to_string())?;
    let mut out = Vec::new();
    for line in text.lines() {
        if line.trim().is_empty() {
            continue;
        }
        out.push(serde_json::from_str(line).map_err(|e| e.to_string())?);
    }
    Ok(out)
}

pub fn dedup_corpus(
    corpus_dir: &Path,
    out_dir: &Path,
    k: usize,
    threshold: f64,
) -> Result<Value, String> {
    let manifest = read_manifest(corpus_dir)?;
    let mut by_source: HashMap<String, Vec<u8>> = HashMap::new();
    let mut sources: Vec<String> = Vec::new();
    for m in &manifest {
        let src = m["source"].as_str().unwrap().to_string();
        if !by_source.contains_key(&src) {
            sources.push(src.clone());
            by_source.insert(src.clone(), std::fs::read(corpus_dir.join(format!("{src}.txt"))).map_err(|e| e.to_string())?);
        }
    }
    let mut cache: HashMap<String, u64> = HashMap::new();
    let mut sketches: Vec<HashSet<u64>> = Vec::new();
    let mut texts: Vec<String> = Vec::new();
    for m in &manifest {
        let src = m["source"].as_str().unwrap();
        let offset = m["offset"].as_u64().unwrap() as usize;
        let length = m["length"].as_u64().unwrap() as usize;
        let raw = &by_source[src][offset..offset + length];
        let text = String::from_utf8_lossy(raw).into_owned();
        sketches.push(bottom_k(&line_hashes(&text, &mut cache), k));
        texts.push(text);
    }

    let mut kept: Vec<usize> = Vec::new();
    let mut dropped: Vec<Value> = Vec::new();
    let mut index: HashMap<u64, Vec<usize>> = HashMap::new();
    for (idx, sk) in sketches.iter().enumerate() {
        let mut candidates: HashSet<usize> = HashSet::new();
        for h in sk {
            if let Some(v) = index.get(h) {
                candidates.extend(v.iter().copied());
            }
        }
        let mut dup_of: Option<usize> = None;
        let mut dup_sim = 0.0f64;
        for &c in &candidates {
            let sim = estimate_jaccard(sk, &sketches[c], k);
            if sim >= threshold && sim > dup_sim {
                dup_of = Some(c);
                dup_sim = sim;
            }
        }
        match dup_of {
            None => {
                kept.push(idx);
                for h in sk {
                    index.entry(*h).or_default().push(idx);
                }
            }
            Some(c) => {
                dropped.push(json!({
                    "index": idx, "dup_of": c,
                    "path": manifest[idx]["path"],
                    "dup_path": manifest[c]["path"],
                    "est_jaccard": (dup_sim * 10000.0).round() / 10000.0,
                }));
            }
        }
    }

    std::fs::create_dir_all(out_dir).map_err(|e| e.to_string())?;
    let mut new_manifest: Vec<Value> = Vec::new();
    let mut per_source: serde_json::Map<String, Value> = serde_json::Map::new();
    for m in &manifest {
        let src = m["source"].as_str().unwrap().to_string();
        per_source.entry(src).or_insert_with(|| json!({"kept": 0, "dropped": 0, "bytes_out": 0}));
    }
    for src in &sources {
        let kept_src: Vec<usize> = kept.iter().copied().filter(|&i| manifest[i]["source"] == *src).collect();
        let chunks: Vec<&str> = kept_src.iter().map(|&i| texts[i].as_str()).collect();
        let mut body = chunks.join("\n\n");
        if !chunks.is_empty() {
            body.push('\n');
        }
        std::fs::write(out_dir.join(format!("{src}.txt")), &body).map_err(|e| e.to_string())?;
        if let Some(entry) = per_source.get_mut(src) {
            entry["kept"] = json!(kept_src.len());
            entry["bytes_out"] = json!(body.len());
        }
        let mut offset = 0usize;
        for i in kept_src {
            let n = texts[i].len();
            let mut rec = manifest[i].clone();
            rec["offset"] = json!(offset);
            rec["length"] = json!(n);
            new_manifest.push(rec);
            offset += n + 2;
        }
    }
    let mut per_source_dropped: HashMap<String, usize> = HashMap::new();
    for d in &dropped {
        let idx = d["index"].as_u64().unwrap() as usize;
        *per_source_dropped.entry(manifest[idx]["source"].as_str().unwrap().to_string()).or_insert(0) += 1;
    }
    for (src, n) in per_source_dropped {
        if let Some(entry) = per_source.get_mut(&src) {
            entry["dropped"] = json!(n);
        }
    }

    let mut ms = String::new();
    for rec in &new_manifest {
        ms.push_str(&serde_json::to_string(rec).unwrap());
        ms.push('\n');
    }
    std::fs::write(out_dir.join("manifest.jsonl"), ms).map_err(|e| e.to_string())?;
    let stats = json!({
        "per_source": per_source,
        "total_docs_in": manifest.len(),
        "total_kept": kept.len(),
        "total_dropped": dropped.len(),
        "k": k,
        "threshold": threshold,
        "dropped_examples": dropped.iter().take(20).cloned().collect::<Vec<_>>(),
    });
    std::fs::write(
        out_dir.join("stats.json"),
        serde_json::to_string_pretty(&stats).unwrap(),
    )
    .map_err(|e| e.to_string())?;
    Ok(stats)
}
