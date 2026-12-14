//! Decontamination (`scripts/decontaminate.py`): word n-gram overlap
//! between eval problems and corpus docs. Hash values are never
//! persisted (Python uses salted `hash()`), so any stable in-process
//! hasher gives identical decisions; we use SipHash13 via DefaultHasher.

use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::hash::{Hash, Hasher};
use std::path::Path;

fn tokens_of(text: &str) -> Vec<String> {
    // Python: TOKEN_RE = [A-Za-z0-9_]+ | [^\w\s], where \w is Unicode-aware
    // ('_' or alphanumeric) and \s also covers \u{1c}-\u{1f}, \u{85}
    // (matches the oxlm-tokenizer pretokenizer's is_py_space).
    let is_py_space = |c: char| c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c);
    let mut out = Vec::new();
    let mut cur = String::new();
    for c in text.chars() {
        if c.is_ascii_alphanumeric() || c == '_' {
            cur.push(c);
        } else {
            if !cur.is_empty() {
                out.push(std::mem::take(&mut cur));
            }
            let is_word = c == '_' || c.is_alphanumeric();
            if !is_py_space(c) && !is_word {
                out.push(c.to_string());
            }
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

fn hash_tuple(tokens: &[String]) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    tokens.hash(&mut h);
    h.finish()
}

fn ngram_hashes(tokens: &[String], n: usize) -> HashSet<u64> {
    if tokens.len() < n {
        return HashSet::new();
    }
    (0..=tokens.len() - n).map(|i| hash_tuple(&tokens[i..i + n])).collect()
}

pub fn load_eval_ngrams(eval_path: &Path, n: usize) -> Result<(HashMap<u64, HashSet<String>>, HashMap<String, usize>), String> {
    let text = std::fs::read_to_string(eval_path).map_err(|e| e.to_string())?;
    let mut index: HashMap<u64, HashSet<String>> = HashMap::new();
    let mut sizes: HashMap<String, usize> = HashMap::new();
    for line in text.lines() {
        if line.trim().is_empty() {
            continue;
        }
        let prob: Value = serde_json::from_str(line).map_err(|e| e.to_string())?;
        let prompt = prob.get("prompt").and_then(|v| v.as_str()).unwrap_or("");
        let tests = prob.get("tests").and_then(|v| v.as_str()).unwrap_or("");
        let toks = tokens_of(&format!("{prompt}\n{tests}"));
        let hashes = ngram_hashes(&toks, n);
        let pid = prob["id"].as_str().unwrap().to_string();
        sizes.insert(pid.clone(), hashes.len());
        for h in hashes {
            index.entry(h).or_default().insert(pid.clone());
        }
    }
    Ok((index, sizes))
}

pub fn find_contaminated(
    corpus_dir: &Path,
    eval_path: &Path,
    n: usize,
) -> Result<(Vec<Value>, HashMap<String, usize>), String> {
    let (index, _sizes) = load_eval_ngrams(eval_path, n)?;
    let manifest_text = std::fs::read_to_string(corpus_dir.join("manifest.jsonl")).map_err(|e| e.to_string())?;
    let mut manifest = Vec::new();
    for line in manifest_text.lines() {
        if !line.trim().is_empty() {
            manifest.push(serde_json::from_str::<Value>(line).map_err(|e| e.to_string())?);
        }
    }
    let mut by_source: HashMap<String, Vec<u8>> = HashMap::new();
    let mut contaminated: Vec<Value> = Vec::new();
    let mut hits: HashMap<String, usize> = HashMap::new();
    for rec in &manifest {
        let src = rec["source"].as_str().unwrap().to_string();
        if !by_source.contains_key(&src) {
            by_source.insert(src.clone(), std::fs::read(corpus_dir.join(format!("{src}.txt"))).map_err(|e| e.to_string())?);
        }
        let offset = rec["offset"].as_u64().unwrap() as usize;
        let length = rec["length"].as_u64().unwrap() as usize;
        let raw = &by_source[&src][offset..offset + length];
        let toks = tokens_of(&String::from_utf8_lossy(raw));
        let mut matched: HashMap<String, usize> = HashMap::new();
        if toks.len() >= n {
            for i in 0..=toks.len() - n {
                if let Some(pids) = index.get(&hash_tuple(&toks[i..i + n])) {
                    for pid in pids {
                        *matched.entry(pid.clone()).or_insert(0) += 1;
                    }
                }
            }
        }
        if !matched.is_empty() {
            let mut problems: Vec<String> = matched.keys().cloned().collect();
            problems.sort();
            for pid in &problems {
                *hits.entry(pid.clone()).or_insert(0) += 1;
            }
            let mut hits_map = serde_json::Map::new();
            for pid in &problems {
                hits_map.insert(pid.clone(), json!(matched[pid]));
            }
            contaminated.push(json!({
                "source": src,
                "path": rec["path"],
                "sha256": rec.get("sha256").cloned().unwrap_or(Value::Null),
                "problems": problems,
                "ngram_hits": Value::Object(hits_map),
            }));
        }
    }
    Ok((contaminated, hits))
}
