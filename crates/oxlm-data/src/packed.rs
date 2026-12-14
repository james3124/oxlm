//! Packed token shards (`scripts/pack_corpus.py`): uint16/uint32 LE
//! streams + `<prefix>.meta.json` sidecar, byte-identical layout.

use crate::corpus_build::deterministic_order;
use oxlm_tokenizer::load_tokenizer_file;
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::path::Path;

pub fn load_packed(meta_path: &Path) -> Result<(Vec<u32>, Value), String> {
    let text = std::fs::read_to_string(meta_path).map_err(|e| e.to_string())?;
    let meta: Value = serde_json::from_str(&text).map_err(|e| e.to_string())?;
    let is16 = meta["dtype"] == "uint16";
    let mut data: Vec<u32> = Vec::new();
    for f in meta["files"].as_array().unwrap() {
        let bytes = std::fs::read(meta_path.parent().unwrap().join(f.as_str().unwrap()))
            .map_err(|e| e.to_string())?;
        if is16 {
            for c in bytes.chunks_exact(2) {
                data.push(u16::from_le_bytes([c[0], c[1]]) as u32);
            }
        } else {
            for c in bytes.chunks_exact(4) {
                data.push(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
            }
        }
    }
    let expected = meta["tokens"].as_u64().unwrap() as usize;
    if data.len() != expected {
        return Err(format!("{} != meta tokens {expected}", data.len()));
    }
    Ok((data, meta))
}

pub fn verify(meta_path: &Path) -> Result<Value, String> {
    let text = std::fs::read_to_string(meta_path).map_err(|e| e.to_string())?;
    let meta: Value = serde_json::from_str(&text).map_err(|e| e.to_string())?;
    let elem = if meta["dtype"] == "uint16" { 2 } else { 4 };
    let mut total = 0usize;
    for f in meta["files"].as_array().unwrap() {
        let bytes = std::fs::read(meta_path.parent().unwrap().join(f.as_str().unwrap()))
            .map_err(|e| e.to_string())?;
        if bytes.len() % elem != 0 {
            return Err(format!("{} misaligned", f.as_str().unwrap()));
        }
        total += bytes.len() / elem;
    }
    let expected = meta["tokens"].as_u64().unwrap() as usize;
    if total != expected {
        return Err(format!("{total} != meta tokens {expected}"));
    }
    Ok(meta)
}

pub fn pack_corpus(
    corpus_dir: &Path,
    tokenizer_path: &Path,
    out_prefix: &Path,
    shard_tokens: usize,
    exclude_paths: Option<&HashSet<(String, String)>>,
    shuffle: bool,
) -> Result<Value, String> {
    let tok = load_tokenizer_file(tokenizer_path)?;
    let eos = tok.special_id("<|eos|>").ok_or("tokenizer missing <|eos|>")?;
    let is16 = tok.vocab_size() < 65535;
    let manifest_text = std::fs::read_to_string(corpus_dir.join("manifest.jsonl")).map_err(|e| e.to_string())?;
    let mut manifest: Vec<Value> = Vec::new();
    for line in manifest_text.lines() {
        if !line.trim().is_empty() {
            manifest.push(serde_json::from_str(line).map_err(|e| e.to_string())?);
        }
    }
    if shuffle {
        // Python: deterministic_order(manifest, key=lambda r: (r.get("sha256",""), r["path"]))
        // sorts by sha256(str(tuple)) where str((a, b)) == "('a', 'b')".
        manifest = deterministic_order(manifest, |r| {
            format!(
                "('{}', '{}')",
                r.get("sha256").and_then(|v| v.as_str()).unwrap_or(""),
                r["path"].as_str().unwrap()
            )
        });
    }
    let mut excluded = 0usize;
    if let Some(excl) = exclude_paths {
        let before = manifest.len();
        manifest.retain(|m| {
            !(excl.contains(&(m["source"].as_str().unwrap().to_string(), m["path"].as_str().unwrap().to_string())))
        });
        excluded = before - manifest.len();
    }
    let mut by_source: HashMap<String, Vec<u8>> = HashMap::new();
    for m in &manifest {
        let src = m["source"].as_str().unwrap().to_string();
        if !by_source.contains_key(&src) {
            by_source.insert(src.clone(), std::fs::read(corpus_dir.join(format!("{src}.txt"))).map_err(|e| e.to_string())?);
        }
    }

    if let Some(parent) = out_prefix.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
    }
    let name_prefix = out_prefix.file_name().unwrap().to_string_lossy().to_string();
    let parent = out_prefix.parent().unwrap_or(Path::new(".")).to_path_buf();
    let mut files: Vec<String> = Vec::new();
    let mut buf: Vec<u32> = Vec::new();
    let mut total_tokens = 0usize;
    let flush = |buf: &mut Vec<u32>, files: &mut Vec<String>| -> Result<(), String> {
        if buf.is_empty() {
            return Ok(());
        }
        let name = format!("{}-{:05}.bin", name_prefix, files.len());
        let mut bytes = Vec::with_capacity(buf.len() * if is16 { 2 } else { 4 });
        if is16 {
            for &t in buf.iter() {
                bytes.extend_from_slice(&(t as u16).to_le_bytes());
            }
        } else {
            for &t in buf.iter() {
                bytes.extend_from_slice(&t.to_le_bytes());
            }
        }
        std::fs::write(parent.join(&name), bytes).map_err(|e| e.to_string())?;
        files.push(name);
        buf.clear();
        Ok(())
    };
    for rec in &manifest {
        let offset = rec["offset"].as_u64().unwrap() as usize;
        let length = rec["length"].as_u64().unwrap() as usize;
        let raw = &by_source[rec["source"].as_str().unwrap()][offset..offset + length];
        let mut ids = tok.encode(&String::from_utf8_lossy(raw));
        ids.push(eos);
        total_tokens += ids.len();
        buf.extend(ids);
        if buf.len() >= shard_tokens {
            flush(&mut buf, &mut files)?;
        }
    }
    flush(&mut buf, &mut files)?;

    let meta = json!({
        "files": files,
        "tokens": total_tokens,
        "docs": manifest.len(),
        "vocab_size": tok.vocab_size(),
        "dtype": if is16 { "uint16" } else { "uint32" },
        "eos_id": eos,
        "tokenizer": tokenizer_path.file_name().unwrap().to_string_lossy(),
        "excluded_docs": excluded,
        "shuffled": shuffle,
    });
    let meta_path = std::path::PathBuf::from(format!("{}.meta.json", out_prefix.display()));
    std::fs::write(&meta_path, serde_json::to_string_pretty(&meta).unwrap()).map_err(|e| e.to_string())?;
    Ok(meta)
}
