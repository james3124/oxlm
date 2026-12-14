//! Corpus statistics (`scripts/corpus_stats.py`).

use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::Path;

pub fn stats_for(path: &Path) -> Result<Value, String> {
    let raw = std::fs::read(path).map_err(|e| e.to_string())?;
    let text = String::from_utf8_lossy(&raw).into_owned();
    let lines: Vec<&str> = text.lines().collect();
    let words: Vec<&str> = text.split_whitespace().collect();
    let mut chars: HashMap<char, usize> = HashMap::new();
    let mut char_order: Vec<char> = Vec::new();
    for c in text.chars() {
        if !chars.contains_key(&c) {
            char_order.push(c);
        }
        *chars.entry(c).or_insert(0) += 1;
    }
    let unique_lines: std::collections::HashSet<&str> = lines.iter().copied().collect();
    let mut charset: Vec<char> = chars.keys().copied().collect();
    charset.sort_unstable();
    let top = |counts: &HashMap<char, usize>, order: &[char]| -> Vec<Value> {
        let mut v: Vec<(char, usize)> = counts.iter().map(|(&c, &n)| (c, n)).collect();
        let pos: HashMap<char, usize> = order.iter().enumerate().map(|(i, &c)| (c, i)).collect();
        v.sort_by(|a, b| b.1.cmp(&a.1).then(pos[&a.0].cmp(&pos[&b.0])));
        v.truncate(8);
        v.iter().map(|(c, n)| json!([c.to_string(), n])).collect()
    };
    let mut word_counts: HashMap<&str, usize> = HashMap::new();
    let mut word_order: Vec<&str> = Vec::new();
    for w in &words {
        if !word_counts.contains_key(w) {
            word_order.push(w);
        }
        *word_counts.entry(w).or_insert(0) += 1;
    }
    let mut top_words: Vec<(&str, usize)> = word_counts.iter().map(|(&w, &n)| (w, n)).collect();
    let wpos: HashMap<&str, usize> = word_order.iter().enumerate().map(|(i, &w)| (w, i)).collect();
    top_words.sort_by(|a, b| b.1.cmp(&a.1).then(wpos[a.0].cmp(&wpos[b.0])));
    top_words.truncate(8);

    let n_lines = lines.len();
    Ok(json!({
        "bytes": raw.len(),
        "chars": text.chars().count(),
        "lines": n_lines,
        "words": words.len(),
        "unique_chars": chars.len(),
        "charset": charset.iter().collect::<String>(),
        "digits": text.chars().filter(|c| c.is_numeric()).count(),
        "avg_line_len": if n_lines > 0 { lines.iter().map(|l| l.chars().count()).sum::<usize>() as f64 / n_lines as f64 } else { 0.0 },
        "max_line_len": lines.iter().map(|l| l.chars().count()).max().unwrap_or(0),
        "blank_line_frac": if n_lines > 0 { lines.iter().filter(|l| l.trim().is_empty()).count() as f64 / n_lines as f64 } else { 0.0 },
        "unique_lines": unique_lines.len(),
        "top_chars": top(&chars, &char_order),
        "top_words": top_words.iter().map(|(w, n)| json!([w, n])).collect::<Vec<_>>(),
    }))
}
