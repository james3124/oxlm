//! Phase-3 corpus building (`scripts/build_rust_corpus.py`): cargo .rs
//! (license-filtered), rustdoc src HTML, mdBook docs; SHA-256 exact
//! dedup, per-source quotas, JSONL provenance manifest.
//!
//! The HTML extractor is a hand-written tag/text scanner reproducing the
//! Python `HTMLParser` subclass state machine (main-only text, <pre>
//! verbatim, rustdoc line-number anchors stripped, block-tags flush
//! paragraphs). Charrefs (named + numeric) are decoded for the common
//! entities Python's convert_charrefs handles; unknown entities pass
//! through literally (a documented, test-pinned approximation).

use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

pub fn sha256_hex(data: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(data);
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

/// Sort by sha256(key) — same order every run, unbiased by path alphabetics.
pub fn deterministic_order<T>(items: Vec<T>, key: impl Fn(&T) -> String) -> Vec<T> {
    let mut v: Vec<(String, T)> = items
        .into_iter()
        .map(|it| (sha256_hex(key(&it).as_bytes()), it))
        .collect();
    v.sort_by(|a, b| a.0.cmp(&b.0));
    v.into_iter().map(|(_, it)| it).collect()
}

const BLOCK_TAGS: &[&str] = &[
    "p", "div", "li", "h1", "h2", "h3", "h4", "h5", "h6", "tr", "blockquote", "section",
    "article", "ul", "ol", "table",
];

fn decode_charrefs(s: &str) -> String {
    if !s.contains('&') {
        return s.to_string();
    }
    let mut out = String::with_capacity(s.len());
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < s.len() {
        if bytes[i] == b'&' {
            if let Some(semi) = s[i..].find(';') {
                let ent = &s[i + 1..i + semi];
                let decoded: Option<String> = match ent {
                    "amp" => Some("&".into()),
                    "lt" => Some("<".into()),
                    "gt" => Some(">".into()),
                    "quot" => Some("\"".into()),
                    "apos" => Some("'".into()),
                    "nbsp" => Some("\u{a0}".into()),
                    "copy" => Some("©".into()),
                    "reg" => Some("®".into()),
                    "hellip" => Some("…".into()),
                    "mdash" => Some("—".into()),
                    "ndash" => Some("–".into()),
                    "laquo" => Some("«".into()),
                    "raquo" => Some("»".into()),
                    _ => {
                        if let Some(num) = ent.strip_prefix("#x").or_else(|| ent.strip_prefix("#X")) {
                            u32::from_str_radix(num, 16).ok().and_then(char::from_u32).map(|c| c.to_string())
                        } else if let Some(num) = ent.strip_prefix('#') {
                            num.parse::<u32>().ok().and_then(char::from_u32).map(|c| c.to_string())
                        } else {
                            None
                        }
                    }
                };
                if let Some(d) = decoded {
                    out.push_str(&d);
                    i += semi + 1;
                    continue;
                }
            }
        }
        let ch_len = s[i..].chars().next().unwrap().len_utf8();
        out.push_str(&s[i..i + ch_len]);
        i += ch_len;
    }
    out
}

#[derive(Default)]
struct Extractor {
    src_mode: bool,
    main_only: bool,
    main_depth: usize,
    skip_depth: usize,
    pre_depth: usize,
    anchor_skip: usize,
    blocks: Vec<String>,
    para: Vec<String>,
    pre: Vec<String>,
}

impl Extractor {
    fn active(&self) -> bool {
        self.skip_depth == 0 && (!self.main_only || self.main_depth > 0)
    }
    fn flush_para(&mut self) {
        if !self.para.is_empty() {
            let joined = self.para.concat();
            let text = joined.split_whitespace().collect::<Vec<_>>().join(" ");
            if !text.is_empty() {
                self.blocks.push(text);
            }
            self.para.clear();
        }
    }
    fn flush_pre(&mut self) {
        let raw = self.pre.concat();
        self.pre.clear();
        let mut lines: Vec<&str> = raw.lines().map(|l| l.trim_end()).collect();
        while !lines.is_empty() && lines[0].trim().is_empty() {
            lines.remove(0);
        }
        while !lines.is_empty() && lines[lines.len() - 1].trim().is_empty() {
            lines.pop();
        }
        if !lines.is_empty() {
            self.blocks.push(lines.join("\n"));
        }
    }
    fn start_tag(&mut self, tag: &str, attrs: &HashMap<String, String>) {
        if ["script", "style", "head", "svg"].contains(&tag) {
            self.skip_depth += 1;
            return;
        }
        if tag == "nav" || tag == "aside" || ((tag == "header" || tag == "footer") && self.main_depth == 0) {
            self.skip_depth += 1;
            return;
        }
        if tag == "main" {
            self.main_depth += 1;
            return;
        }
        if !self.active() {
            return;
        }
        if tag == "pre" {
            self.flush_para();
            self.pre_depth += 1;
            self.pre.clear();
        } else if tag == "a" && self.src_mode && self.pre_depth > 0 {
            let href = attrs.get("href").cloned().unwrap_or_default();
            let is_line_anchor = href.starts_with('#')
                && href.len() > 1
                && href[1..].chars().all(|c| c.is_ascii_digit());
            if attrs.contains_key("data-nosnippet") || is_line_anchor {
                self.anchor_skip += 1;
            }
        } else if tag == "br" {
            if self.pre_depth > 0 {
                self.pre.push("\n".into());
            } else {
                self.para.push("\n".into());
            }
        } else if BLOCK_TAGS.contains(&tag) && self.pre_depth == 0 {
            self.flush_para();
        }
    }
    fn end_tag(&mut self, tag: &str) {
        if ["script", "style", "head", "svg", "nav", "aside"].contains(&tag)
            || ((tag == "header" || tag == "footer") && self.skip_depth > 0 && self.main_depth == 0)
        {
            if self.skip_depth > 0 {
                self.skip_depth -= 1;
            }
            return;
        }
        if tag == "main" {
            self.flush_para();
            self.main_depth = self.main_depth.saturating_sub(1);
            return;
        }
        if !self.active() {
            return;
        }
        if tag == "pre" && self.pre_depth > 0 {
            self.pre_depth -= 1;
            if self.pre_depth == 0 {
                self.flush_pre();
            }
        } else if tag == "a" && self.anchor_skip > 0 {
            self.anchor_skip -= 1;
        } else if BLOCK_TAGS.contains(&tag) && self.pre_depth == 0 {
            self.flush_para();
        }
    }
    fn data(&mut self, text: &str) {
        if !self.active() {
            return;
        }
        if self.pre_depth > 0 {
            if self.anchor_skip > 0 {
                return;
            }
            self.pre.push(text.to_string());
        } else if self.main_depth > 0 || !self.main_only {
            self.para.push(text.to_string());
        }
    }
    fn finish(&mut self) {
        self.flush_para();
        if !self.pre.is_empty() {
            self.flush_pre();
        }
    }
}

fn parse_attrs(s: &str) -> HashMap<String, String> {
    let mut attrs = HashMap::new();
    let mut rest = s.trim();
    while !rest.is_empty() {
        let rest_t = rest.trim_start();
        if rest_t.is_empty() {
            break;
        }
        let name_end = rest_t
            .find(|c: char| c.is_whitespace() || c == '=')
            .unwrap_or(rest_t.len());
        let name = rest_t[..name_end].to_lowercase();
        let mut after = rest_t[name_end..].trim_start();
        let mut value = String::new();
        if let Some(stripped) = after.strip_prefix('=') {
            after = stripped.trim_start();
            if let Some(q) = after.chars().next() {
                if q == '"' || q == '\'' {
                    if let Some(end) = after[1..].find(q) {
                        value = after[1..1 + end].to_string();
                        after = &after[1 + end + 1..];
                    } else {
                        value = after[1..].to_string();
                        after = "";
                    }
                } else {
                    let vend = after.find(char::is_whitespace).unwrap_or(after.len());
                    value = after[..vend].to_string();
                    after = &after[vend..];
                }
            }
        }
        if !name.is_empty() {
            attrs.insert(name, value);
        }
        rest = after;
    }
    attrs
}

pub fn extract_html_text(html: &str, src_mode: bool) -> String {
    let mut ex = Extractor {
        src_mode,
        main_only: html.contains("<main"),
        ..Default::default()
    };
    let bytes = html.as_bytes();
    let mut i = 0usize;
    while i < html.len() {
        if bytes[i] == b'<' {
            // comment / doctype / PI: skip to '>'
            if html[i..].starts_with("<!--") {
                match html[i..].find("-->") {
                    Some(end) => {
                        i += end + 3;
                        continue;
                    }
                    None => break,
                }
            }
            match html[i..].find('>') {
                Some(rel) => {
                    let inside = &html[i + 1..i + rel];
                    let inside_trim = inside.trim();
                    if let Some(end_tag) = inside_trim.strip_prefix('/') {
                        let name: String = end_tag
                            .trim()
                            .split_whitespace()
                            .next()
                            .unwrap_or("")
                            .to_lowercase();
                        ex.end_tag(&name);
                    } else if !inside_trim.starts_with('!') && !inside_trim.starts_with('?') {
                        let self_closing = inside_trim.ends_with('/');
                        let body = inside_trim.trim_end_matches('/');
                        let name_end = body.find(char::is_whitespace).unwrap_or(body.len());
                        let name = body[..name_end].to_lowercase();
                        let attrs = parse_attrs(&body[name_end..]);
                        ex.start_tag(&name, &attrs);
                        if self_closing && !["script", "style"].contains(&name.as_str()) {
                            // HTMLParser fires startendtag -> start+end by default
                            // for handle_startendtag; mirror for void-ish tags.
                            if name != "br" {
                                ex.end_tag(&name);
                            }
                        }
                        if name == "script" || name == "style" {
                            // Content of script/style is raw text until close tag:
                            // fast-forward so '<' in JS doesn't parse as tags.
                            let close = format!("</{}", name);
                            if let Some(pos) = html[i + rel..].to_lowercase().find(&close) {
                                i += rel + pos;
                                continue;
                            }
                        }
                    }
                    i += rel + 1;
                }
                None => break,
            }
        } else {
            let next = html[i..].find('<').map(|r| i + r).unwrap_or(html.len());
            let text = decode_charrefs(&html[i..next]);
            ex.data(&text);
            i = next;
        }
    }
    ex.finish();
    ex.blocks.join("\n\n")
}

pub fn normalize_text(text: &str) -> String {
    let text = text.replace("\r\n", "\n").replace('\r', "\n");
    let mut out: Vec<&str> = Vec::new();
    let mut blank_run = 0usize;
    for ln in text.lines() {
        let ln = ln.trim_end();
        if !ln.trim().is_empty() {
            blank_run = 0;
            out.push(ln);
        } else {
            blank_run += 1;
            if blank_run <= 1 {
                out.push("");
            }
        }
    }
    out.join("\n").trim_matches('\n').to_string()
}

const DENY_LICENSE: &[&str] = &["GPL", "AGPL", "LGPL"];
const ALLOW_LICENSE: &[&str] = &["MIT", "APACHE", "BSD", "UNLICENSE", "ZLIB", "CC0", "MPL-2.0"];

pub fn license_allowed(license_str: Option<&str>) -> bool {
    let Some(s) = license_str else { return false };
    let up = s.to_uppercase();
    if DENY_LICENSE.iter().any(|d| up.contains(d)) {
        return false;
    }
    ALLOW_LICENSE.iter().any(|a| up.contains(a))
}

pub fn crate_license(
    crate_root: &Path,
    cache: &mut HashMap<PathBuf, Option<String>>,
) -> Option<String> {
    if let Some(v) = cache.get(crate_root) {
        return v.clone();
    }
    let toml_path = crate_root.join("Cargo.toml");
    let lic = std::fs::read_to_string(&toml_path).ok().and_then(|text| {
        // Python: (?m)^license\s*=\s*"([^"]+)"  (anchored at line start)
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("license") {
                let rest = rest.trim_start();
                if let Some(rest) = rest.strip_prefix('=') {
                    let rest = rest.trim_start();
                    if let Some(rest) = rest.strip_prefix('"') {
                        if let Some(end) = rest.find('"') {
                            if end > 0 {
                                return Some(rest[..end].to_string());
                            }
                        }
                    }
                }
            }
        }
        None
    });
    cache.insert(crate_root.to_path_buf(), lic.clone());
    lic
}

fn walk_sorted(root: &Path, recursive: bool, suffix: &str) -> Vec<PathBuf> {
    let mut out = Vec::new();
    fn rec(dir: &Path, recursive: bool, suffix: &str, out: &mut Vec<PathBuf>) {
        let Ok(entries) = std::fs::read_dir(dir) else { return };
        let mut paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
        paths.sort();
        for p in paths {
            if p.is_dir() {
                if recursive {
                    rec(&p, recursive, suffix, out);
                }
            } else if p.extension().map(|e| e == suffix).unwrap_or(false) && p.to_string_lossy().ends_with(suffix) {
                out.push(p);
            }
        }
    }
    if root.exists() {
        rec(root, recursive, suffix, &mut out);
    }
    out.sort();
    out
}

/// `*.rs` files under root at depth pattern */*/*.rs (registry layout):
/// yield (crate_root = root/a/b, path).
pub fn iter_cargo_rs(registry_root: &Path) -> Vec<(PathBuf, PathBuf)> {
    let mut out = Vec::new();
    if !registry_root.exists() {
        return out;
    }
    for p in walk_sorted(registry_root, true, "rs") {
        if let Ok(rel) = p.strip_prefix(registry_root) {
            let parts: Vec<_> = rel.components().collect();
            if parts.len() >= 3 {
                let crate_root = registry_root
                    .join(parts[0].as_os_str())
                    .join(parts[1].as_os_str());
                out.push((crate_root, p));
            }
        }
    }
    out.sort_by(|a, b| a.1.cmp(&b.1));
    out
}

pub fn iter_rustdoc_src(docs_root: &Path) -> Vec<PathBuf> {
    walk_sorted(&docs_root.join("src"), true, "html")
        .into_iter()
        .filter(|p| p.to_string_lossy().ends_with(".rs.html"))
        .collect()
}

const DOCS_EXCLUDE: &[&str] = &["print.html", "SUMMARY.html", "toc.html"];

pub fn iter_docs_html(docs_root: &Path) -> Vec<(String, PathBuf)> {
    let groups: &[(&str, PathBuf, bool)] = &[
        ("book", docs_root.join("book"), false),
        ("reference", docs_root.join("reference"), true),
        ("rust-by-example", docs_root.join("rust-by-example"), true),
        ("nomicon", docs_root.join("nomicon"), true),
        ("cargo", docs_root.join("cargo"), true),
        ("edition-guide", docs_root.join("edition-guide"), true),
        ("cargo-book", docs_root.join("cargo").join("book"), true),
    ];
    let mut seen: HashSet<PathBuf> = HashSet::new();
    let mut out = Vec::new();
    for (label, root, recursive) in groups {
        if !root.exists() {
            continue;
        }
        for p in walk_sorted(root, *recursive, "html") {
            let name = p.file_name().unwrap().to_string_lossy().to_string();
            if DOCS_EXCLUDE.contains(&name.as_str())
                || name.to_lowercase().contains("translation")
                || seen.contains(&p)
            {
                continue;
            }
            seen.insert(p.clone());
            out.push((label.to_string(), p));
        }
    }
    out
}

pub fn read_rs_file(path: &Path) -> Option<String> {
    let raw = std::fs::read(path).ok()?;
    if raw.contains(&0) {
        return None;
    }
    Some(String::from_utf8_lossy(&raw).into_owned())
}

fn new_stats() -> Map<String, Value> {
    let mut m = Map::new();
    for k in [
        "docs_considered",
        "docs_written",
        "bytes_out",
        "skipped_dup",
        "skipped_small",
        "skipped_large",
        "skipped_license",
        "skipped_unreadable",
        "skipped_crate_cap",
    ] {
        m.insert(k.to_string(), json!(0));
    }
    m
}

fn inc(st: &mut Map<String, Value>, key: &str) {
    let v = st.get_mut(key).unwrap();
    *v = json!(v.as_i64().unwrap() + 1);
}
fn add_bytes(st: &mut Map<String, Value>, n: usize) {
    let v = st.get_mut("bytes_out").unwrap();
    *v = json!(v.as_i64().unwrap() + n as i64);
}
fn st_get(st: &Map<String, Value>, key: &str) -> i64 {
    st.get(key).and_then(|v| v.as_i64()).unwrap_or(0)
}

#[derive(Clone)]
pub struct BuildArgs {
    pub out_dir: PathBuf,
    pub cargo_root: PathBuf,
    pub docs_root: PathBuf,
    pub cargo_mb: f64,
    pub src_mb: f64,
    pub docs_mb: f64,
    pub max_file_mb: f64,
    pub min_bytes: usize,
    pub license_filter: bool,
    pub dry_run: bool,
    pub per_crate_kb: f64,
}

struct TakeCtx<'a> {
    manifest: &'a mut Vec<Value>,
    seen: &'a mut HashSet<String>,
    min_bytes: usize,
    dry_run: bool,
}

impl<'a> TakeCtx<'a> {
    /// Returns false when quota full (mirrors Python `take`).
    fn take(
        &mut self,
        source: &str,
        rel_path: &str,
        text: Option<String>,
        chunks: &mut Vec<String>,
        st: &mut Map<String, Value>,
        quota: i64,
        offset_counter: &mut usize,
    ) -> bool {
        inc(st, "docs_considered");
        let Some(text) = text else {
            inc(st, "skipped_unreadable");
            return true;
        };
        let text = normalize_text(&text);
        let n = text.len();
        if n < self.min_bytes {
            inc(st, "skipped_small");
            return true;
        }
        let digest = sha256_hex(text.as_bytes());
        if self.seen.contains(&digest) {
            inc(st, "skipped_dup");
            return true;
        }
        if !chunks.is_empty() && st_get(st, "bytes_out") + n as i64 > quota {
            return false;
        }
        self.seen.insert(digest.clone());
        let offset = *offset_counter;
        chunks.push(text);
        inc(st, "docs_written");
        add_bytes(st, n);
        *offset_counter = offset + n + 2;
        if !self.dry_run {
            self.manifest.push(json!({
                "source": source, "path": rel_path, "sha256": digest,
                "bytes": n, "offset": offset, "length": n,
            }));
        }
        st_get(st, "bytes_out") < quota
    }
}

pub fn default_docs_root() -> PathBuf {
    let home = std::env::var("HOME").unwrap_or_default();
    let base = Path::new(&home).join(".rustup/toolchains");
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(entries) = std::fs::read_dir(&base) {
        for e in entries.flatten() {
            let p = e.path().join("share/doc/rust/html");
            if p.exists() {
                candidates.push(p);
            }
        }
    }
    candidates.sort();
    candidates.into_iter().next().unwrap_or_default()
}

pub fn build_corpus(args: &BuildArgs) -> Result<Value, String> {
    std::fs::create_dir_all(&args.out_dir).map_err(|e| e.to_string())?;
    let mut stats = Map::new();
    let mut manifest: Vec<Value> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    let max_file_bytes = (args.max_file_mb * 1e6) as i64;

    // 1. cargo_rs
    {
        let mut st = new_stats();
        let mut chunks: Vec<String> = Vec::new();
        let quota = (args.cargo_mb * 1e6) as i64;
        let mut lic_cache: HashMap<PathBuf, Option<String>> = HashMap::new();
        let mut crate_bytes: HashMap<String, i64> = HashMap::new();
        let mut cargo_offset: usize = 0;
        let per_crate_cap = (args.per_crate_kb * 1e3) as i64;
        if quota > 0 {
            let items = deterministic_order(iter_cargo_rs(&args.cargo_root), |cp| {
                cp.1.to_string_lossy().replace('\\', "/")
            });
            for (crate_root, p) in items {
                let sz = std::fs::metadata(&p).map(|m| m.len() as i64).unwrap_or(0);
                if args.license_filter
                    && !license_allowed(crate_license(&crate_root, &mut lic_cache).as_deref())
                {
                    inc(&mut st, "docs_considered");
                    inc(&mut st, "skipped_license");
                    continue;
                }
                if sz > max_file_bytes {
                    inc(&mut st, "docs_considered");
                    inc(&mut st, "skipped_large");
                    continue;
                }
                let crate_name = crate_root.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
                if crate_bytes.get(&crate_name).copied().unwrap_or(0) + sz > per_crate_cap {
                    inc(&mut st, "docs_considered");
                    inc(&mut st, "skipped_crate_cap");
                    continue;
                }
                let rel = p.strip_prefix(&args.cargo_root).unwrap().to_string_lossy().replace('\\', "/");
                let written_before = st_get(&st, "docs_written");
                if args.dry_run {
                    inc(&mut st, "docs_considered");
                    add_bytes(&mut st, sz as usize);
                    inc(&mut st, "docs_written");
                    *crate_bytes.entry(crate_name).or_insert(0) += sz;
                    if st_get(&st, "bytes_out") >= quota {
                        break;
                    }
                    continue;
                }
                let text = read_rs_file(&p);
                let mut ctx = TakeCtx { manifest: &mut manifest, seen: &mut seen, min_bytes: args.min_bytes, dry_run: args.dry_run };
                let full = ctx.take("cargo_rs", &rel, text, &mut chunks, &mut st, quota, &mut cargo_offset);
                if st_get(&st, "docs_written") > written_before {
                    *crate_bytes.entry(crate_name).or_insert(0) += sz;
                }
                if !full {
                    break;
                }
            }
        }
        if !args.dry_run && !chunks.is_empty() {
            std::fs::write(args.out_dir.join("cargo_rs.txt"), chunks.join("\n\n") + "\n")
                .map_err(|e| e.to_string())?;
        }
        stats.insert("cargo_rs".to_string(), Value::Object(st));
    }

    // 2. rustdoc_src
    {
        let mut st = new_stats();
        let mut chunks: Vec<String> = Vec::new();
        let mut src_offset: usize = 0;
        let quota = (args.src_mb * 1e6) as i64;
        if quota > 0 {
            let items = deterministic_order(iter_rustdoc_src(&args.docs_root), |p| {
                p.to_string_lossy().replace('\\', "/")
            });
            for p in items {
                let sz = std::fs::metadata(&p).map(|m| m.len() as i64).unwrap_or(0);
                if sz > max_file_bytes * 4 {
                    inc(&mut st, "docs_considered");
                    inc(&mut st, "skipped_large");
                    continue;
                }
                let rel_full = p.strip_prefix(args.docs_root.join("src")).unwrap_or(&p).to_string_lossy().to_string();
                let rel = rel_full.strip_suffix(".html").unwrap_or(&rel_full).to_string();
                if args.dry_run {
                    inc(&mut st, "docs_considered");
                    add_bytes(&mut st, sz as usize);
                    inc(&mut st, "docs_written");
                    if st_get(&st, "bytes_out") >= quota {
                        break;
                    }
                    continue;
                }
                let html = match std::fs::read_to_string(&p) {
                    Ok(h) => h,
                    Err(_) => {
                        inc(&mut st, "docs_considered");
                        inc(&mut st, "skipped_unreadable");
                        continue;
                    }
                };
                let mut ctx = TakeCtx { manifest: &mut manifest, seen: &mut seen, min_bytes: args.min_bytes, dry_run: args.dry_run };
                let full = ctx.take("rustdoc_src", &rel, Some(extract_html_text(&html, true)), &mut chunks, &mut st, quota, &mut src_offset);
                if !full {
                    break;
                }
            }
        }
        if !args.dry_run && !chunks.is_empty() {
            std::fs::write(args.out_dir.join("rustdoc_src.txt"), chunks.join("\n\n") + "\n")
                .map_err(|e| e.to_string())?;
        }
        stats.insert("rustdoc_src".to_string(), Value::Object(st));
    }

    // 3. rust_docs
    {
        let mut st = new_stats();
        let mut chunks: Vec<String> = Vec::new();
        let mut docs_offset: usize = 0;
        let quota = (args.docs_mb * 1e6) as i64;
        if quota > 0 {
            let items = deterministic_order(iter_docs_html(&args.docs_root), |lp| {
                lp.1.to_string_lossy().replace('\\', "/")
            });
            for (label, p) in items {
                let sz = std::fs::metadata(&p).map(|m| m.len() as i64).unwrap_or(0);
                if sz > max_file_bytes {
                    inc(&mut st, "docs_considered");
                    inc(&mut st, "skipped_large");
                    continue;
                }
                let rel = format!(
                    "{}/{}",
                    label,
                    p.strip_prefix(&args.docs_root).unwrap_or(&p).to_string_lossy().replace('\\', "/")
                );
                if args.dry_run {
                    inc(&mut st, "docs_considered");
                    add_bytes(&mut st, sz as usize);
                    inc(&mut st, "docs_written");
                    if st_get(&st, "bytes_out") >= quota {
                        break;
                    }
                    continue;
                }
                let html = match std::fs::read_to_string(&p) {
                    Ok(h) => h,
                    Err(_) => {
                        inc(&mut st, "docs_considered");
                        inc(&mut st, "skipped_unreadable");
                        continue;
                    }
                };
                let mut ctx = TakeCtx { manifest: &mut manifest, seen: &mut seen, min_bytes: args.min_bytes, dry_run: args.dry_run };
                let full = ctx.take("rust_docs", &rel, Some(extract_html_text(&html, false)), &mut chunks, &mut st, quota, &mut docs_offset);
                if !full {
                    break;
                }
            }
        }
        if !args.dry_run && !chunks.is_empty() {
            std::fs::write(args.out_dir.join("rust_docs.txt"), chunks.join("\n\n") + "\n")
                .map_err(|e| e.to_string())?;
        }
        stats.insert("rust_docs".to_string(), Value::Object(st));
    }

    if !args.dry_run {
        let mut s = String::new();
        for rec in &manifest {
            s.push_str(&serde_json::to_string(rec).unwrap());
            s.push('\n');
        }
        std::fs::write(args.out_dir.join("manifest.jsonl"), s).map_err(|e| e.to_string())?;
    }
    let mut total_bytes: i64 = 0;
    let mut total_docs: i64 = 0;
    for (_k, v) in stats.iter() {
        total_bytes += v.get("bytes_out").and_then(|x| x.as_i64()).unwrap_or(0);
        total_docs += v.get("docs_written").and_then(|x| x.as_i64()).unwrap_or(0);
    }
    stats.insert("_total_bytes_out".to_string(), json!(total_bytes));
    stats.insert("_total_docs".to_string(), json!(total_docs));
    std::fs::write(
        args.out_dir.join("stats.json"),
        serde_json::to_string_pretty(&Value::Object(stats.clone())).unwrap(),
    )
    .map_err(|e| e.to_string())?;
    Ok(Value::Object(stats))
}
