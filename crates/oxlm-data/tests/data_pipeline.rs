//! Ports of tests/test_build_rust_corpus.py, test_near_dedup.py,
//! test_decontaminate.py, test_pack_corpus.py.

use oxlm_data::corpus_build::*;
use oxlm_data::dedup::*;
use oxlm_data::decontaminate::*;
use oxlm_data::packed::*;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

fn tmpdir(name: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("oxlm_data_test_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&p);
    std::fs::create_dir_all(&p).unwrap();
    p
}

#[test]
fn extractor_mdbook_main_only_and_pre_preserved() {
    let html = "<html><head><title>t</title><script>var x=1;</script></head><body>\
        <nav>menu stuff</nav><main><h1>Title</h1><p>Hello   world &amp; friends</p>\
        <pre>fn main() {\n    code();\n}</pre><p>after</p></main><footer>foot</footer></body></html>";
    let out = extract_html_text(html, false);
    assert_eq!(out, "Title\n\nHello world & friends\n\nfn main() {\n    code();\n}\n\nafter");
}

#[test]
fn extractor_rustdoc_line_numbers_stripped() {
    let html = "<main><pre><a href=\"#1\" data-nosnippet>1</a>fn main() {\n<a href=\"#2\">2</a>    body();\n}</pre></main>";
    let out = extract_html_text(html, true);
    assert_eq!(out, "fn main() {\n    body();\n}");
    // same html in non-src mode keeps anchor text
    let out2 = extract_html_text(html, false);
    assert!(out2.contains("1fn main"));
}

#[test]
fn normalize_collapses_blank_runs() {
    assert_eq!(normalize_text("a\n\n\n\nb\n  \n\nc  \n"), "a\n\nb\n\nc");
    assert_eq!(normalize_text("a\r\nb\rc"), "a\nb\nc");
}

#[test]
fn deterministic_order_is_stable_permutation() {
    let items: Vec<String> = (0..20).map(|i| format!("crate-{i:02}/src/lib.rs")).collect();
    let a = deterministic_order(items.clone(), |s| s.clone());
    let b = deterministic_order(items.clone(), |s| s.clone());
    assert_eq!(a, b, "same order every run");
    assert_ne!(a, items, "must not be plain sorted order");
    let mut sorted = a.clone();
    sorted.sort();
    assert_eq!(sorted, items, "still a permutation");
}

#[test]
fn license_filter_rules() {
    assert!(license_allowed(Some("MIT")));
    assert!(license_allowed(Some("MIT OR Apache-2.0")));
    assert!(license_allowed(Some("BSD-3-Clause")));
    assert!(!license_allowed(Some("GPL-3.0")));
    assert!(!license_allowed(Some("LGPL-2.1")));
    assert!(!license_allowed(Some("proprietary")));
    assert!(!license_allowed(None));
}

fn write(path: &Path, content: &str) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, content).unwrap();
}

#[test]
fn build_corpus_end_to_end_and_quota() {
    let root = tmpdir("build");
    // fake cargo registry: <root>/registry/index/crate-1.0.0/src/lib.rs
    let reg = root.join("registry");
    let crate_dir = reg.join("index.crates.io-123/crate-one-1.0.0");
    write(&crate_dir.join("Cargo.toml"), "[package]\nname=\"x\"\nlicense = \"MIT\"\n");
    write(&crate_dir.join("src/lib.rs"), &"pub fn a() {}\n".repeat(60));
    write(&crate_dir.join("src/main.rs"), &"fn main() {}\n".repeat(60));
    // GPL crate must be skipped
    let gpl_dir = reg.join("index.crates.io-123/crate-gpl-1.0.0");
    write(&gpl_dir.join("Cargo.toml"), "[package]\nlicense = \"GPL-3.0\"\n");
    write(&gpl_dir.join("src/lib.rs"), &"pub fn gpl() {}\n".repeat(60));
    // docs: book page
    let docs = root.join("docs");
    write(&docs.join("book/ch1.html"), "<html><body><main><h1>Ch</h1><p>Some prose here.</p><pre>let x = 1;</pre></main></body></html>");

    let out = root.join("out");
    let args = BuildArgs {
        out_dir: out.clone(),
        cargo_root: reg.clone(),
        docs_root: docs.clone(),
        cargo_mb: 1.0,
        src_mb: 0.0,
        docs_mb: 1.0,
        max_file_mb: 2.0,
        min_bytes: 10,
        license_filter: true,
        dry_run: false,
        per_crate_kb: 300.0,
    };
    let stats = build_corpus(&args).unwrap();
    let cargo = &stats["cargo_rs"];
    assert_eq!(cargo["skipped_license"].as_i64().unwrap() >= 1, true);
    assert_eq!(cargo["docs_written"].as_i64().unwrap(), 2);
    let manifest_text = std::fs::read_to_string(out.join("manifest.jsonl")).unwrap();
    let recs: Vec<serde_json::Value> = manifest_text.lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    assert_eq!(recs.len(), 3);
    // offsets slice the joined source files correctly
    for rec in &recs {
        if rec["source"] == "cargo_rs" {
            let body = std::fs::read_to_string(out.join("cargo_rs.txt")).unwrap();
            let off = rec["offset"].as_u64().unwrap() as usize;
            let len = rec["length"].as_u64().unwrap() as usize;
            assert_eq!(body[off..off + len].len(), len);
            assert_eq!(rec["bytes"].as_u64().unwrap() as usize, len);
        }
    }

    // quota caps bytes_out at quota + first doc slack: use tiny quotas
    let out2 = root.join("out2");
    let args2 = BuildArgs { out_dir: out2, cargo_mb: 0.0002, docs_mb: 0.0, ..args.clone() };
    let stats2 = build_corpus(&args2).unwrap();
    assert_eq!(stats2["cargo_rs"]["docs_written"].as_i64().unwrap(), 1, "tiny quota keeps only first doc");
    assert!(stats2["cargo_rs"]["bytes_out"].as_i64().unwrap() < 2000);
}

#[test]
fn sketch_identical_disjoint_and_near() {
    let mut cache = HashMap::new();
    let a = line_hashes("a\nb\nc\nd\ne", &mut cache);
    let b = line_hashes("a\nb\nc\nd\ne", &mut cache);
    let c = line_hashes("x\ny\nz", &mut cache);
    assert_eq!(estimate_jaccard(&a, &b, 64), 1.0);
    assert_eq!(estimate_jaccard(&a, &c, 64), 0.0);
    // hash pinned to Python: int.from_bytes(blake2b(b"a", digest_size=8), "little")
    let ha = line_hashes("a", &mut HashMap::new());
    assert_eq!(ha, HashSet::from([3405396810240292928u64]));
}

#[test]
fn dedup_drops_near_keeps_distinct() {
    let root = tmpdir("dedup");
    let corpus = root.join("corpus");
    std::fs::create_dir_all(&corpus).unwrap();
    let doc1 = (0..40).map(|i| format!("line {i} unique alpha")).collect::<Vec<_>>().join("\n");
    let doc2 = doc1.clone(); // exact dup
    let doc3 = (0..40).map(|i| format!("completely different {i} beta")).collect::<Vec<_>>().join("\n");
    let body = format!("{doc1}\n\n{doc2}\n\n{doc3}\n");
    std::fs::write(corpus.join("cargo_rs.txt"), &body).unwrap();
    // Manifest offsets: doc1 at 0, doc2 right after "\n\n", doc3 after that.
    let off2 = doc1.len() + 2;
    let off3 = off2 + doc2.len() + 2;
    let manifest = format!(
        "{{\"source\":\"cargo_rs\",\"path\":\"a.rs\",\"offset\":0,\"length\":{}}}\n{{\"source\":\"cargo_rs\",\"path\":\"b.rs\",\"offset\":{off2},\"length\":{}}}\n{{\"source\":\"cargo_rs\",\"path\":\"c.rs\",\"offset\":{off3},\"length\":{}}}\n",
        doc1.len(), doc2.len(), doc3.len()
    );
    std::fs::write(corpus.join("manifest.jsonl"), manifest).unwrap();
    let out = root.join("out");
    let stats = dedup_corpus(&corpus, &out, 64, 0.8).unwrap();
    assert_eq!(stats["total_docs_in"], 3);
    assert_eq!(stats["total_kept"], 2);
    assert_eq!(stats["total_dropped"], 1);
}

// Mirrors tests/test_decontaminate.py exactly (same problem, same docs).
const DECON_PROBLEM: &str = "{\"id\":\"demo_kestrel\",\"prompt\":\"pub fn clamp_score_kestrel(value: i32, lo: i32, hi: i32) -> i32 { todo!() }\",\"tests\":\"assert_eq!(clamp_score_kestrel(5, 1, 3), 3);\"}";

fn decon_setup(root: &Path, docs: &[(&str, &str)]) -> (PathBuf, PathBuf) {
    let corpus = root.join("corpus");
    std::fs::create_dir_all(&corpus).unwrap();
    let eval = root.join("eval.jsonl");
    std::fs::write(&eval, format!("{DECON_PROBLEM}\n")).unwrap();
    let body: String = docs.iter().map(|(_, t)| format!("{t}\n\n")).collect();
    std::fs::write(corpus.join("cargo_rs.txt"), &body).unwrap();
    let mut m = String::new();
    let mut offset = 0usize;
    for (path, text) in docs {
        m.push_str(&format!(
            "{{\"source\":\"cargo_rs\",\"path\":\"{path}\",\"sha256\":\"x\",\"bytes\":{},\"offset\":{offset},\"length\":{}}}\n",
            text.len(),
            text.len()
        ));
        offset += text.len() + 2;
    }
    std::fs::write(corpus.join("manifest.jsonl"), m).unwrap();
    (corpus, eval)
}

#[test]
fn decontaminate_ngram_index() {
    let root = tmpdir("decont_idx");
    let eval = root.join("e.jsonl");
    std::fs::write(&eval, format!("{DECON_PROBLEM}\n")).unwrap();
    let (index, sizes) = load_eval_ngrams(&eval, 10).unwrap();
    assert!(sizes["demo_kestrel"] > 0);
    assert!(!index.is_empty());
}

#[test]
fn decontaminate_flags_verbatim_despite_whitespace() {
    let root = tmpdir("decont");
    // a.rs: verbatim prompt with extra internal whitespace; b/c unrelated.
    let a = "fn other() {}\npub fn clamp_score_kestrel(value:   i32, lo: i32, hi: i32) -> i32 { todo!() }\nfn end() {}";
    let b = "pub fn totally_different_function_name(x: u32) -> u32 { x + 1 }";
    let c = "short";
    let (corpus, eval) = decon_setup(&root, &[("a.rs", a), ("b.rs", b), ("c.rs", c)]);
    let (contaminated, hits) = find_contaminated(&corpus, &eval, 10).unwrap();
    let flagged: Vec<&str> = contaminated.iter().map(|c| c["path"].as_str().unwrap()).collect();
    assert_eq!(flagged, vec!["a.rs"]);
    assert_eq!(hits["demo_kestrel"], 1);
}

#[test]
fn decontaminate_short_fragment_not_flagged() {
    let root = tmpdir("decont_short");
    let (corpus, eval) = decon_setup(&root, &[("a.rs", "clamp_score_kestrel(5, 1")]);
    let (contaminated, _hits) = find_contaminated(&corpus, &eval, 10).unwrap();
    assert!(contaminated.is_empty());
}

#[test]
fn pack_and_verify_roundtrip() {
    let root = tmpdir("pack");
    let corpus = root.join("corpus");
    std::fs::create_dir_all(&corpus).unwrap();
    let d1 = "hello world first doc";
    let d2 = "second doc with fn main";
    let body = format!("{d1}\n\n{d2}\n");
    std::fs::write(corpus.join("cargo_rs.txt"), &body).unwrap();
    let m = format!(
        "{{\"source\":\"cargo_rs\",\"path\":\"a.rs\",\"sha256\":\"aa\",\"offset\":0,\"length\":{}}}\n{{\"source\":\"cargo_rs\",\"path\":\"b.rs\",\"sha256\":\"bb\",\"offset\":{},\"length\":{}}}\n",
        d1.len(), d1.len() + 2, d2.len()
    );
    std::fs::write(corpus.join("manifest.jsonl"), m).unwrap();
    let tok_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tokenizer/bpe.json");
    let prefix = root.join("pack");
    let meta = pack_corpus(&corpus, &tok_path, &prefix, 100000, None, false).unwrap();
    assert_eq!(meta["docs"], 2);
    assert!(meta["tokens"].as_u64().unwrap() > 4);
    let meta_path = root.join("pack.meta.json");
    let meta2 = verify(&meta_path).unwrap();
    assert_eq!(meta2["tokens"], meta["tokens"]);
    let (data, _) = load_packed(&meta_path).unwrap();
    assert_eq!(data.len() as u64, meta["tokens"].as_u64().unwrap());
    // every doc ends with eos
    let eos = meta["eos_id"].as_u64().unwrap() as u32;
    assert!(data.contains(&eos));

    // exclude list drops a doc; shuffle is deterministic
    let excl: HashSet<(String, String)> = [("cargo_rs".into(), "a.rs".into())].into_iter().collect();
    let meta3 = pack_corpus(&corpus, &tok_path, &root.join("packx"), 100000, Some(&excl), false).unwrap();
    assert_eq!(meta3["docs"], 1);
    assert_eq!(meta3["excluded_docs"], 1);
    let s1 = pack_corpus(&corpus, &tok_path, &root.join("packs1"), 100000, None, true).unwrap();
    let s2 = pack_corpus(&corpus, &tok_path, &root.join("packs2"), 100000, None, true).unwrap();
    assert_eq!(s1["tokens"], s2["tokens"]);
    let (d_a, _) = load_packed(&root.join("packs1.meta.json")).unwrap();
    let (d_b, _) = load_packed(&root.join("packs2.meta.json")).unwrap();
    assert_eq!(d_a, d_b, "shuffle order must be deterministic");
}
