//! Tokenizer-training parity: Rust training must reproduce Python's
//! merges/events on the same corpus (deterministic tie-breaks).

use oxlm_tokenizer::train_v2::train_v2;
use oxlm_tokenizer::train_v3::train_v3;
use oxlm_tokenizer::BPETokenizer;
use std::path::PathBuf;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

#[test]
fn v2_training_reproduces_bundled_sample_tokenizer() {
    let text = std::fs::read_to_string(repo_root().join("data/sample.txt")).unwrap();
    let trained = train_v2(&text, 800, None, 2, false).unwrap();
    let expected = BPETokenizer::load(repo_root().join("tokenizer/bpe.json")).unwrap();
    assert_eq!(trained.vocab_size, expected.vocab_size);
    assert_eq!(trained.merges, expected.merges, "v2 merges diverge from Python");
    assert_eq!(trained.special_tokens, expected.special_tokens);
}

#[test]
fn v2_training_honours_exact_vocab_and_roundtrips() {
    let text = "the quick brown fox jumps over the lazy dog. ".repeat(50);
    // 256 bytes + 256 default specials => vocab must be >= 512 for merges.
    // This tiny corpus exhausts frequent pairs before 800 (Python stops
    // there too); exact-size honouring is pinned on sample.txt above.
    let tok = train_v2(&text, 800, None, 2, false).unwrap();
    assert!(tok.vocab_size > 512 && tok.vocab_size <= 800, "vocab={}", tok.vocab_size);
    for probe in ["the quick brown fox", "zzz unseen é😀", "2026 2031"] {
        assert_eq!(tok.decode(&tok.encode(probe)), probe);
    }
}

#[test]
fn v3_training_effective_vocab_and_no_removed_in_output() {
    let text = std::fs::read_to_string(repo_root().join("data/sample.txt")).unwrap();
    let tok = train_v3(&text, 800, None, Some(0.9), true, 0.7, 2, 64, false).unwrap();
    assert_eq!(tok.effective_vocab_size, 800, "v3 effective vocab honoured");
    assert!(!tok.removed_tokens.is_empty(), "picky removals should occur on sample");
    let ids = tok.encode("the quick brown fox\n\nof the people");
    assert!(
        ids.iter().all(|i| !tok.removed_tokens.contains(i)),
        "removed token ids must never be emitted"
    );
    assert_eq!(
        tok.decode(&ids),
        "the quick brown fox\n\nof the people"
    );
}

#[test]
fn v3_no_picky_means_no_removals() {
    let text = "hello world hello there hello world ".repeat(30);
    let tok = train_v3(&text, 800, None, None, false, 0.7, 2, 64, false).unwrap();
    assert!(!tok.merges.is_empty(), "training should actually merge");
    assert!(tok.removed_tokens.is_empty());
    assert_eq!(tok.effective_vocab_size, tok.vocab_size);
}

#[test]
fn v3_superwords_form_only_when_enabled() {
    let para = "alpha beta gamma delta epsilon zeta eta theta\n\n".repeat(40);
    let with_sw =
        train_v3(&para, 800, None, None, true, 0.5, 2, 64, false).unwrap();
    let without =
        train_v3(&para, 800, None, None, false, 0.5, 2, 64, false).unwrap();
    assert!(
        !with_sw.superword_ids().is_empty(),
        "superwords=true should form cross-whitespace tokens"
    );
    assert!(
        without.superword_ids().is_empty(),
        "superwords=false must not cross pre-token boundaries"
    );
}
