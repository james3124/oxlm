//! OxLM data pipeline in Rust: batching + packed shards (train input),
//! Rust code corpus building, MinHash near-dedup, eval decontamination,
//! and corpus statistics. Ports of `oxlm/data.py`, `oxlm/utils.py`
//! helpers, and `scripts/{pack_corpus,near_dedup,decontaminate,
//! build_rust_corpus,corpus_stats}.py`.

pub mod batch;
pub mod corpus_build;
pub mod dedup;
pub mod decontaminate;
pub mod packed;
pub mod stats;
