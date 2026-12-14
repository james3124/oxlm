//! OxLM GPT in Rust on candle — a faithful port of `oxlm/model.py`,
//! `oxlm/utils.py` (optimizer/LR), and the checkpoint contract in
//! `oxlm/train.py` (safetensors + JSON sidecar instead of pickle).

pub mod attn;
pub mod attn_sparse;
pub mod block;
pub mod checkpoint;
pub mod config;
pub mod gpt;
pub mod mlp;
pub mod moe;
pub mod ngram;
pub mod norm;
pub mod optim;
pub mod param;

pub use config::GPTConfig;
pub use gpt::GPT;
