//! `GPTConfig`: serde mirror of the Python dataclass (`oxlm/model.py:35-114`).
//! Field names/defaults are identical so `configs/*.json` and checkpoint
//! sidecars interchange with Python. `validate()` ports `__post_init__`.

use serde::{Deserialize, Serialize};

fn d_block_size() -> usize { 128 }
fn d_n_layer() -> usize { 4 }
fn d_n_head() -> usize { 4 }
fn d_n_embd() -> usize { 128 }
fn d_dropout() -> f64 { 0.1 }
fn d_attn_type() -> String { "mha".to_string() }
fn d_ssa_block_size() -> usize { 16 }
fn d_ssa_topk_blocks() -> usize { 2 }
fn d_ssa_local_window() -> usize { 32 }
fn d_ssa_sinks() -> usize { 4 }
fn d_norm_type() -> String { "layer".to_string() }
fn d_pos_type() -> String { "learned".to_string() }
fn d_rope_theta() -> f64 { 10000.0 }
fn d_mlp_type() -> String { "gelu".to_string() }
fn d_situ_beta1() -> f64 { 4.0 }
fn d_situ_beta2() -> f64 { 25.0 }
fn d_moe_balance_mode() -> String { "bias".to_string() }
fn d_dsa_index_heads() -> usize { 4 }
fn d_dsa_index_dim() -> usize { 32 }
fn d_dsa_topk_tokens() -> usize { 64 }
fn d_dsa_aux_weight() -> f64 { 0.01 }
fn d_mtp_weight() -> f64 { 0.3 }
fn d_moe_topk() -> usize { 2 }
fn d_moe_shared() -> usize { 1 }
fn d_moe_gamma() -> f64 { 0.01 }

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GPTConfig {
    pub vocab_size: usize,
    #[serde(default = "d_block_size")]
    pub block_size: usize,
    #[serde(default = "d_n_layer")]
    pub n_layer: usize,
    #[serde(default = "d_n_head")]
    pub n_head: usize,
    #[serde(default = "d_n_embd")]
    pub n_embd: usize,
    #[serde(default = "d_dropout")]
    pub dropout: f64,
    #[serde(default = "d_attn_type")]
    pub attn_type: String,
    #[serde(default)]
    pub n_kv_heads: Option<usize>,
    #[serde(default)]
    pub kv_latent_dim: Option<usize>,
    #[serde(default)]
    pub q_latent_dim: Option<usize>,
    #[serde(default = "d_ssa_block_size")]
    pub ssa_block_size: usize,
    #[serde(default = "d_ssa_topk_blocks")]
    pub ssa_topk_blocks: usize,
    #[serde(default = "d_ssa_local_window")]
    pub ssa_local_window: usize,
    #[serde(default = "d_ssa_sinks")]
    pub ssa_sinks: usize,
    #[serde(default = "d_norm_type")]
    pub norm_type: String,
    #[serde(default = "d_pos_type")]
    pub pos_type: String,
    #[serde(default = "d_rope_theta")]
    pub rope_theta: f64,
    #[serde(default = "d_mlp_type")]
    pub mlp_type: String,
    #[serde(default)]
    pub mlp_hidden_dim: Option<usize>,
    #[serde(default = "d_situ_beta1")]
    pub situ_beta1: f64,
    #[serde(default = "d_situ_beta2")]
    pub situ_beta2: f64,
    #[serde(default)]
    pub attn_residuals: bool,
    #[serde(default)]
    pub moe_latent_dim: Option<usize>,
    #[serde(default = "d_moe_balance_mode")]
    pub moe_balance_mode: String,
    #[serde(default)]
    pub ngram_vocab_size: usize,
    #[serde(default = "d_dsa_index_heads")]
    pub dsa_index_heads: usize,
    #[serde(default = "d_dsa_index_dim")]
    pub dsa_index_dim: usize,
    #[serde(default = "d_dsa_topk_tokens")]
    pub dsa_topk_tokens: usize,
    #[serde(default = "d_dsa_aux_weight")]
    pub dsa_aux_weight: f64,
    #[serde(default)]
    pub qk_norm: bool,
    #[serde(default)]
    pub mtp_depth: usize,
    #[serde(default = "d_mtp_weight")]
    pub mtp_weight: f64,
    #[serde(default)]
    pub moe_experts: usize,
    #[serde(default = "d_moe_topk")]
    pub moe_topk: usize,
    #[serde(default = "d_moe_shared")]
    pub moe_shared_experts: usize,
    #[serde(default)]
    pub moe_expert_dim: Option<usize>,
    #[serde(default = "d_moe_gamma")]
    pub moe_balance_gamma: f64,
}

impl GPTConfig {
    pub fn new(vocab_size: usize) -> Self {
        let mut cfg: GPTConfig = serde_json::from_str(&format!(r#"{{"vocab_size":{vocab_size}}}"#))
            .expect("defaults build");
        cfg.validate().expect("defaults validate");
        cfg
    }

    pub fn head_dim(&self) -> usize {
        self.n_embd / self.n_head
    }

    /// Port of Python `GPTConfig.__post_init__` (fills None defaults,
    /// asserts invariants). Error strings carry the Python assert messages.
    pub fn validate(&mut self) -> Result<(), String> {
        let err = |m: &str| Err(m.to_string());
        if self.n_head == 0 || self.n_embd % self.n_head != 0 {
            return err("n_embd must divide evenly by n_head");
        }
        if !["mha", "gqa", "mla", "ssa", "dsa", "hybrid", "hybrid_dsa"].contains(&self.attn_type.as_str()) {
            return err(&format!("invalid attn_type: {}", self.attn_type));
        }
        if self.attn_residuals && self.ngram_vocab_size > 0 {
            return err("n-gram injection + AttnRes combo not supported (v1)");
        }
        if self.ngram_vocab_size > 0 {
            if self.n_layer < 2 {
                return err("n-gram embeddings inject at layer 2 (need >=2 layers)");
            }
            if self.ngram_vocab_size < 4 {
                return err("ngram_vocab_size must be >= 4 (split in half)");
            }
        }
        if self.dsa_index_heads == 0 || self.dsa_index_dim == 0 || self.dsa_topk_tokens == 0 {
            return err("dsa index params must be > 0");
        }
        if !["gelu", "swiglu", "situ"].contains(&self.mlp_type.as_str()) {
            return err(&format!("invalid mlp_type: {}", self.mlp_type));
        }
        if self.situ_beta1 <= 0.0 || self.situ_beta2 <= 0.0 {
            return err("situ betas must be > 0");
        }
        if !["bias", "quantile"].contains(&self.moe_balance_mode.as_str()) {
            return err(&format!("invalid moe_balance_mode: {}", self.moe_balance_mode));
        }
        if let Some(lat) = self.moe_latent_dim {
            if self.moe_experts == 0 || lat == 0 {
                return err("moe_latent_dim requires moe_experts > 0 and latent > 0");
            }
        }
        if self.attn_residuals && self.mtp_depth != 0 {
            return err("AttnRes + MTP not supported (MTP blocks use plain residuals)");
        }
        if self.ssa_block_size == 0 || self.ssa_topk_blocks == 0 {
            return err("ssa_block_size/ssa_topk_blocks must be > 0");
        }
        if self.ssa_local_window == 0 {
            return err("ssa_local_window must be > 0");
        }
        if !["layer", "rms"].contains(&self.norm_type.as_str()) {
            return err(&format!("invalid norm_type: {}", self.norm_type));
        }
        if !["learned", "rope"].contains(&self.pos_type.as_str()) {
            return err(&format!("invalid pos_type: {}", self.pos_type));
        }
        if self.pos_type == "rope" && self.head_dim() % 2 != 0 {
            return err("RoPE needs even head_dim");
        }
        if self.n_kv_heads.is_none() {
            self.n_kv_heads = Some(self.n_head);
        }
        let nkv = self.n_kv_heads.unwrap();
        if nkv == 0 || self.n_head % nkv != 0 {
            return err("n_head must divide by n_kv_heads");
        }
        if self.attn_type == "mla" || self.attn_type == "hybrid" {
            if self.kv_latent_dim.is_none() {
                self.kv_latent_dim = Some(self.head_dim());
            }
            if self.q_latent_dim.is_none() {
                self.q_latent_dim = Some(self.n_embd);
            }
            if self.kv_latent_dim == Some(0) || self.q_latent_dim == Some(0) {
                return err("mla latent dims must be > 0");
            }
        }
        if self.moe_experts > 0 {
            if self.moe_topk == 0 || self.moe_topk > self.moe_experts {
                return err("moe_topk must satisfy 1 <= topk <= moe_experts");
            }
        }
        Ok(())
    }

    /// KV heads actually used by a (non-MLA) attention module, Python-style:
    /// MLA in CausalSelfAttention uses n_head KV heads from the latent.
    pub fn effective_attn_type(&self) -> &str {
        match self.attn_type.as_str() {
            "mla" | "hybrid" => "mla",
            "dsa" | "hybrid_dsa" => "dsa",
            other => other,
        }
    }

    pub fn n_kv_effective(&self) -> usize {
        if self.effective_attn_type() == "mla" {
            self.n_head
        } else {
            self.n_kv_heads.unwrap_or(self.n_head)
        }
    }

    /// Load a `configs/*.json`-style object, ignoring unknown keys
    /// (e.g. `_comment`). Does NOT run validate() — callers do.
    pub fn from_json_str(s: &str) -> Result<Self, String> {
        serde_json::from_str(s).map_err(|e| format!("invalid GPTConfig JSON: {e}"))
    }

    pub fn to_json_value(&self) -> serde_json::Value {
        serde_json::to_value(self).expect("config serializes")
    }
}
