//! Rust checkpoint format: `<prefix>.safetensors` (model weights, Python
//! state_dict key names) + `<prefix>.json` sidecar (+ optional
//! `<prefix>.optim.safetensors` for exact resume).
//!
//! Legacy torch `.pt` files are converted by `scripts/pt_to_safetensors.py`
//! into the same layout (optimizer_state null there = fresh optimizer).

use crate::config::GPTConfig;
use crate::gpt::GPT;
use crate::optim::AdamW;
use candle_core::{DType, Device, Result, Tensor};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

pub struct LoadedCheckpoint {
    pub model: GPT,
    pub sidecar: Value,
    pub missing: Vec<String>,
    pub unexpected: Vec<String>,
    pub optim_tensors: Option<HashMap<String, Tensor>>,
}

pub fn save_checkpoint(
    prefix: &Path,
    model: &GPT,
    optim: Option<&AdamW>,
    tokenizer: &Value,
    step: u64,
    best_val: Option<f64>,
) -> Result<()> {
    if let Some(parent) = prefix.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(candle_core::Error::from)?;
        }
    }
    let tensors = model.ctx.tensors_map();
    let st_path = PathBuf::from(format!("{}.safetensors", prefix.display()));
    candle_core::safetensors::save(&tensors, &st_path)?;

    let mut optim_meta = Value::Null;
    if let Some(opt) = optim {
        let opt_tensors: HashMap<String, Tensor> = opt.state_tensors().into_iter().collect();
        let opt_path = PathBuf::from(format!("{}.optim.safetensors", prefix.display()));
        candle_core::safetensors::save(&opt_tensors, &opt_path)?;
        optim_meta = json!({
            "file": opt_path.file_name().unwrap().to_string_lossy(),
            "step": opt.step_count,
        });
    }

    let sidecar = json!({
        "config": model.cfg.to_json_value(),
        "tokenizer": tokenizer,
        "step": step,
        "best_val": best_val,
        "optimizer_state": optim_meta,
        "source": "oxlm-rust",
    });
    let json_path = PathBuf::from(format!("{}.json", prefix.display()));
    std::fs::write(&json_path, serde_json::to_string_pretty(&sidecar).unwrap())
        .map_err(candle_core::Error::from)?;
    println!("saved -> {}", prefix.display(),);
    Ok(())
}

pub fn load_checkpoint(
    prefix: &Path,
    device: Device,
    dtype: DType,
    seed: u64,
) -> Result<LoadedCheckpoint> {
    let json_path = PathBuf::from(format!("{}.json", prefix.display()));
    let text = std::fs::read_to_string(&json_path).map_err(candle_core::Error::from)?;
    let sidecar: Value = serde_json::from_str(&text).map_err(|e| candle_core::Error::Msg(e.to_string()))?;
    let cfg_value = sidecar
        .get("config")
        .ok_or_else(|| candle_core::Error::Msg("checkpoint sidecar missing 'config'".into()))?;
    let mut cfg: GPTConfig =
        serde_json::from_value(cfg_value.clone()).map_err(|e| candle_core::Error::Msg(e.to_string()))?;
    cfg.validate().map_err(|e| candle_core::Error::Msg(e))?;

    let mut model = GPT::new(cfg, device.clone(), dtype, seed)?;
    let st_path = PathBuf::from(format!("{}.safetensors", prefix.display()));
    let tensors = candle_core::safetensors::load(&st_path, &device)?;
    let (missing, unexpected) = model.load_tensors(&tensors);

    let mut optim_tensors = None;
    if let Some(meta) = sidecar.get("optimizer_state") {
        if let Some(file) = meta.get("file").and_then(|v| v.as_str()) {
            let p = prefix.parent().unwrap_or(Path::new(".")).join(file);
            if p.exists() {
                optim_tensors = Some(candle_core::safetensors::load(&p, &device)?);
            }
        }
    }
    Ok(LoadedCheckpoint { model, sidecar, missing, unexpected, optim_tensors })
}
