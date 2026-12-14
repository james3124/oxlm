//! Ports of `tests/test_model.py` and the batch-1-relevant parts of
//! `tests/test_phase4_arch.py` (legacy defaults, RMSNorm, RoPE, SwiGLU).

use candle_core::{Device, Tensor, DType};
use oxlm_model::config::GPTConfig;
use oxlm_model::optim::get_lr;
use oxlm_model::GPT;
use rand::rngs::StdRng;
use rand::SeedableRng;

fn cfg_small() -> GPTConfig {
    let mut c = GPTConfig::from_json_str(
        r#"{"vocab_size": 65, "block_size": 32, "n_layer": 2, "n_head": 2, "n_embd": 32, "dropout": 0.0}"#,
    )
    .unwrap();
    c.validate().unwrap();
    c
}

fn batch_ids(b: usize, t: usize, vocab: u32, seed: u64) -> Tensor {
    let mut rng = StdRng::seed_from_u64(seed);
    let v: Vec<u32> = (0..b * t)
        .map(|_| (rng.random::<f32>() * vocab as f32) as u32 % vocab)
        .collect();
    Tensor::from_vec(v, (b, t), &Device::Cpu).unwrap()
}

use rand::RngExt;

#[test]
fn forward_shape_and_finite_loss() {
    let cfg = cfg_small();
    let model = GPT::new(cfg.clone(), Device::Cpu, DType::F32, 1337).unwrap();
    let idx = batch_ids(2, 16, 65, 1);
    let targets = batch_ids(2, 16, 65, 2);
    let (logits, loss, _) = model.forward(&idx, Some(&targets), true).unwrap();
    assert_eq!(logits.dims(), &[2, 16, 65]);
    let loss = loss.unwrap();
    let lv = loss.to_scalar::<f32>().unwrap();
    assert!(lv.is_finite() && lv > 0.0, "loss={lv}");
    // no targets -> no loss
    let (_, loss2, _) = model.forward(&idx, None, true).unwrap();
    assert!(loss2.is_none());
}

#[test]
fn causal_no_future_leakage() {
    let cfg = cfg_small();
    let model = GPT::new(cfg, Device::Cpu, DType::F32, 42).unwrap();
    let idx = batch_ids(1, 12, 65, 3);
    let (l1, _, _) = model.forward(&idx, None, false).unwrap();
    // change last token; earlier logits must be unchanged
    let mut v = idx.to_vec2::<u32>().unwrap();
    v[0][11] = (v[0][11] + 7) % 65;
    let idx2 = Tensor::from_vec(v.concat(), (1, 12), &Device::Cpu).unwrap();
    let (l2, _, _) = model.forward(&idx2, None, false).unwrap();
    let a = l1.narrow(1, 0, 11).unwrap().to_vec3::<f32>().unwrap();
    let b = l2.narrow(1, 0, 11).unwrap().to_vec3::<f32>().unwrap();
    for i in 0..11 {
        for j in 0..65 {
            assert!((a[0][i][j] - b[0][i][j]).abs() < 1e-5, "leak at pos {i} col {j}");
        }
    }
}

#[test]
fn rejects_too_long() {
    let model = GPT::new(cfg_small(), Device::Cpu, DType::F32, 1).unwrap();
    let idx = batch_ids(1, 33, 65, 4);
    assert!(model.forward(&idx, None, false).is_err());
}

#[test]
fn generate_shape_and_greedy_deterministic() {
    let model = GPT::new(cfg_small(), Device::Cpu, DType::F32, 5).unwrap();
    let idx = batch_ids(1, 4, 65, 6);
    let mut rng = StdRng::seed_from_u64(9);
    let out = model.generate(&idx, 8, 0.8, Some(40), None, &mut rng).unwrap();
    assert_eq!(out.dims(), &[1, 12]);
    // temperature->0 greedy-ish determinism: same rng seed, temp tiny picks argmax almost surely run twice equal
    let mut r1 = StdRng::seed_from_u64(1);
    let o1 = model.generate(&idx, 6, 1e-8, None, None, &mut r1).unwrap();
    let mut r2 = StdRng::seed_from_u64(2);
    let o2 = model.generate(&idx, 6, 1e-8, None, None, &mut r2).unwrap();
    assert_eq!(o1.to_vec2::<u32>().unwrap(), o2.to_vec2::<u32>().unwrap());
}

#[test]
fn weight_tying_lm_head_is_embedding() {
    let model = GPT::new(cfg_small(), Device::Cpu, DType::F32, 11).unwrap();
    let tensors = model.ctx.tensors_map();
    assert!(tensors.contains_key("token_embedding.weight"));
    assert!(!tensors.contains_key("lm_head.weight"), "tied head must not be saved separately");
}

#[test]
fn backward_produces_grads_and_step_reduces_loss() {
    let cfg = cfg_small();
    let model = GPT::new(cfg, Device::Cpu, DType::F32, 21).unwrap();
    let idx = batch_ids(2, 16, 65, 12);
    let targets = batch_ids(2, 16, 65, 13);
    let mut opt = oxlm_model::optim::AdamW::new(model.named_params(), 3e-3, 0.1).unwrap();
    let mut losses = Vec::new();
    for _ in 0..30 {
        let (_, loss, _) = model.forward(&idx, Some(&targets), true).unwrap();
        let loss = loss.unwrap();
        losses.push(loss.to_scalar::<f32>().unwrap());
        let grads = loss.backward().unwrap();
        opt.step(&grads).unwrap();
    }
    assert!(losses[29] < losses[0], "loss should drop: {} -> {}", losses[0], losses[29]);
    assert!(losses.iter().all(|l| l.is_finite()));
}

#[test]
fn lr_schedule_python_values() {
    // port of test_warmup_and_decay boundary checks
    assert!((get_lr(0, 1.0, 0.1, 10, 100) - 0.1).abs() < 1e-12);
    assert!((get_lr(9, 1.0, 0.1, 10, 100) - 1.0).abs() < 1e-12);
    assert!((get_lr(100, 1.0, 0.1, 10, 100) - 0.1).abs() < 1e-9);
    assert!((get_lr(150, 1.0, 0.1, 10, 100) - 0.1).abs() < 1e-12);
    let mid = get_lr(55, 1.0, 0.1, 10, 100);
    assert!(mid > 0.1 && mid < 1.0);
}

#[test]
fn modern_config_rms_rope_swiglu() {
    let mut cfg = GPTConfig::from_json_str(
        r#"{"vocab_size": 50, "block_size": 32, "n_layer": 2, "n_head": 2, "n_embd": 32,
            "dropout": 0.0, "norm_type": "rms", "pos_type": "rope", "mlp_type": "swiglu"}"#,
    )
    .unwrap();
    cfg.validate().unwrap();
    let model = GPT::new(cfg, Device::Cpu, DType::F32, 3).unwrap();
    let idx = batch_ids(1, 10, 50, 8);
    let (logits, loss, _) = model.forward(&idx, Some(&idx), true).unwrap();
    assert_eq!(logits.dims(), &[1, 10, 50]);
    assert!(loss.unwrap().to_scalar::<f32>().unwrap().is_finite());
    // rope: no pos_embedding params; rms norm: no bias params
    let tensors = model.ctx.tensors_map();
    assert!(!tensors.keys().any(|k| k.contains("pos_embedding")), "rope must not save position table");
    assert!(!tensors.keys().any(|k| k.ends_with("ln1.bias")), "RMSNorm has no bias");
    assert!(tensors.contains_key("blocks.0.mlp.gate.weight"));
    assert!(tensors.contains_key("blocks.0.ln1.weight"));
}

#[test]
fn legacy_defaults_are_layer_and_learned() {
    let cfg = GPTConfig::new(65);
    assert_eq!(cfg.norm_type, "layer");
    assert_eq!(cfg.pos_type, "learned");
    assert_eq!(cfg.mlp_type, "gelu");
    assert_eq!(cfg.attn_type, "mha");
    let model = GPT::new(cfg, Device::Cpu, DType::F32, 1).unwrap();
    let tensors = model.ctx.tensors_map();
    assert!(tensors.contains_key("pos_embedding.weight"));
    assert!(tensors.contains_key("blocks.0.ln1.bias"), "LayerNorm has bias");
    assert!(tensors.contains_key("blocks.0.mlp.net.0.weight"));
}

#[test]
fn invalid_configs_rejected() {
    for bad in [
        r#"{"vocab_size":10,"n_embd":30,"n_head":4}"#,            // n_embd % n_head
        r#"{"vocab_size":10,"attn_type":"nope"}"#,
        r#"{"vocab_size":10,"norm_type":"nope"}"#,
        r#"{"vocab_size":10,"pos_type":"rope","n_embd":30,"n_head":2}"#, // odd head_dim 15
        r#"{"vocab_size":10,"n_head":4,"n_kv_heads":3}"#,          // not dividing
    ] {
        let mut c = GPTConfig::from_json_str(bad).unwrap();
        assert!(c.validate().is_err(), "should reject {bad}");
    }
}

#[test]
fn configs_dir_loads() {
    for name in ["tiny.json", "pilot20m.json", "mvp1b.json", "k3lite.json"] {
        let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let text = std::fs::read_to_string(root.join("configs").join(name)).unwrap();
        let mut v: serde_json::Value = serde_json::from_str(&text).unwrap();
        v.as_object_mut().unwrap().insert("vocab_size".into(), serde_json::json!(1000));
        let mut cfg: GPTConfig = serde_json::from_value(v).unwrap();
        assert!(cfg.validate().is_ok(), "config {name} should validate: {:?}", cfg.attn_type);
    }
}
