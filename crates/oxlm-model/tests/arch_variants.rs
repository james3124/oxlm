//! Ports of `tests/test_deepseek_arch.py`, `tests/test_kimi_k3_arch.py`,
//! `tests/test_qwen4_arch.py` and Phase-4 combined checks.

use candle_core::{Device, Tensor, DType};
use oxlm_model::block::{BlockAttn, FeedForward};
use oxlm_model::config::GPTConfig;
use oxlm_model::GPT;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

fn cfg_from(s: &str) -> GPTConfig {
    let mut c = GPTConfig::from_json_str(s).unwrap();
    c.validate().unwrap();
    c
}
fn base(extra: &str) -> GPTConfig {
    cfg_from(&format!(
        r#"{{"vocab_size": 50, "block_size": 32, "n_layer": 3, "n_head": 4, "n_embd": 64,
            "dropout": 0.0 {extra}}}"#
    ))
}
fn ids(t: usize, seed: u64) -> Tensor {
    let mut rng = StdRng::seed_from_u64(seed);
    Tensor::from_vec(
        (0..t).map(|_| (rng.random::<f32>() * 50.0) as u32 % 50).collect::<Vec<_>>(),
        (1, t),
        &Device::Cpu,
    )
    .unwrap()
}
fn assert_causal(model: &GPT, t: usize) {
    let idx = ids(t, 7);
    let (l1, _, _) = model.forward(&idx, None, false).unwrap();
    let mut v = idx.to_vec2::<u32>().unwrap();
    v[0][t - 1] = (v[0][t - 1] + 3) % 50;
    let idx2 = Tensor::from_vec(v.concat(), (1, t), &Device::Cpu).unwrap();
    let (l2, _, _) = model.forward(&idx2, None, false).unwrap();
    let cut = if model.cfg.mtp_depth > 0 { t - 1 } else { t - 1 };
    let a = l1.narrow(1, 0, cut).unwrap().to_vec3::<f32>().unwrap();
    let b = l2.narrow(1, 0, cut).unwrap().to_vec3::<f32>().unwrap();
    for i in 0..cut {
        for j in 0..50 {
            assert!((a[0][i][j] - b[0][i][j]).abs() < 1e-5, "causality leak at {i}");
        }
    }
}

#[test]
fn gqa_shapes_and_fewer_params() {
    let mha = GPT::new(base(""), Device::Cpu, DType::F32, 5).unwrap();
    let gqa_cfg = base(r#", "attn_type": "gqa", "n_kv_heads": 1"#);
    let gqa = GPT::new(gqa_cfg, Device::Cpu, DType::F32, 5).unwrap();
    assert!(gqa.param_count() < mha.param_count(), "GQA KV proj must be smaller");
    let (logits, loss, _) = gqa.forward(&ids(12, 1), Some(&ids(12, 2)), true).unwrap();
    assert_eq!(logits.dims(), &[1, 12, 50]);
    assert!(loss.unwrap().to_scalar::<f32>().unwrap().is_finite());
    assert_causal(&gqa, 12);
}

#[test]
fn mla_latent_and_expand() {
    let cfg = base(r#", "attn_type": "mla", "kv_latent_dim": 8, "q_latent_dim": 32"#);
    let model = GPT::new(cfg, Device::Cpu, DType::F32, 6).unwrap();
    let x = Tensor::randn(0f32, 1f32, (1usize, 12, 64), &Device::Cpu).unwrap();
    if let BlockAttn::Soft(a) = &model.blocks[0].attn {
        let (_q_lat, kv_lat) = a.kv_latents(&x).unwrap();
        assert_eq!(kv_lat.dims(), &[1, 12, 8], "cacheable state is the latent");
        let (k, v) = a.expand_kv(&kv_lat).unwrap();
        assert_eq!(k.dims(), &[1, 4, 12, 16]);
        assert_eq!(v.dims(), &[1, 4, 12, 16]);
    } else {
        panic!("expected soft attention");
    }
    let (logits, loss, _) = model.forward(&ids(12, 3), Some(&ids(12, 4)), true).unwrap();
    assert_eq!(logits.dims(), &[1, 12, 50]);
    assert!(loss.unwrap().to_scalar::<f32>().unwrap().is_finite());
    assert_causal(&model, 12);
}

#[test]
fn moe_bias_rotation_and_shared_expert() {
    let cfg = base(r#", "mlp_type": "swiglu", "moe_experts": 4, "moe_topk": 1, "moe_shared_experts": 1"#);
    let model = GPT::new(cfg, Device::Cpu, DType::F32, 8).unwrap();
    let bias_before = moe_bias(&model);
    let (logits, _, _) = model.forward(&ids(16, 5), None, true).unwrap();
    assert_eq!(logits.dims(), &[1, 16, 50]);
    let bias_after = moe_bias(&model);
    assert_ne!(bias_before, bias_after, "training forward must rotate expert bias");
    // under-used expert gets positive nudge sign pattern: sum of nudges ~ 0 (+-gamma quantization)
    let counts = moe_counts(&model);
    assert_eq!(counts.iter().sum::<i64>(), 16);
    // eval forward must not rotate
    let b_eval_before = moe_bias(&model);
    let _ = model.forward(&ids(16, 5), None, false).unwrap();
    assert_eq!(b_eval_before, moe_bias(&model), "eval must not rotate bias");
}

fn moe_bias(model: &GPT) -> Vec<f32> {
    if let FeedForward::Moe(m) = &model.blocks[0].mlp {
        m.expert_bias_var.as_tensor().to_vec1::<f32>().unwrap()
    } else {
        panic!("expected MoE");
    }
}
fn moe_counts(model: &GPT) -> Vec<i64> {
    if let FeedForward::Moe(m) = &model.blocks[0].mlp {
        m.last_expert_counts.lock().unwrap().clone().unwrap()
    } else {
        panic!("expected MoE");
    }
}

#[test]
fn mtp_loss_decomposition_and_causality() {
    let cfg = base(r#", "mtp_depth": 2"#);
    let model = GPT::new(cfg, Device::Cpu, DType::F32, 9).unwrap();
    let idx = ids(16, 10);
    let tgt = ids(16, 11);
    let (logits, loss, aux) = model.forward(&idx, Some(&tgt), true).unwrap();
    assert_eq!(logits.dims(), &[1, 16, 50]);
    assert_eq!(aux.len(), 2);
    assert_eq!(aux[0].dims(), &[1, 16, 50]);
    // main CE from returned logits
    let flat = logits.reshape((16, 50)).unwrap();
    let logp = candle_nn::ops::log_softmax(&flat, 1).unwrap();
    let tflat = tgt.flatten_all().unwrap();
    let main_ce = (logp.gather(&tflat.unsqueeze(1).unwrap(), 1).unwrap().squeeze(1).unwrap().mean(0).unwrap() * -1.0).unwrap();
    let main_v = main_ce.to_scalar::<f32>().unwrap();
    let loss_v = loss.unwrap().to_scalar::<f32>().unwrap();
    assert!(loss_v > main_v, "MTP total loss {loss_v} must exceed main CE {main_v}");
    // no targets -> no loss, no aux
    let (_, loss2, aux2) = model.forward(&idx, None, true).unwrap();
    assert!(loss2.is_none() && aux2.is_empty());
    assert_causal(&model, 16);
}

#[test]
fn ssa_dense_equivalence_when_window_covers_all() {
    let mha = GPT::new(base(""), Device::Cpu, DType::F32, 13).unwrap();
    let ssa_cfg = base(r#", "attn_type": "ssa", "ssa_local_window": 1000, "ssa_sinks": 0, "ssa_topk_blocks": 1"#);
    let ssa = GPT::new(ssa_cfg, Device::Cpu, DType::F32, 13).unwrap();
    let idx = ids(14, 12);
    let (l1, _, _) = mha.forward(&idx, None, false).unwrap();
    let (l2, _, _) = ssa.forward(&idx, None, false).unwrap();
    let a = l1.flatten_all().unwrap().to_vec1::<f32>().unwrap();
    let b = l2.flatten_all().unwrap().to_vec1::<f32>().unwrap();
    let maxdiff = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
    assert!(maxdiff < 1e-5, "SSA full-window must equal dense MHA, maxdiff={maxdiff}");
    assert_causal(&ssa, 14);
}

#[test]
fn hybrid_pattern_and_kda_causality() {
    let mut cfg = base(r#", "attn_type": "hybrid""#);
    cfg.n_layer = 5;
    cfg.validate().unwrap();
    let model = GPT::new(cfg, Device::Cpu, DType::F32, 14).unwrap();
    let is_kda = |i: usize| matches!(model.blocks[i].attn, BlockAttn::Kda(_));
    assert!(is_kda(0) && is_kda(1) && is_kda(2));
    assert!(!is_kda(3) && !is_kda(4), "every 4th + final layer are global MLA");
    let (logits, loss, _) = model.forward(&ids(10, 13), Some(&ids(10, 14)), true).unwrap();
    assert_eq!(logits.dims(), &[1, 10, 50]);
    assert!(loss.unwrap().to_scalar::<f32>().unwrap().is_finite());
    assert_causal(&model, 10);
}

#[test]
fn hybrid_dsa_pattern_and_aux() {
    let mut cfg = base(r#", "attn_type": "hybrid_dsa""#);
    cfg.n_layer = 4;
    cfg.validate().unwrap();
    let model = GPT::new(cfg, Device::Cpu, DType::F32, 15).unwrap();
    assert!(matches!(model.blocks[0].attn, BlockAttn::Kda(_)));
    assert!(matches!(model.blocks[3].attn, BlockAttn::Soft(_)));
    let (logits, loss, _) = model.forward(&ids(10, 15), Some(&ids(10, 16)), true).unwrap();
    assert_eq!(logits.dims(), &[1, 10, 50]);
    assert!(loss.unwrap().to_scalar::<f32>().unwrap().is_finite());
    assert!(model.blocks[3].last_aux_loss().is_some(), "DSA aux in train forward");
    let _ = model.forward(&ids(10, 15), None, false).unwrap();
    assert!(model.blocks[3].last_aux_loss().is_none(), "no DSA aux in eval");
}

#[test]
fn dsa_forward_backward_generate() {
    let cfg = base(r#", "attn_type": "dsa", "pos_type": "rope", "norm_type": "rms", "mlp_type": "swiglu""#);
    let model = GPT::new(cfg, Device::Cpu, DType::F32, 16).unwrap();
    let idx = ids(12, 17);
    let (logits, loss, _) = model.forward(&idx, Some(&ids(12, 18)), true).unwrap();
    assert_eq!(logits.dims(), &[1, 12, 50]);
    let loss = loss.unwrap();
    assert!(loss.to_scalar::<f32>().unwrap().is_finite());
    assert!(model.blocks[0].last_aux_loss().is_some());
    let grads = loss.backward().unwrap();
    assert!(!grads.get_ids().next().is_none());
    let mut rng = StdRng::seed_from_u64(3);
    let out = model.generate(&idx, 4, 0.8, Some(10), None, &mut rng).unwrap();
    assert_eq!(out.dims(), &[1, 16]);
    assert_causal(&model, 12);
}

#[test]
fn attnres_causality_and_mtp_conflict() {
    let mut bad = GPTConfig::from_json_str(
        r#"{"vocab_size": 50, "block_size": 32, "n_layer": 3, "n_embd": 64, "n_head": 4, "attn_residuals": true, "mtp_depth": 1}"#,
    )
    .unwrap();
    assert!(bad.validate().is_err());
    let cfg = base(r#", "attn_residuals": true"#);
    let model = GPT::new(cfg, Device::Cpu, DType::F32, 17).unwrap();
    let (logits, loss, _) = model.forward(&ids(10, 19), Some(&ids(10, 20)), true).unwrap();
    assert_eq!(logits.dims(), &[1, 10, 50]);
    assert!(loss.unwrap().to_scalar::<f32>().unwrap().is_finite());
    assert_causal(&model, 10);
}

#[test]
fn latent_moe_and_quantile() {
    let cfg = base(r#", "mlp_type": "swiglu", "moe_experts": 4, "moe_topk": 2, "moe_latent_dim": 16, "moe_balance_mode": "quantile""#);
    let model = GPT::new(cfg, Device::Cpu, DType::F32, 18).unwrap();
    let tensors = model.ctx.tensors_map();
    assert!(tensors.contains_key("blocks.0.mlp.down_proj.weight"));
    assert!(tensors.contains_key("blocks.0.mlp.router.weight"));
    let before = moe_bias(&model);
    let (logits, _, _) = model.forward(&ids(16, 21), None, true).unwrap();
    assert_eq!(logits.dims(), &[1, 16, 50]);
    let after = moe_bias(&model);
    assert_ne!(before, after, "quantile mode stores thresholds as bias in training");
}

#[test]
fn situ_bounded_and_finite() {
    use oxlm_model::mlp::Mlp;
    use oxlm_model::param::Ctx;
    let cfg = base(r#", "mlp_type": "situ""#);
    let mut ctx = Ctx::new(Device::Cpu, DType::F32, 19);
    let mlp = Mlp::new_dense(&mut ctx, &cfg, "t").unwrap();
    let big = Tensor::ones((1usize, 3, 64), DType::F32, &Device::Cpu).unwrap();
    let big = (big * 1000.0).unwrap();
    let y = mlp.forward(&big, false, 0.0).unwrap();
    let v = y.flatten_all().unwrap().to_vec1::<f32>().unwrap();
    assert!(v.iter().all(|x| x.is_finite()));
    let maxabs = v.iter().map(|x| x.abs()).fold(0f32, f32::max);
    assert!(maxabs < 500.0, "SiTU softcap should bound output, got {maxabs}");
}

#[test]
fn qk_norm_params_and_forward() {
    let cfg = base(r#", "qk_norm": true, "pos_type": "rope""#);
    let model = GPT::new(cfg, Device::Cpu, DType::F32, 20).unwrap();
    let tensors = model.ctx.tensors_map();
    assert!(tensors.contains_key("blocks.0.attn.q_norm.weight"));
    assert!(tensors.contains_key("blocks.0.attn.k_norm.weight"));
    let (logits, _, _) = model.forward(&ids(10, 22), None, false).unwrap();
    assert_eq!(logits.dims(), &[1, 10, 50]);
    assert_causal(&model, 10);
}

#[test]
fn ngram_indices_and_causality() {
    let cfg = base(r#", "ngram_vocab_size": 1024"#);
    let model = GPT::new(cfg, Device::Cpu, DType::F32, 21).unwrap();
    let tensors = model.ctx.tensors_map();
    assert!(tensors.contains_key("ngram_embedding.embedding.weight"));
    let (logits, loss, _) = model.forward(&ids(12, 23), Some(&ids(12, 24)), true).unwrap();
    assert_eq!(logits.dims(), &[1, 12, 50]);
    assert!(loss.unwrap().to_scalar::<f32>().unwrap().is_finite());
    assert_causal(&model, 12);
    // deterministic indices in range
    if let Some(ng) = &model.ngram_for_test() {
        let (b1, t1) = ng.indices_cpu(&[1, 2, 3, 4, 5, 6], 3);
        let (b2, t2) = ng.indices_cpu(&[1, 2, 3, 4, 5, 6], 3);
        assert_eq!(b1, b2);
        assert_eq!(t1, t2);
        assert!(b1.iter().all(|&i| i < 512));
        assert!(t1.iter().all(|&i| i >= 512 && i < 1024));
    }
}

#[test]
fn combined_k3lite_forward() {
    let text = std::fs::read_to_string(
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../configs/k3lite.json"),
    )
    .unwrap();
    let mut v: serde_json::Value = serde_json::from_str(&text).unwrap();
    v.as_object_mut().unwrap().insert("vocab_size".into(), serde_json::json!(200));
    v.as_object_mut().unwrap().insert("n_layer".into(), serde_json::json!(4));
    v.as_object_mut().unwrap().insert("block_size".into(), serde_json::json!(64));
    v.as_object_mut().unwrap().insert("n_embd".into(), serde_json::json!(64));
    v.as_object_mut().unwrap().insert("dropout".into(), serde_json::json!(0.0));
    let mut cfg: GPTConfig = serde_json::from_value(v).unwrap();
    cfg.validate().unwrap();
    let model = GPT::new(cfg, Device::Cpu, DType::F32, 22).unwrap();
    let idx = Tensor::from_vec((0..16).map(|i| i % 200).collect::<Vec<u32>>(), (1, 16), &Device::Cpu).unwrap();
    let (logits, loss, _) = model.forward(&idx, Some(&idx), true).unwrap();
    assert_eq!(logits.dims(), &[1, 16, 200]);
    assert!(loss.unwrap().to_scalar::<f32>().unwrap().is_finite());
}
