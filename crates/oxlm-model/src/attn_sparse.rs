//! SSA-style sparse attention masks, DSA lightning-indexer attention, and
//! KDA (Kimi Delta Attention) — ports of the corresponding sections of
//! `oxlm/model.py`. Mask *selection* is non-differentiable in Python too
//! (topk indices); gradients flow through the selected K/V (and, for DSA,
//! through the indexer scores in the KL aux loss).

use crate::config::GPTConfig;
use crate::param::{Ctx, LinearVar};
use candle_core::{Device, Result, Tensor};

pub fn causal_mask_cpu(t: usize) -> Vec<f32> {
    let mut v = vec![0f32; t * t];
    for i in 0..t {
        for j in 0..t {
            if j > i {
                v[i * t + j] = f32::NEG_INFINITY;
            }
        }
    }
    v
}

/// SSA allowed-mask (additive, 0 / -inf) as a flat vec, layout (B,H,T,T).
/// Pure CPU port of `CausalSelfAttention._ssa_allowed_mask`.
pub fn ssa_additive_mask(
    q: &[f32],
    k: &[f32],
    b: usize,
    h: usize,
    t: usize,
    d: usize,
    block_size: usize,
    topk_blocks: usize,
    local_window: usize,
    sinks: usize,
) -> Vec<f32> {
    let bs = block_size;
    let n_blocks = (t + bs - 1) / bs;
    let idx4 = |bb: usize, hh: usize, tt: usize, dd: usize| ((bb * h + hh) * t + tt) * d + dd;
    // Block key summaries (mean of real keys per block).
    let mut summaries = vec![0f32; b * h * n_blocks * d];
    for bb in 0..b {
        for hh in 0..h {
            for blk in 0..n_blocks {
                let start = blk * bs;
                let end = (start + bs).min(t);
                let count = (end - start).max(1) as f32;
                for dd in 0..d {
                    let mut s = 0f32;
                    for tt in start..end {
                        s += k[idx4(bb, hh, tt, dd)];
                    }
                    summaries[((bb * h + hh) * n_blocks + blk) * d + dd] = s / count;
                }
            }
        }
    }
    let scale = 1.0f32 / (d as f32).sqrt();
    let mut out = vec![f32::NEG_INFINITY; b * h * t * t];
    let kk = topk_blocks.min(n_blocks);
    for bb in 0..b {
        for hh in 0..h {
            for qi in 0..t {
                // Block scores for this query.
                let mut bscores: Vec<(usize, f32)> = Vec::with_capacity(n_blocks);
                for blk in 0..n_blocks {
                    let block_end = (blk + 1) * bs - 1;
                    if block_end > qi {
                        bscores.push((blk, f32::NEG_INFINITY));
                        continue;
                    }
                    let mut s = 0f32;
                    for dd in 0..d {
                        s += q[idx4(bb, hh, qi, dd)]
                            * summaries[((bb * h + hh) * n_blocks + blk) * d + dd];
                    }
                    bscores.push((blk, s * scale));
                }
                // top-k finite blocks (Python: topk then finite check).
                let mut ranked: Vec<(usize, f32)> = bscores.clone();
                ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                let selected: std::collections::HashSet<usize> = ranked
                    .iter()
                    .take(kk)
                    .filter(|&&(_, v)| v > f32::NEG_INFINITY)
                    .map(|&(blk, _)| blk)
                    .collect();
                for kj in 0..t {
                    let causal = kj <= qi;
                    if !causal {
                        continue;
                    }
                    let local = qi - kj < local_window;
                    let sink = kj < sinks;
                    let in_block = selected.contains(&(kj / bs));
                    if local || sink || in_block {
                        out[((bb * h + hh) * t + qi) * t + kj] = 0.0;
                    }
                }
            }
        }
    }
    out
}

/// DSA indexer scores (tensor path, autograd preserved) + CPU selection.
/// Returns (masked_scores (B,T,T), additive_mask (B,1,T,T)).
pub fn dsa_scores_and_mask(
    x: &Tensor,
    q: &Tensor,
    k: &Tensor,
    index_q: &LinearVar,
    index_k: &LinearVar,
    cfg: &GPTConfig,
    training: bool,
) -> Result<(Tensor, Tensor, Option<Tensor>)> {
    let (b, t, _c) = x.dims3()?;
    let ih = cfg.dsa_index_heads;
    let idim = cfg.dsa_index_dim;
    let iq = index_q.forward(x)?.reshape((b, t, ih, idim))?.transpose(1, 2)?; // (B,IH,T,ID)
    let ik = index_k.forward(x)?; // (B,T,ID)
    let ik_exp = ik.unsqueeze(1)?.broadcast_as((b, ih, t, idim))?.contiguous()?;
    // scores_h[b,h,i,j] = iq[b,h,i,:] . ik[b,j,:]
    let iq_c = iq.contiguous()?;
    let scores_h = iq_c.matmul(&ik_exp.transpose(2, 3)?)?;
    let scores = (scores_h.sum(1)? * (1.0 / ((ih as f64) * (idim as f64).sqrt())))?;
    let causal = causal_mask_cpu(t);
    let causal_t = Tensor::from_vec(causal.clone(), (t, t), x.device())?;
    let masked = scores.broadcast_add(&causal_t)?;
    // CPU selection (non-differentiable, like Python topk indices).
    let masked_cpu = masked.to_vec3::<f32>()?;
    let kk = cfg.dsa_topk_tokens.min(t);
    let mut allowed = vec![f32::NEG_INFINITY; b * t * t];
    for bb in 0..b {
        for qi in 0..t {
            let mut ranked: Vec<(usize, f32)> = (0..t).map(|j| (j, masked_cpu[bb][qi][j])).collect();
            ranked.sort_by(|a, b2| b2.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            let mut selected = std::collections::HashSet::new();
            for &(j, v) in ranked.iter().take(kk) {
                if v > f32::NEG_INFINITY {
                    selected.insert(j);
                }
            }
            for kj in 0..t {
                if kj > qi {
                    continue;
                }
                let local = qi - kj < cfg.ssa_local_window;
                let sink = kj < cfg.ssa_sinks;
                if selected.contains(&kj) || local || sink {
                    allowed[(bb * t + qi) * t + kj] = 0.0;
                }
            }
        }
    }
    let mask_t = Tensor::from_vec(allowed, (b, 1, t, t), x.device())?;
    // KL aux loss (training only, like Python).
    let aux = if training {
        let d = q.dim(3)? as f64;
        let main_scores = (q.matmul(&k.transpose(2, 3)?)? * (1.0 / d.sqrt()))?
            .broadcast_add(&causal_t)?;
        // main_probs detached, averaged over heads.
        let main_probs = candle_nn::ops::softmax(&main_scores.to_dtype(candle_core::DType::F32)?, 3)?
            .detach();
        let main_probs = {
            let (_bb, hh, _tt, _ss) = main_probs.dims4()?;
            let sum = main_probs.sum(1)?;
            (sum / hh as f64)?
        };
        let idx_probs = candle_nn::ops::softmax(&masked.to_dtype(candle_core::DType::F32)?, 2)?;
        let log_main = main_probs.clamp(1e-9, 1e30)?.log()?;
        let log_idx = idx_probs.clamp(1e-9, 1e30)?.log()?;
        let kl = ((main_probs * (log_main - log_idx)?)?).sum_all()?;
        let n = (b * t) as f64;
        Some((kl / n)?)
    } else {
        None
    };
    Ok((masked, mask_t, aux))
}

/// Kimi Delta Attention (lite): sequential delta-rule reference impl.
pub struct KdaAttention {
    pub cfg: GPTConfig,
    pub q_proj: LinearVar,
    pub k_proj: LinearVar,
    pub v_proj: LinearVar,
    pub alpha_proj: LinearVar,
    pub beta_proj: LinearVar,
    pub gate_proj: LinearVar,
    pub proj: LinearVar,
    pub n_head: usize,
    pub head_dim: usize,
}

impl KdaAttention {
    pub fn new(ctx: &mut Ctx, cfg: &GPTConfig, prefix: &str) -> Result<Self> {
        let c = cfg.n_embd;
        let h = cfg.n_head;
        let d = cfg.head_dim();
        let q_proj = LinearVar::new(ctx, &format!("{prefix}.q_proj"), c, h * d, false)?;
        let k_proj = LinearVar::new(ctx, &format!("{prefix}.k_proj"), c, h * d, false)?;
        let v_proj = LinearVar::new(ctx, &format!("{prefix}.v_proj"), c, h * d, false)?;
        let alpha_proj = LinearVar::new(ctx, &format!("{prefix}.alpha_proj"), c, h, true)?;
        let beta_proj = LinearVar::new(ctx, &format!("{prefix}.beta_proj"), c, h, true)?;
        let gate_proj = LinearVar::new(ctx, &format!("{prefix}.gate_proj"), c, h * d, false)?;
        let proj = LinearVar::new(ctx, &format!("{prefix}.proj"), c, c, false)?;
        // KDA decay starts near 1 (Python fills alpha bias with 3.0).
        if let Some(bias_var) = ctx.existing_var(&format!("{prefix}.alpha_proj.bias")) {
            let ones = Tensor::ones((h,), candle_core::DType::F32, &ctx.device)?;
            bias_var.set(&(ones * 3.0)?)?;
        }
        Ok(Self { cfg: cfg.clone(), q_proj, k_proj, v_proj, alpha_proj, beta_proj, gate_proj, proj, n_head: h, head_dim: d })
    }

    pub fn forward(&self, x: &Tensor, training: bool) -> Result<Tensor> {
        use crate::param::dropout as drop_fn;
        let (b, t, c) = x.dims3()?;
        let (h, d) = (self.n_head, self.head_dim);
        let norm = |y: Tensor| -> Result<Tensor> {
            let n = y.sqr()?.sum_keepdim(candle_core::D::Minus1)?.sqrt()?;
            y.broadcast_div(&n)
        };
        let q = norm(self.q_proj.forward(x)?.reshape((b, t, h, d))?)?;
        let q = (q * (1.0 / (d as f64).sqrt()))?;
        let k = norm(self.k_proj.forward(x)?.reshape((b, t, h, d))?)?;
        let v = self.v_proj.forward(x)?.reshape((b, t, h, d))?;
        let alpha = candle_nn::ops::sigmoid(&self.alpha_proj.forward(x)?)?; // (B,T,H)
        let beta = candle_nn::ops::sigmoid(&self.beta_proj.forward(x)?)?;
        let gate = candle_nn::ops::sigmoid(&self.gate_proj.forward(x)?.reshape((b, t, h, d))?)?;
        let qt = q.transpose(1, 2)?; // (B,H,T,D)
        let kt = k.transpose(1, 2)?;
        let vt = v.transpose(1, 2)?;
        let gt = gate.transpose(1, 2)?;
        let mut state = Tensor::zeros((b, h, d, d), x.dtype(), x.device())?;
        let mut outs: Vec<Tensor> = Vec::with_capacity(t);
        for ti in 0..t {
            let a = alpha.narrow(1, ti, 1)?.squeeze(1)?.reshape((b, h, 1, 1))?;
            state = state.broadcast_mul(&a)?;
            let k_t = kt.narrow(2, ti, 1)?.squeeze(2)?; // (B,H,D)
            let v_t = vt.narrow(2, ti, 1)?.squeeze(2)?;
            let q_t = qt.narrow(2, ti, 1)?.squeeze(2)?;
            let kt_state = (k_t.unsqueeze(2)?.contiguous()?.matmul(&state)?).squeeze(2)?; // (B,H,D) = k^T S
            let err = v_t.broadcast_sub(&kt_state)?;
            let beta_t = beta.narrow(1, ti, 1)?.squeeze(1)?.reshape((b, h, 1, 1))?;
            let write = k_t.unsqueeze(3)?.broadcast_mul(&err.unsqueeze(2)?)?;
            state = (state + (write.broadcast_mul(&beta_t)?))?;
            let o_t = (q_t.unsqueeze(2)?.contiguous()?.matmul(&state)?).squeeze(2)?;
            let g_t = gt.narrow(2, ti, 1)?.squeeze(2)?;
            outs.push((o_t * g_t)?);
        }
        let refs: Vec<&Tensor> = outs.iter().collect();
        let y = Tensor::stack(&refs, 2)?; // (B,H,T,D)
        let y = y.transpose(1, 2)?.reshape((b, t, c))?;
        let y = self.proj.forward(&y)?;
        drop_fn(&y, self.cfg.dropout, training)
    }
}

pub fn mask_tensor_from_additive(v: Vec<f32>, shape: (usize, usize, usize, usize), device: &Device) -> Result<Tensor> {
    Tensor::from_vec(v, shape, device)
}
