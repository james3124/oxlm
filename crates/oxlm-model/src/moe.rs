//! DeepSeekMoE-style layer, ported from `MoE` in `oxlm/model.py`:
//! sigmoid routing, top-k on (score + non-gradient expert bias),
//! aux-loss-free bias nudging (bias mode) or K3 quantile balancing,
//! shared experts always on, optional Stable LatentMoE down/up.

use crate::config::GPTConfig;
use crate::mlp::Mlp;
use crate::param::{Ctx, LinearVar};
use candle_core::{Device, Result, Tensor, Var};
use std::sync::Mutex;

pub struct MoE {
    pub cfg: GPTConfig,
    pub router: LinearVar,
    pub experts: Vec<Mlp>,
    pub shared_experts: Vec<Mlp>,
    pub down_proj: Option<LinearVar>,
    pub up_proj: Option<LinearVar>,
    pub expert_bias_var: Var,
    pub last_expert_counts: Mutex<Option<Vec<i64>>>,
    device: Device,
}

fn quantile(sorted: &[f32], q: f64) -> f32 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let pos = q * (sorted.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = (pos - lo as f64) as f32;
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

impl MoE {
    pub fn new(ctx: &mut Ctx, cfg: &GPTConfig, prefix: &str) -> Result<Self> {
        let c = cfg.n_embd;
        let latent_dim = cfg.moe_latent_dim;
        let expert_dim = latent_dim.unwrap_or(c);
        let router = LinearVar::new(ctx, &format!("{prefix}.router"), c, cfg.moe_experts, false)?;
        let mut experts = Vec::new();
        for e in 0..cfg.moe_experts {
            experts.push(Mlp::new_expert(
                ctx,
                cfg,
                &format!("{prefix}.experts.{e}"),
                expert_dim,
                expert_dim,
            )?);
        }
        let mut shared_experts = Vec::new();
        for e in 0..cfg.moe_shared_experts {
            shared_experts.push(Mlp::new_expert(
                ctx,
                cfg,
                &format!("{prefix}.shared_experts.{e}"),
                expert_dim,
                expert_dim,
            )?);
        }
        let (down_proj, up_proj) = match latent_dim {
            Some(lat) => (
                Some(LinearVar::new(ctx, &format!("{prefix}.down_proj"), c, lat, false)?),
                Some(LinearVar::new(ctx, &format!("{prefix}.up_proj"), lat, c, false)?),
            ),
            None => (None, None),
        };
        // Buffer (not a trainable param): registered in the VarMap so it
        // round-trips through safetensors like Python's register_buffer.
        let _ = ctx.var_zeros(&format!("{prefix}.expert_bias"), &[cfg.moe_experts])?;
        let expert_bias_var = ctx
            .existing_var(&format!("{prefix}.expert_bias"))
            .expect("expert_bias just created");
        Ok(Self {
            cfg: cfg.clone(),
            router,
            experts,
            shared_experts,
            down_proj,
            up_proj,
            expert_bias_var,
            last_expert_counts: Mutex::new(None),
            device: ctx.device.clone(),
        })
    }

    fn bias_vec(&self) -> Result<Vec<f32>> {
        self.expert_bias_var.as_tensor().to_vec1::<f32>().map_err(Into::into)
    }

    fn set_bias(&self, v: &[f32]) -> Result<()> {
        let t = Tensor::from_vec(v.to_vec(), (v.len(),), &self.device)?;
        self.expert_bias_var.set(&t)?;
        Ok(())
    }

    pub fn forward(&self, x: &Tensor, training: bool) -> Result<Tensor> {
        let (b, t, c) = x.dims3()?;
        let n = b * t;
        let tokens = x.reshape((n, c))?;
        let scores_t = candle_nn::ops::sigmoid(&self.router.forward(&tokens)?)?;
        let scores = scores_t.to_vec2::<f32>()?;
        let e_count = self.cfg.moe_experts;
        let topk = self.cfg.moe_topk;

        if self.cfg.moe_balance_mode == "quantile" && training {
            let q_level = 1.0 - topk as f64 / e_count as f64;
            let mut thresholds = vec![0f32; e_count];
            for e in 0..e_count {
                let mut col: Vec<f32> = scores.iter().map(|row| row[e]).collect();
                col.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                thresholds[e] = quantile(&col, q_level);
            }
            let neg: Vec<f32> = thresholds.iter().map(|v| -v).collect();
            self.set_bias(&neg)?;
        }

        let bias = self.bias_vec()?;
        // top-k selection on (scores + bias); weights from raw scores.
        let mut topi: Vec<Vec<usize>> = Vec::with_capacity(n);
        let mut weights: Vec<Vec<f32>> = Vec::with_capacity(n);
        let mut counts = vec![0i64; e_count];
        for row in &scores {
            let mut adj: Vec<(usize, f32)> = row
                .iter()
                .enumerate()
                .map(|(e, &s)| (e, s + bias[e]))
                .collect();
            adj.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal).then(a.0.cmp(&b.0)));
            adj.truncate(topk);
            for &(e, _) in &adj {
                counts[e] += 1;
            }
            let w_raw: Vec<f32> = adj.iter().map(|&(e, _)| row[e]).collect();
            let sum: f32 = w_raw.iter().sum::<f32>().max(1e-9);
            topi.push(adj.iter().map(|&(e, _)| e).collect());
            weights.push(w_raw.iter().map(|w| w / sum).collect());
        }
        *self.last_expert_counts.lock().unwrap() = Some(counts.clone());

        if training && self.cfg.moe_balance_mode == "bias" && self.cfg.moe_balance_gamma > 0.0 {
            let expected = counts.iter().sum::<i64>() as f64 / e_count as f64;
            let gamma = self.cfg.moe_balance_gamma as f32;
            let mut nb = bias.clone();
            for e in 0..e_count {
                let delta = (expected - counts[e] as f64).signum() as f32 * gamma;
                nb[e] += delta;
            }
            self.set_bias(&nb)?;
        }

        let tokens_in = match &self.down_proj {
            Some(down) => down.forward(&tokens)?,
            None => tokens.clone(),
        };
        let latent_c = tokens_in.dim(1)?;
        let mut out = Tensor::zeros((n, latent_c), tokens_in.dtype(), &self.device)?;
        for (e, expert) in self.experts.iter().enumerate() {
            let mut rows: Vec<(usize, usize)> = Vec::new(); // (token_idx, slot)
            for (ti, sel) in topi.iter().enumerate() {
                for (slot, &chosen) in sel.iter().enumerate() {
                    if chosen == e {
                        rows.push((ti, slot));
                    }
                }
            }
            if rows.is_empty() {
                continue;
            }
            let idx_t = Tensor::from_vec(
                rows.iter().map(|&(ti, _)| ti as u32).collect::<Vec<_>>(),
                (rows.len(),),
                &self.device,
            )?;
            let w_t = Tensor::from_vec(
                rows.iter().map(|&(ti, slot)| weights[ti][slot]).collect::<Vec<_>>(),
                (rows.len(), 1),
                &self.device,
            )?;
            let sel_tokens = tokens_in.index_select(&idx_t, 0)?;
            let y = expert.forward(&sel_tokens, training, self.cfg.dropout)?;
            let contrib = y.broadcast_mul(&w_t)?;
            out = out.index_add(&idx_t, &contrib, 0)?;
        }
        for shared in &self.shared_experts {
            let y = shared.forward(&tokens_in, training, self.cfg.dropout)?;
            out = (out + y)?;
        }
        let out = match &self.up_proj {
            Some(up) => up.forward(&out)?,
            None => out,
        };
        out.reshape((b, t, c))
    }
}
