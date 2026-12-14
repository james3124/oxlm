//! Attention: standard MHA/GQA, MLA (latent KV), plus RoPE and QK-norm.
//! SDPA is manual (materialized scores + additive causal mask) — exact
//! same math as `F.scaled_dot_product_attention(is_causal=True)` at toy
//! scale. SSA/DSA/KDA live in `attn_sparse.rs` (same module family).

use crate::config::GPTConfig;
use crate::param::{dropout, Ctx, LinearVar};
use candle_core::{Device, Result, Tensor, DType};

pub fn causal_additive_mask(t: usize, device: &Device, dtype: DType) -> Result<Tensor> {
    let mut v = Vec::with_capacity(t * t);
    for i in 0..t {
        for j in 0..t {
            v.push(if j <= i { 0f32 } else { f32::NEG_INFINITY });
        }
    }
    Tensor::from_vec(v, (t, t), device)?.to_dtype(dtype)
}

pub fn sdpa(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask: Option<&Tensor>,
    training: bool,
    dropout_p: f64,
) -> Result<Tensor> {
    let q = q.contiguous()?;
    let k = k.contiguous()?;
    let v = v.contiguous()?;
    let d = q.dim(3)? as f64;
    let scores = q.matmul(&k.transpose(2, 3)?)?;
    let scores = (scores * (1.0 / d.sqrt()))?;
    let scores = match mask {
        Some(m) => scores.broadcast_add(m)?,
        None => {
            let t = q.dim(2)?;
            let m = causal_additive_mask(t, q.device(), q.dtype())?;
            scores.broadcast_add(&m)?
        }
    };
    let probs = candle_nn::ops::softmax(&scores, 3)?;
    let probs = dropout(&probs, dropout_p, training)?;
    probs.matmul(&v)
}

#[derive(Clone)]
pub struct Rope {
    pub cos: Tensor, // (block, D/2)
    pub sin: Tensor,
    even_idx: Tensor,
    odd_idx: Tensor,
    pub head_dim: usize,
}

impl Rope {
    pub fn new(cfg: &GPTConfig, device: &Device) -> Result<Self> {
        let hd = cfg.head_dim();
        let half = hd / 2;
        let mut inv_freq = Vec::with_capacity(half);
        for i in 0..half {
            inv_freq.push(1.0f32 / cfg.rope_theta.powf((2 * i) as f64 / hd as f64) as f32);
        }
        let mut cos_v = Vec::with_capacity(cfg.block_size * half);
        let mut sin_v = Vec::with_capacity(cfg.block_size * half);
        for t in 0..cfg.block_size {
            for &f in &inv_freq {
                let a = t as f32 * f;
                cos_v.push(a.cos());
                sin_v.push(a.sin());
            }
        }
        let cos = Tensor::from_vec(cos_v, (cfg.block_size, half), device)?;
        let sin = Tensor::from_vec(sin_v, (cfg.block_size, half), device)?;
        let even_idx = Tensor::from_vec(
            (0..hd).step_by(2).map(|i| i as u32).collect::<Vec<_>>(),
            (half,),
            device,
        )?;
        let odd_idx = Tensor::from_vec(
            (1..hd).step_by(2).map(|i| i as u32).collect::<Vec<_>>(),
            (half,),
            device,
        )?;
        Ok(Self { cos, sin, even_idx, odd_idx, head_dim: hd })
    }

    pub fn apply(&self, x: &Tensor) -> Result<Tensor> {
        // x: (B,H,T,D) — index_select needs contiguous input.
        let x = &x.contiguous()?;
        let t = x.dim(2)?;
        let (b, h, _t, d) = x.dims4()?;
        let half = d / 2;
        let cos = self.cos.narrow(0, 0, t)?.reshape((1, 1, t, half))?;
        let sin = self.sin.narrow(0, 0, t)?.reshape((1, 1, t, half))?;
        let x1 = x.index_select(&self.even_idx, 3)?;
        let x2 = x.index_select(&self.odd_idx, 3)?;
        let y1 = x1.broadcast_mul(&cos)?.broadcast_sub(&x2.broadcast_mul(&sin)?)?;
        let y2 = x2.broadcast_mul(&cos)?.broadcast_add(&x1.broadcast_mul(&sin)?)?;
        let stacked = Tensor::stack(&[&y1, &y2], 4)?; // (B,H,T,half,2)
        stacked.reshape((b, h, t, d))
    }
}

/// RMSNorm weights for QK-norm (head_dim), created when cfg.qk_norm.
#[derive(Clone)]
pub struct QkNorm {
    pub q_weight: Option<Tensor>,
    pub k_weight: Option<Tensor>,
}

fn rms_norm_head(x: &Tensor, weight: &Tensor) -> Result<Tensor> {
    let ms = x.sqr()?.mean_keepdim(candle_core::D::Minus1)?;
    let inv = (ms + 1e-6)?.powf(-0.5)?;
    Ok(x.broadcast_mul(&inv)?.broadcast_mul(weight)?)
}

pub enum AttnKind {
    Standard {
        q_proj: LinearVar,
        kv_proj: LinearVar,
        proj: LinearVar,
    },
    Mla {
        q_down: LinearVar,
        q_up: LinearVar,
        kv_down: LinearVar,
        k_up: LinearVar,
        v_up: LinearVar,
        proj: LinearVar,
    },
}

pub struct Attention {
    pub cfg: GPTConfig,
    pub attn_type_eff: String,
    pub dsa_index: Option<(LinearVar, LinearVar)>,
    pub kind: AttnKind,
    pub n_head: usize,
    pub head_dim: usize,
    pub n_kv: usize,
    pub rope: Option<Rope>,
    pub qk_norm: QkNorm,
    /// DSA indexer KL aux loss from the most recent training forward.
    pub last_aux_loss: std::sync::Mutex<Option<Tensor>>,
    // SSA params (used by attn_sparse path; kept on the struct like Python).
    pub ssa_block_size: usize,
    pub ssa_topk_blocks: usize,
    pub ssa_local_window: usize,
    pub ssa_sinks: usize,
}

impl Attention {
    pub fn qk_norm_apply(&self, q: &Tensor, k: &Tensor) -> Result<(Tensor, Tensor)> {
        match (&self.qk_norm.q_weight, &self.qk_norm.k_weight) {
            (Some(qw), Some(kw)) => Ok((rms_norm_head(q, qw)?, rms_norm_head(k, kw)?)),
            _ => Ok((q.clone(), k.clone())),
        }
    }

    pub fn new(ctx: &mut Ctx, cfg: &GPTConfig, prefix: &str) -> Result<Self> {
        let n_head = cfg.n_head;
        let head_dim = cfg.head_dim();
        let c = cfg.n_embd;
        let eff = cfg.effective_attn_type().to_string();
        let kind = if eff == "mla" {
            let q_lat = cfg.q_latent_dim.unwrap_or(c);
            let kv_lat = cfg.kv_latent_dim.unwrap_or(head_dim);
            AttnKind::Mla {
                q_down: LinearVar::new(ctx, &format!("{prefix}.q_down"), c, q_lat, false)?,
                q_up: LinearVar::new(ctx, &format!("{prefix}.q_up"), q_lat, n_head * head_dim, false)?,
                kv_down: LinearVar::new(ctx, &format!("{prefix}.kv_down"), c, kv_lat, false)?,
                k_up: LinearVar::new(ctx, &format!("{prefix}.k_up"), kv_lat, n_head * head_dim, false)?,
                v_up: LinearVar::new(ctx, &format!("{prefix}.v_up"), kv_lat, n_head * head_dim, false)?,
                proj: LinearVar::new(ctx, &format!("{prefix}.proj"), c, c, false)?,
            }
        } else {
            let n_kv = cfg.n_kv_effective();
            AttnKind::Standard {
                q_proj: LinearVar::new(ctx, &format!("{prefix}.q_proj"), c, n_head * head_dim, false)?,
                kv_proj: LinearVar::new(ctx, &format!("{prefix}.kv_proj"), c, 2 * n_kv * head_dim, false)?,
                proj: LinearVar::new(ctx, &format!("{prefix}.proj"), c, c, false)?,
            }
        };
        let rope = if cfg.pos_type == "rope" {
            Some(Rope::new(cfg, &ctx.device)?)
        } else {
            None
        };
        let dsa_index = if eff == "dsa" {
            Some((
                LinearVar::new(ctx, &format!("{prefix}.index_q_proj"), c, cfg.dsa_index_heads * cfg.dsa_index_dim, false)?,
                LinearVar::new(ctx, &format!("{prefix}.index_k_proj"), c, cfg.dsa_index_dim, false)?,
            ))
        } else {
            None
        };
        let qk_norm = if cfg.qk_norm {
            QkNorm {
                q_weight: Some(ctx.var_ones(&format!("{prefix}.q_norm.weight"), &[head_dim])?),
                k_weight: Some(ctx.var_ones(&format!("{prefix}.k_norm.weight"), &[head_dim])?),
            }
        } else {
            QkNorm { q_weight: None, k_weight: None }
        };
        Ok(Self {
            cfg: cfg.clone(),
            attn_type_eff: eff,
            dsa_index,
            kind,
            n_head,
            head_dim,
            n_kv: cfg.n_kv_effective(),
            rope,
            qk_norm,
            last_aux_loss: std::sync::Mutex::new(None),
            ssa_block_size: cfg.ssa_block_size,
            ssa_topk_blocks: cfg.ssa_topk_blocks,
            ssa_local_window: cfg.ssa_local_window,
            ssa_sinks: cfg.ssa_sinks,
        })
    }

    fn proj_linear(&self) -> &LinearVar {
        match &self.kind {
            AttnKind::Standard { proj, .. } => proj,
            AttnKind::Mla { proj, .. } => proj,
        }
    }

    /// MLA helpers (Python `kv_latents` / `expand_kv`).
    pub fn kv_latents(&self, x: &Tensor) -> Result<(Tensor, Tensor)> {
        match &self.kind {
            AttnKind::Mla { q_down, kv_down, .. } => {
                Ok((q_down.forward(x)?, kv_down.forward(x)?))
            }
            _ => Err(candle_core::Error::Msg("kv_latents only for MLA".into()).into()),
        }
    }

    pub fn expand_kv(&self, kv_latent: &Tensor) -> Result<(Tensor, Tensor)> {
        match &self.kind {
            AttnKind::Mla { k_up, v_up, .. } => {
                let (b, t, _) = kv_latent.dims3()?;
                let k = k_up.forward(kv_latent)?.reshape((b, t, self.n_head, self.head_dim))?.transpose(1, 2)?;
                let v = v_up.forward(kv_latent)?.reshape((b, t, self.n_head, self.head_dim))?.transpose(1, 2)?;
                Ok((k, v))
            }
            _ => Err(candle_core::Error::Msg("expand_kv only for MLA".into()).into()),
        }
    }

    pub fn forward(&self, x: &Tensor, training: bool) -> Result<(Tensor, Option<Tensor>)> {
        let (b, t, _c) = x.dims3()?;
        *self.last_aux_loss.lock().unwrap() = None;
        let (q, k, v) = match &self.kind {
            AttnKind::Mla { q_down, q_up, kv_down, .. } => {
                let _ = (q_down, kv_down);
                let q = q_up
                    .forward(&q_down.forward(x)?)?
                    .reshape((b, t, self.n_head, self.head_dim))?
                    .transpose(1, 2)?;
                let kv_lat = kv_down.forward(x)?;
                let (k, v) = self.expand_kv(&kv_lat)?;
                (q, k, v)
            }
            AttnKind::Standard { q_proj, kv_proj, .. } => {
                let q = q_proj
                    .forward(x)?
                    .reshape((b, t, self.n_head, self.head_dim))?
                    .transpose(1, 2)?;
                let kv = kv_proj.forward(x)?;
                let parts = kv.chunk(2, 2)?;
                let k_raw = parts[0].reshape((b, t, self.n_kv, self.head_dim))?.transpose(1, 2)?;
                let v_raw = parts[1].reshape((b, t, self.n_kv, self.head_dim))?.transpose(1, 2)?;
                if self.n_kv < self.n_head {
                    // GQA: repeat each KV head across its group (repeat_interleave).
                    let rep = self.n_head / self.n_kv;
                    let k = repeat_heads(&k_raw, rep)?;
                    let v = repeat_heads(&v_raw, rep)?;
                    (q, k, v)
                } else {
                    (q, k_raw, v_raw)
                }
            }
        };
        let (q, k) = self.qk_norm_apply(&q, &k)?;
        let (q, k) = match &self.rope {
            Some(rope) => (rope.apply(&q)?, rope.apply(&k)?),
            None => (q, k),
        };
        let y = if self.attn_type_eff == "ssa" {
            let qf = q.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            let kf = k.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            let mask_v = crate::attn_sparse::ssa_additive_mask(
                &qf, &kf, b, self.n_head, t, self.head_dim,
                self.ssa_block_size, self.ssa_topk_blocks, self.ssa_local_window, self.ssa_sinks,
            );
            let mask = Tensor::from_vec(mask_v, (b, self.n_head, t, t), q.device())?
                .to_dtype(q.dtype())?;
            sdpa(&q, &k, &v, Some(&mask), training, self.cfg.dropout)?
        } else if self.attn_type_eff == "dsa" {
            let (index_q, index_k) = self.dsa_index.as_ref().expect("dsa indexer created");
            let (_masked, mask, aux) = crate::attn_sparse::dsa_scores_and_mask(
                x, &q, &k, index_q, index_k, &self.cfg, training,
            )?;
            if let Some(a) = aux.clone() {
                *self.last_aux_loss.lock().unwrap() = Some(a);
            }
            sdpa(&q, &k, &v, Some(&mask), training, self.cfg.dropout)?
        } else {
            sdpa(&q, &k, &v, None, training, self.cfg.dropout)?
        };
        let y = y.transpose(1, 2)?.reshape((b, t, self.cfg.n_embd))?;
        let out = self.proj_linear().forward(&y)?;
        Ok((dropout(&out, self.cfg.dropout, training)?, None))
    }
}

fn repeat_heads(x: &Tensor, rep: usize) -> Result<Tensor> {
    // x: (B, n_kv, T, D) -> repeat_interleave along dim 1.
    let (b, nk, t, d) = x.dims4()?;
    let mut parts = Vec::new();
    for i in 0..nk {
        let h = x.narrow(1, i, 1)?;
        for _ in 0..rep {
            parts.push(h.clone());
        }
    }
    let _ = (b, t, d);
    Tensor::cat(&parts, 1)
}
