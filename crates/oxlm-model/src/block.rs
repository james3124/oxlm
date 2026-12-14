//! Transformer block (pre-norm), plus Attention-Residuals context path.
//! Attention dispatch mirrors Python `_make_attn` (hybrid: 3 KDA + 1 global,
//! final layer always global); FFN dispatch mirrors `Block.__init__`.

use crate::attn::Attention;
use crate::attn_sparse::KdaAttention;
use crate::config::GPTConfig;
use crate::mlp::Mlp;
use crate::moe::MoE;
use crate::norm::Norm;
use crate::param::Ctx;
use candle_core::{Result, Tensor};

pub enum BlockAttn {
    Soft(Attention),
    Kda(KdaAttention),
}

impl BlockAttn {
    pub fn forward(&self, x: &Tensor, training: bool) -> Result<(Tensor, Option<Tensor>)> {
        match self {
            BlockAttn::Soft(a) => a.forward(x, training),
            BlockAttn::Kda(a) => Ok((a.forward(x, training)?, None)),
        }
    }
    pub fn last_aux_loss(&self) -> Option<Tensor> {
        match self {
            BlockAttn::Soft(a) => a.last_aux_loss.lock().unwrap().clone(),
            BlockAttn::Kda(_) => None,
        }
    }
}

pub enum FeedForward {
    Dense(Mlp),
    Moe(MoE),
}

impl FeedForward {
    pub fn forward(&self, x: &Tensor, training: bool, dropout_p: f64) -> Result<Tensor> {
        match self {
            FeedForward::Dense(m) => m.forward(x, training, dropout_p),
            FeedForward::Moe(m) => m.forward(x, training),
        }
    }
}

pub struct Block {
    pub ln1: Norm,
    pub attn: BlockAttn,
    pub ln2: Norm,
    pub mlp: FeedForward,
    pub attn_res_w: Option<Tensor>,
    pub gradient_checkpointing: bool,
}

impl Block {
    pub fn new(ctx: &mut Ctx, cfg: &GPTConfig, prefix: &str, layer_idx: usize) -> Result<Self> {
        let ln1 = Norm::new(ctx, cfg, &format!("{prefix}.ln1"))?;
        let is_hybrid = cfg.attn_type == "hybrid" || cfg.attn_type == "hybrid_dsa";
        let is_global = layer_idx % 4 == 3 || layer_idx == cfg.n_layer - 1;
        let attn = if is_hybrid && !is_global {
            BlockAttn::Kda(KdaAttention::new(ctx, cfg, &format!("{prefix}.attn"))?)
        } else {
            BlockAttn::Soft(Attention::new(ctx, cfg, &format!("{prefix}.attn"))?)
        };
        let ln2 = Norm::new(ctx, cfg, &format!("{prefix}.ln2"))?;
        let mlp = if cfg.moe_experts > 0 {
            FeedForward::Moe(MoE::new(ctx, cfg, &format!("{prefix}.mlp"))?)
        } else {
            FeedForward::Dense(Mlp::new_dense(ctx, cfg, &format!("{prefix}.mlp"))?)
        };
        let attn_res_w = if cfg.attn_residuals {
            Some(ctx.var_zeros(&format!("{prefix}.attn_res_w"), &[cfg.n_embd])?)
        } else {
            None
        };
        Ok(Self { ln1, attn, ln2, mlp, attn_res_w, gradient_checkpointing: false })
    }

    pub fn last_aux_loss(&self) -> Option<Tensor> {
        self.attn.last_aux_loss()
    }

    fn inner(&self, x: &Tensor, training: bool) -> Result<(Tensor, Option<Tensor>)> {
        let (a, aux) = self.attn.forward(&self.ln1.forward(x)?, training)?;
        let x = (x + &a)?;
        let m = self.mlp.forward(&self.ln2.forward(&x)?, training, self.attn_dropout_p())?;
        Ok(((x + &m)?, aux))
    }

    fn attn_dropout_p(&self) -> f64 {
        match &self.attn {
            BlockAttn::Soft(a) => a.cfg.dropout,
            BlockAttn::Kda(a) => a.cfg.dropout,
        }
    }

    pub fn forward(&self, x: &Tensor, training: bool) -> Result<(Tensor, Option<Tensor>)> {
        self.inner(x, training)
    }

    /// AttnRes path: input = softmax-weighted mix of embedding + previous
    /// block outputs, scored by this block's pseudo-query.
    pub fn forward_with_context(
        &self,
        outputs: &[Tensor],
        training: bool,
    ) -> Result<(Tensor, Option<Tensor>)> {
        let w = self.attn_res_w.as_ref().expect("attn_res_w");
        let refs: Vec<&Tensor> = outputs.iter().collect();
        let stacked = Tensor::stack(&refs, 0)?; // (L,B,T,C)
        let (l, b, t, c) = stacked.dims4()?;
        let scores = stacked
            .reshape((l * b * t, c))?
            .matmul(&w.reshape((c, 1))?)?
            .reshape((l, b, t))?;
        let weights = candle_nn::ops::softmax(&scores, 0)?;
        let h = (stacked.broadcast_mul(&weights.unsqueeze(3)?))?.sum(0)?;
        self.inner(&h, training)
    }
}
