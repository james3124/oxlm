//! RMSNorm (weight only, eps 1e-6) and LayerNorm (weight+bias, eps 1e-5),
//! matching `oxlm/model.py` (`RMSNorm`, `_make_norm` -> `nn.LayerNorm`).

use crate::config::GPTConfig;
use crate::param::Ctx;
use candle_core::{DType, Result, Tensor};

#[derive(Clone)]
pub enum Norm {
    Rms { weight: Tensor, eps: f64 },
    Layer { weight: Tensor, bias: Tensor, eps: f64 },
}

impl Norm {
    pub fn new(ctx: &mut Ctx, cfg: &GPTConfig, prefix: &str) -> Result<Self> {
        if cfg.norm_type == "rms" {
            let weight = ctx.var_ones(&format!("{prefix}.weight"), &[cfg.n_embd])?;
            Ok(Norm::Rms { weight, eps: 1e-6 })
        } else {
            let weight = ctx.var_ones(&format!("{prefix}.weight"), &[cfg.n_embd])?;
            let bias = ctx.var_zeros(&format!("{prefix}.bias"), &[cfg.n_embd])?;
            Ok(Norm::Layer { weight, bias, eps: 1e-5 })
        }
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            Norm::Rms { weight, eps } => {
                // x * rsqrt(mean(x^2, -1, keepdim) + eps) * weight
                let ms = (x * x)?.mean_keepdim(candle_core::D::Minus1)?;
                let inv = (ms + *eps)?.powf(-0.5)?;
                Ok(x.broadcast_mul(&inv)?.broadcast_mul(weight)?)
            }
            Norm::Layer { weight, bias, eps } => {
                let mean = x.mean_keepdim(candle_core::D::Minus1)?;
                let centered = x.broadcast_sub(&mean)?;
                let var = centered.sqr()?.mean_keepdim(candle_core::D::Minus1)?;
                let denom = (var + *eps)?.sqrt()?;
                let normed = centered.broadcast_div(&denom)?;
                Ok(normed.broadcast_mul(weight)?.broadcast_add(bias)?)
            }
        }
    }

    pub fn dtype(&self) -> DType {
        match self {
            Norm::Rms { weight, .. } => weight.dtype(),
            Norm::Layer { weight, .. } => weight.dtype(),
        }
    }
}
