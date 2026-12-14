//! MLPs: legacy GELU (Sequential naming `net.0`/`net.2`), SwiGLU, SiTU-GLU,
//! and the MoE `Expert` wrapper — mirroring `oxlm/model.py` names/shapes.

use crate::config::GPTConfig;
use crate::param::{dropout, Ctx, LinearVar};
use candle_core::{Result, Tensor};

pub fn default_hidden(cfg: &GPTConfig, in_dim: usize, hidden: Option<usize>) -> usize {
    if let Some(h) = hidden {
        return h;
    }
    if let Some(h) = cfg.mlp_hidden_dim {
        return h;
    }
    let h = (2 * (4 * in_dim) / 3) as i64;
    (((h + 7) / 8) * 8) as usize
}

#[derive(Clone)]
pub enum Mlp {
    Gelu { fc1: LinearVar, fc2: LinearVar },
    Glu { gate: LinearVar, up: LinearVar, down: LinearVar, beta1: f64, beta2: f64, situ: bool },
}

impl Mlp {
    /// Dense MLP at `prefix` (e.g. `blocks.0.mlp`). GELU variant uses the
    /// Python Sequential names `net.0` / `net.2`.
    pub fn new_dense(ctx: &mut Ctx, cfg: &GPTConfig, prefix: &str) -> Result<Self> {
        match cfg.mlp_type.as_str() {
            "swiglu" => Ok(Self::swiglu(ctx, cfg, prefix, None, None, None, false)),
            "situ" => Ok(Self::swiglu(ctx, cfg, prefix, None, None, None, true)),
            _ => {
                let fc1 = LinearVar::new(ctx, &format!("{prefix}.net.0"), cfg.n_embd, 4 * cfg.n_embd, true)?;
                let fc2 = LinearVar::new(ctx, &format!("{prefix}.net.2"), 4 * cfg.n_embd, cfg.n_embd, true)?;
                Ok(Mlp::Gelu { fc1, fc2 })
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn swiglu(
        ctx: &mut Ctx,
        cfg: &GPTConfig,
        prefix: &str,
        hidden: Option<usize>,
        in_dim: Option<usize>,
        out_dim: Option<usize>,
        situ: bool,
    ) -> Self {
        let in_dim = in_dim.unwrap_or(cfg.n_embd);
        let out_dim = out_dim.unwrap_or(cfg.n_embd);
        let hidden = default_hidden(cfg, in_dim, hidden);
        let gate = LinearVar::new(ctx, &format!("{prefix}.gate"), in_dim, hidden, false).unwrap();
        let up = LinearVar::new(ctx, &format!("{prefix}.up"), in_dim, hidden, false).unwrap();
        let down = LinearVar::new(ctx, &format!("{prefix}.down"), hidden, out_dim, false).unwrap();
        Mlp::Glu { gate, up, down, beta1: cfg.situ_beta1, beta2: cfg.situ_beta2, situ }
    }

    /// Expert MLP at `prefix` (the `Expert.net` module): GELU experts use
    /// Sequential names, GLU experts use gate/up/down.
    pub fn new_expert(
        ctx: &mut Ctx,
        cfg: &GPTConfig,
        prefix: &str,
        in_dim: usize,
        out_dim: usize,
    ) -> Result<Self> {
        let dim = cfg.moe_expert_dim.unwrap_or(2 * in_dim);
        match cfg.mlp_type.as_str() {
            // Expert.net is the SwiGLU/SiTU module: names are {prefix}.net.gate.weight etc.
            "swiglu" => Ok(Self::swiglu(ctx, cfg, &format!("{prefix}.net"), Some(dim), Some(in_dim), Some(out_dim), false)),
            "situ" => Ok(Self::swiglu(ctx, cfg, &format!("{prefix}.net"), Some(dim), Some(in_dim), Some(out_dim), true)),
            _ => {
                let fc1 = LinearVar::new(ctx, &format!("{prefix}.net.0"), in_dim, dim, true)?;
                let fc2 = LinearVar::new(ctx, &format!("{prefix}.net.2"), dim, out_dim, true)?;
                Ok(Mlp::Gelu { fc1, fc2 })
            }
        }
    }

    pub fn forward(&self, x: &Tensor, training: bool, dropout_p: f64) -> Result<Tensor> {
        match self {
            Mlp::Gelu { fc1, fc2 } => {
                let y = fc1.forward(x)?.gelu()?;
                let y = fc2.forward(&y)?;
                dropout(&y, dropout_p, training)
            }
            Mlp::Glu { gate, up, down, beta1, beta2, situ } => {
                let y = if *situ {
                    let g = gate.forward(x)?;
                    // gate' = beta1 * tanh(g/beta1) * sigmoid(g)
                    let a = (((g.clone() / *beta1)?.tanh()? * *beta1)? * candle_nn::ops::sigmoid(&g)?)?;
                    let u = up.forward(x)?;
                    let u_capped = ((u.clone() / *beta2)?.tanh()? * *beta2)?;
                    (a * u_capped)?
                } else {
                    (gate.forward(x)?.silu()? * up.forward(x)?)?
                };
                let y = down.forward(&y)?;
                dropout(&y, dropout_p, training)
            }
        }
    }
}
