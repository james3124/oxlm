//! Parameter helpers: named Vars in a `VarMap` with Python `state_dict` keys.
//! Modules store `Tensor` clones of the Vars; `Var::set` copies in-place,
//! so optimizer updates are visible through the clones (candle semantics).

use candle_core::{DType, Device, Result, Tensor, Var};
use candle_nn::VarMap;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

/// Context threaded through module construction.
pub struct Ctx {
    pub map: VarMap,
    pub device: Device,
    pub dtype: DType,
    pub rng: StdRng,
}

impl Ctx {
    pub fn new(device: Device, dtype: DType, seed: u64) -> Self {
        Self { map: VarMap::new(), device, dtype, rng: StdRng::seed_from_u64(seed) }
    }

    fn randn_vec(&mut self, n: usize, std: f32) -> Vec<f32> {
        // Box-Muller from the seeded StdRng (deterministic per seed).
        let mut out = Vec::with_capacity(n);
        while out.len() < n {
            let u1: f32 = self.rng.random();
            let u2: f32 = self.rng.random();
            let r = (-2.0f32 * u1.max(1e-12).ln()).sqrt();
            let theta = 2.0 * std::f32::consts::PI * u2;
            out.push(r * theta.cos() * std);
            if out.len() < n {
                out.push(r * theta.sin() * std);
            }
        }
        out
    }

    pub fn var_randn(&mut self, name: &str, dims: &[usize], std: f32) -> Result<Tensor> {
        if let Some(t) = self.existing(name) {
            return Ok(t);
        }
        let n: usize = dims.iter().product();
        let data = self.randn_vec(n, std);
        let shape: candle_core::Shape = dims.to_vec().into();
        let var = Var::from_vec(data, shape, &self.device)?;
        let t = var.as_tensor().clone();
        self.map.data().lock().unwrap().insert(name.to_string(), var);
        Ok(t)
    }

    pub fn var_zeros(&mut self, name: &str, dims: &[usize]) -> Result<Tensor> {
        if let Some(t) = self.existing(name) {
            return Ok(t);
        }
        let var = Var::zeros(dims.to_vec(), self.dtype, &self.device)?;
        let t = var.as_tensor().clone();
        self.map.data().lock().unwrap().insert(name.to_string(), var);
        Ok(t)
    }

    pub fn var_ones(&mut self, name: &str, dims: &[usize]) -> Result<Tensor> {
        if let Some(t) = self.existing(name) {
            return Ok(t);
        }
        let var = Var::ones(dims.to_vec(), self.dtype, &self.device)?;
        let t = var.as_tensor().clone();
        self.map.data().lock().unwrap().insert(name.to_string(), var);
        Ok(t)
    }

    pub fn existing(&self, name: &str) -> Option<Tensor> {
        self.map.data().lock().unwrap().get(name).map(|v| v.as_tensor().clone())
    }

    pub fn existing_var(&self, name: &str) -> Option<Var> {
        self.map.data().lock().unwrap().get(name).cloned()
    }

    /// All (name, Var) pairs sorted by name (deterministic optimizer order),
    /// excluding buffers (names containing `expert_bias`).
    pub fn named_vars(&self) -> Vec<(String, Var)> {
        let mut v: Vec<(String, Var)> = self
            .map
            .data()
            .lock()
            .unwrap()
            .iter()
            .filter(|(name, _)| !name.contains("expert_bias"))
            .map(|(n, var)| (n.clone(), var.clone()))
            .collect();
        v.sort_by(|a, b| a.0.cmp(&b.0));
        v
    }

    pub fn named_buffers(&self) -> Vec<(String, Var)> {
        let mut v: Vec<(String, Var)> = self
            .map
            .data()
            .lock()
            .unwrap()
            .iter()
            .filter(|(name, _)| name.contains("expert_bias"))
            .map(|(n, var)| (n.clone(), var.clone()))
            .collect();
        v.sort_by(|a, b| a.0.cmp(&b.0));
        v
    }

    /// Load weights from a name->Tensor map (safetensors), stripping
    /// `_orig_mod.`/`module.` prefixes. Returns (missing, unexpected) key
    /// lists like torch `load_state_dict(strict=False)`. `lm_head.weight`
    /// is accepted-and-ignored when tied (token_embedding present).
    pub fn load_tensors(&mut self, tensors: &std::collections::HashMap<String, Tensor>) -> (Vec<String>, Vec<String>) {
        let mut stripped: std::collections::HashMap<String, Tensor> = std::collections::HashMap::new();
        for (k, v) in tensors {
            let mut name = k.as_str();
            while let Some(rest) = name.strip_prefix("_orig_mod.").or_else(|| name.strip_prefix("module.")) {
                name = rest;
            }
            stripped.insert(name.to_string(), v.clone());
        }
        let mut missing = Vec::new();
        let mut unexpected = Vec::new();
        let names: Vec<String> = self.map.data().lock().unwrap().keys().cloned().collect();
        for name in &names {
            match stripped.get(name) {
                Some(t) => {
                    if let Some(var) = self.existing_var(name) {
                        let _ = var.set(&t.to_dtype(self.dtype).unwrap_or_else(|_| t.clone()));
                    }
                }
                None => missing.push(name.clone()),
            }
        }
        for k in stripped.keys() {
            if !names.contains(k) && k != "lm_head.weight" {
                unexpected.push(k.clone());
            }
        }
        // If token_embedding.weight was absent but lm_head.weight present, use it.
        if missing.iter().any(|m| m == "token_embedding.weight") {
            if let (Some(w), Some(var)) = (stripped.get("lm_head.weight"), self.existing_var("token_embedding.weight")) {
                let _ = var.set(&w.to_dtype(self.dtype).unwrap_or_else(|_| w.clone()));
                missing.retain(|m| m != "token_embedding.weight");
            }
        }
        missing.sort();
        unexpected.sort();
        (missing, unexpected)
    }

    pub fn param_count(&self) -> usize {
        self.map
            .data()
            .lock()
            .unwrap()
            .values()
            .map(|v| v.as_tensor().elem_count())
            .sum()
    }

    pub fn tensors_map(&self) -> std::collections::HashMap<String, Tensor> {
        self.map
            .data()
            .lock()
            .unwrap()
            .iter()
            .map(|(k, v)| (k.clone(), v.as_tensor().clone()))
            .collect()
    }
}

/// A Python-`nn.Linear`-equivalent parameter pair.
#[derive(Clone)]
pub struct LinearVar {
    pub weight: Tensor, // (out, in)
    pub bias: Option<Tensor>, // (out,)
}

impl LinearVar {
    pub fn new(ctx: &mut Ctx, prefix: &str, in_dim: usize, out_dim: usize, bias: bool) -> Result<Self> {
        let weight = ctx.var_randn(&format!("{prefix}.weight"), &[out_dim, in_dim], 0.02)?;
        let bias = if bias {
            Some(ctx.var_zeros(&format!("{prefix}.bias"), &[out_dim])?)
        } else {
            None
        };
        Ok(Self { weight, bias })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        // candle matmul does not broadcast 2D weights over batched inputs,
        // so flatten all leading dims (torch-style Linear semantics).
        let in_dim = self.weight.dim(1)?;
        let out_dim = self.weight.dim(0)?;
        let rank = x.rank();
        let mut lead: Vec<usize> = x.dims()[..rank - 1].to_vec();
        let rows: usize = lead.iter().product();
        let flat = x.reshape((rows, in_dim))?;
        let y = flat.matmul(&self.weight.t()?)?;
        let y = match &self.bias {
            Some(b) => y.broadcast_add(b)?,
            None => y,
        };
        lead.push(out_dim);
        y.reshape(lead)
    }
}

/// Inverted dropout (candle's own RNG); identity in eval / p==0.
pub fn dropout(x: &Tensor, p: f64, training: bool) -> Result<Tensor> {
    if training && p > 0.0 {
        candle_nn::ops::dropout(x, p as f32)
    } else {
        Ok(x.clone())
    }
}
