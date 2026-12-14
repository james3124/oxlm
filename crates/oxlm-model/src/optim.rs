//! AdamW (two param groups like Python: weight-decay on >=2D params,
//! none on <2D) with serializable state, plus the LR schedule.
//! Semantics mirror `torch.optim.AdamW(betas=(0.9, 0.95), eps=1e-8)` with
//! decoupled weight decay applied as `p *= (1 - lr*wd)` before the Adam step.

use candle_core::{DType, Device, Result, Tensor, Var};
use std::collections::HashMap;

pub fn get_lr(it: usize, max_lr: f64, min_lr: f64, warmup: usize, decay_steps: usize) -> f64 {
    if it < warmup {
        return max_lr * (it + 1) as f64 / (warmup.max(1) as f64);
    }
    if it > decay_steps {
        return min_lr;
    }
    let t = (it - warmup) as f64 / (decay_steps.saturating_sub(warmup).max(1) as f64);
    min_lr + 0.5 * (max_lr - min_lr) * (1.0 + (std::f64::consts::PI * t).cos())
}

#[derive(Clone)]
pub struct ParamRef {
    pub name: String,
    pub var: Var,
    pub decay: bool,
}

pub struct AdamW {
    pub params: Vec<ParamRef>,
    pub lr: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub eps: f64,
    pub weight_decay: f64,
    pub step_count: u64,
    m: Vec<Tensor>,
    v: Vec<Tensor>,
    /// fp16 loss scale (1.0 = off). Train loop scales loss before backward
    /// and divides grads by this before calling step().
    pub loss_scale: f64,
}

impl AdamW {
    pub fn new(named: Vec<(String, Var)>, lr: f64, weight_decay: f64) -> Result<Self> {
        let mut params = Vec::new();
        let mut m = Vec::new();
        let mut v = Vec::new();
        for (name, var) in named {
            let decay = var.as_tensor().rank() >= 2;
            let z = Tensor::zeros_like(var.as_tensor())?;
            params.push(ParamRef { name, var, decay });
            m.push(z.clone());
            v.push(z);
        }
        Ok(Self {
            params, lr,
            beta1: 0.9, beta2: 0.95, eps: 1e-8, weight_decay,
            step_count: 0, m, v, loss_scale: 1.0,
        })
    }

    pub fn set_lr(&mut self, lr: f64) {
        self.lr = lr;
    }

    /// One AdamW step. `grads` from `loss.backward()` (candle `GradStore`),
    /// already unscaled by the caller when loss scaling is active.
    pub fn step(&mut self, grads: &candle_core::backprop::GradStore) -> Result<()> {
        self.step_count += 1;
        let t = self.step_count as f64;
        let bc1 = 1.0 - self.beta1.powf(t);
        let bc2 = 1.0 - self.beta2.powf(t);
        for (i, p) in self.params.iter().enumerate() {
            let tid = p.var.as_tensor().id();
            let grad = match grads.get_id(tid) {
                Some(g) => g.clone(),
                None => continue,
            };
            let grad = grad.to_dtype(DType::F32)?;
            let m = ((self.m[i].clone() * self.beta1)? + (grad.clone() * (1.0 - self.beta1))?)?;
            let v = ((self.v[i].clone() * self.beta2)? + (grad.sqr()? * (1.0 - self.beta2))?)?;
            self.m[i] = m.clone();
            self.v[i] = v.clone();
            let mhat = (m * (1.0 / bc1))?;
            let vhat = (v * (1.0 / bc2))?;
            let denom = (vhat.sqrt()? + self.eps)?;
            let update = (mhat.clone() / denom.clone())?;
            let mut new_p = p.var.as_tensor().clone();
            if p.decay && self.weight_decay != 0.0 {
                new_p = (new_p * (1.0 - self.lr * self.weight_decay))?;
            }
            new_p = ((new_p.to_dtype(DType::F32)?) - (update * self.lr)?)?;
            let new_p = new_p.to_dtype(p.var.as_tensor().dtype())?;
            p.var.set(&new_p)?;
        }
        Ok(())
    }

    pub fn zero_grads(&self) {
        // candle grads live in the backward graph, not on Vars; nothing to do.
    }

    /// (m, v) tensors by name for checkpointing.
    pub fn state_tensors(&self) -> Vec<(String, Tensor)> {
        let mut out = Vec::new();
        for (i, p) in self.params.iter().enumerate() {
            out.push((format!("opt.m.{}", p.name), self.m[i].clone()));
            out.push((format!("opt.v.{}", p.name), self.v[i].clone()));
        }
        out
    }

    pub fn load_state_tensors(&mut self, tensors: &HashMap<String, Tensor>) -> usize {
        let mut loaded = 0;
        for i in 0..self.params.len() {
            let name = self.params[i].name.clone();
            if let Some(t) = tensors.get(&format!("opt.m.{name}")) {
                self.m[i] = t.clone();
                loaded += 1;
            }
            if let Some(t) = tensors.get(&format!("opt.v.{name}")) {
                self.v[i] = t.clone();
                loaded += 1;
            }
        }
        loaded
    }
}

/// Global grad-norm clipping (in-place on the GradStore). Returns pre-clip norm.
pub fn clip_grad_norm(grads: &mut candle_core::backprop::GradStore, max_norm: f64) -> Result<f64> {
    let ids: Vec<candle_core::TensorId> = grads.get_ids().copied().collect();
    let mut total = 0f64;
    for id in &ids {
        if let Some(g) = grads.get_id(*id) {
            total += g.sqr()?.sum_all()?.to_scalar::<f32>()? as f64;
        }
    }
    let norm = total.sqrt();
    if norm > max_norm && norm > 0.0 {
        let scale = max_norm / norm;
        for id in ids {
            if let Some(g) = grads.get_id(id).cloned() {
                grads.insert_id(id, (g * scale)?);
            }
        }
    }
    Ok(norm)
}

pub fn device_of(t: &Tensor) -> Device {
    t.device().clone()
}
