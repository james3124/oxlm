//! GPT: embeddings + blocks + tied LM head + MTP/DSA-aux composition.
//! Batch 1: vanilla + modern (RMS/RoPE/SwiGLU/SiTU, GQA, MLA, QK-norm).
//! Sparse/KDA/MoE/MTP/ngram/AttnRes variants plug in behind the same
//! config flags in the next batch (see PLAN_RUST Task 6).

use crate::block::Block;
use crate::config::GPTConfig;
use crate::norm::Norm;
use crate::param::{dropout, Ctx, LinearVar};
use candle_core::{DType, Device, Result, Tensor};
use rand::rngs::StdRng;
use rand::RngExt;

pub struct GPT {
    pub cfg: GPTConfig,
    pub ctx: Ctx,
    pub token_embedding: Tensor,
    pub pos_embedding: Option<Tensor>,
    pub blocks: Vec<Block>,
    pub mtp_blocks: Vec<Block>,
    pub mtp_proj: LinearVar,
    pub ln_f: Norm,
    pub device: Device,
    pub dtype: DType,
    ngram_embedding: Option<crate::ngram::NgramEmbedding>,
}

/// Mean cross-entropy over flattened (logits, targets) — the shared core
/// of the main loss, MTP aux losses.
fn cross_entropy_mean(logits: &Tensor, targets_flat: &Tensor) -> Result<Tensor> {
    let n = targets_flat.elem_count();
    let vocab = logits.dim(logits.rank() - 1)?;
    let flat = logits.reshape((n, vocab))?;
    let logp = candle_nn::ops::log_softmax(&flat, 1)?;
    let idx = targets_flat.reshape((n, 1))?;
    let gathered = logp.gather(&idx, 1)?.squeeze(1)?;
    Ok((gathered.mean(0)? * -1.0)?)
}

impl GPT {
    pub fn new(mut cfg: GPTConfig, device: Device, dtype: DType, seed: u64) -> Result<Self> {
        if let Err(e) = cfg.validate() {
            candle_core::bail!("{e}");
        }
        let mut ctx = Ctx::new(device.clone(), dtype, seed);
        let c = cfg.n_embd;
        let token_embedding = ctx.var_randn("token_embedding.weight", &[cfg.vocab_size, c], 0.02)?;
        let pos_embedding = if cfg.pos_type == "learned" {
            Some(ctx.var_randn("pos_embedding.weight", &[cfg.block_size, c], 0.02)?)
        } else {
            None
        };
        let ngram_embedding = if cfg.ngram_vocab_size > 0 {
            Some(crate::ngram::NgramEmbedding::new(&mut ctx, &cfg, "ngram_embedding")?)
        } else {
            None
        };
        let mut blocks = Vec::new();
        for i in 0..cfg.n_layer {
            blocks.push(Block::new(&mut ctx, &cfg, &format!("blocks.{i}"), i)?);
        }
        let mut mtp_blocks = Vec::new();
        for i in 0..cfg.mtp_depth {
            mtp_blocks.push(Block::new(
                &mut ctx,
                &cfg,
                &format!("mtp_blocks.{i}"),
                cfg.n_layer + i,
            )?);
        }
        let mtp_proj = LinearVar::new(&mut ctx, "mtp_proj", 2 * c, c, false)?;
        let ln_f = Norm::new(&mut ctx, &cfg, "ln_f")?;
        Ok(Self {
            cfg,
            ctx,
            token_embedding,
            pos_embedding,
            blocks,
            mtp_blocks,
            mtp_proj,
            ln_f,
            device,
            dtype,
            ngram_embedding,
        })
    }

    /// Python `enable_gradient_checkpointing` parity: candle has no
    /// autograd checkpointing, so this only records the flag (the train
    /// CLI warns when --grad-checkpoint is passed). Outputs are identical.
    pub fn enable_gradient_checkpointing(&mut self) {
        for b in self.blocks.iter_mut().chain(self.mtp_blocks.iter_mut()) {
            b.gradient_checkpointing = true;
        }
    }

    pub fn disable_gradient_checkpointing(&mut self) {
        for b in self.blocks.iter_mut().chain(self.mtp_blocks.iter_mut()) {
            b.gradient_checkpointing = false;
        }
    }

    pub fn ngram_for_test(&self) -> Option<&crate::ngram::NgramEmbedding> {
        self.ngram_embedding.as_ref()
    }

    pub fn param_count(&self) -> usize {
        self.ctx.param_count()
    }

    pub fn named_params(&self) -> Vec<(String, candle_core::Var)> {
        self.ctx.named_vars()
    }

    pub fn load_tensors(
        &mut self,
        tensors: &std::collections::HashMap<String, Tensor>,
    ) -> (Vec<String>, Vec<String>) {
        self.ctx.load_tensors(tensors)
    }

    fn ensure_u32(&self, idx: &Tensor) -> Result<Tensor> {
        if idx.dtype() == DType::U32 {
            Ok(idx.clone())
        } else {
            idx.to_dtype(DType::U32)
        }
    }

    pub fn embed_tokens(&self, idx: &Tensor) -> Result<Tensor> {
        let idx = self.ensure_u32(idx)?;
        let (b, t) = idx.dims2()?;
        let flat = idx.reshape((b * t,))?;
        self.token_embedding.index_select(&flat, 0)?.reshape((b, t, self.cfg.n_embd))
    }

    /// Forward: returns (logits, loss, aux_logits). Aux logits are the MTP
    /// heads' logits (empty when mtp_depth == 0).
    pub fn forward(
        &self,
        idx: &Tensor,
        targets: Option<&Tensor>,
        training: bool,
    ) -> Result<(Tensor, Option<Tensor>, Vec<Tensor>)> {
        let idx = self.ensure_u32(idx)?;
        let (b, t) = idx.dims2()?;
        if t > self.cfg.block_size {
            candle_core::bail!(
                "sequence length {t} exceeds block_size {}",
                self.cfg.block_size
            );
        }
        let mut x = self.embed_tokens(&idx)?;
        if let Some(pos_emb) = &self.pos_embedding {
            let pos = Tensor::from_vec(
                (0..t as u32).collect::<Vec<_>>(),
                (t,),
                &self.device,
            )?;
            let p = pos_emb.index_select(&pos, 0)?.reshape((1, t, self.cfg.n_embd))?;
            x = x.broadcast_add(&p)?;
        }
        x = dropout(&x, self.cfg.dropout, training)?;
        let mut dsa_auxes: Vec<Tensor> = Vec::new();
        if self.cfg.attn_residuals {
            let mut histories: Vec<Tensor> = vec![x.clone()];
            for block in &self.blocks {
                let (y, _aux) = block.forward_with_context(&histories, training)?;
                if let Some(a) = block.last_aux_loss() {
                    dsa_auxes.push(a);
                }
                histories.push(y.clone());
                x = y;
            }
        } else {
            for (i, block) in self.blocks.iter().enumerate() {
                let (y, _aux) = block.forward(&x, training)?;
                if let Some(a) = block.last_aux_loss() {
                    dsa_auxes.push(a);
                }
                x = y;
                if i == 0 {
                    if let Some(ng) = &self.ngram_embedding {
                        let add = ng.forward(&idx)?;
                        x = (x + add)?;
                    }
                }
            }
        }
        let hidden = self.ln_f.forward(&x)?;
        let logits = hidden
            .reshape((b * t, self.cfg.n_embd))?
            .matmul(&self.token_embedding.t()?)?
            .reshape((b, t, self.cfg.vocab_size))?;
        let mut loss: Option<Tensor> = None;
        let mut aux_logits: Vec<Tensor> = Vec::new();
        if let Some(targets) = targets {
            let targets = self.ensure_u32(targets)?;
            let flat_targets = targets.reshape((b * t,))?;
            let mut cur = cross_entropy_mean(&logits, &flat_targets)?;
            if self.cfg.mtp_depth > 0 {
                // Full stream incl. one-past-the-end target token.
                let last_tok = targets.narrow(1, t - 1, 1)?;
                let full = Tensor::cat(&[&idx, &last_tok], 1)?; // (B,T+1)
                let mut emb_all = self.embed_tokens(&full)?;
                let mut prev = hidden.clone();
                let mut aux_losses: Vec<Tensor> = Vec::new();
                for (depth_idx, block) in self.mtp_blocks.iter().enumerate() {
                    let depth = depth_idx + 1;
                    if depth > 1 {
                        let zeros = Tensor::zeros(
                            (b, depth - 1, self.cfg.n_embd),
                            emb_all.dtype(),
                            emb_all.device(),
                        )?;
                        emb_all = Tensor::cat(&[&emb_all, &zeros], 1)?;
                    }
                    let emb_d = emb_all.narrow(1, depth, t)?;
                    let cat_in = Tensor::cat(&[&prev, &emb_d], 2)?;
                    let (y, _aux) = block.forward(&self.mtp_proj.forward(&cat_in)?, training)?;
                    if let Some(a) = block.last_aux_loss() {
                        dsa_auxes.push(a);
                    }
                    prev = y;
                    let h_d = self.ln_f.forward(&prev)?;
                    let logits_d = h_d
                        .reshape((b * t, self.cfg.n_embd))?
                        .matmul(&self.token_embedding.t()?)?
                        .reshape((b, t, self.cfg.vocab_size))?;
                    aux_logits.push(logits_d.clone());
                    let labels_d = full.narrow(1, 1 + depth, t - depth)?;
                    let logits_slice = logits_d.narrow(1, 0, t - depth)?;
                    aux_losses.push(cross_entropy_mean(
                        &logits_slice,
                        &labels_d.flatten_all()?,
                    )?);
                }
                let mean_aux_loss = Tensor::stack(&aux_losses.iter().collect::<Vec<_>>(), 0)?.mean(0)?;
                cur = (cur.clone() + (mean_aux_loss * self.cfg.mtp_weight)?)?;
            }
            if !dsa_auxes.is_empty() && self.cfg.dsa_aux_weight > 0.0 {
                let mean_aux = Tensor::stack(&dsa_auxes.iter().collect::<Vec<_>>(), 0)?.mean(0)?;
                cur = (cur + (mean_aux * self.cfg.dsa_aux_weight)?)?;
            }
            loss = Some(cur);
        }
        Ok((logits, loss, aux_logits))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn generate(
        &self,
        idx: &Tensor,
        max_new_tokens: usize,
        temperature: f64,
        top_k: Option<usize>,
        top_p: Option<f64>,
        rng: &mut StdRng,
    ) -> Result<Tensor> {
        let mut idx = self.ensure_u32(idx)?;
        for _ in 0..max_new_tokens {
            let (_, cur_t) = idx.dims2()?;
            let start = cur_t.saturating_sub(self.cfg.block_size);
            let cond = idx.narrow(1, start, cur_t - start)?;
            let (logits, _, _) = self.forward(&cond, None, false)?;
            let t = cond.dim(1)?;
            let last = logits.narrow(1, t - 1, 1)?.squeeze(1)?;
            let rows = last.to_vec2::<f32>()?;
            let mut next_ids: Vec<u32> = Vec::with_capacity(rows.len());
            for row in &rows {
                next_ids.push(sample_row(row, temperature, top_k, top_p, rng));
            }
            let nxt = Tensor::from_vec(next_ids, (rows.len(), 1), &self.device)?;
            idx = Tensor::cat(&[&idx, &nxt], 1)?;
        }
        Ok(idx)
    }
}

/// Python `GPT.generate` sampling for one row (temperature / top-k /
/// top-p with the "keep the token that crosses top_p" rule).
pub fn sample_row(
    logits: &[f32],
    temperature: f64,
    top_k: Option<usize>,
    top_p: Option<f64>,
    rng: &mut StdRng,
) -> u32 {
    let temp = temperature.max(1e-8) as f32;
    let mut v: Vec<f32> = logits.iter().map(|&x| x / temp).collect();
    if let Some(k) = top_k {
        let kk = k.min(v.len());
        if kk > 0 {
            let mut sorted = v.clone();
            sorted.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
            let thresh = sorted[kk - 1];
            for x in v.iter_mut() {
                if *x < thresh {
                    *x = f32::NEG_INFINITY;
                }
            }
        }
    }
    // softmax (stable)
    let maxv = v.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut probs: Vec<f32> = v.iter().map(|&x| (x - maxv).exp()).collect();
    let sum: f32 = probs.iter().sum();
    if sum > 0.0 {
        for p in probs.iter_mut() {
            *p /= sum;
        }
    }
    if let Some(p_thresh) = top_p {
        let mut order: Vec<usize> = (0..probs.len()).collect();
        order.sort_by(|&a, &b| probs[b].partial_cmp(&probs[a]).unwrap_or(std::cmp::Ordering::Equal));
        let mut cum = 0f32;
        let mut kept = vec![0f32; probs.len()];
        for &i in &order {
            let before = cum;
            cum += probs[i];
            if before <= p_thresh as f32 {
                kept[i] = probs[i];
            }
        }
        probs = kept;
    }
    let total: f64 = probs.iter().map(|&p| p as f64).sum();
    if !(total > 0.0) {
        return 0;
    }
    let mut u = rng.random::<f64>() * total;
    for (i, &p) in probs.iter().enumerate() {
        u -= p as f64;
        if u <= 0.0 {
            return i as u32;
        }
    }
    (probs.len() - 1) as u32
}
