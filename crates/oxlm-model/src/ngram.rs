//! Qwen4-style hashed bigram/trigram embeddings (lite) — batch 2 wiring.

use crate::config::GPTConfig;
use crate::param::Ctx;
use candle_core::{Device, Result, Tensor};

pub struct NgramEmbedding {
    pub vocab_size: usize,
    pub embedding: Tensor,
    pub scale: Tensor,
    device: Device,
}

impl NgramEmbedding {
    pub fn new(ctx: &mut Ctx, cfg: &GPTConfig, prefix: &str) -> Result<Self> {
        assert!(cfg.ngram_vocab_size >= 4, "ngram_vocab_size must be >= 4 (split in half)");
        let embedding = ctx.var_randn(
            &format!("{prefix}.embedding.weight"),
            &[cfg.ngram_vocab_size, cfg.n_embd],
            0.02,
        )?;
        let scale = ctx.var_ones(&format!("{prefix}.scale"), &[1])?;
        Ok(Self {
            vocab_size: cfg.ngram_vocab_size,
            embedding,
            scale,
            device: ctx.device.clone(),
        })
    }

    /// (bigram_idx, trigram_idx) as CPU vecs, exactly per Python hashing:
    /// bigram  = (prev*1_000_003 + idx*9_176_261) % half
    /// trigram = half + (prev2*97_409 + prev*1_000_003 + idx*9_176_261) % (vocab-half)
    pub fn indices_cpu(&self, ids_flat: &[u32], t: usize) -> (Vec<u32>, Vec<u32>) {
        let half = (self.vocab_size / 2) as u64;
        let vocab = self.vocab_size as u64;
        let mut bigram = Vec::with_capacity(ids_flat.len());
        let mut trigram = Vec::with_capacity(ids_flat.len());
        for row_start in (0..ids_flat.len()).step_by(t) {
            for col in 0..t {
                let idx = ids_flat[row_start + col] as u64;
                let prev = if col >= 1 { ids_flat[row_start + col - 1] as u64 } else { 0 };
                let prev2 = if col >= 2 { ids_flat[row_start + col - 2] as u64 } else { 0 };
                bigram.push(((prev * 1_000_003 + idx * 9_176_261) % half) as u32);
                trigram.push(
                    (half + (prev2 * 97_409 + prev * 1_000_003 + idx * 9_176_261) % (vocab - half))
                        as u32,
                );
            }
        }
        (bigram, trigram)
    }

    pub fn forward(&self, idx: &Tensor) -> Result<Tensor> {
        let (b, t) = idx.dims2()?;
        let flat = idx.flatten_all()?.to_vec1::<u32>()?;
        let (bi, ti) = self.indices_cpu(&flat, t);
        let bi_t = Tensor::from_vec(bi, (b * t,), &self.device)?;
        let ti_t = Tensor::from_vec(ti, (b * t,), &self.device)?;
        let c = self.embedding.dim(1)?;
        let summed = (self.embedding.index_select(&bi_t, 0)? + self.embedding.index_select(&ti_t, 0)?)?;
        let summed = summed.reshape((b, t, c))?;
        Ok(summed.broadcast_mul(&self.scale.reshape((1, 1, 1))?)?)
    }
}
