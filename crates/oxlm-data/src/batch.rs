//! Random (x, y) batching + train/val split (`oxlm/data.py`).

use candle_core::{Device, Result, Tensor};
use rand::rngs::StdRng;
use rand::RngExt;

pub fn get_batch(
    data: &[u32],
    block_size: usize,
    batch_size: usize,
    device: &Device,
    rng: &mut StdRng,
) -> Result<(Tensor, Tensor)> {
    let max_start = data.len() - block_size - 1;
    let mut xs = Vec::with_capacity(batch_size * block_size);
    let mut ys = Vec::with_capacity(batch_size * block_size);
    for _ in 0..batch_size {
        let i: usize = rng.random_range(0..max_start);
        xs.extend_from_slice(&data[i..i + block_size]);
        ys.extend_from_slice(&data[i + 1..i + block_size + 1]);
    }
    Ok((
        Tensor::from_vec(xs, (batch_size, block_size), device)?,
        Tensor::from_vec(ys, (batch_size, block_size), device)?,
    ))
}

pub fn split_train_val(data: &[u32], val_frac: f64) -> (&[u32], &[u32]) {
    let n = (data.len() as f64 * (1.0 - val_frac)) as usize;
    data.split_at(n)
}
