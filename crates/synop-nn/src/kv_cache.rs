//! Device-resident Pre-Allocated Multi-Layer KV-Cache (`[B, H_kv, MaxSeq, D_head]`)
//! for incremental autoregressive prefill and decode on CPU and CUDA GPU.

use synop_compute::{
    ComputeContext, ComputeError, ComputeResult, DenseTensor, kv_cache_slice, kv_cache_update,
};

/// Single Transformer layer's pre-allocated K & V cache buffers.
pub struct LayerKvCache {
    k: DenseTensor,
    v: DenseTensor,
    seq_len: usize,
}

/// Multi-layer pre-allocated KV-Cache supporting zero-reallocation `reset()` and
/// in-place `append_and_view()` backed by L1 `kv_cache_update` / `kv_cache_slice` kernels.
pub struct KvCache {
    layers: Vec<LayerKvCache>,
    max_seq_len: usize,
}

impl KvCache {
    pub fn new(
        ctx: &ComputeContext,
        n_layers: usize,
        batch_size: usize,
        n_kv_heads: usize,
        max_seq_len: usize,
        head_dim: usize,
    ) -> ComputeResult<Self> {
        let dims = [
            batch_size as i64,
            n_kv_heads as i64,
            max_seq_len as i64,
            head_dim as i64,
        ];
        let mut layers = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            layers.push(LayerKvCache {
                k: DenseTensor::zeros_f32(ctx, &dims)?,
                v: DenseTensor::zeros_f32(ctx, &dims)?,
                seq_len: 0,
            });
        }
        Ok(Self {
            layers,
            max_seq_len,
        })
    }

    pub fn seq_len(&self) -> usize {
        self.layers.first().map(|l| l.seq_len).unwrap_or(0)
    }

    pub const fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    /// Resets logical sequence length to 0 without freeing device buffers.
    pub fn reset(&mut self) {
        for layer in &mut self.layers {
            layer.seq_len = 0;
        }
    }

    /// Appends `k_new, v_new` (`[B, H_kv, S_new, D]`) in-place at `layer.seq_len` and returns
    /// zero-copy references `(&K_cache, &V_cache, valid_len)` directly into the pre-allocated
    /// `[B, H_kv, MaxSeq, D]` buffers (eliminating O(S^2) per-token slice copies!).
    pub fn append_zero_copy(
        &mut self,
        ctx: &ComputeContext,
        layer_idx: usize,
        k_new: &DenseTensor,
        v_new: &DenseTensor,
    ) -> ComputeResult<(&DenseTensor, &DenseTensor, usize)> {
        let layer = self
            .layers
            .get_mut(layer_idx)
            .ok_or(ComputeError::InvalidArgument("kv_cache layer index out of bounds"))?;
        let s_new = k_new.dims()[2];
        let pos_offset = layer.seq_len;
        if pos_offset + s_new > self.max_seq_len {
            return Err(ComputeError::InvalidArgument(
                "kv_cache capacity exceeded max_seq_len",
            ));
        }
        kv_cache_update(ctx, &mut layer.k, k_new, pos_offset)?;
        kv_cache_update(ctx, &mut layer.v, v_new, pos_offset)?;
        layer.seq_len = pos_offset + s_new;
        Ok((&layer.k, &layer.v, layer.seq_len))
    }

    /// Appends `k_new, v_new` (`[B, H_kv, S_new, D]`) at `layer.seq_len`, updates `seq_len`,
    /// and returns contiguous prefix views `(K_all, V_all)` of shape `[B, H_kv, seq_len, D]`.
    pub fn append_and_view(
        &mut self,
        ctx: &ComputeContext,
        layer_idx: usize,
        k_new: &DenseTensor,
        v_new: &DenseTensor,
    ) -> ComputeResult<(DenseTensor, DenseTensor)> {
        let (k_ref, v_ref, valid_len) = self.append_zero_copy(ctx, layer_idx, k_new, v_new)?;
        let k_all = kv_cache_slice(ctx, k_ref, valid_len)?;
        let v_all = kv_cache_slice(ctx, v_ref, valid_len)?;
        Ok((k_all, v_all))
    }
}
