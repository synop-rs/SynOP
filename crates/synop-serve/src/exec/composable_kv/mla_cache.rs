//! Model-agnostic Paged Absorbed Latent KV Cache (`MlaLatentKvCache`) for Multi-Head Latent
//! Attention (MLA) architectures.
//!
//! Stores compressed per-token latent vectors `c_kv: [num_blocks, block_size, kv_lora_rank]`
//! (either F32 or TurboQuant-compressed when enabled) alongside exact FP32 decoupled RoPE keys
//! `k_pe: [num_blocks, block_size, qk_rope_head_dim]`.
//!
//! Execution paths:
//! - F32 with `kv_lora_rank + qk_rope_head_dim <= 512`: fused `synop_compute::absorbed_mla_paged_attention`
//!   directly over concatenated `[c_kv, k_pe]` pages (CPU + CUDA!).
//! - F32 with `kv_lora_rank + qk_rope_head_dim > 512`: exact dense per-sequence absorbed dot-product
//!   `q_absorbed @ c_kv^T + q_pe @ k_pe^T` via `matmul` + `softmax` + `probs @ c_kv`.
//! - TurboQuant latent compression: compresses `c_kv` into `TurboQuantPagedKvBuffers` (1 head,
//!   power-of-2 padded `kv_lora_rank <= 512`), reconstructs active slots on decode via
//!   `turboquant_dequantize_slots`, adds exact FP32 `q_pe @ k_pe^T`, and accumulates `o_latent`.

use std::collections::{HashMap, VecDeque};

use synop_compute::{
    absorbed_mla_paged_attention, cat_dim, i32_tensor_from_slice, matmul, scalar_op, slice_dim,
    softmax, turboquant_dequantize_slots, turboquant_paged_kv_scatter, ComputeContext,
    DenseTensor, TurboQuantConfig, TurboQuantPagedKvBuffers,
};
use synop_dtype::ScalarDType;

use crate::core::sched::{ServeError, ServeResult};
use crate::exec::composable_kv::spec::KvCompressionCodec;

/// Live memory and compression telemetry for [`MlaLatentKvCache`].
#[derive(Clone, Debug)]
pub struct MlaLatentKvStats {
    pub num_layers: usize,
    pub kv_lora_rank: usize,
    pub qk_rope_head_dim: usize,
    pub codec: &'static str,
    pub active_sequences: usize,
    pub total_cached_tokens: usize,
    pub pool_allocated_bytes: usize,
    pub active_used_bytes: usize,
    pub used_blocks: usize,
    pub free_blocks: usize,
}

enum LatentLayerPool {
    /// Concatenated `[num_blocks, block_size, kv_lora_rank + qk_rope_head_dim]` (F32)
    FusedF32 { buf: DenseTensor },
    /// Separate `c_kv` (`[B_phys, blk, r]`) + `k_pe` (`[B_phys, blk, d_pe]`) when `r + d_pe > 512`
    SplitF32 {
        c_kv: DenseTensor,
        k_pe: Option<DenseTensor>,
    },
    /// TurboQuant-compressed `c_kv` (`H_kv = 1`, `storage_r = r.next_power_of_two()`) + FP32 `k_pe`
    TurboQuantLatent {
        tq: TurboQuantPagedKvBuffers,
        k_pe: Option<DenseTensor>,
        storage_r: usize,
    },
}

impl LatentLayerPool {
    fn total_bytes(&self) -> usize {
        match self {
            Self::FusedF32 { buf } => buf.numel() * 4,
            Self::SplitF32 { c_kv, k_pe } => {
                (c_kv.numel() + k_pe.as_ref().map_or(0, |t| t.numel())) * 4
            }
            Self::TurboQuantLatent { tq, k_pe, .. } => {
                // Only K buffers store c_kv latents (V slot mirrors K in shared API).
                tq.total_bytes() + k_pe.as_ref().map_or(0, |t| t.numel() * 4)
            }
        }
    }
}

struct MlaSeqMeta {
    block_table: Vec<i32>,
    kv_len: usize,
    pending_slots: Vec<i32>,
}

/// Paged compressed latent KV-cache for Multi-Head Latent Attention (MLA).
pub struct MlaLatentKvCache {
    pub num_layers: usize,
    pub kv_lora_rank: usize,
    pub qk_rope_head_dim: usize,
    pub block_size: usize,
    pub total_blocks: usize,
    pub codec: KvCompressionCodec,
    pools: Vec<LatentLayerPool>,
    free_blocks: VecDeque<i32>,
    sequences: HashMap<u64, MlaSeqMeta>,
}

impl MlaLatentKvCache {
    pub fn new(
        ctx: &ComputeContext,
        num_layers: usize,
        kv_lora_rank: usize,
        qk_rope_head_dim: usize,
        block_size: usize,
        num_blocks: usize,
        codec: KvCompressionCodec,
    ) -> ServeResult<Self> {
        if kv_lora_rank == 0 || block_size == 0 || num_blocks == 0 {
            return Err(ServeError::InvalidConfig {
                reason: "MlaLatentKvCache requires kv_lora_rank, block_size, num_blocks > 0",
            });
        }
        let mut pools = Vec::with_capacity(num_layers);
        let total_r = kv_lora_rank + qk_rope_head_dim;
        for li in 0..num_layers {
            let pool = if let Some(tq_cfg) = codec.turboquant_config(li) {
                if kv_lora_rank > 512 {
                    return Err(ServeError::InvalidConfig {
                        reason: "TurboQuant MlaLatentKvCache requires kv_lora_rank <= 512",
                    });
                }
                let storage_r = kv_lora_rank.next_power_of_two().clamp(16, 512);
                let tq = TurboQuantPagedKvBuffers::allocate(
                    ctx, num_blocks, block_size, 1, storage_r, tq_cfg,
                )?;
                let k_pe = if qk_rope_head_dim > 0 {
                    Some(DenseTensor::zeros(
                        ctx,
                        &[num_blocks as i64, block_size as i64, qk_rope_head_dim as i64],
                        ScalarDType::F32,
                    )?)
                } else {
                    None
                };
                LatentLayerPool::TurboQuantLatent {
                    tq,
                    k_pe,
                    storage_r,
                }
            } else if total_r <= 512 {
                let buf = DenseTensor::zeros(
                    ctx,
                    &[num_blocks as i64, block_size as i64, total_r as i64],
                    ScalarDType::F32,
                )?;
                LatentLayerPool::FusedF32 { buf }
            } else {
                let c_kv = DenseTensor::zeros(
                    ctx,
                    &[num_blocks as i64, block_size as i64, kv_lora_rank as i64],
                    ScalarDType::F32,
                )?;
                let k_pe = if qk_rope_head_dim > 0 {
                    Some(DenseTensor::zeros(
                        ctx,
                        &[num_blocks as i64, block_size as i64, qk_rope_head_dim as i64],
                        ScalarDType::F32,
                    )?)
                } else {
                    None
                };
                LatentLayerPool::SplitF32 { c_kv, k_pe }
            };
            pools.push(pool);
        }
        let free_blocks = (0..num_blocks as i32).collect();
        Ok(Self {
            num_layers,
            kv_lora_rank,
            qk_rope_head_dim,
            block_size,
            total_blocks: num_blocks,
            codec,
            pools,
            free_blocks,
            sequences: HashMap::new(),
        })
    }

    pub fn init_sequence(&mut self, seq_id: u64) {
        if self.sequences.contains_key(&seq_id) {
            self.free_sequence(seq_id);
        }
        self.sequences.insert(
            seq_id,
            MlaSeqMeta {
                block_table: Vec::new(),
                kv_len: 0,
                pending_slots: Vec::new(),
            },
        );
    }

    pub fn free_sequence(&mut self, seq_id: u64) {
        if let Some(seq) = self.sequences.remove(&seq_id) {
            for bid in seq.block_table {
                self.free_blocks.push_back(bid);
            }
        }
    }

    pub fn kv_seq_len(&self, seq_id: u64) -> usize {
        self.sequences.get(&seq_id).map_or(0, |s| s.kv_len)
    }

    pub fn begin_append(&mut self, seq_id: u64, num_new_tokens: usize) -> ServeResult<()> {
        let blk = self.block_size;
        let seq = self
            .sequences
            .get_mut(&seq_id)
            .ok_or(ServeError::InvalidConfig {
                reason: "unknown seq_id in MlaLatentKvCache::begin_append",
            })?;
        let start = seq.kv_len;
        let end = start + num_new_tokens;
        let needed = end.div_ceil(blk);
        while seq.block_table.len() < needed {
            let bid = self.free_blocks.pop_front().ok_or(ServeError::KvPoolExhausted {
                requested: 1,
                free: 0,
            })?;
            seq.block_table.push(bid);
        }
        let mut slots = Vec::with_capacity(num_new_tokens);
        for pos in start..end {
            let page_id = seq.block_table[pos / blk];
            slots.push(page_id * (blk as i32) + (pos % blk) as i32);
        }
        seq.pending_slots = slots;
        seq.kv_len = end;
        Ok(())
    }

    pub fn rewind_sequence(&mut self, seq_id: u64, new_len: usize) -> ServeResult<()> {
        let blk = self.block_size;
        let seq = self
            .sequences
            .get_mut(&seq_id)
            .ok_or(ServeError::InvalidConfig {
                reason: "unknown seq_id in MlaLatentKvCache::rewind_sequence",
            })?;
        if new_len > seq.kv_len {
            return Err(ServeError::InvalidConfig {
                reason: "rewind target > current kv_len",
            });
        }
        seq.kv_len = new_len;
        let keep_blocks = new_len.div_ceil(blk);
        while seq.block_table.len() > keep_blocks {
            if let Some(bid) = seq.block_table.pop() {
                self.free_blocks.push_back(bid);
            }
        }
        Ok(())
    }

    /// Scatters `c_kv_new: [N, kv_lora_rank]` and optional `k_pe_new: [N, qk_rope_head_dim]`
    /// into the pending slots allocated for `seq_id` at `layer_idx`.
    pub fn scatter_layer(
        &mut self,
        ctx: &ComputeContext,
        layer_idx: usize,
        seq_id: u64,
        c_kv_new: &DenseTensor,
        k_pe_new: Option<&DenseTensor>,
    ) -> ServeResult<()> {
        let slots = self
            .sequences
            .get(&seq_id)
            .ok_or(ServeError::InvalidConfig {
                reason: "unknown seq_id in MlaLatentKvCache::scatter_layer",
            })?
            .pending_slots
            .clone();
        Self::scatter_with_slots(
            ctx,
            &mut self.pools[layer_idx],
            &slots,
            self.kv_lora_rank,
            self.qk_rope_head_dim,
            c_kv_new,
            k_pe_new,
        )
    }

    /// Scatters 1 token per sequence across `seq_ids` at `layer_idx`.
    pub fn scatter_batch(
        &mut self,
        ctx: &ComputeContext,
        layer_idx: usize,
        seq_ids: &[u64],
        c_kv_new: &DenseTensor,
        k_pe_new: Option<&DenseTensor>,
    ) -> ServeResult<()> {
        let mut slots = Vec::with_capacity(seq_ids.len());
        for &sid in seq_ids {
            let seq = self
                .sequences
                .get(&sid)
                .ok_or(ServeError::InvalidConfig {
                    reason: "unknown seq_id in MlaLatentKvCache::scatter_batch",
                })?;
            slots.push(seq.pending_slots[0]);
        }
        Self::scatter_with_slots(
            ctx,
            &mut self.pools[layer_idx],
            &slots,
            self.kv_lora_rank,
            self.qk_rope_head_dim,
            c_kv_new,
            k_pe_new,
        )
    }

    fn scatter_with_slots(
        ctx: &ComputeContext,
        pool: &mut LatentLayerPool,
        slots: &[i32],
        r: usize,
        d_pe: usize,
        c_kv_new: &DenseTensor,
        k_pe_new: Option<&DenseTensor>,
    ) -> ServeResult<()> {
        let n = slots.len();
        let slot_t = i32_tensor_from_slice(ctx, &[n as i64], slots)?;
        let c_f32 = if c_kv_new.dtype() == ScalarDType::F32 {
            c_kv_new.clone()
        } else {
            c_kv_new.cast(ctx, ScalarDType::F32)?
        };
        let pe_f32 = match (d_pe > 0, k_pe_new) {
            (true, Some(p)) => Some(if p.dtype() == ScalarDType::F32 {
                p.clone()
            } else {
                p.cast(ctx, ScalarDType::F32)?
            }),
            _ => None,
        };
        match pool {
            LatentLayerPool::FusedF32 { buf } => {
                let packed = if let Some(pe) = pe_f32.as_ref() {
                    cat_dim(ctx, &[&c_f32, pe], 1)?
                } else {
                    c_f32
                };
                let tot_r = r + d_pe;
                let pk_3d = packed.reshape(&[n as i64, 1, tot_r as i64])?;
                let mut cache_4d =
                    buf.reshape(&[buf.dims()[0] as i64, buf.dims()[1] as i64, 1, tot_r as i64])?;
                // Reuse Layer 1 `paged_kv_scatter` in F32 (writes k_cache=cache_4d, v_cache dummy copy).
                let mut dummy_v = DenseTensor::zeros(
                    ctx,
                    &[buf.dims()[0] as i64, buf.dims()[1] as i64, 1, tot_r as i64],
                    ScalarDType::F32,
                )?;
                synop_compute::paged_kv_scatter(
                    ctx,
                    &pk_3d,
                    &pk_3d,
                    &slot_t,
                    &mut cache_4d,
                    &mut dummy_v,
                    None,
                    None,
                    synop_compute::KvCacheStorageMode::F32,
                )?;
                Ok(())
            }
            LatentLayerPool::SplitF32 { c_kv, k_pe } => {
                let c_3d = c_f32.reshape(&[n as i64, 1, r as i64])?;
                let mut c4 =
                    c_kv.reshape(&[c_kv.dims()[0] as i64, c_kv.dims()[1] as i64, 1, r as i64])?;
                let mut dv = DenseTensor::zeros(
                    ctx,
                    &[c_kv.dims()[0] as i64, c_kv.dims()[1] as i64, 1, r as i64],
                    ScalarDType::F32,
                )?;
                synop_compute::paged_kv_scatter(
                    ctx,
                    &c_3d,
                    &c_3d,
                    &slot_t,
                    &mut c4,
                    &mut dv,
                    None,
                    None,
                    synop_compute::KvCacheStorageMode::F32,
                )?;
                if let (Some(pe_cache), Some(pe)) = (k_pe.as_mut(), pe_f32.as_ref()) {
                    let pe_3d = pe.reshape(&[n as i64, 1, d_pe as i64])?;
                    let mut p4 = pe_cache.reshape(&[
                        pe_cache.dims()[0] as i64,
                        pe_cache.dims()[1] as i64,
                        1,
                        d_pe as i64,
                    ])?;
                    let mut pv = DenseTensor::zeros(
                        ctx,
                        &[pe_cache.dims()[0] as i64, pe_cache.dims()[1] as i64, 1, d_pe as i64],
                        ScalarDType::F32,
                    )?;
                    synop_compute::paged_kv_scatter(
                        ctx,
                        &pe_3d,
                        &pe_3d,
                        &slot_t,
                        &mut p4,
                        &mut pv,
                        None,
                        None,
                        synop_compute::KvCacheStorageMode::F32,
                    )?;
                }
                Ok(())
            }
            LatentLayerPool::TurboQuantLatent {
                tq,
                k_pe,
                storage_r,
            } => {
                let cfg: TurboQuantConfig = tq.config;
                let c_pad = if r == *storage_r {
                    c_f32
                } else {
                    let z = DenseTensor::zeros(ctx, &[n as i64, (*storage_r - r) as i64], ScalarDType::F32)?;
                    cat_dim(ctx, &[&c_f32, &z], 1)?
                };
                let c_3d = c_pad.reshape(&[n as i64, 1, *storage_r as i64])?;
                turboquant_paged_kv_scatter(
                    ctx,
                    &c_3d,
                    &c_3d,
                    &slot_t,
                    &mut tq.k_packed,
                    &mut tq.v_packed,
                    &mut tq.k_norms,
                    &mut tq.v_norms,
                    tq.k_qjl_signs.as_mut(),
                    tq.k_qjl_gammas.as_mut(),
                    &cfg,
                )?;
                if let (Some(pe_cache), Some(pe)) = (k_pe.as_mut(), pe_f32.as_ref()) {
                    let pe_3d = pe.reshape(&[n as i64, 1, d_pe as i64])?;
                    let mut p4 = pe_cache.reshape(&[
                        pe_cache.dims()[0] as i64,
                        pe_cache.dims()[1] as i64,
                        1,
                        d_pe as i64,
                    ])?;
                    let mut pv = DenseTensor::zeros(
                        ctx,
                        &[pe_cache.dims()[0] as i64, pe_cache.dims()[1] as i64, 1, d_pe as i64],
                        ScalarDType::F32,
                    )?;
                    synop_compute::paged_kv_scatter(
                        ctx,
                        &pe_3d,
                        &pe_3d,
                        &slot_t,
                        &mut p4,
                        &mut pv,
                        None,
                        None,
                        synop_compute::KvCacheStorageMode::F32,
                    )?;
                }
                Ok(())
            }
        }
    }

    /// Executes Absorbed MLA decode for `q_absorbed: [B, H_q, kv_lora_rank]` and optional
    /// `q_pe: [B, H_q, qk_rope_head_dim]`, returning `[B, H_q, kv_lora_rank]` (F32).
    pub fn attend_absorbed_decode(
        &self,
        ctx: &ComputeContext,
        layer_idx: usize,
        seq_ids: &[u64],
        q_absorbed: &DenseTensor,
        q_pe: Option<&DenseTensor>,
        scale: f32,
    ) -> ServeResult<DenseTensor> {
        let b = seq_ids.len();
        let h_q = q_absorbed.dims()[1];
        let r = self.kv_lora_rank;
        let d_pe = self.qk_rope_head_dim;

        match &self.pools[layer_idx] {
            LatentLayerPool::FusedF32 { buf } => {
                let q_in = if let (true, Some(qp)) = (d_pe > 0, q_pe) {
                    cat_dim(ctx, &[q_absorbed, qp], 2)?
                } else {
                    q_absorbed.clone()
                };
                let mut max_blocks = 1usize;
                for &sid in seq_ids {
                    max_blocks = max_blocks.max(self.sequences[&sid].block_table.len());
                }
                let mut bt = vec![0i32; b * max_blocks];
                let mut cl = Vec::with_capacity(b);
                for (bi, &sid) in seq_ids.iter().enumerate() {
                    let seq = &self.sequences[&sid];
                    for (j, &bid) in seq.block_table.iter().enumerate() {
                        bt[bi * max_blocks + j] = bid;
                    }
                    cl.push(seq.kv_len as i32);
                }
                let bt_t = i32_tensor_from_slice(ctx, &[b as i64, max_blocks as i64], &bt)?;
                let cl_t = i32_tensor_from_slice(ctx, &[b as i64], &cl)?;
                let (out_full, _) = absorbed_mla_paged_attention(ctx, &q_in, buf, &bt_t, &cl_t, scale)?;
                if d_pe == 0 {
                    Ok(out_full)
                } else {
                    Ok(slice_dim(ctx, &out_full, 2, 0, r)?)
                }
            }
            LatentLayerPool::SplitF32 { c_kv, k_pe } => {
                let mut outs = Vec::with_capacity(b);
                for (bi, &sid) in seq_ids.iter().enumerate() {
                    let seq = &self.sequences[&sid];
                    let ctx_len = seq.kv_len;
                    let c_seq = gather_paged_rows(ctx, c_kv, &seq.block_table, self.block_size, ctx_len)?;
                    let qa = slice_dim(ctx, q_absorbed, 0, bi, bi + 1)?
                        .reshape(&[h_q as i64, r as i64])?;
                    let mut scores = matmul(ctx, &qa, &c_seq, true)?; // [H_q, ctx_len]
                    if let (Some(pe_cache), Some(qp_all)) = (k_pe.as_ref(), q_pe) {
                        let p_seq = gather_paged_rows(ctx, pe_cache, &seq.block_table, self.block_size, ctx_len)?;
                        let qp = slice_dim(ctx, qp_all, 0, bi, bi + 1)?
                            .reshape(&[h_q as i64, d_pe as i64])?;
                        let pe_sc = matmul(ctx, &qp, &p_seq, true)?;
                        scores = synop_compute::add(ctx, &scores, &pe_sc)?;
                    }
                    let scaled = scalar_op(ctx, &scores, 3, scale)?;
                    let probs = softmax(ctx, &scaled)?;
                    let oi = matmul(ctx, &probs, &c_seq, false)?; // [H_q, r]
                    outs.push(oi.reshape(&[1, h_q as i64, r as i64])?);
                }
                if b == 1 {
                    Ok(outs.pop().unwrap())
                } else {
                    let refs: Vec<&DenseTensor> = outs.iter().collect();
                    Ok(cat_dim(ctx, &refs, 0)?)
                }
            }
            LatentLayerPool::TurboQuantLatent {
                tq,
                k_pe,
                storage_r,
            } => {
                let mut outs = Vec::with_capacity(b);
                for (bi, &sid) in seq_ids.iter().enumerate() {
                    let seq = &self.sequences[&sid];
                    let ctx_len = seq.kv_len;
                    let slots = seq_slots(&seq.block_table, self.block_size, ctx_len);
                    let slot_t = i32_tensor_from_slice(ctx, &[ctx_len as i64], &slots)?;
                    let (c_deq_3d, _) = turboquant_dequantize_slots(
                        ctx,
                        &slot_t,
                        &tq.k_packed,
                        &tq.v_packed,
                        &tq.k_norms,
                        &tq.v_norms,
                        *storage_r,
                        &tq.config,
                    )?;
                    let c_full = c_deq_3d.reshape(&[ctx_len as i64, *storage_r as i64])?;
                    let c_seq = if *storage_r > r {
                        slice_dim(ctx, &c_full, 1, 0, r)?
                    } else {
                        c_full
                    };
                    let qa = slice_dim(ctx, q_absorbed, 0, bi, bi + 1)?
                        .reshape(&[h_q as i64, r as i64])?;
                    let mut scores = matmul(ctx, &qa, &c_seq, true)?;
                    if let (Some(pe_cache), Some(qp_all)) = (k_pe.as_ref(), q_pe) {
                        let p_seq = gather_paged_rows(ctx, pe_cache, &seq.block_table, self.block_size, ctx_len)?;
                        let qp = slice_dim(ctx, qp_all, 0, bi, bi + 1)?
                            .reshape(&[h_q as i64, d_pe as i64])?;
                        let pe_sc = matmul(ctx, &qp, &p_seq, true)?;
                        scores = synop_compute::add(ctx, &scores, &pe_sc)?;
                    }
                    let scaled = scalar_op(ctx, &scores, 3, scale)?;
                    let probs = softmax(ctx, &scaled)?;
                    let oi = matmul(ctx, &probs, &c_seq, false)?;
                    outs.push(oi.reshape(&[1, h_q as i64, r as i64])?);
                }
                if b == 1 {
                    Ok(outs.pop().unwrap())
                } else {
                    let refs: Vec<&DenseTensor> = outs.iter().collect();
                    Ok(cat_dim(ctx, &refs, 0)?)
                }
            }
        }
    }

    pub fn memory_stats(&self) -> MlaLatentKvStats {
        let total_cached_tokens: usize = self.sequences.values().map(|s| s.kv_len).sum();
        let pool_allocated_bytes: usize = self.pools.iter().map(|p| p.total_bytes()).sum();
        let bytes_per_tok = if self.codec.is_turboquant() {
            let sr = self.kv_lora_rank.next_power_of_two().clamp(16, 512);
            self.num_layers * (self.codec.bytes_per_token_kv_head(sr) / 2 + self.qk_rope_head_dim * 4)
        } else {
            self.num_layers * (self.kv_lora_rank + self.qk_rope_head_dim) * 4
        };
        MlaLatentKvStats {
            num_layers: self.num_layers,
            kv_lora_rank: self.kv_lora_rank,
            qk_rope_head_dim: self.qk_rope_head_dim,
            codec: self.codec.as_str(),
            active_sequences: self.sequences.len(),
            total_cached_tokens,
            pool_allocated_bytes,
            active_used_bytes: total_cached_tokens * bytes_per_tok,
            used_blocks: self.total_blocks.saturating_sub(self.free_blocks.len()),
            free_blocks: self.free_blocks.len(),
        }
    }
}

fn seq_slots(block_table: &[i32], block_size: usize, ctx_len: usize) -> Vec<i32> {
    let mut slots = Vec::with_capacity(ctx_len);
    for pos in 0..ctx_len {
        let page_id = block_table[pos / block_size];
        slots.push(page_id * (block_size as i32) + (pos % block_size) as i32);
    }
    slots
}

fn gather_paged_rows(
    ctx: &ComputeContext,
    cache_3d: &DenseTensor,
    block_table: &[i32],
    block_size: usize,
    ctx_len: usize,
) -> ServeResult<DenseTensor> {
    let dim = cache_3d.dims()[2];
    let total_slots = cache_3d.dims()[0] * cache_3d.dims()[1];
    let flat = cache_3d.reshape(&[total_slots as i64, dim as i64])?;
    let slots_u32: Vec<u32> = seq_slots(block_table, block_size, ctx_len)
        .into_iter()
        .map(|s| s as u32)
        .collect();
    let slot_t = DenseTensor::from_u32_slice(ctx, &[ctx_len as i64], &slots_u32)?;
    Ok(synop_compute::index_select(ctx, &flat, 0, &slot_t)?)
}
