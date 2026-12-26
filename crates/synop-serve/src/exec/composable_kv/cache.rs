//! Unified Model-Agnostic Composable KV Cache (`ComposableKvCache`).
//!
//! Seamlessly executes any valid [`ServingComboSpec`] = `AttentionExecutionMode` × `KvCompressionCodec`:
//! - `FlashAttention` × (`F32`, `TurboQuant 2/3/4-bit ± QJL`)
//! - `PagedAttention` × (`F32`, `Int8`, `Fp8`, `TurboQuant 2/3/4-bit ± QJL`)
//! - `AttentionSink` (StreamingLLM ring buffer w/ optional FP32 Sinks) × (`F32`, `TurboQuant 2/3/4-bit ± QJL`)
//! - `PagedAttentionSink` × (`F32`, `Int8`, `Fp8`, `TurboQuant 2/3/4-bit ± QJL`)
//! - `CascadePrefixPaged` × (`F32`, `Int8`, `Fp8`, `TurboQuant 2/3/4-bit ± QJL`)
//!
//! Supports per-layer [`LayerKvConfig`] (heterogeneous KV heads, asymmetric `qk_head_dim != v_head_dim`,
//! automatic power-of-2 padding for TurboQuant, per-layer `sliding_window`, `logit_softcap`, and `attn_scale`).

use std::borrow::Cow;
use std::collections::{HashMap, VecDeque};

use synop_compute::{
    attention_sink_decode_ex, cascade_merge_lse, cat_dim, compute_head_retrieval_scores,
    flash_attn_varlen, gather_kv_by_head_indices, i32_tensor_from_slice, paged_attention_splitk,
    paged_kv_block_minmax_reset, paged_kv_block_minmax_update, paged_kv_scatter,
    quest_block_sparse_scores, select_obs_window_indices, slice_dim,
    turboquant_flash_attention_ex, turboquant_paged_attention_splitk, turboquant_paged_kv_scatter,
    turboquant_quantize_kv, turboquant_sink_attention_ex, ComputeContext, ComputeError,
    DenseTensor, KvCacheStorageMode, KvPoolKind, ObsWindowSelectParams, PagedAttentionParams,
    TurboQuantConfig, TurboQuantPagedKvBuffers, VarlenFlashAttnParams,
};
use synop_dtype::{ScalarDType, StorageFormat};
use synop_hal::CopyEndpoint;

use crate::core::sched::{ServeError, ServeResult};
use crate::exec::composable_kv::duo_cache::DuoSplitRuntime;
use crate::exec::composable_kv::policy::{
    BlockSparseConfig, DuoHeadProfile, KvPruningPolicy, KvScorePoolMode, SnapKvConfig,
};
use crate::exec::composable_kv::spec::{
    AttentionExecutionMode, KvCompressionCodec, LayerKvConfig, ServingComboSpec,
};

/// Live memory, eviction, and compression telemetry for [`ComposableKvCache`].
#[derive(Clone, Debug)]
pub struct ComposableKvStats {
    pub mode: &'static str,
    pub codec: &'static str,
    pub combo_label: String,
    pub num_layers: usize,
    pub active_sequences: usize,
    pub total_cached_tokens: usize,
    pub total_seen_tokens: usize,
    pub kv_pool_allocated_bytes: usize,
    pub kv_active_used_bytes: usize,
    pub kv_bf16_equiv_used_bytes: usize,
    pub kv_compression_ratio: f64,
    pub sink_tokens_pinned: usize,
    pub window_evictions: usize,
    pub used_blocks: usize,
    pub free_blocks: usize,
    pub sparse_decode_calls: u64,
    pub sparse_candidate_blocks: u64,
    pub sparse_attended_blocks: u64,
}

fn pad_last_dim_if_needed<'a>(
    ctx: &ComputeContext,
    x: &'a DenseTensor,
    target_dim: usize,
) -> ServeResult<Cow<'a, DenseTensor>> {
    let cur = x.dims()[2];
    if cur == target_dim {
        return Ok(Cow::Borrowed(x));
    }
    if cur > target_dim {
        return Err(ServeError::InvalidConfig {
            reason: "tensor last dim exceeds ComposableKvCache layer storage_dim",
        });
    }
    let zeros = DenseTensor::zeros(
        ctx,
        &[x.dims()[0] as i64, x.dims()[1] as i64, (target_dim - cur) as i64],
        x.dtype(),
    )?;
    Ok(Cow::Owned(cat_dim(ctx, &[x, &zeros], 2)?))
}

fn merge_sliding_window(global_win: Option<usize>, layer_win: Option<usize>) -> Option<usize> {
    match (global_win, layer_win) {
        (Some(g), Some(l)) => Some(g.min(l)),
        (Some(g), None) => Some(g),
        (None, Some(l)) => Some(l),
        (None, None) => None,
    }
}

#[allow(clippy::too_many_arguments)]
fn compress_prefill_kv_snapkv(
    ctx: &ComputeContext,
    q_shd: &DenseTensor,
    k_shd: &DenseTensor,
    k_padded: &DenseTensor,
    v_padded: &DenseTensor,
    snap: SnapKvConfig,
    scale: f32,
    logit_softcap: Option<f32>,
) -> ServeResult<(DenseTensor, DenseTensor)> {
    let pool_kind = match snap.pool_mode {
        KvScorePoolMode::Max => KvPoolKind::Max,
        KvScorePoolMode::Avg => KvPoolKind::Avg,
    };
    let kept_idx = select_obs_window_indices(
        ctx,
        q_shd,
        k_shd,
        &ObsWindowSelectParams {
            obs_window: snap.obs_window,
            num_sink_tokens: snap.num_sink_tokens,
            kv_budget: snap.kv_budget,
            pool_kernel: snap.pool_kernel,
            pool_kind,
            scale,
            logit_softcap,
            shared_across_heads: snap.shared_across_heads,
        },
    )?;
    let k_comp = gather_kv_by_head_indices(ctx, k_padded, &kept_idx)?;
    let v_comp = gather_kv_by_head_indices(ctx, v_padded, &kept_idx)?;
    Ok((k_comp, v_comp))
}

struct DuoCalibrationTap {
    obs_window: usize,
    sink_tokens: usize,
    recent_window: usize,
    layer_sums: Vec<Vec<f32>>,
    layer_counts: Vec<usize>,
}

/// Stream-ordered on-device D2D copy of a single physical page (`src_block -> dst_block`)
/// inside a contiguous `[num_blocks, ...]` KV pool tensor with zero host roundtrip.
pub(crate) fn copy_tensor_block_d2d(
    ctx: &ComputeContext,
    tensor: &DenseTensor,
    src_block: i32,
    dst_block: i32,
) -> ServeResult<()> {
    if src_block == dst_block {
        return Ok(());
    }
    if !tensor.is_contiguous() || tensor.rank() == 0 {
        return Err(ServeError::InvalidConfig {
            reason: "paged KV block buffer must be contiguous with rank >= 1",
        });
    }
    let num_blocks = tensor.dims()[0];
    if num_blocks == 0
        || src_block < 0
        || dst_block < 0
        || (src_block as usize) >= num_blocks
        || (dst_block as usize) >= num_blocks
    {
        return Err(ServeError::InvalidPageRange(
            "physical block index out of bounds in D2D block copy",
        ));
    }
    let block_bytes = tensor.byte_len() / num_blocks;
    if block_bytes == 0 {
        return Ok(());
    }
    let src_off = (src_block as usize) * block_bytes;
    let dst_off = (dst_block as usize) * block_bytes;
    ctx.device()
        .copy_async(
            ctx.stream().as_ref(),
            CopyEndpoint::device_buf(tensor.buffer(), src_off),
            CopyEndpoint::device_buf(tensor.buffer(), dst_off),
            block_bytes,
        )
        .map_err(|e| ServeError::Compute(ComputeError::Hal(e)))?;
    Ok(())
}

/// Returns the exact raw byte size of one physical page (`dims[0]` axis) in a contiguous paged pool tensor.
#[inline]
pub(crate) fn tensor_block_bytes(tensor: &DenseTensor) -> ServeResult<usize> {
    if !tensor.is_contiguous() || tensor.rank() == 0 {
        return Err(ServeError::InvalidConfig {
            reason: "paged KV block buffer must be contiguous with rank >= 1",
        });
    }
    let num_blocks = tensor.dims()[0];
    if num_blocks == 0 {
        return Err(ServeError::InvalidPageRange(
            "paged KV pool tensor has zero physical blocks",
        ));
    }
    if tensor.byte_len() % num_blocks != 0 {
        return Err(ServeError::InvalidConfig {
            reason: "paged KV pool tensor byte_len is not divisible by num_blocks",
        });
    }
    Ok(tensor.byte_len() / num_blocks)
}

/// Copies the exact raw bytes of physical block `block_id` from a contiguous `[num_blocks, ...]`
/// device tensor into host RAM via `copy_async`, synchronizing the stream before returning.
pub fn copy_tensor_block_d2h(
    ctx: &ComputeContext,
    tensor: &DenseTensor,
    block_id: usize,
    block_bytes: usize,
) -> ServeResult<Vec<u8>> {
    let expected_bytes = tensor_block_bytes(tensor)?;
    let num_blocks = tensor.dims()[0];
    if block_id >= num_blocks {
        return Err(ServeError::InvalidPageRange(
            "physical block index out of bounds in D2H block copy",
        ));
    }
    if block_bytes != expected_bytes {
        return Err(ServeError::InvalidConfig {
            reason: "block_bytes does not match paged KV pool block byte size",
        });
    }
    if block_bytes == 0 {
        return Ok(Vec::new());
    }
    let src_off = block_id
        .checked_mul(block_bytes)
        .ok_or(ServeError::InvalidPageRange(
            "byte offset overflow in D2H block copy",
        ))?;
    let mut dst = vec![0u8; block_bytes];
    ctx.device()
        .copy_async(
            ctx.stream().as_ref(),
            CopyEndpoint::device_buf(tensor.buffer(), src_off),
            CopyEndpoint::host_slice_mut(&mut dst, false),
            block_bytes,
        )
        .map_err(|e| ServeError::Compute(ComputeError::Hal(e)))?;
    ctx.synchronize()?;
    Ok(dst)
}

/// Uploads exact raw bytes `src` from host RAM into physical block `block_id` of a contiguous
/// `[num_blocks, ...]` device tensor via `copy_async`, synchronizing before returning so `src`
/// may be safely dropped immediately after the call on all device backends.
pub fn copy_tensor_block_h2d(
    ctx: &ComputeContext,
    tensor: &mut DenseTensor,
    block_id: usize,
    block_bytes: usize,
    src: &[u8],
) -> ServeResult<()> {
    let expected_bytes = tensor_block_bytes(tensor)?;
    let num_blocks = tensor.dims()[0];
    if block_id >= num_blocks {
        return Err(ServeError::InvalidPageRange(
            "physical block index out of bounds in H2D block copy",
        ));
    }
    if block_bytes != expected_bytes || src.len() != block_bytes {
        return Err(ServeError::InvalidConfig {
            reason: "H2D source length or block_bytes mismatch for paged KV pool",
        });
    }
    tensor.ensure_mutable(ctx)?;
    if block_bytes == 0 {
        return Ok(());
    }
    let dst_off = block_id
        .checked_mul(block_bytes)
        .ok_or(ServeError::InvalidPageRange(
            "byte offset overflow in H2D block copy",
        ))?;
    ctx.device()
        .copy_async(
            ctx.stream().as_ref(),
            CopyEndpoint::host_slice(src, false),
            CopyEndpoint::device_buf(tensor.buffer(), dst_off),
            block_bytes,
        )
        .map_err(|e| ServeError::Compute(ComputeError::Hal(e)))?;
    ctx.synchronize()?;
    Ok(())
}

/// Downloads a full contiguous tensor's shape, [`StorageFormat`], and raw bytes to host RAM.
pub fn tensor_to_host_bytes(
    ctx: &ComputeContext,
    tensor: &DenseTensor,
) -> ServeResult<(Vec<i64>, StorageFormat, Vec<u8>)> {
    let dims: Vec<i64> = tensor.dims()[..tensor.rank()]
        .iter()
        .map(|&d| d as i64)
        .collect();
    let format = tensor.storage_format();
    let bytes = tensor.to_raw_bytes(ctx)?;
    Ok((dims, format, bytes))
}

/// Reconstructs a device-resident [`DenseTensor`] from host raw bytes, shape, and [`StorageFormat`].
pub fn tensor_from_host_bytes(
    ctx: &ComputeContext,
    dims: &[i64],
    format: StorageFormat,
    bytes: &[u8],
) -> ServeResult<DenseTensor> {
    Ok(DenseTensor::from_raw_bytes(ctx, dims, format, bytes)?)
}

#[derive(Clone, Debug)]
pub(crate) struct HostTensorBlob {
    dims: Vec<i64>,
    format: StorageFormat,
    bytes: Vec<u8>,
}

impl HostTensorBlob {
    fn from_device(ctx: &ComputeContext, tensor: &DenseTensor) -> ServeResult<Self> {
        let (dims, format, bytes) = tensor_to_host_bytes(ctx, tensor)?;
        Ok(Self {
            dims,
            format,
            bytes,
        })
    }

    fn to_device(&self, ctx: &ComputeContext) -> ServeResult<DenseTensor> {
        tensor_from_host_bytes(ctx, &self.dims, self.format, &self.bytes)
    }

    #[inline]
    fn byte_len(&self) -> usize {
        self.bytes.len()
    }
}

#[derive(Clone, Debug)]
pub(crate) struct OffloadedStandardBlock {
    k_bytes: Vec<u8>,
    v_bytes: Vec<u8>,
    k_scale_bytes: Option<Vec<u8>>,
    v_scale_bytes: Option<Vec<u8>>,
}

impl OffloadedStandardBlock {
    fn host_bytes(&self) -> usize {
        self.k_bytes.len()
            + self.v_bytes.len()
            + self.k_scale_bytes.as_ref().map_or(0, Vec::len)
            + self.v_scale_bytes.as_ref().map_or(0, Vec::len)
    }
}

#[derive(Clone, Debug)]
pub(crate) struct OffloadedTurboQuantBlock {
    k_packed: Vec<u8>,
    v_packed: Vec<u8>,
    k_norms: Vec<u8>,
    v_norms: Vec<u8>,
    k_qjl_signs: Option<Vec<u8>>,
    k_qjl_gammas: Option<Vec<u8>>,
}

impl OffloadedTurboQuantBlock {
    fn host_bytes(&self) -> usize {
        self.k_packed.len()
            + self.v_packed.len()
            + self.k_norms.len()
            + self.v_norms.len()
            + self.k_qjl_signs.as_ref().map_or(0, Vec::len)
            + self.k_qjl_gammas.as_ref().map_or(0, Vec::len)
    }
}

#[derive(Clone, Debug)]
pub(crate) enum OffloadedPagedLayer {
    Standard {
        mode: KvCacheStorageMode,
        blocks: Vec<OffloadedStandardBlock>,
        block_bounds: Option<Vec<(Vec<u8>, Vec<u8>)>>,
    },
    TurboQuant {
        config: TurboQuantConfig,
        blocks: Vec<OffloadedTurboQuantBlock>,
        block_bounds: Option<Vec<(Vec<u8>, Vec<u8>)>>,
    },
}

impl OffloadedPagedLayer {
    fn block_count(&self) -> usize {
        match self {
            Self::Standard { blocks, .. } => blocks.len(),
            Self::TurboQuant { blocks, .. } => blocks.len(),
        }
    }

    fn block_bounds(&self) -> Option<&[(Vec<u8>, Vec<u8>)]> {
        match self {
            Self::Standard { block_bounds, .. } | Self::TurboQuant { block_bounds, .. } => {
                block_bounds.as_deref()
            }
        }
    }

    fn host_bytes(&self) -> usize {
        let base: usize = match self {
            Self::Standard { blocks, .. } => blocks.iter().map(OffloadedStandardBlock::host_bytes).sum(),
            Self::TurboQuant { blocks, .. } => {
                blocks.iter().map(OffloadedTurboQuantBlock::host_bytes).sum()
            }
        };
        let bounds_bytes: usize = self
            .block_bounds()
            .map_or(0, |bs| bs.iter().map(|(mn, mx)| mn.len() + mx.len()).sum());
        base + bounds_bytes
    }
}

/// Per-layer physical block key bounding boxes (`[num_blocks, H_kv, D]`, F32)
/// supporting Dynamic Block-Sparse PagedAttention (Quest/NSA/DSA).
pub(crate) struct PagedBlockBounds {
    pub(crate) k_block_min: DenseTensor,
    pub(crate) k_block_max: DenseTensor,
}

impl PagedBlockBounds {
    pub(crate) fn allocate_sentinel(
        ctx: &ComputeContext,
        num_blocks: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) -> ServeResult<Self> {
        let shape = [num_blocks as i64, num_kv_heads as i64, head_dim as i64];
        let mut k_block_min = DenseTensor::zeros(ctx, &shape, ScalarDType::F32)?;
        let mut k_block_max = DenseTensor::zeros(ctx, &shape, ScalarDType::F32)?;
        if num_blocks > 0 {
            let all_ids: Vec<i32> = (0..num_blocks as i32).collect();
            let id_t = i32_tensor_from_slice(ctx, &[all_ids.len() as i64], &all_ids)?;
            paged_kv_block_minmax_reset(ctx, &id_t, &mut k_block_min, &mut k_block_max)?;
        }
        Ok(Self {
            k_block_min,
            k_block_max,
        })
    }

    #[inline]
    pub(crate) fn total_bytes(&self) -> usize {
        self.k_block_min.byte_len() + self.k_block_max.byte_len()
    }

    pub(crate) fn reset_blocks(
        &mut self,
        ctx: &ComputeContext,
        block_ids: &[i32],
    ) -> ServeResult<()> {
        if block_ids.is_empty() {
            return Ok(());
        }
        let id_t = i32_tensor_from_slice(ctx, &[block_ids.len() as i64], block_ids)?;
        paged_kv_block_minmax_reset(ctx, &id_t, &mut self.k_block_min, &mut self.k_block_max)?;
        Ok(())
    }

    pub(crate) fn update(
        &mut self,
        ctx: &ComputeContext,
        k_new: &DenseTensor,
        slot_mapping: &DenseTensor,
        block_size: usize,
    ) -> ServeResult<()> {
        let k_f32: Cow<'_, DenseTensor> = if k_new.dtype() == ScalarDType::F32 {
            Cow::Borrowed(k_new)
        } else {
            Cow::Owned(k_new.cast(ctx, ScalarDType::F32)?)
        };
        paged_kv_block_minmax_update(
            ctx,
            k_f32.as_ref(),
            slot_mapping,
            block_size,
            &mut self.k_block_min,
            &mut self.k_block_max,
        )?;
        Ok(())
    }

    pub(crate) fn copy_block(
        &self,
        ctx: &ComputeContext,
        src_block: i32,
        dst_block: i32,
    ) -> ServeResult<()> {
        copy_tensor_block_d2d(ctx, &self.k_block_min, src_block, dst_block)?;
        copy_tensor_block_d2d(ctx, &self.k_block_max, src_block, dst_block)?;
        Ok(())
    }

    pub(crate) fn offload_blocks(
        &self,
        ctx: &ComputeContext,
        block_table: &[i32],
    ) -> ServeResult<Vec<(Vec<u8>, Vec<u8>)>> {
        let min_blk = tensor_block_bytes(&self.k_block_min)?;
        let max_blk = tensor_block_bytes(&self.k_block_max)?;
        let mut out = Vec::with_capacity(block_table.len());
        for &bid in block_table {
            if bid < 0 {
                return Err(ServeError::InvalidPageRange(
                    "negative physical block index in block bounds D2H offload",
                ));
            }
            let b = bid as usize;
            out.push((
                copy_tensor_block_d2h(ctx, &self.k_block_min, b, min_blk)?,
                copy_tensor_block_d2h(ctx, &self.k_block_max, b, max_blk)?,
            ));
        }
        Ok(out)
    }

    pub(crate) fn validate_offloaded(
        &self,
        off_bounds: &[(Vec<u8>, Vec<u8>)],
        expected_blocks: usize,
    ) -> ServeResult<()> {
        if off_bounds.len() != expected_blocks {
            return Err(ServeError::InvalidConfig {
                reason: "offloaded block bounds count mismatch on restore",
            });
        }
        let min_blk = tensor_block_bytes(&self.k_block_min)?;
        let max_blk = tensor_block_bytes(&self.k_block_max)?;
        for (mn, mx) in off_bounds {
            if mn.len() != min_blk || mx.len() != max_blk {
                return Err(ServeError::InvalidConfig {
                    reason: "offloaded block bounds byte size mismatch on restore",
                });
            }
        }
        Ok(())
    }

    pub(crate) fn upload_blocks(
        &mut self,
        ctx: &ComputeContext,
        dst_blocks: &[i32],
        off_bounds: &[(Vec<u8>, Vec<u8>)],
    ) -> ServeResult<()> {
        let min_blk = tensor_block_bytes(&self.k_block_min)?;
        let max_blk = tensor_block_bytes(&self.k_block_max)?;
        for (&dst_bid, (mn, mx)) in dst_blocks.iter().zip(off_bounds.iter()) {
            if dst_bid < 0 {
                return Err(ServeError::InvalidPageRange(
                    "negative physical block index in block bounds H2D restore",
                ));
            }
            let b = dst_bid as usize;
            copy_tensor_block_h2d(ctx, &mut self.k_block_min, b, min_blk, mn)?;
            copy_tensor_block_h2d(ctx, &mut self.k_block_max, b, max_blk, mx)?;
        }
        Ok(())
    }
}

/// Selects `[0..sink_n] ++ top_k_sorted(sink_n..local_start) ++ [local_start..n_blks]`
/// using head-centered max bounding-box scores across KV heads.
///
/// Returns `(selected_physical_blocks, selected_ctx_len)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn select_sparse_blocks_for_seq(
    block_table: &[i32],
    ctx_len: usize,
    block_size: usize,
    scores: &[f32],
    bi: usize,
    h_kv: usize,
    max_blocks: usize,
    bs_cfg: BlockSparseConfig,
) -> (Vec<i32>, usize) {
    let n_blks = block_table.len();
    if n_blks < bs_cfg.effective_min_blocks() || ctx_len == 0 {
        return (block_table.to_vec(), ctx_len);
    }
    let sink_n = bs_cfg.sink_blocks.min(n_blks);
    let local_start = n_blks.saturating_sub(bs_cfg.local_blocks).max(sink_n);
    let mid_len = local_start.saturating_sub(sink_n);

    let mut means = vec![0.0f32; h_kv];
    for (hkv, mean_slot) in means.iter_mut().enumerate() {
        let base = (bi * h_kv + hkv) * max_blocks;
        let mut sum = 0.0f64;
        let mut cnt = 0usize;
        for j in sink_n..local_start {
            let s = scores[base + j];
            if s.is_finite() && s < 1.0e29 && s > -1.0e29 {
                sum += s as f64;
                cnt += 1;
            }
        }
        if cnt > 0 {
            *mean_slot = (sum / (cnt as f64)) as f32;
        }
    }

    let mut mid_scored: Vec<(f32, usize)> = Vec::with_capacity(mid_len);
    for j in sink_n..local_start {
        let mut agg = f32::NEG_INFINITY;
        for (hkv, &mean_h) in means.iter().enumerate() {
            let s = scores[(bi * h_kv + hkv) * max_blocks + j];
            let centered = if s >= 1.0e29 {
                1.0e30f32
            } else if s.is_finite() {
                s - mean_h
            } else {
                f32::NEG_INFINITY
            };
            if centered > agg {
                agg = centered;
            }
        }
        mid_scored.push((agg, j));
    }

    let take_k = bs_cfg.top_k_blocks.min(mid_scored.len());
    mid_scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let mut chosen_mid: Vec<usize> = mid_scored
        .into_iter()
        .take(take_k)
        .map(|(_, j)| j)
        .collect();
    chosen_mid.sort_unstable();

    let local_n = n_blks - local_start;
    let mut sel_blocks = Vec::with_capacity(sink_n + chosen_mid.len() + local_n);
    sel_blocks.extend_from_slice(&block_table[..sink_n]);
    for j in chosen_mid {
        sel_blocks.push(block_table[j]);
    }
    sel_blocks.extend_from_slice(&block_table[local_start..n_blks]);

    let tail_occ = ((ctx_len - 1) % block_size) + 1;
    let sel_ctx_len = (sel_blocks.len() - 1) * block_size + tail_occ;
    (sel_blocks, sel_ctx_len)
}

#[derive(Clone, Debug)]
pub(crate) struct OffloadedLinearLayer {
    k_sink: Option<HostTensorBlob>,
    v_sink: Option<HostTensorBlob>,
    k_win: Option<HostTensorBlob>,
    v_win: Option<HostTensorBlob>,
    evictions: usize,
}

impl OffloadedLinearLayer {
    fn host_bytes(&self) -> usize {
        self.k_sink.as_ref().map_or(0, HostTensorBlob::byte_len)
            + self.v_sink.as_ref().map_or(0, HostTensorBlob::byte_len)
            + self.k_win.as_ref().map_or(0, HostTensorBlob::byte_len)
            + self.v_win.as_ref().map_or(0, HostTensorBlob::byte_len)
    }
}

#[derive(Clone, Debug)]
pub(crate) enum OffloadedKvPayload {
    Paged {
        codec: KvCompressionCodec,
        block_size: usize,
        layer_kv_lens: Vec<usize>,
        layer_evictions: Vec<usize>,
        seen_len: usize,
        layers: Vec<OffloadedPagedLayer>,
    },
    Linear {
        codec: KvCompressionCodec,
        layer_kv_lens: Vec<usize>,
        layer_evictions: Vec<usize>,
        seen_len: usize,
        layers: Vec<OffloadedLinearLayer>,
    },
    DuoSplit {
        seen_len: usize,
        cached_tokens: usize,
        ret: Option<Box<OffloadedKvSequence>>,
        str_c: Option<Box<OffloadedKvSequence>>,
    },
}

/// Host-RAM snapshot of a preempted sequence's complete KV state across all layers, layouts,
/// and compression codecs for bit-exact H2D restoration.
#[derive(Clone, Debug)]
pub struct OffloadedKvSequence {
    pub(crate) payload: OffloadedKvPayload,
}

impl OffloadedKvSequence {
    /// Total raw KV payload bytes held in host RAM.
    pub fn host_bytes(&self) -> usize {
        match &self.payload {
            OffloadedKvPayload::Paged { layers, .. } => {
                layers.iter().map(OffloadedPagedLayer::host_bytes).sum()
            }
            OffloadedKvPayload::Linear { layers, .. } => {
                layers.iter().map(OffloadedLinearLayer::host_bytes).sum()
            }
            OffloadedKvPayload::DuoSplit { ret, str_c, .. } => {
                ret.as_ref().map_or(0, |r| r.host_bytes())
                    + str_c.as_ref().map_or(0, |s| s.host_bytes())
            }
        }
    }

    /// Total logical tokens seen by this sequence prior to offload (including evicted tokens).
    pub fn seen_len(&self) -> usize {
        match &self.payload {
            OffloadedKvPayload::Paged { seen_len, .. }
            | OffloadedKvPayload::Linear { seen_len, .. }
            | OffloadedKvPayload::DuoSplit { seen_len, .. } => *seen_len,
        }
    }

    /// Number of active cached tokens in layer 0 (matching [`ComposableKvCache::kv_seq_len`]).
    pub fn cached_tokens(&self) -> usize {
        match &self.payload {
            OffloadedKvPayload::Paged { layer_kv_lens, .. }
            | OffloadedKvPayload::Linear { layer_kv_lens, .. } => {
                layer_kv_lens.first().copied().unwrap_or(0)
            }
            OffloadedKvPayload::DuoSplit { cached_tokens, .. } => *cached_tokens,
        }
    }
}

struct StandardPagedPool {
    mode: KvCacheStorageMode,
    k_cache: DenseTensor,
    v_cache: DenseTensor,
    k_scales: Option<DenseTensor>,
    v_scales: Option<DenseTensor>,
    num_blocks: usize,
    block_size: usize,
    num_kv_heads: usize,
    head_dim: usize,
}

enum PagedPoolStorage {
    Standard(Box<StandardPagedPool>),
    TurboQuant(Box<TurboQuantPagedKvBuffers>),
}

struct PagedPoolLayer {
    storage: PagedPoolStorage,
    free_blocks: VecDeque<i32>,
    total_blocks: usize,
    block_size: usize,
    num_kv_heads: usize,
    head_dim: usize,
    block_bounds: Option<PagedBlockBounds>,
}

impl PagedPoolLayer {
    fn allocate(
        ctx: &ComputeContext,
        codec: KvCompressionCodec,
        layer_idx: usize,
        num_blocks: usize,
        block_size: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) -> ServeResult<Self> {
        let free_blocks: VecDeque<i32> = (0..num_blocks as i32).collect();
        if let Some(tq_cfg) = codec.turboquant_config(layer_idx) {
            let bufs = TurboQuantPagedKvBuffers::allocate(
                ctx,
                num_blocks,
                block_size,
                num_kv_heads,
                head_dim,
                tq_cfg,
            )?;
            return Ok(Self {
                storage: PagedPoolStorage::TurboQuant(Box::new(bufs)),
                free_blocks,
                total_blocks: num_blocks,
                block_size,
                num_kv_heads,
                head_dim,
                block_bounds: None,
            });
        }
        let (storage_mode, elem_dtype, needs_scales) = match codec {
            KvCompressionCodec::F32 => (KvCacheStorageMode::F32, ScalarDType::F32, false),
            KvCompressionCodec::Int8PerToken => {
                (KvCacheStorageMode::Int8PerToken, ScalarDType::U8, true)
            }
            KvCompressionCodec::Fp8E4M3PerToken => {
                (KvCacheStorageMode::Fp8E4M3PerToken, ScalarDType::U8, true)
            }
            _ => unreachable!(),
        };
        let shape = [
            num_blocks as i64,
            block_size as i64,
            num_kv_heads as i64,
            head_dim as i64,
        ];
        let k_cache = DenseTensor::zeros(ctx, &shape, elem_dtype)?;
        let v_cache = DenseTensor::zeros(ctx, &shape, elem_dtype)?;
        let (k_scales, v_scales) = if needs_scales {
            let s_shape = [num_blocks as i64, block_size as i64, num_kv_heads as i64];
            (
                Some(DenseTensor::zeros(ctx, &s_shape, ScalarDType::F32)?),
                Some(DenseTensor::zeros(ctx, &s_shape, ScalarDType::F32)?),
            )
        } else {
            (None, None)
        };
        Ok(Self {
            storage: PagedPoolStorage::Standard(Box::new(StandardPagedPool {
                mode: storage_mode,
                k_cache,
                v_cache,
                k_scales,
                v_scales,
                num_blocks,
                block_size,
                num_kv_heads,
                head_dim,
            })),
            free_blocks,
            total_blocks: num_blocks,
            block_size,
            num_kv_heads,
            head_dim,
            block_bounds: None,
        })
    }

    fn ensure_block_bounds(&mut self, ctx: &ComputeContext) -> ServeResult<()> {
        if self.block_bounds.is_none() {
            self.block_bounds = Some(PagedBlockBounds::allocate_sentinel(
                ctx,
                self.total_blocks,
                self.num_kv_heads,
                self.head_dim,
            )?);
        }
        Ok(())
    }

    fn reset_block_bounds(&mut self, ctx: &ComputeContext, block_ids: &[i32]) -> ServeResult<()> {
        if block_ids.is_empty() {
            return Ok(());
        }
        if let Some(bounds) = self.block_bounds.as_mut() {
            bounds.reset_blocks(ctx, block_ids)?;
        }
        Ok(())
    }

    #[inline]
    fn used_blocks(&self) -> usize {
        self.total_blocks.saturating_sub(self.free_blocks.len())
    }

    #[inline]
    fn free_block_count(&self) -> usize {
        self.free_blocks.len()
    }

    fn total_bytes(&self) -> usize {
        let base = match &self.storage {
            PagedPoolStorage::TurboQuant(tq) => tq.total_bytes(),
            PagedPoolStorage::Standard(std_pool) => {
                let StandardPagedPool {
                    mode,
                    num_blocks,
                    block_size,
                    num_kv_heads,
                    head_dim,
                    ..
                } = std_pool.as_ref();
                let slots = num_blocks * block_size * num_kv_heads;
                match mode {
                    KvCacheStorageMode::F32 => slots * head_dim * 4 * 2,
                    KvCacheStorageMode::Int8PerToken | KvCacheStorageMode::Fp8E4M3PerToken => {
                        slots * (head_dim + 4) * 2
                    }
                }
            }
        };
        base + self.block_bounds.as_ref().map_or(0, PagedBlockBounds::total_bytes)
    }

    fn scatter(
        &mut self,
        ctx: &ComputeContext,
        k_new: &DenseTensor,
        v_new: &DenseTensor,
        slot_mapping: &DenseTensor,
    ) -> ServeResult<()> {
        match &mut self.storage {
            PagedPoolStorage::TurboQuant(tq) => {
                let cfg = tq.config;
                turboquant_paged_kv_scatter(
                    ctx,
                    k_new,
                    v_new,
                    slot_mapping,
                    &mut tq.k_packed,
                    &mut tq.v_packed,
                    &mut tq.k_norms,
                    &mut tq.v_norms,
                    tq.k_qjl_signs.as_mut(),
                    tq.k_qjl_gammas.as_mut(),
                    &cfg,
                )?;
            }
            PagedPoolStorage::Standard(std_pool) => {
                let StandardPagedPool {
                    mode,
                    k_cache,
                    v_cache,
                    k_scales,
                    v_scales,
                    ..
                } = std_pool.as_mut();
                paged_kv_scatter(
                    ctx,
                    k_new,
                    v_new,
                    slot_mapping,
                    k_cache,
                    v_cache,
                    k_scales.as_mut(),
                    v_scales.as_mut(),
                    *mode,
                )?;
            }
        }
        if let Some(bounds) = self.block_bounds.as_mut() {
            bounds.update(ctx, k_new, slot_mapping, self.block_size)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn attend(
        &self,
        ctx: &ComputeContext,
        q: &DenseTensor,
        block_tables: &DenseTensor,
        context_lens: &DenseTensor,
        num_splits: usize,
        scale: f32,
        sliding_window: Option<usize>,
        num_sink_tokens: usize,
        logit_softcap: Option<f32>,
    ) -> ServeResult<(DenseTensor, DenseTensor)> {
        let params = PagedAttentionParams {
            scale,
            num_splits: num_splits.max(1),
            kv_mode: KvCacheStorageMode::F32,
            sliding_window,
            num_sink_tokens,
            logit_softcap,
        };
        match &self.storage {
            PagedPoolStorage::TurboQuant(tq) => Ok(turboquant_paged_attention_splitk(
                ctx,
                q,
                &tq.k_packed,
                &tq.v_packed,
                &tq.k_norms,
                &tq.v_norms,
                tq.k_qjl_signs.as_ref(),
                tq.k_qjl_gammas.as_ref(),
                block_tables,
                context_lens,
                &params,
                &tq.config,
            )?),
            PagedPoolStorage::Standard(std_pool) => {
                let StandardPagedPool {
                    mode,
                    k_cache,
                    v_cache,
                    k_scales,
                    v_scales,
                    ..
                } = std_pool.as_ref();
                let mut p = params;
                p.kv_mode = *mode;
                Ok(paged_attention_splitk(
                    ctx,
                    q,
                    k_cache,
                    v_cache,
                    k_scales.as_ref(),
                    v_scales.as_ref(),
                    block_tables,
                    context_lens,
                    &p,
                )?)
            }
        }
    }

    fn copy_block(&self, ctx: &ComputeContext, src_block: i32, dst_block: i32) -> ServeResult<()> {
        match &self.storage {
            PagedPoolStorage::TurboQuant(tq) => {
                copy_tensor_block_d2d(ctx, &tq.k_packed, src_block, dst_block)?;
                copy_tensor_block_d2d(ctx, &tq.v_packed, src_block, dst_block)?;
                copy_tensor_block_d2d(ctx, &tq.k_norms, src_block, dst_block)?;
                copy_tensor_block_d2d(ctx, &tq.v_norms, src_block, dst_block)?;
                if let Some(s) = &tq.k_qjl_signs {
                    copy_tensor_block_d2d(ctx, s, src_block, dst_block)?;
                }
                if let Some(g) = &tq.k_qjl_gammas {
                    copy_tensor_block_d2d(ctx, g, src_block, dst_block)?;
                }
            }
            PagedPoolStorage::Standard(std_pool) => {
                let StandardPagedPool {
                    k_cache,
                    v_cache,
                    k_scales,
                    v_scales,
                    ..
                } = std_pool.as_ref();
                copy_tensor_block_d2d(ctx, k_cache, src_block, dst_block)?;
                copy_tensor_block_d2d(ctx, v_cache, src_block, dst_block)?;
                if let Some(ks) = k_scales {
                    copy_tensor_block_d2d(ctx, ks, src_block, dst_block)?;
                }
                if let Some(vs) = v_scales {
                    copy_tensor_block_d2d(ctx, vs, src_block, dst_block)?;
                }
            }
        }
        if let Some(bounds) = &self.block_bounds {
            bounds.copy_block(ctx, src_block, dst_block)?;
        }
        Ok(())
    }

    fn offload_blocks(
        &self,
        ctx: &ComputeContext,
        block_table: &[i32],
    ) -> ServeResult<OffloadedPagedLayer> {
        let block_bounds = self
            .block_bounds
            .as_ref()
            .map(|b| b.offload_blocks(ctx, block_table))
            .transpose()?;
        match &self.storage {
            PagedPoolStorage::Standard(std_pool) => {
                let StandardPagedPool {
                    mode,
                    k_cache,
                    v_cache,
                    k_scales,
                    v_scales,
                    ..
                } = std_pool.as_ref();
                let k_blk = tensor_block_bytes(k_cache)?;
                let v_blk = tensor_block_bytes(v_cache)?;
                let ks_blk = k_scales.as_ref().map(tensor_block_bytes).transpose()?;
                let vs_blk = v_scales.as_ref().map(tensor_block_bytes).transpose()?;
                let mut blocks = Vec::with_capacity(block_table.len());
                for &bid in block_table {
                    if bid < 0 {
                        return Err(ServeError::InvalidPageRange(
                            "negative physical block index in D2H offload",
                        ));
                    }
                    let b = bid as usize;
                    let k_bytes = copy_tensor_block_d2h(ctx, k_cache, b, k_blk)?;
                    let v_bytes = copy_tensor_block_d2h(ctx, v_cache, b, v_blk)?;
                    let k_scale_bytes = match (k_scales.as_ref(), ks_blk) {
                        (Some(ks), Some(sz)) => Some(copy_tensor_block_d2h(ctx, ks, b, sz)?),
                        _ => None,
                    };
                    let v_scale_bytes = match (v_scales.as_ref(), vs_blk) {
                        (Some(vs), Some(sz)) => Some(copy_tensor_block_d2h(ctx, vs, b, sz)?),
                        _ => None,
                    };
                    blocks.push(OffloadedStandardBlock {
                        k_bytes,
                        v_bytes,
                        k_scale_bytes,
                        v_scale_bytes,
                    });
                }
                Ok(OffloadedPagedLayer::Standard {
                    mode: *mode,
                    blocks,
                    block_bounds,
                })
            }
            PagedPoolStorage::TurboQuant(tq) => {
                let kp_blk = tensor_block_bytes(&tq.k_packed)?;
                let vp_blk = tensor_block_bytes(&tq.v_packed)?;
                let kn_blk = tensor_block_bytes(&tq.k_norms)?;
                let vn_blk = tensor_block_bytes(&tq.v_norms)?;
                let qs_blk = tq.k_qjl_signs.as_ref().map(tensor_block_bytes).transpose()?;
                let qg_blk = tq
                    .k_qjl_gammas
                    .as_ref()
                    .map(tensor_block_bytes)
                    .transpose()?;
                let mut blocks = Vec::with_capacity(block_table.len());
                for &bid in block_table {
                    if bid < 0 {
                        return Err(ServeError::InvalidPageRange(
                            "negative physical block index in TurboQuant D2H offload",
                        ));
                    }
                    let b = bid as usize;
                    let k_packed = copy_tensor_block_d2h(ctx, &tq.k_packed, b, kp_blk)?;
                    let v_packed = copy_tensor_block_d2h(ctx, &tq.v_packed, b, vp_blk)?;
                    let k_norms = copy_tensor_block_d2h(ctx, &tq.k_norms, b, kn_blk)?;
                    let v_norms = copy_tensor_block_d2h(ctx, &tq.v_norms, b, vn_blk)?;
                    let k_qjl_signs = match (tq.k_qjl_signs.as_ref(), qs_blk) {
                        (Some(s), Some(sz)) => Some(copy_tensor_block_d2h(ctx, s, b, sz)?),
                        _ => None,
                    };
                    let k_qjl_gammas = match (tq.k_qjl_gammas.as_ref(), qg_blk) {
                        (Some(g), Some(sz)) => Some(copy_tensor_block_d2h(ctx, g, b, sz)?),
                        _ => None,
                    };
                    blocks.push(OffloadedTurboQuantBlock {
                        k_packed,
                        v_packed,
                        k_norms,
                        v_norms,
                        k_qjl_signs,
                        k_qjl_gammas,
                    });
                }
                Ok(OffloadedPagedLayer::TurboQuant {
                    config: tq.config,
                    blocks,
                    block_bounds,
                })
            }
        }
    }

    fn validate_offloaded_layer(&self, offloaded: &OffloadedPagedLayer) -> ServeResult<()> {
        match (&self.storage, offloaded) {
            (
                PagedPoolStorage::Standard(std_pool),
                OffloadedPagedLayer::Standard {
                    mode: off_mode,
                    blocks,
                    ..
                },
            ) => {
                let StandardPagedPool {
                    mode,
                    k_cache,
                    v_cache,
                    k_scales,
                    v_scales,
                    ..
                } = std_pool.as_ref();
                if off_mode != mode {
                    return Err(ServeError::InvalidConfig {
                        reason: "offloaded KV storage mode mismatch on restore",
                    });
                }
                let k_blk = tensor_block_bytes(k_cache)?;
                let v_blk = tensor_block_bytes(v_cache)?;
                let ks_blk = k_scales.as_ref().map(tensor_block_bytes).transpose()?;
                let vs_blk = v_scales.as_ref().map(tensor_block_bytes).transpose()?;
                for blk in blocks {
                    if blk.k_bytes.len() != k_blk
                        || blk.v_bytes.len() != v_blk
                        || blk.k_scale_bytes.as_ref().map(Vec::len) != ks_blk
                        || blk.v_scale_bytes.as_ref().map(Vec::len) != vs_blk
                    {
                        return Err(ServeError::InvalidConfig {
                            reason: "offloaded standard KV block byte size mismatch on restore",
                        });
                    }
                }
            }
            (
                PagedPoolStorage::TurboQuant(tq),
                OffloadedPagedLayer::TurboQuant { config, blocks, .. },
            ) => {
                if *config != tq.config {
                    return Err(ServeError::InvalidConfig {
                        reason: "offloaded TurboQuant config mismatch on restore",
                    });
                }
                let kp_blk = tensor_block_bytes(&tq.k_packed)?;
                let vp_blk = tensor_block_bytes(&tq.v_packed)?;
                let kn_blk = tensor_block_bytes(&tq.k_norms)?;
                let vn_blk = tensor_block_bytes(&tq.v_norms)?;
                let qs_blk = tq.k_qjl_signs.as_ref().map(tensor_block_bytes).transpose()?;
                let qg_blk = tq
                    .k_qjl_gammas
                    .as_ref()
                    .map(tensor_block_bytes)
                    .transpose()?;
                for blk in blocks {
                    if blk.k_packed.len() != kp_blk
                        || blk.v_packed.len() != vp_blk
                        || blk.k_norms.len() != kn_blk
                        || blk.v_norms.len() != vn_blk
                        || blk.k_qjl_signs.as_ref().map(Vec::len) != qs_blk
                        || blk.k_qjl_gammas.as_ref().map(Vec::len) != qg_blk
                    {
                        return Err(ServeError::InvalidConfig {
                            reason: "offloaded TurboQuant block byte size mismatch on restore",
                        });
                    }
                }
            }
            _ => {
                return Err(ServeError::InvalidConfig {
                    reason: "offloaded KV storage layout variant mismatch on restore",
                });
            }
        }
        if let (Some(bounds), Some(off_b)) = (self.block_bounds.as_ref(), offloaded.block_bounds())
        {
            bounds.validate_offloaded(off_b, offloaded.block_count())?;
        }
        Ok(())
    }

    fn upload_offloaded_blocks(
        &mut self,
        ctx: &ComputeContext,
        dst_blocks: &[i32],
        offloaded: &OffloadedPagedLayer,
    ) -> ServeResult<()> {
        match (&mut self.storage, offloaded) {
            (
                PagedPoolStorage::Standard(std_pool),
                OffloadedPagedLayer::Standard { blocks, .. },
            ) => {
                let StandardPagedPool {
                    k_cache,
                    v_cache,
                    k_scales,
                    v_scales,
                    ..
                } = std_pool.as_mut();
                let k_blk = tensor_block_bytes(k_cache)?;
                let v_blk = tensor_block_bytes(v_cache)?;
                let ks_blk = k_scales.as_ref().map(tensor_block_bytes).transpose()?;
                let vs_blk = v_scales.as_ref().map(tensor_block_bytes).transpose()?;
                for (&dst_bid, blk) in dst_blocks.iter().zip(blocks.iter()) {
                    if dst_bid < 0 {
                        return Err(ServeError::InvalidPageRange(
                            "negative physical block index in H2D restore",
                        ));
                    }
                    let b = dst_bid as usize;
                    copy_tensor_block_h2d(ctx, k_cache, b, k_blk, &blk.k_bytes)?;
                    copy_tensor_block_h2d(ctx, v_cache, b, v_blk, &blk.v_bytes)?;
                    if let (Some(ks), Some(sz), Some(src)) =
                        (k_scales.as_mut(), ks_blk, blk.k_scale_bytes.as_deref())
                    {
                        copy_tensor_block_h2d(ctx, ks, b, sz, src)?;
                    }
                    if let (Some(vs), Some(sz), Some(src)) =
                        (v_scales.as_mut(), vs_blk, blk.v_scale_bytes.as_deref())
                    {
                        copy_tensor_block_h2d(ctx, vs, b, sz, src)?;
                    }
                }
            }
            (
                PagedPoolStorage::TurboQuant(tq),
                OffloadedPagedLayer::TurboQuant { blocks, .. },
            ) => {
                let kp_blk = tensor_block_bytes(&tq.k_packed)?;
                let vp_blk = tensor_block_bytes(&tq.v_packed)?;
                let kn_blk = tensor_block_bytes(&tq.k_norms)?;
                let vn_blk = tensor_block_bytes(&tq.v_norms)?;
                let qs_blk = tq.k_qjl_signs.as_ref().map(tensor_block_bytes).transpose()?;
                let qg_blk = tq
                    .k_qjl_gammas
                    .as_ref()
                    .map(tensor_block_bytes)
                    .transpose()?;
                for (&dst_bid, blk) in dst_blocks.iter().zip(blocks.iter()) {
                    if dst_bid < 0 {
                        return Err(ServeError::InvalidPageRange(
                            "negative physical block index in TurboQuant H2D restore",
                        ));
                    }
                    let b = dst_bid as usize;
                    copy_tensor_block_h2d(ctx, &mut tq.k_packed, b, kp_blk, &blk.k_packed)?;
                    copy_tensor_block_h2d(ctx, &mut tq.v_packed, b, vp_blk, &blk.v_packed)?;
                    copy_tensor_block_h2d(ctx, &mut tq.k_norms, b, kn_blk, &blk.k_norms)?;
                    copy_tensor_block_h2d(ctx, &mut tq.v_norms, b, vn_blk, &blk.v_norms)?;
                    if let (Some(s), Some(sz), Some(src)) = (
                        tq.k_qjl_signs.as_mut(),
                        qs_blk,
                        blk.k_qjl_signs.as_deref(),
                    ) {
                        copy_tensor_block_h2d(ctx, s, b, sz, src)?;
                    }
                    if let (Some(g), Some(sz), Some(src)) = (
                        tq.k_qjl_gammas.as_mut(),
                        qg_blk,
                        blk.k_qjl_gammas.as_deref(),
                    ) {
                        copy_tensor_block_h2d(ctx, g, b, sz, src)?;
                    }
                }
            }
            _ => {
                return Err(ServeError::InvalidConfig {
                    reason: "offloaded KV storage layout variant mismatch during H2D upload",
                });
            }
        }
        if let Some(bounds) = self.block_bounds.as_mut() {
            if let Some(off_b) = offloaded.block_bounds() {
                bounds.upload_blocks(ctx, dst_blocks, off_b)?;
            } else {
                // Restoring an offload captured without bounds into a sparse-enabled pool:
                // reset allocated blocks to unindexed sentinel (+MAX/-MAX) so they safely attend.
                bounds.reset_blocks(ctx, dst_blocks)?;
            }
        }
        Ok(())
    }
}

/// Per-sequence, per-layer contiguous KV buffer used by `FlashAttention` and `AttentionSink` modes.
#[derive(Clone, Default)]
struct SeqLayerLinearKv {
    k_sink: Option<DenseTensor>,
    v_sink: Option<DenseTensor>,
    k_win: Option<DenseTensor>,
    v_win: Option<DenseTensor>,
    evictions: usize,
}

impl SeqLayerLinearKv {
    fn sink_len(&self) -> usize {
        self.k_sink.as_ref().map_or(0, |t| t.dims()[0])
    }
    fn win_len(&self) -> usize {
        self.k_win.as_ref().map_or(0, |t| t.dims()[0])
    }
}

struct SeqMeta {
    layer_block_tables: Vec<Vec<i32>>,
    layer_kv_lens: Vec<usize>,
    layer_pending_slots: Vec<Vec<i32>>,
    layer_pending_start_lens: Vec<usize>,
    layer_evictions: Vec<usize>,
    seen_len: usize,
    linear_layers: Vec<SeqLayerLinearKv>,
}

/// Unified model-agnostic KV manager supporting all orthogonal `(AttentionExecutionMode, KvCompressionCodec)` pairs,
/// heterogeneous per-layer [`LayerKvConfig`]s, per-layer independent physical page pools, zero-copy
/// `PagedAttentionSink` physical page eviction, and [`KvPruningPolicy`] hooks.
pub struct ComposableKvCache {
    pub spec: ServingComboSpec,
    pub num_layers: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub physical_evict: bool,
    pub evict_rollback_margin_blocks: usize,
    pub chunked_two_stage_threshold: usize,
    pub pruning_policy: KvPruningPolicy,
    block_sparse: Option<BlockSparseConfig>,
    sparse_decode_calls: u64,
    sparse_candidate_blocks: u64,
    sparse_attended_blocks: u64,
    layer_configs: Vec<LayerKvConfig>,
    layer_storage_dims: Vec<usize>,
    paged_pools: Vec<PagedPoolLayer>,
    total_blocks: usize,
    block_size: usize,
    num_splits: usize,
    num_sink_tokens: usize,
    window_size: Option<usize>,
    fp32_sinks: bool,
    sequences: HashMap<u64, SeqMeta>,
    duo_cal: Option<DuoCalibrationTap>,
    duo_runtime: Option<Box<DuoSplitRuntime>>,
}

impl ComposableKvCache {
    /// Allocates a uniform multi-layer composable KV cache matching `spec`.
    pub fn new(
        ctx: &ComputeContext,
        spec: ServingComboSpec,
        num_layers: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) -> ServeResult<Self> {
        let cfgs = vec![LayerKvConfig::uniform(num_kv_heads, head_dim); num_layers];
        Self::new_with_layer_configs(ctx, spec, &cfgs)
    }

    /// Allocates a heterogeneous multi-layer composable KV cache matching `spec` and per-layer `layer_configs`.
    pub fn new_with_layer_configs(
        ctx: &ComputeContext,
        spec: ServingComboSpec,
        layer_configs: &[LayerKvConfig],
    ) -> ServeResult<Self> {
        spec.validate()?;
        let num_layers = layer_configs.len();
        let mut layer_storage_dims = Vec::with_capacity(num_layers);
        for cfg in layer_configs {
            let max_d = cfg.qk_head_dim.max(cfg.v_head_dim);
            if max_d == 0 || max_d > 512 {
                return Err(ServeError::InvalidConfig {
                    reason: "LayerKvConfig head dims must be in 1..=512",
                });
            }
            if cfg.num_kv_heads == 0 {
                return Err(ServeError::InvalidConfig {
                    reason: "LayerKvConfig num_kv_heads must be > 0",
                });
            }
            let storage_d = if spec.codec.is_turboquant() {
                max_d.next_power_of_two().clamp(16, 512)
            } else {
                max_d
            };
            layer_storage_dims.push(storage_d);
        }

        let (block_size, total_blocks, num_splits, num_sink_tokens, window_size, fp32_sinks) =
            match spec.mode {
                AttentionExecutionMode::FlashAttention => (1, 0, 1, 0, None, false),
                AttentionExecutionMode::PagedAttention {
                    block_size,
                    num_blocks,
                    num_splits,
                }
                | AttentionExecutionMode::CascadePrefixPaged {
                    block_size,
                    num_blocks,
                    num_splits,
                } => (block_size, num_blocks, num_splits, 0, None, false),
                AttentionExecutionMode::AttentionSink {
                    num_sink_tokens,
                    window_size,
                    fp32_sinks,
                } => (1, 0, 1, num_sink_tokens, Some(window_size), fp32_sinks),
                AttentionExecutionMode::PagedAttentionSink {
                    block_size,
                    num_blocks,
                    num_splits,
                    num_sink_tokens,
                    window_size,
                } => (
                    block_size,
                    num_blocks,
                    num_splits,
                    num_sink_tokens,
                    Some(window_size),
                    false,
                ),
            };

        let mut paged_pools = Vec::new();
        if spec.mode.is_paged() {
            for (li, lcfg) in layer_configs.iter().enumerate() {
                paged_pools.push(PagedPoolLayer::allocate(
                    ctx,
                    spec.codec,
                    li,
                    total_blocks,
                    block_size,
                    lcfg.num_kv_heads,
                    layer_storage_dims[li],
                )?);
            }
        }

        let num_kv_heads = layer_configs.first().map_or(0, |c| c.num_kv_heads);
        let head_dim = layer_storage_dims.first().copied().unwrap_or(0);
        let physical_evict = matches!(spec.mode, AttentionExecutionMode::PagedAttentionSink { .. });

        Ok(Self {
            spec,
            num_layers,
            num_kv_heads,
            head_dim,
            physical_evict,
            evict_rollback_margin_blocks: 0,
            chunked_two_stage_threshold: 16,
            pruning_policy: KvPruningPolicy::None,
            block_sparse: None,
            sparse_decode_calls: 0,
            sparse_candidate_blocks: 0,
            sparse_attended_blocks: 0,
            layer_configs: layer_configs.to_vec(),
            layer_storage_dims,
            paged_pools,
            total_blocks,
            block_size,
            num_splits,
            num_sink_tokens,
            window_size,
            fp32_sinks,
            sequences: HashMap::new(),
            duo_cal: None,
            duo_runtime: None,
        })
    }

    /// Allocates a DuoAttention contiguous-split KV cache backed by separate Retrieval and
    /// Streaming (sink + window) sub-caches according to `profile`.
    ///
    /// Expects Q/K/V heads to be ordered contiguously per layer according to `profile`
    /// (`[0..retrieval_kv_heads)` Retrieval, `[retrieval_kv_heads..num_kv_heads)` Streaming).
    pub fn new_with_duo_profile(
        ctx: &ComputeContext,
        retrieval_spec: ServingComboSpec,
        layer_configs: &[LayerKvConfig],
        profile: DuoHeadProfile,
    ) -> ServeResult<Self> {
        let duo = DuoSplitRuntime::new(ctx, retrieval_spec, layer_configs, profile)?;
        let num_layers = layer_configs.len();
        let layer_storage_dims = duo.layer_storage_dims().to_vec();
        let num_kv_heads = layer_configs.first().map_or(0, |c| c.num_kv_heads);
        let head_dim = layer_storage_dims.first().copied().unwrap_or(0);
        let (block_size, total_blocks, num_splits, num_sink_tokens, window_size, fp32_sinks) =
            match retrieval_spec.mode {
                AttentionExecutionMode::FlashAttention => (1, 0, 1, 0, None, false),
                AttentionExecutionMode::PagedAttention {
                    block_size,
                    num_blocks,
                    num_splits,
                }
                | AttentionExecutionMode::CascadePrefixPaged {
                    block_size,
                    num_blocks,
                    num_splits,
                } => (block_size, num_blocks, num_splits, 0, None, false),
                AttentionExecutionMode::AttentionSink {
                    num_sink_tokens,
                    window_size,
                    fp32_sinks,
                } => (1, 0, 1, num_sink_tokens, Some(window_size), fp32_sinks),
                AttentionExecutionMode::PagedAttentionSink {
                    block_size,
                    num_blocks,
                    num_splits,
                    num_sink_tokens,
                    window_size,
                } => (
                    block_size,
                    num_blocks,
                    num_splits,
                    num_sink_tokens,
                    Some(window_size),
                    false,
                ),
            };
        let physical_evict = matches!(
            retrieval_spec.mode,
            AttentionExecutionMode::PagedAttentionSink { .. }
        );
        Ok(Self {
            spec: retrieval_spec,
            num_layers,
            num_kv_heads,
            head_dim,
            physical_evict,
            evict_rollback_margin_blocks: 0,
            chunked_two_stage_threshold: 16,
            pruning_policy: KvPruningPolicy::None,
            block_sparse: None,
            sparse_decode_calls: 0,
            sparse_candidate_blocks: 0,
            sparse_attended_blocks: 0,
            layer_configs: layer_configs.to_vec(),
            layer_storage_dims,
            paged_pools: Vec::new(),
            total_blocks,
            block_size,
            num_splits,
            num_sink_tokens,
            window_size,
            fp32_sinks,
            sequences: HashMap::new(),
            duo_cal: None,
            duo_runtime: Some(Box::new(duo)),
        })
    }

    /// Returns the active [`DuoHeadProfile`] if this cache was constructed via [`Self::new_with_duo_profile`].
    pub fn duo_profile(&self) -> Option<&DuoHeadProfile> {
        self.duo_runtime.as_deref().map(|d| d.profile())
    }

    /// Enables the DuoAttention head-retrieval calibration tap across subsequent `prefill_layer` calls.
    pub fn start_duo_calibration(
        &mut self,
        obs_window: usize,
        sink_tokens: usize,
        recent_window: usize,
    ) {
        let layer_sums = self
            .layer_configs
            .iter()
            .map(|c| vec![0.0f32; c.num_kv_heads])
            .collect();
        self.duo_cal = Some(DuoCalibrationTap {
            obs_window,
            sink_tokens,
            recent_window,
            layer_sums,
            layer_counts: vec![0usize; self.num_layers],
        });
    }

    /// Returns `true` if DuoAttention retrieval-head calibration is currently recording.
    pub fn is_duo_calibrating(&self) -> bool {
        self.duo_cal.is_some()
    }

    /// Finalizes DuoAttention calibration, clears the tap, and builds a globally ranked [`DuoHeadProfile`].
    ///
    /// Layers that were not visited during calibration default to score `1.0` so they stay full retrieval.
    pub fn finish_duo_calibration(&mut self, retrieval_ratio: f32) -> ServeResult<DuoHeadProfile> {
        let cal = self.duo_cal.take().ok_or(ServeError::InvalidConfig {
            reason: "DuoAttention calibration is not active; call start_duo_calibration first",
        })?;
        let mut avg_scores = Vec::with_capacity(cal.layer_sums.len());
        for (sums, &count) in cal.layer_sums.iter().zip(cal.layer_counts.iter()) {
            if count == 0 {
                avg_scores.push(vec![1.0f32; sums.len()]);
            } else {
                let inv = 1.0f32 / (count as f32);
                avg_scores.push(sums.iter().map(|&s| s * inv).collect());
            }
        }
        DuoHeadProfile::from_scores(
            &avg_scores,
            retrieval_ratio,
            cal.sink_tokens,
            cal.recent_window,
        )
    }

    pub fn layer_config(&self, layer_idx: usize) -> &LayerKvConfig {
        &self.layer_configs[layer_idx]
    }

    /// Enables or disables zero-copy physical page eviction for `PagedAttentionSink`.
    pub fn set_physical_evict(&mut self, enabled: bool) {
        self.physical_evict = enabled;
        if let Some(duo) = self.duo_runtime.as_mut() {
            duo.set_physical_evict(enabled);
        }
    }

    /// Configures safety margin blocks retained before reclaiming dead middle pages (useful for MTP rollback).
    pub fn set_evict_rollback_margin_blocks(&mut self, margin_blocks: usize) {
        self.evict_rollback_margin_blocks = margin_blocks;
        if let Some(duo) = self.duo_runtime.as_mut() {
            duo.set_evict_rollback_margin_blocks(margin_blocks);
        }
    }

    /// Configures the minimum chunk length `C` at which paged global-attention `append_prefill_layer`
    /// uses the 2-stage FlashAttention + PagedAttention `cascade_merge_lse` path (default: `16`).
    pub fn set_chunked_two_stage_threshold(&mut self, threshold: usize) {
        self.chunked_two_stage_threshold = threshold;
        if let Some(duo) = self.duo_runtime.as_mut() {
            duo.set_chunked_two_stage_threshold(threshold);
        }
    }

    /// Configures and validates a prefill KV pruning / token-selective propagation policy.
    ///
    /// When DuoAttention contiguous split is active, applies the pruning policy solely to the
    /// retrieval sub-cache so retrieval heads can compose with SnapKV/FastKV while streaming heads
    /// retain bounded sink + window execution.
    pub fn set_pruning_policy(&mut self, policy: KvPruningPolicy) -> ServeResult<()> {
        policy.validate()?;
        if let Some(duo) = self.duo_runtime.as_mut() {
            duo.set_pruning_policy(policy.clone())?;
        }
        self.pruning_policy = policy;
        Ok(())
    }

    /// Configures and validates query-aware Dynamic Block-Sparse PagedAttention (Quest/NSA/DSA).
    ///
    /// Allocates per-block key bounding boxes (`[num_blocks, H_kv, storage_d]`, F32) lazily
    /// across all paged pools when `Some(cfg)` is enabled (zero overhead while `None`).
    /// When DuoAttention contiguous split is active, forwards exclusively to the retrieval
    /// sub-cache so Dynamic Block-Sparse composes orthogonally with streaming heads.
    pub fn set_block_sparse(
        &mut self,
        ctx: &ComputeContext,
        cfg: Option<BlockSparseConfig>,
    ) -> ServeResult<()> {
        if let Some(c) = cfg {
            c.validate()?;
        }
        if let Some(duo) = self.duo_runtime.as_mut() {
            duo.set_block_sparse(ctx, cfg)?;
            self.block_sparse = cfg;
            return Ok(());
        }
        if cfg.is_some() && self.spec.mode.is_paged() {
            for pool in &mut self.paged_pools {
                pool.ensure_block_bounds(ctx)?;
            }
        }
        self.block_sparse = cfg;
        Ok(())
    }

    /// Returns the active [`BlockSparseConfig`] if Dynamic Block-Sparse PagedAttention is enabled.
    pub fn block_sparse_config(&self) -> Option<BlockSparseConfig> {
        self.block_sparse
    }

    #[inline]
    fn resolve_splits(&self, max_ctx_len: usize) -> usize {
        if self.num_splits > 0 {
            return self.num_splits;
        }
        if max_ctx_len >= 1024 {
            8
        } else if max_ctx_len >= 256 {
            4
        } else if max_ctx_len >= 64 {
            2
        } else {
            1
        }
    }

    #[inline]
    fn tq_cfg(&self, layer_idx: usize) -> Option<TurboQuantConfig> {
        self.spec.codec.turboquant_config(layer_idx)
    }

    pub fn init_sequence(&mut self, seq_id: u64) {
        if let Some(duo) = self.duo_runtime.as_mut() {
            duo.init_sequence(seq_id);
            return;
        }
        if self.sequences.contains_key(&seq_id) {
            self.free_sequence(seq_id);
        }
        let linear_layers = if !self.spec.mode.is_paged() {
            (0..self.num_layers)
                .map(|_| SeqLayerLinearKv::default())
                .collect()
        } else {
            Vec::new()
        };
        self.sequences.insert(
            seq_id,
            SeqMeta {
                layer_block_tables: vec![Vec::new(); self.num_layers],
                layer_kv_lens: vec![0; self.num_layers],
                layer_pending_slots: vec![Vec::new(); self.num_layers],
                layer_pending_start_lens: vec![0; self.num_layers],
                layer_evictions: vec![0; self.num_layers],
                seen_len: 0,
                linear_layers,
            },
        );
    }

    pub fn free_sequence(&mut self, seq_id: u64) {
        if let Some(duo) = self.duo_runtime.as_mut() {
            duo.free_sequence(seq_id);
            return;
        }
        if let Some(seq) = self.sequences.remove(&seq_id) {
            if self.spec.mode.is_paged() {
                for (li, bt) in seq.layer_block_tables.into_iter().enumerate() {
                    if let Some(pool) = self.paged_pools.get_mut(li) {
                        for bid in bt {
                            pool.free_blocks.push_back(bid);
                        }
                    }
                }
            }
        }
    }

    /// Forks `src_seq_id`'s cached KV state into `dst_seq_id` (freeing any previous `dst_seq_id`
    /// first) so both sequences start identically and can diverge independently.
    ///
    /// - Linear modes (`FlashAttention`, `AttentionSink`): O(1) Copy-on-Write `DenseTensor` handle
    ///   clone per layer plus sequence metadata.
    /// - Paged modes (`PagedAttention`, `PagedAttentionSink`, `CascadePrefixPaged` across all
    ///   codecs including TurboQuant): transactional physical block allocation across all layers
    ///   with zero-host-roundtrip D2D block copies and full rollback on `KvPoolExhausted` or error.
    pub fn fork_sequence(
        &mut self,
        ctx: &ComputeContext,
        src_seq_id: u64,
        dst_seq_id: u64,
    ) -> ServeResult<()> {
        if let Some(duo) = self.duo_runtime.as_mut() {
            return duo.fork_sequence(ctx, src_seq_id, dst_seq_id);
        }
        if !self.sequences.contains_key(&src_seq_id) {
            return Err(ServeError::InvalidConfig {
                reason: "unknown src_seq_id in fork_sequence",
            });
        }
        if src_seq_id == dst_seq_id {
            return Ok(());
        }
        self.free_sequence(dst_seq_id);

        let (src_block_tables, src_kv_lens, src_evictions, src_seen_len, src_linear_layers) = {
            let src = &self.sequences[&src_seq_id];
            (
                src.layer_block_tables.clone(),
                src.layer_kv_lens.clone(),
                src.layer_evictions.clone(),
                src.seen_len,
                src.linear_layers.clone(),
            )
        };

        if self.spec.mode.is_paged() {
            // Verify capacity across ALL layers before mutating any pool's free list.
            for li in 0..self.num_layers {
                let needed = src_block_tables[li].len();
                let avail = self.paged_pools[li].free_blocks.len();
                if avail < needed {
                    return Err(ServeError::KvPoolExhausted {
                        requested: needed as u32,
                        free: avail as u32,
                    });
                }
            }
            let mut dst_block_tables = Vec::with_capacity(self.num_layers);
            for li in 0..self.num_layers {
                let needed = src_block_tables[li].len();
                let mut bt = Vec::with_capacity(needed);
                for _ in 0..needed {
                    bt.push(
                        self.paged_pools[li]
                            .free_blocks
                            .pop_front()
                            .expect("checked free_blocks.len() >= needed"),
                    );
                }
                dst_block_tables.push(bt);
            }
            for li in 0..self.num_layers {
                for (&src_bid, &dst_bid) in src_block_tables[li]
                    .iter()
                    .zip(dst_block_tables[li].iter())
                {
                    if let Err(err) = self.paged_pools[li].copy_block(ctx, src_bid, dst_bid) {
                        for (r_li, r_bt) in dst_block_tables.into_iter().enumerate() {
                            for bid in r_bt {
                                self.paged_pools[r_li].free_blocks.push_back(bid);
                            }
                        }
                        return Err(err);
                    }
                }
            }
            self.sequences.insert(
                dst_seq_id,
                SeqMeta {
                    layer_block_tables: dst_block_tables,
                    layer_kv_lens: src_kv_lens,
                    layer_pending_slots: vec![Vec::new(); self.num_layers],
                    layer_pending_start_lens: vec![0; self.num_layers],
                    layer_evictions: src_evictions,
                    seen_len: src_seen_len,
                    linear_layers: Vec::new(),
                },
            );
        } else {
            self.sequences.insert(
                dst_seq_id,
                SeqMeta {
                    layer_block_tables: vec![Vec::new(); self.num_layers],
                    layer_kv_lens: src_kv_lens,
                    layer_pending_slots: vec![Vec::new(); self.num_layers],
                    layer_pending_start_lens: vec![0; self.num_layers],
                    layer_evictions: src_evictions,
                    seen_len: src_seen_len,
                    linear_layers: src_linear_layers,
                },
            );
        }
        Ok(())
    }

    pub(crate) fn capture_sequence_to_host(
        &self,
        ctx: &ComputeContext,
        seq_id: u64,
    ) -> ServeResult<OffloadedKvSequence> {
        if let Some(duo) = self.duo_runtime.as_ref() {
            return duo.capture_sequence_to_host(ctx, seq_id);
        }
        let seq = self.sequences.get(&seq_id).ok_or(ServeError::InvalidConfig {
            reason: "unknown seq_id in offload_sequence_to_host",
        })?;
        if self.spec.mode.is_paged() {
            let mut layers = Vec::with_capacity(self.num_layers);
            for li in 0..self.num_layers {
                layers.push(self.paged_pools[li].offload_blocks(ctx, &seq.layer_block_tables[li])?);
            }
            Ok(OffloadedKvSequence {
                payload: OffloadedKvPayload::Paged {
                    codec: self.spec.codec,
                    block_size: self.block_size,
                    layer_kv_lens: seq.layer_kv_lens.clone(),
                    layer_evictions: seq.layer_evictions.clone(),
                    seen_len: seq.seen_len,
                    layers,
                },
            })
        } else {
            let mut layers = Vec::with_capacity(self.num_layers);
            for ll in &seq.linear_layers {
                let k_sink = ll
                    .k_sink
                    .as_ref()
                    .map(|t| HostTensorBlob::from_device(ctx, t))
                    .transpose()?;
                let v_sink = ll
                    .v_sink
                    .as_ref()
                    .map(|t| HostTensorBlob::from_device(ctx, t))
                    .transpose()?;
                let k_win = ll
                    .k_win
                    .as_ref()
                    .map(|t| HostTensorBlob::from_device(ctx, t))
                    .transpose()?;
                let v_win = ll
                    .v_win
                    .as_ref()
                    .map(|t| HostTensorBlob::from_device(ctx, t))
                    .transpose()?;
                layers.push(OffloadedLinearLayer {
                    k_sink,
                    v_sink,
                    k_win,
                    v_win,
                    evictions: ll.evictions,
                });
            }
            Ok(OffloadedKvSequence {
                payload: OffloadedKvPayload::Linear {
                    codec: self.spec.codec,
                    layer_kv_lens: seq.layer_kv_lens.clone(),
                    layer_evictions: seq.layer_evictions.clone(),
                    seen_len: seq.seen_len,
                    layers,
                },
            })
        }
    }

    pub(crate) fn validate_offloaded_sequence(
        &self,
        offloaded: &OffloadedKvSequence,
    ) -> ServeResult<()> {
        if let Some(duo) = self.duo_runtime.as_ref() {
            return duo.validate_offloaded_sequence(offloaded);
        }
        match &offloaded.payload {
            OffloadedKvPayload::Paged {
                codec,
                block_size,
                layer_kv_lens,
                layer_evictions,
                layers,
                ..
            } => {
                if !self.spec.mode.is_paged() {
                    return Err(ServeError::InvalidConfig {
                        reason: "cannot restore paged OffloadedKvSequence into non-paged cache",
                    });
                }
                if *codec != self.spec.codec || *block_size != self.block_size {
                    return Err(ServeError::InvalidConfig {
                        reason: "offloaded KV codec or block_size mismatch on restore",
                    });
                }
                if layers.len() != self.num_layers
                    || layer_kv_lens.len() != self.num_layers
                    || layer_evictions.len() != self.num_layers
                {
                    return Err(ServeError::InvalidConfig {
                        reason: "offloaded KV layer count mismatch on restore",
                    });
                }
                for (li, layer) in layers.iter().enumerate() {
                    self.paged_pools[li].validate_offloaded_layer(layer)?;
                }
                Ok(())
            }
            OffloadedKvPayload::Linear {
                codec,
                layer_kv_lens,
                layer_evictions,
                layers,
                ..
            } => {
                if self.spec.mode.is_paged() {
                    return Err(ServeError::InvalidConfig {
                        reason: "cannot restore linear OffloadedKvSequence into paged cache",
                    });
                }
                if *codec != self.spec.codec {
                    return Err(ServeError::InvalidConfig {
                        reason: "offloaded linear KV codec mismatch on restore",
                    });
                }
                if layers.len() != self.num_layers
                    || layer_kv_lens.len() != self.num_layers
                    || layer_evictions.len() != self.num_layers
                {
                    return Err(ServeError::InvalidConfig {
                        reason: "offloaded linear KV layer count mismatch on restore",
                    });
                }
                for (li, layer) in layers.iter().enumerate() {
                    let exp_h = self.layer_configs[li].num_kv_heads as i64;
                    let exp_d = self.layer_storage_dims[li] as i64;
                    let check_blob = |blob: &Option<HostTensorBlob>| -> ServeResult<Option<usize>> {
                        if let Some(b) = blob {
                            if b.dims.len() != 3 || b.dims[1] != exp_h || b.dims[2] != exp_d {
                                return Err(ServeError::InvalidConfig {
                                    reason: "offloaded linear KV tensor geometry mismatch on restore",
                                });
                            }
                            Ok(Some(b.dims[0] as usize))
                        } else {
                            Ok(None)
                        }
                    };
                    let ks_len = check_blob(&layer.k_sink)?;
                    let vs_len = check_blob(&layer.v_sink)?;
                    let kw_len = check_blob(&layer.k_win)?;
                    let vw_len = check_blob(&layer.v_win)?;
                    if ks_len != vs_len || kw_len != vw_len {
                        return Err(ServeError::InvalidConfig {
                            reason: "offloaded linear KV K/V length mismatch on restore",
                        });
                    }
                    if ks_len.unwrap_or(0) + kw_len.unwrap_or(0) != layer_kv_lens[li] {
                        return Err(ServeError::InvalidConfig {
                            reason: "offloaded linear KV token count mismatch on restore",
                        });
                    }
                }
                Ok(())
            }
            OffloadedKvPayload::DuoSplit { .. } => Err(ServeError::InvalidConfig {
                reason: "cannot restore DuoSplit OffloadedKvSequence into non-Duo cache",
            }),
        }
    }

    pub(crate) fn check_restore_capacity(
        &self,
        offloaded: &OffloadedKvSequence,
    ) -> ServeResult<()> {
        if let Some(duo) = self.duo_runtime.as_ref() {
            return duo.check_restore_capacity(offloaded);
        }
        if let OffloadedKvPayload::Paged { layers, .. } = &offloaded.payload {
            for (li, layer) in layers.iter().enumerate() {
                let needed = layer.block_count();
                let avail = self.paged_pools[li].free_blocks.len();
                if avail < needed {
                    return Err(ServeError::KvPoolExhausted {
                        requested: needed as u32,
                        free: avail as u32,
                    });
                }
            }
        }
        Ok(())
    }

    /// Copies all active KV state for `seq_id` (paged blocks or linear buffers + sequence metadata)
    /// from device memory to host RAM and immediately frees `seq_id` from all device pools.
    ///
    /// Transactional: if any D2H transfer fails, `seq_id` remains untouched on device.
    pub fn offload_sequence_to_host(
        &mut self,
        ctx: &ComputeContext,
        seq_id: u64,
    ) -> ServeResult<OffloadedKvSequence> {
        let offloaded = self.capture_sequence_to_host(ctx, seq_id)?;
        self.free_sequence(seq_id);
        Ok(offloaded)
    }

    /// Restores a host-offloaded sequence into `seq_id` with bit-exact raw H2D uploads.
    ///
    /// Validates layout/codec compatibility first, frees any stale `seq_id`, transactionally
    /// pre-checks free physical block availability across ALL layers (returning
    /// [`ServeError::KvPoolExhausted`] with 0 leaked blocks if insufficient), allocates fresh
    /// physical pages, uploads exact raw bytes H2D, and restores exact sequence metadata.
    pub fn restore_sequence_from_host(
        &mut self,
        ctx: &ComputeContext,
        seq_id: u64,
        offloaded: &OffloadedKvSequence,
    ) -> ServeResult<()> {
        if let Some(duo) = self.duo_runtime.as_mut() {
            return duo.restore_sequence_from_host(ctx, seq_id, offloaded);
        }
        self.validate_offloaded_sequence(offloaded)?;
        self.free_sequence(seq_id);
        self.check_restore_capacity(offloaded)?;

        match &offloaded.payload {
            OffloadedKvPayload::Paged {
                layer_kv_lens,
                layer_evictions,
                seen_len,
                layers,
                ..
            } => {
                let mut dst_block_tables = Vec::with_capacity(self.num_layers);
                for (li, layer) in layers.iter().enumerate() {
                    let needed = layer.block_count();
                    let mut bt = Vec::with_capacity(needed);
                    for _ in 0..needed {
                        bt.push(
                            self.paged_pools[li]
                                .free_blocks
                                .pop_front()
                                .expect("checked free_blocks.len() >= needed"),
                        );
                    }
                    dst_block_tables.push(bt);
                }

                for (li, layer) in layers.iter().enumerate() {
                    if let Err(err) = self.paged_pools[li].upload_offloaded_blocks(
                        ctx,
                        &dst_block_tables[li],
                        layer,
                    ) {
                        for (r_li, r_bt) in dst_block_tables.into_iter().enumerate() {
                            for bid in r_bt {
                                self.paged_pools[r_li].free_blocks.push_back(bid);
                            }
                        }
                        return Err(err);
                    }
                }

                self.sequences.insert(
                    seq_id,
                    SeqMeta {
                        layer_block_tables: dst_block_tables,
                        layer_kv_lens: layer_kv_lens.clone(),
                        layer_pending_slots: vec![Vec::new(); self.num_layers],
                        layer_pending_start_lens: vec![0; self.num_layers],
                        layer_evictions: layer_evictions.clone(),
                        seen_len: *seen_len,
                        linear_layers: Vec::new(),
                    },
                );
                Ok(())
            }
            OffloadedKvPayload::Linear {
                layer_kv_lens,
                layer_evictions,
                seen_len,
                layers,
                ..
            } => {
                let mut linear_layers = Vec::with_capacity(self.num_layers);
                for layer in layers {
                    let k_sink = layer
                        .k_sink
                        .as_ref()
                        .map(|b| b.to_device(ctx))
                        .transpose()?;
                    let v_sink = layer
                        .v_sink
                        .as_ref()
                        .map(|b| b.to_device(ctx))
                        .transpose()?;
                    let k_win = layer
                        .k_win
                        .as_ref()
                        .map(|b| b.to_device(ctx))
                        .transpose()?;
                    let v_win = layer
                        .v_win
                        .as_ref()
                        .map(|b| b.to_device(ctx))
                        .transpose()?;
                    linear_layers.push(SeqLayerLinearKv {
                        k_sink,
                        v_sink,
                        k_win,
                        v_win,
                        evictions: layer.evictions,
                    });
                }
                self.sequences.insert(
                    seq_id,
                    SeqMeta {
                        layer_block_tables: vec![Vec::new(); self.num_layers],
                        layer_kv_lens: layer_kv_lens.clone(),
                        layer_pending_slots: vec![Vec::new(); self.num_layers],
                        layer_pending_start_lens: vec![0; self.num_layers],
                        layer_evictions: layer_evictions.clone(),
                        seen_len: *seen_len,
                        linear_layers,
                    },
                );
                Ok(())
            }
            OffloadedKvPayload::DuoSplit { .. } => unreachable!(),
        }
    }

    pub fn kv_seq_len(&self, seq_id: u64) -> usize {
        if let Some(duo) = self.duo_runtime.as_ref() {
            return duo.kv_seq_len(seq_id);
        }
        self.sequences
            .get(&seq_id)
            .and_then(|s| s.layer_kv_lens.first().copied())
            .unwrap_or(0)
    }

    /// Returns the stored KV length at `layer_idx` for `seq_id` (supports heterogeneous per-layer lengths).
    pub fn layer_kv_seq_len(&self, seq_id: u64, layer_idx: usize) -> usize {
        if let Some(duo) = self.duo_runtime.as_ref() {
            return duo.layer_kv_seq_len(seq_id, layer_idx);
        }
        self.sequences
            .get(&seq_id)
            .and_then(|s| s.layer_kv_lens.get(layer_idx).copied())
            .unwrap_or(0)
    }

    /// Returns the current KV sequence length stored specifically in `layer_idx` for `seq_id`.
    pub fn seq_layer_len(&self, seq_id: u64, layer_idx: usize) -> usize {
        if let Some(duo) = self.duo_runtime.as_ref() {
            return duo.seq_layer_len(seq_id, layer_idx);
        }
        self.sequences
            .get(&seq_id)
            .and_then(|s| s.layer_kv_lens.get(layer_idx).copied())
            .unwrap_or(0)
    }

    /// Returns used physical blocks in `layer_idx`'s paged pool (0 for non-paged modes).
    pub fn layer_used_blocks(&self, layer_idx: usize) -> usize {
        if let Some(duo) = self.duo_runtime.as_ref() {
            return duo.layer_used_blocks(layer_idx);
        }
        self.paged_pools
            .get(layer_idx)
            .map_or(0, |p| p.used_blocks())
    }

    /// Returns free physical blocks in `layer_idx`'s paged pool (0 for non-paged modes).
    pub fn layer_free_blocks(&self, layer_idx: usize) -> usize {
        if let Some(duo) = self.duo_runtime.as_ref() {
            return duo.layer_free_blocks(layer_idx);
        }
        self.paged_pools
            .get(layer_idx)
            .map_or(0, |p| p.free_block_count())
    }

    /// Returns the number of physical blocks currently leased by `seq_id` at `layer_idx`.
    pub fn seq_layer_block_count(&self, seq_id: u64, layer_idx: usize) -> usize {
        if let Some(duo) = self.duo_runtime.as_ref() {
            return duo.seq_layer_block_count(seq_id, layer_idx);
        }
        self.sequences
            .get(&seq_id)
            .and_then(|s| s.layer_block_tables.get(layer_idx).map(|bt| bt.len()))
            .unwrap_or(0)
    }

    /// Rewinds `seq_id` to `new_len` (returning freed trailing pages or truncating linear/sink buffers).
    ///
    /// For caches with heterogeneous per-layer KV lengths, rewinds every layer by the exact same
    /// trailing delta `kv_seq_len(seq_id) - new_len` (or resets all layers to 0 when `new_len == 0`).
    pub fn rewind_sequence(
        &mut self,
        ctx: &ComputeContext,
        seq_id: u64,
        new_len: usize,
    ) -> ServeResult<()> {
        if let Some(duo) = self.duo_runtime.as_mut() {
            return duo.rewind_sequence(ctx, seq_id, new_len);
        }
        let blk = self.block_size;
        let is_paged = self.spec.mode.is_paged();
        let num_layers = self.num_layers;
        let seq = self
            .sequences
            .get_mut(&seq_id)
            .ok_or(ServeError::InvalidConfig {
                reason: "unknown seq_id in rewind_sequence",
            })?;
        let cur_l0 = seq.layer_kv_lens.first().copied().unwrap_or(0);
        if new_len > cur_l0 {
            return Err(ServeError::InvalidConfig {
                reason: "rewind target > current kv_len",
            });
        }
        let rewind_delta = cur_l0 - new_len;
        if is_paged {
            for li in 0..num_layers {
                let cur_li = seq.layer_kv_lens[li];
                let target_li = if new_len == 0 {
                    0
                } else {
                    cur_li.saturating_sub(rewind_delta)
                };
                if target_li >= cur_li {
                    continue;
                }
                seq.layer_kv_lens[li] = target_li;
                let keep_blocks = target_li.div_ceil(blk);
                while seq.layer_block_tables[li].len() > keep_blocks {
                    if let Some(bid) = seq.layer_block_tables[li].pop() {
                        self.paged_pools[li].free_blocks.push_back(bid);
                    }
                }
            }
            seq.seen_len = if new_len == 0 {
                0
            } else {
                seq.seen_len.saturating_sub(rewind_delta)
            };
        } else {
            for (li, ll) in seq.linear_layers.iter_mut().enumerate() {
                let cur_li = seq.layer_kv_lens[li];
                let target_li = if new_len == 0 {
                    0
                } else {
                    cur_li.saturating_sub(rewind_delta)
                };
                if target_li >= cur_li {
                    continue;
                }
                let s_n = ll.sink_len();
                if target_li <= s_n {
                    ll.k_sink = if target_li == 0 {
                        None
                    } else {
                        Some(slice_dim(ctx, ll.k_sink.as_ref().unwrap(), 0, 0, target_li)?)
                    };
                    ll.v_sink = if target_li == 0 {
                        None
                    } else {
                        Some(slice_dim(ctx, ll.v_sink.as_ref().unwrap(), 0, 0, target_li)?)
                    };
                    ll.k_win = None;
                    ll.v_win = None;
                } else {
                    let keep_w = target_li - s_n;
                    let w_n = ll.win_len();
                    if keep_w < w_n {
                        ll.k_win = Some(slice_dim(ctx, ll.k_win.as_ref().unwrap(), 0, 0, keep_w)?);
                        ll.v_win = Some(slice_dim(ctx, ll.v_win.as_ref().unwrap(), 0, 0, keep_w)?);
                    }
                }
                seq.layer_kv_lens[li] = ll.sink_len() + ll.win_len();
            }
            seq.seen_len = if new_len == 0 {
                0
            } else {
                seq.seen_len.saturating_sub(rewind_delta)
            };
        }
        Ok(())
    }

    /// Rewinds ONLY `layer_idx` for `seq_id` back to `new_len` without modifying any other layer.
    ///
    /// Designed for looped / recurrent-depth architectures running in
    /// [`crate::exec::composable_kv::RecurrentKvCacheMode::LastLoop`] mode, where each recurrent
    /// pass rewinds and overwrites the active token(s)' K/V entries on the recurrent layer while
    /// non-recurrent layers and `seen_len` remain untouched.
    pub fn rewind_layer_sequence(
        &mut self,
        ctx: &ComputeContext,
        seq_id: u64,
        layer_idx: usize,
        new_len: usize,
    ) -> ServeResult<()> {
        if let Some(duo) = self.duo_runtime.as_mut() {
            return duo.rewind_layer_sequence(ctx, seq_id, layer_idx, new_len);
        }
        if layer_idx >= self.num_layers {
            return Err(ServeError::LayerIndexOutOfBounds {
                layer_idx: layer_idx as u16,
                total_layers: self.num_layers as u16,
            });
        }
        let blk = self.block_size;
        let is_paged = self.spec.mode.is_paged();
        let seq = self
            .sequences
            .get_mut(&seq_id)
            .ok_or(ServeError::InvalidConfig {
                reason: "unknown seq_id in rewind_layer_sequence",
            })?;
        let cur_len = seq
            .layer_kv_lens
            .get(layer_idx)
            .copied()
            .ok_or(ServeError::LayerIndexOutOfBounds {
                layer_idx: layer_idx as u16,
                total_layers: self.num_layers as u16,
            })?;
        if new_len > cur_len {
            return Err(ServeError::InvalidConfig {
                reason: "rewind target > current layer kv_len",
            });
        }
        if new_len == cur_len {
            return Ok(());
        }

        if is_paged {
            seq.layer_kv_lens[layer_idx] = new_len;
            seq.layer_pending_slots[layer_idx].clear();
            seq.layer_pending_start_lens[layer_idx] = new_len;
            let keep_blocks = new_len.div_ceil(blk);
            while seq.layer_block_tables[layer_idx].len() > keep_blocks {
                if let Some(bid) = seq.layer_block_tables[layer_idx].pop() {
                    self.paged_pools[layer_idx].free_blocks.push_back(bid);
                }
            }
        } else {
            let ll = seq
                .linear_layers
                .get_mut(layer_idx)
                .ok_or(ServeError::LayerIndexOutOfBounds {
                    layer_idx: layer_idx as u16,
                    total_layers: self.num_layers as u16,
                })?;
            let s_n = ll.sink_len();
            if new_len == 0 {
                ll.k_sink = None;
                ll.v_sink = None;
                ll.k_win = None;
                ll.v_win = None;
            } else if new_len < s_n {
                let ks = ll.k_sink.as_ref().ok_or(ServeError::InvalidConfig {
                    reason: "missing k_sink tensor in rewind_layer_sequence",
                })?;
                let vs = ll.v_sink.as_ref().ok_or(ServeError::InvalidConfig {
                    reason: "missing v_sink tensor in rewind_layer_sequence",
                })?;
                ll.k_sink = Some(slice_dim(ctx, ks, 0, 0, new_len)?);
                ll.v_sink = Some(slice_dim(ctx, vs, 0, 0, new_len)?);
                ll.k_win = None;
                ll.v_win = None;
            } else if new_len == s_n {
                ll.k_win = None;
                ll.v_win = None;
            } else {
                let keep_w = new_len - s_n;
                let w_n = ll.win_len();
                if keep_w < w_n {
                    let kw = ll.k_win.as_ref().ok_or(ServeError::InvalidConfig {
                        reason: "missing k_win tensor in rewind_layer_sequence",
                    })?;
                    let vw = ll.v_win.as_ref().ok_or(ServeError::InvalidConfig {
                        reason: "missing v_win tensor in rewind_layer_sequence",
                    })?;
                    ll.k_win = Some(slice_dim(ctx, kw, 0, 0, keep_w)?);
                    ll.v_win = Some(slice_dim(ctx, vw, 0, 0, keep_w)?);
                }
            }
            seq.layer_kv_lens[layer_idx] = ll.sink_len() + ll.win_len();
        }
        Ok(())
    }

    /// Records `num_new_tokens` seen by `seq_id` before looping through layers in a prefill/decode/verify step.
    ///
    /// Exact per-layer physical slots are allocated inside `prefill_layer` / `decode_layer_batch` /
    /// `verify_layer_causal`, enabling heterogeneous per-layer KV lengths (e.g. `PagedAttentionSink`
    /// physical eviction, sliding-window layers, and FastKV TSP).
    pub fn begin_append(&mut self, seq_id: u64, num_new_tokens: usize) -> ServeResult<()> {
        if let Some(duo) = self.duo_runtime.as_mut() {
            return duo.begin_append(seq_id, num_new_tokens);
        }
        let seq = self
            .sequences
            .get_mut(&seq_id)
            .ok_or(ServeError::InvalidConfig {
                reason: "unknown seq_id in begin_append",
            })?;
        seq.seen_len += num_new_tokens;
        Ok(())
    }

    fn allocate_layer_slots(
        &mut self,
        layer_idx: usize,
        seq_id: u64,
        num_tokens: usize,
    ) -> ServeResult<(Vec<i32>, usize, Vec<i32>)> {
        if layer_idx >= self.num_layers {
            return Err(ServeError::LayerIndexOutOfBounds {
                layer_idx: layer_idx as u16,
                total_layers: self.num_layers as u16,
            });
        }
        let blk = self.block_size;
        let seq = self
            .sequences
            .get_mut(&seq_id)
            .ok_or(ServeError::InvalidConfig {
                reason: "unknown seq_id in paged layer allocation",
            })?;
        let start = seq.layer_kv_lens[layer_idx];
        let end = start + num_tokens;
        let needed = end.div_ceil(blk);
        let cur_blocks = seq.layer_block_tables[layer_idx].len();
        let extra = needed.saturating_sub(cur_blocks);
        let avail = self.paged_pools[layer_idx].free_blocks.len();
        if avail < extra {
            return Err(ServeError::KvPoolExhausted {
                requested: extra as u32,
                free: avail as u32,
            });
        }
        let mut newly_allocated_blocks = Vec::with_capacity(extra);
        for _ in 0..extra {
            let bid = self.paged_pools[layer_idx]
                .free_blocks
                .pop_front()
                .expect("checked free_blocks.len() >= extra");
            seq.layer_block_tables[layer_idx].push(bid);
            newly_allocated_blocks.push(bid);
        }
        let mut slots = Vec::with_capacity(num_tokens);
        for pos in start..end {
            let page_id = seq.layer_block_tables[layer_idx][pos / blk];
            slots.push(page_id * (blk as i32) + (pos % blk) as i32);
        }
        seq.layer_pending_start_lens[layer_idx] = start;
        seq.layer_pending_slots[layer_idx] = slots.clone();
        seq.layer_kv_lens[layer_idx] = end;
        Ok((slots, start, newly_allocated_blocks))
    }

    fn rollback_layer_allocation(
        &mut self,
        layer_idx: usize,
        seq_id: u64,
        prev_len: usize,
        prev_blocks: usize,
    ) {
        if let Some(seq) = self.sequences.get_mut(&seq_id) {
            seq.layer_kv_lens[layer_idx] = prev_len;
            seq.layer_pending_slots[layer_idx].clear();
            seq.layer_pending_start_lens[layer_idx] = prev_len;
            while seq.layer_block_tables[layer_idx].len() > prev_blocks {
                if let Some(bid) = seq.layer_block_tables[layer_idx].pop() {
                    self.paged_pools[layer_idx].free_blocks.push_back(bid);
                }
            }
        }
    }

    /// Reclaims dead middle KV blocks/tokens at a multi-turn boundary while preserving:
    /// - `[0 .. pinned_prefix_len)` (e.g., System Prompt + Tool Schemas + pinned goal)
    /// - the trailing `recent_window` tokens
    ///
    /// Returns the total number of evicted tokens across layer 0 (0 if already within budget).
    /// Zero data copy & zero re-quantization across F32, INT8, FP8, and TurboQuant 2/3/4-bit!
    pub fn compact_sequence_pinned_prefix(
        &mut self,
        ctx: &ComputeContext,
        seq_id: u64,
        pinned_prefix_len: usize,
        recent_window: usize,
    ) -> ServeResult<usize> {
        if let Some(duo) = self.duo_runtime.as_mut() {
            return duo.compact_sequence_pinned_prefix(
                ctx,
                seq_id,
                pinned_prefix_len,
                recent_window,
            );
        }
        let is_paged = self.spec.mode.is_paged();
        let blk = self.block_size;
        let num_layers = self.num_layers;
        let sink_cap = self.num_sink_tokens;
        let seq = self
            .sequences
            .get_mut(&seq_id)
            .ok_or(ServeError::InvalidConfig {
                reason: "unknown seq_id in compact_sequence_pinned_prefix",
            })?;

        let mut layer0_evicted = 0usize;
        if is_paged {
            let pin_blocks = pinned_prefix_len.div_ceil(blk);
            for li in 0..num_layers {
                let cur_len = seq.layer_kv_lens[li];
                if cur_len > recent_window {
                    let first_win_block = (cur_len - recent_window) / blk;
                    let end_block = first_win_block.min(seq.layer_block_tables[li].len());
                    if end_block > pin_blocks {
                        let evict_blocks = end_block - pin_blocks;
                        let pool = &mut self.paged_pools[li];
                        for bid in seq.layer_block_tables[li].drain(pin_blocks..end_block) {
                            pool.free_blocks.push_back(bid);
                        }
                        let evicted_tokens = evict_blocks * blk;
                        seq.layer_kv_lens[li] -= evicted_tokens;
                        seq.layer_evictions[li] += evicted_tokens;
                        if li == 0 {
                            layer0_evicted = evicted_tokens;
                        }
                    }
                }
            }
        } else {
            let keep_budget = pinned_prefix_len.saturating_add(recent_window);
            for (li, ll) in seq.linear_layers.iter_mut().enumerate() {
                let s_n = ll.sink_len();
                let w_n = ll.win_len();
                let cur_len = s_n + w_n;
                if cur_len <= keep_budget {
                    continue;
                }
                let evicted = cur_len - keep_budget;
                if pinned_prefix_len >= s_n {
                    let win_pin = pinned_prefix_len - s_n;
                    let (kw_new, vw_new) = match (ll.k_win.as_ref(), ll.v_win.as_ref()) {
                        (Some(kw), Some(vw)) => {
                            let (k_next, v_next) = if win_pin > 0 && recent_window > 0 {
                                let kp = slice_dim(ctx, kw, 0, 0, win_pin)?;
                                let kr = slice_dim(ctx, kw, 0, w_n - recent_window, w_n)?;
                                let vp = slice_dim(ctx, vw, 0, 0, win_pin)?;
                                let vr = slice_dim(ctx, vw, 0, w_n - recent_window, w_n)?;
                                (
                                    Some(cat_dim(ctx, &[&kp, &kr], 0)?),
                                    Some(cat_dim(ctx, &[&vp, &vr], 0)?),
                                )
                            } else if win_pin > 0 {
                                (
                                    Some(slice_dim(ctx, kw, 0, 0, win_pin)?),
                                    Some(slice_dim(ctx, vw, 0, 0, win_pin)?),
                                )
                            } else if recent_window > 0 {
                                (
                                    Some(slice_dim(ctx, kw, 0, w_n - recent_window, w_n)?),
                                    Some(slice_dim(ctx, vw, 0, w_n - recent_window, w_n)?),
                                )
                            } else {
                                (None, None)
                            };
                            (k_next, v_next)
                        }
                        _ => (None, None),
                    };
                    ll.k_win = kw_new;
                    ll.v_win = vw_new;
                } else {
                    // Reconstruct combined logical KV when pinned_prefix_len < sink_len,
                    // compact to [0..pinned_prefix_len) ++ [cur_len - recent_window..cur_len),
                    // and restore AttentionSink's k_sink / k_win partition invariant.
                    let k_full = match (ll.k_sink.as_ref(), ll.k_win.as_ref()) {
                        (Some(ks), Some(kw)) => Some(cat_dim(ctx, &[ks, kw], 0)?),
                        (Some(ks), None) => Some(ks.clone()),
                        (None, Some(kw)) => Some(kw.clone()),
                        (None, None) => None,
                    };
                    let v_full = match (ll.v_sink.as_ref(), ll.v_win.as_ref()) {
                        (Some(vs), Some(vw)) => Some(cat_dim(ctx, &[vs, vw], 0)?),
                        (Some(vs), None) => Some(vs.clone()),
                        (None, Some(vw)) => Some(vw.clone()),
                        (None, None) => None,
                    };
                    let (k_kept, v_kept) = match (k_full.as_ref(), v_full.as_ref()) {
                        (Some(kf), Some(vf)) => {
                            if pinned_prefix_len > 0 && recent_window > 0 {
                                let kp = slice_dim(ctx, kf, 0, 0, pinned_prefix_len)?;
                                let kr = slice_dim(ctx, kf, 0, cur_len - recent_window, cur_len)?;
                                let vp = slice_dim(ctx, vf, 0, 0, pinned_prefix_len)?;
                                let vr = slice_dim(ctx, vf, 0, cur_len - recent_window, cur_len)?;
                                (
                                    Some(cat_dim(ctx, &[&kp, &kr], 0)?),
                                    Some(cat_dim(ctx, &[&vp, &vr], 0)?),
                                )
                            } else if pinned_prefix_len > 0 {
                                (
                                    Some(slice_dim(ctx, kf, 0, 0, pinned_prefix_len)?),
                                    Some(slice_dim(ctx, vf, 0, 0, pinned_prefix_len)?),
                                )
                            } else if recent_window > 0 {
                                (
                                    Some(slice_dim(ctx, kf, 0, cur_len - recent_window, cur_len)?),
                                    Some(slice_dim(ctx, vf, 0, cur_len - recent_window, cur_len)?),
                                )
                            } else {
                                (None, None)
                            }
                        }
                        _ => (None, None),
                    };
                    match (k_kept, v_kept) {
                        (Some(kk), Some(vk)) => {
                            let new_len = kk.dims()[0];
                            if sink_cap > 0 {
                                let take_sink = new_len.min(sink_cap);
                                ll.k_sink = Some(slice_dim(ctx, &kk, 0, 0, take_sink)?);
                                ll.v_sink = Some(slice_dim(ctx, &vk, 0, 0, take_sink)?);
                                if new_len > take_sink {
                                    ll.k_win = Some(slice_dim(ctx, &kk, 0, take_sink, new_len)?);
                                    ll.v_win = Some(slice_dim(ctx, &vk, 0, take_sink, new_len)?);
                                } else {
                                    ll.k_win = None;
                                    ll.v_win = None;
                                }
                            } else {
                                ll.k_sink = None;
                                ll.v_sink = None;
                                ll.k_win = Some(kk);
                                ll.v_win = Some(vk);
                            }
                        }
                        _ => {
                            ll.k_sink = None;
                            ll.v_sink = None;
                            ll.k_win = None;
                            ll.v_win = None;
                        }
                    }
                }
                ll.evictions += evicted;
                seq.layer_kv_lens[li] = ll.sink_len() + ll.win_len();
                if li == 0 {
                    layer0_evicted = evicted;
                }
            }
        }
        Ok(layer0_evicted)
    }

    /// Zero-copy StreamingLLM physical page eviction for `PagedAttentionSink`.
    ///
    /// Whenever dead middle pages exist strictly between `0..sink_blocks` and `first_win_block`
    /// (minus `evict_rollback_margin_blocks`), drains those page IDs from `layer_block_tables[layer_idx]`
    /// and returns them to `paged_pools[layer_idx].free_blocks` in O(1) with ZERO data movement
    /// and bit-exact attention output.
    fn maybe_evict_paged_sink_blocks(
        &mut self,
        layer_idx: usize,
        seq_id: u64,
        eff_win: Option<usize>,
    ) {
        if !matches!(
            self.spec.mode,
            AttentionExecutionMode::PagedAttentionSink { .. }
        ) || !self.physical_evict
        {
            return;
        }
        let Some(w) = eff_win else {
            return;
        };
        if w == 0 {
            return;
        }
        let blk = self.block_size;
        let sink_blocks = self.num_sink_tokens.div_ceil(blk);
        let Some(seq) = self.sequences.get_mut(&seq_id) else {
            return;
        };
        let cur_len = seq.layer_kv_lens[layer_idx];
        if cur_len <= w {
            return;
        }
        let first_win_block = (cur_len - w) / blk;
        let safe_limit = first_win_block.saturating_sub(self.evict_rollback_margin_blocks);
        if safe_limit > sink_blocks {
            let evict_blocks = safe_limit - sink_blocks;
            let pool = &mut self.paged_pools[layer_idx];
            for bid in seq.layer_block_tables[layer_idx]
                .drain(sink_blocks..sink_blocks + evict_blocks)
            {
                pool.free_blocks.push_back(bid);
            }
            let evicted_tokens = evict_blocks * blk;
            seq.layer_kv_lens[layer_idx] -= evicted_tokens;
            seq.layer_evictions[layer_idx] += evicted_tokens;
        }
    }

    /// Appends `k_shd`/`v_shd` for `seq_id` at `layer_idx` and executes causal prefill
    /// attention for `q_shd: [S, H_q, qk_head_dim]`, returning `[S, H_q, v_head_dim]` (F32).
    pub fn prefill_layer(
        &mut self,
        ctx: &ComputeContext,
        layer_idx: usize,
        seq_id: u64,
        q_shd: &DenseTensor,
        k_shd: &DenseTensor,
        v_shd: &DenseTensor,
    ) -> ServeResult<DenseTensor> {
        if layer_idx >= self.num_layers {
            return Err(ServeError::LayerIndexOutOfBounds {
                layer_idx: layer_idx as u16,
                total_layers: self.num_layers as u16,
            });
        }
        let lcfg = self.layer_configs[layer_idx];
        let scale = lcfg.effective_scale();
        let softcap = lcfg.logit_softcap;

        // DuoAttention calibration tap: accumulate middle-context retrieval mass per KV head
        // using original unpadded Q/K before any pruning or head partitioning.
        if let Some(cal) = self.duo_cal.as_mut() {
            let scores = compute_head_retrieval_scores(
                ctx,
                q_shd,
                k_shd,
                cal.obs_window,
                cal.sink_tokens,
                cal.recent_window,
                scale,
                softcap,
            )?
            .to_f32_vec(ctx)?;
            let sums = &mut cal.layer_sums[layer_idx];
            for (dst, &v) in sums.iter_mut().zip(scores.iter()) {
                *dst += v;
            }
            cal.layer_counts[layer_idx] += 1;
        }

        if let Some(duo) = self.duo_runtime.as_mut() {
            return duo.prefill_layer(ctx, layer_idx, seq_id, q_shd, k_shd, v_shd);
        }

        let storage_d = self.layer_storage_dims[layer_idx];
        let s = q_shd.dims()[0];
        let h_q = q_shd.dims()[1];
        let eff_win = merge_sliding_window(self.window_size, lcfg.sliding_window);
        let snap_cfg = self.pruning_policy.snap_kv_config();

        let q_p = pad_last_dim_if_needed(ctx, q_shd, storage_d)?;
        let k_p = pad_last_dim_if_needed(ctx, k_shd, storage_d)?;
        let v_p = pad_last_dim_if_needed(ctx, v_shd, storage_d)?;

        let out = if self.spec.mode.is_paged() {
            // Compute lossless causal prefill attention over all `s` tokens FIRST.
            let prefill_sw = if matches!(
                self.spec.mode,
                AttentionExecutionMode::PagedAttentionSink { .. }
            ) {
                lcfg.sliding_window
            } else {
                eff_win
            };
            let cu = i32_tensor_from_slice(ctx, &[2], &[0, s as i32])?;
            let vp = VarlenFlashAttnParams {
                scale,
                is_causal: true,
                sliding_window: prefill_sw,
                logit_softcap: softcap,
            };
            let attn_out =
                flash_attn_varlen(ctx, q_p.as_ref(), k_p.as_ref(), v_p.as_ref(), &cu, &cu, &vp)?.0;

            let cur_layer_len = self
                .sequences
                .get(&seq_id)
                .ok_or(ServeError::InvalidConfig {
                    reason: "unknown seq_id in prefill_layer",
                })?
                .layer_kv_lens[layer_idx];

            // Decide stored KV tokens: SnapKV observation-window compression takes precedence when
            // s > kv_budget; otherwise PagedAttentionSink physical_evict compacts initial prefill
            // to sink + trailing window.
            let (k_store, v_store, prefill_evicted) =
                if let Some(snap) = snap_cfg.filter(|cfg| s > cfg.kv_budget) {
                    let (k_comp, v_comp) = compress_prefill_kv_snapkv(
                        ctx,
                        q_shd,
                        k_shd,
                        k_p.as_ref(),
                        v_p.as_ref(),
                        snap,
                        scale,
                        softcap,
                    )?;
                    let k_keep = k_comp.dims()[0];
                    (
                        Cow::Owned(k_comp),
                        Cow::Owned(v_comp),
                        s.saturating_sub(k_keep),
                    )
                } else if cur_layer_len == 0
                    && matches!(
                        self.spec.mode,
                        AttentionExecutionMode::PagedAttentionSink { .. }
                    )
                    && self.physical_evict
                {
                    if let Some(w) = eff_win {
                        let keep_cap = self.num_sink_tokens + w;
                        if s > keep_cap {
                            let k_win = slice_dim(ctx, k_p.as_ref(), 0, s - w, s)?;
                            let v_win = slice_dim(ctx, v_p.as_ref(), 0, s - w, s)?;
                            let (kc, vc) = if self.num_sink_tokens > 0 {
                                let k_sink =
                                    slice_dim(ctx, k_p.as_ref(), 0, 0, self.num_sink_tokens)?;
                                let v_sink =
                                    slice_dim(ctx, v_p.as_ref(), 0, 0, self.num_sink_tokens)?;
                                (
                                    cat_dim(ctx, &[&k_sink, &k_win], 0)?,
                                    cat_dim(ctx, &[&v_sink, &v_win], 0)?,
                                )
                            } else {
                                (k_win, v_win)
                            };
                            (Cow::Owned(kc), Cow::Owned(vc), s - keep_cap)
                        } else {
                            (Cow::Borrowed(k_p.as_ref()), Cow::Borrowed(v_p.as_ref()), 0)
                        }
                    } else {
                        (Cow::Borrowed(k_p.as_ref()), Cow::Borrowed(v_p.as_ref()), 0)
                    }
                } else {
                    (Cow::Borrowed(k_p.as_ref()), Cow::Borrowed(v_p.as_ref()), 0)
                };

            let store_len = k_store.dims()[0];
            let (slots, _, new_blocks) =
                self.allocate_layer_slots(layer_idx, seq_id, store_len)?;
            self.paged_pools[layer_idx].reset_block_bounds(ctx, &new_blocks)?;
            let slot_t = i32_tensor_from_slice(ctx, &[slots.len() as i64], &slots)?;
            self.paged_pools[layer_idx].scatter(
                ctx,
                k_store.as_ref(),
                v_store.as_ref(),
                &slot_t,
            )?;
            if prefill_evicted > 0 {
                self.sequences.get_mut(&seq_id).unwrap().layer_evictions[layer_idx] +=
                    prefill_evicted;
            } else if cur_layer_len > 0 {
                self.maybe_evict_paged_sink_blocks(layer_idx, seq_id, eff_win);
            }
            attn_out
        } else {
            // Compute lossless causal prefill attention over full q_p, k_p, v_p FIRST.
            let attn_out = if let Some(tq_cfg) = self.tq_cfg(layer_idx) {
                if matches!(self.spec.mode, AttentionExecutionMode::FlashAttention) {
                    let (k_tq, v_tq) =
                        turboquant_quantize_kv(ctx, k_p.as_ref(), v_p.as_ref(), &tq_cfg)?;
                    let q_4d = q_p.reshape(&[1, s as i64, h_q as i64, storage_d as i64])?;
                    let (out4, _) = turboquant_flash_attention_ex(
                        ctx, &q_4d, &k_tq, &v_tq, true, scale, eff_win, softcap, &tq_cfg,
                    )?;
                    out4.reshape(&[s as i64, h_q as i64, storage_d as i64])?
                } else {
                    let cu = i32_tensor_from_slice(ctx, &[2], &[0, s as i32])?;
                    let vp = VarlenFlashAttnParams {
                        scale,
                        is_causal: true,
                        sliding_window: eff_win,
                        logit_softcap: softcap,
                    };
                    flash_attn_varlen(ctx, q_p.as_ref(), k_p.as_ref(), v_p.as_ref(), &cu, &cu, &vp)?
                        .0
                }
            } else {
                let cu = i32_tensor_from_slice(ctx, &[2], &[0, s as i32])?;
                let vp = VarlenFlashAttnParams {
                    scale,
                    is_causal: true,
                    sliding_window: eff_win,
                    logit_softcap: softcap,
                };
                flash_attn_varlen(ctx, q_p.as_ref(), k_p.as_ref(), v_p.as_ref(), &cu, &cu, &vp)?.0
            };

            let (k_store, v_store, snap_evicted) =
                if let Some(snap) = snap_cfg.filter(|cfg| s > cfg.kv_budget) {
                    let (k_comp, v_comp) = compress_prefill_kv_snapkv(
                        ctx,
                        q_shd,
                        k_shd,
                        k_p.as_ref(),
                        v_p.as_ref(),
                        snap,
                        scale,
                        softcap,
                    )?;
                    let k_keep = k_comp.dims()[0];
                    (
                        Cow::Owned(k_comp),
                        Cow::Owned(v_comp),
                        s.saturating_sub(k_keep),
                    )
                } else {
                    (Cow::Borrowed(k_p.as_ref()), Cow::Borrowed(v_p.as_ref()), 0)
                };

            let s_store = k_store.dims()[0];
            let sink_cap = match self.spec.mode {
                AttentionExecutionMode::AttentionSink {
                    num_sink_tokens, ..
                } => num_sink_tokens,
                _ => 0,
            };
            let seq = self
                .sequences
                .get_mut(&seq_id)
                .ok_or(ServeError::InvalidConfig {
                    reason: "unknown seq_id in prefill_layer",
                })?;
            let ll = &mut seq.linear_layers[layer_idx];
            ll.evictions += snap_evicted;
            if sink_cap > 0 {
                let take_sink = s_store.min(sink_cap);
                ll.k_sink = Some(slice_dim(ctx, k_store.as_ref(), 0, 0, take_sink)?);
                ll.v_sink = Some(slice_dim(ctx, v_store.as_ref(), 0, 0, take_sink)?);
                if s_store > take_sink {
                    let rem = s_store - take_sink;
                    let keep_w = eff_win.map_or(rem, |w| rem.min(w));
                    let w_start = s_store - keep_w;
                    if rem > keep_w {
                        ll.evictions += rem - keep_w;
                    }
                    ll.k_win = Some(slice_dim(ctx, k_store.as_ref(), 0, w_start, s_store)?);
                    ll.v_win = Some(slice_dim(ctx, v_store.as_ref(), 0, w_start, s_store)?);
                } else {
                    ll.k_win = None;
                    ll.v_win = None;
                }
            } else {
                let keep_w = eff_win.map_or(s_store, |w| s_store.min(w));
                let w_start = s_store - keep_w;
                if s_store > keep_w {
                    ll.evictions += s_store - keep_w;
                }
                ll.k_sink = None;
                ll.v_sink = None;
                if w_start == 0 {
                    match (k_store, v_store) {
                        (Cow::Owned(kc), Cow::Owned(vc)) => {
                            ll.k_win = Some(kc);
                            ll.v_win = Some(vc);
                        }
                        (ks, vs) => {
                            ll.k_win = Some(slice_dim(ctx, ks.as_ref(), 0, 0, s_store)?);
                            ll.v_win = Some(slice_dim(ctx, vs.as_ref(), 0, 0, s_store)?);
                        }
                    }
                } else {
                    ll.k_win = Some(slice_dim(ctx, k_store.as_ref(), 0, w_start, s_store)?);
                    ll.v_win = Some(slice_dim(ctx, v_store.as_ref(), 0, w_start, s_store)?);
                }
            }
            seq.layer_kv_lens[layer_idx] = ll.sink_len() + ll.win_len();

            attn_out
        };

        if storage_d > lcfg.v_head_dim {
            Ok(slice_dim(ctx, &out, 2, 0, lcfg.v_head_dim)?)
        } else {
            Ok(out)
        }
    }

    /// Incremental chunked prefill for multi-turn / streaming / multimodal serving.
    ///
    /// - When `seq_id`'s cached KV length at `layer_idx` is `0`: delegates directly to
    ///   [`Self::prefill_layer`], preserving full-causal FlashAttention, SnapKV pruning,
    ///   DuoAttention calibration taps, and initial StreamingLLM compaction.
    /// - When `seq_id`'s cached KV length `P > 0`, execution mode is paged, no sliding-window
    ///   clipping applies (`eff_win.is_none()`), and chunk length `C >= chunked_two_stage_threshold`:
    ///   executes a 2-stage FlashAttention + PagedAttention Cascade LSE merge:
    ///   1. Past KV attention over `[0 .. P)` via `PagedPoolLayer::attend` -> `(o_past, lse_past)`
    ///   2. Intra-chunk causal FlashAttention over `[0 .. C)` via `flash_attn_varlen` -> `(o_new, lse_new)`
    ///   3. Exact FP32 online-softmax merge via `cascade_merge_lse`
    ///   4. Transactional slot allocation and single scatter of `[0 .. C)` into physical pages
    /// - Otherwise (`eff_win.is_some()`, `C < chunked_two_stage_threshold`, or non-paged):
    ///   delegates to [`Self::verify_layer_causal`] + [`Self::maybe_evict_paged_sink_blocks`]
    ///   so sliding-window and `PagedAttentionSink` semantics remain 100% exact.
    pub fn append_prefill_layer(
        &mut self,
        ctx: &ComputeContext,
        layer_idx: usize,
        seq_id: u64,
        q_shd: &DenseTensor,
        k_shd: &DenseTensor,
        v_shd: &DenseTensor,
    ) -> ServeResult<DenseTensor> {
        if layer_idx >= self.num_layers {
            return Err(ServeError::LayerIndexOutOfBounds {
                layer_idx: layer_idx as u16,
                total_layers: self.num_layers as u16,
            });
        }
        if let Some(duo) = self.duo_runtime.as_mut() {
            duo.set_chunked_two_stage_threshold(self.chunked_two_stage_threshold);
            return duo.append_prefill_layer(ctx, layer_idx, seq_id, q_shd, k_shd, v_shd);
        }
        let cur_len = self
            .sequences
            .get(&seq_id)
            .ok_or(ServeError::InvalidConfig {
                reason: "unknown seq_id in append_prefill_layer",
            })?
            .layer_kv_lens[layer_idx];
        if cur_len == 0 {
            return self.prefill_layer(ctx, layer_idx, seq_id, q_shd, k_shd, v_shd);
        }
        let c = q_shd.dims()[0];
        if c == 0 {
            return Err(ServeError::InvalidConfig {
                reason: "append_prefill_layer requires at least 1 token",
            });
        }
        let lcfg = self.layer_configs[layer_idx];
        let eff_win = merge_sliding_window(self.window_size, lcfg.sliding_window);

        if self.spec.mode.is_paged()
            && eff_win.is_none()
            && c >= self.chunked_two_stage_threshold
        {
            if q_shd.rank() != 3 || k_shd.rank() != 3 || v_shd.rank() != 3 {
                return Err(ServeError::InvalidConfig {
                    reason: "append_prefill_layer expects 3D Q/K/V tensors [C, H, D]",
                });
            }
            if k_shd.dims()[0] != c || v_shd.dims()[0] != c {
                return Err(ServeError::InvalidConfig {
                    reason: "append_prefill_layer Q/K/V sequence lengths must match",
                });
            }
            let storage_d = self.layer_storage_dims[layer_idx];
            let scale = lcfg.effective_scale();
            let softcap = lcfg.logit_softcap;
            let blk = self.block_size;

            // Transactional OOM pre-check before launching Stages 1-3.
            let (past_bt, prev_blocks) = {
                let seq = &self.sequences[&seq_id];
                let bt = seq.layer_block_tables[layer_idx].clone();
                let cur_blocks = bt.len();
                let needed_blocks = (cur_len + c).div_ceil(blk);
                let extra = needed_blocks.saturating_sub(cur_blocks);
                let avail = self.paged_pools[layer_idx].free_blocks.len();
                if avail < extra {
                    return Err(ServeError::KvPoolExhausted {
                        requested: extra as u32,
                        free: avail as u32,
                    });
                }
                (bt, cur_blocks)
            };

            let q_p = pad_last_dim_if_needed(ctx, q_shd, storage_d)?;
            let k_p = pad_last_dim_if_needed(ctx, k_shd, storage_d)?;
            let v_p = pad_last_dim_if_needed(ctx, v_shd, storage_d)?;

            // Stage 1: Past KV Attention over `[0 .. P)` BEFORE scattering new chunk.
            let max_blocks = past_bt.len().max(1);
            let mut bt_past = vec![0i32; c * max_blocks];
            for qi in 0..c {
                for (j, &bid) in past_bt.iter().enumerate() {
                    bt_past[qi * max_blocks + j] = bid;
                }
            }
            let bt_past_t =
                i32_tensor_from_slice(ctx, &[c as i64, max_blocks as i64], &bt_past)?;
            let cl_past_t =
                i32_tensor_from_slice(ctx, &[c as i64], &vec![cur_len as i32; c])?;
            let splits = self.resolve_splits(cur_len);
            let (o_past, lse_past) = self.paged_pools[layer_idx].attend(
                ctx,
                q_p.as_ref(),
                &bt_past_t,
                &cl_past_t,
                splits,
                scale,
                None,
                0,
                softcap,
            )?;

            // Stage 2: Intra-Chunk Causal FlashAttention over new `[0 .. C)`.
            let cu_c = i32_tensor_from_slice(ctx, &[2], &[0, c as i32])?;
            let vp = VarlenFlashAttnParams {
                scale,
                is_causal: true,
                sliding_window: None,
                logit_softcap: softcap,
            };
            let (o_new, lse_new) = flash_attn_varlen(
                ctx,
                q_p.as_ref(),
                k_p.as_ref(),
                v_p.as_ref(),
                &cu_c,
                &cu_c,
                &vp,
            )?;

            // Stage 3: Exact FP32 Online-Softmax LSE Merge.
            let (out_merged, _lse_total) =
                cascade_merge_lse(ctx, &o_past, &lse_past, &o_new, &lse_new)?;

            // Stage 4: Scatter New Chunk `[0 .. C)` Once into Physical Pages.
            let (slots, _, new_blocks) = self.allocate_layer_slots(layer_idx, seq_id, c)?;
            if let Err(err) = self.paged_pools[layer_idx].reset_block_bounds(ctx, &new_blocks) {
                self.rollback_layer_allocation(layer_idx, seq_id, cur_len, prev_blocks);
                return Err(err);
            }
            let slot_t = match i32_tensor_from_slice(ctx, &[slots.len() as i64], &slots) {
                Ok(t) => t,
                Err(err) => {
                    self.rollback_layer_allocation(layer_idx, seq_id, cur_len, prev_blocks);
                    return Err(err.into());
                }
            };
            if let Err(err) =
                self.paged_pools[layer_idx].scatter(ctx, k_p.as_ref(), v_p.as_ref(), &slot_t)
            {
                self.rollback_layer_allocation(layer_idx, seq_id, cur_len, prev_blocks);
                return Err(err);
            }

            return if storage_d > lcfg.v_head_dim {
                Ok(slice_dim(ctx, &out_merged, 2, 0, lcfg.v_head_dim)?)
            } else {
                Ok(out_merged)
            };
        }

        let out = self.verify_layer_causal(ctx, layer_idx, seq_id, q_shd, k_shd, v_shd)?;
        self.maybe_evict_paged_sink_blocks(layer_idx, seq_id, eff_win);
        Ok(out)
    }

    /// Executes batched 1-token decode across `seq_ids` at `layer_idx`.
    /// `q_bhd: [B, H_q, qk_head_dim]`, `k_bhd`/`v_bhd` -> returns `[B, H_q, v_head_dim]`.
    pub fn decode_layer_batch(
        &mut self,
        ctx: &ComputeContext,
        layer_idx: usize,
        seq_ids: &[u64],
        q_bhd: &DenseTensor,
        k_bhd: &DenseTensor,
        v_bhd: &DenseTensor,
    ) -> ServeResult<DenseTensor> {
        if let Some(duo) = self.duo_runtime.as_mut() {
            return duo.decode_layer_batch(ctx, layer_idx, seq_ids, q_bhd, k_bhd, v_bhd);
        }
        let lcfg = self.layer_configs[layer_idx];
        let storage_d = self.layer_storage_dims[layer_idx];
        let b = seq_ids.len();
        let h_q = q_bhd.dims()[1];
        let scale = lcfg.effective_scale();
        let eff_win = merge_sliding_window(self.window_size, lcfg.sliding_window);
        let softcap = lcfg.logit_softcap;

        let q_p = pad_last_dim_if_needed(ctx, q_bhd, storage_d)?;
        let k_p = pad_last_dim_if_needed(ctx, k_bhd, storage_d)?;
        let v_p = pad_last_dim_if_needed(ctx, v_bhd, storage_d)?;

        let out = if self.spec.mode.is_paged() {
            let blk = self.block_size;
            // Pre-verify combined pool capacity across the batch before allocating any sequence.
            let mut total_extra = 0usize;
            for &sid in seq_ids {
                let seq = self.sequences.get(&sid).ok_or(ServeError::InvalidConfig {
                    reason: "unknown seq_id in decode_layer_batch",
                })?;
                let end = seq.layer_kv_lens[layer_idx] + 1;
                let needed = end.div_ceil(blk);
                total_extra += needed.saturating_sub(seq.layer_block_tables[layer_idx].len());
            }
            let avail = self.paged_pools[layer_idx].free_blocks.len();
            if avail < total_extra {
                return Err(ServeError::KvPoolExhausted {
                    requested: total_extra as u32,
                    free: avail as u32,
                });
            }

            let mut slots = Vec::with_capacity(b);
            let mut new_blocks = Vec::new();
            for &sid in seq_ids {
                let (s_slots, _, seq_new_blocks) = self.allocate_layer_slots(layer_idx, sid, 1)?;
                slots.push(s_slots[0]);
                new_blocks.extend(seq_new_blocks);
            }
            self.paged_pools[layer_idx].reset_block_bounds(ctx, &new_blocks)?;
            let slot_t = i32_tensor_from_slice(ctx, &[b as i64], &slots)?;
            self.paged_pools[layer_idx].scatter(ctx, k_p.as_ref(), v_p.as_ref(), &slot_t)?;

            // Zero-copy physical page eviction after scatter, before attend.
            for &sid in seq_ids {
                self.maybe_evict_paged_sink_blocks(layer_idx, sid, eff_win);
            }

            let mut max_blocks = 1usize;
            let mut max_ctx = 0usize;
            let mut any_sparse = false;
            let sparse_min = self
                .block_sparse
                .map(|c| c.effective_min_blocks())
                .unwrap_or(usize::MAX);
            for &sid in seq_ids {
                let seq = &self.sequences[&sid];
                let n_blks = seq.layer_block_tables[layer_idx].len();
                max_blocks = max_blocks.max(n_blks);
                max_ctx = max_ctx.max(seq.layer_kv_lens[layer_idx]);
                if n_blks >= sparse_min {
                    any_sparse = true;
                }
            }

            if let (true, Some(bs_cfg)) = (
                any_sparse && self.paged_pools[layer_idx].block_bounds.is_some(),
                self.block_sparse,
            ) {
                let mut bt = vec![0i32; b * max_blocks];
                let mut num_blks = Vec::with_capacity(b);
                for (bi, &sid) in seq_ids.iter().enumerate() {
                    let seq = &self.sequences[&sid];
                    for (j, &bid) in seq.layer_block_tables[layer_idx].iter().enumerate() {
                        bt[bi * max_blocks + j] = bid;
                    }
                    num_blks.push(seq.layer_block_tables[layer_idx].len() as i32);
                }
                let bt_t = i32_tensor_from_slice(ctx, &[b as i64, max_blocks as i64], &bt)?;
                let num_blks_t = i32_tensor_from_slice(ctx, &[b as i64], &num_blks)?;
                let q_f32: Cow<'_, DenseTensor> = if q_p.dtype() == ScalarDType::F32 {
                    Cow::Borrowed(q_p.as_ref())
                } else {
                    Cow::Owned(q_p.cast(ctx, ScalarDType::F32)?)
                };
                let scores = {
                    let bounds = self.paged_pools[layer_idx]
                        .block_bounds
                        .as_ref()
                        .ok_or(ServeError::InvalidConfig {
                            reason: "missing block bounds for block-sparse decode",
                        })?;
                    quest_block_sparse_scores(
                        ctx,
                        q_f32.as_ref(),
                        &bounds.k_block_min,
                        &bounds.k_block_max,
                        &bt_t,
                        &num_blks_t,
                        scale,
                    )?
                    .to_f32_vec(ctx)?
                };

                let h_kv = lcfg.num_kv_heads;
                let mut sel_per_seq: Vec<(Vec<i32>, usize)> = Vec::with_capacity(b);
                let mut max_sel_blocks = 1usize;
                let mut max_sel_ctx = 0usize;
                for (bi, &sid) in seq_ids.iter().enumerate() {
                    let seq = &self.sequences[&sid];
                    let seq_bt = &seq.layer_block_tables[layer_idx];
                    let ctx_len = seq.layer_kv_lens[layer_idx];
                    self.sparse_candidate_blocks += seq_bt.len() as u64;
                    let (sel_blocks, sel_ctx_len) = select_sparse_blocks_for_seq(
                        seq_bt,
                        ctx_len,
                        blk,
                        &scores,
                        bi,
                        h_kv,
                        max_blocks,
                        bs_cfg,
                    );
                    self.sparse_attended_blocks += sel_blocks.len() as u64;
                    max_sel_blocks = max_sel_blocks.max(sel_blocks.len());
                    max_sel_ctx = max_sel_ctx.max(sel_ctx_len);
                    sel_per_seq.push((sel_blocks, sel_ctx_len));
                }
                self.sparse_decode_calls += 1;

                let mut sel_bt = vec![0i32; b * max_sel_blocks];
                let mut sel_cl = Vec::with_capacity(b);
                for (bi, (s_bt, s_cl)) in sel_per_seq.iter().enumerate() {
                    for (j, &bid) in s_bt.iter().enumerate() {
                        sel_bt[bi * max_sel_blocks + j] = bid;
                    }
                    sel_cl.push(*s_cl as i32);
                }
                let sel_bt_t =
                    i32_tensor_from_slice(ctx, &[b as i64, max_sel_blocks as i64], &sel_bt)?;
                let sel_cl_t = i32_tensor_from_slice(ctx, &[b as i64], &sel_cl)?;
                let splits = self.resolve_splits(max_sel_ctx);
                self.paged_pools[layer_idx]
                    .attend(
                        ctx,
                        q_p.as_ref(),
                        &sel_bt_t,
                        &sel_cl_t,
                        splits,
                        scale,
                        None,
                        0,
                        softcap,
                    )?
                    .0
            } else {
                let mut bt = vec![0i32; b * max_blocks];
                let mut cl = Vec::with_capacity(b);
                for (bi, &sid) in seq_ids.iter().enumerate() {
                    let seq = &self.sequences[&sid];
                    for (j, &bid) in seq.layer_block_tables[layer_idx].iter().enumerate() {
                        bt[bi * max_blocks + j] = bid;
                    }
                    cl.push(seq.layer_kv_lens[layer_idx] as i32);
                }
                let bt_t = i32_tensor_from_slice(ctx, &[b as i64, max_blocks as i64], &bt)?;
                let cl_t = i32_tensor_from_slice(ctx, &[b as i64], &cl)?;
                let eff_max_ctx = if matches!(
                    self.spec.mode,
                    AttentionExecutionMode::PagedAttentionSink { .. }
                ) {
                    eff_win.map_or(max_ctx, |w| max_ctx.min(self.num_sink_tokens + w))
                } else {
                    max_ctx
                };
                let splits = self.resolve_splits(eff_max_ctx);
                self.paged_pools[layer_idx]
                    .attend(
                        ctx,
                        q_p.as_ref(),
                        &bt_t,
                        &cl_t,
                        splits,
                        scale,
                        eff_win,
                        self.num_sink_tokens,
                        softcap,
                    )?
                    .0
            }
        } else {
            let sink_cap = self.num_sink_tokens;
            let tq_cfg = self.tq_cfg(layer_idx);
            let mut outs = Vec::with_capacity(b);

            for (bi, &sid) in seq_ids.iter().enumerate() {
                let qi = slice_dim(ctx, q_p.as_ref(), 0, bi, bi + 1)?;
                let ki = slice_dim(ctx, k_p.as_ref(), 0, bi, bi + 1)?;
                let vi = slice_dim(ctx, v_p.as_ref(), 0, bi, bi + 1)?;
                let seq = self
                    .sequences
                    .get_mut(&sid)
                    .ok_or(ServeError::InvalidConfig {
                        reason: "unknown seq_id in decode_layer_batch",
                    })?;
                let ll = &mut seq.linear_layers[layer_idx];

                append_linear_kv(ctx, ll, &ki, &vi, sink_cap, eff_win)?;
                seq.layer_kv_lens[layer_idx] = ll.sink_len() + ll.win_len();

                let out_i = if sink_cap > 0 {
                    let s_n = ll.sink_len();
                    if let (Some(ks), Some(vs)) = (ll.k_sink.as_ref(), ll.v_sink.as_ref()) {
                        if let (Some(kw), Some(vw)) = (ll.k_win.as_ref(), ll.v_win.as_ref()) {
                            if let Some(cfg) = tq_cfg {
                                if self.fp32_sinks {
                                    let (kw_tq, vw_tq) =
                                        turboquant_quantize_kv(ctx, kw, vw, &cfg)?;
                                    turboquant_sink_attention_ex(
                                        ctx, &qi, ks, vs, &kw_tq, &vw_tq, scale, softcap, &cfg,
                                    )?
                                    .0
                                } else {
                                    let k_cat = cat_dim(ctx, &[ks, kw], 0)?;
                                    let v_cat = cat_dim(ctx, &[vs, vw], 0)?;
                                    let (kc_tq, vc_tq) =
                                        turboquant_quantize_kv(ctx, &k_cat, &v_cat, &cfg)?;
                                    let q4 =
                                        qi.reshape(&[1, 1, h_q as i64, storage_d as i64])?;
                                    turboquant_flash_attention_ex(
                                        ctx, &q4, &kc_tq, &vc_tq, false, scale, None, softcap,
                                        &cfg,
                                    )?
                                    .0
                                    .reshape(&[1, h_q as i64, storage_d as i64])?
                                }
                            } else {
                                attention_sink_decode_ex(ctx, &qi, ks, vs, kw, vw, scale, softcap)?
                                    .0
                            }
                        } else {
                            let cu_q = i32_tensor_from_slice(ctx, &[2], &[0, 1])?;
                            let cu_s = i32_tensor_from_slice(ctx, &[2], &[0, s_n as i32])?;
                            let vp = VarlenFlashAttnParams {
                                scale,
                                is_causal: false,
                                sliding_window: None,
                                logit_softcap: softcap,
                            };
                            flash_attn_varlen(ctx, &qi, ks, vs, &cu_q, &cu_s, &vp)?.0
                        }
                    } else {
                        DenseTensor::zeros(
                            ctx,
                            &[1, h_q as i64, storage_d as i64],
                            ScalarDType::F32,
                        )?
                    }
                } else {
                    let kw = ll.k_win.as_ref().unwrap();
                    let vw = ll.v_win.as_ref().unwrap();
                    if let Some(cfg) = tq_cfg {
                        let (kw_tq, vw_tq) = turboquant_quantize_kv(ctx, kw, vw, &cfg)?;
                        let q4 = qi.reshape(&[1, 1, h_q as i64, storage_d as i64])?;
                        turboquant_flash_attention_ex(
                            ctx, &q4, &kw_tq, &vw_tq, false, scale, eff_win, softcap, &cfg,
                        )?
                        .0
                        .reshape(&[1, h_q as i64, storage_d as i64])?
                    } else {
                        let cu_q = i32_tensor_from_slice(ctx, &[2], &[0, 1])?;
                        let cu_k = i32_tensor_from_slice(ctx, &[2], &[0, kw.dims()[0] as i32])?;
                        let vp = VarlenFlashAttnParams {
                            scale,
                            is_causal: false,
                            sliding_window: eff_win,
                            logit_softcap: softcap,
                        };
                        flash_attn_varlen(ctx, &qi, kw, vw, &cu_q, &cu_k, &vp)?.0
                    }
                };
                outs.push(out_i);
            }
            if b == 1 {
                outs.pop().unwrap()
            } else {
                let refs: Vec<&DenseTensor> = outs.iter().collect();
                cat_dim(ctx, &refs, 0)?
            }
        };

        if storage_d > lcfg.v_head_dim {
            Ok(slice_dim(ctx, &out, 2, 0, lcfg.v_head_dim)?)
        } else {
            Ok(out)
        }
    }

    /// Zero-copy shared-prefix Cascade LSE batched 1-token decode across `suffix_seq_ids` at
    /// `layer_idx`, sharing `prefix_seq_id`'s physical KV pages without duplicating prefix KV!
    ///
    /// Scatters the new `(k_bhd, v_bhd)` decode token into each `suffix_seq_id`'s own suffix
    /// pages, attends `q_bhd` against `prefix_seq_id`'s shared pages (`o_pref, lse_pref`),
    /// attends `q_bhd` against each `suffix_seq_id`'s suffix pages (`o_suff, lse_suff`), and
    /// merges both stages with exact FP32 online-softmax `synop_compute::cascade_merge_lse`.
    #[allow(clippy::too_many_arguments)]
    pub fn attend_cascade_prefix_batch(
        &mut self,
        ctx: &ComputeContext,
        layer_idx: usize,
        prefix_seq_id: u64,
        suffix_seq_ids: &[u64],
        q_bhd: &DenseTensor,
        k_bhd: &DenseTensor,
        v_bhd: &DenseTensor,
    ) -> ServeResult<DenseTensor> {
        if layer_idx >= self.num_layers {
            return Err(ServeError::LayerIndexOutOfBounds {
                layer_idx: layer_idx as u16,
                total_layers: self.num_layers as u16,
            });
        }
        if let Some(duo) = self.duo_runtime.as_mut() {
            return duo.attend_cascade_prefix_batch(
                ctx,
                layer_idx,
                prefix_seq_id,
                suffix_seq_ids,
                q_bhd,
                k_bhd,
                v_bhd,
            );
        }
        if !self.spec.mode.is_paged() {
            return Err(ServeError::InvalidConfig {
                reason: "attend_cascade_prefix_batch requires a paged execution mode",
            });
        }
        let b = suffix_seq_ids.len();
        if b == 0 {
            return Err(ServeError::InvalidConfig {
                reason: "attend_cascade_prefix_batch requires non-empty suffix_seq_ids",
            });
        }
        if q_bhd.rank() != 3 || k_bhd.rank() != 3 || v_bhd.rank() != 3 {
            return Err(ServeError::InvalidConfig {
                reason: "attend_cascade_prefix_batch expects 3D Q/K/V tensors [B, H, D]",
            });
        }
        if q_bhd.dims()[0] != b || k_bhd.dims()[0] != b || v_bhd.dims()[0] != b {
            return Err(ServeError::InvalidConfig {
                reason: "attend_cascade_prefix_batch batch dim must match suffix_seq_ids.len()",
            });
        }
        if !self.sequences.contains_key(&prefix_seq_id) {
            return Err(ServeError::InvalidConfig {
                reason: "unknown prefix_seq_id in attend_cascade_prefix_batch",
            });
        }
        for i in 0..b {
            if suffix_seq_ids[i] == prefix_seq_id {
                return Err(ServeError::InvalidConfig {
                    reason: "prefix_seq_id must be distinct from suffix_seq_ids",
                });
            }
            for j in (i + 1)..b {
                if suffix_seq_ids[i] == suffix_seq_ids[j] {
                    return Err(ServeError::InvalidConfig {
                        reason: "duplicate suffix_seq_id in attend_cascade_prefix_batch",
                    });
                }
            }
        }

        let lcfg = self.layer_configs[layer_idx];
        let storage_d = self.layer_storage_dims[layer_idx];
        let h_q = q_bhd.dims()[1];
        let scale = lcfg.effective_scale();
        let eff_win = merge_sliding_window(self.window_size, lcfg.sliding_window);
        let softcap = lcfg.logit_softcap;
        let blk = self.block_size;

        // Pre-verify all suffix sequences exist and combined pool capacity fits before mutating.
        let mut total_extra = 0usize;
        for &sid in suffix_seq_ids {
            let seq = self.sequences.get(&sid).ok_or(ServeError::InvalidConfig {
                reason: "unknown suffix seq_id in attend_cascade_prefix_batch",
            })?;
            let end = seq.layer_kv_lens[layer_idx] + 1;
            let needed = end.div_ceil(blk);
            total_extra += needed.saturating_sub(seq.layer_block_tables[layer_idx].len());
        }
        let avail = self.paged_pools[layer_idx].free_blocks.len();
        if avail < total_extra {
            return Err(ServeError::KvPoolExhausted {
                requested: total_extra as u32,
                free: avail as u32,
            });
        }

        let q_p = pad_last_dim_if_needed(ctx, q_bhd, storage_d)?;
        let k_p = pad_last_dim_if_needed(ctx, k_bhd, storage_d)?;
        let v_p = pad_last_dim_if_needed(ctx, v_bhd, storage_d)?;

        // Scatter the new decode token into each suffix sequence's own pages.
        let mut slots = Vec::with_capacity(b);
        let mut new_blocks = Vec::new();
        for &sid in suffix_seq_ids {
            let (s_slots, _, seq_new_blocks) = self.allocate_layer_slots(layer_idx, sid, 1)?;
            slots.push(s_slots[0]);
            new_blocks.extend(seq_new_blocks);
        }
        self.paged_pools[layer_idx].reset_block_bounds(ctx, &new_blocks)?;
        let slot_t = i32_tensor_from_slice(ctx, &[b as i64], &slots)?;
        self.paged_pools[layer_idx].scatter(ctx, k_p.as_ref(), v_p.as_ref(), &slot_t)?;

        let (pref_bt, pref_len) = {
            let pseq = &self.sequences[&prefix_seq_id];
            (
                pseq.layer_block_tables[layer_idx].clone(),
                pseq.layer_kv_lens[layer_idx],
            )
        };

        // Stage 2: attend `q_p` against each suffix sequence's suffix pages.
        let mut max_suff_blocks = 1usize;
        let mut max_suff_ctx = 0usize;
        let mut suff_lens = Vec::with_capacity(b);
        for &sid in suffix_seq_ids {
            let seq = &self.sequences[&sid];
            max_suff_blocks = max_suff_blocks.max(seq.layer_block_tables[layer_idx].len());
            let slen = seq.layer_kv_lens[layer_idx];
            max_suff_ctx = max_suff_ctx.max(slen);
            suff_lens.push(slen);
        }
        let mut bt_suff = vec![0i32; b * max_suff_blocks];
        let mut cl_suff = Vec::with_capacity(b);
        for (bi, &sid) in suffix_seq_ids.iter().enumerate() {
            let seq = &self.sequences[&sid];
            for (j, &bid) in seq.layer_block_tables[layer_idx].iter().enumerate() {
                bt_suff[bi * max_suff_blocks + j] = bid;
            }
            cl_suff.push(suff_lens[bi] as i32);
        }
        let bt_suff_t = i32_tensor_from_slice(ctx, &[b as i64, max_suff_blocks as i64], &bt_suff)?;
        let cl_suff_t = i32_tensor_from_slice(ctx, &[b as i64], &cl_suff)?;
        let suff_sink = if eff_win.is_some() {
            self.num_sink_tokens.saturating_sub(pref_len)
        } else {
            0
        };
        let suff_splits = self.resolve_splits(max_suff_ctx);
        let (o_suff, lse_suff) = self.paged_pools[layer_idx].attend(
            ctx,
            q_p.as_ref(),
            &bt_suff_t,
            &cl_suff_t,
            suff_splits,
            scale,
            eff_win,
            suff_sink,
            softcap,
        )?;

        // Stage 1 (shared prefix) + Stage 3 (exact FP32 online-softmax Cascade LSE merge).
        let out = if pref_len == 0 {
            o_suff
        } else if let Some(w) = eff_win {
            let pref_wins: Vec<usize> = suff_lens.iter().map(|&sl| w.saturating_sub(sl)).collect();
            let uniform_pw = pref_wins.iter().all(|&pw| pw == pref_wins[0]);
            let pref_blocks = pref_bt.len().max(1);
            if uniform_pw {
                let pw = pref_wins[0];
                if pw == 0 {
                    let sink_in_pref = self.num_sink_tokens.min(pref_len);
                    if sink_in_pref == 0 {
                        o_suff
                    } else {
                        let mut bt_pref = vec![0i32; b * pref_blocks];
                        for bi in 0..b {
                            for (j, &bid) in pref_bt.iter().enumerate() {
                                bt_pref[bi * pref_blocks + j] = bid;
                            }
                        }
                        let bt_pref_t =
                            i32_tensor_from_slice(ctx, &[b as i64, pref_blocks as i64], &bt_pref)?;
                        let cl_pref_t =
                            i32_tensor_from_slice(ctx, &[b as i64], &vec![sink_in_pref as i32; b])?;
                        let pref_splits = self.resolve_splits(sink_in_pref);
                        let (o_pref, lse_pref) = self.paged_pools[layer_idx].attend(
                            ctx,
                            q_p.as_ref(),
                            &bt_pref_t,
                            &cl_pref_t,
                            pref_splits,
                            scale,
                            None,
                            0,
                            softcap,
                        )?;
                        cascade_merge_lse(ctx, &o_pref, &lse_pref, &o_suff, &lse_suff)?.0
                    }
                } else {
                    let mut bt_pref = vec![0i32; b * pref_blocks];
                    for bi in 0..b {
                        for (j, &bid) in pref_bt.iter().enumerate() {
                            bt_pref[bi * pref_blocks + j] = bid;
                        }
                    }
                    let bt_pref_t =
                        i32_tensor_from_slice(ctx, &[b as i64, pref_blocks as i64], &bt_pref)?;
                    let cl_pref_t =
                        i32_tensor_from_slice(ctx, &[b as i64], &vec![pref_len as i32; b])?;
                    let eff_pref_ctx = pref_len.min(self.num_sink_tokens + pw);
                    let pref_splits = self.resolve_splits(eff_pref_ctx);
                    let (o_pref, lse_pref) = self.paged_pools[layer_idx].attend(
                        ctx,
                        q_p.as_ref(),
                        &bt_pref_t,
                        &cl_pref_t,
                        pref_splits,
                        scale,
                        Some(pw),
                        self.num_sink_tokens,
                        softcap,
                    )?;
                    cascade_merge_lse(ctx, &o_pref, &lse_pref, &o_suff, &lse_suff)?.0
                }
            } else {
                let mut bt_one = vec![0i32; pref_blocks];
                for (j, &bid) in pref_bt.iter().enumerate() {
                    bt_one[j] = bid;
                }
                let bt_pref_1 = i32_tensor_from_slice(ctx, &[1, pref_blocks as i64], &bt_one)?;
                let mut o_prefs = Vec::with_capacity(b);
                let mut lse_prefs = Vec::with_capacity(b);
                for (bi, &pw) in pref_wins.iter().enumerate() {
                    let qi = slice_dim(ctx, q_p.as_ref(), 0, bi, bi + 1)?;
                    let (op, lp) = if pw == 0 {
                        let sink_in_pref = self.num_sink_tokens.min(pref_len);
                        if sink_in_pref == 0 {
                            (
                                DenseTensor::zeros(
                                    ctx,
                                    &[1, h_q as i64, storage_d as i64],
                                    ScalarDType::F32,
                                )?,
                                DenseTensor::from_f32_slice(
                                    ctx,
                                    &[1, h_q as i64],
                                    &vec![f32::NEG_INFINITY; h_q],
                                )?,
                            )
                        } else {
                            let cl_1 = i32_tensor_from_slice(ctx, &[1], &[sink_in_pref as i32])?;
                            let sp = self.resolve_splits(sink_in_pref);
                            self.paged_pools[layer_idx].attend(
                                ctx, &qi, &bt_pref_1, &cl_1, sp, scale, None, 0, softcap,
                            )?
                        }
                    } else {
                        let cl_1 = i32_tensor_from_slice(ctx, &[1], &[pref_len as i32])?;
                        let sp = self.resolve_splits(pref_len.min(self.num_sink_tokens + pw));
                        self.paged_pools[layer_idx].attend(
                            ctx,
                            &qi,
                            &bt_pref_1,
                            &cl_1,
                            sp,
                            scale,
                            Some(pw),
                            self.num_sink_tokens,
                            softcap,
                        )?
                    };
                    o_prefs.push(op);
                    lse_prefs.push(lp);
                }
                let o_refs: Vec<&DenseTensor> = o_prefs.iter().collect();
                let l_refs: Vec<&DenseTensor> = lse_prefs.iter().collect();
                let o_pref = cat_dim(ctx, &o_refs, 0)?;
                let lse_pref = cat_dim(ctx, &l_refs, 0)?;
                cascade_merge_lse(ctx, &o_pref, &lse_pref, &o_suff, &lse_suff)?.0
            }
        } else {
            // Fast path: full-context CascadePrefixPaged / PagedAttention (zero prefix duplication!).
            let pref_blocks = pref_bt.len().max(1);
            let mut bt_pref = vec![0i32; b * pref_blocks];
            for bi in 0..b {
                for (j, &bid) in pref_bt.iter().enumerate() {
                    bt_pref[bi * pref_blocks + j] = bid;
                }
            }
            let bt_pref_t = i32_tensor_from_slice(ctx, &[b as i64, pref_blocks as i64], &bt_pref)?;
            let cl_pref_t = i32_tensor_from_slice(ctx, &[b as i64], &vec![pref_len as i32; b])?;
            let pref_splits = self.resolve_splits(pref_len);
            let (o_pref, lse_pref) = self.paged_pools[layer_idx].attend(
                ctx,
                q_p.as_ref(),
                &bt_pref_t,
                &cl_pref_t,
                pref_splits,
                scale,
                None,
                0,
                softcap,
            )?;
            cascade_merge_lse(ctx, &o_pref, &lse_pref, &o_suff, &lse_suff)?.0
        };

        if storage_d > lcfg.v_head_dim {
            Ok(slice_dim(ctx, &out, 2, 0, lcfg.v_head_dim)?)
        } else {
            Ok(out)
        }
    }

    /// Causal K-token verification pass (used by MTP / speculative decoding).
    /// `q_khd: [K, H_q, qk_head_dim]`, `k_khd`/`v_khd` -> returns `[K, H_q, v_head_dim]`.
    pub fn verify_layer_causal(
        &mut self,
        ctx: &ComputeContext,
        layer_idx: usize,
        seq_id: u64,
        q_khd: &DenseTensor,
        k_khd: &DenseTensor,
        v_khd: &DenseTensor,
    ) -> ServeResult<DenseTensor> {
        if let Some(duo) = self.duo_runtime.as_mut() {
            return duo.verify_layer_causal(ctx, layer_idx, seq_id, q_khd, k_khd, v_khd);
        }
        let lcfg = self.layer_configs[layer_idx];
        let storage_d = self.layer_storage_dims[layer_idx];
        let k_len = q_khd.dims()[0];
        let scale = lcfg.effective_scale();
        let eff_win = merge_sliding_window(self.window_size, lcfg.sliding_window);
        let softcap = lcfg.logit_softcap;

        if self.spec.mode.is_paged() {
            let q_p = pad_last_dim_if_needed(ctx, q_khd, storage_d)?;
            let k_p = pad_last_dim_if_needed(ctx, k_khd, storage_d)?;
            let v_p = pad_last_dim_if_needed(ctx, v_khd, storage_d)?;
            let (slots, start_len, new_blocks) =
                self.allocate_layer_slots(layer_idx, seq_id, k_len)?;
            self.paged_pools[layer_idx].reset_block_bounds(ctx, &new_blocks)?;
            let block_table = self.sequences[&seq_id].layer_block_tables[layer_idx].clone();
            let slot_t = i32_tensor_from_slice(ctx, &[slots.len() as i64], &slots)?;
            self.paged_pools[layer_idx].scatter(ctx, k_p.as_ref(), v_p.as_ref(), &slot_t)?;
            let max_blocks = block_table.len().max(1);
            let mut bt = vec![0i32; k_len * max_blocks];
            let mut cl = Vec::with_capacity(k_len);
            for qi in 0..k_len {
                for (j, &bid) in block_table.iter().enumerate() {
                    bt[qi * max_blocks + j] = bid;
                }
                cl.push((start_len + qi + 1) as i32);
            }
            let bt_t = i32_tensor_from_slice(ctx, &[k_len as i64, max_blocks as i64], &bt)?;
            let cl_t = i32_tensor_from_slice(ctx, &[k_len as i64], &cl)?;
            let max_ctx = start_len + k_len;
            let eff_max_ctx = if matches!(
                self.spec.mode,
                AttentionExecutionMode::PagedAttentionSink { .. }
            ) {
                eff_win.map_or(max_ctx, |w| max_ctx.min(self.num_sink_tokens + w))
            } else {
                max_ctx
            };
            let splits = self.resolve_splits(eff_max_ctx);
            let out = self.paged_pools[layer_idx]
                .attend(
                    ctx,
                    q_p.as_ref(),
                    &bt_t,
                    &cl_t,
                    splits,
                    scale,
                    eff_win,
                    self.num_sink_tokens,
                    softcap,
                )?
                .0;
            return if storage_d > lcfg.v_head_dim {
                Ok(slice_dim(ctx, &out, 2, 0, lcfg.v_head_dim)?)
            } else {
                Ok(out)
            };
        }

        // Non-paged: run token-by-token through `decode_layer_batch` (exact causal semantics)
        let mut outs = Vec::with_capacity(k_len);
        for ti in 0..k_len {
            let qt = slice_dim(ctx, q_khd, 0, ti, ti + 1)?;
            let kt = slice_dim(ctx, k_khd, 0, ti, ti + 1)?;
            let vt = slice_dim(ctx, v_khd, 0, ti, ti + 1)?;
            outs.push(self.decode_layer_batch(ctx, layer_idx, &[seq_id], &qt, &kt, &vt)?);
        }
        let refs: Vec<&DenseTensor> = outs.iter().collect();
        Ok(cat_dim(ctx, &refs, 0)?)
    }

    /// Computes live memory & compression telemetry across all configured layers, modes & codecs.
    pub fn memory_stats(&self) -> ComposableKvStats {
        if let Some(duo) = self.duo_runtime.as_ref() {
            return duo.memory_stats();
        }
        let total_cached_tokens: usize = self
            .sequences
            .values()
            .map(|s| s.layer_kv_lens.first().copied().unwrap_or(0))
            .sum();
        let total_seen_tokens: usize = self.sequences.values().map(|s| s.seen_len).sum();
        let kv_pool_allocated_bytes: usize = if self.spec.mode.is_paged() {
            self.paged_pools.iter().map(|p| p.total_bytes()).sum()
        } else {
            self.active_linear_bytes()
        };
        let layer_bytes_per_tok: Vec<usize> = self
            .layer_configs
            .iter()
            .zip(self.layer_storage_dims.iter())
            .map(|(lcfg, &sd)| lcfg.num_kv_heads * self.spec.codec.bytes_per_token_kv_head(sd))
            .collect();
        let bytes_per_tok: usize = layer_bytes_per_tok.iter().copied().sum();
        let kv_active_used_bytes = if self.spec.mode.is_paged() {
            let mut total = 0usize;
            for seq in self.sequences.values() {
                for (li, &klen) in seq.layer_kv_lens.iter().enumerate() {
                    total += klen * layer_bytes_per_tok[li];
                }
            }
            total
        } else {
            self.active_linear_bytes()
        };
        let bf16_per_tok: usize = self
            .layer_configs
            .iter()
            .map(|lcfg| lcfg.num_kv_heads * (lcfg.qk_head_dim + lcfg.v_head_dim) * 2)
            .sum();
        let kv_bf16_equiv_used_bytes = total_seen_tokens * bf16_per_tok;
        let kv_compression_ratio = if kv_active_used_bytes > 0 {
            (kv_bf16_equiv_used_bytes as f64) / (kv_active_used_bytes as f64)
        } else if bytes_per_tok > 0 {
            (bf16_per_tok as f64) / (bytes_per_tok as f64)
        } else {
            self.spec.codec.compression_ratio_vs_bf16(self.head_dim.max(16))
        };
        let window_evictions: usize = self
            .sequences
            .values()
            .map(|s| {
                let lin: usize = s.linear_layers.iter().map(|l| l.evictions).sum();
                let paged: usize = s.layer_evictions.iter().copied().sum();
                lin + paged
            })
            .sum();
        let sink_tokens_pinned: usize = if self.num_sink_tokens > 0 {
            if self.spec.mode.is_paged() {
                self.sequences
                    .values()
                    .map(|s| {
                        s.layer_kv_lens
                            .first()
                            .copied()
                            .unwrap_or(0)
                            .min(self.num_sink_tokens)
                    })
                    .sum()
            } else {
                self.sequences
                    .values()
                    .filter_map(|s| s.linear_layers.first())
                    .map(|l| l.sink_len())
                    .sum()
            }
        } else {
            0
        };
        let (used_blocks, free_blocks) = if self.spec.mode.is_paged() && !self.paged_pools.is_empty()
        {
            let used = self
                .paged_pools
                .iter()
                .map(|p| p.used_blocks())
                .max()
                .unwrap_or(0);
            (used, self.total_blocks.saturating_sub(used))
        } else {
            (0, 0)
        };
        ComposableKvStats {
            mode: self.spec.mode.as_str(),
            codec: self.spec.codec.as_str(),
            combo_label: self.spec.label(),
            num_layers: self.num_layers,
            active_sequences: self.sequences.len(),
            total_cached_tokens,
            total_seen_tokens,
            kv_pool_allocated_bytes,
            kv_active_used_bytes,
            kv_bf16_equiv_used_bytes,
            kv_compression_ratio,
            sink_tokens_pinned,
            window_evictions,
            used_blocks,
            free_blocks,
            sparse_decode_calls: self.sparse_decode_calls,
            sparse_candidate_blocks: self.sparse_candidate_blocks,
            sparse_attended_blocks: self.sparse_attended_blocks,
        }
    }

    fn active_linear_bytes(&self) -> usize {
        let mut total = 0usize;
        for seq in self.sequences.values() {
            for (li, ll) in seq.linear_layers.iter().enumerate() {
                let lcfg = self.layer_configs[li];
                let sd = self.layer_storage_dims[li];
                let bpt = lcfg.num_kv_heads * self.spec.codec.bytes_per_token_kv_head(sd);
                let bf32 = lcfg.num_kv_heads * (2 * sd * 4);
                let s_bytes = ll.sink_len() * if self.fp32_sinks { bf32 } else { bpt };
                let w_bytes = ll.win_len() * bpt;
                total += s_bytes + w_bytes;
            }
        }
        total
    }
}

fn append_linear_kv(
    ctx: &ComputeContext,
    ll: &mut SeqLayerLinearKv,
    ki: &DenseTensor,
    vi: &DenseTensor,
    sink_cap: usize,
    win_cap: Option<usize>,
) -> ServeResult<()> {
    if sink_cap > 0 && ll.sink_len() < sink_cap {
        ll.k_sink = Some(match ll.k_sink.take() {
            Some(prev) => cat_dim(ctx, &[&prev, ki], 0)?,
            None => ki.clone(),
        });
        ll.v_sink = Some(match ll.v_sink.take() {
            Some(prev) => cat_dim(ctx, &[&prev, vi], 0)?,
            None => vi.clone(),
        });
        return Ok(());
    }
    let k_next = match ll.k_win.take() {
        Some(prev) => cat_dim(ctx, &[&prev, ki], 0)?,
        None => ki.clone(),
    };
    let v_next = match ll.v_win.take() {
        Some(prev) => cat_dim(ctx, &[&prev, vi], 0)?,
        None => vi.clone(),
    };
    if let Some(w_cap) = win_cap {
        let cur = k_next.dims()[0];
        if cur > w_cap {
            let drop_n = cur - w_cap;
            ll.evictions += drop_n;
            ll.k_win = Some(slice_dim(ctx, &k_next, 0, drop_n, cur)?);
            ll.v_win = Some(slice_dim(ctx, &v_next, 0, drop_n, cur)?);
            return Ok(());
        }
    }
    ll.k_win = Some(k_next);
    ll.v_win = Some(v_next);
    Ok(())
}
