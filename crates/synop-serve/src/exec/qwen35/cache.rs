//! Hybrid KV & Recurrent State Manager (`HybridTurboPagedCache`) for Qwen3.5-4B.
//!
//! Allocates paged KV blocks exclusively for the 8 Full-Attention layers (plus optional 1 MTP layer)
//! and O(1) recurrent `conv_state` / `rec_state` tensors exclusively for the 24 Gated DeltaNet layers.
//! Supports seamless switching across F32, INT8, FP8 E4M3FN, and TurboQuant (2/3/4-bit ± 1-bit QJL)
//! physical KV page layouts so quality, VRAM compression, and throughput can be compared apples-to-apples.

use std::collections::{HashMap, VecDeque};

use synop_compute::{
    i32_tensor_from_slice, paged_attention_splitk, paged_kv_scatter,
    turboquant_paged_attention_splitk, turboquant_paged_kv_scatter, ComputeContext, DenseTensor,
    KvCacheStorageMode, PagedAttentionParams, TurboQuantBits, TurboQuantConfig,
    TurboQuantPagedKvBuffers,
};
use synop_dtype::ScalarDType;
use synop_nn::qwen35::{Qwen35LayerType, Qwen35TextConfig};

use crate::core::sched::{ServeError, ServeResult};

/// KV-cache compression / precision mode for Qwen3.5 Full-Attention physical pages.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum HybridKvMode {
    /// Uncompressed FP32 paged KV cache (exact reference baseline).
    F32Paged,
    /// Symmetric per-(slot, head) INT8 paged KV cache (`~2.0x` vs BF16).
    Int8Paged,
    /// Per-(slot, head) OCP FP8 E4M3FN paged KV cache (`~2.0x` vs BF16).
    Fp8Paged,
    /// TurboQuant 2-bit Polar/Lloyd-Max K/V + 1-bit QJL unbiased K residual (`~5.95x` vs BF16).
    TurboQuant2BitQjl,
    /// TurboQuant 3-bit Polar/Lloyd-Max K/V without QJL (`~5.12x` vs BF16, max decode speed).
    TurboQuant3BitFast,
    /// TurboQuant 3-bit Polar/Lloyd-Max K/V + 1-bit QJL unbiased K residual (`~4.34x` vs BF16, recommended).
    TurboQuant3BitQjl,
    /// TurboQuant 4-bit Polar/Lloyd-Max K/V without QJL (`~3.88x` vs BF16).
    TurboQuant4BitFast,
    /// TurboQuant 4-bit Polar/Lloyd-Max K/V + 1-bit QJL unbiased K residual (`~3.41x` vs BF16, near-lossless).
    TurboQuant4BitQjl,
}

impl HybridKvMode {
    /// Parses a human-friendly mode string (used by Python / CLI APIs).
    pub fn from_str_name(name: &str) -> ServeResult<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "f32" | "f32_paged" | "fp32" => Ok(Self::F32Paged),
            "int8" | "int8_paged" => Ok(Self::Int8Paged),
            "fp8" | "fp8_paged" | "fp8_e4m3" => Ok(Self::Fp8Paged),
            "tq2" | "tq2_qjl" | "turboquant_2bit_qjl" | "2bit_qjl" => Ok(Self::TurboQuant2BitQjl),
            "tq3_fast" | "turboquant_3bit_fast" | "3bit_fast" => Ok(Self::TurboQuant3BitFast),
            "tq3" | "tq3_qjl" | "turboquant_3bit_qjl" | "3bit_qjl" | "balanced" => {
                Ok(Self::TurboQuant3BitQjl)
            }
            "tq4_fast" | "turboquant_4bit_fast" | "4bit_fast" => Ok(Self::TurboQuant4BitFast),
            "tq4" | "tq4_qjl" | "turboquant_4bit_qjl" | "4bit_qjl" => Ok(Self::TurboQuant4BitQjl),
            _ => Err(ServeError::InvalidConfig {
                reason: "unknown HybridKvMode (expected f32|int8|fp8|tq2_qjl|tq3_fast|tq3_qjl|tq4_fast|tq4_qjl)",
            }),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F32Paged => "f32_paged",
            Self::Int8Paged => "int8_paged",
            Self::Fp8Paged => "fp8_paged",
            Self::TurboQuant2BitQjl => "turboquant_2bit_qjl",
            Self::TurboQuant3BitFast => "turboquant_3bit_fast",
            Self::TurboQuant3BitQjl => "turboquant_3bit_qjl",
            Self::TurboQuant4BitFast => "turboquant_4bit_fast",
            Self::TurboQuant4BitQjl => "turboquant_4bit_qjl",
        }
    }

    /// Returns the `TurboQuantConfig` for `layer_idx` if this mode uses TurboQuant.
    pub fn turboquant_config(self, layer_idx: usize) -> Option<TurboQuantConfig> {
        match self {
            Self::TurboQuant2BitQjl => Some(TurboQuantConfig::ultra_2bit_qjl(layer_idx)),
            Self::TurboQuant3BitFast => Some(TurboQuantConfig::fast_3bit(layer_idx)),
            Self::TurboQuant3BitQjl => Some(TurboQuantConfig::balanced_3bit_qjl(layer_idx)),
            Self::TurboQuant4BitFast => Some(TurboQuantConfig::for_layer(
                TurboQuantBits::Bits4,
                TurboQuantBits::Bits4,
                false,
                layer_idx,
            )),
            Self::TurboQuant4BitQjl => Some(TurboQuantConfig::high_4bit(layer_idx, true)),
            Self::F32Paged | Self::Int8Paged | Self::Fp8Paged => None,
        }
    }

    /// Bytes required per (token, kv_head) across BOTH K and V in this mode.
    pub fn bytes_per_token_kv_head(self, head_dim: usize) -> usize {
        if let Some(cfg) = self.turboquant_config(0) {
            let mut b = cfg.bits_k.packed_bytes(head_dim) + cfg.bits_v.packed_bytes(head_dim) + 8;
            if cfg.enable_qjl_k {
                b += head_dim / 8 + 4;
            }
            b
        } else {
            match self {
                Self::F32Paged => 2 * head_dim * 4,
                Self::Int8Paged | Self::Fp8Paged => 2 * (head_dim + 4),
                _ => unreachable!(),
            }
        }
    }

    /// Theoretical compression ratio relative to uncompressed BF16 (16 bits/elem K+V).
    pub fn compression_ratio_vs_bf16(self, head_dim: usize) -> f64 {
        let bf16_bytes = (2 * head_dim * 2) as f64;
        bf16_bytes / (self.bytes_per_token_kv_head(head_dim) as f64)
    }
}

/// Physical paged KV storage pool for a single Full-Attention layer.
pub enum HybridKvPoolLayer {
    Standard {
        mode: KvCacheStorageMode,
        k_cache: DenseTensor,
        v_cache: DenseTensor,
        k_scales: Option<DenseTensor>,
        v_scales: Option<DenseTensor>,
        num_blocks: usize,
        block_size: usize,
        num_kv_heads: usize,
        head_dim: usize,
    },
    TurboQuant(TurboQuantPagedKvBuffers),
}

impl HybridKvPoolLayer {
    pub fn allocate(
        ctx: &ComputeContext,
        mode: HybridKvMode,
        layer_idx: usize,
        num_blocks: usize,
        block_size: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) -> ServeResult<Self> {
        if let Some(tq_cfg) = mode.turboquant_config(layer_idx) {
            let bufs = TurboQuantPagedKvBuffers::allocate(
                ctx,
                num_blocks,
                block_size,
                num_kv_heads,
                head_dim,
                tq_cfg,
            )?;
            return Ok(Self::TurboQuant(bufs));
        }
        let (storage_mode, elem_dtype, needs_scales) = match mode {
            HybridKvMode::F32Paged => (KvCacheStorageMode::F32, ScalarDType::F32, false),
            HybridKvMode::Int8Paged => (KvCacheStorageMode::Int8PerToken, ScalarDType::U8, true),
            HybridKvMode::Fp8Paged => (KvCacheStorageMode::Fp8E4M3PerToken, ScalarDType::U8, true),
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
        Ok(Self::Standard {
            mode: storage_mode,
            k_cache,
            v_cache,
            k_scales,
            v_scales,
            num_blocks,
            block_size,
            num_kv_heads,
            head_dim,
        })
    }

    pub fn total_bytes(&self) -> usize {
        match self {
            Self::TurboQuant(tq) => tq.total_bytes(),
            Self::Standard {
                mode,
                num_blocks,
                block_size,
                num_kv_heads,
                head_dim,
                ..
            } => {
                let slots = num_blocks * block_size * num_kv_heads;
                match mode {
                    KvCacheStorageMode::F32 => slots * head_dim * 4 * 2,
                    KvCacheStorageMode::Int8PerToken | KvCacheStorageMode::Fp8E4M3PerToken => {
                        slots * (head_dim + 4) * 2
                    }
                }
            }
        }
    }

    /// Scatters `k_new`, `v_new: [N, H_kv, D]` (F32) into physical slots `slot_mapping: [N]` (I32).
    pub fn scatter(
        &mut self,
        ctx: &ComputeContext,
        k_new: &DenseTensor,
        v_new: &DenseTensor,
        slot_mapping: &DenseTensor,
    ) -> ServeResult<()> {
        match self {
            Self::TurboQuant(tq) => {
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
                Ok(())
            }
            Self::Standard {
                mode,
                k_cache,
                v_cache,
                k_scales,
                v_scales,
                ..
            } => {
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
                Ok(())
            }
        }
    }

    /// Executes fused PagedAttention + Split-K FlashDecoding (`q: [B, H_q, D]` -> `[B, H_q, D]`).
    pub fn paged_attention(
        &self,
        ctx: &ComputeContext,
        q: &DenseTensor,
        block_tables: &DenseTensor,
        context_lens: &DenseTensor,
        num_splits: usize,
    ) -> ServeResult<(DenseTensor, DenseTensor)> {
        let head_dim = q.dims()[2];
        match self {
            Self::TurboQuant(tq) => {
                let mut params = PagedAttentionParams::default_for_head_dim(head_dim);
                params.num_splits = num_splits.max(1);
                Ok(turboquant_paged_attention_splitk(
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
                )?)
            }
            Self::Standard {
                mode,
                k_cache,
                v_cache,
                k_scales,
                v_scales,
                ..
            } => {
                let mut params = PagedAttentionParams::default_for_head_dim(head_dim);
                params.num_splits = num_splits.max(1);
                params.kv_mode = *mode;
                Ok(paged_attention_splitk(
                    ctx,
                    q,
                    k_cache,
                    v_cache,
                    k_scales.as_ref(),
                    v_scales.as_ref(),
                    block_tables,
                    context_lens,
                    &params,
                )?)
            }
        }
    }
}

/// Per-sequence O(1) recurrent state for one Gated DeltaNet layer (constant size regardless of seq length!).
pub struct DeltaNetLayerState {
    /// `[1, conv_dim, conv_kernel - 1]` (F32)
    pub conv_state: DenseTensor,
    /// `[1, H_v, D_k, D_v]` (F32)
    pub rec_state: DenseTensor,
}

impl DeltaNetLayerState {
    pub fn zeros(ctx: &ComputeContext, tc: &Qwen35TextConfig) -> ServeResult<Self> {
        let conv_dim = tc.linear_conv_dim() as i64;
        let k_minus_1 = tc.linear_conv_kernel_dim.saturating_sub(1).max(1) as i64;
        Ok(Self {
            conv_state: DenseTensor::zeros(ctx, &[1, conv_dim, k_minus_1], ScalarDType::F32)?,
            rec_state: DenseTensor::zeros(
                ctx,
                &[
                    1,
                    tc.linear_num_value_heads as i64,
                    tc.linear_key_head_dim as i64,
                    tc.linear_value_head_dim as i64,
                ],
                ScalarDType::F32,
            )?,
        })
    }

    pub fn deep_clone(&self, ctx: &ComputeContext) -> ServeResult<Self> {
        let mut conv_state = self.conv_state.clone();
        conv_state.ensure_unique_storage(ctx)?;
        let mut rec_state = self.rec_state.clone();
        rec_state.ensure_unique_storage(ctx)?;
        Ok(Self { conv_state, rec_state })
    }

    pub fn bytes(&self) -> usize {
        (self.conv_state.numel() + self.rec_state.numel()) * 4
    }
}

/// Snapshot of a sequence's 24 DeltaNet states for lossless speculative verification rollback.
pub struct DeltaNetSeqSnapshot {
    pub layers: Vec<DeltaNetLayerState>,
}

/// Active per-sequence bookkeeping inside [`HybridTurboPagedCache`].
pub struct HybridSeqState {
    /// Logical block index -> physical block ID (shared across all 8 Full-Attention layers).
    pub block_table: Vec<i32>,
    /// Number of tokens currently stored in Full-Attention KV pages.
    pub kv_seq_len: usize,
    /// Optional separate block table & length for MTP layer (`mtp.layers.0`).
    pub mtp_block_table: Vec<i32>,
    pub mtp_kv_seq_len: usize,
    /// Next 1D MRoPE position index for autoregressive text decode.
    pub next_rope_pos: i32,
    /// O(1) recurrent states for each Linear-Attention layer (indexed by `linear_idx` 0..24).
    pub deltanet_states: Vec<DeltaNetLayerState>,
    /// Last pre-final-norm hidden state `[1, 1, H]` (needed to feed `mtp.fuse_inputs`).
    pub last_hidden: Option<DenseTensor>,
}

/// Memory footprint & compression telemetry snapshot for [`HybridTurboPagedCache`].
#[derive(Clone, Debug)]
pub struct HybridMemoryStats {
    pub kv_mode: HybridKvMode,
    pub num_full_attn_layers: usize,
    pub num_linear_attn_layers: usize,
    pub block_size: usize,
    pub total_blocks: usize,
    pub used_blocks: usize,
    pub free_blocks: usize,
    pub active_sequences: usize,
    pub total_cached_tokens: usize,
    pub kv_pool_allocated_bytes: usize,
    pub kv_active_used_bytes: usize,
    pub kv_bf16_equiv_used_bytes: usize,
    pub kv_compression_ratio: f64,
    pub deltanet_state_bytes: usize,
}

/// Unified Hybrid Paged KV + O(1) DeltaNet State Manager for Qwen3.5.
pub struct HybridTurboPagedCache {
    pub kv_mode: HybridKvMode,
    pub block_size: usize,
    pub total_blocks: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub text_cfg: Qwen35TextConfig,
    /// Maps model `layer_idx` (0..32) -> index inside `full_kv_pools` (for FullAttention layers).
    pub layer_to_full_idx: Vec<Option<usize>>,
    /// Maps model `layer_idx` (0..32) -> index inside `seq.deltanet_states` (for LinearAttention layers).
    pub layer_to_linear_idx: Vec<Option<usize>>,
    /// Physical KV pools for the 8 Full-Attention layers.
    pub full_kv_pools: Vec<HybridKvPoolLayer>,
    /// Optional physical KV pool for the 1 MTP Full-Attention layer.
    pub mtp_kv_pool: Option<HybridKvPoolLayer>,
    /// Free physical block IDs for `full_kv_pools`.
    free_blocks: VecDeque<i32>,
    /// Free physical block IDs for `mtp_kv_pool`.
    mtp_free_blocks: VecDeque<i32>,
    /// Per-sequence active runtime state.
    pub sequences: HashMap<u64, HybridSeqState>,
}

impl HybridTurboPagedCache {
    pub fn new(
        ctx: &ComputeContext,
        text_cfg: &Qwen35TextConfig,
        kv_mode: HybridKvMode,
        num_blocks: usize,
        block_size: usize,
        enable_mtp_pool: bool,
    ) -> ServeResult<Self> {
        if num_blocks == 0 || block_size == 0 {
            return Err(ServeError::InvalidConfig {
                reason: "HybridTurboPagedCache requires num_blocks > 0 and block_size > 0",
            });
        }
        let mut layer_to_full_idx = vec![None; text_cfg.num_hidden_layers];
        let mut layer_to_linear_idx = vec![None; text_cfg.num_hidden_layers];
        let mut full_kv_pools = Vec::new();
        let mut linear_count = 0usize;

        for (i, &lt) in text_cfg.layer_types.iter().enumerate() {
            match lt {
                Qwen35LayerType::FullAttention => {
                    let full_i = full_kv_pools.len();
                    layer_to_full_idx[i] = Some(full_i);
                    full_kv_pools.push(HybridKvPoolLayer::allocate(
                        ctx,
                        kv_mode,
                        i,
                        num_blocks,
                        block_size,
                        text_cfg.num_key_value_heads,
                        text_cfg.head_dim,
                    )?);
                }
                Qwen35LayerType::LinearAttention => {
                    layer_to_linear_idx[i] = Some(linear_count);
                    linear_count += 1;
                }
            }
        }

        let mtp_kv_pool = if enable_mtp_pool {
            Some(HybridKvPoolLayer::allocate(
                ctx,
                kv_mode,
                text_cfg.num_hidden_layers,
                num_blocks,
                block_size,
                text_cfg.num_key_value_heads,
                text_cfg.head_dim,
            )?)
        } else {
            None
        };

        let free_blocks: VecDeque<i32> = (0..num_blocks as i32).collect();
        let mtp_free_blocks: VecDeque<i32> = if enable_mtp_pool {
            (0..num_blocks as i32).collect()
        } else {
            VecDeque::new()
        };

        Ok(Self {
            kv_mode,
            block_size,
            total_blocks: num_blocks,
            num_kv_heads: text_cfg.num_key_value_heads,
            head_dim: text_cfg.head_dim,
            text_cfg: text_cfg.clone(),
            layer_to_full_idx,
            layer_to_linear_idx,
            full_kv_pools,
            mtp_kv_pool,
            free_blocks,
            mtp_free_blocks,
            sequences: HashMap::new(),
        })
    }

    pub fn num_linear_layers(&self) -> usize {
        self.layer_to_linear_idx.iter().filter(|x| x.is_some()).count()
    }

    /// Initializes (or resets) a sequence's hybrid state slot.
    pub fn init_sequence(&mut self, ctx: &ComputeContext, seq_id: u64) -> ServeResult<()> {
        if self.sequences.contains_key(&seq_id) {
            self.free_sequence(seq_id);
        }
        let n_lin = self.num_linear_layers();
        let mut deltanet_states = Vec::with_capacity(n_lin);
        for _ in 0..n_lin {
            deltanet_states.push(DeltaNetLayerState::zeros(ctx, &self.text_cfg)?);
        }
        self.sequences.insert(
            seq_id,
            HybridSeqState {
                block_table: Vec::new(),
                kv_seq_len: 0,
                mtp_block_table: Vec::new(),
                mtp_kv_seq_len: 0,
                next_rope_pos: 0,
                deltanet_states,
                last_hidden: None,
            },
        );
        Ok(())
    }

    /// Frees all physical KV blocks and DeltaNet recurrent states belonging to `seq_id`.
    pub fn free_sequence(&mut self, seq_id: u64) {
        if let Some(seq) = self.sequences.remove(&seq_id) {
            for bid in seq.block_table {
                self.free_blocks.push_back(bid);
            }
            for bid in seq.mtp_block_table {
                self.mtp_free_blocks.push_back(bid);
            }
        }
    }

    /// Allocates physical KV slots for `num_new_tokens` on `seq_id` and returns their flat
    /// `slot_mapping` indices (`page_id * block_size + offset`) without incrementing `kv_seq_len` yet.
    pub fn allocate_slots(&mut self, seq_id: u64, num_new_tokens: usize) -> ServeResult<Vec<i32>> {
        let blk = self.block_size;
        let seq = self
            .sequences
            .get_mut(&seq_id)
            .ok_or(ServeError::InvalidConfig { reason: "unknown seq_id in allocate_slots" })?;
        let start = seq.kv_seq_len;
        let end = start + num_new_tokens;
        let needed_blocks = end.div_ceil(blk);
        while seq.block_table.len() < needed_blocks {
            let bid = self
                .free_blocks
                .pop_front()
                .ok_or(ServeError::KvPoolExhausted { requested: 1, free: 0 })?;
            seq.block_table.push(bid);
        }
        let mut slots = Vec::with_capacity(num_new_tokens);
        for pos in start..end {
            let page_id = seq.block_table[pos / blk];
            let offset = (pos % blk) as i32;
            slots.push(page_id * (blk as i32) + offset);
        }
        seq.kv_seq_len = end;
        Ok(slots)
    }

    /// Rewinds `seq_id`'s main KV cache to `new_kv_len`, immediately returning freed trailing pages.
    pub fn rewind_kv_len(&mut self, seq_id: u64, new_kv_len: usize) -> ServeResult<()> {
        let blk = self.block_size;
        let seq = self
            .sequences
            .get_mut(&seq_id)
            .ok_or(ServeError::InvalidConfig { reason: "unknown seq_id in rewind_kv_len" })?;
        if new_kv_len > seq.kv_seq_len {
            return Err(ServeError::InvalidConfig { reason: "rewind target > current kv_seq_len" });
        }
        seq.kv_seq_len = new_kv_len;
        let keep_blocks = new_kv_len.div_ceil(blk);
        while seq.block_table.len() > keep_blocks {
            if let Some(bid) = seq.block_table.pop() {
                self.free_blocks.push_back(bid);
            }
        }
        Ok(())
    }

    /// Allocates physical MTP KV slots for `num_new_tokens` on `seq_id`.
    pub fn allocate_mtp_slots(&mut self, seq_id: u64, num_new_tokens: usize) -> ServeResult<Vec<i32>> {
        let blk = self.block_size;
        let seq = self
            .sequences
            .get_mut(&seq_id)
            .ok_or(ServeError::InvalidConfig { reason: "unknown seq_id in allocate_mtp_slots" })?;
        let start = seq.mtp_kv_seq_len;
        let end = start + num_new_tokens;
        let needed_blocks = end.div_ceil(blk);
        while seq.mtp_block_table.len() < needed_blocks {
            let bid = self
                .mtp_free_blocks
                .pop_front()
                .ok_or(ServeError::KvPoolExhausted { requested: 1, free: 0 })?;
            seq.mtp_block_table.push(bid);
        }
        let mut slots = Vec::with_capacity(num_new_tokens);
        for pos in start..end {
            let page_id = seq.mtp_block_table[pos / blk];
            let offset = (pos % blk) as i32;
            slots.push(page_id * (blk as i32) + offset);
        }
        seq.mtp_kv_seq_len = end;
        Ok(slots)
    }

    /// Builds dense `I32` `(block_tables [B, max_blocks], context_lens [B])` tensors for a decode batch.
    pub fn build_batch_tables(
        &self,
        ctx: &ComputeContext,
        seq_ids: &[u64],
    ) -> ServeResult<(DenseTensor, DenseTensor, usize)> {
        let b = seq_ids.len();
        let mut max_blocks = 1usize;
        let mut max_ctx = 0usize;
        for &sid in seq_ids {
            let seq = self
                .sequences
                .get(&sid)
                .ok_or(ServeError::InvalidConfig { reason: "unknown seq_id in build_batch_tables" })?;
            max_blocks = max_blocks.max(seq.block_table.len());
            max_ctx = max_ctx.max(seq.kv_seq_len);
        }
        let mut bt = vec![0i32; b * max_blocks];
        let mut cl = Vec::with_capacity(b);
        for (i, &sid) in seq_ids.iter().enumerate() {
            let seq = &self.sequences[&sid];
            for (j, &bid) in seq.block_table.iter().enumerate() {
                bt[i * max_blocks + j] = bid;
            }
            cl.push(seq.kv_seq_len as i32);
        }
        let bt_t = i32_tensor_from_slice(ctx, &[b as i64, max_blocks as i64], &bt)?;
        let cl_t = i32_tensor_from_slice(ctx, &[b as i64], &cl)?;
        Ok((bt_t, cl_t, max_ctx))
    }

    /// Builds a causal multi-query table (`B = num_queries`) pointing at ONE sequence's block table
    /// with progressive `context_lens = [start_len + 1, ..., start_len + num_queries]` (exact causal
    /// masking for chunked prefill or `K`-token MTP speculative verification!).
    pub fn build_single_seq_causal_tables(
        &self,
        ctx: &ComputeContext,
        seq_id: u64,
        start_len: usize,
        num_queries: usize,
    ) -> ServeResult<(DenseTensor, DenseTensor, usize)> {
        let seq = self
            .sequences
            .get(&seq_id)
            .ok_or(ServeError::InvalidConfig { reason: "unknown seq_id in build_single_seq_causal_tables" })?;
        let max_blocks = seq.block_table.len().max(1);
        let mut bt = vec![0i32; num_queries * max_blocks];
        let mut cl = Vec::with_capacity(num_queries);
        for qi in 0..num_queries {
            for (j, &bid) in seq.block_table.iter().enumerate() {
                bt[qi * max_blocks + j] = bid;
            }
            cl.push((start_len + qi + 1) as i32);
        }
        let max_ctx = start_len + num_queries;
        let bt_t = i32_tensor_from_slice(ctx, &[num_queries as i64, max_blocks as i64], &bt)?;
        let cl_t = i32_tensor_from_slice(ctx, &[num_queries as i64], &cl)?;
        Ok((bt_t, cl_t, max_ctx))
    }

    /// Builds single-sequence MTP KV block table (`[1, max_blocks]`, `[1]`).
    pub fn build_mtp_table(
        &self,
        ctx: &ComputeContext,
        seq_id: u64,
    ) -> ServeResult<(DenseTensor, DenseTensor, usize)> {
        let seq = self
            .sequences
            .get(&seq_id)
            .ok_or(ServeError::InvalidConfig { reason: "unknown seq_id in build_mtp_table" })?;
        let max_blocks = seq.mtp_block_table.len().max(1);
        let mut bt = vec![0i32; max_blocks];
        for (j, &bid) in seq.mtp_block_table.iter().enumerate() {
            bt[j] = bid;
        }
        let bt_t = i32_tensor_from_slice(ctx, &[1, max_blocks as i64], &bt)?;
        let cl_t = i32_tensor_from_slice(ctx, &[1], &[seq.mtp_kv_seq_len as i32])?;
        Ok((bt_t, cl_t, seq.mtp_kv_seq_len))
    }

    /// Takes an exact device-resident copy of all 24 DeltaNet states for `seq_id`.
    pub fn snapshot_deltanet(&self, ctx: &ComputeContext, seq_id: u64) -> ServeResult<DeltaNetSeqSnapshot> {
        let seq = self
            .sequences
            .get(&seq_id)
            .ok_or(ServeError::InvalidConfig { reason: "unknown seq_id in snapshot_deltanet" })?;
        let mut layers = Vec::with_capacity(seq.deltanet_states.len());
        for st in &seq.deltanet_states {
            layers.push(st.deep_clone(ctx)?);
        }
        Ok(DeltaNetSeqSnapshot { layers })
    }

    /// Restores a previously captured DeltaNet snapshot onto `seq_id`.
    pub fn restore_deltanet(&mut self, seq_id: u64, snap: DeltaNetSeqSnapshot) -> ServeResult<()> {
        let seq = self
            .sequences
            .get_mut(&seq_id)
            .ok_or(ServeError::InvalidConfig { reason: "unknown seq_id in restore_deltanet" })?;
        seq.deltanet_states = snap.layers;
        Ok(())
    }

    /// Computes live memory & compression telemetry across all allocated pools and active sequences.
    pub fn memory_stats(&self) -> HybridMemoryStats {
        let n_full = self.full_kv_pools.len();
        let n_lin = self.num_linear_layers();
        let used_blocks = self.total_blocks.saturating_sub(self.free_blocks.len());
        let total_cached_tokens: usize = self.sequences.values().map(|s| s.kv_seq_len).sum();
        let mut kv_pool_allocated_bytes: usize =
            self.full_kv_pools.iter().map(|p| p.total_bytes()).sum();
        if let Some(mp) = &self.mtp_kv_pool {
            kv_pool_allocated_bytes += mp.total_bytes();
        }
        let bytes_per_tok =
            n_full * self.num_kv_heads * self.kv_mode.bytes_per_token_kv_head(self.head_dim);
        let kv_active_used_bytes = total_cached_tokens * bytes_per_tok;
        let bf16_per_tok = n_full * self.num_kv_heads * (2 * self.head_dim * 2);
        let kv_bf16_equiv_used_bytes = total_cached_tokens * bf16_per_tok;
        let kv_compression_ratio = self.kv_mode.compression_ratio_vs_bf16(self.head_dim);
        let deltanet_state_bytes: usize = self
            .sequences
            .values()
            .map(|s| s.deltanet_states.iter().map(|d| d.bytes()).sum::<usize>())
            .sum();

        HybridMemoryStats {
            kv_mode: self.kv_mode,
            num_full_attn_layers: n_full,
            num_linear_attn_layers: n_lin,
            block_size: self.block_size,
            total_blocks: self.total_blocks,
            used_blocks,
            free_blocks: self.free_blocks.len(),
            active_sequences: self.sequences.len(),
            total_cached_tokens,
            kv_pool_allocated_bytes,
            kv_active_used_bytes,
            kv_bf16_equiv_used_bytes,
            kv_compression_ratio,
            deltanet_state_bytes,
        }
    }
}
