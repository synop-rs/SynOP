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
    attention_sink_decode_ex, cat_dim, flash_attn_varlen, i32_tensor_from_slice,
    paged_attention_splitk, paged_kv_scatter, slice_dim, turboquant_flash_attention_ex,
    turboquant_paged_attention_splitk, turboquant_paged_kv_scatter, turboquant_quantize_kv,
    turboquant_sink_attention_ex, ComputeContext, DenseTensor, KvCacheStorageMode,
    PagedAttentionParams, TurboQuantConfig, TurboQuantPagedKvBuffers, VarlenFlashAttnParams,
};
use synop_dtype::ScalarDType;

use crate::core::sched::{ServeError, ServeResult};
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

enum PagedPoolLayer {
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
        if let Some(tq_cfg) = codec.turboquant_config(layer_idx) {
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

    fn total_bytes(&self) -> usize {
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

    fn scatter(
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
        match self {
            Self::TurboQuant(tq) => Ok(turboquant_paged_attention_splitk(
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
            Self::Standard {
                mode,
                k_cache,
                v_cache,
                k_scales,
                v_scales,
                ..
            } => {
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
}

/// Per-sequence, per-layer contiguous KV buffer used by `FlashAttention` and `AttentionSink` modes.
#[derive(Default)]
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
    block_table: Vec<i32>,
    kv_len: usize,
    seen_len: usize,
    pending_slots: Vec<i32>,
    pending_start_len: usize,
    linear_layers: Vec<SeqLayerLinearKv>,
}

/// Unified model-agnostic KV manager supporting all orthogonal `(AttentionExecutionMode, KvCompressionCodec)` pairs
/// and heterogeneous per-layer [`LayerKvConfig`]s.
pub struct ComposableKvCache {
    pub spec: ServingComboSpec,
    pub num_layers: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    layer_configs: Vec<LayerKvConfig>,
    layer_storage_dims: Vec<usize>,
    paged_pools: Vec<PagedPoolLayer>,
    free_blocks: VecDeque<i32>,
    total_blocks: usize,
    block_size: usize,
    num_splits: usize,
    num_sink_tokens: usize,
    window_size: Option<usize>,
    fp32_sinks: bool,
    sequences: HashMap<u64, SeqMeta>,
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
        let mut free_blocks = VecDeque::new();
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
            free_blocks = (0..total_blocks as i32).collect();
        }

        let num_kv_heads = layer_configs.first().map_or(0, |c| c.num_kv_heads);
        let head_dim = layer_storage_dims.first().copied().unwrap_or(0);

        Ok(Self {
            spec,
            num_layers,
            num_kv_heads,
            head_dim,
            layer_configs: layer_configs.to_vec(),
            layer_storage_dims,
            paged_pools,
            free_blocks,
            total_blocks,
            block_size,
            num_splits,
            num_sink_tokens,
            window_size,
            fp32_sinks,
            sequences: HashMap::new(),
        })
    }

    pub fn layer_config(&self, layer_idx: usize) -> &LayerKvConfig {
        &self.layer_configs[layer_idx]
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
                block_table: Vec::new(),
                kv_len: 0,
                seen_len: 0,
                pending_slots: Vec::new(),
                pending_start_len: 0,
                linear_layers,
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

    /// Rewinds `seq_id` to `new_len` (returning freed trailing pages or truncating linear/sink buffers).
    pub fn rewind_sequence(
        &mut self,
        ctx: &ComputeContext,
        seq_id: u64,
        new_len: usize,
    ) -> ServeResult<()> {
        let blk = self.block_size;
        let is_paged = self.spec.mode.is_paged();
        let seq = self
            .sequences
            .get_mut(&seq_id)
            .ok_or(ServeError::InvalidConfig {
                reason: "unknown seq_id in rewind_sequence",
            })?;
        if new_len > seq.kv_len {
            return Err(ServeError::InvalidConfig {
                reason: "rewind target > current kv_len",
            });
        }
        if is_paged {
            seq.kv_len = new_len;
            seq.seen_len = new_len;
            let keep_blocks = new_len.div_ceil(blk);
            while seq.block_table.len() > keep_blocks {
                if let Some(bid) = seq.block_table.pop() {
                    self.free_blocks.push_back(bid);
                }
            }
        } else {
            for ll in &mut seq.linear_layers {
                let s_n = ll.sink_len();
                if new_len <= s_n {
                    ll.k_sink = if new_len == 0 {
                        None
                    } else {
                        Some(slice_dim(ctx, ll.k_sink.as_ref().unwrap(), 0, 0, new_len)?)
                    };
                    ll.v_sink = if new_len == 0 {
                        None
                    } else {
                        Some(slice_dim(ctx, ll.v_sink.as_ref().unwrap(), 0, 0, new_len)?)
                    };
                    ll.k_win = None;
                    ll.v_win = None;
                } else {
                    let keep_w = new_len - s_n;
                    let w_n = ll.win_len();
                    if keep_w < w_n {
                        ll.k_win = Some(slice_dim(ctx, ll.k_win.as_ref().unwrap(), 0, 0, keep_w)?);
                        ll.v_win = Some(slice_dim(ctx, ll.v_win.as_ref().unwrap(), 0, 0, keep_w)?);
                    }
                }
            }
            seq.kv_len = new_len;
            seq.seen_len = new_len;
        }
        Ok(())
    }

    /// Allocates slots ONCE before looping through all layers in a prefill/decode/verify step.
    pub fn begin_append(&mut self, seq_id: u64, num_new_tokens: usize) -> ServeResult<()> {
        let is_paged = self.spec.mode.is_paged();
        let blk = self.block_size;
        let seq = self
            .sequences
            .get_mut(&seq_id)
            .ok_or(ServeError::InvalidConfig {
                reason: "unknown seq_id in begin_append",
            })?;
        seq.pending_start_len = seq.kv_len;
        if is_paged {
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
            seq.seen_len += num_new_tokens;
        } else {
            seq.pending_slots.clear();
            let raw_total = seq.kv_len + num_new_tokens;
            seq.kv_len = match self.spec.mode {
                AttentionExecutionMode::AttentionSink {
                    num_sink_tokens,
                    window_size,
                    ..
                } => raw_total.min(num_sink_tokens + window_size),
                _ => raw_total,
            };
            seq.seen_len += num_new_tokens;
        }
        Ok(())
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
        let lcfg = self.layer_configs[layer_idx];
        let storage_d = self.layer_storage_dims[layer_idx];
        let s = q_shd.dims()[0];
        let h_q = q_shd.dims()[1];
        let scale = lcfg.effective_scale();
        let eff_win = merge_sliding_window(self.window_size, lcfg.sliding_window);
        let softcap = lcfg.logit_softcap;

        let q_p = pad_last_dim_if_needed(ctx, q_shd, storage_d)?;
        let k_p = pad_last_dim_if_needed(ctx, k_shd, storage_d)?;
        let v_p = pad_last_dim_if_needed(ctx, v_shd, storage_d)?;

        let out = if self.spec.mode.is_paged() {
            let slots = self.sequences[&seq_id].pending_slots.clone();
            let slot_t = i32_tensor_from_slice(ctx, &[slots.len() as i64], &slots)?;
            self.paged_pools[layer_idx].scatter(ctx, k_p.as_ref(), v_p.as_ref(), &slot_t)?;
            let cu = i32_tensor_from_slice(ctx, &[2], &[0, s as i32])?;
            let vp = VarlenFlashAttnParams {
                scale,
                is_causal: true,
                sliding_window: eff_win,
                logit_softcap: softcap,
            };
            flash_attn_varlen(ctx, q_p.as_ref(), k_p.as_ref(), v_p.as_ref(), &cu, &cu, &vp)?.0
        } else {
            let sink_cap = match self.spec.mode {
                AttentionExecutionMode::AttentionSink {
                    num_sink_tokens, ..
                } => num_sink_tokens,
                _ => 0,
            };
            let ll = &mut self.sequences.get_mut(&seq_id).unwrap().linear_layers[layer_idx];
            if sink_cap > 0 {
                let take_sink = s.min(sink_cap);
                ll.k_sink = Some(slice_dim(ctx, k_p.as_ref(), 0, 0, take_sink)?);
                ll.v_sink = Some(slice_dim(ctx, v_p.as_ref(), 0, 0, take_sink)?);
                if s > take_sink {
                    let rem = s - take_sink;
                    let keep_w = eff_win.map_or(rem, |w| rem.min(w));
                    let w_start = s - keep_w;
                    if rem > keep_w {
                        ll.evictions += rem - keep_w;
                    }
                    ll.k_win = Some(slice_dim(ctx, k_p.as_ref(), 0, w_start, s)?);
                    ll.v_win = Some(slice_dim(ctx, v_p.as_ref(), 0, w_start, s)?);
                } else {
                    ll.k_win = None;
                    ll.v_win = None;
                }
            } else {
                let keep_w = eff_win.map_or(s, |w| s.min(w));
                let w_start = s - keep_w;
                if s > keep_w {
                    ll.evictions += s - keep_w;
                }
                ll.k_sink = None;
                ll.v_sink = None;
                ll.k_win = Some(slice_dim(ctx, k_p.as_ref(), 0, w_start, s)?);
                ll.v_win = Some(slice_dim(ctx, v_p.as_ref(), 0, w_start, s)?);
            }

            if let Some(tq_cfg) = self.tq_cfg(layer_idx) {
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
            }
        };

        if storage_d > lcfg.v_head_dim {
            Ok(slice_dim(ctx, &out, 2, 0, lcfg.v_head_dim)?)
        } else {
            Ok(out)
        }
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
            let mut slots = Vec::with_capacity(b);
            let mut max_blocks = 1usize;
            let mut max_ctx = 0usize;
            for &sid in seq_ids {
                let seq = &self.sequences[&sid];
                slots.push(seq.pending_slots[0]);
                max_blocks = max_blocks.max(seq.block_table.len());
                max_ctx = max_ctx.max(seq.kv_len);
            }
            let slot_t = i32_tensor_from_slice(ctx, &[b as i64], &slots)?;
            self.paged_pools[layer_idx].scatter(ctx, k_p.as_ref(), v_p.as_ref(), &slot_t)?;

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
            let splits = self.resolve_splits(max_ctx);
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
        } else {
            let sink_cap = self.num_sink_tokens;
            let tq_cfg = self.tq_cfg(layer_idx);
            let mut outs = Vec::with_capacity(b);

            for (bi, &sid) in seq_ids.iter().enumerate() {
                let qi = slice_dim(ctx, q_p.as_ref(), 0, bi, bi + 1)?;
                let ki = slice_dim(ctx, k_p.as_ref(), 0, bi, bi + 1)?;
                let vi = slice_dim(ctx, v_p.as_ref(), 0, bi, bi + 1)?;
                let ll = &mut self.sequences.get_mut(&sid).unwrap().linear_layers[layer_idx];

                append_linear_kv(ctx, ll, &ki, &vi, sink_cap, eff_win)?;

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
            let (slots, start_len, block_table) = {
                let seq = &self.sequences[&seq_id];
                (
                    seq.pending_slots.clone(),
                    seq.pending_start_len,
                    seq.block_table.clone(),
                )
            };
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
            let splits = self.resolve_splits(start_len + k_len);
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
        let total_cached_tokens: usize = self.sequences.values().map(|s| s.kv_len).sum();
        let total_seen_tokens: usize = self.sequences.values().map(|s| s.seen_len).sum();
        let kv_pool_allocated_bytes: usize = if self.spec.mode.is_paged() {
            self.paged_pools.iter().map(|p| p.total_bytes()).sum()
        } else {
            self.active_linear_bytes()
        };
        let bytes_per_tok: usize = self
            .layer_configs
            .iter()
            .zip(self.layer_storage_dims.iter())
            .map(|(lcfg, &sd)| lcfg.num_kv_heads * self.spec.codec.bytes_per_token_kv_head(sd))
            .sum();
        let kv_active_used_bytes = if self.spec.mode.is_paged() {
            total_cached_tokens * bytes_per_tok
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
            .flat_map(|s| s.linear_layers.iter())
            .map(|l| l.evictions)
            .sum();
        let sink_tokens_pinned: usize = self
            .sequences
            .values()
            .filter_map(|s| s.linear_layers.first())
            .map(|l| l.sink_len())
            .sum();
        let used_blocks = self.total_blocks.saturating_sub(self.free_blocks.len());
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
            free_blocks: self.free_blocks.len(),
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
