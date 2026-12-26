//! Track A2 — Layer 5 Production Serving Attention Execution Engine (`ServingAttentionBackend` SPI,
//! `DefaultServingAttentionEngine`, and `DecodeGraphBucketRunner`):
//! Bridges Layer 5's `PagedKvPool`, `PrefixRadixCache`, `ContinuousBatchScheduler`, and
//! `KvBlockQuantDesc` directly onto Layer 1's fused CPU + CUDA NVRTC kernels:
//! - PagedAttention + Split-K FlashDecoding (`paged_kv_scatter` + `paged_attention_splitk`)
//! - On-the-fly INT8 / FP8_E4M3FN Quantized KV-Cache Attention
//! - Zero-Padding Ragged / Varlen FlashAttention (`flash_attn_varlen`) for mixed chunked-prefill + decode
//! - Cascade / Shared-Prefix 2-Stage LSE Merge (`cascade_merge_lse`)
//! - DeepSeek Absorbed MLA PagedAttention (`absorbed_mla_paged_attention`)
//! - Static-Shape Batch Bucket Decode Graph Runner (`DecodeGraphBucketRunner` with `[1,2,4,8,16,32]` buckets)

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use synop_compute::{
    absorbed_mla_paged_attention, cascade_merge_lse, flash_attn_dispatch, flash_attn_varlen,
    i32_tensor_from_slice, paged_attention_splitk, paged_kv_scatter, ComputeContext, ComputeError,
    DenseTensor, FlashAttnCallDesc, FlashAttnExecReceipt, FlashAttnTileConfig, KvCacheStorageMode,
    PagedAttentionParams, VarlenFlashAttnParams,
};
use synop_hal::{
    CapturedGraphExec, FlashAttentionVersion, GpuArchProfile, GraphCaptureService, HalError,
};

use crate::core::sched::{ServeError, ServeResult};

/// Automatically selected serving attention execution strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ServingAttnStrategy {
    /// Non-contiguous PagedAttention (single-pass when short, Split-K FlashDecoding when long).
    PagedSplitK { num_splits: usize, kv_mode: KvCacheStorageMode },
    /// Zero-padding ragged Varlen FlashAttention for mixed chunked-prefill / decode or H-Net chunks.
    VarlenFlashAttn,
    /// Two-stage Cascade Shared-Prefix Attention + exact FlashAttention-2 LSE merge.
    CascadePrefixMerge { prefix_len: usize, num_splits: usize },
    /// DeepSeek Absorbed MLA directly over compressed `c_KV` pages (4–16× KV memory reduction).
    AbsorbedMlaPaged,
}

/// Request descriptor for a PagedAttention / Split-K / Cascade decode batch.
pub struct PagedDecodeRequest<'a> {
    /// Queries `[B, H_q, D]`.
    pub q: &'a DenseTensor,
    /// Physical paged K cache `[num_blocks, block_size, H_kv, D]` (F32 / INT8 / FP8).
    pub k_cache: &'a DenseTensor,
    /// Physical paged V cache `[num_blocks, block_size, H_kv, D]` (F32 / INT8 / FP8).
    pub v_cache: &'a DenseTensor,
    pub k_scales: Option<&'a DenseTensor>,
    pub v_scales: Option<&'a DenseTensor>,
    /// Logical -> physical page IDs `[B, max_blocks]` (`i32`).
    pub block_tables: &'a DenseTensor,
    /// Active KV context length per sequence `[B]` (`i32`).
    pub context_lens: &'a DenseTensor,
    /// Optional shared-prefix K/V (`[prefix_len, H_kv, D]`) for Cascade Attention when
    /// `PrefixRadixCache` detects a common system prompt across the batch!
    pub shared_prefix_kv: Option<(&'a DenseTensor, &'a DenseTensor)>,
    pub params: PagedAttentionParams,
}

/// Dyn-compatible (`0 E0191`) Layer 5 Serving Attention Backend SPI so FlashAttention-3/4,
/// custom vendor paged kernels, or SynOP's built-in CPU/CUDA NVRTC kernels plug in seamlessly.
pub trait ServingAttentionBackend: Send + Sync {
    fn backend_name(&self) -> &'static str;

    fn plan_decode(
        &self,
        batch_size: usize,
        max_ctx_len: usize,
        has_shared_prefix: bool,
        shared_prefix_len: usize,
        kv_mode: KvCacheStorageMode,
    ) -> ServingAttnStrategy;

    #[allow(clippy::too_many_arguments)]
    fn scatter_kv_pages(
        &self,
        ctx: &ComputeContext,
        k_new: &DenseTensor,
        v_new: &DenseTensor,
        slot_mapping: &DenseTensor,
        k_cache: &mut DenseTensor,
        v_cache: &mut DenseTensor,
        k_scales: Option<&mut DenseTensor>,
        v_scales: Option<&mut DenseTensor>,
        mode: KvCacheStorageMode,
    ) -> ServeResult<()>;

    fn run_paged_decode(
        &self,
        ctx: &ComputeContext,
        req: &PagedDecodeRequest<'_>,
    ) -> ServeResult<(DenseTensor, DenseTensor, ServingAttnStrategy)>;

    #[allow(clippy::too_many_arguments)]
    fn run_varlen_prefill(
        &self,
        ctx: &ComputeContext,
        q: &DenseTensor,
        k: &DenseTensor,
        v: &DenseTensor,
        cu_seqlens_q: &DenseTensor,
        cu_seqlens_k: &DenseTensor,
        params: &VarlenFlashAttnParams,
    ) -> ServeResult<(DenseTensor, DenseTensor)>;

    fn run_absorbed_mla_decode(
        &self,
        ctx: &ComputeContext,
        q_absorbed: &DenseTensor,
        c_kv_cache: &DenseTensor,
        block_tables: &DenseTensor,
        context_lens: &DenseTensor,
        scale: f32,
    ) -> ServeResult<(DenseTensor, DenseTensor)>;
}

const _: Option<&dyn ServingAttentionBackend> = None;

/// Production Layer 5 Serving Attention Engine dispatching directly to Layer 1 CPU + CUDA NVRTC
/// kernels (`paged_kv_scatter`, `paged_attention_splitk`, `flash_attn_varlen`, `cascade_merge_lse`,
/// `absorbed_mla_paged_attention`) with automatic Split-K & Cascade heuristic planning.
#[derive(Debug, Clone)]
pub struct DefaultServingAttentionEngine {
    /// Hardware microarchitecture profile (SM70..SM121 / ROCm / Metal / CPU / OOT).
    pub arch_profile: GpuArchProfile,
    /// SM-tuned FlashAttention tile & pipeline parameters (FA1 / FA2 / FA2-SM120 / FA3 / FA4).
    pub tile_config: FlashAttnTileConfig,
    /// Recommended KV cache quantization mode for this hardware profile.
    pub recommended_kv_mode: KvCacheStorageMode,
    /// Minimum KV context length to trigger FlashDecoding Split-K parallelism.
    pub splitk_min_ctx: usize,
    /// Maximum Split-K partitions per (batch, head).
    pub max_splits: usize,
    /// Minimum shared-prefix length to enable 2-stage Cascade Attention LSE merge.
    pub cascade_min_prefix: usize,
}

impl Default for DefaultServingAttentionEngine {
    fn default() -> Self {
        Self::for_arch_profile(GpuArchProfile::cpu_default())
    }
}

impl DefaultServingAttentionEngine {
    /// Builds a hardware-tuned serving attention engine directly from a Layer 0 [`GpuArchProfile`]
    /// (automatically separating SM80/86, SM89 Ada, SM90 Hopper FA3, SM100/103 Blackwell DC FA4,
    /// and SM120/121 Blackwell Workstation FA2-SM120!).
    pub const fn for_arch_profile(profile: GpuArchProfile) -> Self {
        let tile_config = FlashAttnTileConfig::for_profile(profile);
        let recommended_kv_mode = if profile.supports_fp8_tensorcore {
            KvCacheStorageMode::Fp8E4M3PerToken
        } else if profile.supports_cp_async {
            KvCacheStorageMode::Int8PerToken
        } else {
            KvCacheStorageMode::F32
        };
        Self {
            arch_profile: profile,
            tile_config,
            recommended_kv_mode,
            splitk_min_ctx: tile_config.splitk_min_ctx,
            max_splits: 8,
            cascade_min_prefix: 4,
        }
    }

    /// Auto-probes the active [`ComputeContext`] device profile (zero hardcoded vendor branches!).
    pub fn for_context(ctx: &ComputeContext) -> Self {
        Self::for_arch_profile(ctx.device().capabilities().arch_profile())
    }

    pub const fn preferred_flash_attention(&self) -> FlashAttentionVersion {
        self.arch_profile.preferred_fa
    }

    /// Dispatches versioned FlashAttention (`FA1` / `FA2` / `FA2-SM120` / `FA3` / `FA4` / External Port)
    /// via Layer 1 `flash_attn_dispatch` with strict ISA safety enforcement.
    pub fn run_versioned_flash_attn(
        &self,
        ctx: &ComputeContext,
        desc: &FlashAttnCallDesc<'_>,
    ) -> ServeResult<(DenseTensor, DenseTensor, FlashAttnExecReceipt)> {
        Ok(flash_attn_dispatch(ctx, desc)?)
    }
}

impl ServingAttentionBackend for DefaultServingAttentionEngine {
    fn backend_name(&self) -> &'static str {
        "synop_default_serving_attn_v1"
    }

    fn plan_decode(
        &self,
        batch_size: usize,
        max_ctx_len: usize,
        has_shared_prefix: bool,
        shared_prefix_len: usize,
        kv_mode: KvCacheStorageMode,
    ) -> ServingAttnStrategy {
        let num_splits = if max_ctx_len >= self.splitk_min_ctx {
            // Higher split factor for small-batch long-context decode (FlashDecoding sweet spot!)
            let desired = (max_ctx_len / self.splitk_min_ctx).clamp(2, self.max_splits);
            if batch_size <= 4 {
                desired
            } else {
                desired.min(4)
            }
        } else {
            1
        };
        if has_shared_prefix && shared_prefix_len >= self.cascade_min_prefix {
            ServingAttnStrategy::CascadePrefixMerge {
                prefix_len: shared_prefix_len,
                num_splits,
            }
        } else {
            ServingAttnStrategy::PagedSplitK {
                num_splits,
                kv_mode,
            }
        }
    }

    fn scatter_kv_pages(
        &self,
        ctx: &ComputeContext,
        k_new: &DenseTensor,
        v_new: &DenseTensor,
        slot_mapping: &DenseTensor,
        k_cache: &mut DenseTensor,
        v_cache: &mut DenseTensor,
        k_scales: Option<&mut DenseTensor>,
        v_scales: Option<&mut DenseTensor>,
        mode: KvCacheStorageMode,
    ) -> ServeResult<()> {
        paged_kv_scatter(
            ctx,
            k_new,
            v_new,
            slot_mapping,
            k_cache,
            v_cache,
            k_scales,
            v_scales,
            mode,
        )?;
        Ok(())
    }

    fn run_paged_decode(
        &self,
        ctx: &ComputeContext,
        req: &PagedDecodeRequest<'_>,
    ) -> ServeResult<(DenseTensor, DenseTensor, ServingAttnStrategy)> {
        let b = req.q.dims()[0];
        // Stage 1 (Cascade) when a shared prefix is supplied by PrefixRadixCache:
        if let Some((k_pre, v_pre)) = req.shared_prefix_kv {
            let prefix_len = k_pre.dims()[0];
            let strategy =
                self.plan_decode(b, prefix_len.max(64), true, prefix_len, req.params.kv_mode);

            // Compute shared-prefix attention across the whole batch via single ragged varlen pass
            // (`cu_seqlens_q = [0, b]`, `cu_seqlens_k = [0, prefix_len]`, non-causal because all
            // decode tokens attend to the entire shared prefix!).
            let cu_q = i32_tensor_from_slice(ctx, &[2], &[0, b as i32])?;
            let cu_k = i32_tensor_from_slice(ctx, &[2], &[0, prefix_len as i32])?;
            let pre_params = VarlenFlashAttnParams {
                scale: req.params.scale,
                is_causal: false,
                sliding_window: None,
                logit_softcap: req.params.logit_softcap,
            };
            let (o_pre, lse_pre) =
                flash_attn_varlen(ctx, req.q, k_pre, v_pre, &cu_q, &cu_k, &pre_params)?;

            // Stage 2: Compute per-sequence unique suffix via PagedAttention + Split-K!
            let (o_suf, lse_suf) = paged_attention_splitk(
                ctx,
                req.q,
                req.k_cache,
                req.v_cache,
                req.k_scales,
                req.v_scales,
                req.block_tables,
                req.context_lens,
                &req.params,
            )?;

            // Stage 3: Exact FlashAttention-2 Cascade LSE Merge!
            let (o_merged, lse_merged) = cascade_merge_lse(ctx, &o_pre, &lse_pre, &o_suf, &lse_suf)?;
            return Ok((o_merged, lse_merged, strategy));
        }

        // Standard PagedAttention + Split-K FlashDecoding
        let strategy = ServingAttnStrategy::PagedSplitK {
            num_splits: req.params.num_splits.max(1),
            kv_mode: req.params.kv_mode,
        };
        let (out, lse) = paged_attention_splitk(
            ctx,
            req.q,
            req.k_cache,
            req.v_cache,
            req.k_scales,
            req.v_scales,
            req.block_tables,
            req.context_lens,
            &req.params,
        )?;
        Ok((out, lse, strategy))
    }

    fn run_varlen_prefill(
        &self,
        ctx: &ComputeContext,
        q: &DenseTensor,
        k: &DenseTensor,
        v: &DenseTensor,
        cu_seqlens_q: &DenseTensor,
        cu_seqlens_k: &DenseTensor,
        params: &VarlenFlashAttnParams,
    ) -> ServeResult<(DenseTensor, DenseTensor)> {
        Ok(flash_attn_varlen(
            ctx,
            q,
            k,
            v,
            cu_seqlens_q,
            cu_seqlens_k,
            params,
        )?)
    }

    fn run_absorbed_mla_decode(
        &self,
        ctx: &ComputeContext,
        q_absorbed: &DenseTensor,
        c_kv_cache: &DenseTensor,
        block_tables: &DenseTensor,
        context_lens: &DenseTensor,
        scale: f32,
    ) -> ServeResult<(DenseTensor, DenseTensor)> {
        Ok(absorbed_mla_paged_attention(
            ctx,
            q_absorbed,
            c_kv_cache,
            block_tables,
            context_lens,
            scale,
        )?)
    }
}

// ============================================================================
// Static-Shape Decode Graph Bucket Runner (vLLM/SGLang CUDA Graph Bucket Pattern)
// ============================================================================

/// Telemetry record for a static-shape decode batch bucket.
#[derive(Debug, Clone, Copy, Default)]
pub struct DecodeBucketStats {
    pub bucket_size: usize,
    pub captured: bool,
    pub replay_count: u64,
    pub eager_fallback_count: u64,
}

/// Manages static-shape decode batch buckets (`[1, 2, 4, 8, 16, 32, 64]`) so Layer 5 decode loops
/// eliminate host launch overhead via fixed-size padded batch execution and real hardware graph
/// capture/replay (`GraphCaptureService` + `CapturedGraphExec`), falling back cleanly to eager
/// execution on CPU or uncaptured batches.
pub struct DecodeGraphBucketRunner {
    buckets: Vec<usize>,
    stats: Mutex<BTreeMap<usize, DecodeBucketStats>>,
    graphs: Mutex<BTreeMap<usize, Box<dyn CapturedGraphExec>>>,
}

const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<DecodeGraphBucketRunner>();
};

impl Default for DecodeGraphBucketRunner {
    fn default() -> Self {
        let buckets = vec![1, 2, 4, 8, 16, 32, 64];
        let mut map = BTreeMap::new();
        for &b in &buckets {
            map.insert(
                b,
                DecodeBucketStats {
                    bucket_size: b,
                    captured: false,
                    replay_count: 0,
                    eager_fallback_count: 0,
                },
            );
        }
        Self {
            buckets,
            stats: Mutex::new(map),
            graphs: Mutex::new(BTreeMap::new()),
        }
    }
}

impl DecodeGraphBucketRunner {
    pub fn new(mut buckets: Vec<usize>) -> ServeResult<Self> {
        if buckets.is_empty() || buckets.contains(&0) {
            return Err(ServeError::InvalidConfig {
                reason: "DecodeGraphBucketRunner requires non-empty positive bucket sizes",
            });
        }
        buckets.sort_unstable();
        buckets.dedup();
        let mut map = BTreeMap::new();
        for &b in &buckets {
            map.insert(
                b,
                DecodeBucketStats {
                    bucket_size: b,
                    captured: false,
                    replay_count: 0,
                    eager_fallback_count: 0,
                },
            );
        }
        Ok(Self {
            buckets,
            stats: Mutex::new(map),
            graphs: Mutex::new(BTreeMap::new()),
        })
    }

    /// Selects the smallest static bucket `>= actual_batch`, or `None` if batch exceeds max bucket.
    pub fn select_bucket(&self, actual_batch: usize) -> Option<usize> {
        self.buckets.iter().copied().find(|&b| b >= actual_batch)
    }

    /// Marks a bucket as captured (e.g. after an external L0 `GraphCaptureService` warmup pass).
    pub fn mark_captured(&self, bucket: usize) -> ServeResult<()> {
        let mut g = self.stats.lock().unwrap_or_else(|e| e.into_inner());
        let st = g.get_mut(&bucket).ok_or(ServeError::InvalidConfig {
            reason: "unknown decode graph bucket",
        })?;
        st.captured = true;
        Ok(())
    }

    /// Captures `record_fn` into a live [`CapturedGraphExec`] handle for `bucket` when `ctx`
    /// provides a [`GraphCaptureService`] (CUDA Graph / HIP Graph / Metal CB / OOT service).
    ///
    /// When no capture service is available (e.g. CPU devices), executes `record_fn()` eagerly
    /// and returns `Ok(false)` without falsely marking the bucket as captured.
    pub fn capture_bucket<F>(
        &self,
        ctx: &ComputeContext,
        bucket: usize,
        mut record_fn: F,
    ) -> ServeResult<bool>
    where
        F: FnMut() -> ServeResult<()>,
    {
        {
            let g = self.stats.lock().unwrap_or_else(|e| e.into_inner());
            if !g.contains_key(&bucket) {
                return Err(ServeError::InvalidConfig {
                    reason: "unknown decode graph bucket",
                });
            }
        }

        let graph_svc: Option<Arc<dyn GraphCaptureService>> = ctx
            .graph_capture_service()
            .cloned()
            .or_else(|| {
                ctx.service::<Arc<dyn GraphCaptureService>>()
                    .map(|slot| Arc::clone(slot.as_ref()))
            });

        let Some(svc) = graph_svc else {
            record_fn()?;
            if let Some(st) = self
                .stats
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get_mut(&bucket)
            {
                st.eager_fallback_count += 1;
            }
            return Ok(false);
        };

        let mut captured_err: Option<ServeError> = None;
        let capture_res = svc.capture_stream(ctx.stream().as_ref(), &mut || {
            if let Err(err) = record_fn() {
                let message = err.to_string().into_boxed_str();
                captured_err = Some(err);
                return Err(HalError::DriverBackendError {
                    device: ctx.device_handle(),
                    backend: "DecodeGraphBucketRunner::capture_bucket",
                    raw_code: -1,
                    message,
                });
            }
            Ok(())
        });
        if let Some(err) = captured_err {
            return Err(err);
        }
        let exec = capture_res.map_err(|hal_err| ServeError::Compute(ComputeError::Hal(hal_err)))?;

        {
            let mut graphs = self.graphs.lock().unwrap_or_else(|e| e.into_inner());
            graphs.insert(bucket, exec);
        }
        if let Some(st) = self
            .stats
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get_mut(&bucket)
        {
            st.captured = true;
        }
        Ok(true)
    }

    /// Replays a live captured graph for `bucket` directly onto `ctx.stream()`, incrementing
    /// `replay_count` and returning `Ok(true)`. Returns `Ok(false)` if no live graph is captured.
    pub fn replay_bucket(&self, ctx: &ComputeContext, bucket: usize) -> ServeResult<bool> {
        let replayed = {
            let graphs = self.graphs.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(exec) = graphs.get(&bucket) {
                exec.launch_on(ctx.stream().as_ref())
                    .map_err(|hal_err| ServeError::Compute(ComputeError::Hal(hal_err)))?;
                true
            } else {
                false
            }
        };
        if replayed {
            if let Some(st) = self
                .stats
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get_mut(&bucket)
            {
                st.replay_count += 1;
            }
        }
        Ok(replayed)
    }

    /// Returns `true` iff a live hardware [`CapturedGraphExec`] handle is currently stored for `bucket`.
    pub fn has_live_graph(&self, bucket: usize) -> bool {
        self.graphs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains_key(&bucket)
    }

    /// Drops all live captured graphs (out-of-lock) and resets every bucket's `captured` flag to `false`
    /// (required whenever KV pool slabs or model weights relocate).
    pub fn invalidate_all_graphs(&self) {
        let old_graphs: BTreeMap<usize, Box<dyn CapturedGraphExec>> = {
            let mut graphs = self.graphs.lock().unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut *graphs)
        };
        drop(old_graphs);
        let mut stats = self.stats.lock().unwrap_or_else(|e| e.into_inner());
        for st in stats.values_mut() {
            st.captured = false;
        }
    }

    /// Returns the cumulative replay count across all static decode graph buckets.
    pub fn total_graph_replays(&self) -> u64 {
        self.stats
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .map(|s| s.replay_count)
            .sum()
    }

    /// Executes `f(effective_batch)` using the smallest captured static bucket (padding metadata
    /// cleanly to `bucket_size`) or falls back to eager `actual_batch` if uncaptured/oversized.
    pub fn run_bucketed<T, F>(&self, actual_batch: usize, f: F) -> ServeResult<(T, Option<usize>)>
    where
        F: FnOnce(usize) -> ServeResult<T>,
    {
        if let Some(bucket) = self.select_bucket(actual_batch) {
            let is_captured = {
                let g = self.stats.lock().unwrap_or_else(|e| e.into_inner());
                g.get(&bucket).is_some_and(|s| s.captured)
            };
            if is_captured {
                let out = f(bucket)?;
                if let Some(st) = self
                    .stats
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .get_mut(&bucket)
                {
                    st.replay_count += 1;
                }
                return Ok((out, Some(bucket)));
            } else {
                let out = f(actual_batch)?;
                if let Some(st) = self
                    .stats
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .get_mut(&bucket)
                {
                    st.eager_fallback_count += 1;
                }
                return Ok((out, None));
            }
        }
        let out = f(actual_batch)?;
        Ok((out, None))
    }

    pub fn snapshot_stats(&self) -> Vec<DecodeBucketStats> {
        self.stats
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .copied()
            .collect()
    }
}
