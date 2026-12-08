//! Layer 5: `OffloadedSparseKvPrefetcher` — MSA2 2-Layer Lookahead 4 KB FP8 Host-Offload Prefetcher
//!
//! Implements MiniMax MSA2 Section 4.1 (`4 KB` Shared-KV Host-RAM Offload):
//! - One MSA2 sparse block = `16 tokens × 256 head_dim × 1B FP8` = **exact 4,096 B (`4 KB`) page**
//!   matching OS virtual memory and PCIe burst alignment.
//! - Layer $n-2$'s lookahead indexer predicts Layer $n$'s `Top-k` block indices two layers early,
//!   allowing [`OffloadedSparseKvPrefetcher`] to stage FP8 blocks from Host RAM -> Device HBM
//!   overlapped with intermediate layer compute and dequantize directly into device `DenseTensor`.

use std::collections::{HashMap, VecDeque};

use synop_compute::{ComputeContext, DenseTensor};
use synop_dtype::{ScalarCodec, ScalarDType, F8E4M3};
use synop_hal::CopyEndpoint;

use crate::core::sched::{ServeError, ServeResult};

/// Exact MSA2 Shared-KV block page size: `16 tokens × 256 dims × 1B FP8 = 4096 B` (4 KB).
pub const MSA2_OFFLOAD_BLOCK_TOKENS: usize = 16;
pub const MSA2_OFFLOAD_HEAD_DIM: usize = 256;
pub const MSA2_OFFLOAD_PAGE_BYTES: usize = MSA2_OFFLOAD_BLOCK_TOKENS * MSA2_OFFLOAD_HEAD_DIM;

/// Single host-resident 4 KB FP8 Shared-KV block page + per-block scale factor.
#[derive(Debug, Clone)]
pub struct OffloadedKvPage {
    pub layer_idx: u16,
    pub block_id: u32,
    pub block_tokens: usize,
    pub head_dim: usize,
    pub scale: f32,
    /// Packed FP8 E4M3 payload (`block_tokens * head_dim` bytes; 4,096 B for standard 16×256 MSA2).
    pub fp8_bytes: Vec<u8>,
}

impl OffloadedKvPage {
    /// Quantizes an FP32 Shared-KV block `[block_tokens, head_dim]` into an FP8 E4M3 host page.
    pub fn quantize_from_f32(
        layer_idx: u16,
        block_id: u32,
        block_tokens: usize,
        head_dim: usize,
        values: &[f32],
    ) -> ServeResult<Self> {
        let expected = block_tokens * head_dim;
        if values.len() != expected {
            return Err(ServeError::InvalidPageRange(
                "OffloadedKvPage values length mismatch",
            ));
        }
        let max_abs = values
            .iter()
            .fold(0.0f32, |acc, &v| acc.max(v.abs()))
            .max(1e-6);
        let scale = max_abs / 240.0; // Conservative E4M3 finite dynamic range ceiling.
        let inv_scale = 1.0 / scale;
        let fp8_bytes: Vec<u8> = values
            .iter()
            .map(|&v| F8E4M3::from_f32(v * inv_scale).to_bits())
            .collect();
        Ok(Self {
            layer_idx,
            block_id,
            block_tokens,
            head_dim,
            scale,
            fp8_bytes,
        })
    }

    /// Dequantizes the FP8 host page back to FP32 `[block_tokens, head_dim]`.
    pub fn dequantize_to_f32(&self) -> Vec<f32> {
        self.fp8_bytes
            .iter()
            .map(|&bits| F8E4M3::from_bits(bits).to_f32() * self.scale)
            .collect()
    }

    pub fn payload_bytes(&self) -> usize {
        self.fp8_bytes.len()
    }
}

/// Telemetry for 2-layer lookahead host-offload KV prefetching.
#[derive(Debug, Clone, Copy, Default)]
pub struct OffloadPrefetchStats {
    pub stored_host_pages: usize,
    pub total_host_bytes: usize,
    pub prefetch_requests: u64,
    pub hbm_cache_hits: u64,
    pub hbm_cache_misses: u64,
    pub pcie_h2d_bytes: u64,
}

/// Pending 2-layer lookahead prefetch ticket issued at layer `n - 2` and consumed at layer `n`.
#[derive(Debug, Clone)]
pub struct LookaheadPrefetchTicket {
    pub target_layer: u16,
    pub block_ids: Vec<u32>,
}

/// Host-RAM 4 KB FP8 Shared-KV store + bounded HBM LRU staging cache driven by 2-layer lookahead.
pub struct OffloadedSparseKvPrefetcher {
    pub block_tokens: usize,
    pub head_dim: usize,
    pub hbm_cache_capacity_pages: usize,
    host_pages: HashMap<(u16, u32), OffloadedKvPage>,
    hbm_cache: HashMap<(u16, u32), DenseTensor>,
    hbm_lru: VecDeque<(u16, u32)>,
    pending_tickets: VecDeque<LookaheadPrefetchTicket>,
    stats: OffloadPrefetchStats,
}

impl OffloadedSparseKvPrefetcher {
    pub fn new(block_tokens: usize, head_dim: usize, hbm_cache_capacity_pages: usize) -> Self {
        Self {
            block_tokens: block_tokens.max(1),
            head_dim: head_dim.max(1),
            hbm_cache_capacity_pages: hbm_cache_capacity_pages.max(1),
            host_pages: HashMap::new(),
            hbm_cache: HashMap::new(),
            hbm_lru: VecDeque::new(),
            pending_tickets: VecDeque::new(),
            stats: OffloadPrefetchStats::default(),
        }
    }

    /// Standard MSA2 4 KB page prefetcher (`16 tokens × 256 dims × 1B FP8 = 4,096 B`).
    pub fn msa2_4kb(hbm_cache_capacity_pages: usize) -> Self {
        Self::new(
            MSA2_OFFLOAD_BLOCK_TOKENS,
            MSA2_OFFLOAD_HEAD_DIM,
            hbm_cache_capacity_pages,
        )
    }

    /// Offloads a Shared-KV block into Host RAM as an FP8 page.
    pub fn offload_block_from_f32(
        &mut self,
        layer_idx: u16,
        block_id: u32,
        values: &[f32],
    ) -> ServeResult<usize> {
        let page = OffloadedKvPage::quantize_from_f32(
            layer_idx,
            block_id,
            self.block_tokens,
            self.head_dim,
            values,
        )?;
        let nbytes = page.payload_bytes();
        let key = (layer_idx, block_id);
        if self.host_pages.insert(key, page).is_none() {
            self.stats.stored_host_pages += 1;
            self.stats.total_host_bytes += nbytes;
        }
        Ok(nbytes)
    }

    /// Schedules a 2-layer lookahead prefetch from layer `n - 2` for `target_layer = n` and
    /// immediately stages missing pages into device HBM (`ctx`)!
    pub fn schedule_lookahead_prefetch(
        &mut self,
        ctx: &ComputeContext,
        target_layer: u16,
        block_ids: &[u32],
    ) -> ServeResult<usize> {
        self.stats.prefetch_requests += 1;
        let mut transferred_pages = 0usize;
        for &bid in block_ids {
            let key = (target_layer, bid);
            if self.hbm_cache.contains_key(&key) {
                self.stats.hbm_cache_hits += 1;
                continue;
            }
            self.stats.hbm_cache_misses += 1;
            let page = self.host_pages.get(&key).ok_or(ServeError::InvalidPageRange(
                "offloaded KV page not found in host store",
            ))?;
            let deq = page.dequantize_to_f32();
            let dev_t = DenseTensor::from_f32_slice(
                ctx,
                &[self.block_tokens as i64, self.head_dim as i64],
                &deq,
            )
            .map_err(ServeError::Compute)?;
            self.stats.pcie_h2d_bytes += page.payload_bytes() as u64;
            transferred_pages += 1;

            if self.hbm_cache.len() >= self.hbm_cache_capacity_pages {
                if let Some(evict) = self.hbm_lru.pop_front() {
                    self.hbm_cache.remove(&evict);
                }
            }
            self.hbm_cache.insert(key, dev_t);
            self.hbm_lru.push_back(key);
        }
        self.pending_tickets.push_back(LookaheadPrefetchTicket {
            target_layer,
            block_ids: block_ids.to_vec(),
        });
        Ok(transferred_pages)
    }

    /// Gathers the prefetched device-resident `[K * block_tokens, head_dim]` Shared-KV tensor at layer `n`.
    pub fn consume_prefetched_blocks(
        &mut self,
        ctx: &ComputeContext,
        layer_idx: u16,
        block_ids: &[u32],
    ) -> ServeResult<DenseTensor> {
        // Ensure any unprefetched blocks are faulted in seamlessly.
        let missing: Vec<u32> = block_ids
            .iter()
            .copied()
            .filter(|&bid| !self.hbm_cache.contains_key(&(layer_idx, bid)))
            .collect();
        if !missing.is_empty() {
            self.schedule_lookahead_prefetch(ctx, layer_idx, &missing)?;
        }
        // Pop matching lookahead ticket if present.
        if let Some(front) = self.pending_tickets.front() {
            if front.target_layer == layer_idx {
                self.pending_tickets.pop_front();
            }
        }
        // Device-to-Device direct assembly (ZERO host `to_f32_vec` roundtrip!).
        let out = DenseTensor::allocate(
            ctx,
            &[(block_ids.len() * self.block_tokens) as i64, self.head_dim as i64],
            ScalarDType::F32,
        )
        .map_err(ServeError::Compute)?;
        let block_bytes = self.block_tokens * self.head_dim * core::mem::size_of::<f32>();
        for (i, &bid) in block_ids.iter().enumerate() {
            let t = self.hbm_cache.get(&(layer_idx, bid)).ok_or(
                ServeError::InvalidPageRange("prefetched block missing from HBM cache"),
            )?;
            ctx.device()
                .copy_async(
                    ctx.stream().as_ref(),
                    CopyEndpoint::device_buf(t.buffer(), 0),
                    CopyEndpoint::device_buf(out.buffer(), i * block_bytes),
                    block_bytes,
                )
                .map_err(|e| ServeError::Compute(synop_compute::ComputeError::Hal(e)))?;
        }
        Ok(out)
    }

    pub fn stats(&self) -> OffloadPrefetchStats {
        self.stats
    }
}
