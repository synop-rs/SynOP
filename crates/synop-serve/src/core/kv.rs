//! Class 162 — `crates/synop-serve/src/core/kv.rs`:
//! Real CPU/GPU `DenseTensor`-backed `PagedKvPool`, `KvBlockTable` (`PagedKvBlockTable`),
//! `KvCacheManager`, RAII `PageLeaseGuard` (`dma_pin_cnt` seal), 64B Pure C99 POD
//! `SeqLayerReady`, 48B `KvBlockQuantDesc`, and 32B `KvRewindReceipt`.

use core::ops::Range;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, RwLock};

use synop_compute::{ComputeContext, DenseTensor};
use synop_dtype::{ScalarDType, StorageFormat};
use synop_hal::{DeviceHandle, ForkEpochStamp, HalEventToken};

use crate::core::sched::{
    monotonic_now_ns, ContinuousBatchScheduler, RequestId, SeqId, ServeError, ServeResult,
};

// ============================================================================
// Fixed-Layout PODs & Enums (162)
// ============================================================================

/// 4-byte physical page identifier inside `PagedKvPool`.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PagedBlockId(pub u32);

/// 1-byte DMA page lease direction.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PageLeaseKind {
    DmaRead = 0,
    DmaWrite = 1,
    HostSwapDma = 2,
}

/// 1-byte KV cache quantization format discriminator.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum KvQuantKind {
    UnquantizedDense = 0,
    Fp8E4M3Fn = 1,
    Fp8E5M2 = 2,
    Fp8E4M3Fnuz = 3,
    Int4SymmetricGroup = 4,
    Int4AsymmetricGroup = 5,
    MlaCompressedLatent = 6,
    /// Google Research TurboQuant 3-bit online KV compression (2b MSE + 1b QJL residual or 3b MSE).
    TurboQuant3Bit = 7,
    /// Google Research TurboQuant 4-bit online KV compression (3b MSE + 1b QJL residual or 4b MSE).
    TurboQuant4Bit = 8,
}

/// Exact **16-byte** Pure C99 POD page-table entry.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct KvPageEntry {
    pub block_id: PagedBlockId,
    pub alloc_gen: u16,
    pub filled_tokens: u16,
    pub flags: u32,
    pub swap_slot_id: u32,
}

impl KvPageEntry {
    pub const SWAP_NONE: u32 = u32::MAX;
    pub const FLAG_SHARED_PREFIX: u32 = 1 << 0;
    pub const FLAG_SWAPPED_HOST: u32 = 1 << 1;
    pub const FLAG_DEFERRED_REWIND: u32 = 1 << 2;
}

/// Exact **32-byte** Pure C99 POD speculative/truncation rewind receipt.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct KvRewindReceipt {
    pub seq_id_raw: u64,
    pub reclaimed_bytes: u64,
    pub previous_token_len: u32,
    pub committed_token_len: u32,
    pub reclaimed_immediately_pages: u32,
    pub deferred_pinned_pages: u32,
}

/// Exact **48-byte** `#[repr(C)]` KV block quantization & layout descriptor.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct KvBlockQuantDesc {
    pub block_bytes: u64,
    pub kv_storage_format: StorageFormat,
    pub page_size_tokens: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub rope_head_dim: u32,
    pub num_layers: u32,
    pub quant_group_size: u32,
    pub scale_offset_in_block: u32,
    pub quant_kind: KvQuantKind,
    pub scale_dtype: ScalarDType,
    pub descale_granularity: u8,
    pub flags: u8,
}

impl KvBlockQuantDesc {
    pub const GRAN_PER_TENSOR: u8 = 0;
    pub const GRAN_PER_HEAD: u8 = 1;
    pub const GRAN_PER_PAGE: u8 = 2;
    pub const GRAN_PER_GROUP: u8 = 3;

    pub fn dense_f32(
        page_size_tokens: u32,
        num_kv_heads: u32,
        head_dim: u32,
        num_layers: u32,
    ) -> ServeResult<Self> {
        if !page_size_tokens.is_power_of_two() || num_kv_heads == 0 || head_dim == 0 || num_layers == 0
        {
            return Err(ServeError::InvalidKvQuantSpec(
                "page_size_tokens must be pow2 and heads/dim/layers > 0",
            ));
        }
        // K + V per page per layer in F32 (4B each).
        let block_bytes = 2u64
            * (page_size_tokens as u64)
            * (num_kv_heads as u64)
            * (head_dim as u64)
            * 4u64;
        Ok(Self {
            block_bytes,
            kv_storage_format: StorageFormat::Dense(ScalarDType::F32),
            page_size_tokens,
            num_kv_heads,
            head_dim,
            rope_head_dim: 0,
            num_layers,
            quant_group_size: 0,
            scale_offset_in_block: 0,
            quant_kind: KvQuantKind::UnquantizedDense,
            scale_dtype: ScalarDType::F32,
            descale_granularity: Self::GRAN_PER_TENSOR,
            flags: 0,
        })
    }

    pub fn validate(&self) -> ServeResult<()> {
        if !self.page_size_tokens.is_power_of_two() || self.block_bytes == 0 || self.num_layers == 0
        {
            return Err(ServeError::InvalidKvQuantSpec(
                "invalid KvBlockQuantDesc dimensions or block_bytes",
            ));
        }
        Ok(())
    }

    /// Stable 32-bit quant fingerprint consumed by `163::RadixEdgeKey` to prevent cross-precision poisoning.
    pub const fn quant_fingerprint(&self) -> u32 {
        let mut h: u32 = 0x811C_9DC5;
        h = (h ^ (self.page_size_tokens)).wrapping_mul(0x0100_0193);
        h = (h ^ (self.num_kv_heads)).wrapping_mul(0x0100_0193);
        h = (h ^ (self.head_dim)).wrapping_mul(0x0100_0193);
        h = (h ^ (self.rope_head_dim)).wrapping_mul(0x0100_0193);
        h = (h ^ (self.quant_kind as u32)).wrapping_mul(0x0100_0193);
        h = (h ^ (self.scale_dtype as u32)).wrapping_mul(0x0100_0193);
        h = (h ^ (self.quant_group_size)).wrapping_mul(0x0100_0193);
        h ^ (self.flags as u32)
    }

    pub const fn is_mla(&self) -> bool {
        matches!(self.quant_kind, KvQuantKind::MlaCompressedLatent)
    }

    pub const fn is_turboquant(&self) -> bool {
        matches!(
            self.quant_kind,
            KvQuantKind::TurboQuant3Bit | KvQuantKind::TurboQuant4Bit
        )
    }

    /// Constructs a TurboQuant 3-bit (`2b MSE + 1b QJL` for K, `3b MSE` for V) KV page descriptor
    /// with zero per-block min/max metadata overhead (only 1 scalar norm per head vector).
    pub fn turboquant_3bit(
        page_size_tokens: u32,
        num_kv_heads: u32,
        head_dim: u32,
        num_layers: u32,
    ) -> ServeResult<Self> {
        Self::turboquant_with_bits(page_size_tokens, num_kv_heads, head_dim, num_layers, 3)
    }

    /// Constructs a TurboQuant 4-bit (`3b MSE + 1b QJL` for K, `4b MSE` for V) KV page descriptor.
    pub fn turboquant_4bit(
        page_size_tokens: u32,
        num_kv_heads: u32,
        head_dim: u32,
        num_layers: u32,
    ) -> ServeResult<Self> {
        Self::turboquant_with_bits(page_size_tokens, num_kv_heads, head_dim, num_layers, 4)
    }

    fn turboquant_with_bits(
        page_size_tokens: u32,
        num_kv_heads: u32,
        head_dim: u32,
        num_layers: u32,
        bits: u32,
    ) -> ServeResult<Self> {
        if !page_size_tokens.is_power_of_two()
            || num_kv_heads == 0
            || !head_dim.is_power_of_two()
            || num_layers == 0
        {
            return Err(ServeError::InvalidKvQuantSpec(
                "TurboQuant KV requires pow2 page_size_tokens & pow2 head_dim and heads/layers > 0",
            ));
        }
        // Per head vector: packed `bits * head_dim / 8` bytes + 4B vector_norm (+ 4B QJL residual norm for K).
        let packed_per_vec = ((head_dim as u64) * (bits as u64)).div_ceil(8);
        let k_vec_bytes = packed_per_vec + 8; // vector_norm + qjl_residual_norm
        let v_vec_bytes = packed_per_vec + 4; // vector_norm only (MSE stage)
        let block_bytes =
            (page_size_tokens as u64) * (num_kv_heads as u64) * (k_vec_bytes + v_vec_bytes);
        let quant_kind = if bits == 3 {
            KvQuantKind::TurboQuant3Bit
        } else {
            KvQuantKind::TurboQuant4Bit
        };
        Ok(Self {
            block_bytes,
            kv_storage_format: StorageFormat::Dense(ScalarDType::U8),
            page_size_tokens,
            num_kv_heads,
            head_dim,
            rope_head_dim: 0,
            num_layers,
            quant_group_size: head_dim,
            scale_offset_in_block: 0,
            quant_kind,
            scale_dtype: ScalarDType::F32,
            descale_granularity: Self::GRAN_PER_HEAD,
            flags: 0,
        })
    }
}

/// Gate 0 §2.2 #2: Exact **64-byte** (`1x` cache line) Pure C99 POD embedding 24B `HalEventToken`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SeqLayerReady {
    pub req_id_raw: u64,
    pub seq_id_raw: u64,
    pub dma_fence: HalEventToken,
    pub ready_timestamp_ns: u64,
    pub peer_id: u32,
    pub flags: u32,
    pub layer_idx: u16,
    pub total_layers: u16,
    pub transferred_pages: u32,
}

impl SeqLayerReady {
    pub const LOCAL_PEER_NONE: u32 = u32::MAX;
    pub const FLAG_REMOTE_RDMA: u32 = 1 << 0;
    pub const FLAG_FINAL_LAYER: u32 = 1 << 1;
    pub const FLAG_BATCHED_ALL_LAYERS: u32 = 1 << 2;

    #[allow(clippy::too_many_arguments)]
    pub fn new(
        req_id: RequestId,
        seq_id: SeqId,
        layer_idx: u16,
        total_layers: u16,
        dma_fence: HalEventToken,
        peer_id: Option<u32>,
        transferred_pages: u32,
        mut flags: u32,
    ) -> ServeResult<Self> {
        if total_layers == 0 || layer_idx >= total_layers || total_layers > 256 {
            return Err(ServeError::LayerIndexOutOfBounds {
                layer_idx,
                total_layers,
            });
        }
        if layer_idx + 1 == total_layers {
            flags |= Self::FLAG_FINAL_LAYER;
        }
        Ok(Self {
            req_id_raw: req_id.raw(),
            seq_id_raw: seq_id.raw(),
            dma_fence,
            ready_timestamp_ns: monotonic_now_ns(),
            peer_id: peer_id.unwrap_or(Self::LOCAL_PEER_NONE),
            flags,
            layer_idx,
            total_layers,
            transferred_pages,
        })
    }

    pub fn req_id(&self) -> ServeResult<RequestId> {
        RequestId::new(self.req_id_raw).ok_or(ServeError::InvalidConfig {
            reason: "SeqLayerReady req_id_raw == 0",
        })
    }

    pub fn seq_id(&self) -> ServeResult<SeqId> {
        SeqId::new(self.seq_id_raw).ok_or(ServeError::InvalidConfig {
            reason: "SeqLayerReady seq_id_raw == 0",
        })
    }

    pub const fn is_final_layer(&self) -> bool {
        (self.flags & Self::FLAG_FINAL_LAYER) != 0
    }

    /// Delivers 0.0ms CQ readiness downward into `161::ContinuousBatchScheduler`.
    pub fn deliver_to(&self, sched: &ContinuousBatchScheduler) -> ServeResult<bool> {
        sched.notify_seq_layer_ready(
            self.req_id()?,
            self.seq_id()?,
            self.layer_idx,
            self.total_layers,
            self.dma_fence,
        )
    }
}

const _: () = {
    assert!(core::mem::size_of::<PageLeaseKind>() == 1);
    assert!(core::mem::size_of::<KvQuantKind>() == 1);
    assert!(core::mem::size_of::<KvPageEntry>() == 16);
    assert!(core::mem::align_of::<KvPageEntry>() == 4);
    assert!(core::mem::size_of::<KvRewindReceipt>() == 32);
    assert!(core::mem::align_of::<KvRewindReceipt>() == 8);
    assert!(core::mem::size_of::<KvBlockQuantDesc>() == 48);
    assert!(core::mem::align_of::<KvBlockQuantDesc>() == 8);
    assert!(core::mem::size_of::<SeqLayerReady>() == 64);
    assert!(core::mem::align_of::<SeqLayerReady>() == 8);
};

// ============================================================================
// Atomic 64-bit Page Pool (`PagedKvPool`) + RAII `PagedBlockLease` & `PageLeaseGuard`
// ============================================================================

/// Bit-packed 64-bit page state: `[ref:24 | dma_pin:24 | gen:12 | flags:4]`.
const REF_MASK: u64 = 0x00FF_FFFF;
const PIN_SHIFT: u32 = 24;
const PIN_MASK: u64 = 0x00FF_FFFF << PIN_SHIFT;
const GEN_SHIFT: u32 = 48;
const GEN_MASK: u64 = 0x0FFF << GEN_SHIFT;
const FLAG_PREFIX_CACHED: u64 = 1 << 60;
const FLAG_DEFERRED_RECLAIM: u64 = 1 << 61;

/// Physical paged KV slab pool backed by real CPU/GPU `DenseTensor` K/V buffers (1x boot slab).
pub struct PagedKvPool {
    device: DeviceHandle,
    quant_desc: KvBlockQuantDesc,
    total_blocks: u32,
    /// Per-block atomic `[ref:24 | dma_pin:24 | gen:12 | flags:4]`.
    states: Box<[AtomicU64]>,
    free_list: Mutex<Vec<u32>>,
    /// Real device-resident K/V slab buffers per page (`[page_size * num_kv_heads * head_dim]` each,
    /// allocated lazily or pre-warmed on `ComputeContext` — works identically on CPU and RTX 6000 Ada GPU).
    k_pages: RwLock<Vec<Option<DenseTensor>>>,
    v_pages: RwLock<Vec<Option<DenseTensor>>>,
    /// Host swap staging buffer for `SwapToHostPinned` preemption (blocked while `dma_pin > 0`).
    host_swap: Mutex<HashMap<u32, (Vec<f32>, Vec<f32>)>>,
    next_swap_slot: AtomicU32,
}

impl PagedKvPool {
    pub fn new(
        device: DeviceHandle,
        quant_desc: KvBlockQuantDesc,
        total_blocks: u32,
    ) -> ServeResult<Arc<Self>> {
        quant_desc.validate()?;
        if total_blocks == 0 {
            return Err(ServeError::InvalidConfig {
                reason: "PagedKvPool total_blocks must be > 0",
            });
        }
        let states: Vec<AtomicU64> = (0..total_blocks).map(|_| AtomicU64::new(0)).collect();
        let free_list: Vec<u32> = (0..total_blocks).rev().collect();
        Ok(Arc::new(Self {
            device,
            quant_desc,
            total_blocks,
            states: states.into_boxed_slice(),
            free_list: Mutex::new(free_list),
            k_pages: RwLock::new(vec![None; total_blocks as usize]),
            v_pages: RwLock::new(vec![None; total_blocks as usize]),
            host_swap: Mutex::new(HashMap::new()),
            next_swap_slot: AtomicU32::new(1),
        }))
    }

    pub const fn device(&self) -> DeviceHandle {
        self.device
    }

    pub const fn quant_desc(&self) -> &KvBlockQuantDesc {
        &self.quant_desc
    }

    pub const fn total_blocks(&self) -> u32 {
        self.total_blocks
    }

    pub fn free_blocks(&self) -> u32 {
        self.free_list.lock().unwrap_or_else(|e| e.into_inner()).len() as u32
    }

    pub fn pinned_blocks(&self) -> u32 {
        self.states
            .iter()
            .filter(|s| ((s.load(Ordering::Acquire) & PIN_MASK) >> PIN_SHIFT) > 0)
            .count() as u32
    }

    pub fn alloc_block(self: &Arc<Self>) -> ServeResult<PagedBlockLease> {
        let idx = {
            let mut fl = self.free_list.lock().unwrap_or_else(|e| e.into_inner());
            fl.pop().ok_or(ServeError::KvPoolExhausted {
                requested: 1,
                free: 0,
            })?
        };
        let slot = &self.states[idx as usize];
        let prev = slot.load(Ordering::Acquire);
        let next_gen = (((prev & GEN_MASK) >> GEN_SHIFT) + 1) & 0x0FFF;
        let packed = 1u64 | (next_gen << GEN_SHIFT);
        slot.store(packed, Ordering::Release);
        Ok(PagedBlockLease {
            pool: Arc::clone(self),
            block_id: PagedBlockId(idx),
            alloc_gen: next_gen as u16,
            is_dma_pin: false,
            released: AtomicBool::new(false),
        })
    }

    pub fn dma_pin_count(&self, block_id: PagedBlockId) -> u32 {
        let v = self.states[block_id.0 as usize].load(Ordering::Acquire);
        ((v & PIN_MASK) >> PIN_SHIFT) as u32
    }

    pub fn ref_count(&self, block_id: PagedBlockId) -> u32 {
        let v = self.states[block_id.0 as usize].load(Ordering::Acquire);
        (v & REF_MASK) as u32
    }

    pub fn mark_prefix_cached(&self, block_id: PagedBlockId, cached: bool) {
        let slot = &self.states[block_id.0 as usize];
        if cached {
            slot.fetch_or(FLAG_PREFIX_CACHED, Ordering::AcqRel);
        } else {
            slot.fetch_and(!FLAG_PREFIX_CACHED, Ordering::AcqRel);
        }
    }

    /// Returns `true` iff the block has `dma_pin_cnt == 0` and can be evicted from PrefixRadixCache.
    pub fn can_evict_prefix_block(&self, block_id: PagedBlockId) -> bool {
        let v = self.states[block_id.0 as usize].load(Ordering::Acquire);
        let pins = (v & PIN_MASK) >> PIN_SHIFT;
        let refs = v & REF_MASK;
        pins == 0 && refs <= 1
    }

    /// Marks a page as deferred-reclaim if `dma_pin_cnt > 0`; returns `true` if deferred.
    pub fn mark_deferred_reclaim_if_pinned(&self, block_id: PagedBlockId) -> bool {
        let slot = &self.states[block_id.0 as usize];
        let v = slot.load(Ordering::Acquire);
        if ((v & PIN_MASK) >> PIN_SHIFT) > 0 {
            slot.fetch_or(FLAG_DEFERRED_RECLAIM, Ordering::AcqRel);
            true
        } else {
            false
        }
    }

    /// Writes real K/V `DenseTensor` page tensors on `ctx` (CPU or GPU).
    pub fn write_page_kv(
        &self,
        block_id: PagedBlockId,
        k_page: DenseTensor,
        v_page: DenseTensor,
    ) -> ServeResult<()> {
        let idx = block_id.0 as usize;
        if idx >= self.total_blocks as usize {
            return Err(ServeError::InvalidPageRange("block_id out of bounds"));
        }
        self.k_pages.write().unwrap_or_else(|e| e.into_inner())[idx] = Some(k_page);
        self.v_pages.write().unwrap_or_else(|e| e.into_inner())[idx] = Some(v_page);
        Ok(())
    }

    pub fn read_page_kv(
        &self,
        block_id: PagedBlockId,
    ) -> ServeResult<Option<(DenseTensor, DenseTensor)>> {
        let idx = block_id.0 as usize;
        if idx >= self.total_blocks as usize {
            return Err(ServeError::InvalidPageRange("block_id out of bounds"));
        }
        let k = self.k_pages.read().unwrap_or_else(|e| e.into_inner())[idx].clone();
        let v = self.v_pages.read().unwrap_or_else(|e| e.into_inner())[idx].clone();
        Ok(match (k, v) {
            (Some(kt), Some(vt)) => Some((kt, vt)),
            _ => None,
        })
    }

    /// Swaps a page's K/V tensors out to host memory (`SwapToHostPinned`), refusing if `dma_pin_cnt > 0`.
    pub fn swap_out_page(
        &self,
        ctx: &ComputeContext,
        seq_id: SeqId,
        block_id: PagedBlockId,
    ) -> ServeResult<u32> {
        let pins = self.dma_pin_count(block_id);
        if pins > 0 {
            return Err(ServeError::PagePinnedByDma {
                seq_id,
                active_pins: pins,
            });
        }
        let idx = block_id.0 as usize;
        let k_vec = match self.k_pages.write().unwrap_or_else(|e| e.into_inner())[idx].take() {
            Some(t) => t.to_f32_vec(ctx)?,
            None => Vec::new(),
        };
        let v_vec = match self.v_pages.write().unwrap_or_else(|e| e.into_inner())[idx].take() {
            Some(t) => t.to_f32_vec(ctx)?,
            None => Vec::new(),
        };
        let swap_id = self.next_swap_slot.fetch_add(1, Ordering::Relaxed);
        self.host_swap.lock().unwrap_or_else(|e| e.into_inner()).insert(swap_id, (k_vec, v_vec));
        Ok(swap_id)
    }

    /// Restores a previously swapped-out page back onto `ctx` (CPU or GPU).
    pub fn swap_in_page(
        &self,
        ctx: &ComputeContext,
        block_id: PagedBlockId,
        swap_slot_id: u32,
        shape: &[i64],
    ) -> ServeResult<()> {
        let (k_vec, v_vec) = self
            .host_swap
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&swap_slot_id)
            .ok_or(ServeError::InvalidPageRange("unknown swap_slot_id"))?;
        if !k_vec.is_empty() && !v_vec.is_empty() {
            let kt = DenseTensor::from_f32_slice(ctx, shape, &k_vec)?;
            let vt = DenseTensor::from_f32_slice(ctx, shape, &v_vec)?;
            self.write_page_kv(block_id, kt, vt)?;
        }
        Ok(())
    }

    fn release_handle(&self, block_id: PagedBlockId, is_dma_pin: bool) {
        let idx = block_id.0 as usize;
        let slot = &self.states[idx];
        let prev = if is_dma_pin {
            slot.fetch_sub(1u64 << PIN_SHIFT, Ordering::AcqRel)
        } else {
            slot.fetch_sub(1u64, Ordering::AcqRel)
        };
        let new_val = if is_dma_pin {
            prev.wrapping_sub(1u64 << PIN_SHIFT)
        } else {
            prev.wrapping_sub(1u64)
        };
        let new_refs = new_val & REF_MASK;
        let new_pins = (new_val & PIN_MASK) >> PIN_SHIFT;
        if new_refs == 0 && new_pins == 0 {
            // Clear page tensors out-of-lock and recycle block to free list.
            self.k_pages.write().unwrap_or_else(|e| e.into_inner())[idx] = None;
            self.v_pages.write().unwrap_or_else(|e| e.into_inner())[idx] = None;
            slot.fetch_and(!(FLAG_PREFIX_CACHED | FLAG_DEFERRED_RECLAIM), Ordering::AcqRel);
            self.free_list.lock().unwrap_or_else(|e| e.into_inner()).push(block_id.0);
        }
    }
}

/// RAII reference-counted physical page lease inside [`PagedKvPool`].
pub struct PagedBlockLease {
    pool: Arc<PagedKvPool>,
    block_id: PagedBlockId,
    alloc_gen: u16,
    is_dma_pin: bool,
    released: AtomicBool,
}

impl PagedBlockLease {
    pub const fn block_id(&self) -> PagedBlockId {
        self.block_id
    }

    pub const fn alloc_gen(&self) -> u16 {
        self.alloc_gen
    }

    pub fn byte_offset(&self) -> u64 {
        (self.block_id.0 as u64) * self.pool.quant_desc.block_bytes
    }

    pub fn byte_len(&self) -> u64 {
        self.pool.quant_desc.block_bytes
    }

    /// O(1) zero-copy CoW reference clone (used by `PrefixRadixCache` and beam fork).
    pub fn clone_ref(&self) -> Self {
        let slot = &self.pool.states[self.block_id.0 as usize];
        slot.fetch_add(1u64, Ordering::AcqRel);
        Self {
            pool: Arc::clone(&self.pool),
            block_id: self.block_id,
            alloc_gen: self.alloc_gen,
            is_dma_pin: false,
            released: AtomicBool::new(false),
        }
    }

    /// Acquires a DMA pin lease on the same physical page (`dma_pin_cnt += 1`).
    pub fn acquire_dma_pin(&self) -> Self {
        let slot = &self.pool.states[self.block_id.0 as usize];
        slot.fetch_add(1u64 << PIN_SHIFT, Ordering::AcqRel);
        Self {
            pool: Arc::clone(&self.pool),
            block_id: self.block_id,
            alloc_gen: self.alloc_gen,
            is_dma_pin: true,
            released: AtomicBool::new(false),
        }
    }
}

impl Drop for PagedBlockLease {
    fn drop(&mut self) {
        if !self.released.swap(true, Ordering::AcqRel) {
            self.pool.release_handle(self.block_id, self.is_dma_pin);
        }
    }
}

/// Gate 0 §2.2 #2: RAII DMA Pin Guard sealing pages against preemption, eviction, and UAF rewind.
pub struct PageLeaseGuard {
    req_id: RequestId,
    seq_id: SeqId,
    kind: PageLeaseKind,
    peer_id: Option<u32>,
    pinned_leases: Vec<PagedBlockLease>,
    completion_fence: Option<HalEventToken>,
    seq_pin_counter: Arc<AtomicU32>,
    released: AtomicBool,
}

impl PageLeaseGuard {
    pub(crate) fn acquire(
        req_id: RequestId,
        seq_id: SeqId,
        kind: PageLeaseKind,
        peer_id: Option<u32>,
        source_leases: &[PagedBlockLease],
        seq_pin_counter: Arc<AtomicU32>,
    ) -> ServeResult<Self> {
        if source_leases.is_empty() {
            return Err(ServeError::InvalidPageRange(
                "PageLeaseGuard requires at least 1 page",
            ));
        }
        let pinned_leases: Vec<PagedBlockLease> =
            source_leases.iter().map(|l| l.acquire_dma_pin()).collect();
        seq_pin_counter.fetch_add(pinned_leases.len() as u32, Ordering::AcqRel);
        Ok(Self {
            req_id,
            seq_id,
            kind,
            peer_id,
            pinned_leases,
            completion_fence: None,
            seq_pin_counter,
            released: AtomicBool::new(false),
        })
    }

    pub const fn req_id(&self) -> RequestId {
        self.req_id
    }

    pub const fn seq_id(&self) -> SeqId {
        self.seq_id
    }

    pub const fn kind(&self) -> PageLeaseKind {
        self.kind
    }

    pub const fn peer_id(&self) -> Option<u32> {
        self.peer_id
    }

    pub fn pinned_page_count(&self) -> usize {
        self.pinned_leases.len()
    }

    pub const fn completion_fence(&self) -> Option<HalEventToken> {
        self.completion_fence
    }

    pub fn attach_fence(&mut self, fence: HalEventToken) {
        self.completion_fence = Some(fence);
    }

    pub fn page_extents(&self) -> Vec<(PagedBlockId, u64, u64)> {
        self.pinned_leases
            .iter()
            .map(|l| (l.block_id(), l.byte_offset(), l.byte_len()))
            .collect()
    }

    pub fn release_now(mut self) -> usize {
        self.release_inner()
    }

    fn release_inner(&mut self) -> usize {
        if self.released.swap(true, Ordering::AcqRel) {
            return 0;
        }
        let n = self.pinned_leases.len();
        self.seq_pin_counter
            .fetch_sub(n as u32, Ordering::AcqRel);
        self.pinned_leases.clear();
        n
    }
}

impl Drop for PageLeaseGuard {
    fn drop(&mut self) {
        self.release_inner();
    }
}

// ============================================================================
// Per-Sequence `KvBlockTable` (`PagedKvBlockTable`) & `KvCacheManager`
// ============================================================================

pub struct KvBlockTable {
    req_id: RequestId,
    seq_id: SeqId,
    page_size_tokens: u32,
    logical_token_len: u32,
    shared_prefix_pages: u32,
    entries: Vec<KvPageEntry>,
    leases: Vec<PagedBlockLease>,
    active_dma_pins: Arc<AtomicU32>,
}

pub type PagedKvBlockTable = KvBlockTable;

impl KvBlockTable {
    pub fn new(req_id: RequestId, seq_id: SeqId, page_size_tokens: u32) -> Self {
        Self {
            req_id,
            seq_id,
            page_size_tokens,
            logical_token_len: 0,
            shared_prefix_pages: 0,
            entries: Vec::new(),
            leases: Vec::new(),
            active_dma_pins: Arc::new(AtomicU32::new(0)),
        }
    }

    pub fn attach_prefix_leases(
        &mut self,
        prefix_leases: Vec<PagedBlockLease>,
        prefix_tokens: u32,
    ) -> ServeResult<()> {
        if !self.leases.is_empty() {
            return Err(ServeError::InvalidPageRange(
                "cannot attach prefix leases to non-empty KvBlockTable",
            ));
        }
        let mut rem = prefix_tokens;
        for lease in prefix_leases {
            let fill = rem.min(self.page_size_tokens) as u16;
            rem = rem.saturating_sub(fill as u32);
            self.entries.push(KvPageEntry {
                block_id: lease.block_id(),
                alloc_gen: lease.alloc_gen(),
                filled_tokens: fill,
                flags: KvPageEntry::FLAG_SHARED_PREFIX,
                swap_slot_id: KvPageEntry::SWAP_NONE,
            });
            self.leases.push(lease);
            self.shared_prefix_pages += 1;
        }
        self.logical_token_len = prefix_tokens;
        Ok(())
    }

    pub fn append_private_leases(&mut self, new_leases: Vec<PagedBlockLease>) {
        for lease in new_leases {
            self.entries.push(KvPageEntry {
                block_id: lease.block_id(),
                alloc_gen: lease.alloc_gen(),
                filled_tokens: 0,
                flags: 0,
                swap_slot_id: KvPageEntry::SWAP_NONE,
            });
            self.leases.push(lease);
        }
    }

    pub fn set_logical_token_len(&mut self, len: u32) {
        self.logical_token_len = len;
        let mut rem = len;
        for e in &mut self.entries {
            let fill = rem.min(self.page_size_tokens) as u16;
            e.filled_tokens = fill;
            rem = rem.saturating_sub(fill as u32);
        }
    }

    /// O(1)/page zero-copy CoW fork for beam search / parallel sampling.
    pub fn cow_fork(&self, child_req: RequestId, child_seq: SeqId) -> ServeResult<Self> {
        let mut entries = self.entries.clone();
        for e in &mut entries {
            e.flags |= KvPageEntry::FLAG_SHARED_PREFIX;
        }
        let leases: Vec<PagedBlockLease> = self.leases.iter().map(|l| l.clone_ref()).collect();
        Ok(Self {
            req_id: child_req,
            seq_id: child_seq,
            page_size_tokens: self.page_size_tokens,
            logical_token_len: self.logical_token_len,
            shared_prefix_pages: entries.len() as u32,
            entries,
            leases,
            active_dma_pins: Arc::new(AtomicU32::new(0)),
        })
    }

    /// Speculative decode / truncation rewind: immediately frees unpinned tail pages
    /// and marks DMA-pinned tail pages as `DEFERRED_RECLAIM` (reclaimed automatically on `PageLeaseGuard::drop`).
    pub fn truncate_to_tokens(&mut self, new_token_len: u32) -> ServeResult<KvRewindReceipt> {
        let prev = self.logical_token_len;
        if new_token_len > prev {
            return Err(ServeError::InvalidPageRange(
                "truncate_to_tokens new_token_len > logical_token_len",
            ));
        }
        let keep_pages = if new_token_len == 0 {
            0usize
        } else {
            new_token_len.div_ceil(self.page_size_tokens) as usize
        };
        let mut reclaimed_imm = 0u32;
        let mut deferred_pinned = 0u32;
        let mut reclaimed_bytes = 0u64;

        while self.leases.len() > keep_pages {
            let Some(lease) = self.leases.pop() else {
                break;
            };
            let _entry = self.entries.pop();
            let b_bytes = lease.byte_len();
            if lease.pool.mark_deferred_reclaim_if_pinned(lease.block_id()) {
                deferred_pinned += 1;
            } else {
                reclaimed_imm += 1;
                reclaimed_bytes += b_bytes;
            }
            drop(lease);
        }
        self.set_logical_token_len(new_token_len);
        Ok(KvRewindReceipt {
            seq_id_raw: self.seq_id.raw(),
            reclaimed_bytes,
            previous_token_len: prev,
            committed_token_len: new_token_len,
            reclaimed_immediately_pages: reclaimed_imm,
            deferred_pinned_pages: deferred_pinned,
        })
    }

    pub fn acquire_lease_guard(
        &self,
        kind: PageLeaseKind,
        page_range: Range<usize>,
        peer_id: Option<u32>,
    ) -> ServeResult<PageLeaseGuard> {
        if page_range.start >= page_range.end || page_range.end > self.leases.len() {
            return Err(ServeError::InvalidPageRange(
                "PageLeaseGuard page_range out of bounds",
            ));
        }
        PageLeaseGuard::acquire(
            self.req_id,
            self.seq_id,
            kind,
            peer_id,
            &self.leases[page_range],
            Arc::clone(&self.active_dma_pins),
        )
    }

    pub const fn req_id(&self) -> RequestId {
        self.req_id
    }

    pub const fn seq_id(&self) -> SeqId {
        self.seq_id
    }

    pub const fn logical_token_len(&self) -> u32 {
        self.logical_token_len
    }

    pub fn num_pages(&self) -> usize {
        self.leases.len()
    }

    pub fn active_dma_pin_count(&self) -> u32 {
        self.active_dma_pins.load(Ordering::Acquire)
    }

    pub fn entries(&self) -> &[KvPageEntry] {
        &self.entries
    }

    pub fn leases(&self) -> &[PagedBlockLease] {
        &self.leases
    }

    pub fn page_ids(&self) -> Vec<PagedBlockId> {
        self.entries.iter().map(|e| e.block_id).collect()
    }
}

/// Multi-sequence Paged KV Cache Manager (OOM Recovery Ladder priority = 48).
pub struct KvCacheManager {
    device: DeviceHandle,
    quant_desc: KvBlockQuantDesc,
    pool: Arc<PagedKvPool>,
    tables: RwLock<HashMap<SeqId, KvBlockTable>>,
    reserve_pool: RwLock<Vec<PagedBlockLease>>,
    fork_epoch: ForkEpochStamp,
}

impl KvCacheManager {
    pub const OOM_PRIORITY: u8 = 48;

    pub fn new(
        device: DeviceHandle,
        quant_desc: KvBlockQuantDesc,
        pool: Arc<PagedKvPool>,
    ) -> ServeResult<Arc<Self>> {
        quant_desc.validate()?;
        Ok(Arc::new(Self {
            device,
            quant_desc,
            pool,
            tables: RwLock::new(HashMap::new()),
            reserve_pool: RwLock::new(Vec::new()),
            fork_epoch: ForkEpochStamp::current(),
        }))
    }

    pub fn prewarm_reserve_pages(&self, count: u32) -> ServeResult<u32> {
        let mut gained = 0u32;
        let mut buf = Vec::with_capacity(count as usize);
        for _ in 0..count {
            match self.pool.alloc_block() {
                Ok(l) => {
                    buf.push(l);
                    gained += 1;
                }
                Err(_) => break,
            }
        }
        self.reserve_pool.write().unwrap_or_else(|e| e.into_inner()).extend(buf);
        Ok(gained)
    }

    /// OOM ladder hook (`priority = 48`): trims ONLY unpinned reserve pages strictly out-of-lock.
    pub fn try_reclaim_oom_bytes(&self, target_bytes: u64) -> u64 {
        let block_bytes = self.quant_desc.block_bytes.max(1);
        let need_pages = target_bytes.div_ceil(block_bytes) as usize;
        let detached: Vec<PagedBlockLease> = {
            let mut r = self.reserve_pool.write().unwrap_or_else(|e| e.into_inner());
            let take = need_pages.min(r.len());
            let split_at = r.len() - take;
            r.split_off(split_at)
        };
        let bytes = (detached.len() as u64) * block_bytes;
        drop(detached); // Dropped strictly out-of-lock!
        bytes
    }

    pub fn allocate_sequence(
        &self,
        req_id: RequestId,
        seq_id: SeqId,
        initial_pages: u32,
    ) -> ServeResult<()> {
        self.fork_epoch
            .verify_current()
            .map_err(|(expected_epoch, actual_epoch)| ServeError::ForkedChildInvalid {
                expected_epoch,
                actual_epoch,
            })?;
        let mut leases = Vec::with_capacity(initial_pages as usize);
        for _ in 0..initial_pages {
            leases.push(self.alloc_one_page()?);
        }
        let mut tbl = KvBlockTable::new(req_id, seq_id, self.quant_desc.page_size_tokens);
        tbl.append_private_leases(leases);
        self.tables.write().unwrap_or_else(|e| e.into_inner()).insert(seq_id, tbl);
        Ok(())
    }

    fn alloc_one_page(&self) -> ServeResult<PagedBlockLease> {
        if let Some(l) = self.reserve_pool.write().unwrap_or_else(|e| e.into_inner()).pop() {
            return Ok(l);
        }
        self.pool.alloc_block()
    }

    pub fn attach_prefix_blocks(
        &self,
        req_id: RequestId,
        seq_id: SeqId,
        prefix_leases: Vec<PagedBlockLease>,
        prefix_tokens: u32,
    ) -> ServeResult<()> {
        let mut tbl = KvBlockTable::new(req_id, seq_id, self.quant_desc.page_size_tokens);
        tbl.attach_prefix_leases(prefix_leases, prefix_tokens)?;
        self.tables.write().unwrap_or_else(|e| e.into_inner()).insert(seq_id, tbl);
        Ok(())
    }

    pub fn reserve_step_pages(&self, seq_id: SeqId, add_pages: u32) -> ServeResult<u32> {
        let mut new_leases = Vec::with_capacity(add_pages as usize);
        for _ in 0..add_pages {
            new_leases.push(self.alloc_one_page()?);
        }
        let mut tables = self.tables.write().unwrap_or_else(|e| e.into_inner());
        let tbl = tables
            .get_mut(&seq_id)
            .ok_or(ServeError::UnknownSequence(seq_id))?;
        tbl.append_private_leases(new_leases);
        Ok(tbl.num_pages() as u32)
    }

    pub fn set_sequence_token_len(&self, seq_id: SeqId, token_len: u32) -> ServeResult<()> {
        let mut tables = self.tables.write().unwrap_or_else(|e| e.into_inner());
        let tbl = tables
            .get_mut(&seq_id)
            .ok_or(ServeError::UnknownSequence(seq_id))?;
        tbl.set_logical_token_len(token_len);
        Ok(())
    }

    pub fn write_page_tensors(
        &self,
        seq_id: SeqId,
        logical_page_idx: usize,
        k_page: DenseTensor,
        v_page: DenseTensor,
    ) -> ServeResult<PagedBlockId> {
        let block_id = {
            let tables = self.tables.read().unwrap_or_else(|e| e.into_inner());
            let tbl = tables
                .get(&seq_id)
                .ok_or(ServeError::UnknownSequence(seq_id))?;
            tbl.entries()
                .get(logical_page_idx)
                .ok_or(ServeError::InvalidPageRange("logical_page_idx out of bounds"))?
                .block_id
        };
        self.pool.write_page_kv(block_id, k_page, v_page)?;
        Ok(block_id)
    }

    pub fn read_page_tensors(
        &self,
        seq_id: SeqId,
        logical_page_idx: usize,
    ) -> ServeResult<Option<(DenseTensor, DenseTensor)>> {
        let block_id = {
            let tables = self.tables.read().unwrap_or_else(|e| e.into_inner());
            let tbl = tables
                .get(&seq_id)
                .ok_or(ServeError::UnknownSequence(seq_id))?;
            tbl.entries()
                .get(logical_page_idx)
                .ok_or(ServeError::InvalidPageRange("logical_page_idx out of bounds"))?
                .block_id
        };
        self.pool.read_page_kv(block_id)
    }

    pub fn acquire_page_lease(
        &self,
        seq_id: SeqId,
        kind: PageLeaseKind,
        page_range: Range<usize>,
        peer_id: Option<u32>,
    ) -> ServeResult<PageLeaseGuard> {
        let tables = self.tables.read().unwrap_or_else(|e| e.into_inner());
        let tbl = tables
            .get(&seq_id)
            .ok_or(ServeError::UnknownSequence(seq_id))?;
        tbl.acquire_lease_guard(kind, page_range, peer_id)
    }

    pub fn rewind_sequence_pages(
        &self,
        seq_id: SeqId,
        new_token_len: u32,
    ) -> ServeResult<KvRewindReceipt> {
        let mut tables = self.tables.write().unwrap_or_else(|e| e.into_inner());
        let tbl = tables
            .get_mut(&seq_id)
            .ok_or(ServeError::UnknownSequence(seq_id))?;
        tbl.truncate_to_tokens(new_token_len)
    }

    pub fn swap_out_sequence(
        &self,
        ctx: &ComputeContext,
        seq_id: SeqId,
    ) -> ServeResult<usize> {
        let mut tables = self.tables.write().unwrap_or_else(|e| e.into_inner());
        let tbl = tables
            .get_mut(&seq_id)
            .ok_or(ServeError::UnknownSequence(seq_id))?;
        let active_pins = tbl.active_dma_pin_count();
        if active_pins > 0 {
            return Err(ServeError::PagePinnedByDma {
                seq_id,
                active_pins,
            });
        }
        let mut swapped = 0usize;
        for entry in &mut tbl.entries {
            let slot_id = self.pool.swap_out_page(ctx, seq_id, entry.block_id)?;
            entry.swap_slot_id = slot_id;
            entry.flags |= KvPageEntry::FLAG_SWAPPED_HOST;
            swapped += 1;
        }
        Ok(swapped)
    }

    pub fn swap_in_sequence(
        &self,
        ctx: &ComputeContext,
        seq_id: SeqId,
        page_shape: &[i64],
    ) -> ServeResult<usize> {
        let mut tables = self.tables.write().unwrap_or_else(|e| e.into_inner());
        let tbl = tables
            .get_mut(&seq_id)
            .ok_or(ServeError::UnknownSequence(seq_id))?;
        let mut restored = 0usize;
        for entry in &mut tbl.entries {
            if (entry.flags & KvPageEntry::FLAG_SWAPPED_HOST) != 0 {
                self.pool
                    .swap_in_page(ctx, entry.block_id, entry.swap_slot_id, page_shape)?;
                entry.swap_slot_id = KvPageEntry::SWAP_NONE;
                entry.flags &= !KvPageEntry::FLAG_SWAPPED_HOST;
                restored += 1;
            }
        }
        Ok(restored)
    }

    pub fn clone_sequence_leases(&self, seq_id: SeqId) -> ServeResult<Vec<PagedBlockLease>> {
        let tables = self.tables.read().unwrap_or_else(|e| e.into_inner());
        let tbl = tables
            .get(&seq_id)
            .ok_or(ServeError::UnknownSequence(seq_id))?;
        Ok(tbl.leases().iter().map(|l| l.clone_ref()).collect())
    }

    pub fn sequence_page_ids(&self, seq_id: SeqId) -> ServeResult<Vec<PagedBlockId>> {
        let tables = self.tables.read().unwrap_or_else(|e| e.into_inner());
        let tbl = tables
            .get(&seq_id)
            .ok_or(ServeError::UnknownSequence(seq_id))?;
        Ok(tbl.page_ids())
    }

    pub fn sequence_token_len(&self, seq_id: SeqId) -> ServeResult<u32> {
        let tables = self.tables.read().unwrap_or_else(|e| e.into_inner());
        let tbl = tables
            .get(&seq_id)
            .ok_or(ServeError::UnknownSequence(seq_id))?;
        Ok(tbl.logical_token_len())
    }

    pub fn free_sequence(&self, seq_id: SeqId) -> ServeResult<usize> {
        let removed = self.tables.write().unwrap_or_else(|e| e.into_inner()).remove(&seq_id);
        match removed {
            Some(tbl) => {
                let n = tbl.num_pages();
                drop(tbl); // Dropped strictly out-of-lock!
                Ok(n)
            }
            None => Err(ServeError::UnknownSequence(seq_id)),
        }
    }

    pub const fn device(&self) -> DeviceHandle {
        self.device
    }

    pub const fn quant_desc(&self) -> &KvBlockQuantDesc {
        &self.quant_desc
    }

    pub fn pool(&self) -> &Arc<PagedKvPool> {
        &self.pool
    }

    pub fn free_pages(&self) -> u32 {
        self.pool.free_blocks() + self.reserve_pool.read().unwrap_or_else(|e| e.into_inner()).len() as u32
    }

    pub fn used_pages(&self) -> u32 {
        self.pool
            .total_blocks()
            .saturating_sub(self.free_pages())
    }

    pub fn pinned_pages(&self) -> u32 {
        self.pool.pinned_blocks()
    }
}

#[cfg(test)]
mod turboquant_kv_tests {
    use super::*;

    #[test]
    fn turboquant_kv_block_desc_compression_and_fingerprint_isolation() {
        assert_eq!(core::mem::size_of::<KvBlockQuantDesc>(), 48);
        let dense_f32 = KvBlockQuantDesc::dense_f32(16, 8, 128, 32).unwrap();
        let tq3 = KvBlockQuantDesc::turboquant_3bit(16, 8, 128, 32).unwrap();
        let tq4 = KvBlockQuantDesc::turboquant_4bit(16, 8, 128, 32).unwrap();

        assert!(tq3.is_turboquant());
        assert!(tq4.is_turboquant());
        assert!(!dense_f32.is_turboquant());

        // Dense F32: 16 * 8 * 128 * 4 * 2 = 131,072 bytes (FP16 would be 65,536 bytes).
        // TQ3: per head K=(48+8)=56B, V=(48+4)=52B -> 16 * 8 * 108 = 13,824 bytes (~4.74x vs FP16, ~9.48x vs F32).
        // TQ4: per head K=(64+8)=72B, V=(64+4)=68B -> 16 * 8 * 140 = 17,920 bytes (~3.66x vs FP16, ~7.31x vs F32).
        assert_eq!(tq3.block_bytes, 13_824);
        assert_eq!(tq4.block_bytes, 17_920);
        assert!(dense_f32.block_bytes / tq3.block_bytes >= 9);
        assert!(dense_f32.block_bytes / tq4.block_bytes >= 7);

        // Distinct quant_fingerprint prevents cross-precision PrefixRadixCache poisoning.
        assert_ne!(dense_f32.quant_fingerprint(), tq3.quant_fingerprint());
        assert_ne!(dense_f32.quant_fingerprint(), tq4.quant_fingerprint());
        assert_ne!(tq3.quant_fingerprint(), tq4.quant_fingerprint());

        // Non-power-of-two head_dim must be rejected cleanly.
        assert!(KvBlockQuantDesc::turboquant_3bit(16, 8, 96, 32).is_err());
    }
}
