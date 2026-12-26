use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, RwLock};
use synop_compute::{ComputeContext, DenseTensor};
use synop_hal::{DeviceHandle, HalEventToken};
use crate::core::sched::{RequestId, SeqId, ServeError, ServeResult};
use super::{KvBlockQuantDesc, PageLeaseKind, PagedBlockId};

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

/// Host swap staging payload for one preempted KV page: `(k_values, v_values)`.
type HostSwapPage = (Vec<f32>, Vec<f32>);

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
    host_swap: Mutex<HashMap<u32, HostSwapPage>>,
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
    pub(super) pool: Arc<PagedKvPool>,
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
