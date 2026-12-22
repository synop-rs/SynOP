use core::ops::Range;
use core::sync::atomic::{AtomicU32, Ordering};
use std::collections::HashMap;
use std::sync::{Arc, RwLock};
use synop_compute::{ComputeContext, DenseTensor};
use synop_hal::{DeviceHandle, ForkEpochStamp};
use crate::core::sched::{RequestId, SeqId, ServeError, ServeResult};
use super::{
    KvBlockQuantDesc, KvPageEntry, KvRewindReceipt, PageLeaseKind, PagedBlockId, PageLeaseGuard,
    PagedBlockLease, PagedKvPool,
};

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
