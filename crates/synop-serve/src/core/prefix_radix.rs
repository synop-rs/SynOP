//! Class 163 — `crates/synop-serve/src/core/prefix_radix.rs`:
//! Collision-proof 4-tuple `RadixEdgeKey` (tokens + `adapter_slot_id` + L4 32B `ModalityHash`
//! + `quant_fingerprint`), `PrefixRadixCache` (OOM ladder priority = 8 FIRST, DMA-pin-safe LRU,
//! O(1)/page CoW lease fork), RAII `RadixEvictionGuard`, and 64B Pure C99 POD `PrefixCacheMetrics`.

use core::hash::{Hash, Hasher};
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, RwLock};

use synop_hal::{DeviceHandle, ForkEpochStamp};
use synop_model::ModalityHash;

use crate::core::kv::{KvBlockQuantDesc, PagedBlockId, PagedBlockLease, PagedKvPool};
use crate::core::sched::{monotonic_now_ns, ServeError, ServeResult};

// ============================================================================
// Gate 0 §2.2 #4: Collision-Proof 4-Tuple `RadixEdgeKey`
// ============================================================================

/// Exact 4-tuple isolation key eliminating cross-LoRA, cross-multimodal, and cross-precision KV poisoning.
#[derive(Debug, Clone)]
pub struct RadixEdgeKey {
    pub page_tokens: Box<[u32]>,
    pub adapter_slot_id: u64,
    pub mm_hash: ModalityHash,
    pub quant_fingerprint: u32,
    precomputed_hash: u64,
}

impl RadixEdgeKey {
    pub fn new(
        page_tokens: &[u32],
        adapter_slot_id: u64,
        mm_hash: ModalityHash,
        quant_fingerprint: u32,
    ) -> ServeResult<Self> {
        if page_tokens.is_empty() {
            return Err(ServeError::PrefixIsolationMismatch(
                "RadixEdgeKey page_tokens must be non-empty",
            ));
        }
        let mut h: u64 = 0xCBF2_9CE4_8422_2325;
        for &tok in page_tokens {
            h = (h ^ (tok as u64)).wrapping_mul(0x0100_0000_01B3);
        }
        h = (h ^ adapter_slot_id).wrapping_mul(0x0100_0000_01B3);
        for chunk in mm_hash.digest.chunks_exact(8) {
            if let Ok(arr) = chunk.try_into() {
                let w = u64::from_le_bytes(arr);
                h = (h ^ w).wrapping_mul(0x0100_0000_01B3);
            }
        }
        h = (h ^ (quant_fingerprint as u64)).wrapping_mul(0x0100_0000_01B3);
        Ok(Self {
            page_tokens: page_tokens.to_vec().into_boxed_slice(),
            adapter_slot_id,
            mm_hash,
            quant_fingerprint,
            precomputed_hash: h,
        })
    }

    pub fn for_base_text(page_tokens: &[u32], quant: &KvBlockQuantDesc) -> ServeResult<Self> {
        Self::new(page_tokens, 0, ModalityHash::NONE, quant.quant_fingerprint())
    }

    pub const fn precomputed_hash(&self) -> u64 {
        self.precomputed_hash
    }

    pub fn matches_isolation_domain(
        &self,
        adapter_slot_id: u64,
        mm_hash: &ModalityHash,
    ) -> bool {
        self.adapter_slot_id == adapter_slot_id && &self.mm_hash == mm_hash
    }
}

impl PartialEq for RadixEdgeKey {
    fn eq(&self, other: &Self) -> bool {
        self.precomputed_hash == other.precomputed_hash
            && self.adapter_slot_id == other.adapter_slot_id
            && self.quant_fingerprint == other.quant_fingerprint
            && self.mm_hash == other.mm_hash
            && self.page_tokens == other.page_tokens
    }
}

impl Eq for RadixEdgeKey {}

impl Hash for RadixEdgeKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.precomputed_hash.hash(state);
    }
}

// ============================================================================
// Exact 64B Pure C99 POD `PrefixCacheMetrics`
// ============================================================================

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct PrefixCacheMetrics {
    pub lookup_total: u64,
    pub hit_tokens_total: u64,
    pub miss_tokens_total: u64,
    pub evicted_pages_total: u64,
    pub eviction_blocked_by_dma_pin_total: u64,
    pub oom_reclaimed_bytes_total: u64,
    pub cached_pages_current: u32,
    pub pinned_pages_current: u32,
    pub active_nodes_current: u32,
    pub evictable_leaf_count: u32,
}

const _: () = {
    assert!(core::mem::size_of::<PrefixCacheMetrics>() == 64);
    assert!(core::mem::align_of::<PrefixCacheMetrics>() == 8);
};

impl PrefixCacheMetrics {
    pub fn token_hit_ratio(&self) -> f64 {
        let total = self.hit_tokens_total + self.miss_tokens_total;
        if total == 0 {
            0.0
        } else {
            (self.hit_tokens_total as f64) / (total as f64)
        }
    }
}

// ============================================================================
// Arena Node, RAII `RadixEvictionGuard`, `PrefixMatchResult`, `PrefixRadixCache`
// ============================================================================

struct PrefixRadixNode {
    #[allow(dead_code)]
    node_id: u64,
    parent_id: Option<u64>,
    edge_key: Option<RadixEdgeKey>,
    block_lease: Option<PagedBlockLease>,
    children: HashMap<RadixEdgeKey, u64>,
    active_seq_refs: u32,
    eviction_seal_count: u32,
    last_access_ns: u64,
}

impl PrefixRadixNode {
    fn is_root(&self) -> bool {
        self.parent_id.is_none()
    }

    fn is_leaf(&self) -> bool {
        self.children.is_empty()
    }

    fn is_metadata_evictable(&self) -> bool {
        !self.is_root()
            && self.is_leaf()
            && self.active_seq_refs == 0
            && self.eviction_seal_count == 0
    }

    fn block_id(&self) -> Option<PagedBlockId> {
        self.block_lease.as_ref().map(|l| l.block_id())
    }
}

pub struct RadixEvictionGuard {
    cache: Arc<PrefixRadixCache>,
    leaf_node_id: u64,
    pinned_depth: u32,
    released: AtomicBool,
}

impl RadixEvictionGuard {
    pub const fn leaf_node_id(&self) -> u64 {
        self.leaf_node_id
    }

    pub const fn pinned_depth(&self) -> u32 {
        self.pinned_depth
    }

    pub fn release_now(mut self) {
        self.release_inner();
    }

    fn release_inner(&mut self) {
        if !self.released.swap(true, Ordering::AcqRel) {
            self.cache
                .release_eviction_guard_branch(self.leaf_node_id, self.pinned_depth);
        }
    }
}

impl Drop for RadixEvictionGuard {
    fn drop(&mut self) {
        self.release_inner();
    }
}

pub struct PrefixMatchResult {
    pub matched_node_id: u64,
    pub matched_tokens: u32,
    pub matched_pages: u32,
    pub shared_leases: Vec<PagedBlockLease>,
    pub remaining_token_offset: usize,
    pub recompute_saved_tokens: u64,
    pub eviction_guard: Option<RadixEvictionGuard>,
}

struct RadixTreeInner {
    nodes: HashMap<u64, PrefixRadixNode>,
    lru_order: VecDeque<u64>,
    next_node_id: u64,
}

pub struct PrefixRadixCache {
    device: DeviceHandle,
    pool: Arc<PagedKvPool>,
    page_size_tokens: u32,
    quant_fingerprint: u32,
    max_cached_pages: u32,
    tree: RwLock<RadixTreeInner>,
    lookup_total: AtomicU64,
    hit_tokens_total: AtomicU64,
    miss_tokens_total: AtomicU64,
    evicted_pages_total: AtomicU64,
    eviction_blocked_by_dma_pin_total: AtomicU64,
    oom_reclaimed_bytes_total: AtomicU64,
    cached_pages_current: AtomicU32,
    pinned_pages_current: AtomicU32,
    fork_epoch: ForkEpochStamp,
}

impl PrefixRadixCache {
    pub const OOM_PRIORITY: u8 = 8; // FIRST tier in the 8-tier OOM recovery ladder!

    pub fn new(
        device: DeviceHandle,
        pool: Arc<PagedKvPool>,
        quant_desc: &KvBlockQuantDesc,
        max_cached_pages: u32,
    ) -> ServeResult<Arc<Self>> {
        quant_desc.validate()?;
        if max_cached_pages == 0 {
            return Err(ServeError::InvalidConfig {
                reason: "PrefixRadixCache max_cached_pages must be > 0",
            });
        }
        let mut nodes = HashMap::new();
        nodes.insert(
            0,
            PrefixRadixNode {
                node_id: 0,
                parent_id: None,
                edge_key: None,
                block_lease: None,
                children: HashMap::new(),
                active_seq_refs: 0,
                eviction_seal_count: 0,
                last_access_ns: monotonic_now_ns(),
            },
        );
        Ok(Arc::new(Self {
            device,
            pool,
            page_size_tokens: quant_desc.page_size_tokens,
            quant_fingerprint: quant_desc.quant_fingerprint(),
            max_cached_pages,
            tree: RwLock::new(RadixTreeInner {
                nodes,
                lru_order: VecDeque::new(),
                next_node_id: 1,
            }),
            lookup_total: AtomicU64::new(0),
            hit_tokens_total: AtomicU64::new(0),
            miss_tokens_total: AtomicU64::new(0),
            evicted_pages_total: AtomicU64::new(0),
            eviction_blocked_by_dma_pin_total: AtomicU64::new(0),
            oom_reclaimed_bytes_total: AtomicU64::new(0),
            cached_pages_current: AtomicU32::new(0),
            pinned_pages_current: AtomicU32::new(0),
            fork_epoch: ForkEpochStamp::current(),
        }))
    }

    pub const fn device(&self) -> DeviceHandle {
        self.device
    }

    pub const fn max_cached_pages(&self) -> u32 {
        self.max_cached_pages
    }

    /// O(1)/page zero-copy CoW lookup + optional RAII branch eviction guard.
    pub fn match_prefix_and_fork(
        self: &Arc<Self>,
        prompt_tokens: &[u32],
        adapter_slot_id: u64,
        mm_hash: ModalityHash,
        acquire_eviction_guard: bool,
    ) -> ServeResult<PrefixMatchResult> {
        self.fork_epoch
            .verify_current()
            .map_err(|(expected_epoch, actual_epoch)| ServeError::ForkedChildInvalid {
                expected_epoch,
                actual_epoch,
            })?;
        self.lookup_total.fetch_add(1, Ordering::Relaxed);
        let ps = self.page_size_tokens as usize;
        let full_pages = prompt_tokens.len() / ps;

        let mut cur_id = 0u64;
        let mut matched_pages = 0u32;
        let mut shared_leases = Vec::new();
        let now = monotonic_now_ns();

        {
            let mut inner = self.tree.write().unwrap_or_else(|e| e.into_inner());
            for page_idx in 0..full_pages {
                let slice = &prompt_tokens[page_idx * ps..(page_idx + 1) * ps];
                let key =
                    RadixEdgeKey::new(slice, adapter_slot_id, mm_hash, self.quant_fingerprint)?;
                let next_id = inner.nodes.get(&cur_id).and_then(|n| n.children.get(&key).copied());
                let Some(nid) = next_id else {
                    break;
                };
                if let Some(node) = inner.nodes.get_mut(&nid) {
                    node.last_access_ns = now;
                    node.active_seq_refs += 1;
                    if acquire_eviction_guard {
                        node.eviction_seal_count += 1;
                    }
                    if let Some(lease) = &node.block_lease {
                        shared_leases.push(lease.clone_ref());
                    }
                }
                cur_id = nid;
                matched_pages += 1;
            }
        }

        let matched_tokens = matched_pages * self.page_size_tokens;
        let miss_tokens = (prompt_tokens.len() as u64).saturating_sub(matched_tokens as u64);
        self.hit_tokens_total
            .fetch_add(matched_tokens as u64, Ordering::Relaxed);
        self.miss_tokens_total
            .fetch_add(miss_tokens, Ordering::Relaxed);

        let eviction_guard = if acquire_eviction_guard && matched_pages > 0 {
            self.pinned_pages_current
                .fetch_add(matched_pages, Ordering::Relaxed);
            Some(RadixEvictionGuard {
                cache: Arc::clone(self),
                leaf_node_id: cur_id,
                pinned_depth: matched_pages,
                released: AtomicBool::new(false),
            })
        } else {
            None
        };

        Ok(PrefixMatchResult {
            matched_node_id: cur_id,
            matched_tokens,
            matched_pages,
            shared_leases,
            remaining_token_offset: matched_tokens as usize,
            recompute_saved_tokens: matched_tokens as u64,
            eviction_guard,
        })
    }

    /// Inserts committed full-page KV leases into the radix tree under the strict 4-tuple domain key.
    pub fn insert_committed_prefix(
        &self,
        prompt_tokens: &[u32],
        adapter_slot_id: u64,
        mm_hash: ModalityHash,
        leases: &[PagedBlockLease],
    ) -> ServeResult<u64> {
        let ps = self.page_size_tokens as usize;
        let full_pages = (prompt_tokens.len() / ps).min(leases.len());
        if full_pages == 0 {
            return Ok(0);
        }
        let now = monotonic_now_ns();
        let mut cur_id = 0u64;
        let mut newly_cached = 0u32;
        {
            let mut inner = self.tree.write().unwrap_or_else(|e| e.into_inner());
            for page_idx in 0..full_pages {
                let slice = &prompt_tokens[page_idx * ps..(page_idx + 1) * ps];
                let key =
                    RadixEdgeKey::new(slice, adapter_slot_id, mm_hash, self.quant_fingerprint)?;
                let existing = inner
                    .nodes
                    .get(&cur_id)
                    .and_then(|n| n.children.get(&key).copied());
                if let Some(nid) = existing {
                    if let Some(node) = inner.nodes.get_mut(&nid) {
                        node.last_access_ns = now;
                    }
                    cur_id = nid;
                } else {
                    let nid = inner.next_node_id;
                    inner.next_node_id += 1;
                    let cloned_lease = leases[page_idx].clone_ref();
                    self.pool.mark_prefix_cached(cloned_lease.block_id(), true);
                    inner.nodes.insert(
                        nid,
                        PrefixRadixNode {
                            node_id: nid,
                            parent_id: Some(cur_id),
                            edge_key: Some(key.clone()),
                            block_lease: Some(cloned_lease),
                            children: HashMap::new(),
                            active_seq_refs: 0,
                            eviction_seal_count: 0,
                            last_access_ns: now,
                        },
                    );
                    if let Some(cur_node) = inner.nodes.get_mut(&cur_id) {
                        cur_node.children.insert(key, nid);
                    }
                    inner.lru_order.push_back(nid);
                    newly_cached += 1;
                    cur_id = nid;
                }
            }
        }
        let cur_cached = self
            .cached_pages_current
            .fetch_add(newly_cached, Ordering::AcqRel)
            + newly_cached;
        if cur_cached > self.max_cached_pages {
            let excess = cur_cached - self.max_cached_pages;
            let _ = self.evict_lru_pages(excess);
        }
        Ok(cur_id)
    }

    pub fn release_sequence_prefix_refs(&self, mut node_id: u64) {
        let mut inner = self.tree.write().unwrap_or_else(|e| e.into_inner());
        while node_id != 0 {
            let parent = if let Some(n) = inner.nodes.get_mut(&node_id) {
                n.active_seq_refs = n.active_seq_refs.saturating_sub(1);
                n.parent_id
            } else {
                None
            };
            if let Some(n) = inner.nodes.get(&node_id) {
                if n.is_metadata_evictable() {
                    inner.lru_order.push_back(node_id);
                }
            }
            match parent {
                Some(p) => node_id = p,
                None => break,
            }
        }
    }

    fn release_eviction_guard_branch(&self, mut node_id: u64, depth: u32) {
        let mut inner = self.tree.write().unwrap_or_else(|e| e.into_inner());
        let mut rem = depth;
        while node_id != 0 && rem > 0 {
            let parent = if let Some(n) = inner.nodes.get_mut(&node_id) {
                n.eviction_seal_count = n.eviction_seal_count.saturating_sub(1);
                n.parent_id
            } else {
                None
            };
            if let Some(n) = inner.nodes.get(&node_id) {
                if n.is_metadata_evictable() {
                    inner.lru_order.push_back(node_id);
                }
            }
            rem -= 1;
            match parent {
                Some(p) => node_id = p,
                None => break,
            }
        }
        self.pinned_pages_current
            .fetch_sub(depth, Ordering::Relaxed);
    }

    /// DMA-pin-safe LRU eviction: drops detached `PagedBlockLease`s strictly OUT-OF-LOCK!
    pub fn evict_lru_pages(&self, target_pages: u32) -> ServeResult<(u32, u64)> {
        if target_pages == 0 {
            return Ok((0, 0));
        }
        let mut detached_leases = Vec::new();
        let mut blocked_by_dma = 0u64;
        {
            let mut inner = self.tree.write().unwrap_or_else(|e| e.into_inner());
            let mut scanned = 0usize;
            let max_scan = inner.lru_order.len().saturating_mul(2).max(1);
            while (detached_leases.len() as u32) < target_pages && scanned < max_scan {
                let Some(nid) = inner.lru_order.pop_front() else {
                    break;
                };
                scanned += 1;
                let Some(node) = inner.nodes.get(&nid) else {
                    continue;
                };
                if !node.is_metadata_evictable() {
                    continue;
                }
                if let Some(bid) = node.block_id() {
                    if !self.pool.can_evict_prefix_block(bid) {
                        blocked_by_dma += 1;
                        inner.lru_order.push_back(nid);
                        continue;
                    }
                }
                let Some(removed) = inner.nodes.remove(&nid) else {
                    continue;
                };
                if let (Some(pid), Some(key)) = (removed.parent_id, removed.edge_key) {
                    if let Some(parent) = inner.nodes.get_mut(&pid) {
                        parent.children.remove(&key);
                        if parent.is_metadata_evictable() {
                            inner.lru_order.push_back(pid);
                        }
                    }
                }
                if let Some(lease) = removed.block_lease {
                    self.pool.mark_prefix_cached(lease.block_id(), false);
                    detached_leases.push(lease);
                }
            }
        }
        let evicted = detached_leases.len() as u32;
        let bytes = (evicted as u64) * self.pool.quant_desc().block_bytes;
        drop(detached_leases); // Strictly OUT-OF-LOCK drop!

        if evicted > 0 {
            self.evicted_pages_total
                .fetch_add(evicted as u64, Ordering::Relaxed);
            self.cached_pages_current
                .fetch_sub(evicted, Ordering::AcqRel);
        }
        if blocked_by_dma > 0 {
            self.eviction_blocked_by_dma_pin_total
                .fetch_add(blocked_by_dma, Ordering::Relaxed);
        }
        Ok((evicted, bytes))
    }

    /// OOM ladder hook (`priority = 8`, runs FIRST before KV reserve trim).
    pub fn try_reclaim_oom_bytes(&self, target_bytes: u64) -> u64 {
        let block_bytes = self.pool.quant_desc().block_bytes.max(1);
        let need_pages = target_bytes.div_ceil(block_bytes) as u32;
        let (_evicted, bytes) = self.evict_lru_pages(need_pages).unwrap_or((0, 0));
        self.oom_reclaimed_bytes_total
            .fetch_add(bytes, Ordering::Relaxed);
        bytes
    }

    pub fn metrics_snapshot(&self) -> PrefixCacheMetrics {
        let (active_nodes, evictable_leaves) = {
            let inner = self.tree.read().unwrap_or_else(|e| e.into_inner());
            let ev = inner
                .nodes
                .values()
                .filter(|n| n.is_metadata_evictable())
                .count() as u32;
            (inner.nodes.len() as u32, ev)
        };
        PrefixCacheMetrics {
            lookup_total: self.lookup_total.load(Ordering::Relaxed),
            hit_tokens_total: self.hit_tokens_total.load(Ordering::Relaxed),
            miss_tokens_total: self.miss_tokens_total.load(Ordering::Relaxed),
            evicted_pages_total: self.evicted_pages_total.load(Ordering::Relaxed),
            eviction_blocked_by_dma_pin_total: self
                .eviction_blocked_by_dma_pin_total
                .load(Ordering::Relaxed),
            oom_reclaimed_bytes_total: self.oom_reclaimed_bytes_total.load(Ordering::Relaxed),
            cached_pages_current: self.cached_pages_current.load(Ordering::Relaxed),
            pinned_pages_current: self.pinned_pages_current.load(Ordering::Relaxed),
            active_nodes_current: active_nodes,
            evictable_leaf_count: evictable_leaves,
        }
    }
}
