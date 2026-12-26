use std::sync::Arc;

use napi::bindgen_prelude::*;
use napi_derive::napi;

use synop_hal::DeviceHandle;
use synop_serve::{
    dyadic_eviction_order, KvBlockQuantDesc, KvCacheManager, PagedKvPool, PrefixRadixCache,
    RecurrentKvCacheMode, RequestId, SeqId,
};

use crate::{NativeTensor, cpu_ctx};

use super::sampling::{parse_mm_hash, serve_err};

// ============================================================================
// Paged KV Pool, KvCacheManager & 4-Tuple PrefixRadixCache
// ============================================================================

#[napi]
pub struct NativeKvBlockQuantDesc {
    inner: KvBlockQuantDesc,
}

#[napi]
impl NativeKvBlockQuantDesc {
    #[napi(factory)]
    pub fn dense_f32(
        page_size_tokens: u32,
        num_kv_heads: u32,
        head_dim: u32,
        num_layers: u32,
    ) -> Result<Self> {
        let inner =
            KvBlockQuantDesc::dense_f32(page_size_tokens, num_kv_heads, head_dim, num_layers)
                .map_err(serve_err)?;
        Ok(Self { inner })
    }
    #[napi(getter)]
    pub fn block_bytes(&self) -> BigInt {
        BigInt::from(self.inner.block_bytes)
    }
    #[napi(getter)]
    pub fn page_size_tokens(&self) -> u32 {
        self.inner.page_size_tokens
    }
    #[napi(getter)]
    pub fn quant_fingerprint(&self) -> u32 {
        self.inner.quant_fingerprint()
    }
}

#[napi]
pub struct NativePagedKvPool {
    pub(super) inner: Arc<PagedKvPool>,
}

#[napi]
impl NativePagedKvPool {
    #[napi(constructor)]
    pub fn new(quant_desc: &NativeKvBlockQuantDesc, total_blocks: u32) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let dev: DeviceHandle = ctx.device().handle();
        let inner = PagedKvPool::new(dev, quant_desc.inner, total_blocks).map_err(serve_err)?;
        Ok(Self { inner })
    }
    #[napi(getter)]
    pub fn total_blocks(&self) -> u32 {
        self.inner.total_blocks()
    }
    #[napi(getter)]
    pub fn free_blocks(&self) -> u32 {
        self.inner.free_blocks()
    }
    #[napi(getter)]
    pub fn pinned_blocks(&self) -> u32 {
        self.inner.pinned_blocks()
    }
}

#[napi(object)]
pub struct PrefixMatchInfo {
    pub matched_pages: u32,
    pub matched_tokens: u32,
    pub remaining_token_offset: u32,
    pub recompute_saved_tokens: BigInt,
}

#[napi(object)]
pub struct PrefixCacheMetricsInfo {
    pub lookup_total: BigInt,
    pub hit_tokens_total: BigInt,
    pub miss_tokens_total: BigInt,
    pub token_hit_ratio: f64,
    pub cached_pages_current: BigInt,
    pub evicted_pages_total: BigInt,
}

#[napi]
pub struct NativePrefixRadixCache {
    pool: Arc<PagedKvPool>,
    pub(super) inner: Arc<PrefixRadixCache>,
    page_size_tokens: u32,
}

#[napi]
impl NativePrefixRadixCache {
    #[napi(constructor)]
    pub fn new(
        pool: &NativePagedKvPool,
        quant_desc: &NativeKvBlockQuantDesc,
        max_cached_pages: u32,
    ) -> Result<Self> {
        let inner = PrefixRadixCache::new(
            pool.inner.device(),
            Arc::clone(&pool.inner),
            &quant_desc.inner,
            max_cached_pages,
        )
        .map_err(serve_err)?;
        Ok(Self {
            pool: Arc::clone(&pool.inner),
            inner,
            page_size_tokens: quant_desc.inner.page_size_tokens,
        })
    }

    #[napi]
    pub fn insert_prompt_pages(
        &self,
        prompt_tokens: Vec<u32>,
        adapter_slot_id: Option<BigInt>,
        mm_hash: Option<Buffer>,
    ) -> Result<BigInt> {
        let mh = parse_mm_hash(mm_hash)?;
        let full_pages = prompt_tokens.len() / (self.page_size_tokens as usize);
        let mut leases = Vec::with_capacity(full_pages);
        for _ in 0..full_pages {
            leases.push(self.pool.alloc_block().map_err(serve_err)?);
        }
        let n = self
            .inner
            .insert_committed_prefix(
                &prompt_tokens,
                adapter_slot_id.map_or(0u64, |b| b.get_u64().1),
                mh,
                &leases,
            )
            .map_err(serve_err)?;
        Ok(BigInt::from(n))
    }

    #[napi]
    pub fn match_prefix(
        &self,
        prompt_tokens: Vec<u32>,
        adapter_slot_id: Option<BigInt>,
        mm_hash: Option<Buffer>,
    ) -> Result<PrefixMatchInfo> {
        let mh = parse_mm_hash(mm_hash)?;
        let res = self
            .inner
            .match_prefix_and_fork(
                &prompt_tokens,
                adapter_slot_id.map_or(0u64, |b| b.get_u64().1),
                mh,
                false,
            )
            .map_err(serve_err)?;
        Ok(PrefixMatchInfo {
            matched_pages: res.matched_pages as u32,
            matched_tokens: res.matched_tokens as u32,
            remaining_token_offset: res.remaining_token_offset as u32,
            recompute_saved_tokens: BigInt::from(res.recompute_saved_tokens as u64),
        })
    }

    #[napi]
    pub fn metrics(&self) -> PrefixCacheMetricsInfo {
        let m = self.inner.metrics_snapshot();
        PrefixCacheMetricsInfo {
            lookup_total: BigInt::from(m.lookup_total),
            hit_tokens_total: BigInt::from(m.hit_tokens_total),
            miss_tokens_total: BigInt::from(m.miss_tokens_total),
            token_hit_ratio: m.token_hit_ratio(),
            cached_pages_current: BigInt::from(m.cached_pages_current as u64),
            evicted_pages_total: BigInt::from(m.evicted_pages_total),
        }
    }
}

#[napi(object)]
pub struct KvRewindInfo {
    pub previous_token_len: u32,
    pub committed_token_len: u32,
    pub reclaimed_immediately_pages: u32,
    pub deferred_pinned_pages: u32,
    pub reclaimed_bytes: BigInt,
}

#[napi]
pub struct NativeKvCacheManager {
    pub(super) inner: Arc<KvCacheManager>,
}

#[napi]
impl NativeKvCacheManager {
    #[napi(constructor)]
    pub fn new(pool: &NativePagedKvPool, quant_desc: &NativeKvBlockQuantDesc) -> Result<Self> {
        let inner = KvCacheManager::new(
            pool.inner.device(),
            quant_desc.inner,
            Arc::clone(&pool.inner),
        )
        .map_err(serve_err)?;
        Ok(Self { inner })
    }
    #[napi(getter)]
    pub fn free_pages(&self) -> u32 {
        self.inner.free_pages()
    }
    #[napi(getter)]
    pub fn used_pages(&self) -> u32 {
        self.inner.used_pages()
    }
    #[napi(getter)]
    pub fn pinned_pages(&self) -> u32 {
        self.inner.pinned_pages()
    }
    #[napi]
    pub fn allocate_sequence(
        &self,
        req_id: BigInt,
        seq_id: BigInt,
        initial_pages: u32,
    ) -> Result<()> {
        let rid = RequestId::new(req_id.get_u64().1)
            .ok_or_else(|| Error::new(Status::InvalidArg, "reqId must be > 0"))?;
        let sid = SeqId::new(seq_id.get_u64().1)
            .ok_or_else(|| Error::new(Status::InvalidArg, "seqId must be > 0"))?;
        self.inner
            .allocate_sequence(rid, sid, initial_pages)
            .map_err(serve_err)
    }
    #[napi]
    pub fn set_sequence_token_len(&self, seq_id: BigInt, token_len: u32) -> Result<()> {
        let sid = SeqId::new(seq_id.get_u64().1)
            .ok_or_else(|| Error::new(Status::InvalidArg, "seqId must be > 0"))?;
        self.inner
            .set_sequence_token_len(sid, token_len)
            .map_err(serve_err)
    }
    #[napi]
    pub fn write_page_tensors(
        &self,
        seq_id: BigInt,
        logical_page_idx: u32,
        k_page: &NativeTensor,
        v_page: &NativeTensor,
    ) -> Result<u32> {
        let sid = SeqId::new(seq_id.get_u64().1)
            .ok_or_else(|| Error::new(Status::InvalidArg, "seqId must be > 0"))?;
        let bid = self
            .inner
            .write_page_tensors(
                sid,
                logical_page_idx as usize,
                k_page.tensor_ref()?.clone(),
                v_page.tensor_ref()?.clone(),
            )
            .map_err(serve_err)?;
        Ok(bid.0)
    }
    #[napi]
    pub fn read_page_tensors(
        &self,
        seq_id: BigInt,
        logical_page_idx: u32,
    ) -> Result<Option<Vec<NativeTensor>>> {
        let sid = SeqId::new(seq_id.get_u64().1)
            .ok_or_else(|| Error::new(Status::InvalidArg, "seqId must be > 0"))?;
        let pair = self
            .inner
            .read_page_tensors(sid, logical_page_idx as usize)
            .map_err(serve_err)?;
        Ok(pair.map(|(k, v)| vec![NativeTensor::from_inner(k), NativeTensor::from_inner(v)]))
    }
    #[napi]
    pub fn rewind_sequence_pages(
        &self,
        seq_id: BigInt,
        new_token_len: u32,
    ) -> Result<KvRewindInfo> {
        let sid = SeqId::new(seq_id.get_u64().1)
            .ok_or_else(|| Error::new(Status::InvalidArg, "seqId must be > 0"))?;
        let rec = self
            .inner
            .rewind_sequence_pages(sid, new_token_len)
            .map_err(serve_err)?;
        Ok(KvRewindInfo {
            previous_token_len: rec.previous_token_len,
            committed_token_len: rec.committed_token_len,
            reclaimed_immediately_pages: rec.reclaimed_immediately_pages,
            deferred_pinned_pages: rec.deferred_pinned_pages,
            reclaimed_bytes: BigInt::from(rec.reclaimed_bytes),
        })
    }
    #[napi]
    pub fn free_sequence(&self, seq_id: BigInt) -> Result<u32> {
        let sid = SeqId::new(seq_id.get_u64().1)
            .ok_or_else(|| Error::new(Status::InvalidArg, "seqId must be > 0"))?;
        Ok(self.inner.free_sequence(sid).map_err(serve_err)? as u32)
    }
}

/// Computes the effective KV-cache loop slot count for `RecurrentKvCacheMode`
/// (`'per_loop'` -> `max(maxLoops, 1)`, `'last_loop'` -> `1`).
#[napi(js_name = "serveRecurrentKvEffectiveSlots")]
pub fn serve_recurrent_kv_effective_slots(mode: String, max_loops: u32) -> Result<u32> {
    let parsed = RecurrentKvCacheMode::from_str_name(&mode).map_err(serve_err)?;
    Ok(parsed.effective_loop_slots(max_loops as usize) as u32)
}

/// Computes the exact binary-partition midpoint dyadic eviction order over `[0, numGroups)`
/// for SubCubic-LLM weight input-sum (`I^W`) vs. KV-cache co-management.
#[napi(js_name = "serveSubcubicDyadicEvictionOrder")]
pub fn serve_subcubic_dyadic_eviction_order(num_groups: i64) -> Result<Vec<u32>> {
    if num_groups < 0 {
        return Err(Error::new(
            Status::InvalidArg,
            format!("subcubicDyadicEvictionOrder requires numGroups >= 0, got {num_groups}"),
        ));
    }
    let n = usize::try_from(num_groups).map_err(|_| {
        Error::new(
            Status::InvalidArg,
            format!("subcubicDyadicEvictionOrder numGroups exceeds usize range: {num_groups}"),
        )
    })?;
    if n > u32::MAX as usize {
        return Err(Error::new(
            Status::InvalidArg,
            format!("subcubicDyadicEvictionOrder numGroups exceeds u32::MAX: {n}"),
        ));
    }
    Ok(dyadic_eviction_order(n)
        .into_iter()
        .map(|idx| idx as u32)
        .collect())
}
