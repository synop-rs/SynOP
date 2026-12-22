use synop_compute::ComputeResult;
use synop_dist::{
    DTypeCompatibilityResolver, DTypeFallbackPolicy, DTypeResolutionReport, RuntimeSystemProfile,
};
use synop_dtype::{ScalarDType, StorageFormat};
use synop_hal::HalEventToken;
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

impl KvBlockQuantDesc {
    /// Checks whether this KV cache quantization descriptor is hardware/toolkit compatible
    /// with `profile` via `synop_dist::DTypeCompatibilityResolver`.
    pub fn resolve_dtype_for_profile(
        &self,
        profile: &RuntimeSystemProfile,
        policy: DTypeFallbackPolicy,
    ) -> ComputeResult<DTypeResolutionReport> {
        let requested = match self.quant_kind {
            KvQuantKind::Fp8E4M3Fn | KvQuantKind::Fp8E4M3Fnuz => ScalarDType::F8E4M3,
            KvQuantKind::Fp8E5M2 => ScalarDType::F8E5M2,
            _ => self.scale_dtype,
        };
        DTypeCompatibilityResolver::resolve_rank(profile, requested, policy)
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
