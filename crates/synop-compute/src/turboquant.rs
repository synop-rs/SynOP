//! Layer 1 Production TurboQuant × PagedAttention Primitives (CPU + Fused CUDA NVRTC).
//!
//! Implements Google Research's data-oblivious **TurboQuant** vector quantization framework
//! natively inside physical PagedAttention KV-cache blocks with ZERO per-token inverse rotation
//! during attention decoding:
//!
//! 1. **Orthogonal Random Preconditioning (`R = (1 / sqrt(D)) * H_D * D_sign`)**:
//!    Deterministic SplitMix64 Rademacher sign flips + in-place Fast Walsh-Hadamard Transform
//!    (`O(D log D)`, zero matrix memory overhead, exact `R^T R = I` for any power-of-2 `head_dim`,
//!    such as `Qwen3.5-4B`'s `head_dim = 256`).
//! 2. **Stage 1 — Rotated Lloyd-Max (PolarQuant) Scalar Quantization (`2 / 3 / 4-bit`)**:
//!    Stores per-(page, offset, head) radius `r = ||x||_2`, rotates unit vector `u = R(x / r)`,
//!    and quantizes coordinates against exact precomputed Max-Lloyd Gaussian centroids scaled by
//!    `1 / sqrt(D)` into bit-packed physical page blocks (`[num_blocks, block_size, H_kv, packed]`).
//! 3. **Stage 2 — QJL 1-Bit Unbiased Inner-Product Residual Correction (optional on K)**:
//!    Computes rotated residual `e = u - u_hat`, stores `gamma = ||e||_2` and 1-bit signs
//!    `sign(S * e)` under an independent Rademacher-Hadamard transform `S` (`D / 8` bytes/head).
//! 4. **Zero-Inverse-Rotation Fused Paged Split-K Decode**:
//!    Rotates `q` ONCE (`q_rot = R_k * q`, `q_qjl = S * q`), scores directly against packed K
//!    pages in rotated space (`<q, k> = <R_k q, R_k k>`), accumulates V directly in `R_v`-rotated
//!    space across Split-K FlashDecoding partitions, and applies ONE inverse transform `R_v^T`
//!    to the final reduced output vector.

use synop_dtype::ScalarDType;

use crate::backend::{resolve_dispatch_mode, DomainDispatchMode};
use crate::kernels::{turboquant_cpu as tq_cpu, turboquant_cuda as tq_cuda};
use crate::serving_attn::PagedAttentionParams;
use crate::tensor::{ComputeContext, ComputeError, ComputeResult, DenseTensor};

/// Bit-width for TurboQuant Stage-1 Lloyd-Max scalar quantization.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum TurboQuantBits {
    Bits2 = 2,
    Bits3 = 3,
    Bits4 = 4,
}

impl TurboQuantBits {
    pub fn from_u8(bits: u8) -> ComputeResult<Self> {
        match bits {
            2 => Ok(Self::Bits2),
            3 => Ok(Self::Bits3),
            4 => Ok(Self::Bits4),
            _ => Err(ComputeError::InvalidArgument(
                "TurboQuantBits only supports 2, 3, or 4 bits",
            )),
        }
    }

    #[inline]
    pub const fn bits(self) -> usize {
        self as usize
    }

    /// Dense packed byte count per head vector of length `head_dim` (must be divisible by 8).
    #[inline]
    pub const fn packed_bytes(self, head_dim: usize) -> usize {
        (head_dim * self.bits()) / 8
    }
}

/// Configuration for a TurboQuant paged KV layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TurboQuantConfig {
    pub bits_k: TurboQuantBits,
    pub bits_v: TurboQuantBits,
    /// Enables Stage-2 QJL 1-bit unbiased inner-product residual correction on Key vectors.
    pub enable_qjl_k: bool,
    pub seed_k: u64,
    pub seed_v: u64,
    pub seed_qjl: u64,
}

impl TurboQuantConfig {
    /// Quality-neutral default matching Qwen3.5-4B (~4.5x compression vs BF16):
    /// 3-bit Polar/Lloyd-Max K + 1-bit QJL K + 3-bit Polar/Lloyd-Max V.
    pub fn balanced_3bit_qjl(layer_idx: usize) -> Self {
        Self::for_layer(TurboQuantBits::Bits3, TurboQuantBits::Bits3, true, layer_idx)
    }

    /// Maximum-speed 3-bit Polar/Lloyd-Max without QJL (~5.2x compression vs BF16).
    pub fn fast_3bit(layer_idx: usize) -> Self {
        Self::for_layer(TurboQuantBits::Bits3, TurboQuantBits::Bits3, false, layer_idx)
    }

    /// Ultra-compact 2-bit K+V with 1-bit QJL on K (~6.3x compression vs BF16).
    pub fn ultra_2bit_qjl(layer_idx: usize) -> Self {
        Self::for_layer(TurboQuantBits::Bits2, TurboQuantBits::Bits2, true, layer_idx)
    }

    /// Near-lossless 4-bit K+V with optional QJL (~3.8x compression vs BF16).
    pub fn high_4bit(layer_idx: usize, enable_qjl_k: bool) -> Self {
        Self::for_layer(TurboQuantBits::Bits4, TurboQuantBits::Bits4, enable_qjl_k, layer_idx)
    }

    pub fn for_layer(
        bits_k: TurboQuantBits,
        bits_v: TurboQuantBits,
        enable_qjl_k: bool,
        layer_idx: usize,
    ) -> Self {
        let base = 0x517C_C1B7_2722_0A95u64 ^ ((layer_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        Self {
            bits_k,
            bits_v,
            enable_qjl_k,
            seed_k: base ^ 0xA24B_AED4_963E_E407,
            seed_v: base ^ 0x9FB2_1C65_1E98_DF25,
            seed_qjl: base ^ 0xC6BC_2796_92B5_C323,
        }
    }

    /// Effective bits per scalar value (averaged across K and V, including norms + QJL metadata).
    pub fn effective_bits_per_elem(&self, head_dim: usize) -> f64 {
        let k_bits = (self.bits_k.bits() * head_dim) as f64
            + 32.0
            + if self.enable_qjl_k {
                head_dim as f64 + 32.0
            } else {
                0.0
            };
        let v_bits = (self.bits_v.bits() * head_dim) as f64 + 32.0;
        (k_bits + v_bits) / (2.0 * head_dim as f64)
    }

    /// Compression ratio relative to BF16 (16 bits/elem) KV cache.
    pub fn compression_ratio_vs_bf16(&self, head_dim: usize) -> f64 {
        16.0 / self.effective_bits_per_elem(head_dim)
    }
}

/// Exact Max-Lloyd optimal centroids for standard normal `N(0, 1)` (Max 1960 Table I).
pub const LLOYD_MAX_2BIT: [f32; 4] = [-1.510_417_6, -0.452_78, 0.452_78, 1.510_417_6];
pub const LLOYD_MAX_2BIT_THRESH: [f32; 3] = [-0.981_598_8, 0.0, 0.981_598_8];

pub const LLOYD_MAX_3BIT: [f32; 8] = [
    -2.151_945_7,
    -1.343_909_3,
    -0.756_005_2,
    -0.245_094_2,
    0.245_094_2,
    0.756_005_2,
    1.343_909_3,
    2.151_945_7,
];
pub const LLOYD_MAX_3BIT_THRESH: [f32; 7] = [
    -1.747_927_5,
    -1.049_957_3,
    -0.500_549_7,
    0.0,
    0.500_549_7,
    1.049_957_3,
    1.747_927_5,
];

pub const LLOYD_MAX_4BIT: [f32; 16] = [
    -2.732_578, -2.069_015, -1.618_049, -1.256_235, -0.942_343, -0.656_756, -0.388_049,
    -0.128_397, 0.128_397, 0.388_049, 0.656_756, 0.942_343, 1.256_235, 1.618_049, 2.069_015,
    2.732_578,
];
pub const LLOYD_MAX_4BIT_THRESH: [f32; 15] = [
    -2.400_796_5,
    -1.843_532,
    -1.437_142,
    -1.099_289,
    -0.799_549_5,
    -0.522_402_5,
    -0.258_223,
    0.0,
    0.258_223,
    0.522_402_5,
    0.799_549_5,
    1.099_289,
    1.437_142,
    1.843_532,
    2.400_796_5,
];

/// Validates `head_dim` is a power of 2 in `[16, 512]` (required for in-register WHT butterfly).
#[inline]
pub fn validate_turboquant_head_dim(head_dim: usize) -> ComputeResult<()> {
    if !(16..=512).contains(&head_dim) || !head_dim.is_power_of_two() {
        return Err(ComputeError::InvalidArgument(
            "TurboQuant requires power-of-2 head_dim in [16, 512] (e.g., 64, 128, 256)",
        ));
    }
    Ok(())
}

/// Allocates physical paged TurboQuant KV buffers on `ctx` (CPU or CUDA) for one attention layer.
pub struct TurboQuantPagedKvBuffers {
    pub num_blocks: usize,
    pub block_size: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub config: TurboQuantConfig,
    /// `[num_blocks, block_size, H_kv, packed_k_bytes]` (U8)
    pub k_packed: DenseTensor,
    /// `[num_blocks, block_size, H_kv, packed_v_bytes]` (U8)
    pub v_packed: DenseTensor,
    /// `[num_blocks, block_size, H_kv]` (F32): L2 norms `r_k`
    pub k_norms: DenseTensor,
    /// `[num_blocks, block_size, H_kv]` (F32): L2 norms `r_v`
    pub v_norms: DenseTensor,
    /// Optional `[num_blocks, block_size, H_kv, head_dim / 8]` (U8): packed 1-bit QJL K signs
    pub k_qjl_signs: Option<DenseTensor>,
    /// Optional `[num_blocks, block_size, H_kv]` (F32): unit-sphere residual norm `gamma_k`
    pub k_qjl_gammas: Option<DenseTensor>,
}

impl TurboQuantPagedKvBuffers {
    pub fn allocate(
        ctx: &ComputeContext,
        num_blocks: usize,
        block_size: usize,
        num_kv_heads: usize,
        head_dim: usize,
        config: TurboQuantConfig,
    ) -> ComputeResult<Self> {
        validate_turboquant_head_dim(head_dim)?;
        let pk = config.bits_k.packed_bytes(head_dim);
        let pv = config.bits_v.packed_bytes(head_dim);
        let k_packed = DenseTensor::zeros(
            ctx,
            &[num_blocks as i64, block_size as i64, num_kv_heads as i64, pk as i64],
            ScalarDType::U8,
        )?;
        let v_packed = DenseTensor::zeros(
            ctx,
            &[num_blocks as i64, block_size as i64, num_kv_heads as i64, pv as i64],
            ScalarDType::U8,
        )?;
        let k_norms = DenseTensor::zeros(
            ctx,
            &[num_blocks as i64, block_size as i64, num_kv_heads as i64],
            ScalarDType::F32,
        )?;
        let v_norms = DenseTensor::zeros(
            ctx,
            &[num_blocks as i64, block_size as i64, num_kv_heads as i64],
            ScalarDType::F32,
        )?;
        let (k_qjl_signs, k_qjl_gammas) = if config.enable_qjl_k {
            (
                Some(DenseTensor::zeros(
                    ctx,
                    &[
                        num_blocks as i64,
                        block_size as i64,
                        num_kv_heads as i64,
                        (head_dim / 8) as i64,
                    ],
                    ScalarDType::U8,
                )?),
                Some(DenseTensor::zeros(
                    ctx,
                    &[num_blocks as i64, block_size as i64, num_kv_heads as i64],
                    ScalarDType::F32,
                )?),
            )
        } else {
            (None, None)
        };
        Ok(Self {
            num_blocks,
            block_size,
            num_kv_heads,
            head_dim,
            config,
            k_packed,
            v_packed,
            k_norms,
            v_norms,
            k_qjl_signs,
            k_qjl_gammas,
        })
    }

    /// Total physical storage bytes allocated for this layer's TurboQuant paged KV pool.
    pub fn total_bytes(&self) -> usize {
        let slots = self.num_blocks * self.block_size * self.num_kv_heads;
        let pk = self.config.bits_k.packed_bytes(self.head_dim);
        let pv = self.config.bits_v.packed_bytes(self.head_dim);
        let mut total = slots * (pk + pv + 8);
        if self.config.enable_qjl_k {
            total += slots * (self.head_dim / 8 + 4);
        }
        total
    }
}

/// Scatters new K/V tokens `[num_tokens, H_kv, D]` (F32) into physical TurboQuant KV pages
/// at `slot_mapping[tok] = page_id * block_size + offset` with on-the-fly WHT rotation,
/// Lloyd-Max bit-packing, and optional QJL 1-bit residual sign packing.
#[allow(clippy::too_many_arguments)]
pub fn turboquant_paged_kv_scatter(
    ctx: &ComputeContext,
    k_new: &DenseTensor,
    v_new: &DenseTensor,
    slot_mapping: &DenseTensor,
    k_packed: &mut DenseTensor,
    v_packed: &mut DenseTensor,
    k_norms: &mut DenseTensor,
    v_norms: &mut DenseTensor,
    k_qjl_signs: Option<&mut DenseTensor>,
    k_qjl_gammas: Option<&mut DenseTensor>,
    cfg: &TurboQuantConfig,
) -> ComputeResult<()> {
    ensure_contiguous!(ctx, k_new, v_new, slot_mapping);
    ensure_contiguous_mut!(k_packed, v_packed, k_norms, v_norms);
    ensure_contiguous_opt_mut!(k_qjl_signs, k_qjl_gammas);
    if k_new.rank() != 3 || v_new.rank() != 3 || k_packed.rank() != 4 || v_packed.rank() != 4 {
        return Err(ComputeError::InvalidArgument(
            "turboquant_paged_kv_scatter expects k/v_new [N,H_kv,D] and k/v_packed [B_phys,blk,H_kv,P]",
        ));
    }
    let nd = k_new.dims();
    if v_new.dims() != nd {
        return Err(ComputeError::InvalidArgument(
            "turboquant_paged_kv_scatter k_new/v_new shape mismatch",
        ));
    }
    let head_dim = nd[2];
    validate_turboquant_head_dim(head_dim)?;
    if k_packed.dims()[3] != cfg.bits_k.packed_bytes(head_dim)
        || v_packed.dims()[3] != cfg.bits_v.packed_bytes(head_dim)
    {
        return Err(ComputeError::InvalidArgument(
            "turboquant_paged_kv_scatter packed byte dim mismatch with TurboQuantConfig",
        ));
    }
    if cfg.enable_qjl_k && (k_qjl_signs.is_none() || k_qjl_gammas.is_none()) {
        return Err(ComputeError::InvalidArgument(
            "turboquant_paged_kv_scatter with enable_qjl_k requires k_qjl_signs & k_qjl_gammas",
        ));
    }

    if resolve_dispatch_mode(ctx)? == DomainDispatchMode::NativeCuda {
        return tq_cuda::cuda_turboquant_paged_kv_scatter(
            ctx,
            k_new,
            v_new,
            slot_mapping,
            k_packed,
            v_packed,
            k_norms,
            v_norms,
            k_qjl_signs,
            k_qjl_gammas,
            cfg,
        );
    }
    tq_cpu::cpu_turboquant_paged_kv_scatter(
        ctx.require_cpu_device()?,
        k_new,
        v_new,
        slot_mapping,
        k_packed,
        v_packed,
        k_norms,
        v_norms,
        k_qjl_signs,
        k_qjl_gammas,
        cfg,
    )
}

/// Fused TurboQuant PagedAttention + Split-K FlashDecoding (`q: [B, H_q, D]` -> `(out [B, H_q, D], lse [B, H_q])`).
///
/// Rotates each decode query ONCE, computes attention scores (+ optional QJL 1-bit unbiased correction)
/// and V accumulation directly in rotated space across non-contiguous physical pages, and applies ONE
/// inverse WHT transform `R_v^T` to the final merged output vector.
#[allow(clippy::too_many_arguments)]
pub fn turboquant_paged_attention_splitk(
    ctx: &ComputeContext,
    q: &DenseTensor,
    k_packed: &DenseTensor,
    v_packed: &DenseTensor,
    k_norms: &DenseTensor,
    v_norms: &DenseTensor,
    k_qjl_signs: Option<&DenseTensor>,
    k_qjl_gammas: Option<&DenseTensor>,
    block_tables: &DenseTensor,
    context_lens: &DenseTensor,
    params: &PagedAttentionParams,
    cfg: &TurboQuantConfig,
) -> ComputeResult<(DenseTensor, DenseTensor)> {
    ensure_contiguous!(ctx, q, k_packed, v_packed, k_norms, v_norms, block_tables, context_lens);
    ensure_contiguous_opt!(ctx, k_qjl_signs, k_qjl_gammas);
    if q.rank() != 3 || k_packed.rank() != 4 || v_packed.rank() != 4 || block_tables.rank() != 2 {
        return Err(ComputeError::InvalidArgument(
            "turboquant_paged_attention_splitk shape mismatch",
        ));
    }
    let qd = q.dims();
    let (b, h_q, head_dim) = (qd[0], qd[1], qd[2]);
    let h_kv = k_packed.dims()[2];
    validate_turboquant_head_dim(head_dim)?;
    if h_kv == 0 || h_q % h_kv != 0 {
        return Err(ComputeError::InvalidArgument(
            "turboquant_paged_attention_splitk requires H_q % H_kv == 0",
        ));
    }
    if cfg.enable_qjl_k && (k_qjl_signs.is_none() || k_qjl_gammas.is_none()) {
        return Err(ComputeError::InvalidArgument(
            "turboquant_paged_attention_splitk with enable_qjl_k requires QJL buffers",
        ));
    }

    let mut out = DenseTensor::allocate(ctx, &[b as i64, h_q as i64, head_dim as i64], ScalarDType::F32)?;
    let mut lse = DenseTensor::allocate(ctx, &[b as i64, h_q as i64], ScalarDType::F32)?;

    if resolve_dispatch_mode(ctx)? == DomainDispatchMode::NativeCuda {
        tq_cuda::cuda_turboquant_paged_attn_splitk(
            ctx,
            q,
            k_packed,
            v_packed,
            k_norms,
            v_norms,
            k_qjl_signs,
            k_qjl_gammas,
            block_tables,
            context_lens,
            params,
            cfg,
            &mut out,
            &mut lse,
        )?;
        return Ok((out, lse));
    }

    tq_cpu::cpu_turboquant_paged_attn_splitk(
        ctx.require_cpu_device()?,
        q,
        k_packed,
        v_packed,
        k_norms,
        v_norms,
        k_qjl_signs,
        k_qjl_gammas,
        block_tables,
        context_lens,
        params,
        cfg,
        &mut out,
        &mut lse,
    )?;
    Ok((out, lse))
}

/// Reconstructs dequantized F32 K/V vectors for `[num_tokens]` physical `slot_mapping` entries
/// (used for distortion diagnostics, prefill cross-checks, and parity testing).
#[allow(clippy::too_many_arguments)]
pub fn turboquant_dequantize_slots(
    ctx: &ComputeContext,
    slot_mapping: &DenseTensor,
    k_packed: &DenseTensor,
    v_packed: &DenseTensor,
    k_norms: &DenseTensor,
    v_norms: &DenseTensor,
    head_dim: usize,
    cfg: &TurboQuantConfig,
) -> ComputeResult<(DenseTensor, DenseTensor)> {
    ensure_contiguous!(ctx, slot_mapping, k_packed, v_packed, k_norms, v_norms);
    validate_turboquant_head_dim(head_dim)?;
    let n = slot_mapping.dims()[0];
    let h_kv = k_packed.dims()[2];
    let mut k_out = DenseTensor::zeros(ctx, &[n as i64, h_kv as i64, head_dim as i64], ScalarDType::F32)?;
    let mut v_out = DenseTensor::zeros(ctx, &[n as i64, h_kv as i64, head_dim as i64], ScalarDType::F32)?;
    if resolve_dispatch_mode(ctx)? == DomainDispatchMode::NativeCuda {
        tq_cuda::cuda_turboquant_dequantize_slots(
            ctx,
            slot_mapping,
            k_packed,
            v_packed,
            k_norms,
            v_norms,
            head_dim,
            cfg,
            &mut k_out,
            &mut v_out,
        )?;
        return Ok((k_out, v_out));
    }
    tq_cpu::cpu_turboquant_dequantize_slots(
        ctx.require_cpu_device()?,
        slot_mapping,
        k_packed,
        v_packed,
        k_norms,
        v_norms,
        head_dim,
        cfg,
        &mut k_out,
        &mut v_out,
    )?;
    Ok((k_out, v_out))
}

// ============================================================================
// Decoupled Layout-Agnostic TurboQuant Codec + FlashAttention + Attention Sink
// ============================================================================

/// Standalone contiguous TurboQuant-compressed KV tensor (`[N, H_kv, P]` + norms + optional QJL).
/// Completely independent of PagedAttention block tables so it plugs cleanly into FlashAttention,
/// Attention Sink (StreamingLLM) ring buffers, or custom serving cache layouts.
pub struct TurboQuantCompressedTensor {
    pub num_tokens: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub bits: TurboQuantBits,
    pub enable_qjl: bool,
    /// `[num_tokens, num_heads, packed_bytes]` (U8)
    pub packed: DenseTensor,
    /// `[num_tokens, num_heads]` (F32): L2 norms `r`
    pub norms: DenseTensor,
    /// Optional `[num_tokens, num_heads, head_dim / 8]` (U8)
    pub qjl_signs: Option<DenseTensor>,
    /// Optional `[num_tokens, num_heads]` (F32)
    pub qjl_gammas: Option<DenseTensor>,
}

impl TurboQuantCompressedTensor {
    /// Total compressed storage bytes (packed codes + FP32 norms + optional QJL signs/gammas).
    pub fn total_bytes(&self) -> usize {
        let slots = self.num_tokens * self.num_heads;
        let mut total = slots * (self.bits.packed_bytes(self.head_dim) + 4);
        if self.enable_qjl {
            total += slots * (self.head_dim / 8 + 4);
        }
        total
    }

    /// Reinterprets this contiguous `[N, H, ...]` buffer as a 1-block `[1, N, H, ...]` paged view
    /// so zero-copy codec reuse shares 100% of the exact WHT + Lloyd-Max + QJL kernels!
    fn as_single_block_k_v(
        &self,
    ) -> ComputeResult<(DenseTensor, DenseTensor, Option<DenseTensor>, Option<DenseTensor>)> {
        let n = self.num_tokens as i64;
        let h = self.num_heads as i64;
        let p = self.bits.packed_bytes(self.head_dim) as i64;
        let qjl_b = (self.head_dim / 8) as i64;
        let packed4 = self.packed.reshape(&[1, n, h, p])?;
        let norms3 = self.norms.reshape(&[1, n, h])?;
        let s4 = match &self.qjl_signs {
            Some(s) => Some(s.reshape(&[1, n, h, qjl_b])?),
            None => None,
        };
        let g3 = match &self.qjl_gammas {
            Some(g) => Some(g.reshape(&[1, n, h])?),
            None => None,
        };
        Ok((packed4, norms3, s4, g3))
    }
}

/// Compresses contiguous `[N, H_kv, D]` F32 K/V tensors into layout-agnostic
/// `(TurboQuantCompressedTensor, TurboQuantCompressedTensor)` reusing the exact WHT + Lloyd-Max + QJL kernels.
pub fn turboquant_quantize_kv(
    ctx: &ComputeContext,
    k_new: &DenseTensor,
    v_new: &DenseTensor,
    cfg: &TurboQuantConfig,
) -> ComputeResult<(TurboQuantCompressedTensor, TurboQuantCompressedTensor)> {
    ensure_contiguous!(ctx, k_new, v_new);
    if k_new.rank() != 3 || v_new.rank() != 3 || k_new.dims() != v_new.dims() {
        return Err(ComputeError::InvalidArgument(
            "turboquant_quantize_kv expects matching k_new/v_new [N, H_kv, D]",
        ));
    }
    let nd = k_new.dims();
    let (n, h_kv, head_dim) = (nd[0], nd[1], nd[2]);
    validate_turboquant_head_dim(head_dim)?;
    let mut bufs = TurboQuantPagedKvBuffers::allocate(ctx, 1, n.max(1), h_kv, head_dim, *cfg)?;
    if n > 0 {
        let slots: Vec<i32> = (0..n as i32).collect();
        let slot_t = crate::serving_attn::i32_tensor_from_slice(ctx, &[n as i64], &slots)?;
        turboquant_paged_kv_scatter(
            ctx,
            k_new,
            v_new,
            &slot_t,
            &mut bufs.k_packed,
            &mut bufs.v_packed,
            &mut bufs.k_norms,
            &mut bufs.v_norms,
            bufs.k_qjl_signs.as_mut(),
            bufs.k_qjl_gammas.as_mut(),
            cfg,
        )?;
    }
    let pk = cfg.bits_k.packed_bytes(head_dim) as i64;
    let pv = cfg.bits_v.packed_bytes(head_dim) as i64;
    let qjl_b = (head_dim / 8) as i64;
    let k_tq = TurboQuantCompressedTensor {
        num_tokens: n,
        num_heads: h_kv,
        head_dim,
        bits: cfg.bits_k,
        enable_qjl: cfg.enable_qjl_k,
        packed: bufs.k_packed.reshape(&[n.max(1) as i64, h_kv as i64, pk])?,
        norms: bufs.k_norms.reshape(&[n.max(1) as i64, h_kv as i64])?,
        qjl_signs: match bufs.k_qjl_signs {
            Some(s) => Some(s.reshape(&[n.max(1) as i64, h_kv as i64, qjl_b])?),
            None => None,
        },
        qjl_gammas: match bufs.k_qjl_gammas {
            Some(g) => Some(g.reshape(&[n.max(1) as i64, h_kv as i64])?),
            None => None,
        },
    };
    let v_tq = TurboQuantCompressedTensor {
        num_tokens: n,
        num_heads: h_kv,
        head_dim,
        bits: cfg.bits_v,
        enable_qjl: false,
        packed: bufs.v_packed.reshape(&[n.max(1) as i64, h_kv as i64, pv])?,
        norms: bufs.v_norms.reshape(&[n.max(1) as i64, h_kv as i64])?,
        qjl_signs: None,
        qjl_gammas: None,
    };
    Ok((k_tq, v_tq))
}

/// Decompresses standalone contiguous `(k_tq, v_tq)` back to F32 `[N, H_kv, D]` tensors.
pub fn turboquant_dequantize_kv(
    ctx: &ComputeContext,
    k_tq: &TurboQuantCompressedTensor,
    v_tq: &TurboQuantCompressedTensor,
    cfg: &TurboQuantConfig,
) -> ComputeResult<(DenseTensor, DenseTensor)> {
    let n = k_tq.num_tokens;
    let slots: Vec<i32> = (0..n as i32).collect();
    let slot_t = crate::serving_attn::i32_tensor_from_slice(ctx, &[n as i64], &slots)?;
    let (kp4, kn3, _, _) = k_tq.as_single_block_k_v()?;
    let (vp4, vn3, _, _) = v_tq.as_single_block_k_v()?;
    turboquant_dequantize_slots(ctx, &slot_t, &kp4, &vp4, &kn3, &vn3, k_tq.head_dim, cfg)
}

/// Decoupled Zero-Inverse-Rotation FlashAttention directly over contiguous TurboQuant KV tensors
/// (zero PagedAttention block table overhead!).
///
/// - `q`: `[B, S_q, H_q, D]` (F32)
/// - `k_tq`, `v_tq`: contiguous TurboQuant KV buffers of total length `B * S_kv`
/// - Returns `(out: [B, S_q, H_q, D], lse: [B, S_q, H_q])`.
#[allow(clippy::too_many_arguments)]
pub fn turboquant_flash_attention(
    ctx: &ComputeContext,
    q: &DenseTensor,
    k_tq: &TurboQuantCompressedTensor,
    v_tq: &TurboQuantCompressedTensor,
    is_causal: bool,
    scale: f32,
    cfg: &TurboQuantConfig,
) -> ComputeResult<(DenseTensor, DenseTensor)> {
    turboquant_flash_attention_ex(ctx, q, k_tq, v_tq, is_causal, scale, None, None, cfg)
}

/// Extended TurboQuant FlashAttention supporting per-layer `sliding_window` and `logit_softcap`
/// (e.g., Gemma2/3 alternating local/global windows & attention logit soft-capping).
#[allow(clippy::too_many_arguments)]
pub fn turboquant_flash_attention_ex(
    ctx: &ComputeContext,
    q: &DenseTensor,
    k_tq: &TurboQuantCompressedTensor,
    v_tq: &TurboQuantCompressedTensor,
    is_causal: bool,
    scale: f32,
    sliding_window: Option<usize>,
    logit_softcap: Option<f32>,
    cfg: &TurboQuantConfig,
) -> ComputeResult<(DenseTensor, DenseTensor)> {
    ensure_contiguous!(ctx, q);
    if q.rank() != 4 {
        return Err(ComputeError::InvalidArgument(
            "turboquant_flash_attention_ex expects q [B, S_q, H_q, D]",
        ));
    }
    let qd = q.dims();
    let (b, s_q, h_q, head_dim) = (qd[0], qd[1], qd[2], qd[3]);
    validate_turboquant_head_dim(head_dim)?;
    if b == 0 || k_tq.num_tokens % b != 0 || k_tq.num_tokens != v_tq.num_tokens {
        return Err(ComputeError::InvalidArgument(
            "turboquant_flash_attention_ex KV token count must be divisible by batch B",
        ));
    }
    let s_kv = k_tq.num_tokens / b;
    let h_kv = k_tq.num_heads;
    if h_kv == 0 || h_q % h_kv != 0 || k_tq.head_dim != head_dim {
        return Err(ComputeError::InvalidArgument(
            "turboquant_flash_attention_ex head mismatch",
        ));
    }
    let mut out = DenseTensor::allocate(
        ctx,
        &[b as i64, s_q as i64, h_q as i64, head_dim as i64],
        ScalarDType::F32,
    )?;
    let mut lse = DenseTensor::allocate(
        ctx,
        &[b as i64, s_q as i64, h_q as i64],
        ScalarDType::F32,
    )?;
    if resolve_dispatch_mode(ctx)? == DomainDispatchMode::NativeCuda {
        tq_cuda::cuda_turboquant_flash_attn(
            ctx,
            q,
            k_tq,
            v_tq,
            s_kv,
            is_causal,
            scale,
            sliding_window,
            logit_softcap,
            cfg,
            &mut out,
            &mut lse,
        )?;
        return Ok((out, lse));
    }
    tq_cpu::cpu_turboquant_flash_attn(
        ctx.require_cpu_device()?,
        q,
        k_tq,
        v_tq,
        s_kv,
        is_causal,
        scale,
        sliding_window,
        logit_softcap,
        cfg,
        &mut out,
        &mut lse,
    )?;
    Ok((out, lse))
}

/// Decoupled StreamingLLM **Attention Sink × TurboQuant**:
/// - Keeps initial sink tokens (`k_sink_fp32`, `v_sink_fp32: [S_sink, H_kv, D]`) in exact **FP32**
///   so heavy-hitter attention sinks never suffer quantization distortion.
/// - Compresses the trailing sliding-window tokens (`k_win_tq`, `v_win_tq`) with **TurboQuant**
///   (2/3/4-bit + optional 1-bit QJL) using Zero-Inverse-Rotation FlashAttention.
/// - Merges both branches with exact FlashAttention-2 online-softmax `cascade_merge_lse`.
///
/// Works for single-token decode (`q: [1, H_q, D]`) and multi-query verify (`q: [K, H_q, D]`).
#[allow(clippy::too_many_arguments)]
pub fn turboquant_sink_attention(
    ctx: &ComputeContext,
    q: &DenseTensor,
    k_sink_fp32: &DenseTensor,
    v_sink_fp32: &DenseTensor,
    k_win_tq: &TurboQuantCompressedTensor,
    v_win_tq: &TurboQuantCompressedTensor,
    scale: f32,
    cfg: &TurboQuantConfig,
) -> ComputeResult<(DenseTensor, DenseTensor)> {
    turboquant_sink_attention_ex(ctx, q, k_sink_fp32, v_sink_fp32, k_win_tq, v_win_tq, scale, None, cfg)
}

/// Extended StreamingLLM Attention Sink × TurboQuant supporting `logit_softcap`.
#[allow(clippy::too_many_arguments)]
pub fn turboquant_sink_attention_ex(
    ctx: &ComputeContext,
    q: &DenseTensor,
    k_sink_fp32: &DenseTensor,
    v_sink_fp32: &DenseTensor,
    k_win_tq: &TurboQuantCompressedTensor,
    v_win_tq: &TurboQuantCompressedTensor,
    scale: f32,
    logit_softcap: Option<f32>,
    cfg: &TurboQuantConfig,
) -> ComputeResult<(DenseTensor, DenseTensor)> {
    ensure_contiguous!(ctx, q, k_sink_fp32, v_sink_fp32);
    if q.rank() != 3 || k_sink_fp32.rank() != 3 || v_sink_fp32.rank() != 3 {
        return Err(ComputeError::InvalidArgument(
            "turboquant_sink_attention_ex expects q [B,H_q,D] and k/v_sink [S_sink,H_kv,D]",
        ));
    }
    let qd = q.dims();
    let (b, h_q, head_dim) = (qd[0], qd[1], qd[2]);
    let s_sink = k_sink_fp32.dims()[0];
    let s_win = k_win_tq.num_tokens;
    if s_sink == 0 && s_win == 0 {
        return Err(ComputeError::InvalidArgument(
            "turboquant_sink_attention_ex requires non-empty sink or window KV",
        ));
    }
    let q_4d = q.reshape(&[1, b as i64, h_q as i64, head_dim as i64])?;
    if s_sink == 0 {
        let (ow, lw) = turboquant_flash_attention_ex(
            ctx,
            &q_4d,
            k_win_tq,
            v_win_tq,
            false,
            scale,
            None,
            logit_softcap,
            cfg,
        )?;
        return Ok((
            ow.reshape(&[b as i64, h_q as i64, head_dim as i64])?,
            lw.reshape(&[b as i64, h_q as i64])?,
        ));
    }
    let cu_q = crate::serving_attn::i32_tensor_from_slice(ctx, &[2], &[0, b as i32])?;
    let cu_s = crate::serving_attn::i32_tensor_from_slice(ctx, &[2], &[0, s_sink as i32])?;
    let sink_params = crate::serving_attn::VarlenFlashAttnParams {
        scale,
        is_causal: false,
        sliding_window: None,
        logit_softcap,
    };
    let (o_sink, lse_sink) = crate::serving_attn::flash_attn_varlen(
        ctx, q, k_sink_fp32, v_sink_fp32, &cu_q, &cu_s, &sink_params,
    )?;
    if s_win == 0 {
        return Ok((o_sink, lse_sink));
    }
    let (o_win_4d, lse_win_3d) = turboquant_flash_attention_ex(
        ctx,
        &q_4d,
        k_win_tq,
        v_win_tq,
        false,
        scale,
        None,
        logit_softcap,
        cfg,
    )?;
    let o_win = o_win_4d.reshape(&[b as i64, h_q as i64, head_dim as i64])?;
    let lse_win = lse_win_3d.reshape(&[b as i64, h_q as i64])?;
    crate::serving_attn::cascade_merge_lse(ctx, &o_sink, &lse_sink, &o_win, &lse_win)
}
