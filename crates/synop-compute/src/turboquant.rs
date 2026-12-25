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
pub const LLOYD_MAX_2BIT: [f32; 4] = [-1.510_417_6, -0.452_780_0, 0.452_780_0, 1.510_417_6];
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
    if head_dim < 16 || head_dim > 512 || !head_dim.is_power_of_two() {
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
    if h_kv == 0 || !h_q.is_multiple_of(h_kv) {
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
