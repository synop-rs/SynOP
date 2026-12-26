//! Layer 1 Model-Agnostic Unified Quantized Block Linear Primitives (CPU + CUDA NVRTC).
//!
//! Provides exact wire-format packers, dequantizers, and fused dequant-linear operators for:
//! - Standard GGUF block quantization formats: `Q4_0` (18B/32e), `Q8_0` (34B/32e),
//!   `Q4_K` (144B/256e), and `Q6_K` (210B/256e)
//! - Canonical N-major `Group-INT4` fused dequant-linear (supporting both asymmetric
//!   `qzeros` and symmetric `zero_point = 8`, plus load-time repackers from AWQ `[K, N/8]`
//!   and GPTQ `[K/8, N]` checkpoint layouts).

use synop_dtype::{
    AwqInt4Codec, GgufBlockCodec, GgufQ4KBlock, GgufQ4_0Block, GgufQ6KBlock, GgufQ8_0Block,
    GptqInt4Codec, QuantScheme, RoundingMode, ScalarDType, StorageFormat,
};

use crate::backend::{resolve_dispatch_mode, shared_cpu_bridge_ctx, DomainDispatchMode};
use crate::kernels::cpu_pool::cpu_parallel_rows_mut;
use crate::kernels::{quant_linear_cpu as qcpu, quant_linear_cuda as qcuda};
use crate::tensor::{ComputeContext, ComputeError, ComputeResult, DenseTensor};

/// Supported GGUF inline block quantization formats for [`quantized_linear_gguf`].
#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GgufQuantFormat {
    /// 32 elements / 18 bytes (`f16 d` + 16 split-half signed nibble bytes).
    Q4_0,
    /// 32 elements / 34 bytes (`f16 d` + 32 signed `i8` values).
    Q8_0,
    /// 256 elements / 144 bytes (`f16 d`, `f16 dmin`, 12B packed 6-bit scales/mins, 128B nibbles).
    Q4_K,
    /// 256 elements / 210 bytes (128B `ql`, 64B `qh`, 16B `i8` scales, trailing `f16 d`).
    Q6_K,
}

impl GgufQuantFormat {
    /// Maps a [`QuantScheme`] to a supported [`GgufQuantFormat`].
    pub fn from_quant_scheme(scheme: QuantScheme) -> ComputeResult<Self> {
        match scheme {
            QuantScheme::GgufQ4_0 => Ok(Self::Q4_0),
            QuantScheme::GgufQ8_0 => Ok(Self::Q8_0),
            QuantScheme::GgufQ4_K => Ok(Self::Q4_K),
            QuantScheme::GgufQ6_K => Ok(Self::Q6_K),
            _ => Err(ComputeError::InvalidArgument(
                "unsupported QuantScheme for quantized_linear_gguf (expected GgufQ4_0/Q8_0/Q4_K/Q6_K)",
            )),
        }
    }

    /// Converts back to [`QuantScheme`].
    #[inline]
    pub const fn to_quant_scheme(self) -> QuantScheme {
        match self {
            Self::Q4_0 => QuantScheme::GgufQ4_0,
            Self::Q8_0 => QuantScheme::GgufQ8_0,
            Self::Q4_K => QuantScheme::GgufQ4_K,
            Self::Q6_K => QuantScheme::GgufQ6_K,
        }
    }

    /// Number of scalar elements encoded per block (`32` for `Q4_0`/`Q8_0`, `256` for `Q4_K`/`Q6_K`).
    #[inline]
    pub const fn block_elems(self) -> usize {
        match self {
            Self::Q4_0 => GgufQ4_0Block::BLOCK_ELEMS,
            Self::Q8_0 => GgufQ8_0Block::BLOCK_ELEMS,
            Self::Q4_K => GgufQ4KBlock::BLOCK_ELEMS,
            Self::Q6_K => GgufQ6KBlock::BLOCK_ELEMS,
        }
    }

    /// Wire byte size per block (`18`, `34`, `144`, `210`).
    #[inline]
    pub const fn block_bytes(self) -> usize {
        match self {
            Self::Q4_0 => GgufQ4_0Block::BLOCK_BYTES,
            Self::Q8_0 => GgufQ8_0Block::BLOCK_BYTES,
            Self::Q4_K => GgufQ4KBlock::BLOCK_BYTES,
            Self::Q6_K => GgufQ6KBlock::BLOCK_BYTES,
        }
    }

    /// Returns the packed byte length per output row (`(in_features / block_elems) * block_bytes`).
    pub fn row_bytes(self, in_features: usize) -> ComputeResult<usize> {
        let blk_e = self.block_elems();
        if in_features == 0 || in_features % blk_e != 0 {
            return Err(ComputeError::InvalidArgument(
                "in_features must be a non-zero multiple of GGUF block_elems",
            ));
        }
        Ok((in_features / blk_e) * self.block_bytes())
    }
}

fn encode_q4_0_mse_optimal(src: &[f32; 32], block_idx: u64) -> GgufQ4_0Block {
    let mut best = GgufQ4_0Block::encode_array(src, RoundingMode::NearestEven, block_idx);
    let mut dec = [0.0f32; 32];
    best.decode_array(&mut dec);
    let mut best_err = 0.0f32;
    for i in 0..32 {
        let diff = src[i] - dec[i];
        best_err += diff * diff;
    }

    let mut amax = 0.0f32;
    let mut max_signed = 0.0f32;
    for &v in src {
        let av = v.abs();
        if av > amax {
            amax = av;
            max_signed = v;
        }
    }
    if amax <= 1e-12f32 {
        return best;
    }

    // Refine scale d using MSE-optimal clipping candidates + 1-step least-squares projection.
    let base_d = max_signed / -8.0f32;
    for &alpha in &[0.80f32, 0.86f32, 0.92f32, 0.96f32, 1.0f32] {
        let mut d = base_d * alpha;
        for _ in 0..2 {
            let inv_d = if d != 0.0f32 { 1.0f32 / d } else { 0.0f32 };
            let mut sum_wq = 0.0f32;
            let mut sum_qq = 0.0f32;
            for &v in src {
                let q = ((v * inv_d + 8.0f32).round() as i32).clamp(0, 15) - 8;
                let qf = q as f32;
                sum_wq += v * qf;
                sum_qq += qf * qf;
            }
            if sum_qq > 0.0f32 {
                d = sum_wq / sum_qq;
            }
        }
        let d_h = synop_dtype::F16::from_f32_rounded(d, RoundingMode::NearestEven, 0);
        let d_eff = synop_dtype::ScalarCodec::to_f32(d_h);
        let inv_d = if d_eff != 0.0f32 { 1.0f32 / d_eff } else { 0.0f32 };
        let mut cand = GgufQ4_0Block::ZEROED;
        cand.set_d(d_h);
        let mut err = 0.0f32;
        for j in 0..16 {
            let q0 = ((src[j] * inv_d + 8.0f32).round() as i32).clamp(0, 15);
            let q1 = ((src[j + 16] * inv_d + 8.0f32).round() as i32).clamp(0, 15);
            cand.0[2 + j] = ((q0 as u8) & 0x0F) | (((q1 as u8) & 0x0F) << 4);
            let e0 = src[j] - ((q0 - 8) as f32) * d_eff;
            let e1 = src[j + 16] - ((q1 - 8) as f32) * d_eff;
            err += e0 * e0 + e1 * e1;
        }
        if err < best_err {
            best_err = err;
            best = cand;
        }
    }
    best
}

fn pack_gguf_common(
    ctx: &ComputeContext,
    w_f32: &DenseTensor,
    fmt: GgufQuantFormat,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, w_f32);
    if w_f32.rank() != 2 {
        return Err(ComputeError::InvalidArgument(
            "GGUF weight packer expects a 2D [out_features, in_features] weight matrix",
        ));
    }
    let out_features = w_f32.dims()[0];
    let in_features = w_f32.dims()[1];
    let row_bytes = fmt.row_bytes(in_features)?;
    let blk_elems = fmt.block_elems();
    let blk_bytes = fmt.block_bytes();
    let blocks_per_row = in_features / blk_elems;

    let weights = w_f32.to_f32_vec(ctx)?;
    let mut raw = vec![0u8; out_features * row_bytes];

    if out_features > 0 {
        let min_rows = (out_features / 16).clamp(1, 16);
        cpu_parallel_rows_mut(&mut raw, row_bytes, min_rows, |r0, chunk| {
            let n_rows = chunk.len() / row_bytes;
            for local_r in 0..n_rows {
                let row = r0 + local_r;
                let src_row = &weights[row * in_features..(row + 1) * in_features];
                let dst_row = &mut chunk[local_r * row_bytes..(local_r + 1) * row_bytes];
                for b in 0..blocks_per_row {
                    let s_off = b * blk_elems;
                    let d_off = b * blk_bytes;
                    let b_idx = (row * blocks_per_row + b) as u64;
                    match fmt {
                        GgufQuantFormat::Q4_0 => {
                            let arr: &[f32; 32] = src_row[s_off..s_off + 32].try_into().expect("32");
                            let blk = encode_q4_0_mse_optimal(arr, b_idx);
                            dst_row[d_off..d_off + 18].copy_from_slice(blk.as_bytes());
                        }
                        GgufQuantFormat::Q8_0 => {
                            let arr: &[f32; 32] = src_row[s_off..s_off + 32].try_into().expect("32");
                            let blk = GgufQ8_0Block::encode_array(arr, RoundingMode::NearestEven, b_idx);
                            dst_row[d_off..d_off + 34].copy_from_slice(blk.as_bytes());
                        }
                        GgufQuantFormat::Q4_K => {
                            let arr: &[f32; 256] = src_row[s_off..s_off + 256].try_into().expect("256");
                            let blk = GgufQ4KBlock::encode_array(arr, RoundingMode::NearestEven, b_idx);
                            dst_row[d_off..d_off + 144].copy_from_slice(blk.as_bytes());
                        }
                        GgufQuantFormat::Q6_K => {
                            let arr: &[f32; 256] = src_row[s_off..s_off + 256].try_into().expect("256");
                            let blk = GgufQ6KBlock::encode_array(arr, RoundingMode::NearestEven, b_idx);
                            dst_row[d_off..d_off + 210].copy_from_slice(blk.as_bytes());
                        }
                    }
                }
            }
        });
    }

    DenseTensor::from_raw_bytes(
        ctx,
        &[out_features as i64, row_bytes as i64],
        StorageFormat::Dense(ScalarDType::U8),
        &raw,
    )
}

/// Packs 2D `[out_features, in_features]` weights into GGUF `Q4_0` wire blocks (`18B / 32e`)
/// and uploads them to `ctx` as `[out_features, row_bytes]` `U8`.
pub fn pack_gguf_q4_0(ctx: &ComputeContext, w_f32: &DenseTensor) -> ComputeResult<DenseTensor> {
    pack_gguf_common(ctx, w_f32, GgufQuantFormat::Q4_0)
}

/// Packs 2D `[out_features, in_features]` weights into GGUF `Q8_0` wire blocks (`34B / 32e`)
/// and uploads them to `ctx` as `[out_features, row_bytes]` `U8`.
pub fn pack_gguf_q8_0(ctx: &ComputeContext, w_f32: &DenseTensor) -> ComputeResult<DenseTensor> {
    pack_gguf_common(ctx, w_f32, GgufQuantFormat::Q8_0)
}

/// Packs 2D `[out_features, in_features]` weights into GGUF `Q4_K` super-blocks (`144B / 256e`)
/// and uploads them to `ctx` as `[out_features, row_bytes]` `U8`.
pub fn pack_gguf_q4_k(ctx: &ComputeContext, w_f32: &DenseTensor) -> ComputeResult<DenseTensor> {
    pack_gguf_common(ctx, w_f32, GgufQuantFormat::Q4_K)
}

/// Packs 2D `[out_features, in_features]` weights into GGUF `Q6_K` super-blocks (`210B / 256e`)
/// and uploads them to `ctx` as `[out_features, row_bytes]` `U8`.
pub fn pack_gguf_q6_k(ctx: &ComputeContext, w_f32: &DenseTensor) -> ComputeResult<DenseTensor> {
    pack_gguf_common(ctx, w_f32, GgufQuantFormat::Q6_K)
}

/// Dequantizes GGUF wire-format `U8` blocks (`[out_features, row_bytes]` or flat `[out_features * row_bytes]`)
/// into a dense `[out_features, in_features]` `F32` tensor on `ctx`.
pub fn dequantize_gguf_blocks(
    ctx: &ComputeContext,
    raw_u8: &DenseTensor,
    out_features: usize,
    in_features: usize,
    scheme: QuantScheme,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, raw_u8);
    if raw_u8.dtype() != ScalarDType::U8 {
        return Err(ComputeError::InvalidArgument(
            "dequantize_gguf_blocks expects ScalarDType::U8 raw block buffer",
        ));
    }
    let fmt = GgufQuantFormat::from_quant_scheme(scheme)?;
    let row_bytes = fmt.row_bytes(in_features)?;
    let expected_bytes = out_features
        .checked_mul(row_bytes)
        .ok_or(ComputeError::InvalidArgument("dequantize_gguf_blocks byte_len overflow"))?;
    if raw_u8.numel() != expected_bytes {
        return Err(ComputeError::InvalidArgument(
            "dequantize_gguf_blocks raw_u8 byte count does not match [out_features, in_features]",
        ));
    }
    let raw = raw_u8.to_raw_bytes(ctx)?;
    let blk_elems = fmt.block_elems();
    let blk_bytes = fmt.block_bytes();
    let blocks_per_row = in_features / blk_elems;
    let mut out_f32 = vec![0.0f32; out_features * in_features];

    if out_features > 0 {
        let min_rows = (out_features / 16).clamp(1, 16);
        cpu_parallel_rows_mut(&mut out_f32, in_features, min_rows, |r0, chunk| {
            let n_rows = chunk.len() / in_features;
            for local_r in 0..n_rows {
                let row = r0 + local_r;
                let src_row = &raw[row * row_bytes..(row + 1) * row_bytes];
                let dst_row = &mut chunk[local_r * in_features..(local_r + 1) * in_features];
                for b in 0..blocks_per_row {
                    let s_off = b * blk_bytes;
                    let d_off = b * blk_elems;
                    match fmt {
                        GgufQuantFormat::Q4_0 => {
                            let blk = GgufQ4_0Block::from_bytes_slice(&src_row[s_off..s_off + 18])
                                .expect("18B Q4_0");
                            let dst: &mut [f32; 32] =
                                (&mut dst_row[d_off..d_off + 32]).try_into().expect("32");
                            blk.decode_array(dst);
                        }
                        GgufQuantFormat::Q8_0 => {
                            let blk = GgufQ8_0Block::from_bytes_slice(&src_row[s_off..s_off + 34])
                                .expect("34B Q8_0");
                            let dst: &mut [f32; 32] =
                                (&mut dst_row[d_off..d_off + 32]).try_into().expect("32");
                            blk.decode_array(dst);
                        }
                        GgufQuantFormat::Q4_K => {
                            let blk = GgufQ4KBlock::from_bytes_slice(&src_row[s_off..s_off + 144])
                                .expect("144B Q4_K");
                            let dst: &mut [f32; 256] =
                                (&mut dst_row[d_off..d_off + 256]).try_into().expect("256");
                            blk.decode_array(dst);
                        }
                        GgufQuantFormat::Q6_K => {
                            let blk = GgufQ6KBlock::from_bytes_slice(&src_row[s_off..s_off + 210])
                                .expect("210B Q6_K");
                            let dst: &mut [f32; 256] =
                                (&mut dst_row[d_off..d_off + 256]).try_into().expect("256");
                            blk.decode_array(dst);
                        }
                    }
                }
            }
        });
    }

    DenseTensor::from_f32_slice(ctx, &[out_features as i64, in_features as i64], &out_f32)
}

/// Unified Layer 1 GGUF Weight-Only Block Quantized Linear:
/// `y[..., out_features] = x[..., in_features] @ dequant(W_gguf[out_features, in_features])^T (+ bias)`.
///
/// - `x`: `[..., K]` (`F32`, `BF16`, or `F16`; accepts 2D, 3D, or higher rank `>= 2`).
/// - `raw_blocks_u8`: `[N, row_bytes]` or flat `[N * row_bytes]` `U8` tensor residing on `ctx`.
/// - `scheme`: `QuantScheme::GgufQ4_0 | GgufQ8_0 | GgufQ4_K | GgufQ6_K`.
/// - `bias`: optional `[N]` (`F32`, `BF16`, or `F16`).
/// - Output matches `x.dtype()` with shape `[..., out_features]`.
#[allow(clippy::too_many_arguments)]
pub fn quantized_linear_gguf(
    ctx: &ComputeContext,
    x: &DenseTensor,
    raw_blocks_u8: &DenseTensor,
    out_features: usize,
    in_features: usize,
    scheme: QuantScheme,
    bias: Option<&DenseTensor>,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, x, raw_blocks_u8);
    ensure_contiguous_opt!(ctx, bias);

    let rank = x.rank();
    if rank < 2 {
        return Err(ComputeError::InvalidArgument(
            "quantized_linear_gguf expects rank >= 2 input [..., K]",
        ));
    }
    if !matches!(x.dtype(), ScalarDType::F32 | ScalarDType::BF16 | ScalarDType::F16) {
        return Err(ComputeError::InvalidArgument(
            "quantized_linear_gguf expects F32, BF16, or F16 input",
        ));
    }
    if raw_blocks_u8.dtype() != ScalarDType::U8 {
        return Err(ComputeError::InvalidArgument(
            "quantized_linear_gguf expects ScalarDType::U8 raw_blocks_u8",
        ));
    }
    let xd = x.dims();
    if xd[rank - 1] != in_features {
        return Err(ComputeError::InvalidArgument(
            "quantized_linear_gguf input last dimension does not match in_features",
        ));
    }
    let fmt = GgufQuantFormat::from_quant_scheme(scheme)?;
    let row_bytes = fmt.row_bytes(in_features)?;
    let expected_bytes = out_features
        .checked_mul(row_bytes)
        .ok_or(ComputeError::InvalidArgument("quantized_linear_gguf byte_len overflow"))?;
    match raw_blocks_u8.rank() {
        1 => {
            if raw_blocks_u8.dims()[0] != expected_bytes {
                return Err(ComputeError::InvalidArgument(
                    "quantized_linear_gguf flat raw_blocks_u8 length mismatch",
                ));
            }
        }
        2 => {
            if raw_blocks_u8.dims()[0] != out_features || raw_blocks_u8.dims()[1] != row_bytes {
                return Err(ComputeError::InvalidArgument(
                    "quantized_linear_gguf 2D raw_blocks_u8 shape mismatch",
                ));
            }
        }
        _ => {
            return Err(ComputeError::InvalidArgument(
                "quantized_linear_gguf raw_blocks_u8 must be 1D or 2D",
            ));
        }
    }
    if let Some(b) = bias {
        if b.rank() != 1 || b.dims()[0] != out_features {
            return Err(ComputeError::InvalidArgument(
                "quantized_linear_gguf bias must be 1D [out_features]",
            ));
        }
        if !matches!(b.dtype(), ScalarDType::F32 | ScalarDType::BF16 | ScalarDType::F16) {
            return Err(ComputeError::InvalidArgument(
                "quantized_linear_gguf bias must be F32, BF16, or F16",
            ));
        }
    }

    let mut out_dims: Vec<i64> = xd[..rank].iter().map(|&d| d as i64).collect();
    out_dims[rank - 1] = out_features as i64;
    let mut out = DenseTensor::allocate(ctx, &out_dims, x.dtype())?;

    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => {
            qcpu::cpu_quantized_linear_gguf(x, raw_blocks_u8, out_features, in_features, fmt, bias, &mut out)?;
        }
        DomainDispatchMode::NativeCuda => {
            qcuda::cuda_quantized_linear_gguf(ctx, x, raw_blocks_u8, out_features, in_features, fmt, bias, &mut out)?;
        }
        DomainDispatchMode::HostBridged => {
            let cpu = shared_cpu_bridge_ctx()?;
            let xh = x.to_device(ctx, &cpu)?;
            let wh = raw_blocks_u8.to_device(ctx, &cpu)?;
            let bh = match bias {
                Some(b) => Some(b.to_device(ctx, &cpu)?),
                None => None,
            };
            let yh = quantized_linear_gguf(&cpu, &xh, &wh, out_features, in_features, scheme, bh.as_ref())?;
            return yh.to_device(&cpu, ctx);
        }
    }
    Ok(out)
}

// ============================================================================
// Group-INT4 Canonical Layout + AWQ / GPTQ Load-Time Repackers
// ============================================================================

/// External checkpoint packing layout for Group-INT4 weight matrices prior to canonical
/// N-major conversion.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GroupInt4Layout {
    /// AWQ row-major packed layout: `qweight [K, N/8]` U32 with interleaved bit order
    /// `[0, 2, 4, 6, 1, 3, 5, 7]` along `N`, `scales [K/G, N]`, `qzeros [K/G, N/8]` U32.
    AwqRowMajorPacked,
    /// GPTQ column-packed layout: `qweight [K/8, N]` U32 with sequential LSB-first nibbles
    /// along `K`, `scales [K/G, N]`, optional `qzeros [K/G, N/8]` U32.
    GptqColPacked,
}

fn validate_group_int4_dims(in_features: usize, group_size: usize) -> ComputeResult<usize> {
    if group_size < 8 || group_size % 8 != 0 {
        return Err(ComputeError::InvalidArgument(
            "Group-INT4 requires group_size >= 8 and a multiple of 8",
        ));
    }
    if in_features == 0 || in_features % group_size != 0 {
        return Err(ComputeError::InvalidArgument(
            "Group-INT4 requires non-zero in_features divisible by group_size",
        ));
    }
    Ok(in_features / group_size)
}

/// Quantizes 2D `[out_features, in_features]` weights into canonical N-major asymmetric Group-INT4:
/// - `qweight_u32`: `[out_features, in_features / 8]` `U32` (8 nibbles LSB-first along `in_features`)
/// - `scales`: `[out_features, in_features / group_size]` `F32`
/// - `qzeros_u32`: `[out_features, ceil((in_features / group_size) / 8)]` `U32` (LSB-first along groups)
pub fn pack_group_int4_weights(
    ctx: &ComputeContext,
    w_f32: &DenseTensor,
    group_size: usize,
) -> ComputeResult<(DenseTensor, DenseTensor, DenseTensor)> {
    ensure_contiguous!(ctx, w_f32);
    if w_f32.rank() != 2 {
        return Err(ComputeError::InvalidArgument(
            "pack_group_int4_weights expects 2D [out_features, in_features] weights",
        ));
    }
    let out_features = w_f32.dims()[0];
    let in_features = w_f32.dims()[1];
    let num_groups = validate_group_int4_dims(in_features, group_size)?;
    let words_per_row = in_features / 8;
    let qz_words = num_groups.div_ceil(8);
    let words_per_group = group_size / 8;

    let weights = w_f32.to_f32_vec(ctx)?;
    let mut qw = vec![0u32; out_features * words_per_row];
    let mut scales = vec![0.0f32; out_features * num_groups];
    let mut qzeros = vec![0u32; out_features * qz_words];

    for n in 0..out_features {
        let w_row = &weights[n * in_features..(n + 1) * in_features];
        for g in 0..num_groups {
            let chunk = &w_row[g * group_size..(g + 1) * group_size];
            let mut mn = 0.0f32;
            let mut mx = 0.0f32;
            for &v in chunk {
                if v < mn {
                    mn = v;
                }
                if v > mx {
                    mx = v;
                }
            }
            let raw_scale = (mx - mn) / 15.0f32;
            let (eff_scale, inv_scale, zp) = if raw_scale > 1e-12f32 {
                let mut best_err = f32::INFINITY;
                let mut best_sc = raw_scale;
                let mut best_z = ((-mn) / raw_scale).round().clamp(0.0f32, 15.0f32) as u32;
                for &alpha in &[0.55f32, 0.62f32, 0.70f32, 0.78f32, 0.85f32, 0.92f32, 1.0f32] {
                    let c_mn = mn * alpha;
                    let c_mx = mx * alpha;
                    let mut sc = (c_mx - c_mn) / 15.0f32;
                    if sc <= 1e-12f32 {
                        continue;
                    }
                    let z = ((-c_mn) / sc).round().clamp(0.0f32, 15.0f32) as u32;
                    // 2-step least-squares scale refinement for fixed zero-point z
                    for _ in 0..2 {
                        let inv = 1.0f32 / sc;
                        let (mut swq, mut sqq) = (0.0f32, 0.0f32);
                        for &v in chunk {
                            let q = ((v * inv).round() as i32 + z as i32).clamp(0, 15) - z as i32;
                            let qf = q as f32;
                            swq += v * qf;
                            sqq += qf * qf;
                        }
                        if sqq > 0.0f32 && swq > 0.0f32 {
                            sc = swq / sqq;
                        }
                    }
                    let inv2 = 1.0f32 / sc;
                    let mut err = 0.0f32;
                    for &v in chunk {
                        let q = ((v * inv2).round() as i32 + z as i32).clamp(0, 15);
                        let diff = v - ((q - z as i32) as f32) * sc;
                        err += diff * diff;
                    }
                    if err < best_err {
                        best_err = err;
                        best_sc = sc;
                        best_z = z;
                    }
                }
                (best_sc, 1.0f32 / best_sc, best_z)
            } else {
                (0.0f32, 0.0f32, 0u32)
            };
            scales[n * num_groups + g] = eff_scale;
            qzeros[n * qz_words + (g >> 3)] |= (zp & 0x0F) << ((g & 7) * 4);

            for lw in 0..words_per_group {
                let mut word = 0u32;
                for i in 0..8 {
                    let v = chunk[lw * 8 + i];
                    let q = if inv_scale > 0.0f32 {
                        ((v * inv_scale).round() as i32 + zp as i32).clamp(0, 15) as u32
                    } else {
                        0u32
                    };
                    word |= (q & 0x0F) << (i * 4);
                }
                qw[n * words_per_row + g * words_per_group + lw] = word;
            }
        }
    }

    let qw_t = DenseTensor::from_u32_slice(ctx, &[out_features as i64, words_per_row as i64], &qw)?;
    let sc_t = DenseTensor::from_f32_slice(ctx, &[out_features as i64, num_groups as i64], &scales)?;
    let qz_t = DenseTensor::from_u32_slice(ctx, &[out_features as i64, qz_words as i64], &qzeros)?;
    Ok((qw_t, sc_t, qz_t))
}

/// Quantizes 2D `[out_features, in_features]` weights into canonical N-major symmetric Group-INT4
/// (implicit `zero_point = 8`, so `qzeros_u32 = None` can be passed to [`quantized_linear_group_int4`]).
pub fn pack_group_int4_weights_symmetric(
    ctx: &ComputeContext,
    w_f32: &DenseTensor,
    group_size: usize,
) -> ComputeResult<(DenseTensor, DenseTensor)> {
    ensure_contiguous!(ctx, w_f32);
    if w_f32.rank() != 2 {
        return Err(ComputeError::InvalidArgument(
            "pack_group_int4_weights_symmetric expects 2D [out_features, in_features] weights",
        ));
    }
    let out_features = w_f32.dims()[0];
    let in_features = w_f32.dims()[1];
    let num_groups = validate_group_int4_dims(in_features, group_size)?;
    let words_per_row = in_features / 8;
    let words_per_group = group_size / 8;

    let weights = w_f32.to_f32_vec(ctx)?;
    let mut qw = vec![0u32; out_features * words_per_row];
    let mut scales = vec![0.0f32; out_features * num_groups];

    for n in 0..out_features {
        let w_row = &weights[n * in_features..(n + 1) * in_features];
        for g in 0..num_groups {
            let chunk = &w_row[g * group_size..(g + 1) * group_size];
            let mut amax = 0.0f32;
            for &v in chunk {
                let av = v.abs();
                if av > amax {
                    amax = av;
                }
            }
            let raw_scale = amax / 7.0f32;
            let (best_sc, inv_scale) = if raw_scale > 1e-12f32 {
                let mut best_err = f32::INFINITY;
                let mut chosen = raw_scale;
                for &alpha in &[0.55f32, 0.62f32, 0.70f32, 0.78f32, 0.85f32, 0.92f32, 1.0f32] {
                    let mut sc = raw_scale * alpha;
                    for _ in 0..2 {
                        let inv = 1.0f32 / sc;
                        let (mut swq, mut sqq) = (0.0f32, 0.0f32);
                        for &v in chunk {
                            let q = ((v * inv).round() as i32 + 8).clamp(0, 15) - 8;
                            let qf = q as f32;
                            swq += v * qf;
                            sqq += qf * qf;
                        }
                        if sqq > 0.0f32 && swq > 0.0f32 {
                            sc = swq / sqq;
                        }
                    }
                    let inv = 1.0f32 / sc;
                    let mut err = 0.0f32;
                    for &v in chunk {
                        let q = ((v * inv).round() as i32 + 8).clamp(0, 15);
                        let diff = v - ((q - 8) as f32) * sc;
                        err += diff * diff;
                    }
                    if err < best_err {
                        best_err = err;
                        chosen = sc;
                    }
                }
                (chosen, 1.0f32 / chosen)
            } else {
                (0.0f32, 0.0f32)
            };
            scales[n * num_groups + g] = best_sc;

            for lw in 0..words_per_group {
                let mut word = 0u32;
                for i in 0..8 {
                    let v = chunk[lw * 8 + i];
                    let q = if inv_scale > 0.0f32 {
                        ((v * inv_scale).round() as i32 + 8).clamp(0, 15) as u32
                    } else {
                        8u32
                    };
                    word |= (q & 0x0F) << (i * 4);
                }
                qw[n * words_per_row + g * words_per_group + lw] = word;
            }
        }
    }

    let qw_t = DenseTensor::from_u32_slice(ctx, &[out_features as i64, words_per_row as i64], &qw)?;
    let sc_t = DenseTensor::from_f32_slice(ctx, &[out_features as i64, num_groups as i64], &scales)?;
    Ok((qw_t, sc_t))
}

/// Converts an AWQ checkpoint weight triplet (`awq_qweight [K, N/8]` U32 with AWQ `[0,2,4,6,1,3,5,7]`
/// nibble order, `awq_scales [K/G, N]`, `awq_qzeros [K/G, N/8]` U32) into the canonical N-major
/// inference layout (`[N, K/8]` U32, `[N, K/G]` F32, `[N, ceil((K/G)/8)]` U32) with zero
/// transposition needed at inference time.
pub fn repack_awq_k_major_to_n_major(
    ctx: &ComputeContext,
    awq_qweight: &DenseTensor,
    awq_scales: &DenseTensor,
    awq_qzeros: &DenseTensor,
    group_size: usize,
) -> ComputeResult<(DenseTensor, DenseTensor, DenseTensor)> {
    ensure_contiguous!(ctx, awq_qweight, awq_scales, awq_qzeros);
    if awq_qweight.rank() != 2 || awq_scales.rank() != 2 || awq_qzeros.rank() != 2 {
        return Err(ComputeError::InvalidArgument(
            "repack_awq_k_major_to_n_major expects 2D qweight, scales, and qzeros",
        ));
    }
    if awq_qweight.dtype() != ScalarDType::U32 || awq_qzeros.dtype() != ScalarDType::U32 {
        return Err(ComputeError::InvalidArgument(
            "repack_awq_k_major_to_n_major expects U32 qweight and qzeros",
        ));
    }
    let in_features = awq_qweight.dims()[0];
    let n_words = awq_qweight.dims()[1];
    let out_features = n_words * 8;
    let num_groups = validate_group_int4_dims(in_features, group_size)?;
    if awq_scales.dims()[0] != num_groups
        || awq_scales.dims()[1] != out_features
        || awq_qzeros.dims()[0] != num_groups
        || awq_qzeros.dims()[1] != n_words
    {
        return Err(ComputeError::InvalidArgument(
            "repack_awq_k_major_to_n_major scales or qzeros shape mismatch",
        ));
    }

    let src_qw = awq_qweight.to_u32_vec(ctx)?;
    let src_sc = awq_scales.to_f32_vec(ctx)?;
    let src_qz = awq_qzeros.to_u32_vec(ctx)?;

    let k_words = in_features / 8;
    let qz_words_out = num_groups.div_ceil(8);
    let mut dst_qw = vec![0u32; out_features * k_words];
    let mut dst_sc = vec![0.0f32; out_features * num_groups];
    let mut dst_qz = vec![0u32; out_features * qz_words_out];

    for k in 0..in_features {
        let kw = k >> 3;
        let k_shift = (k & 7) * 4;
        for nw in 0..n_words {
            let nibs = AwqInt4Codec::unpack_word(src_qw[k * n_words + nw]);
            for (j, &nib) in nibs.iter().enumerate() {
                let n = nw * 8 + j;
                dst_qw[n * k_words + kw] |= ((nib & 0x0F) as u32) << k_shift;
            }
        }
    }

    for g in 0..num_groups {
        let gw = g >> 3;
        let g_shift = (g & 7) * 4;
        for n in 0..out_features {
            dst_sc[n * num_groups + g] = src_sc[g * out_features + n];
        }
        for nw in 0..n_words {
            let z_nibs = AwqInt4Codec::unpack_word(src_qz[g * n_words + nw]);
            for (j, &znib) in z_nibs.iter().enumerate() {
                let n = nw * 8 + j;
                dst_qz[n * qz_words_out + gw] |= ((znib & 0x0F) as u32) << g_shift;
            }
        }
    }

    let qw_t = DenseTensor::from_u32_slice(ctx, &[out_features as i64, k_words as i64], &dst_qw)?;
    let sc_t = DenseTensor::from_f32_slice(ctx, &[out_features as i64, num_groups as i64], &dst_sc)?;
    let qz_t = DenseTensor::from_u32_slice(ctx, &[out_features as i64, qz_words_out as i64], &dst_qz)?;
    Ok((qw_t, sc_t, qz_t))
}

/// Converts a GPTQ column-packed weight set (`gptq_qweight [K/8, N]` U32, `gptq_scales [K/G, N]`,
/// optional `gptq_qzeros [K/G, N/8]` U32 with optional v1 `+1` offset) into canonical N-major
/// inference layout (`[N, K/8]` U32, `[N, K/G]` F32, `Option<[N, ceil((K/G)/8)]>` U32).
pub fn repack_gptq_col_packed_to_n_major(
    ctx: &ComputeContext,
    gptq_qweight: &DenseTensor,
    gptq_scales: &DenseTensor,
    gptq_qzeros: Option<&DenseTensor>,
    group_size: usize,
    qzeros_v1_plus_one: bool,
) -> ComputeResult<(DenseTensor, DenseTensor, Option<DenseTensor>)> {
    ensure_contiguous!(ctx, gptq_qweight, gptq_scales);
    ensure_contiguous_opt!(ctx, gptq_qzeros);
    if gptq_qweight.rank() != 2 || gptq_scales.rank() != 2 {
        return Err(ComputeError::InvalidArgument(
            "repack_gptq_col_packed_to_n_major expects 2D qweight and scales",
        ));
    }
    if gptq_qweight.dtype() != ScalarDType::U32 {
        return Err(ComputeError::InvalidArgument(
            "repack_gptq_col_packed_to_n_major expects U32 qweight",
        ));
    }
    let k_words = gptq_qweight.dims()[0];
    let out_features = gptq_qweight.dims()[1];
    let in_features = k_words * 8;
    let num_groups = validate_group_int4_dims(in_features, group_size)?;
    if gptq_scales.dims()[0] != num_groups || gptq_scales.dims()[1] != out_features {
        return Err(ComputeError::InvalidArgument(
            "repack_gptq_col_packed_to_n_major scales shape mismatch",
        ));
    }

    let src_qw = gptq_qweight.to_u32_vec(ctx)?;
    let src_sc = gptq_scales.to_f32_vec(ctx)?;
    let mut dst_qw = vec![0u32; out_features * k_words];
    let mut dst_sc = vec![0.0f32; out_features * num_groups];

    for kw in 0..k_words {
        for n in 0..out_features {
            dst_qw[n * k_words + kw] = src_qw[kw * out_features + n];
        }
    }
    for g in 0..num_groups {
        for n in 0..out_features {
            dst_sc[n * num_groups + g] = src_sc[g * out_features + n];
        }
    }

    let dst_qz_t = match gptq_qzeros {
        Some(qz) => {
            if qz.rank() != 2 || qz.dtype() != ScalarDType::U32 {
                return Err(ComputeError::InvalidArgument(
                    "repack_gptq_col_packed_to_n_major qzeros must be 2D U32",
                ));
            }
            if out_features % 8 != 0
                || qz.dims()[0] != num_groups
                || qz.dims()[1] != out_features / 8
            {
                return Err(ComputeError::InvalidArgument(
                    "repack_gptq_col_packed_to_n_major qzeros shape mismatch",
                ));
            }
            let codec = GptqInt4Codec::new(group_size as u32, qzeros_v1_plus_one)
                .map_err(|_| ComputeError::InvalidArgument("invalid GPTQ group_size"))?;
            let src_qz = qz.to_u32_vec(ctx)?;
            let n_words = out_features / 8;
            let qz_words_out = num_groups.div_ceil(8);
            let mut dst_qz = vec![0u32; out_features * qz_words_out];
            for g in 0..num_groups {
                let gw = g >> 3;
                let g_shift = (g & 7) * 4;
                for nw in 0..n_words {
                    let nibs = GptqInt4Codec::unpack_word_seq(src_qz[g * n_words + nw]);
                    for (j, &nib) in nibs.iter().enumerate() {
                        let n = nw * 8 + j;
                        let z = codec.decode_zero_nibble(nib) as u32;
                        dst_qz[n * qz_words_out + gw] |= (z & 0x0F) << g_shift;
                    }
                }
            }
            Some(DenseTensor::from_u32_slice(
                ctx,
                &[out_features as i64, qz_words_out as i64],
                &dst_qz,
            )?)
        }
        None => None,
    };

    let qw_t = DenseTensor::from_u32_slice(ctx, &[out_features as i64, k_words as i64], &dst_qw)?;
    let sc_t = DenseTensor::from_f32_slice(ctx, &[out_features as i64, num_groups as i64], &dst_sc)?;
    Ok((qw_t, sc_t, dst_qz_t))
}

/// Dispatches load-time repacking from [`GroupInt4Layout`] to canonical N-major tensors.
pub fn repack_group_int4_to_canonical(
    ctx: &ComputeContext,
    layout: GroupInt4Layout,
    qweight: &DenseTensor,
    scales: &DenseTensor,
    qzeros: Option<&DenseTensor>,
    group_size: usize,
) -> ComputeResult<(DenseTensor, DenseTensor, Option<DenseTensor>)> {
    match layout {
        GroupInt4Layout::AwqRowMajorPacked => {
            let qz = qzeros.ok_or(ComputeError::InvalidArgument(
                "AwqRowMajorPacked layout requires qzeros tensor",
            ))?;
            let (qw, sc, qz_out) =
                repack_awq_k_major_to_n_major(ctx, qweight, scales, qz, group_size)?;
            Ok((qw, sc, Some(qz_out)))
        }
        GroupInt4Layout::GptqColPacked => {
            repack_gptq_col_packed_to_n_major(ctx, qweight, scales, qzeros, group_size, false)
        }
    }
}

/// Fused Group-INT4 Dequant-Linear (`y[..., N] = x[..., K] @ W_int4[N, K]^T (+ bias)`):
/// - `x`: `[..., K]` (`F32`, `BF16`, or `F16`, rank >= 2)
/// - `qweight_u32`: `[N, K / 8]` `U32` (canonical N-major LSB-first 4-bit nibbles along `K`)
/// - `scales`: `[N, K / group_size]` (`F32`, `BF16`, or `F16`)
/// - `qzeros_u32`: `Option<&DenseTensor>` of shape `[N, ceil((K / group_size) / 8)]` `U32`
///   (`None` uses symmetric zero-point `8`)
/// - `group_size`: group size along `K` (`>= 8`, multiple of `8`, divides `K`)
/// - `bias`: optional `[N]` (`F32`, `BF16`, or `F16`)
#[allow(clippy::too_many_arguments)]
pub fn quantized_linear_group_int4(
    ctx: &ComputeContext,
    x: &DenseTensor,
    qweight_u32: &DenseTensor,
    scales: &DenseTensor,
    qzeros_u32: Option<&DenseTensor>,
    group_size: usize,
    bias: Option<&DenseTensor>,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, x, qweight_u32, scales);
    ensure_contiguous_opt!(ctx, qzeros_u32, bias);

    let rank = x.rank();
    if rank < 2 {
        return Err(ComputeError::InvalidArgument(
            "quantized_linear_group_int4 expects rank >= 2 input [..., K]",
        ));
    }
    if !matches!(x.dtype(), ScalarDType::F32 | ScalarDType::BF16 | ScalarDType::F16) {
        return Err(ComputeError::InvalidArgument(
            "quantized_linear_group_int4 expects F32, BF16, or F16 input",
        ));
    }
    if qweight_u32.rank() != 2 || qweight_u32.dtype() != ScalarDType::U32 {
        return Err(ComputeError::InvalidArgument(
            "quantized_linear_group_int4 expects 2D U32 qweight_u32 [N, K/8]",
        ));
    }
    if scales.rank() != 2
        || !matches!(scales.dtype(), ScalarDType::F32 | ScalarDType::BF16 | ScalarDType::F16)
    {
        return Err(ComputeError::InvalidArgument(
            "quantized_linear_group_int4 expects 2D F32/BF16/F16 scales [N, K/group_size]",
        ));
    }

    let xd = x.dims();
    let in_features = xd[rank - 1];
    let num_groups = validate_group_int4_dims(in_features, group_size)?;
    let out_features = qweight_u32.dims()[0];
    if qweight_u32.dims()[1] != in_features / 8 {
        return Err(ComputeError::InvalidArgument(
            "quantized_linear_group_int4 qweight_u32 second dim must equal in_features / 8",
        ));
    }
    if scales.dims()[0] != out_features || scales.dims()[1] != num_groups {
        return Err(ComputeError::InvalidArgument(
            "quantized_linear_group_int4 scales shape must equal [out_features, in_features / group_size]",
        ));
    }
    if let Some(qz) = qzeros_u32 {
        let qz_words = num_groups.div_ceil(8);
        if qz.rank() != 2
            || qz.dtype() != ScalarDType::U32
            || qz.dims()[0] != out_features
            || qz.dims()[1] != qz_words
        {
            return Err(ComputeError::InvalidArgument(
                "quantized_linear_group_int4 qzeros_u32 must be 2D U32 [N, ceil(num_groups / 8)]",
            ));
        }
    }
    if let Some(b) = bias {
        if b.rank() != 1
            || b.dims()[0] != out_features
            || !matches!(b.dtype(), ScalarDType::F32 | ScalarDType::BF16 | ScalarDType::F16)
        {
            return Err(ComputeError::InvalidArgument(
                "quantized_linear_group_int4 bias must be 1D F32/BF16/F16 [out_features]",
            ));
        }
    }

    let mut out_dims: Vec<i64> = xd[..rank].iter().map(|&d| d as i64).collect();
    out_dims[rank - 1] = out_features as i64;
    let mut out = DenseTensor::allocate(ctx, &out_dims, x.dtype())?;

    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => {
            qcpu::cpu_quantized_linear_group_int4(
                x,
                qweight_u32,
                scales,
                qzeros_u32,
                group_size,
                bias,
                &mut out,
            )?;
        }
        DomainDispatchMode::NativeCuda => {
            qcuda::cuda_quantized_linear_group_int4(
                ctx,
                x,
                qweight_u32,
                scales,
                qzeros_u32,
                group_size,
                bias,
                &mut out,
            )?;
        }
        DomainDispatchMode::HostBridged => {
            let cpu = shared_cpu_bridge_ctx()?;
            let xh = x.to_device(ctx, &cpu)?;
            let qwh = qweight_u32.to_device(ctx, &cpu)?;
            let sch = scales.to_device(ctx, &cpu)?;
            let qzh = match qzeros_u32 {
                Some(qz) => Some(qz.to_device(ctx, &cpu)?),
                None => None,
            };
            let bh = match bias {
                Some(b) => Some(b.to_device(ctx, &cpu)?),
                None => None,
            };
            let yh = quantized_linear_group_int4(
                &cpu,
                &xh,
                &qwh,
                &sch,
                qzh.as_ref(),
                group_size,
                bh.as_ref(),
            )?;
            return yh.to_device(&cpu, ctx);
        }
    }
    Ok(out)
}
