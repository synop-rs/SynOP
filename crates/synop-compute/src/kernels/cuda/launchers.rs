//! Host launchers for L1 CUDA NVRTC and cuBLASLt Tensor Core kernels.

use synop_dtype::ScalarDType;
use synop_hal::{DeviceBuffer, KernelArgs, KernelSpec, LaunchGrid};

use crate::tensor::{ComputeContext, ComputeError, ComputeResult, DenseTensor};

use super::cuda_src::l1_kernel_source_for;

fn compile_cuda_fn(
    ctx: &ComputeContext,
    entry: &'static str,
) -> ComputeResult<std::sync::Arc<dyn synop_hal::CompiledKernel>> {
    ctx.get_or_compile_source(
        entry,
        entry,
        KernelSpec::FMT_CUDA_NVRTC_SRC,
        l1_kernel_source_for(entry),
    )
}

pub fn cuda_rmsnorm_f32(
    ctx: &ComputeContext,
    x: &DenseTensor,
    weight: &DenseTensor,
    eps: f32,
    out: &mut DenseTensor,
    rstd_out: Option<&mut DenseTensor>,
) -> ComputeResult<()> {
    let hidden = x.dims()[x.rank() - 1];
    let rows = x.numel() / hidden;
    let entry = if x.dtype() == ScalarDType::BF16 && weight.dtype() == ScalarDType::BF16 {
        "synop_rmsnorm_bf16"
    } else {
        "synop_rmsnorm_f32"
    };
    let kern = compile_cuda_fn(ctx, entry)?;
    let (rstd_buf, has_rstd): (&dyn DeviceBuffer, u64) = match rstd_out {
        Some(rt) => (rt.buffer(), 1),
        None => (out.buffer(), 0),
    };
    let bufs: [&dyn DeviceBuffer; 4] = [x.buffer(), weight.buffer(), out.buffer(), rstd_buf];
    let scalars = [
        rows as u64,
        hidden as u64,
        eps.to_bits() as u64,
        has_rstd,
    ];
    let args = KernelArgs::new(LaunchGrid::new_1d(rows as u32, 256), &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

/// Fused 1-launch QKV split + head transpose: `qkv[B*S, 3*H*D]` -> `(Q, K, V)` each `[B, H, S, D]`.
pub fn cuda_qkv_split_transpose(
    ctx: &ComputeContext,
    qkv: &DenseTensor,
    b: usize,
    s: usize,
    h: usize,
    d: usize,
) -> ComputeResult<(DenseTensor, DenseTensor, DenseTensor)> {
    let dt = qkv.dtype();
    let entry = match dt.byte_size() {
        2 => "synop_qkv_split_transpose_u16",
        4 => "synop_qkv_split_transpose_f32",
        _ => {
            return Err(ComputeError::InvalidArgument(
                "cuda_qkv_split_transpose supports 2-byte (BF16/F16) or 4-byte (F32) tensors",
            ));
        }
    };
    let shape = [b as i64, h as i64, s as i64, d as i64];
    let q = DenseTensor::allocate(ctx, &shape, dt)?;
    let k = DenseTensor::allocate(ctx, &shape, dt)?;
    let v = DenseTensor::allocate(ctx, &shape, dt)?;
    let kern = compile_cuda_fn(ctx, entry)?;
    let total = b * h * s * d;
    let bufs: [&dyn DeviceBuffer; 4] = [qkv.buffer(), q.buffer(), k.buffer(), v.buffer()];
    let scalars = [b as u64, s as u64, h as u64, d as u64];
    let args = KernelArgs::new(LaunchGrid::new_1d(total.div_ceil(256) as u32, 256), &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok((q, k, v))
}

pub fn cuda_rope_f32(
    ctx: &ComputeContext,
    x: &DenseTensor,
    theta: f32,
    pos_offset: usize,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let dims = x.dims();
    let (b, h, s, d) = (dims[0], dims[1], dims[2], dims[3]);
    if d % 2 != 0 {
        return Err(ComputeError::InvalidArgument("RoPE head_dim must be even"));
    }
    let total_vecs = b * h * s;
    let total_pairs = total_vecs * (d / 2);
    let kern = compile_cuda_fn(ctx, "synop_rope_f32")?;
    let bufs: [&dyn DeviceBuffer; 2] = [x.buffer(), out.buffer()];
    let scalars = [
        total_vecs as u64,
        s as u64,
        d as u64,
        theta.to_bits() as u64,
        pos_offset as u64,
    ];
    let grid = total_pairs.div_ceil(256) as u32;
    let args = KernelArgs::new(LaunchGrid::new_1d(grid, 256), &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

pub fn cuda_softmax_f32(
    ctx: &ComputeContext,
    x: &DenseTensor,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let cols = x.dims()[x.rank() - 1];
    let rows = x.numel() / cols;
    let kern = compile_cuda_fn(ctx, "synop_softmax_f32")?;
    let bufs: [&dyn DeviceBuffer; 2] = [x.buffer(), out.buffer()];
    let scalars = [rows as u64, cols as u64];
    let args = KernelArgs::new(LaunchGrid::new_1d(rows as u32, 256), &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

pub fn cuda_swiglu_f32(
    ctx: &ComputeContext,
    gate: &DenseTensor,
    up: &DenseTensor,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let n = gate.numel();
    let kern = compile_cuda_fn(ctx, "synop_swiglu_f32")?;
    let bufs: [&dyn DeviceBuffer; 3] = [gate.buffer(), up.buffer(), out.buffer()];
    let scalars = [n as u64];
    let grid = n.div_ceil(256) as u32;
    let args = KernelArgs::new(LaunchGrid::new_1d(grid, 256), &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

pub fn cuda_add_f32(
    ctx: &ComputeContext,
    a: &DenseTensor,
    b: &DenseTensor,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let n = a.numel();
    let kern = compile_cuda_fn(ctx, "synop_add_f32")?;
    let bufs: [&dyn DeviceBuffer; 3] = [a.buffer(), b.buffer(), out.buffer()];
    let scalars = [n as u64];
    let grid = n.div_ceil(256) as u32;
    let args = KernelArgs::new(LaunchGrid::new_1d(grid, 256), &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

/// GPU MatMul powered by `cuBLASLt` (`libcublasLt.so.12`).
/// Supports 2D `[M, K] x [K, N]` and Transformer linear `[B..., M, K] x [K, N]` (or transposed `[N, K]`).
pub fn cuda_matmul_f32(
    ctx: &ComputeContext,
    a: &DenseTensor,
    b: &DenseTensor,
    transpose_b: bool,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let blas = ctx
        .cuda_blas()
        .ok_or(ComputeError::InvalidArgument("cuBLASLt unavailable on CUDA context"))?;
    let ra = a.rank();
    let rb = b.rank();
    let ad = a.dims();
    let bd = b.dims();
    let k = ad[ra - 1];
    let n = if transpose_b { bd[rb - 2] } else { bd[rb - 1] };
    if rb != 2 {
        return Err(ComputeError::InvalidArgument(
            "cuda_matmul_f32 currently requires 2D weight B (flattened batch M*B x K supported)",
        ));
    }
    let m_total = a.numel() / k;
    blas.gemm_row_major(
        ctx.stream().as_ref(),
        m_total,
        n,
        k,
        ScalarDType::F32,
        ScalarDType::F32,
        ScalarDType::F32,
        transpose_b,
        false, // strict IEEE FP32 so CPU & GPU match to < 1e-4
        1.0,
        a.buffer(),
        b.buffer(),
        0.0,
        out.buffer(),
        None,
        None,
    )?;
    Ok(())
}

/// Fused GPU FlashAttention Online-Softmax SDPA with zero-copy GQA, zero-copy KV-Cache striding,
/// bottom-right causal mask for chunked prefill & decode, and FP32 `ln` LSE.
#[allow(clippy::too_many_arguments)]
/// Declarative SDPA algorithm selection (separates dispatch policy from kernel execution).
/// Structured across Ampere (FA2), Hopper/Ada (FA3 FP8), and Blackwell (FA4 SM100/120).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SdpaAlgorithm {
    /// Fused single-kernel FlashAttention-2/4 BF16 Warp-MMA (`mma.sync.m16n8k16.bf16`, 2-stage `cp.async`).
    FlashMmaBf16,
    /// Fused single-kernel FlashAttention-2/4 F16 Warp-MMA (`mma.sync.m16n8k16.f16`, 2-stage `cp.async`).
    FlashMmaF16,
    /// FlashAttention-3 / Blackwell FA4 FP8 E4M3FN Attention (SM 89+ Ada / SM 90+ Hopper / SM 100/120 Blackwell).
    FlashAttn3Fp8,
    /// Causal Q-block tiled BLAS GEMM: skips upper-triangle masked KV tiles (~44% less FLOPs)
    /// while dynamically batching multiple heads inside L2-resident scratch.
    BlasCausalTiled,
    /// Hardware BLAS GEMM (`Q@K^T -> masked softmax -> P@V`) reusing an L2-capped score scratch.
    BlasChunked,
    /// Single-pass TF32 Tensor-Core FlashAttention-2 (`mma.sync.m16n8k8.tf32`, SM80..SM120, 0-scratch).
    FlashMmaTf32,
    /// Single-pass shared-memory tiled IEEE-754 F32 FlashAttention-2 (D=64, 0-byte HBM score scratch).
    FlashTiledF32,
    /// Low-latency warp-cooperative Flash SDPA (optimal for decode / long sequences `> 2048`).
    WarpFlash,
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn select_sdpa_algorithm(
    ctx: &ComputeContext,
    io_dtype: ScalarDType,
    s_q: usize,
    valid_kv_len: usize,
    kv_stride: usize,
    head_dim: usize,
    is_causal: bool,
    gqa: usize,
) -> SdpaAlgorithm {
    let sm = ctx.device().capabilities().arch_profile().sm_arch;
    if head_dim > 0 && head_dim <= 256 && head_dim % 8 == 0 && sm >= 80 {
        if io_dtype == ScalarDType::BF16 {
            return SdpaAlgorithm::FlashMmaBf16;
        }
        if io_dtype == ScalarDType::F16 {
            return SdpaAlgorithm::FlashMmaF16;
        }
        if io_dtype == ScalarDType::F8E4M3FN && sm >= 89 {
            return SdpaAlgorithm::FlashAttn3Fp8;
        }
    }
    if io_dtype == ScalarDType::F32 && head_dim == 64 && s_q >= 64 && valid_kv_len >= 64 {
        if sm >= 80 && ctx.allow_tf32() {
            return SdpaAlgorithm::FlashMmaTf32;
        }
        if valid_kv_len > 2048 {
            return SdpaAlgorithm::FlashTiledF32;
        }
    }
    let use_blas_shape = (s_q >= 64 && valid_kv_len >= 64)
        || (!is_causal && s_q.max(valid_kv_len) >= 128 && s_q.saturating_mul(valid_kv_len) >= 4096);
    if use_blas_shape
        && valid_kv_len <= 2048
        && valid_kv_len == kv_stride
        && ctx.blas_epilogue_service().is_some()
    {
        if is_causal && gqa == 1 && s_q >= 256 {
            SdpaAlgorithm::BlasCausalTiled
        } else {
            SdpaAlgorithm::BlasChunked
        }
    } else {
        SdpaAlgorithm::WarpFlash
    }
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_flash_sdpa_f32_strided(
    ctx: &ComputeContext,
    q: &DenseTensor,
    k: &DenseTensor,
    v: &DenseTensor,
    valid_kv_len: usize,
    is_causal: bool,
    scale: f32,
    out: &mut DenseTensor,
    lse_out: Option<&mut DenseTensor>,
) -> ComputeResult<()> {
    let qd = q.dims();
    let kd = k.dims();
    let (b, h_q, s_q, d) = (qd[0], qd[1], qd[2], qd[3]);
    let (h_kv, kv_stride) = (kd[1], kd[2]);
    if b == 0 || h_q == 0 || s_q == 0 || valid_kv_len == 0 || d == 0 {
        return Ok(());
    }
    if valid_kv_len > kv_stride {
        return Err(ComputeError::InvalidArgument("valid_kv_len exceeds KV cache stride"));
    }
    if d > 256 {
        return Err(ComputeError::InvalidArgument(
            "cuda_flash_sdpa_f32 supports head_dim <= 256",
        ));
    }

    let io_dtype = q.dtype();
    let is_bf16 = io_dtype == ScalarDType::BF16;
    let elem_bytes = if is_bf16 { 2usize } else { 4usize };
    let gqa = h_q / h_kv;
    let algo = select_sdpa_algorithm(ctx, io_dtype, s_q, valid_kv_len, kv_stride, d, is_causal, gqa);

    if algo == SdpaAlgorithm::FlashMmaBf16
        || algo == SdpaAlgorithm::FlashMmaF16
        || algo == SdpaAlgorithm::FlashAttn3Fp8
    {
        let mode_id: u8 = match algo {
            SdpaAlgorithm::FlashMmaBf16 => 0,
            SdpaAlgorithm::FlashMmaF16 => 1,
            _ => 2,
        };
        let (entry, fwd_smem_bytes): (&str, u32) = match (mode_id, d) {
            (0, 32) => ("synop_fa2_mma_bf16_d32_fwd", 10_240),
            (0, 1..=31) => ("synop_fa2_mma_bf16_d32_pad_fwd", 10_240),
            (0, 64) => ("synop_fa2_mma_bf16_d64_fwd", 18_432),
            (0, 33..=63) => ("synop_fa2_mma_bf16_d64_pad_fwd", 18_432),
            (0, 96) => ("synop_fa2_mma_bf16_d96_fwd", 26_624),
            (0, 65..=95) => ("synop_fa2_mma_bf16_d96_pad_fwd", 26_624),
            (0, 128) => ("synop_fa2_mma_bf16_d128_fwd", 34_816),
            (0, 97..=127) => ("synop_fa2_mma_bf16_d128_pad_fwd", 34_816),
            (0, 256) => ("synop_fa2_mma_bf16_d256_fwd", 33_792),
            (0, _) => ("synop_fa2_mma_bf16_d256_pad_fwd", 33_792),
            (1, 32) => ("synop_fa2_mma_f16_d32_fwd", 10_240),
            (1, 1..=31) => ("synop_fa2_mma_f16_d32_pad_fwd", 10_240),
            (1, 64) => ("synop_fa2_mma_f16_d64_fwd", 18_432),
            (1, 33..=63) => ("synop_fa2_mma_f16_d64_pad_fwd", 18_432),
            (1, 96) => ("synop_fa2_mma_f16_d96_fwd", 26_624),
            (1, 65..=95) => ("synop_fa2_mma_f16_d96_pad_fwd", 26_624),
            (1, 128) => ("synop_fa2_mma_f16_d128_fwd", 34_816),
            (1, 97..=127) => ("synop_fa2_mma_f16_d128_pad_fwd", 34_816),
            (1, 256) => ("synop_fa2_mma_f16_d256_fwd", 33_792),
            (1, _) => ("synop_fa2_mma_f16_d256_pad_fwd", 33_792),
            (_, 32) => ("synop_fa3_e4m3_tc_d32_fwd", 8_192),
            (_, 1..=31) => ("synop_fa3_mma_fp8_d32_pad_fwd", 10_240),
            (_, 64) => ("synop_fa3_e4m3_tc_d64_fwd", 12_288),
            (_, 33..=63) => ("synop_fa3_mma_fp8_d64_pad_fwd", 18_432),
            (_, 96) => ("synop_fa3_e4m3_tc_d96_fwd", 16_384),
            (_, 65..=95) => ("synop_fa3_mma_fp8_d96_pad_fwd", 26_624),
            (_, 128) => ("synop_fa3_e4m3_tc_d128_fwd", 20_480),
            (_, 97..=127) => ("synop_fa3_mma_fp8_d128_pad_fwd", 34_816),
            (_, 256) => ("synop_fa3_e4m3_tc_d256_fwd", 36_864),
            (_, _) => ("synop_fa3_mma_fp8_d256_pad_fwd", 33_792),
        };
        let sm_arch = ctx.device().capabilities().arch_profile().sm_arch;
        let blocks_br64 = (b * h_q) * s_q.div_ceil(64);
        // FlashDecoding Split-KV on high-SM GPUs (A100 SM80 108 SMs / Ada SM89 128..142 SMs / H100 SM90 132 SMs / B200 SM100 148 SMs):
        // When Q blocks under-utilize the GPU and KV length >= 512, split KV into 4..8 chunks
        // to cut serial loop iterations and saturate all SMs!
        if (sm_arch == 80 || sm_arch >= 89) && d == 64 && mode_id <= 1 && blocks_br64 < 128 && valid_kv_len >= 512 {
            let num_splits: usize = if blocks_br64 <= 32 { 8 } else { 4 };
            let split_entry = if mode_id == 0 {
                "synop_fa2_mma_bf16_d64_splitkv_fwd"
            } else {
                "synop_fa2_mma_f16_d64_splitkv_fwd"
            };
            let k_split = compile_cuda_fn(ctx, split_entry)?;
            let k_comb = compile_cuda_fn(ctx, "synop_fa2_splitkv_combine_fwd")?;
            let bh_total = b * h_q;
            let o_part = DenseTensor::allocate(
                ctx,
                &[(bh_total * num_splits * s_q * d) as i64],
                io_dtype,
            )?;
            let lse_part = DenseTensor::allocate(
                ctx,
                &[(bh_total * num_splits * s_q) as i64],
                ScalarDType::F32,
            )?;
            let bufs_sp: [&dyn DeviceBuffer; 5] = [
                q.buffer(),
                k.buffer(),
                v.buffer(),
                o_part.buffer(),
                lse_part.buffer(),
            ];
            let scalars_sp = [
                b as u64,
                h_q as u64,
                h_kv as u64,
                s_q as u64,
                kv_stride as u64,
                valid_kv_len as u64,
                if is_causal { 1u64 } else { 0u64 },
                1u64,
                scale.to_bits() as u64,
                d as u64,
                num_splits as u64,
            ];
            let grid_sp = LaunchGrid::new_3d(
                [s_q.div_ceil(64) as u32, bh_total as u32, num_splits as u32],
                [128, 1, 1],
                fwd_smem_bytes,
            );
            ctx.device().launch(
                ctx.stream().as_ref(),
                k_split.as_ref(),
                &KernelArgs::new(grid_sp, &bufs_sp, &scalars_sp),
                &ctx.exec_ctx(),
            )?;
            let (lse_buf, has_lse): (&dyn DeviceBuffer, u64) = match lse_out {
                Some(lt) => (lt.buffer(), 1),
                None => (out.buffer(), 0),
            };
            let bufs_cb: [&dyn DeviceBuffer; 4] = [
                o_part.buffer(),
                lse_part.buffer(),
                out.buffer(),
                lse_buf,
            ];
            let scalars_cb = [
                bh_total as u64,
                s_q as u64,
                d as u64,
                num_splits as u64,
                has_lse,
                u64::from(mode_id == 1),
            ];
            ctx.device().launch(
                ctx.stream().as_ref(),
                k_comb.as_ref(),
                &KernelArgs::new(
                    LaunchGrid::new_1d((bh_total * s_q) as u32, (d / 2) as u32),
                    &bufs_cb,
                    &scalars_cb,
                ),
                &ctx.exec_ctx(),
            )?;
            return Ok(());
        }
        let kern = compile_cuda_fn(ctx, entry)?;
        let (lse_buf, has_lse): (&dyn DeviceBuffer, u64) = match lse_out {
            Some(lt) => (lt.buffer(), 1),
            None => (out.buffer(), 0),
        };
        let bufs: [&dyn DeviceBuffer; 5] = [
            q.buffer(),
            k.buffer(),
            v.buffer(),
            out.buffer(),
            lse_buf,
        ];
        let scalars = [
            b as u64,
            h_q as u64,
            h_kv as u64,
            s_q as u64,
            kv_stride as u64,
            valid_kv_len as u64,
            if is_causal { 1u64 } else { 0u64 },
            has_lse,
            scale.to_bits() as u64,
            d as u64,
        ];
        let grid = LaunchGrid::new_3d(
            [s_q.div_ceil(64) as u32, (b * h_q) as u32, 1],
            [128, 1, 1],
            fwd_smem_bytes,
        );
        let args = KernelArgs::new(grid, &bufs, &scalars);
        ctx.device().launch(
            ctx.stream().as_ref(),
            kern.as_ref(),
            &args,
            &ctx.exec_ctx(),
        )?;
        return Ok(());
    }

    if algo == SdpaAlgorithm::FlashMmaTf32 || algo == SdpaAlgorithm::FlashTiledF32 {
        let is_tf32 = algo == SdpaAlgorithm::FlashMmaTf32;
        let kern = compile_cuda_fn(
            ctx,
            if is_tf32 {
                "synop_fa2_tf32_d64_fwd"
            } else {
                "synop_fa2_f32_d64_fwd"
            },
        )?;
        let (lse_buf, has_lse): (&dyn DeviceBuffer, u64) = match lse_out {
            Some(lt) => (lt.buffer(), 1),
            None => (out.buffer(), 0),
        };
        let bufs: [&dyn DeviceBuffer; 5] = [
            q.buffer(),
            k.buffer(),
            v.buffer(),
            out.buffer(),
            lse_buf,
        ];
        let scalars = [
            b as u64,
            h_q as u64,
            h_kv as u64,
            s_q as u64,
            kv_stride as u64,
            valid_kv_len as u64,
            if is_causal { 1u64 } else { 0u64 },
            has_lse,
            scale.to_bits() as u64,
        ];
        let q_tile = if is_tf32 { 64 } else { 32 };
        let grid = LaunchGrid::new_3d(
            [s_q.div_ceil(q_tile) as u32, (b * h_q) as u32, 1],
            [128, 1, 1],
            0,
        );
        let args = KernelArgs::new(grid, &bufs, &scalars);
        ctx.device().launch(
            ctx.stream().as_ref(),
            kern.as_ref(),
            &args,
            &ctx.exec_ctx(),
        )?;
        return Ok(());
    }

    if algo == SdpaAlgorithm::BlasCausalTiled && (io_dtype == ScalarDType::F32 || is_bf16) {
        let blas = ctx
            .blas_epilogue_service()
            .expect("selected BlasCausalTiled requires BlasEpilogueService");
        let s_kv = valid_kv_len;
        let total_heads = b * h_q;
        let block_q = 256usize;
        // Cap scratch pool to min(16 MiB, actual needed) so small causal shapes avoid excess allocation
        let max_s_elems = (16 * 1024 * 1024 / 4).min(total_heads * block_q * s_kv).max(block_q * s_kv);
        let s_buf = DenseTensor::allocate(ctx, &[max_s_elems as i64], ScalarDType::F32)?;
        let p_bf16_buf = if is_bf16 {
            Some(DenseTensor::allocate(ctx, &[max_s_elems as i64], ScalarDType::BF16)?)
        } else {
            None
        };
        let k_sm = compile_cuda_fn(
            ctx,
            if is_bf16 {
                "synop_sdpa_masked_softmax_f32_to_bf16"
            } else {
                "synop_sdpa_masked_softmax_f32"
            },
        )?;
        let (lse_buf, has_lse): (&dyn DeviceBuffer, u64) = match lse_out {
            Some(lt) => (lt.buffer(), 1),
            None => (out.buffer(), 0),
        };
        let causal_offset = s_kv.saturating_sub(s_q);
        let q_head_elems = s_q * d;
        let kv_head_elems = kv_stride * d;
        let allow_tf32 = ctx.exec_ctx().allow_tf32();

        let mut q_start = 0usize;
        while q_start < s_q {
            let q_len = (s_q - q_start).min(block_q);
            let k_end = (causal_offset + q_start + q_len).min(s_kv);
            if k_end == 0 {
                q_start += q_len;
                continue;
            }
            let block_score_elems = q_len * k_end;
            let block_max_chunk = (max_s_elems / block_score_elems).clamp(1, total_heads);

            let mut bh = 0usize;
            while bh < total_heads {
                let chunk = (total_heads - bh).min(block_max_chunk);
                let q_byte_off = (bh * q_head_elems + q_start * d) * elem_bytes;
                let q_byte_len = ((chunk - 1) * q_head_elems + q_len * d) * elem_bytes;
                let kv_byte_off = (bh * kv_head_elems) * elem_bytes;
                let kv_byte_len = ((chunk - 1) * kv_head_elems + k_end * d) * elem_bytes;

                let q_view = synop_hal::SubBufferView::from_buffer(q.buffer(), q_byte_off, q_byte_len)?;
                let k_view = synop_hal::SubBufferView::from_buffer(k.buffer(), kv_byte_off, kv_byte_len)?;
                let v_view = synop_hal::SubBufferView::from_buffer(v.buffer(), kv_byte_off, kv_byte_len)?;
                let o_view = synop_hal::SubBufferView::from_buffer(out.buffer(), q_byte_off, q_byte_len)?;
                let s_view = synop_hal::SubBufferView::from_buffer(
                    s_buf.buffer(),
                    0,
                    chunk * block_score_elems * 4,
                )?;

                // 1. Batched S[chunk, q_len, k_end] (F32) = scale * Q @ K^T (F32 or BF16 Tensor Cores!)
                blas.gemm_strided_batched(
                    ctx.stream().as_ref(),
                    chunk,
                    q_len,
                    k_end,
                    d,
                    io_dtype,
                    io_dtype,
                    ScalarDType::F32,
                    false,
                    true,
                    allow_tf32,
                    scale,
                    &q_view,
                    q_head_elems,
                    &k_view,
                    kv_head_elems,
                    0.0,
                    &s_view,
                    block_score_elems,
                )?;

                // 2. Single-launch batched causal masked softmax + strided LSE over `chunk * q_len` rows
                let sm_scalars = [
                    q_len as u64,
                    k_end as u64,
                    (causal_offset + q_start) as u64,
                    1u64,
                    has_lse,
                    (bh * s_q + q_start) as u64,
                    chunk as u64,
                    s_q as u64,
                ];
                if let Some(ref pb) = p_bf16_buf {
                    let p_view = synop_hal::SubBufferView::from_buffer(
                        pb.buffer(),
                        0,
                        chunk * block_score_elems * 2,
                    )?;
                    let sm_bufs: [&dyn DeviceBuffer; 3] = [&s_view, &p_view, lse_buf];
                    let sm_args = KernelArgs::new(
                        LaunchGrid::new_1d((chunk * q_len) as u32, 256),
                        &sm_bufs,
                        &sm_scalars,
                    );
                    ctx.device().launch(
                        ctx.stream().as_ref(),
                        k_sm.as_ref(),
                        &sm_args,
                        &ctx.exec_ctx(),
                    )?;

                    // 3. Batched O (BF16) = P (BF16) @ V (BF16) on 48+ TFLOPS BF16 Tensor Cores!
                    blas.gemm_strided_batched(
                        ctx.stream().as_ref(),
                        chunk,
                        q_len,
                        d,
                        k_end,
                        ScalarDType::BF16,
                        ScalarDType::BF16,
                        ScalarDType::BF16,
                        false,
                        false,
                        allow_tf32,
                        1.0,
                        &p_view,
                        block_score_elems,
                        &v_view,
                        kv_head_elems,
                        0.0,
                        &o_view,
                        q_head_elems,
                    )?;
                } else {
                    let sm_bufs: [&dyn DeviceBuffer; 2] = [&s_view, lse_buf];
                    let sm_args = KernelArgs::new(
                        LaunchGrid::new_1d((chunk * q_len) as u32, 256),
                        &sm_bufs,
                        &sm_scalars,
                    );
                    ctx.device().launch(
                        ctx.stream().as_ref(),
                        k_sm.as_ref(),
                        &sm_args,
                        &ctx.exec_ctx(),
                    )?;

                    // 3. Batched O (F32) = P (F32) @ V (F32)
                    blas.gemm_strided_batched(
                        ctx.stream().as_ref(),
                        chunk,
                        q_len,
                        d,
                        k_end,
                        ScalarDType::F32,
                        ScalarDType::F32,
                        ScalarDType::F32,
                        false,
                        false,
                        allow_tf32,
                        1.0,
                        &s_view,
                        block_score_elems,
                        &v_view,
                        kv_head_elems,
                        0.0,
                        &o_view,
                        q_head_elems,
                    )?;
                }

                bh += chunk;
            }
            q_start += q_len;
        }
        return Ok(());
    }

    if algo == SdpaAlgorithm::BlasChunked && io_dtype == ScalarDType::F32 {
        let blas = ctx
            .blas_epilogue_service()
            .expect("selected BlasChunked requires BlasEpilogueService");
        let s_kv = valid_kv_len;
        let total_heads = b * h_q;
        // Cap scratch score buffer to <= 16 MiB (L2-cache resident) while batching heads per cuBLASLt call!
        let head_score_bytes = (s_q * s_kv * 4).max(1);
        let max_chunk = if gqa == 1 {
            (16 * 1024 * 1024 / head_score_bytes).clamp(1, total_heads)
        } else {
            1
        };
        let s_buf = DenseTensor::allocate(
            ctx,
            &[max_chunk as i64, s_q as i64, s_kv as i64],
            ScalarDType::F32,
        )?;
        let use_warp_sm = s_kv <= 64;
        let k_sm = compile_cuda_fn(
            ctx,
            if use_warp_sm {
                "synop_sdpa_masked_softmax_warp_f32"
            } else {
                "synop_sdpa_masked_softmax_f32"
            },
        )?;
        let (lse_buf, has_lse): (&dyn DeviceBuffer, u64) = match lse_out {
            Some(lt) => (lt.buffer(), 1),
            None => (out.buffer(), 0),
        };
        let causal_offset = s_kv.saturating_sub(s_q) as u64;
        let q_head_elems = s_q * d;
        let kv_head_elems = kv_stride * d;
        let score_head_elems = s_q * s_kv;

        let mut bh = 0usize;
        while bh < total_heads {
            let chunk = (total_heads - bh).min(max_chunk);
            let bi = bh / h_q;
            let hq = bh % h_q;
            let bh_kv = bi * h_kv + (hq / gqa);
            let q_view = synop_hal::SubBufferView::from_buffer(
                q.buffer(),
                bh * q_head_elems * 4,
                chunk * q_head_elems * 4,
            )?;
            let k_view = synop_hal::SubBufferView::from_buffer(
                k.buffer(),
                bh_kv * kv_head_elems * 4,
                chunk * kv_head_elems * 4,
            )?;
            let v_view = synop_hal::SubBufferView::from_buffer(
                v.buffer(),
                bh_kv * kv_head_elems * 4,
                chunk * kv_head_elems * 4,
            )?;
            let o_view = synop_hal::SubBufferView::from_buffer(
                out.buffer(),
                bh * q_head_elems * 4,
                chunk * q_head_elems * 4,
            )?;
            let s_view = synop_hal::SubBufferView::from_buffer(
                s_buf.buffer(),
                0,
                chunk * score_head_elems * 4,
            )?;

            // 1. Batched S[chunk, s_q, s_kv] = scale * Q[chunk, s_q, d] @ K[chunk, s_kv, d]^T
            blas.gemm_strided_batched(
                ctx.stream().as_ref(),
                chunk,
                s_q,
                s_kv,
                d,
                ScalarDType::F32,
                ScalarDType::F32,
                ScalarDType::F32,
                false,
                true,
                ctx.exec_ctx().allow_tf32(),
                scale,
                &q_view,
                q_head_elems,
                &k_view,
                kv_head_elems,
                0.0,
                &s_view,
                score_head_elems,
            )?;

            // 2. Single-launch batched causal masked softmax + LSE over `chunk * s_q` rows
            let sm_bufs: [&dyn DeviceBuffer; 2] = [&s_view, lse_buf];
            let sm_scalars = [
                s_q as u64,
                s_kv as u64,
                causal_offset,
                if is_causal { 1 } else { 0 },
                has_lse,
                (bh * s_q) as u64,
                chunk as u64,
                s_q as u64,
            ];
            let sm_grid = if use_warp_sm {
                let mut g = LaunchGrid::new_1d(1, 1);
                g.grid = [(chunk * s_q).div_ceil(8) as u32, 1, 1];
                g.block = [32, 8, 1];
                g
            } else {
                LaunchGrid::new_1d((chunk * s_q) as u32, 256)
            };
            let sm_args = KernelArgs::new(
                sm_grid,
                &sm_bufs,
                &sm_scalars,
            );
            ctx.device().launch(
                ctx.stream().as_ref(),
                k_sm.as_ref(),
                &sm_args,
                &ctx.exec_ctx(),
            )?;

            // 3. Batched O[chunk, s_q, d] = P[chunk, s_q, s_kv] @ V[chunk, s_kv, d]
            blas.gemm_strided_batched(
                ctx.stream().as_ref(),
                chunk,
                s_q,
                d,
                s_kv,
                ScalarDType::F32,
                ScalarDType::F32,
                ScalarDType::F32,
                false,
                false,
                ctx.exec_ctx().allow_tf32(),
                1.0,
                &s_view,
                score_head_elems,
                &v_view,
                kv_head_elems,
                0.0,
                &o_view,
                q_head_elems,
            )?;

            bh += chunk;
        }
        return Ok(());
    }

    // Safe dtype fallback: if a non-F32 tensor (e.g. BF16 with d != 64/128 or F16) reaches
    // the F32-only WarpFlash / BlasChunked path, cast to F32, execute safely, and cast back.
    if io_dtype != ScalarDType::F32 {
        let q32 = q.cast(ctx, ScalarDType::F32)?;
        let k32 = k.cast(ctx, ScalarDType::F32)?;
        let v32 = v.cast(ctx, ScalarDType::F32)?;
        let out_shape: Vec<i64> = out.dims()[..out.rank()].iter().map(|&x| x as i64).collect();
        let mut o32 = DenseTensor::allocate(ctx, &out_shape, ScalarDType::F32)?;
        cuda_flash_sdpa_f32_strided(
            ctx,
            &q32,
            &k32,
            &v32,
            valid_kv_len,
            is_causal,
            scale,
            &mut o32,
            lse_out,
        )?;
        *out = o32.cast(ctx, io_dtype)?;
        return Ok(());
    }

    let (lse_buf, has_lse): (&dyn DeviceBuffer, u64) = match lse_out {
        Some(lt) => (lt.buffer(), 1),
        None => (out.buffer(), 0),
    };
    let bufs: [&dyn DeviceBuffer; 5] = [
        q.buffer(),
        k.buffer(),
        v.buffer(),
        out.buffer(),
        lse_buf,
    ];
    let scalars = [
        b as u64,
        h_q as u64,
        h_kv as u64,
        s_q as u64,
        valid_kv_len as u64,
        kv_stride as u64,
        d as u64,
        scale.to_bits() as u64,
        if is_causal { 1 } else { 0 },
        has_lse,
    ];
    let kern = compile_cuda_fn(ctx, "synop_flash_sdpa_f32")?;
    let total_rows = (b * h_q * s_q) as u32;
    let args = KernelArgs::new(LaunchGrid::new_1d(total_rows, 32), &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}


pub fn cuda_transpose_12_f32(
    ctx: &ComputeContext,
    x: &DenseTensor,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let d = x.dims();
    let (b, d1, d2, d3) = (d[0], d[1], d[2], d[3]);
    let kern = compile_cuda_fn(ctx, "synop_transpose_12_f32")?;
    let bufs: [&dyn DeviceBuffer; 2] = [x.buffer(), out.buffer()];
    let scalars = [b as u64, d1 as u64, d2 as u64, d3 as u64];
    let grid = x.numel().div_ceil(256) as u32;
    let args = KernelArgs::new(LaunchGrid::new_1d(grid, 256), &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}


pub fn cuda_cast_f32_to_bf16(
    ctx: &ComputeContext,
    src: &DenseTensor,
    dst: &mut DenseTensor,
) -> ComputeResult<()> {
    let kern = compile_cuda_fn(ctx, "synop_f32_to_bf16")?;
    let bufs: [&dyn DeviceBuffer; 2] = [src.buffer(), dst.buffer()];
    let scalars = [src.numel() as u64];
    let grid = src.numel().div_ceil(256) as u32;
    let args = KernelArgs::new(LaunchGrid::new_1d(grid, 256), &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

pub fn cuda_cast_bf16_to_f32(
    ctx: &ComputeContext,
    src: &DenseTensor,
    dst: &mut DenseTensor,
) -> ComputeResult<()> {
    let kern = compile_cuda_fn(ctx, "synop_bf16_to_f32")?;
    let bufs: [&dyn DeviceBuffer; 2] = [src.buffer(), dst.buffer()];
    let scalars = [src.numel() as u64];
    let grid = src.numel().div_ceil(256) as u32;
    let args = KernelArgs::new(LaunchGrid::new_1d(grid, 256), &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

/// General GPU MatMul:
/// - 2D/Linear (`b.rank() == 2 && !transpose_a`): uses `cuBLASLt` Tensor Core (`F32` & `BF16`!).
/// - 3D/4D batched or `transpose_a == true`: uses tiled 16×16 shared-mem `synop_bmm_f32` kernel!
pub fn cuda_matmul_general(
    ctx: &ComputeContext,
    a: &DenseTensor,
    b: &DenseTensor,
    transpose_a: bool,
    transpose_b: bool,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let ra = a.rank();
    let rb = b.rank();
    let ad = a.dims();
    let bd = b.dims();
    let (m, k) = if transpose_a {
        (ad[ra - 1], ad[ra - 2])
    } else {
        (ad[ra - 2], ad[ra - 1])
    };
    let n = if transpose_b { bd[rb - 2] } else { bd[rb - 1] };

    // Fast path: cuBLASLt GEMM for 2D/linear F32 or BF16 (supporting BOTH transpose_a and transpose_b!).
    if rb == 2 && (!transpose_a || ra == 2) {
        if let Some(blas) = ctx.cuda_blas() {
            let m_total = if transpose_a { m } else { a.numel() / k };
            blas.gemm_row_major_ab(
                ctx.stream().as_ref(),
                m_total,
                n,
                k,
                a.dtype(),
                b.dtype(),
                out.dtype(),
                transpose_a,
                transpose_b,
                ctx.exec_ctx().allow_tf32(),
                1.0,
                a.buffer(),
                b.buffer(),
                0.0,
                out.buffer(),
            )?;
            return Ok(());
        }
    }

    let batch_a = a.numel() / (m * k);
    let batch_b = b.numel() / (k * n);
    let batch_out = out.numel() / (m * n);

    // Fast path: single-launch hardware Strided Batched GEMM for 3D/4D BMM (F32/BF16/F16)!
    if (batch_a == batch_out || batch_a == 1)
        && (batch_b == batch_out || batch_b == 1)
        && a.dtype() == b.dtype()
        && a.dtype() == out.dtype()
        && matches!(a.dtype(), ScalarDType::F32 | ScalarDType::BF16 | ScalarDType::F16)
    {
        if let Some(blas) = ctx.blas_epilogue_service() {
            let stride_a = if batch_a == 1 { 0 } else { m * k };
            let stride_b = if batch_b == 1 { 0 } else { k * n };
            let stride_c = m * n;
            blas.gemm_strided_batched(
                ctx.stream().as_ref(),
                batch_out,
                m,
                n,
                k,
                a.dtype(),
                b.dtype(),
                out.dtype(),
                transpose_a,
                transpose_b,
                ctx.exec_ctx().allow_tf32(),
                1.0,
                a.buffer(),
                stride_a,
                b.buffer(),
                stride_b,
                0.0,
                out.buffer(),
                stride_c,
            )?;
            return Ok(());
        }
    }

    if a.dtype() != ScalarDType::F32 || b.dtype() != ScalarDType::F32 {
        return Err(ComputeError::InvalidArgument(
            "3D/4D batched or transpose_a GPU matmul currently requires F32",
        ));
    }
    let kern = compile_cuda_fn(ctx, "synop_bmm_f32")?;
    let bufs: [&dyn DeviceBuffer; 3] = [a.buffer(), b.buffer(), out.buffer()];
    let scalars = [
        batch_out as u64,
        batch_a as u64,
        batch_b as u64,
        m as u64,
        n as u64,
        k as u64,
        if transpose_a { 1 } else { 0 },
        if transpose_b { 1 } else { 0 },
    ];
    let grid = LaunchGrid {
        grid: [n.div_ceil(16) as u32, m.div_ceil(16) as u32, batch_out as u32],
        block: [16, 16, 1],
        cluster_dims: [1, 1, 1],
        shared_mem_bytes: 0,
        flags: 0,
    };
    let args = KernelArgs::new(grid, &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

pub fn cuda_rmsnorm_bwd_f32(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    x: &DenseTensor,
    weight: &DenseTensor,
    rstd: &DenseTensor,
    dx: &mut DenseTensor,
    dweight: &mut DenseTensor,
) -> ComputeResult<()> {
    let hidden = x.dims()[x.rank() - 1];
    let rows = x.numel() / hidden;

    let k_dx = compile_cuda_fn(ctx, "synop_rmsnorm_bwd_dx_f32")?;
    let bufs_dx: [&dyn DeviceBuffer; 5] = [
        dy.buffer(),
        x.buffer(),
        weight.buffer(),
        rstd.buffer(),
        dx.buffer(),
    ];
    let sc = [rows as u64, hidden as u64];
    let args_dx = KernelArgs::new(LaunchGrid::new_1d(rows as u32, 256), &bufs_dx, &sc);
    ctx.device()
        .launch(ctx.stream().as_ref(), k_dx.as_ref(), &args_dx, &ctx.exec_ctx())?;

    let k_dw = compile_cuda_fn(ctx, "synop_rmsnorm_bwd_dw_f32")?;
    let bufs_dw: [&dyn DeviceBuffer; 4] = [dy.buffer(), x.buffer(), rstd.buffer(), dweight.buffer()];
    let args_dw = KernelArgs::new(LaunchGrid::new_1d(hidden as u32, 256), &bufs_dw, &sc);
    ctx.device()
        .launch(ctx.stream().as_ref(), k_dw.as_ref(), &args_dw, &ctx.exec_ctx())?;
    Ok(())
}

pub fn cuda_rope_bwd_f32(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    theta: f32,
    pos_offset: usize,
    dx: &mut DenseTensor,
) -> ComputeResult<()> {
    let dims = dy.dims();
    let (b, h, s, d) = (dims[0], dims[1], dims[2], dims[3]);
    let total_vecs = b * h * s;
    let total_pairs = total_vecs * (d / 2);
    let kern = compile_cuda_fn(ctx, "synop_rope_bwd_f32")?;
    let bufs: [&dyn DeviceBuffer; 2] = [dy.buffer(), dx.buffer()];
    let scalars = [
        total_vecs as u64,
        s as u64,
        d as u64,
        theta.to_bits() as u64,
        pos_offset as u64,
    ];
    let grid = total_pairs.div_ceil(256) as u32;
    let args = KernelArgs::new(LaunchGrid::new_1d(grid, 256), &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

pub fn cuda_softmax_bwd_f32(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    y: &DenseTensor,
    dx: &mut DenseTensor,
) -> ComputeResult<()> {
    let cols = y.dims()[y.rank() - 1];
    let rows = y.numel() / cols;
    let kern = compile_cuda_fn(ctx, "synop_softmax_bwd_f32")?;
    let bufs: [&dyn DeviceBuffer; 3] = [dy.buffer(), y.buffer(), dx.buffer()];
    let scalars = [rows as u64, cols as u64];
    let args = KernelArgs::new(LaunchGrid::new_1d(rows as u32, 256), &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

pub fn cuda_swiglu_bwd_f32(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    gate: &DenseTensor,
    up: &DenseTensor,
    dgate: &mut DenseTensor,
    dup: &mut DenseTensor,
) -> ComputeResult<()> {
    let n = gate.numel();
    let kern = compile_cuda_fn(ctx, "synop_swiglu_bwd_f32")?;
    let bufs: [&dyn DeviceBuffer; 5] = [
        dy.buffer(),
        gate.buffer(),
        up.buffer(),
        dgate.buffer(),
        dup.buffer(),
    ];
    let scalars = [n as u64];
    let grid = n.div_ceil(256) as u32;
    let args = KernelArgs::new(LaunchGrid::new_1d(grid, 256), &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

/// Native single-kernel FlashAttention-2 BF16 Warp-MMA Backward (`D=64` or `D=128`, 0 B O(N^2) scratch).
#[allow(clippy::too_many_arguments)]
pub fn cuda_flash_sdpa_bwd_bf16(
    ctx: &ComputeContext,
    do_t: &DenseTensor,
    q: &DenseTensor,
    k: &DenseTensor,
    v: &DenseTensor,
    o: &DenseTensor,
    lse: &DenseTensor,
    is_causal: bool,
    scale: f32,
    dq: &mut DenseTensor,
    dk: &mut DenseTensor,
    dv: &mut DenseTensor,
) -> ComputeResult<()> {
    let qd = q.dims();
    let kd = k.dims();
    let (b, h_q, s_q, d) = (qd[0], qd[1], qd[2], qd[3]);
    let (h_kv, s_kv) = (kd[1], kd[2]);
    if b == 0 || h_q == 0 || h_kv == 0 || s_q == 0 || s_kv == 0 || d == 0 {
        return Ok(());
    }
    let total_heads = b * h_q;
    let total_kv_heads = b * h_kv;
    let total_rows = total_heads * s_q;

    // 1. Allocate F32 accumulation buffer for dQ and fuse its zero-init into D[row] = sum_d (dO * O)
    let d_vec = DenseTensor::allocate(ctx, &[total_rows as i64], ScalarDType::F32)?;
    let dq_f32 = DenseTensor::allocate(
        ctx,
        &[b as i64, h_q as i64, s_q as i64, d as i64],
        ScalarDType::F32,
    )?;
    let k_dot = compile_cuda_fn(ctx, "synop_sdpa_bwd_row_dot_bf16")?;
    let dot_bufs: [&dyn DeviceBuffer; 4] = [do_t.buffer(), o.buffer(), d_vec.buffer(), dq_f32.buffer()];
    let dot_sc = [total_rows as u64, d as u64];
    ctx.device().launch(
        ctx.stream().as_ref(),
        k_dot.as_ref(),
        &KernelArgs::new(LaunchGrid::new_1d(total_rows.div_ceil(4) as u32, 128), &dot_bufs, &dot_sc),
        &ctx.exec_ctx(),
    )?;

    let is_gqa = h_q != h_kv;
    let (k_name, bc, block_threads, smem_bytes): (&str, usize, u32, u32) = if d == 64 && !is_gqa {
        // D=64 MHA fast path: BC=64, BR=64 -> 46,592 B (2 blocks/SM!)
        ("synop_fa2_mma_bf16_d64_bwd", 64, 256, 46_592)
    } else if d == 128 && !is_gqa {
        // D=128 MHA fast path: BC=128, BR=32 -> 97,536 B
        ("synop_fa2_mma_bf16_d128_bwd", 128, 256, 97_536)
    } else if d == 256 && !is_gqa {
        // D=256 MHA fast path: BC=32, BR=32, 4 warps (2 KV x 2 D-half) -> 77,056 B
        ("synop_fa2_mma_bf16_d256_bwd", 32, 128, 77_056)
    } else if d <= 32 {
        // Dedicated D<=32 (d % 8 == 0) &/or GQA path: (4*64*40 + 64*72)*2 + 512 = 30,208 B
        ("synop_fa2_mma_bf16_d32_gen_bwd", 64, 256, 30_208)
    } else if d <= 64 {
        // General 32<D<=64 (d % 8 == 0) &/or GQA path
        ("synop_fa2_mma_bf16_d64_gen_bwd", 64, 256, 46_592)
    } else if d <= 96 {
        // Dedicated 64<D<=96 (d % 8 == 0) &/or GQA path: (4*64*104 + 64*72)*2 + 512 = 62,976 B
        ("synop_fa2_mma_bf16_d96_gen_bwd", 64, 256, 62_976)
    } else if d <= 128 {
        // General 96<D<=128 (d % 8 == 0) &/or GQA path
        ("synop_fa2_mma_bf16_d128_gen_bwd", 128, 256, 97_536)
    } else {
        // General 128<D<=256 (d % 8 == 0) &/or GQA path (Gemma-2!)
        ("synop_fa2_mma_bf16_d256_gen_bwd", 32, 128, 77_056)
    };
    let k_bwd = compile_cuda_fn(ctx, k_name)?;
    let lse_f32 = if lse.dtype() == ScalarDType::F32 {
        lse.clone()
    } else {
        lse.cast(ctx, ScalarDType::F32)?
    };
    let bufs: [&dyn DeviceBuffer; 9] = [
        do_t.buffer(),
        q.buffer(),
        k.buffer(),
        v.buffer(),
        lse_f32.buffer(),
        d_vec.buffer(),
        dq_f32.buffer(),
        dk.buffer(),
        dv.buffer(),
    ];
    let scalars = [
        b as u64,
        h_q as u64,
        h_kv as u64,
        s_q as u64,
        s_kv as u64,
        if is_causal { 1u64 } else { 0u64 },
        scale.to_bits() as u64,
        d as u64,
    ];
    // L2-swizzled LPT 1D grid over KV heads (each KV block loops over its GQA query heads with 0 dK/dV atomics!)
    let n_kv_blocks = s_kv.div_ceil(bc);
    let grid = LaunchGrid::new_3d(
        [(total_kv_heads * n_kv_blocks) as u32, 1, 1],
        [block_threads, 1, 1],
        smem_bytes,
    );
    ctx.device().launch(
        ctx.stream().as_ref(),
        k_bwd.as_ref(),
        &KernelArgs::new(grid, &bufs, &scalars),
        &ctx.exec_ctx(),
    )?;

    // 3. Vectorized float4 -> uint2 BF16 cast directly into pre-allocated dq buffer (0 extra alloc!)
    let total_elems = total_rows * d;
    if total_elems % 4 == 0 && dq.dtype() == ScalarDType::BF16 {
        let n_vec4 = total_elems / 4;
        let k_cast = compile_cuda_fn(ctx, "synop_cast_f32_to_bf16_vec4")?;
        let cast_bufs: [&dyn DeviceBuffer; 2] = [dq_f32.buffer(), dq.buffer()];
        let cast_sc = [n_vec4 as u64];
        ctx.device().launch(
            ctx.stream().as_ref(),
            k_cast.as_ref(),
            &KernelArgs::new(LaunchGrid::new_1d(n_vec4.div_ceil(256) as u32, 256), &cast_bufs, &cast_sc),
            &ctx.exec_ctx(),
        )?;
    } else {
        *dq = dq_f32.cast(ctx, ScalarDType::BF16)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_flash_sdpa_bwd_f32(
    ctx: &ComputeContext,
    do_t: &DenseTensor,
    q: &DenseTensor,
    k: &DenseTensor,
    v: &DenseTensor,
    o: &DenseTensor,
    lse: &DenseTensor,
    is_causal: bool,
    scale: f32,
    dq: &mut DenseTensor,
    dk: &mut DenseTensor,
    dv: &mut DenseTensor,
) -> ComputeResult<()> {
    let qd = q.dims();
    let kd = k.dims();
    let (b, h_q, s_q, d) = (qd[0], qd[1], qd[2], qd[3]);
    let (h_kv, s_kv) = (kd[1], kd[2]);
    if b == 0 || h_q == 0 || s_q == 0 || s_kv == 0 || d == 0 {
        return Ok(());
    }

    // Fast L2-chunked 5-GEMM Hardware BLAS SDPA Backward (15-30x faster than scalar warp loop!)
    if s_q >= 64 && (64..=2048).contains(&s_kv) && h_q == h_kv && q.dtype() == ScalarDType::F32 {
        if let Some(blas) = ctx.blas_epilogue_service() {
            let total_heads = b * h_q;
            let total_rows = total_heads * s_q;
            let d_vec = DenseTensor::allocate(ctx, &[total_rows as i64], ScalarDType::F32)?;
            let k_dot = compile_cuda_fn(ctx, "synop_sdpa_bwd_row_dot_f32")?;
            let dot_bufs: [&dyn DeviceBuffer; 3] = [do_t.buffer(), o.buffer(), d_vec.buffer()];
            let dot_sc = [total_rows as u64, d as u64];
            ctx.device().launch(
                ctx.stream().as_ref(),
                k_dot.as_ref(),
                &KernelArgs::new(LaunchGrid::new_1d(total_rows as u32, 32), &dot_bufs, &dot_sc),
                &ctx.exec_ctx(),
            )?;

            let score_head_elems = s_q * s_kv;
            let head_pair_bytes = (score_head_elems * 8).max(1); // P + dP
            let max_chunk = (16 * 1024 * 1024 / head_pair_bytes).clamp(1, total_heads);
            let p_buf = DenseTensor::allocate(
                ctx,
                &[max_chunk as i64, s_q as i64, s_kv as i64],
                ScalarDType::F32,
            )?;
            let dp_buf = DenseTensor::allocate(
                ctx,
                &[max_chunk as i64, s_q as i64, s_kv as i64],
                ScalarDType::F32,
            )?;

            let k_exp = compile_cuda_fn(ctx, "synop_sdpa_bwd_exp_mask_f32")?;
            let k_ds = compile_cuda_fn(ctx, "synop_sdpa_bwd_ds_f32")?;
            let causal_offset = s_kv.saturating_sub(s_q);
            let q_head_elems = s_q * d;
            let kv_head_elems = s_kv * d;
            let allow_tf32 = ctx.exec_ctx().allow_tf32();

            // Causal Q-Block Tiling: skips ~44% upper-triangle FLOPs across ALL 5 backward GEMMs!
            if is_causal && s_q >= 256 {
                cuda_zero_f32(ctx, dk)?;
                cuda_zero_f32(ctx, dv)?;
                let block_q = 256usize;
                let max_s_elems = (8 * 1024 * 1024 / 4).max(block_q * s_kv); // 8 MiB P + 8 MiB dP = 16 MiB L2
                let p_pool = DenseTensor::allocate(ctx, &[max_s_elems as i64], ScalarDType::F32)?;
                let dp_pool = DenseTensor::allocate(ctx, &[max_s_elems as i64], ScalarDType::F32)?;

                let mut q_start = 0usize;
                while q_start < s_q {
                    let q_len = (s_q - q_start).min(block_q);
                    let k_end = (causal_offset + q_start + q_len).min(s_kv);
                    if k_end == 0 {
                        q_start += q_len;
                        continue;
                    }
                    let block_score_elems = q_len * k_end;
                    let block_max_chunk = (max_s_elems / block_score_elems).clamp(1, total_heads);

                    let mut bh = 0usize;
                    while bh < total_heads {
                        let chunk = (total_heads - bh).min(block_max_chunk);
                        let q_off = (bh * q_head_elems + q_start * d) * 4;
                        let q_len_b = ((chunk - 1) * q_head_elems + q_len * d) * 4;
                        let kv_off = (bh * kv_head_elems) * 4;
                        let kv_len_b = ((chunk - 1) * kv_head_elems + k_end * d) * 4;

                        let q_view = synop_hal::SubBufferView::from_buffer(q.buffer(), q_off, q_len_b)?;
                        let do_view = synop_hal::SubBufferView::from_buffer(do_t.buffer(), q_off, q_len_b)?;
                        let dq_view = synop_hal::SubBufferView::from_buffer(dq.buffer(), q_off, q_len_b)?;
                        let k_view = synop_hal::SubBufferView::from_buffer(k.buffer(), kv_off, kv_len_b)?;
                        let v_view = synop_hal::SubBufferView::from_buffer(v.buffer(), kv_off, kv_len_b)?;
                        let dk_view = synop_hal::SubBufferView::from_buffer(dk.buffer(), kv_off, kv_len_b)?;
                        let dv_view = synop_hal::SubBufferView::from_buffer(dv.buffer(), kv_off, kv_len_b)?;
                        let p_view = synop_hal::SubBufferView::from_buffer(p_pool.buffer(), 0, chunk * block_score_elems * 4)?;
                        let dp_view = synop_hal::SubBufferView::from_buffer(dp_pool.buffer(), 0, chunk * block_score_elems * 4)?;

                        // 1. S = scale * Q_blk @ K[0..k_end]^T
                        blas.gemm_strided_batched(
                            ctx.stream().as_ref(), chunk, q_len, k_end, d,
                            ScalarDType::F32, ScalarDType::F32, ScalarDType::F32,
                            false, true, allow_tf32, scale,
                            &q_view, q_head_elems, &k_view, kv_head_elems, 0.0, &p_view, block_score_elems,
                        )?;
                        // 2. P = masked exp(S - LSE)
                        let chunk_scores = chunk * block_score_elems;
                        let exp_bufs: [&dyn DeviceBuffer; 2] = [&p_view, lse.buffer()];
                        let exp_sc = [
                            q_len as u64, k_end as u64, (causal_offset + q_start) as u64,
                            1u64, (bh * s_q + q_start) as u64, chunk as u64, s_q as u64,
                        ];
                        ctx.device().launch(
                            ctx.stream().as_ref(), k_exp.as_ref(),
                            &KernelArgs::new(LaunchGrid::new_1d(chunk_scores.div_ceil(256) as u32, 256), &exp_bufs, &exp_sc),
                            &ctx.exec_ctx(),
                        )?;
                        // 3. dV[0..k_end] += P^T @ dO_blk
                        blas.gemm_strided_batched(
                            ctx.stream().as_ref(), chunk, k_end, d, q_len,
                            ScalarDType::F32, ScalarDType::F32, ScalarDType::F32,
                            true, false, allow_tf32, 1.0,
                            &p_view, block_score_elems, &do_view, q_head_elems, 1.0, &dv_view, kv_head_elems,
                        )?;
                        // 4. dP = dO_blk @ V[0..k_end]^T
                        blas.gemm_strided_batched(
                            ctx.stream().as_ref(), chunk, q_len, k_end, d,
                            ScalarDType::F32, ScalarDType::F32, ScalarDType::F32,
                            false, true, allow_tf32, 1.0,
                            &do_view, q_head_elems, &v_view, kv_head_elems, 0.0, &dp_view, block_score_elems,
                        )?;
                        // 5. dS = scale * P * (dP - D)
                        let ds_bufs: [&dyn DeviceBuffer; 3] = [&p_view, &dp_view, d_vec.buffer()];
                        let ds_sc = [
                            q_len as u64, k_end as u64, scale.to_bits() as u64,
                            (bh * s_q + q_start) as u64, chunk_scores as u64, s_q as u64,
                        ];
                        ctx.device().launch(
                            ctx.stream().as_ref(), k_ds.as_ref(),
                            &KernelArgs::new(LaunchGrid::new_1d(chunk_scores.div_ceil(256) as u32, 256), &ds_bufs, &ds_sc),
                            &ctx.exec_ctx(),
                        )?;
                        // 6. dQ_blk = dS @ K[0..k_end]
                        blas.gemm_strided_batched(
                            ctx.stream().as_ref(), chunk, q_len, d, k_end,
                            ScalarDType::F32, ScalarDType::F32, ScalarDType::F32,
                            false, false, allow_tf32, 1.0,
                            &dp_view, block_score_elems, &k_view, kv_head_elems, 0.0, &dq_view, q_head_elems,
                        )?;
                        // 7. dK[0..k_end] += dS^T @ Q_blk
                        blas.gemm_strided_batched(
                            ctx.stream().as_ref(), chunk, k_end, d, q_len,
                            ScalarDType::F32, ScalarDType::F32, ScalarDType::F32,
                            true, false, allow_tf32, 1.0,
                            &dp_view, block_score_elems, &q_view, q_head_elems, 1.0, &dk_view, kv_head_elems,
                        )?;

                        bh += chunk;
                    }
                    q_start += q_len;
                }
                return Ok(());
            }

            let mut bh = 0usize;
            while bh < total_heads {
                let chunk = (total_heads - bh).min(max_chunk);
                let q_view = synop_hal::SubBufferView::from_buffer(q.buffer(), bh * q_head_elems * 4, chunk * q_head_elems * 4)?;
                let do_view = synop_hal::SubBufferView::from_buffer(do_t.buffer(), bh * q_head_elems * 4, chunk * q_head_elems * 4)?;
                let dq_view = synop_hal::SubBufferView::from_buffer(dq.buffer(), bh * q_head_elems * 4, chunk * q_head_elems * 4)?;
                let k_view = synop_hal::SubBufferView::from_buffer(k.buffer(), bh * kv_head_elems * 4, chunk * kv_head_elems * 4)?;
                let v_view = synop_hal::SubBufferView::from_buffer(v.buffer(), bh * kv_head_elems * 4, chunk * kv_head_elems * 4)?;
                let dk_view = synop_hal::SubBufferView::from_buffer(dk.buffer(), bh * kv_head_elems * 4, chunk * kv_head_elems * 4)?;
                let dv_view = synop_hal::SubBufferView::from_buffer(dv.buffer(), bh * kv_head_elems * 4, chunk * kv_head_elems * 4)?;
                let p_view = synop_hal::SubBufferView::from_buffer(p_buf.buffer(), 0, chunk * score_head_elems * 4)?;
                let dp_view = synop_hal::SubBufferView::from_buffer(dp_buf.buffer(), 0, chunk * score_head_elems * 4)?;

                // 1. S = scale * Q @ K^T
                blas.gemm_strided_batched(
                    ctx.stream().as_ref(), chunk, s_q, s_kv, d,
                    ScalarDType::F32, ScalarDType::F32, ScalarDType::F32,
                    false, true, allow_tf32, scale,
                    &q_view, q_head_elems, &k_view, kv_head_elems, 0.0, &p_view, score_head_elems,
                )?;
                // 2. P = masked exp(S - LSE)
                let chunk_scores = chunk * score_head_elems;
                let exp_bufs: [&dyn DeviceBuffer; 2] = [&p_view, lse.buffer()];
                let exp_sc = [
                    s_q as u64, s_kv as u64, causal_offset as u64,
                    if is_causal { 1 } else { 0 }, (bh * s_q) as u64, chunk as u64, s_q as u64,
                ];
                ctx.device().launch(
                    ctx.stream().as_ref(), k_exp.as_ref(),
                    &KernelArgs::new(LaunchGrid::new_1d(chunk_scores.div_ceil(256) as u32, 256), &exp_bufs, &exp_sc),
                    &ctx.exec_ctx(),
                )?;
                // 3. dV = P^T @ dO
                blas.gemm_strided_batched(
                    ctx.stream().as_ref(), chunk, s_kv, d, s_q,
                    ScalarDType::F32, ScalarDType::F32, ScalarDType::F32,
                    true, false, allow_tf32, 1.0,
                    &p_view, score_head_elems, &do_view, q_head_elems, 0.0, &dv_view, kv_head_elems,
                )?;
                // 4. dP = dO @ V^T
                blas.gemm_strided_batched(
                    ctx.stream().as_ref(), chunk, s_q, s_kv, d,
                    ScalarDType::F32, ScalarDType::F32, ScalarDType::F32,
                    false, true, allow_tf32, 1.0,
                    &do_view, q_head_elems, &v_view, kv_head_elems, 0.0, &dp_view, score_head_elems,
                )?;
                // 5. dS = scale * P * (dP - D)
                let ds_bufs: [&dyn DeviceBuffer; 3] = [&p_view, &dp_view, d_vec.buffer()];
                let ds_sc = [
                    s_q as u64, s_kv as u64, scale.to_bits() as u64, (bh * s_q) as u64, chunk_scores as u64, s_q as u64,
                ];
                ctx.device().launch(
                    ctx.stream().as_ref(), k_ds.as_ref(),
                    &KernelArgs::new(LaunchGrid::new_1d(chunk_scores.div_ceil(256) as u32, 256), &ds_bufs, &ds_sc),
                    &ctx.exec_ctx(),
                )?;
                // 6. dQ = dS @ K
                blas.gemm_strided_batched(
                    ctx.stream().as_ref(), chunk, s_q, d, s_kv,
                    ScalarDType::F32, ScalarDType::F32, ScalarDType::F32,
                    false, false, allow_tf32, 1.0,
                    &dp_view, score_head_elems, &k_view, kv_head_elems, 0.0, &dq_view, q_head_elems,
                )?;
                // 7. dK = dS^T @ Q
                blas.gemm_strided_batched(
                    ctx.stream().as_ref(), chunk, s_kv, d, s_q,
                    ScalarDType::F32, ScalarDType::F32, ScalarDType::F32,
                    true, false, allow_tf32, 1.0,
                    &dp_view, score_head_elems, &q_view, q_head_elems, 0.0, &dk_view, kv_head_elems,
                )?;

                bh += chunk;
            }
            return Ok(());
        }
    }

    let scalars = [
        b as u64,
        h_q as u64,
        h_kv as u64,
        s_q as u64,
        s_kv as u64,
        d as u64,
        scale.to_bits() as u64,
        if is_causal { 1 } else { 0 },
    ];

    let k_dq = compile_cuda_fn(ctx, "synop_flash_sdpa_bwd_dq_f32")?;
    let bufs_dq: [&dyn DeviceBuffer; 7] = [
        do_t.buffer(),
        q.buffer(),
        k.buffer(),
        v.buffer(),
        o.buffer(),
        lse.buffer(),
        dq.buffer(),
    ];
    let args_dq = KernelArgs::new(
        LaunchGrid::new_1d((b * h_q * s_q) as u32, 32),
        &bufs_dq,
        &scalars,
    );
    ctx.device()
        .launch(ctx.stream().as_ref(), k_dq.as_ref(), &args_dq, &ctx.exec_ctx())?;

    let k_dkv = compile_cuda_fn(ctx, "synop_flash_sdpa_bwd_dkv_f32")?;
    let bufs_dkv: [&dyn DeviceBuffer; 8] = [
        do_t.buffer(),
        q.buffer(),
        k.buffer(),
        v.buffer(),
        o.buffer(),
        lse.buffer(),
        dk.buffer(),
        dv.buffer(),
    ];
    let args_dkv = KernelArgs::new(
        LaunchGrid::new_1d((b * h_kv * s_kv) as u32, 32),
        &bufs_dkv,
        &scalars,
    );
    ctx.device()
        .launch(ctx.stream().as_ref(), k_dkv.as_ref(), &args_dkv, &ctx.exec_ctx())?;
    Ok(())
}

pub fn cuda_cross_entropy_fwd_bwd_f32(
    ctx: &ComputeContext,
    logits: &DenseTensor,
    targets: &DenseTensor,
    dlogits: &mut DenseTensor,
) -> ComputeResult<f32> {
    let dims = logits.dims();
    let (rows, vocab) = (dims[0], dims[1]);
    let row_losses = DenseTensor::allocate(ctx, &[rows as i64], ScalarDType::F32)?;
    let kern = compile_cuda_fn(ctx, "synop_cross_entropy_fwd_bwd_f32")?;
    let bufs: [&dyn DeviceBuffer; 4] = [
        logits.buffer(),
        targets.buffer(),
        dlogits.buffer(),
        row_losses.buffer(),
    ];
    let scalars = [rows as u64, vocab as u64];
    let args = KernelArgs::new(LaunchGrid::new_1d(rows as u32, 256), &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    let host_losses = row_losses.to_f32_vec(ctx)?;
    Ok(host_losses.iter().sum::<f32>() / (rows as f32))
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_adamw_step_f32(
    ctx: &ComputeContext,
    param: &mut DenseTensor,
    grad: &DenseTensor,
    m: &mut DenseTensor,
    v: &mut DenseTensor,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    step: u32,
) -> ComputeResult<()> {
    let n = param.numel();
    let bc1 = 1.0f32 - beta1.powi(step as i32);
    let bc2 = 1.0f32 - beta2.powi(step as i32);
    let decay_mul = 1.0f32 - lr * weight_decay;

    let kern = compile_cuda_fn(ctx, "synop_adamw_step_f32")?;
    let bufs: [&dyn DeviceBuffer; 4] = [param.buffer(), grad.buffer(), m.buffer(), v.buffer()];
    let scalars = [
        n as u64,
        lr.to_bits() as u64,
        beta1.to_bits() as u64,
        beta2.to_bits() as u64,
        eps.to_bits() as u64,
        bc1.to_bits() as u64,
        bc2.to_bits() as u64,
        decay_mul.to_bits() as u64,
    ];
    let grid = n.div_ceil(256) as u32;
    let args = KernelArgs::new(LaunchGrid::new_1d(grid, 256), &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}


pub fn cuda_embedding_f32(
    ctx: &ComputeContext,
    table: &DenseTensor,
    ids: &DenseTensor,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let n = ids.numel();
    let d = table.dims()[1];
    let kern = compile_cuda_fn(ctx, "synop_embedding_f32")?;
    let bufs: [&dyn DeviceBuffer; 3] = [table.buffer(), ids.buffer(), out.buffer()];
    let scalars = [n as u64, d as u64];
    let grid = (n * d).div_ceil(256) as u32;
    let args = KernelArgs::new(LaunchGrid::new_1d(grid, 256), &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

pub fn cuda_embedding_bwd_f32(
    ctx: &ComputeContext,
    dout: &DenseTensor,
    ids: &DenseTensor,
    dtable: &mut DenseTensor,
) -> ComputeResult<()> {
    let n = ids.numel();
    let d = dtable.dims()[1];
    let kern = compile_cuda_fn(ctx, "synop_embedding_bwd_f32")?;
    let bufs: [&dyn DeviceBuffer; 3] = [dout.buffer(), ids.buffer(), dtable.buffer()];
    let scalars = [n as u64, d as u64];
    let grid = (n * d).div_ceil(256) as u32;
    let args = KernelArgs::new(LaunchGrid::new_1d(grid, 256), &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

pub fn cuda_kv_cache_update_f32(
    ctx: &ComputeContext,
    cache: &mut DenseTensor,
    new_kv: &DenseTensor,
    pos_offset: usize,
) -> ComputeResult<()> {
    let cd = cache.dims();
    let nd = new_kv.dims();
    let (b, h_kv, max_s, d) = (cd[0], cd[1], cd[2], cd[3]);
    let s_new = nd[2];
    if pos_offset + s_new > max_s {
        return Err(ComputeError::InvalidArgument("KV cache overflow"));
    }
    let bh = b * h_kv;
    let kern = compile_cuda_fn(ctx, "synop_kv_cache_update_f32")?;
    let bufs: [&dyn DeviceBuffer; 2] = [cache.buffer(), new_kv.buffer()];
    let scalars = [
        bh as u64,
        max_s as u64,
        s_new as u64,
        d as u64,
        pos_offset as u64,
    ];
    let grid = (bh * s_new * d).div_ceil(256) as u32;
    let args = KernelArgs::new(LaunchGrid::new_1d(grid, 256), &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

pub fn cuda_kv_cache_slice_f32(
    ctx: &ComputeContext,
    cache: &DenseTensor,
    valid_len: usize,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let cd = cache.dims();
    let (b, h_kv, max_s, d) = (cd[0], cd[1], cd[2], cd[3]);
    let bh = b * h_kv;
    let kern = compile_cuda_fn(ctx, "synop_kv_cache_slice_f32")?;
    let bufs: [&dyn DeviceBuffer; 2] = [cache.buffer(), out.buffer()];
    let scalars = [bh as u64, max_s as u64, valid_len as u64, d as u64];
    let grid = (bh * valid_len * d).div_ceil(256) as u32;
    let args = KernelArgs::new(LaunchGrid::new_1d(grid, 256), &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

pub fn cuda_zero_f32(ctx: &ComputeContext, dst: &mut DenseTensor) -> ComputeResult<()> {
    let n = dst.numel();
    let kern = compile_cuda_fn(ctx, "synop_zero_f32")?;
    let bufs: [&dyn DeviceBuffer; 1] = [dst.buffer()];
    let scalars = [n as u64];
    let grid = n.div_ceil(256) as u32;
    let args = KernelArgs::new(LaunchGrid::new_1d(grid, 256), &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

pub fn cuda_scale_f32(
    ctx: &ComputeContext,
    x: &DenseTensor,
    scale: f32,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let n = x.numel();
    let kern = compile_cuda_fn(ctx, "synop_scale_f32")?;
    let bufs: [&dyn DeviceBuffer; 2] = [x.buffer(), out.buffer()];
    let scalars = [n as u64, scale.to_bits() as u64];
    let grid = n.div_ceil(256) as u32;
    let args = KernelArgs::new(LaunchGrid::new_1d(grid, 256), &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

pub fn cuda_axpy_out_f32(
    ctx: &ComputeContext,
    y: &DenseTensor,
    x: &DenseTensor,
    alpha: f32,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let n = y.numel();
    if x.numel() != n || out.numel() != n {
        return Err(ComputeError::InvalidArgument("cuda_axpy_out_f32: numel mismatch"));
    }
    let kern = compile_cuda_fn(ctx, "synop_axpy_out_f32")?;
    let bufs: [&dyn DeviceBuffer; 3] = [y.buffer(), x.buffer(), out.buffer()];
    let scalars = [n as u64, alpha.to_bits() as u64];
    let grid = n.div_ceil(256) as u32;
    let args = KernelArgs::new(LaunchGrid::new_1d(grid, 256), &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

pub fn cuda_rk4_combine_inplace_f32(
    ctx: &ComputeContext,
    y: &mut DenseTensor,
    k1: &DenseTensor,
    k2: &DenseTensor,
    k3: &DenseTensor,
    k4: &DenseTensor,
    sixth_h: f32,
) -> ComputeResult<()> {
    let n = y.numel();
    if k1.numel() != n || k2.numel() != n || k3.numel() != n || k4.numel() != n {
        return Err(ComputeError::InvalidArgument(
            "cuda_rk4_combine_inplace_f32: numel mismatch",
        ));
    }
    let kern = compile_cuda_fn(ctx, "synop_rk4_combine_inplace_f32")?;
    let bufs: [&dyn DeviceBuffer; 5] = [
        y.buffer(),
        k1.buffer(),
        k2.buffer(),
        k3.buffer(),
        k4.buffer(),
    ];
    let scalars = [n as u64, sixth_h.to_bits() as u64];
    let grid = n.div_ceil(256) as u32;
    let args = KernelArgs::new(LaunchGrid::new_1d(grid, 256), &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

pub fn cuda_scale_inplace_f32(
    ctx: &ComputeContext,
    dst: &mut DenseTensor,
    scale: f32,
) -> ComputeResult<()> {
    let n = dst.numel();
    let kern = compile_cuda_fn(ctx, "synop_scale_inplace_f32")?;
    let bufs: [&dyn DeviceBuffer; 1] = [dst.buffer()];
    let scalars = [n as u64, scale.to_bits() as u64];
    let grid = n.div_ceil(256) as u32;
    let args = KernelArgs::new(LaunchGrid::new_1d(grid, 256), &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

pub fn cuda_add_inplace_f32(
    ctx: &ComputeContext,
    dst: &mut DenseTensor,
    src: &DenseTensor,
) -> ComputeResult<()> {
    let n = dst.numel();
    if src.numel() != n {
        return Err(ComputeError::InvalidArgument("cuda_add_inplace_f32: numel mismatch"));
    }
    let kern = compile_cuda_fn(ctx, "synop_add_inplace_f32")?;
    let bufs: [&dyn DeviceBuffer; 2] = [dst.buffer(), src.buffer()];
    let scalars = [n as u64];
    let grid = n.div_ceil(256) as u32;
    let args = KernelArgs::new(LaunchGrid::new_1d(grid, 256), &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

pub fn cuda_l2_norm_sq_f32(ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<f64> {
    let n = x.numel();
    if n == 0 {
        return Ok(0.0);
    }
    let blocks = n.div_ceil(256).min(64);
    let partial = DenseTensor::allocate(ctx, &[blocks as i64], synop_dtype::ScalarDType::F32)?;
    let kern = compile_cuda_fn(ctx, "synop_sum_sq_f32")?;
    let bufs: [&dyn DeviceBuffer; 2] = [x.buffer(), partial.buffer()];
    let scalars = [n as u64];
    let args = KernelArgs::new(LaunchGrid::new_1d(blocks as u32, 256), &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    let host = partial.to_f32_vec(ctx)?;
    Ok(host.into_iter().map(|v| v as f64).sum())
}

pub fn cuda_quantized_linear_q4_0(
    ctx: &ComputeContext,
    x: &DenseTensor,
    w: &crate::tensor::QuantizedTensorQ4_0,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let k = w.in_features();
    let n = w.out_features();
    let m_rows = x.numel() / k;
    let blocks_per_row = k / 32;
    let kern = compile_cuda_fn(ctx, "synop_gemm_q4_0_f32")?;
    let bufs: [&dyn DeviceBuffer; 3] = [w.buffer(), x.buffer(), out.buffer()];
    let scalars = [m_rows as u64, n as u64, blocks_per_row as u64];
    let grid = LaunchGrid {
        grid: [n.div_ceil(4) as u32, m_rows as u32, 1],
        block: [128, 1, 1],
        cluster_dims: [1, 1, 1],
        shared_mem_bytes: 0,
        flags: 0,
    };
    let args = KernelArgs::new(grid, &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

/// Device-side all-dtype finiteness & MaskSafe validator (8-byte D2H fault readback, zero full copy).
pub fn cuda_check_finite_dense(
    ctx: &ComputeContext,
    t: &DenseTensor,
    allow_neg_inf: bool,
) -> ComputeResult<Option<(usize, synop_dtype::NonFiniteError)>> {
    let n = t.numel();
    if n == 0 {
        return Ok(None);
    }
    let dt = match t.storage_format() {
        synop_dtype::StorageFormat::Dense(dt) => dt,
        _ => return Ok(None),
    };
    if matches!(
        dt,
        synop_dtype::ScalarDType::Bool
            | synop_dtype::ScalarDType::U8
            | synop_dtype::ScalarDType::I8
            | synop_dtype::ScalarDType::U16
            | synop_dtype::ScalarDType::I16
            | synop_dtype::ScalarDType::U32
            | synop_dtype::ScalarDType::I32
            | synop_dtype::ScalarDType::U64
            | synop_dtype::ScalarDType::I64
            | synop_dtype::ScalarDType::U128
            | synop_dtype::ScalarDType::I128
            | synop_dtype::ScalarDType::QInt8
            | synop_dtype::ScalarDType::QUInt8
            | synop_dtype::ScalarDType::QInt32
    ) {
        return Ok(None);
    }
    let contig = t.as_contiguous(ctx)?;
    let fault = DenseTensor::from_u32_slice(ctx, &[2], &[0u32, 0u32])?;
    let kern = compile_cuda_fn(ctx, "synop_check_finite_dense")?;
    let bufs: [&dyn DeviceBuffer; 2] = [contig.buffer(), fault.buffer()];
    let scalars = [
        n as u64,
        dt as u8 as u64,
        if allow_neg_inf { 1u64 } else { 0u64 },
    ];
    let grid = n.div_ceil(256) as u32;
    let args = KernelArgs::new(LaunchGrid::new_1d(grid, 256), &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    let res = fault.to_u32_vec(ctx)?;
    let err = match res[0] {
        1 => Some((res[1] as usize, synop_dtype::NonFiniteError::Nan)),
        2 => Some((res[1] as usize, synop_dtype::NonFiniteError::PosInfinity)),
        3 => Some((res[1] as usize, synop_dtype::NonFiniteError::NegInfinity)),
        _ => None,
    };
    Ok(err)
}
