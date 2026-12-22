//! Versioned FlashAttention dispatch, Hopper FA3 / Blackwell FA4 entry points, and CPU exact fallback.

use synop_dtype::ScalarDType;
use synop_hal::{
    DeviceBuffer, FlashAttentionVersion, GpuArchProfile, KernelArgs, KernelSpec, LaunchGrid,
};

use crate::backend::{resolve_dispatch_mode, DomainDispatchMode};
use crate::tensor::{ComputeContext, ComputeError, ComputeResult, DenseTensor};

use super::cuda_src::FLASH_ATTN_TILED_CUDA_SRC;
use super::port::{
    FlashAttnBackendRegistry, FlashAttnCallDesc, FlashAttnExecReceipt, FlashAttnTileConfig,
};

/// Resolves the effective ISA-safe [`FlashAttentionVersion`] for `profile` + optional user override.
/// Returns an explicit error if the user explicitly requests an ISA-incompatible version
/// (e.g. requesting `Fa3HopperWgmmaTma` on SM120/SM100 or `Fa4BlackwellTcgen05Tmem` on SM120!).
pub fn resolve_flash_attention_version(
    profile: &GpuArchProfile,
    requested: Option<FlashAttentionVersion>,
) -> ComputeResult<FlashAttentionVersion> {
    match requested {
        Some(v) => {
            if !profile.supports_flash_attention_version(v) {
                return Err(ComputeError::InvalidArgument(
                    "requested FlashAttentionVersion is ISA-incompatible with target GPU SM profile",
                ));
            }
            Ok(v)
        }
        None => Ok(profile.preferred_fa),
    }
}

/// Unified Layer 1 Versioned FlashAttention Dispatch:
/// 1. Resolves target [`GpuArchProfile`] from `ctx.device().capabilities().arch_profile()`
/// 2. Validates ISA compatibility (blocks FA3 on SM100/SM120 and FA4 on SM120!)
/// 3. Dispatches to highest-priority matching [`ExternalFlashAttnPort`] if registered
/// 4. Otherwise dispatches to SynOP's native SM-tuned SMEM-tiled CUDA NVRTC kernel (`FA1`/`FA2`/`FA2-SM120`/`FA3`/`FA4`)
///    or native CPU FlashAttention (`SdpaFallback`)!
pub fn flash_attn_dispatch(
    ctx: &ComputeContext,
    desc: &FlashAttnCallDesc<'_>,
) -> ComputeResult<(DenseTensor, DenseTensor, FlashAttnExecReceipt)> {
    let profile = ctx.device().capabilities().arch_profile();
    let version = resolve_flash_attention_version(&profile, desc.requested_version)?;

    // 1. Check external registered FlashAttention port (FA2/FA3/FA4/FlashInfer/cuDNN/ROCm/Metal)
    if let Some(ext) = FlashAttnBackendRegistry::global().find_matching(&profile, desc.requested_version) {
        let (out, lse) = ext.forward_sdpa(ctx, desc)?;
        return Ok((
            out,
            lse,
            FlashAttnExecReceipt {
                backend_name: ext.port_name(),
                version: ext.supported_version(),
                arch_family: profile.family,
                sm_arch: profile.sm_arch,
                used_external_port: true,
            },
        ));
    }

    // 2. Native SynOP dispatch (SM-tuned SMEM-tiled NVRTC on CUDA, online-softmax Flash SDPA on CPU)
    let tile_cfg = FlashAttnTileConfig::for_version(profile, version);
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCuda => {
            let qd = desc.q.dims();
            let (b, h_q, s_q, head_dim) = (qd[0], qd[1], qd[2], qd[3]);
            let (h_kv, s_k) = (desc.k.dims()[1], desc.k.dims()[2]);
            // Auto-dispatch native BF16 inputs (head_dim <= 128) to Hopper SM90a WGMMA / Blackwell SM100a tcgen05+TMEM Tensor Cores!
            let is_bf16_io = desc.q.dtype() == ScalarDType::BF16
                && desc.k.dtype() == ScalarDType::BF16
                && desc.v.dtype() == ScalarDType::BF16
                && head_dim > 0
                && head_dim <= 128;
            if is_bf16_io {
                if version == FlashAttentionVersion::Fa3HopperWgmmaTma && profile.supports_wgmma {
                    return flash_attn_fa3_hopper_wgmma_bf16(ctx, desc);
                }
                if version == FlashAttentionVersion::Fa4BlackwellTcgen05Tmem
                    && profile.supports_tcgen05_tmem
                {
                    return flash_attn_fa4_blackwell_tcgen05_bf16(ctx, desc);
                }
            }
            let out = DenseTensor::allocate(
                ctx,
                &[b as i64, h_q as i64, s_q as i64, head_dim as i64],
                ScalarDType::F32,
            )?;
            let lse = DenseTensor::allocate(
                ctx,
                &[b as i64, h_q as i64, s_q as i64],
                ScalarDType::F32,
            )?;
            let kern = ctx.get_or_compile_source(
                tile_cfg.cuda_kernel_entry,
                tile_cfg.cuda_kernel_entry,
                KernelSpec::FMT_CUDA_NVRTC_SRC,
                FLASH_ATTN_TILED_CUDA_SRC.as_bytes(),
            )?;
            let (smem_bytes, num_warps) = match version {
                FlashAttentionVersion::Fa1Tiled => ((2 * 16 * head_dim * 4) as u32, tile_cfg.num_warps.min(4)),
                FlashAttentionVersion::Fa3HopperWgmmaTma
                | FlashAttentionVersion::Fa4BlackwellTcgen05Tmem => {
                    // 2-stage ping-pong double-buffered SMEM (`BC=64` for D<=128, `BC=32` for D>128) + 8-warp CTA
                    let bc_tile: usize = if head_dim <= 128 { 64 } else { 32 };
                    ((4 * bc_tile * head_dim * 4) as u32, 8u32)
                }
                _ => ((2 * 32 * head_dim * 4) as u32, tile_cfg.num_warps.min(4)),
            };
            let grid_x = s_q.div_ceil(num_warps as usize) as u32;
            let grid_y = (b * h_q) as u32;
            let mut grid = LaunchGrid::new_1d(grid_x, num_warps * 32);
            grid.grid[1] = grid_y;
            grid.shared_mem_bytes = smem_bytes;
            let bufs: [&dyn DeviceBuffer; 5] = [
                desc.q.buffer(),
                desc.k.buffer(),
                desc.v.buffer(),
                out.buffer(),
                lse.buffer(),
            ];
            let scalars = [
                b as u64,
                h_q as u64,
                h_kv as u64,
                s_q as u64,
                s_k as u64,
                head_dim as u64,
                if desc.is_causal { 1u64 } else { 0u64 },
                desc.sliding_window.unwrap_or(0) as u64,
                desc.scale.to_bits() as u64,
                desc.logit_softcap.unwrap_or(0.0).to_bits() as u64,
            ];
            let args = KernelArgs::new(grid, &bufs, &scalars);
            ctx.device().launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
            Ok((
                out,
                lse,
                FlashAttnExecReceipt {
                    backend_name: tile_cfg.cuda_kernel_entry,
                    version,
                    arch_family: profile.family,
                    sm_arch: profile.sm_arch,
                    used_external_port: false,
                },
            ))
        }
        DomainDispatchMode::NativeCpu => {
            let (out, lse) = cpu_flash_attn_exact(ctx, desc)?;
            Ok((
                out,
                lse,
                FlashAttnExecReceipt {
                    backend_name: "synop_cpu_flash_sdpa",
                    version,
                    arch_family: profile.family,
                    sm_arch: profile.sm_arch,
                    used_external_port: false,
                },
            ))
        }
        DomainDispatchMode::HostBridged => Err(ComputeError::InvalidArgument(
            "unsupported device for flash_attn_dispatch",
        )),
    }
}

/// Direct Hopper SM90a (`compute_90a`) 4th-Gen Tensor Core FlashAttention-3 entrypoint using
/// real `wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16` (128-thread Warp-Group, Br=64, Bc=64).
///
/// Requires Hopper SM90 (`profile.supports_wgmma == true`) and `head_dim <= 128`.
pub fn flash_attn_fa3_hopper_wgmma_bf16(
    ctx: &ComputeContext,
    desc: &FlashAttnCallDesc<'_>,
) -> ComputeResult<(DenseTensor, DenseTensor, FlashAttnExecReceipt)> {
    let profile = ctx.device().capabilities().arch_profile();
    if !profile.supports_wgmma {
        return Err(ComputeError::InvalidArgument(
            "flash_attn_fa3_hopper_wgmma_bf16 requires Hopper SM90a (supports_wgmma)",
        ));
    }
    let qd = desc.q.dims();
    let (b, h_q, s_q, head_dim) = (qd[0], qd[1], qd[2], qd[3]);
    let (h_kv, s_k) = (desc.k.dims()[1], desc.k.dims()[2]);
    if head_dim == 0 || head_dim > 128 {
        return Err(ComputeError::InvalidArgument(
            "flash_attn_fa3_hopper_wgmma_bf16 supports 1 <= head_dim <= 128",
        ));
    }
    let out = DenseTensor::allocate(
        ctx,
        &[b as i64, h_q as i64, s_q as i64, head_dim as i64],
        ScalarDType::F32,
    )?;
    let lse = DenseTensor::allocate(
        ctx,
        &[b as i64, h_q as i64, s_q as i64],
        ScalarDType::F32,
    )?;
    let is_native_bf16 = desc.q.dtype() == ScalarDType::BF16
        && desc.k.dtype() == ScalarDType::BF16
        && desc.v.dtype() == ScalarDType::BF16;
    let entry = if is_native_bf16 {
        "synop_fa3_hopper_tc_bf16_native_fwd"
    } else {
        "synop_fa3_hopper_tc_bf16_fwd"
    };
    let kern = ctx.get_or_compile_source(
        entry,
        entry,
        KernelSpec::FMT_CUDA_NVRTC_SRC,
        FLASH_ATTN_TILED_CUDA_SRC.as_bytes(),
    )?;
    let d_pad = if head_dim <= 64 { 64usize } else { 128usize };
    let n_slices = d_pad / 64;
    // 2-Warp-Group SMEM: sm_q[2*64*d_pad] + sm_k[64*d_pad] + sm_p[2*4096] + sm_vt[n_slices*4096] in u16
    let smem_bytes = ((3 * 64 * d_pad + 8192 + n_slices * 4096) * 2) as u32;
    let grid_x = s_q.div_ceil(128) as u32;
    let grid_y = (b * h_q) as u32;
    let mut grid = LaunchGrid::new_1d(grid_x, 256); // 2 Warp-Groups (256 threads, Br=128, Bc=64)!
    grid.grid[1] = grid_y;
    grid.shared_mem_bytes = smem_bytes;
    let bufs: [&dyn DeviceBuffer; 5] = [
        desc.q.buffer(),
        desc.k.buffer(),
        desc.v.buffer(),
        out.buffer(),
        lse.buffer(),
    ];
    let scalars = [
        b as u64,
        h_q as u64,
        h_kv as u64,
        s_q as u64,
        s_k as u64,
        head_dim as u64,
        if desc.is_causal { 1u64 } else { 0u64 },
        desc.sliding_window.unwrap_or(0) as u64,
        desc.scale.to_bits() as u64,
        desc.logit_softcap.unwrap_or(0.0).to_bits() as u64,
    ];
    let args = KernelArgs::new(grid, &bufs, &scalars);
    ctx.device().launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok((
        out,
        lse,
        FlashAttnExecReceipt {
            backend_name: entry,
            version: FlashAttentionVersion::Fa3HopperWgmmaTma,
            arch_family: profile.family,
            sm_arch: profile.sm_arch,
            used_external_port: false,
        },
    ))
}

/// Direct Blackwell Datacenter SM100a/SM103a (`compute_100a`) 5th-Gen Tensor Core FlashAttention-4
/// entrypoint using real `tcgen05.mma.cta_group::1.kind::f16` + 256-col Tensor Memory (TMEM)
/// (`tcgen05.alloc`/`ld`/`st`/`dealloc`, 128 threads, `Br=128, Bc=64`, zero-shuffle online softmax).
///
/// Requires Blackwell Datacenter SM100/103 (`profile.supports_tcgen05_tmem == true`) and `head_dim <= 128`.
pub fn flash_attn_fa4_blackwell_tcgen05_bf16(
    ctx: &ComputeContext,
    desc: &FlashAttnCallDesc<'_>,
) -> ComputeResult<(DenseTensor, DenseTensor, FlashAttnExecReceipt)> {
    let profile = ctx.device().capabilities().arch_profile();
    if !profile.supports_tcgen05_tmem {
        return Err(ComputeError::InvalidArgument(
            "flash_attn_fa4_blackwell_tcgen05_bf16 requires Blackwell Datacenter SM100a/103a (supports_tcgen05_tmem)",
        ));
    }
    let qd = desc.q.dims();
    let (b, h_q, s_q, head_dim) = (qd[0], qd[1], qd[2], qd[3]);
    let (h_kv, s_k) = (desc.k.dims()[1], desc.k.dims()[2]);
    if head_dim == 0 || head_dim > 128 {
        return Err(ComputeError::InvalidArgument(
            "flash_attn_fa4_blackwell_tcgen05_bf16 supports 1 <= head_dim <= 128",
        ));
    }
    let out = DenseTensor::allocate(
        ctx,
        &[b as i64, h_q as i64, s_q as i64, head_dim as i64],
        ScalarDType::F32,
    )?;
    let lse = DenseTensor::allocate(
        ctx,
        &[b as i64, h_q as i64, s_q as i64],
        ScalarDType::F32,
    )?;
    let is_native_bf16 = desc.q.dtype() == ScalarDType::BF16
        && desc.k.dtype() == ScalarDType::BF16
        && desc.v.dtype() == ScalarDType::BF16;
    let entry = if is_native_bf16 {
        "synop_fa4_blackwell_tc_bf16_native_fwd"
    } else {
        "synop_fa4_blackwell_tc_bf16_fwd"
    };
    let kern = ctx.get_or_compile_source(
        entry,
        entry,
        KernelSpec::FMT_CUDA_NVRTC_SRC,
        FLASH_ATTN_TILED_CUDA_SRC.as_bytes(),
    )?;
    let d_pad = if head_dim <= 64 { 64usize } else { 128usize };
    // SMEM: sm_q[128*d_pad] + sm_k[64*d_pad] + sm_p[128*64] + sm_vt[d_pad*64] in u16 (<= 80 KiB)
    let smem_bytes = ((128 * d_pad + 64 * d_pad + 128 * 64 + d_pad * 64) * 2) as u32;
    let grid_x = s_q.div_ceil(128) as u32;
    let grid_y = (b * h_q) as u32;
    let mut grid = LaunchGrid::new_1d(grid_x, 128); // 4 warps (128 threads = 128 TMEM rows, single-thread UMMA!)
    grid.grid[1] = grid_y;
    grid.shared_mem_bytes = smem_bytes;
    let bufs: [&dyn DeviceBuffer; 5] = [
        desc.q.buffer(),
        desc.k.buffer(),
        desc.v.buffer(),
        out.buffer(),
        lse.buffer(),
    ];
    let scalars = [
        b as u64,
        h_q as u64,
        h_kv as u64,
        s_q as u64,
        s_k as u64,
        head_dim as u64,
        if desc.is_causal { 1u64 } else { 0u64 },
        desc.sliding_window.unwrap_or(0) as u64,
        desc.scale.to_bits() as u64,
        desc.logit_softcap.unwrap_or(0.0).to_bits() as u64,
    ];
    let args = KernelArgs::new(grid, &bufs, &scalars);
    ctx.device().launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok((
        out,
        lse,
        FlashAttnExecReceipt {
            backend_name: entry,
            version: FlashAttentionVersion::Fa4BlackwellTcgen05Tmem,
            arch_family: profile.family,
            sm_arch: profile.sm_arch,
            used_external_port: false,
        },
    ))
}

/// Exact CPU FlashAttention reference matching `FLASH_ATTN_TILED_CUDA_SRC` bit-for-bit across
/// GQA (`h_q / h_kv`), `s_k - s_q` causal shift, `sliding_window`, custom `scale`, and `logit_softcap`.
fn cpu_flash_attn_exact(
    ctx: &ComputeContext,
    desc: &FlashAttnCallDesc<'_>,
) -> ComputeResult<(DenseTensor, DenseTensor)> {
    let qd = desc.q.dims();
    let (b, h_q, s_q, head_dim) = (qd[0], qd[1], qd[2], qd[3]);
    let (h_kv, s_k) = (desc.k.dims()[1], desc.k.dims()[2]);
    if h_kv == 0 || h_q % h_kv != 0 {
        return Err(ComputeError::InvalidArgument(
            "cpu_flash_attn_exact requires h_q divisible by h_kv",
        ));
    }
    let group = h_q / h_kv;
    let q_v = desc.q.to_f32_vec(ctx)?;
    let k_v = desc.k.to_f32_vec(ctx)?;
    let v_v = desc.v.to_f32_vec(ctx)?;

    let mut out_v = vec![0.0f32; b * h_q * s_q * head_dim];
    let mut lse_v = vec![0.0f32; b * h_q * s_q];
    let shift = s_k.saturating_sub(s_q);
    let swa = desc.sliding_window.unwrap_or(0);
    let softcap = desc.logit_softcap.unwrap_or(0.0);

    for bi in 0..b {
        for hi in 0..h_q {
            let bh = bi * h_q + hi;
            let kv_hi = hi / group;
            let kv_base = (bi * h_kv + kv_hi) * s_k * head_dim;
            for qi in 0..s_q {
                let max_k = if desc.is_causal {
                    (qi + shift + 1).min(s_k)
                } else {
                    s_k
                };
                let min_k = if swa > 0 && max_k > swa {
                    max_k - swa
                } else {
                    0
                };
                let q_off = (bh * s_q + qi) * head_dim;
                let mut m = f32::NEG_INFINITY;
                let mut l = 0.0f32;
                let mut acc = vec![0.0f32; head_dim];
                for ki in min_k..max_k {
                    let k_off = kv_base + ki * head_dim;
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        dot += q_v[q_off + d] * k_v[k_off + d];
                    }
                    let mut score = dot * desc.scale;
                    if softcap > 0.0 {
                        score = softcap * (score / softcap).tanh();
                    }
                    let m_new = m.max(score);
                    let alpha = if l > 0.0 { (m - m_new).exp() } else { 0.0 };
                    let p = (score - m_new).exp();
                    l = l * alpha + p;
                    for d in 0..head_dim {
                        acc[d] = acc[d] * alpha + p * v_v[k_off + d];
                    }
                    m = m_new;
                }
                let inv = if l > 0.0 { 1.0 / l } else { 0.0 };
                for d in 0..head_dim {
                    out_v[q_off + d] = acc[d] * inv;
                }
                lse_v[bh * s_q + qi] = if l > 0.0 { m + l.ln() } else { -1.0e38 };
            }
        }
    }
    let out_t = DenseTensor::from_f32_slice(
        ctx,
        &[b as i64, h_q as i64, s_q as i64, head_dim as i64],
        &out_v,
    )?;
    let lse_t = DenseTensor::from_f32_slice(ctx, &[b as i64, h_q as i64, s_q as i64], &lse_v)?;
    Ok((out_t, lse_t))
}
