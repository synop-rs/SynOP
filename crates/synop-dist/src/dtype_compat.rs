//! Hardware-Aware DType Compatibility Guard & Heterogeneous Cluster Negotiation
//!
//! Prevents silent numerical corruption, `CUDA_ERROR_INVALID_PTX`, and `ncclInvalidArgument`
//! crashes caused by DType mismatches across GPU architectures, generations, CUDA/ROCm/Metal
//! toolkits, and NCCL versions:
//! - [`RuntimeSystemProfile`]: Captures a rank's [`GpuArchProfile`], toolkit version
//!   (`cuda_version`), and collective library version (`nccl_version`).
//! - [`DTypeCompatibilityResolver`]: Resolves compute & collective wire DTypes under
//!   [`DTypeFallbackPolicy::AutoFallback`] or [`DTypeFallbackPolicy::StrictError`].
//! - [`DTypeCompatibilityResolver::negotiate_cluster_dtype`]: Computes the greatest common
//!   supported DType across heterogeneous multi-GPU / multi-node clusters (e.g., H100 + A100,
//!   Ada + Volta, mixed CUDA 12.8 + 12.4) with exact bottleneck-rank diagnostics.

use synop_compute::{ComputeError, ComputeResult};
use synop_dtype::ScalarDType;
use synop_hal::{DeviceCapabilitiesSummary, GpuArchFamily, GpuArchProfile};

/// Policy when a requested DType is unsupported on the target GPU / toolkit / collective stack.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DTypeFallbackPolicy {
    /// Automatically downgrade/promote to the highest-fidelity safe DType and emit telemetry.
    AutoFallback,
    /// Fail fast with a descriptive error before launching any kernel or collective.
    StrictError,
}

/// Exact root cause of a hardware/system DType conflict.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DTypeConflictReason {
    None,
    /// Volta (`sm_70`) / Turing (`sm_75`) / Apple7-8 lack native hardware BF16.
    HardwareLacksBf16,
    /// Pre-Ada/Hopper CUDA (`< sm_89`), CDNA2, Metal, or CPU lack native FP8 Tensor Cores.
    HardwareLacksFp8,
    /// CUDA Toolkit `< 11.8` cannot compile/launch FP8 E4M3/E5M2 kernels.
    CudaVersionTooOldForFp8,
    /// NCCL `< 2.24` lacks native `ncclFloat8e4m3` / `ncclFloat8e5m2` collective reduction.
    NcclVersionTooOldForFp8,
    /// Pre-Blackwell (`< sm_100`) hardware lacks native NVFP4 block-scaled MMA.
    HardwareLacksNvfp4,
    /// CUDA Toolkit `< 12.8` lacks Blackwell NVFP4 PTX/cuBLASLt support.
    CudaVersionTooOldForNvfp4,
    /// Apple Metal / Vulkan compute backends do not support native FP64.
    HardwareLacksFp64,
    /// Heterogeneous cluster contains ranks with lower common DType capability.
    HeterogeneousClusterDowngrade,
}

/// Complete hardware + toolkit + collective runtime fingerprint for one rank.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RuntimeSystemProfile {
    pub arch: GpuArchProfile,
    /// `(major, minor)` CUDA/ROCm toolkit version, e.g., `(12, 8)` or `(0, 0)` for CPU/Metal.
    pub toolkit_version: (u32, u32),
    /// `(major, minor)` NCCL/RCCL version, e.g., `(2, 27)` or `(0, 0)` when unavailable.
    pub nccl_version: (u32, u32),
}

impl RuntimeSystemProfile {
    pub const fn from_cuda(
        sm_major: u16,
        sm_minor: u16,
        cuda_ver: (u32, u32),
        nccl_ver: (u32, u32),
    ) -> Self {
        Self {
            arch: GpuArchProfile::from_cuda_sm(sm_major, sm_minor),
            toolkit_version: cuda_ver,
            nccl_version: nccl_ver,
        }
    }

    pub const fn from_device_summary(
        summary: &DeviceCapabilitiesSummary,
        toolkit_version: (u32, u32),
        nccl_version: (u32, u32),
    ) -> Self {
        Self {
            arch: GpuArchProfile::from_device_summary(summary),
            toolkit_version,
            nccl_version,
        }
    }

    pub const fn cpu() -> Self {
        Self {
            arch: GpuArchProfile::cpu_default(),
            toolkit_version: (0, 0),
            nccl_version: (0, 0),
        }
    }

    pub const fn metal(supports_bf16: bool) -> Self {
        Self {
            arch: GpuArchProfile {
                family: GpuArchFamily::MetalApple,
                sm_arch: 0,
                preferred_fa: synop_hal::FlashAttentionVersion::Fa2WarpMma,
                max_smem_per_sm_bytes: 32 * 1024,
                tmem_bytes_per_sm: 0,
                supports_bf16,
                supports_cp_async: false,
                supports_tma: false,
                supports_cta_clusters: false,
                supports_wgmma: false,
                supports_tcgen05_tmem: false,
                supports_sm120_block_scaled_mma: false,
                supports_fp8_tensorcore: false,
                supports_nvfp4_hw: false,
                supports_mxfp_hw: false,
                requires_arch_a_suffix: false,
            },
            toolkit_version: (0, 0),
            nccl_version: (0, 0),
        }
    }

    pub const fn rocm(gfx_code: u32, supports_bf16: bool, supports_fp8: bool) -> Self {
        Self {
            arch: GpuArchProfile {
                family: GpuArchFamily::RocmCdna,
                sm_arch: gfx_code,
                preferred_fa: synop_hal::FlashAttentionVersion::Fa2WarpMma,
                max_smem_per_sm_bytes: 64 * 1024,
                tmem_bytes_per_sm: 0,
                supports_bf16,
                supports_cp_async: false,
                supports_tma: false,
                supports_cta_clusters: false,
                supports_wgmma: false,
                supports_tcgen05_tmem: false,
                supports_sm120_block_scaled_mma: false,
                supports_fp8_tensorcore: supports_fp8,
                supports_nvfp4_hw: false,
                supports_mxfp_hw: false,
                requires_arch_a_suffix: false,
            },
            toolkit_version: (6, 2),
            nccl_version: (2, 24),
        }
    }

    #[inline]
    pub const fn is_cuda(&self) -> bool {
        matches!(
            self.arch.family,
            GpuArchFamily::CudaVoltaSm70
                | GpuArchFamily::CudaTuringSm75
                | GpuArchFamily::CudaAmpereDcSm80
                | GpuArchFamily::CudaAmpereConsumerSm86
                | GpuArchFamily::CudaAdaSm89
                | GpuArchFamily::CudaHopperSm90
                | GpuArchFamily::CudaBlackwellDcSm100
                | GpuArchFamily::CudaBlackwellWorkstationSm120
        )
    }

    #[inline]
    pub const fn supports_compute_bf16(&self) -> bool {
        match self.arch.family {
            GpuArchFamily::CpuSimd => true, // Supported via F32 accumulation bridge
            _ => self.arch.supports_bf16,
        }
    }

    #[inline]
    pub const fn supports_compute_f16(&self) -> bool {
        // Every supported GPU generation (Volta+, ROCm, Metal, CPU bridge) supports F16.
        true
    }

    #[inline]
    pub const fn supports_compute_fp8(&self) -> bool {
        if !self.arch.supports_fp8_tensorcore {
            return false;
        }
        if self.is_cuda() {
            let (maj, min) = self.toolkit_version;
            maj > 11 || (maj == 11 && min >= 8)
        } else {
            true
        }
    }

    #[inline]
    pub const fn supports_compute_nvfp4(&self) -> bool {
        if !self.arch.supports_nvfp4_hw {
            return false;
        }
        if self.is_cuda() {
            let (maj, min) = self.toolkit_version;
            maj > 12 || (maj == 12 && min >= 8)
        } else {
            true
        }
    }

    #[inline]
    pub const fn supports_compute_fp64(&self) -> bool {
        !matches!(
            self.arch.family,
            GpuArchFamily::MetalApple | GpuArchFamily::VulkanCompute
        )
    }

    #[inline]
    pub const fn supports_nccl_fp8(&self) -> bool {
        let (maj, min) = self.nccl_version;
        maj > 2 || (maj == 2 && min >= 24)
    }
}

/// Structured audit report returned by [`DTypeCompatibilityResolver`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DTypeResolutionReport {
    pub requested: ScalarDType,
    pub resolved_compute: ScalarDType,
    pub resolved_collective_wire: ScalarDType,
    pub was_fallback: bool,
    pub reason: DTypeConflictReason,
    pub bottleneck_rank: Option<usize>,
    /// True when falling back from BF16 to F16 (caller should enable `GradScaler` to avoid underflow).
    pub recommend_grad_scaler: bool,
}

/// Hardware-aware DType conflict prevention resolver.
pub struct DTypeCompatibilityResolver;

impl DTypeCompatibilityResolver {
    /// Resolves safe `(compute_dtype, collective_wire_dtype)` for a single rank profile.
    pub fn resolve_rank(
        profile: &RuntimeSystemProfile,
        requested: ScalarDType,
        policy: DTypeFallbackPolicy,
    ) -> ComputeResult<DTypeResolutionReport> {
        let (resolved_compute, reason) = match requested {
            ScalarDType::BF16 => {
                if profile.supports_compute_bf16() {
                    (ScalarDType::BF16, DTypeConflictReason::None)
                } else {
                    (ScalarDType::F16, DTypeConflictReason::HardwareLacksBf16)
                }
            }
            ScalarDType::F8E4M3 | ScalarDType::F8E5M2 => {
                if profile.supports_compute_fp8() {
                    (requested, DTypeConflictReason::None)
                } else if profile.arch.supports_fp8_tensorcore && profile.is_cuda() {
                    let fb = if profile.supports_compute_bf16() {
                        ScalarDType::BF16
                    } else {
                        ScalarDType::F16
                    };
                    (fb, DTypeConflictReason::CudaVersionTooOldForFp8)
                } else {
                    let fb = if profile.supports_compute_bf16() {
                        ScalarDType::BF16
                    } else {
                        ScalarDType::F16
                    };
                    (fb, DTypeConflictReason::HardwareLacksFp8)
                }
            }
            ScalarDType::F64 => {
                if profile.supports_compute_fp64() {
                    (ScalarDType::F64, DTypeConflictReason::None)
                } else {
                    (ScalarDType::F32, DTypeConflictReason::HardwareLacksFp64)
                }
            }
            other => (other, DTypeConflictReason::None),
        };

        // Check collective wire compatibility (e.g., FP8 requires NCCL >= 2.24).
        let (resolved_wire, final_reason) =
            if matches!(resolved_compute, ScalarDType::F8E4M3 | ScalarDType::F8E5M2)
                && profile.is_cuda()
                && !profile.supports_nccl_fp8()
            {
                let wire_fb = if profile.supports_compute_bf16() {
                    ScalarDType::BF16
                } else {
                    ScalarDType::F16
                };
                (wire_fb, DTypeConflictReason::NcclVersionTooOldForFp8)
            } else {
                (resolved_compute, reason)
            };

        let was_fallback = resolved_compute != requested || resolved_wire != requested;
        if was_fallback && policy == DTypeFallbackPolicy::StrictError {
            return Err(ComputeError::InvalidArgument(
                "requested DType is incompatible with target GPU/CUDA/NCCL stack under StrictError policy",
            ));
        }

        let recommend_grad_scaler =
            requested == ScalarDType::BF16 && resolved_compute == ScalarDType::F16;

        Ok(DTypeResolutionReport {
            requested,
            resolved_compute,
            resolved_collective_wire: resolved_wire,
            was_fallback,
            reason: final_reason,
            bottleneck_rank: if was_fallback { Some(0) } else { None },
            recommend_grad_scaler,
        })
    }

    /// Resolves whether Blackwell native `NVFP4` (`E2M1` + `E4M3` block scale) can run natively
    /// on `profile`, returning `(nvfp4_native, fallback_dtype, reason)`.
    pub fn resolve_nvfp4(
        profile: &RuntimeSystemProfile,
        policy: DTypeFallbackPolicy,
    ) -> ComputeResult<(bool, ScalarDType, DTypeConflictReason)> {
        if profile.supports_compute_nvfp4() {
            return Ok((true, ScalarDType::F8E4M3, DTypeConflictReason::None));
        }
        let reason = if profile.arch.supports_nvfp4_hw && profile.is_cuda() {
            DTypeConflictReason::CudaVersionTooOldForNvfp4
        } else {
            DTypeConflictReason::HardwareLacksNvfp4
        };
        if policy == DTypeFallbackPolicy::StrictError {
            return Err(ComputeError::InvalidArgument(
                "NVFP4 requires Blackwell (sm_100/sm_120) with CUDA >= 12.8 under StrictError policy",
            ));
        }
        let fb = if profile.supports_compute_fp8() {
            ScalarDType::F8E4M3
        } else if profile.supports_compute_bf16() {
            ScalarDType::BF16
        } else {
            ScalarDType::F16
        };
        Ok((false, fb, reason))
    }

    /// Negotiates the greatest common safe `(compute_dtype, collective_wire_dtype)` across a
    /// potentially heterogeneous multi-GPU / multi-node cluster (e.g., H100 + A100, or Ada + Volta).
    pub fn negotiate_cluster_dtype(
        profiles: &[RuntimeSystemProfile],
        requested: ScalarDType,
        policy: DTypeFallbackPolicy,
    ) -> ComputeResult<DTypeResolutionReport> {
        if profiles.is_empty() {
            return Err(ComputeError::InvalidArgument(
                "negotiate_cluster_dtype requires at least 1 rank profile",
            ));
        }
        // Rank DTypes in preference order from narrowest/fastest to safest universal fallback.
        let mut cur_compute = requested;
        let mut cur_wire = requested;
        let mut bottleneck_rank: Option<usize> = None;
        let mut first_reason = DTypeConflictReason::None;

        for (rank, prof) in profiles.iter().enumerate() {
            let r_comp = Self::resolve_rank(prof, cur_compute, DTypeFallbackPolicy::AutoFallback)?;
            if r_comp.resolved_compute != cur_compute {
                if bottleneck_rank.is_none() {
                    bottleneck_rank = Some(rank);
                    first_reason = r_comp.reason;
                } else {
                    first_reason = DTypeConflictReason::HeterogeneousClusterDowngrade;
                }
                cur_compute = r_comp.resolved_compute;
            }
            let r_wire = Self::resolve_rank(prof, cur_wire, DTypeFallbackPolicy::AutoFallback)?;
            if r_wire.resolved_collective_wire != cur_wire {
                if bottleneck_rank.is_none() {
                    bottleneck_rank = Some(rank);
                    first_reason = r_wire.reason;
                }
                cur_wire = r_wire.resolved_collective_wire;
            }
        }

        // Ensure wire dtype is never narrower than compute dtype if compute fell back further.
        if cur_compute == ScalarDType::F16
            && matches!(cur_wire, ScalarDType::BF16 | ScalarDType::F8E4M3 | ScalarDType::F8E5M2)
        {
            cur_wire = ScalarDType::F16;
        } else if cur_compute == ScalarDType::BF16
            && matches!(cur_wire, ScalarDType::F8E4M3 | ScalarDType::F8E5M2)
        {
            cur_wire = ScalarDType::BF16;
        } else if cur_compute == ScalarDType::F32 && cur_wire == ScalarDType::F64 {
            cur_wire = ScalarDType::F32;
        }

        let was_fallback = cur_compute != requested || cur_wire != requested;
        if was_fallback && policy == DTypeFallbackPolicy::StrictError {
            return Err(ComputeError::InvalidArgument(
                "cluster contains ranks incompatible with requested DType under StrictError policy",
            ));
        }

        Ok(DTypeResolutionReport {
            requested,
            resolved_compute: cur_compute,
            resolved_collective_wire: cur_wire,
            was_fallback,
            reason: first_reason,
            bottleneck_rank,
            recommend_grad_scaler: requested == ScalarDType::BF16 && cur_compute == ScalarDType::F16,
        })
    }
}
