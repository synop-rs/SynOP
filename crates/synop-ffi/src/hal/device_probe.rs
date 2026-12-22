//! GPU/CPU probes, OS PAL, launch grid validation, device registry, and BLIS/MXCSR.

use core::ffi::c_char;
use core::ptr::NonNull;
use std::path::Path;
use std::sync::Arc;
use synop_hal::pal::Csprng;
use synop_hal::{
    blis_gemm_f32 as rust_blis_gemm_f32, enumerate_all_devices, CpuDevice, CpuWorkStealingPool,
    DenormalGuard, DenormalMode, ForkEpochStamp, GpuArchProfile, HalDeviceRegistry, HardwareDevice,
    IsaCapabilityProbe, LaunchGrid, NvrtcTargetResolver, OsPal, PathNormalizer,
    THP_THRESHOLD_BYTES,
};
use crate::firewall::{
    ffi_guard, require_non_null_mut, require_slice, require_slice_mut, SynopStatus,
    SYNOP_ERR_COMPUTE, SYNOP_ERR_INVALID_ARG, SYNOP_ERR_NON_FINITE, SYNOP_ERR_NULL_POINTER,
};

use super::types::{
    SynopCpuIsaInfo, SynopDeviceInfo, SynopForkEpochInfo, SynopGpuArchProfileInfo,
    SynopLaunchGridInfo, SynopNvrtcTargetInfo, copy_str_buf, map_hal_err, parse_dtype,
    parse_fa_version, require_cstr, to_device_info, to_launch_grid_info, to_profile_info,
};

// ============================================================================
// 1. GPU Architecture Profile & NVRTC Target Resolver
// ============================================================================

/// Looks up the exact CUDA compute capability (`major`, `minor`) hardware profile.
#[no_mangle]
pub extern "C" fn synop_hal_gpu_profile_from_sm(
    major: u32,
    minor: u32,
    out: *mut SynopGpuArchProfileInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out, "out")?;
        let major_u16 = u16::try_from(major)
            .map_err(|_| (SYNOP_ERR_INVALID_ARG, format!("SM major out of u16 range: {major}")))?;
        let minor_u16 = u16::try_from(minor)
            .map_err(|_| (SYNOP_ERR_INVALID_ARG, format!("SM minor out of u16 range: {minor}")))?;
        *out_ref = to_profile_info(GpuArchProfile::from_cuda_sm(major_u16, minor_u16));
        Ok(())
    })
}

/// Returns the default CPU architecture profile (`GpuArchProfile::cpu_default()`).
#[no_mangle]
pub extern "C" fn synop_hal_gpu_profile_cpu_default(
    out: *mut SynopGpuArchProfileInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out, "out")?;
        *out_ref = to_profile_info(GpuArchProfile::cpu_default());
        Ok(())
    })
}

/// Checks whether CUDA SM `(major, minor)` supports the named `FlashAttentionVersion`.
#[no_mangle]
pub extern "C" fn synop_hal_gpu_profile_supports_fa(
    major: u32,
    minor: u32,
    fa_ver_cstr: *const c_char,
    out_bool: *mut bool,
) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out_bool, "out_bool")?;
        let fa_name = require_cstr(fa_ver_cstr, "fa_ver_cstr")?;
        let fa_ver = parse_fa_version(fa_name)?;
        let major_u16 = u16::try_from(major)
            .map_err(|_| (SYNOP_ERR_INVALID_ARG, format!("SM major out of u16 range: {major}")))?;
        let minor_u16 = u16::try_from(minor)
            .map_err(|_| (SYNOP_ERR_INVALID_ARG, format!("SM minor out of u16 range: {minor}")))?;
        let profile = GpuArchProfile::from_cuda_sm(major_u16, minor_u16);
        *out_ref = profile.supports_flash_attention_version(fa_ver);
        Ok(())
    })
}

/// Resolves the safe NVRTC `--gpu-architecture` target flag with CUDA toolkit clamping.
#[no_mangle]
pub extern "C" fn synop_hal_resolve_nvrtc_target(
    major: u32,
    minor: u32,
    toolkit_major: i32,
    toolkit_minor: i32,
    out: *mut SynopNvrtcTargetInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out, "out")?;
        let sm_arch = major
            .checked_mul(10)
            .and_then(|v| v.checked_add(minor))
            .ok_or_else(|| {
                (
                    SYNOP_ERR_INVALID_ARG,
                    format!("SM version overflow: major={major}, minor={minor}"),
                )
            })?;
        let r = NvrtcTargetResolver::resolve_for_nvrtc(sm_arch, toolkit_major, toolkit_minor);
        *out_ref = SynopNvrtcTargetInfo {
            requested_sm: r.requested_sm,
            resolved_sm: r.resolved_sm,
            clamped_by_toolkit: u8::from(r.clamped_by_toolkit),
            _pad0: [0; 3],
            arch_flag: copy_str_buf(r.arch_flag),
            effective_fa: copy_str_buf(r.effective_fa.as_str()),
        };
        Ok(())
    })
}

// ============================================================================
// 2. CPU ISA Capability Probe & OS PAL / CSPRNG / Path Firewall / Fork Epoch
// ============================================================================

/// Probes runtime CPU SIMD ISA capabilities (`IsaCapabilityProbe::probe()`).
#[no_mangle]
pub extern "C" fn synop_hal_probe_cpu_isa(out: *mut SynopCpuIsaInfo) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out, "out")?;
        let p = IsaCapabilityProbe::probe();
        *out_ref = SynopCpuIsaInfo {
            vector_width_bytes: u32::from(p.runtime_vlen_bytes),
            forced_by_env: u8::from(p.env_override_applied),
            has_fma: u8::from(p.has_bf16_hw || p.has_vnni_or_i8mm || p.runtime_vlen_bytes >= 32),
            has_f16c: u8::from(p.has_f16c_or_fp16),
            _pad0: 0,
            detected_isa: copy_str_buf(p.detected_isa.canonical_name()),
            active_isa: copy_str_buf(p.active_isa.canonical_name()),
        };
        Ok(())
    })
}

/// Returns the Linux Transparent Huge Page allocation threshold (`THP_THRESHOLD_BYTES`).
#[no_mangle]
pub extern "C" fn synop_hal_thp_threshold_bytes() -> usize {
    THP_THRESHOLD_BYTES
}

/// Returns the live OS virtual memory page size in bytes (`OsPal::os_page_size()`).
#[no_mangle]
pub extern "C" fn synop_hal_os_page_size() -> usize {
    OsPal::os_page_size()
}

/// Generates a cryptographically secure random `u64` via OS CSPRNG.
#[no_mangle]
pub extern "C" fn synop_hal_csprng_u64(out: *mut u64) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out, "out")?;
        let val = Csprng::next_u64()
            .map_err(|e| (SYNOP_ERR_COMPUTE, format!("CSPRNG error: {e:?}")))?;
        *out_ref = val;
        Ok(())
    })
}

/// Fills `out_buf[0..len]` with cryptographically secure random bytes via OS CSPRNG.
#[no_mangle]
pub extern "C" fn synop_hal_csprng_bytes(out_buf: *mut u8, len: usize) -> SynopStatus {
    ffi_guard(|| {
        let dst = require_slice_mut(out_buf, len, "out_buf")?;
        Csprng::fill_bytes(dst)
            .map_err(|e| (SYNOP_ERR_COMPUTE, format!("CSPRNG fill error: {e:?}")))
    })
}

/// Joins `base_cstr` and `rel_cstr` under the ZIP-slip confinement firewall (`PathNormalizer::join_confined`).
/// Writes byte length (excluding NUL) to `out_len` if non-null, and NUL-terminated UTF-8 path to `out_buf`.
#[no_mangle]
pub extern "C" fn synop_hal_join_confined_path(
    base_cstr: *const c_char,
    rel_cstr: *const c_char,
    out_buf: *mut c_char,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let base_dir = require_cstr(base_cstr, "base_cstr")?;
        let rel_entry = require_cstr(rel_cstr, "rel_cstr")?;
        let joined = PathNormalizer::join_confined(Path::new(base_dir), rel_entry)
            .map_err(|e| (SYNOP_ERR_INVALID_ARG, format!("confined path violation: {e:?}")))?;
        let joined_str = joined.to_string_lossy();
        let bytes = joined_str.as_bytes();
        if let Some(olen) = NonNull::new(out_len) {
            // SAFETY: `olen` is non-null and writable per C API contract.
            unsafe {
                *olen.as_ptr() = bytes.len();
            }
        }
        let dst = require_slice_mut(out_buf as *mut u8, cap, "out_buf")?;
        if cap < bytes.len() + 1 {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("out_buf too small: need {}, got {cap}", bytes.len() + 1),
            ));
        }
        dst[..bytes.len()].copy_from_slice(bytes);
        dst[bytes.len()] = 0;
        Ok(())
    })
}

/// Captures the current process PID & fork-epoch stamp (`ForkEpochStamp::current()`).
#[no_mangle]
pub extern "C" fn synop_hal_fork_epoch_stamp(out: *mut SynopForkEpochInfo) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out, "out")?;
        let s = ForkEpochStamp::current();
        *out_ref = SynopForkEpochInfo {
            generation: s.epoch,
            pid: s.pid,
            is_valid_in_current_process: u8::from(s.verify_current().is_ok()),
            _pad0: [0; 3],
        };
        Ok(())
    })
}

// ============================================================================
// 3. Launch Grid Validation
// ============================================================================

/// Validates a 3D kernel launch grid (`LaunchGrid::new_3d` + `validate`).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_hal_validate_launch_grid(
    gx: u32,
    gy: u32,
    gz: u32,
    bx: u32,
    by: u32,
    bz: u32,
    shared_mem: u32,
    out: *mut SynopLaunchGridInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out, "out")?;
        let g = LaunchGrid::new_3d([gx, gy, gz], [bx, by, bz], shared_mem);
        g.validate().map_err(map_hal_err)?;
        *out_ref = to_launch_grid_info(&g);
        Ok(())
    })
}

/// Validates a 3D kernel launch grid with Hopper/Blackwell CTA cluster dimensions.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_hal_validate_launch_grid_with_cluster(
    gx: u32,
    gy: u32,
    gz: u32,
    bx: u32,
    by: u32,
    bz: u32,
    cx: u16,
    cy: u16,
    cz: u16,
    shared_mem: u32,
    out: *mut SynopLaunchGridInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out, "out")?;
        let g = LaunchGrid::new_3d([gx, gy, gz], [bx, by, bz], shared_mem)
            .with_cluster([cx, cy, cz]);
        g.validate().map_err(map_hal_err)?;
        *out_ref = to_launch_grid_info(&g);
        Ok(())
    })
}

// ============================================================================
// 4. Device Enumeration, Capabilities & Registry
// ============================================================================

/// Populates `out` with capability metadata for CPU device ordinal 0.
#[no_mangle]
pub extern "C" fn synop_hal_cpu_device_info(out: *mut SynopDeviceInfo) -> SynopStatus {
    synop_hal_cpu_device_info_at(0, out)
}

/// Populates `out` with capability metadata for CPU device `ordinal`.
#[no_mangle]
pub extern "C" fn synop_hal_cpu_device_info_at(
    ordinal: u32,
    out: *mut SynopDeviceInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out, "out")?;
        let dev: Arc<dyn HardwareDevice> = CpuDevice::new(ordinal);
        *out_ref = to_device_info(dev.capabilities());
        Ok(())
    })
}

/// Queries whether the CPU device natively supports `dtype_cstr`.
#[no_mangle]
pub extern "C" fn synop_hal_cpu_supports_native_dtype(
    dtype_cstr: *const c_char,
    out_bool: *mut bool,
) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out_bool, "out_bool")?;
        let dtype_name = require_cstr(dtype_cstr, "dtype_cstr")?;
        let dt = parse_dtype(dtype_name)?;
        let dev: Arc<dyn HardwareDevice> = CpuDevice::new(0);
        *out_ref = dev.capabilities().supports_native_dtype(dt);
        Ok(())
    })
}

/// Queries whether the CPU device reports tensor-core support for `dtype_cstr`.
#[no_mangle]
pub extern "C" fn synop_hal_cpu_supports_tensor_core(
    dtype_cstr: *const c_char,
    out_bool: *mut bool,
) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out_bool, "out_bool")?;
        let dtype_name = require_cstr(dtype_cstr, "dtype_cstr")?;
        let dt = parse_dtype(dtype_name)?;
        let dev: Arc<dyn HardwareDevice> = CpuDevice::new(0);
        *out_ref = dev.capabilities().supports_tensor_core(dt);
        Ok(())
    })
}

/// Enumerates all available HAL devices into `out_buf[0..cap]` and writes total count to `out_count`.
/// Passing `out_buf == NULL` with `cap == 0` and non-null `out_count` queries the device count cleanly.
#[no_mangle]
pub extern "C" fn synop_hal_enumerate_devices(
    out_buf: *mut SynopDeviceInfo,
    cap: usize,
    out_count: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let devs = enumerate_all_devices().map_err(map_hal_err)?;
        let total = devs.len();
        if let Some(oc) = NonNull::new(out_count) {
            // SAFETY: `oc` is non-null and writable per C API contract.
            unsafe {
                *oc.as_ptr() = total;
            }
        }
        if out_buf.is_null() && cap == 0 {
            if out_count.is_null() {
                return Err((
                    SYNOP_ERR_NULL_POINTER,
                    "both out_buf and out_count are null".to_string(),
                ));
            }
            return Ok(());
        }
        let dst = require_slice_mut(out_buf, cap, "out_buf")?;
        if cap < total {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("out_buf capacity {cap} < device count {total}"),
            ));
        }
        for (slot, dev) in dst.iter_mut().zip(devs.iter()) {
            *slot = to_device_info(dev.capabilities());
        }
        Ok(())
    })
}

/// Returns the number of OOT/custom devices registered in `HalDeviceRegistry`.
#[no_mangle]
pub extern "C" fn synop_hal_registry_device_count() -> u32 {
    let _pool = CpuWorkStealingPool::new(1);
    HalDeviceRegistry::registered_devices().len() as u32
}

// ============================================================================
// 5. BLIS GEMM F32 & MXCSR DenormalGuard
// ============================================================================

/// Multi-core BLIS 6x16 F32 GEMM: `C = alpha * A * B + beta * C` (`A: [m, k]`, `B: [k, n]`, `C: [m, n]`).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_hal_blis_gemm_f32(
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: *const f32,
    a_len: usize,
    b: *const f32,
    b_len: usize,
    beta: f32,
    c_out: *mut f32,
    c_len: usize,
) -> SynopStatus {
    ffi_guard(|| {
        if !alpha.is_finite() || !beta.is_finite() {
            return Err((
                SYNOP_ERR_NON_FINITE,
                format!("non-finite BLIS GEMM scalar: alpha={alpha}, beta={beta}"),
            ));
        }
        let req_a = m
            .checked_mul(k)
            .ok_or_else(|| (SYNOP_ERR_INVALID_ARG, "m * k overflow".to_string()))?;
        let req_b = k
            .checked_mul(n)
            .ok_or_else(|| (SYNOP_ERR_INVALID_ARG, "k * n overflow".to_string()))?;
        let req_c = m
            .checked_mul(n)
            .ok_or_else(|| (SYNOP_ERR_INVALID_ARG, "m * n overflow".to_string()))?;
        let a_s = require_slice(a, a_len, "a")?;
        let b_s = require_slice(b, b_len, "b")?;
        let c_s = require_slice_mut(c_out, c_len, "c_out")?;
        if a_s.len() != req_a || b_s.len() != req_b || c_s.len() != req_c {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!(
                    "BLIS GEMM length mismatch: expected a={req_a}, b={req_b}, c={req_c}; got a={}, b={}, c={}",
                    a_s.len(),
                    b_s.len(),
                    c_s.len()
                ),
            ));
        }
        rust_blis_gemm_f32(m, n, k, alpha, a_s, k, b_s, n, beta, c_s, n);
        Ok(())
    })
}

/// Verifies RAII entry and restoration of `DenormalGuard` for both `FlushToZero` and `Preserve`.
#[no_mangle]
pub extern "C" fn synop_hal_verify_denormal_guard(out_ok: *mut bool) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out_ok, "out_ok")?;
        let ok_ftz = {
            let guard = DenormalGuard::enter(DenormalMode::FlushToZero);
            guard.applied_mode() == DenormalMode::FlushToZero
        };
        let ok_preserve = {
            let guard = DenormalGuard::enter(DenormalMode::Preserve);
            guard.applied_mode() == DenormalMode::Preserve
        };
        *out_ref = ok_ftz && ok_preserve;
        Ok(())
    })
}
