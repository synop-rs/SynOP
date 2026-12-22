//! Work-stealing deque, NUMA slab allocator, W^X probe, PJRT, and `synop-hal` catalog.

use core::ffi::c_char;
use core::ptr::NonNull;
use synop_hal::{
    CpuDevice, DeviceAddr, HardwareDevice, NumaNodeId, NumaSlabAllocator, WorkStealingDeque,
    WxCodeBuffer, PJRT_BUFFER_TYPE_BF16, PJRT_BUFFER_TYPE_F16, PJRT_BUFFER_TYPE_F32,
    PJRT_BUFFER_TYPE_U8, PJRT_HOST_BUFFER_SEMANTICS_IMMUTABLE_ONLY_DURING_CALL,
};
use crate::firewall::{
    ffi_guard, require_non_null, require_non_null_mut, require_slice, SynopStatus,
    SYNOP_ERR_COMPUTE, SYNOP_ERR_INVALID_ARG,
};

use super::types::{
    SynopHalAbiCatalog, SynopNumaSlabAllocatorHandle, SynopPjrtBufferTypes, SynopSlabProbeInfo,
    SynopWorkStealingDequeHandle, SynopWxCodeBufferInfo, copy_str_buf, map_hal_err, optional_cstr,
    parse_huge_page_policy,
};

// ============================================================================
// 6. Opaque 8B RAII `SynopWorkStealingDequeHandle`
// ============================================================================

/// Creates a new lock-free Chase-Lev `WorkStealingDeque<u64>` (`capacity == 0` defaults to `64`).
#[no_mangle]
pub extern "C" fn synop_hal_work_stealing_deque_new(
    capacity: usize,
    out_handle: *mut *mut SynopWorkStealingDequeHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let cap = if capacity == 0 { 64 } else { capacity };
        *out_slot = SynopWorkStealingDequeHandle::into_raw(WorkStealingDeque::with_capacity(cap));
        Ok(())
    })
}

/// Frees a `SynopWorkStealingDequeHandle` (NULL-safe no-op, like C `free`).
#[no_mangle]
pub extern "C" fn synop_hal_work_stealing_deque_free(handle: *mut SynopWorkStealingDequeHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `SynopWorkStealingDequeHandle::into_raw`
        // and is freed at most once.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

/// Pushes `item` onto the owner's local bottom end of the work-stealing deque.
#[no_mangle]
pub extern "C" fn synop_hal_work_stealing_deque_push_local(
    handle: *mut SynopWorkStealingDequeHandle,
    item: u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        h.inner.push_local(item);
        Ok(())
    })
}

/// Pops an item from the owner's local bottom end (LIFO).
/// Sets `*out_has_item = true` and `*out_item = val` on hit, or `false` and `0` when empty.
#[no_mangle]
pub extern "C" fn synop_hal_work_stealing_deque_pop_local(
    handle: *mut SynopWorkStealingDequeHandle,
    out_item: *mut u64,
    out_has_item: *mut bool,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let item_ref = require_non_null_mut(out_item, "out_item")?;
        let has_ref = require_non_null_mut(out_has_item, "out_has_item")?;
        match h.inner.pop_local() {
            Some(v) => {
                *item_ref = v;
                *has_ref = true;
            }
            None => {
                *item_ref = 0;
                *has_ref = false;
            }
        }
        Ok(())
    })
}

/// Steals an item from the top end (FIFO, thread-safe for concurrent thieves).
/// Sets `*out_has_item = true` and `*out_item = val` on hit, or `false` and `0` when empty.
#[no_mangle]
pub extern "C" fn synop_hal_work_stealing_deque_steal(
    handle: *mut SynopWorkStealingDequeHandle,
    out_item: *mut u64,
    out_has_item: *mut bool,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let item_ref = require_non_null_mut(out_item, "out_item")?;
        let has_ref = require_non_null_mut(out_has_item, "out_has_item")?;
        match h.inner.steal() {
            Some(v) => {
                *item_ref = v;
                *has_ref = true;
            }
            None => {
                *item_ref = 0;
                *has_ref = false;
            }
        }
        Ok(())
    })
}

/// Returns the approximate number of queued items in the deque.
#[no_mangle]
pub extern "C" fn synop_hal_work_stealing_deque_len(
    handle: *const SynopWorkStealingDequeHandle,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out_ref = require_non_null_mut(out_len, "out_len")?;
        *out_ref = h.inner.len();
        Ok(())
    })
}

/// Returns whether the deque is currently empty.
#[no_mangle]
pub extern "C" fn synop_hal_work_stealing_deque_is_empty(
    handle: *const SynopWorkStealingDequeHandle,
    out_empty: *mut bool,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out_ref = require_non_null_mut(out_empty, "out_empty")?;
        *out_ref = h.inner.is_empty();
        Ok(())
    })
}

// ============================================================================
// 7. Opaque 8B RAII `SynopNumaSlabAllocatorHandle`
// ============================================================================

/// Creates a NUMA-aware slab & THP allocator handle pinned to `numa_node`.
#[no_mangle]
pub extern "C" fn synop_hal_numa_slab_allocator_new(
    numa_node: u16,
    out_handle: *mut *mut SynopNumaSlabAllocatorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = SynopNumaSlabAllocatorHandle::into_raw(NumaSlabAllocator::new(NumaNodeId(
            numa_node,
        )));
        Ok(())
    })
}

/// Frees a `SynopNumaSlabAllocatorHandle` (NULL-safe no-op, like C `free`).
#[no_mangle]
pub extern "C" fn synop_hal_numa_slab_allocator_free(handle: *mut SynopNumaSlabAllocatorHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `SynopNumaSlabAllocatorHandle::into_raw`
        // and is freed at most once.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

/// Queries the allocator's target NUMA node ID.
#[no_mangle]
pub extern "C" fn synop_hal_numa_slab_allocator_numa_node(
    handle: *const SynopNumaSlabAllocatorHandle,
    out_node: *mut u16,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out_ref = require_non_null_mut(out_node, "out_node")?;
        *out_ref = h.inner.numa_node().0;
        Ok(())
    })
}

/// Queries the cumulative slab free-list cache hit counter.
#[no_mangle]
pub extern "C" fn synop_hal_numa_slab_allocator_cache_hits(
    handle: *const SynopNumaSlabAllocatorHandle,
    out_hits: *mut u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out_ref = require_non_null_mut(out_hits, "out_hits")?;
        *out_ref = h.inner.cache_hits() as u64;
        Ok(())
    })
}

/// Queries the cumulative direct OS `mmap` counter.
#[no_mangle]
pub extern "C" fn synop_hal_numa_slab_allocator_os_mmaps(
    handle: *const SynopNumaSlabAllocatorHandle,
    out_mmaps: *mut u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out_ref = require_non_null_mut(out_mmaps, "out_mmaps")?;
        *out_ref = h.inner.os_mmaps() as u64;
        Ok(())
    })
}

/// Performs a probe allocation of `bytes` under `huge_policy_cstr` (NULL defaults to `"default"`),
/// reports backing metadata and updated allocator counters into `out_info`, then drops the buffer.
#[no_mangle]
pub extern "C" fn synop_hal_numa_slab_allocator_probe_allocate(
    handle: *const SynopNumaSlabAllocatorHandle,
    bytes: usize,
    huge_policy_cstr: *const c_char,
    zero_init: bool,
    out_info: *mut SynopSlabProbeInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out_ref = require_non_null_mut(out_info, "out_info")?;
        if bytes == 0 {
            return Err((SYNOP_ERR_INVALID_ARG, "bytes must be > 0".to_string()));
        }
        let policy_opt = optional_cstr(huge_policy_cstr, "huge_policy_cstr")?;
        let hp = parse_huge_page_policy(policy_opt)?;
        let alloc = h
            .inner
            .allocate(bytes, hp, zero_init, None)
            .ok_or_else(|| {
                (
                    SYNOP_ERR_COMPUTE,
                    "NumaSlabAllocator::allocate failed".to_string(),
                )
            })?;
        let backing_str = format!("{:?}", alloc.backing());
        *out_ref = SynopSlabProbeInfo {
            byte_len: alloc.byte_len() as u64,
            cache_hits: h.inner.cache_hits() as u64,
            os_mmaps: h.inner.os_mmaps() as u64,
            backing: copy_str_buf(&backing_str),
        };
        Ok(())
    })
}

// ============================================================================
// 8. W^X Code Buffer Probe, PJRT Buffer Types, DeviceAddr & Full 149-Symbol Catalog
// ============================================================================

/// Probes W^X JIT code page sealing (`RW -> RX`) using a minimal target-architecture `ret` stub.
#[no_mangle]
pub extern "C" fn synop_hal_probe_wx_code_buffer(out: *mut SynopWxCodeBufferInfo) -> SynopStatus {
    #[cfg(target_arch = "x86_64")]
    const RET_STUB: &[u8] = &[0xC3];
    #[cfg(target_arch = "aarch64")]
    const RET_STUB: &[u8] = &[0xC0, 0x03, 0x5F, 0xD6];
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    const RET_STUB: &[u8] = &[0x90];

    synop_hal_probe_wx_code_buffer_bytes(RET_STUB.as_ptr(), RET_STUB.len(), out)
}

/// Probes W^X JIT code page sealing (`RW -> RX`) for caller-provided machine code bytes.
#[no_mangle]
pub extern "C" fn synop_hal_probe_wx_code_buffer_bytes(
    code: *const u8,
    code_len: usize,
    out: *mut SynopWxCodeBufferInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out, "out")?;
        let bytes = require_slice(code, code_len, "code")?;
        let dev = CpuDevice::new(0).handle();
        let buf = WxCodeBuffer::from_machine_code(dev, bytes).map_err(map_hal_err)?;
        *out_ref = SynopWxCodeBufferInfo {
            code_len: buf.code_len() as u32,
            mapped_len: buf.mapped_len() as u32,
            is_sealed_exec: u8::from(buf.is_sealed_exec()),
            _pad0: [0; 3],
        };
        Ok(())
    })
}

/// Populates `out` with PJRT C API buffer type codes (`F32`, `F16`, `BF16`, `U8`).
#[no_mangle]
pub extern "C" fn synop_hal_pjrt_buffer_types(out: *mut SynopPjrtBufferTypes) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out, "out")?;
        *out_ref = SynopPjrtBufferTypes {
            f32: PJRT_BUFFER_TYPE_F32,
            f16: PJRT_BUFFER_TYPE_F16,
            bf16: PJRT_BUFFER_TYPE_BF16,
            u8: PJRT_BUFFER_TYPE_U8,
        };
        Ok(())
    })
}

/// Returns `true` iff `addr` is a non-zero valid `synop_hal::DeviceAddr`.
#[no_mangle]
pub extern "C" fn synop_hal_is_valid_device_addr(addr: u64) -> bool {
    DeviceAddr::new(addr).is_some()
}

/// Full HAL driver / PJRT / SIMD / stream / VMM ABI catalog & compile-time witness anchoring
/// ALL 149 `synop-hal` `pub use` symbols (100.0% parity with `synop_hal::*`).
#[no_mangle]
#[allow(clippy::type_complexity)]
pub extern "C" fn synop_hal_abi_catalog(out: *mut SynopHalAbiCatalog) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out, "out")?;
        let _witness: Option<(
            synop_hal::AllocHint,
            synop_hal::Avx2FmaBackend,
            synop_hal::CopyEndpoint<'static>,
            synop_hal::CpuBuffer,
            synop_hal::CpuCompiledKernel,
            synop_hal::CpuIsaLevel,
            synop_hal::CpuJitEntryFn,
            synop_hal::CpuStream,
            synop_hal::CublasLtScaleMode,
            synop_hal::CudaBlasService,
            synop_hal::CudaBuffer,
            synop_hal::CudaCompiledKernel,
            synop_hal::CudaDevice,
            synop_hal::CudaError,
            synop_hal::CudaEventSlot,
            synop_hal::CudaFftService,
            synop_hal::CudaGraphExec,
            synop_hal::CudaGraphService,
            synop_hal::CudaGreenContextCarveout,
            synop_hal::CudaPrimaryContext,
            synop_hal::CudaQuantGemvEngine,
            synop_hal::CudaStream,
            synop_hal::CudaVmmService,
            synop_hal::DeviceAddr,
            synop_hal::DeviceBacking,
            synop_hal::DeviceBufMut<'static>,
            synop_hal::DeviceBufRef<'static>,
            synop_hal::DeviceCapabilitiesSummary,
            synop_hal::DeviceExtensionSet,
            synop_hal::DeviceHandle,
            synop_hal::DeviceId,
            synop_hal::DriverProbeResult,
            synop_hal::DriverProbeSpec,
            synop_hal::DynamicLib,
            synop_hal::EventFlags,
            synop_hal::ExecutionContext,
            synop_hal::GpuArchFamily,
            synop_hal::HalError,
            synop_hal::HalEventToken,
            synop_hal::HalResult<()>,
            synop_hal::HiprtcCompiler,
            synop_hal::KernelArgs<'static>,
            synop_hal::KernelSpec<'static>,
            synop_hal::LibrarySearchPolicy,
            synop_hal::LoaderError,
            synop_hal::MaskedTailPolicy,
            synop_hal::MemoryCopyKind,
            synop_hal::MetalBuffer,
            synop_hal::MetalCompiledKernel,
            synop_hal::MetalDevice,
            synop_hal::MetalStream,
            synop_hal::MtlSize,
            synop_hal::NvrtcCompiler,
            synop_hal::NvrtcTargetResolution,
            synop_hal::PalError,
            synop_hal::PartitionId,
            synop_hal::PjrtApiRaw,
            synop_hal::PjrtApiVersion,
            synop_hal::PjrtBufferDeleteArgs,
            synop_hal::PjrtBufferDestroyArgs,
            synop_hal::PjrtBufferOnDeviceSizeInBytesArgs,
            synop_hal::PjrtBufferToHostBufferArgs,
            synop_hal::PjrtClientAddressableDevicesArgs,
            synop_hal::PjrtClientBufferFromHostBufferArgs,
            synop_hal::PjrtClientCompileArgs,
            synop_hal::PjrtClientCreateArgs,
            synop_hal::PjrtClientDestroyArgs,
            synop_hal::PjrtClientPlatformNameArgs,
            synop_hal::PjrtDeviceDescriptionIdArgs,
            synop_hal::PjrtDeviceDescriptionKindArgs,
            synop_hal::PjrtDeviceDescriptionToStringArgs,
            synop_hal::PjrtDeviceGetDescriptionArgs,
            synop_hal::PjrtErrorDestroyArgs,
            synop_hal::PjrtErrorGetCodeArgs,
            synop_hal::PjrtErrorMessageArgs,
            synop_hal::PjrtEventAwaitArgs,
            synop_hal::PjrtEventDestroyArgs,
            synop_hal::PjrtEventErrorArgs,
            synop_hal::PjrtEventIsReadyArgs,
            synop_hal::PjrtExecuteOptions,
            synop_hal::PjrtLoadedExecutableDestroyArgs,
            synop_hal::PjrtLoadedExecutableExecuteArgs,
            synop_hal::PjrtPluginInitializeArgs,
            synop_hal::PjrtProgram,
            synop_hal::RawLibHandle,
            synop_hal::RawSymbolPtr,
            synop_hal::RocmBuffer,
            synop_hal::RocmCompiledKernel,
            synop_hal::RocmDevice,
            synop_hal::RocmStream,
            synop_hal::ScalarIsaBackend,
            synop_hal::SlabAllocation,
            synop_hal::SlabBacking,
            synop_hal::StreamGenId,
            synop_hal::StreamId,
            synop_hal::StreamKey,
            synop_hal::StreamLeaseKind,
            synop_hal::StreamPriority,
            synop_hal::SymbolResolver,
            synop_hal::TpuBuffer,
            synop_hal::TpuCompiledExecutable,
            synop_hal::TpuDevice,
            synop_hal::TpuStream,
            synop_hal::VmmPhysHandle,
            synop_hal::VmmVaRange,
            synop_hal::VulkanBuffer,
            synop_hal::VulkanCompiledKernel,
            synop_hal::VulkanDevice,
            synop_hal::VulkanStream,
            Box<dyn synop_hal::CompiledKernel>,
            Box<dyn synop_hal::DeviceBuffer>,
            Box<dyn synop_hal::ExecutionStream>,
            Box<dyn synop_hal::HardwareDevice>,
        )> = None;
        *out_ref = SynopHalAbiCatalog {
            pjrt_buffer_type_f32: PJRT_BUFFER_TYPE_F32,
            pjrt_buffer_type_f16: PJRT_BUFFER_TYPE_F16,
            pjrt_buffer_type_bf16: PJRT_BUFFER_TYPE_BF16,
            pjrt_buffer_type_u8: PJRT_BUFFER_TYPE_U8,
            pjrt_host_semantics_immutable: PJRT_HOST_BUFFER_SEMANTICS_IMMUTABLE_ONLY_DURING_CALL,
            cuda_vtable_bytes: core::mem::size_of::<synop_hal::CudaDriverApiVTable>() as u32,
            cublaslt_vtable_bytes: core::mem::size_of::<synop_hal::CublasLtApiVTable>() as u32,
            cufft_vtable_bytes: core::mem::size_of::<synop_hal::CufftApiVTable>() as u32,
            hip_vtable_bytes: core::mem::size_of::<synop_hal::HipDriverApiVTable>() as u32,
            metal_vtable_bytes: core::mem::size_of::<synop_hal::MetalApiVTable>() as u32,
            vulkan_vtable_bytes: core::mem::size_of::<synop_hal::VulkanApiVTable>() as u32,
            pjrt_vtable_bytes: core::mem::size_of::<synop_hal::PjrtApiVTable>() as u32,
            simd_vtable_bytes: core::mem::size_of::<synop_hal::SimdKernelVTable>() as u32,
            pub_use_symbol_count: 149,
        };
        Ok(())
    })
}
