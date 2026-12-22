//! CUDA Virtual Memory Management (`cuMem*` VMM API) powering expandable VRAM segments.

use core::ffi::{c_int, c_void};
use std::sync::Arc;

use crate::accel::cuda::driver::{CudaDevice, CudaDriverApiVTable, CudaPrimaryContext};
use crate::core::{DeviceHandle, HalResult, HardwareDevice};

// ============================================================================
// CudaVmmService (PyTorch expandable_segments equivalent via cuMem* VMM API)
// ============================================================================

const CU_MEM_ALLOCATION_TYPE_PINNED: c_int = 1;
const CU_MEM_LOCATION_TYPE_DEVICE: c_int = 1;
const CU_MEM_ACCESS_FLAGS_PROT_READWRITE: c_int = 3;
const CU_MEM_ALLOC_GRANULARITY_MINIMUM: c_int = 0;
const CU_MEM_ALLOC_GRANULARITY_RECOMMENDED: c_int = 1;

#[repr(C)]
#[derive(Clone, Copy)]
struct CuMemLocation {
    type_: c_int,
    id: c_int,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CuMemAllocFlags {
    compression_type: u8,
    gpu_direct_rdma_capable: u8,
    usage: u16,
    reserved: [u8; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CuMemAllocationProp {
    type_: c_int,
    requested_handle_types: c_int,
    location: CuMemLocation,
    win32_handle_metadata: *mut c_void,
    alloc_flags: CuMemAllocFlags,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CuMemAccessDesc {
    location: CuMemLocation,
    flags: c_int,
}

/// Reserved virtual address range on GPU (zero physical VRAM consumed until mapped).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VmmVaRange {
    pub base_va: u64,
    pub len: usize,
}

/// Physical GPU memory allocation handle (`CUmemGenericAllocationHandle`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VmmPhysHandle {
    pub raw_handle: u64,
    pub len: usize,
}

/// CUDA Virtual Memory Management service (`058`, powers PyTorch-style expandable VRAM segments).
pub struct CudaVmmService {
    device: DeviceHandle,
    cu_device: c_int,
    min_granularity: usize,
    rec_granularity: usize,
    primary_ctx: Arc<CudaPrimaryContext>,
    vtable: Arc<CudaDriverApiVTable>,
}

impl CudaVmmService {
    pub fn new(dev: &CudaDevice) -> HalResult<Arc<Self>> {
        let primary_ctx = dev.primary_ctx();
        let vtable = dev.driver_vtable();
        primary_ctx.bind_current().map_err(|e| e.into_hal(dev.handle()))?;

        let prop = Self::make_prop(dev.cu_device());
        let mut min_g: usize = 0;
        let mut rec_g: usize = 0;
        // SAFETY: exact `CUmemAllocationProp` ABI layout verified against CUDA 12.4 `cuda.h`.
        let rc1 = unsafe {
            (vtable.cu_mem_get_alloc_granularity)(
                &mut min_g,
                (&prop as *const CuMemAllocationProp) as *const c_void,
                CU_MEM_ALLOC_GRANULARITY_MINIMUM,
            )
        };
        vtable
            .check_rc(rc1, "cuMemGetAllocationGranularity(MIN)")
            .map_err(|e| e.into_hal(dev.handle()))?;
        let rc2 = unsafe {
            (vtable.cu_mem_get_alloc_granularity)(
                &mut rec_g,
                (&prop as *const CuMemAllocationProp) as *const c_void,
                CU_MEM_ALLOC_GRANULARITY_RECOMMENDED,
            )
        };
        vtable
            .check_rc(rc2, "cuMemGetAllocationGranularity(REC)")
            .map_err(|e| e.into_hal(dev.handle()))?;

        Ok(Arc::new(Self {
            device: dev.handle(),
            cu_device: dev.cu_device(),
            min_granularity: min_g,
            rec_granularity: rec_g,
            primary_ctx,
            vtable,
        }))
    }

    const fn make_prop(cu_device: c_int) -> CuMemAllocationProp {
        CuMemAllocationProp {
            type_: CU_MEM_ALLOCATION_TYPE_PINNED,
            requested_handle_types: 0,
            location: CuMemLocation {
                type_: CU_MEM_LOCATION_TYPE_DEVICE,
                id: cu_device,
            },
            win32_handle_metadata: core::ptr::null_mut(),
            alloc_flags: CuMemAllocFlags {
                compression_type: 0,
                gpu_direct_rdma_capable: 0,
                usage: 0,
                reserved: [0; 4],
            },
        }
    }

    pub const fn min_granularity_bytes(&self) -> usize {
        self.min_granularity
    }

    pub const fn recommended_granularity_bytes(&self) -> usize {
        self.rec_granularity
    }

    pub fn reserve_va(&self, len: usize, align: usize, hint_va: u64) -> HalResult<VmmVaRange> {
        self.primary_ctx
            .bind_current()
            .map_err(|e| e.into_hal(self.device))?;
        let mut base_va: u64 = 0;
        let rc = unsafe { (self.vtable.cu_mem_address_reserve)(&mut base_va, len, align, hint_va, 0) };
        self.vtable
            .check_rc(rc, "cuMemAddressReserve")
            .map_err(|e| e.into_hal(self.device))?;
        Ok(VmmVaRange { base_va, len })
    }

    pub fn release_va(&self, range: VmmVaRange) -> HalResult<()> {
        self.primary_ctx
            .bind_current()
            .map_err(|e| e.into_hal(self.device))?;
        let rc = unsafe { (self.vtable.cu_mem_address_free)(range.base_va, range.len) };
        self.vtable
            .check_rc(rc, "cuMemAddressFree")
            .map_err(|e| e.into_hal(self.device))
    }

    pub fn create_physical(&self, len: usize) -> HalResult<VmmPhysHandle> {
        self.primary_ctx
            .bind_current()
            .map_err(|e| e.into_hal(self.device))?;
        let prop = Self::make_prop(self.cu_device);
        let mut raw_handle: u64 = 0;
        let rc = unsafe {
            (self.vtable.cu_mem_create)(
                &mut raw_handle,
                len,
                (&prop as *const CuMemAllocationProp) as *const c_void,
                0,
            )
        };
        self.vtable
            .check_rc(rc, "cuMemCreate")
            .map_err(|e| e.into_hal(self.device))?;
        Ok(VmmPhysHandle { raw_handle, len })
    }

    pub fn release_physical(&self, handle: VmmPhysHandle) -> HalResult<()> {
        self.primary_ctx
            .bind_current()
            .map_err(|e| e.into_hal(self.device))?;
        let rc = unsafe { (self.vtable.cu_mem_release)(handle.raw_handle) };
        self.vtable
            .check_rc(rc, "cuMemRelease")
            .map_err(|e| e.into_hal(self.device))
    }

    pub fn map_and_enable_rw(&self, va: u64, len: usize, phys: VmmPhysHandle) -> HalResult<()> {
        self.primary_ctx
            .bind_current()
            .map_err(|e| e.into_hal(self.device))?;
        let rc = unsafe { (self.vtable.cu_mem_map)(va, len, 0, phys.raw_handle, 0) };
        self.vtable
            .check_rc(rc, "cuMemMap")
            .map_err(|e| e.into_hal(self.device))?;

        let access = CuMemAccessDesc {
            location: CuMemLocation {
                type_: CU_MEM_LOCATION_TYPE_DEVICE,
                id: self.cu_device,
            },
            flags: CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
        };
        let a_rc = unsafe {
            (self.vtable.cu_mem_set_access)(
                va,
                len,
                (&access as *const CuMemAccessDesc) as *const c_void,
                1,
            )
        };
        self.vtable
            .check_rc(a_rc, "cuMemSetAccess")
            .map_err(|e| e.into_hal(self.device))
    }

    pub fn unmap(&self, va: u64, len: usize) -> HalResult<()> {
        self.primary_ctx
            .bind_current()
            .map_err(|e| e.into_hal(self.device))?;
        let rc = unsafe { (self.vtable.cu_mem_unmap)(va, len) };
        self.vtable
            .check_rc(rc, "cuMemUnmap")
            .map_err(|e| e.into_hal(self.device))
    }
}
