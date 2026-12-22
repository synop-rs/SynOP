//! CUDA 12.4+ Green Context SM partitioning (`CudaGreenContextCarveout`).

use core::ffi::{c_int, c_void};
use std::sync::Arc;

use crate::accel::cuda::driver::{CudaDevice, CudaDriverApiVTable, CudaPrimaryContext};
use crate::core::{DeviceHandle, HalResult, HardwareDevice};
use crate::pal::ForkEpochStamp;

// ============================================================================
// CudaGreenContextCarveout (CUDA 12.4+ SM Partitioning)
// ============================================================================

const CU_DEV_RESOURCE_TYPE_SM: c_int = 1;
const CU_GREEN_CTX_DEFAULT_STREAM: u32 = 1;

#[repr(C)]
#[derive(Clone, Copy)]
struct CuDevResource {
    type_: c_int,
    _internal_padding: [u8; 92],
    sm_count: u32,
    _oversize_tail: [u8; 44],
}

const _: () = {
    assert!(core::mem::size_of::<CuDevResource>() == 144);
};

impl CuDevResource {
    const ZEROED: Self = Self {
        type_: 0,
        _internal_padding: [0; 92],
        sm_count: 0,
        _oversize_tail: [0; 44],
    };
}

/// CUDA 12.4+ Green Context SM partition handle (`058`).
pub struct CudaGreenContextCarveout {
    device: DeviceHandle,
    raw_green_ctx: usize,
    total_device_sms: u32,
    carved_sms: u32,
    remaining_sms: u32,
    fork_epoch: ForkEpochStamp,
    primary_ctx: Arc<CudaPrimaryContext>,
    vtable: Arc<CudaDriverApiVTable>,
}

// SAFETY: CUgreenCtx handle is owned exclusively and destroyed in Drop.
unsafe impl Send for CudaGreenContextCarveout {}
unsafe impl Sync for CudaGreenContextCarveout {}

impl CudaGreenContextCarveout {
    /// Splits `min_sm_count` SMs from `dev` into a dedicated CUDA Green Context (CUDA 12.4+).
    pub fn carve_sms(dev: &CudaDevice, min_sm_count: u32) -> HalResult<Option<Self>> {
        let vtable = dev.driver_vtable();
        let (Some(get_res), Some(split_sm), Some(gen_desc), Some(create_gc), Some(_destroy_gc)) = (
            vtable.cu_device_get_dev_resource,
            vtable.cu_dev_sm_resource_split_by_count,
            vtable.cu_dev_resource_generate_desc,
            vtable.cu_green_ctx_create,
            vtable.cu_green_ctx_destroy,
        ) else {
            return Ok(None);
        };

        let primary_ctx = dev.primary_ctx();
        primary_ctx.bind_current().map_err(|e| e.into_hal(dev.handle()))?;

        let mut total_res = CuDevResource::ZEROED;
        // SAFETY: exact 144B `CUdevResource` struct verified against CUDA 12.4 `cuda.h`.
        let r0 = unsafe {
            get_res(
                dev.cu_device(),
                (&mut total_res as *mut CuDevResource) as *mut c_void,
                CU_DEV_RESOURCE_TYPE_SM,
            )
        };
        vtable
            .check_rc(r0, "cuDeviceGetDevResource")
            .map_err(|e| e.into_hal(dev.handle()))?;

        let mut group_res = CuDevResource::ZEROED;
        let mut remaining_res = CuDevResource::ZEROED;
        let mut nb_groups: u32 = 1;
        let r1 = unsafe {
            split_sm(
                (&mut group_res as *mut CuDevResource) as *mut c_void,
                &mut nb_groups,
                (&total_res as *const CuDevResource) as *const c_void,
                (&mut remaining_res as *mut CuDevResource) as *mut c_void,
                0,
                min_sm_count,
            )
        };
        vtable
            .check_rc(r1, "cuDevSmResourceSplitByCount")
            .map_err(|e| e.into_hal(dev.handle()))?;

        let mut desc: usize = 0;
        let r2 = unsafe {
            gen_desc(
                &mut desc,
                (&mut group_res as *mut CuDevResource) as *mut c_void,
                1,
            )
        };
        vtable
            .check_rc(r2, "cuDevResourceGenerateDesc")
            .map_err(|e| e.into_hal(dev.handle()))?;

        let mut raw_green_ctx: usize = 0;
        let r3 = unsafe {
            create_gc(
                &mut raw_green_ctx,
                desc,
                dev.cu_device(),
                CU_GREEN_CTX_DEFAULT_STREAM,
            )
        };
        vtable
            .check_rc(r3, "cuGreenCtxCreate")
            .map_err(|e| e.into_hal(dev.handle()))?;

        Ok(Some(Self {
            device: dev.handle(),
            raw_green_ctx,
            total_device_sms: total_res.sm_count,
            carved_sms: group_res.sm_count,
            remaining_sms: remaining_res.sm_count,
            fork_epoch: dev.fork_epoch(),
            primary_ctx,
            vtable,
        }))
    }

    pub const fn device(&self) -> DeviceHandle {
        self.device
    }

    pub const fn total_device_sms(&self) -> u32 {
        self.total_device_sms
    }

    pub const fn carved_sms(&self) -> u32 {
        self.carved_sms
    }

    pub const fn remaining_sms(&self) -> u32 {
        self.remaining_sms
    }

    pub const fn raw_green_ctx(&self) -> usize {
        self.raw_green_ctx
    }
}

impl Drop for CudaGreenContextCarveout {
    fn drop(&mut self) {
        if self.fork_epoch.verify_current().is_err() || self.raw_green_ctx == 0 {
            return;
        }
        if let Some(destroy_gc) = self.vtable.cu_green_ctx_destroy {
            if self.primary_ctx.bind_current().is_ok() {
                let _ = unsafe { destroy_gc(self.raw_green_ctx) };
            }
        }
    }
}
