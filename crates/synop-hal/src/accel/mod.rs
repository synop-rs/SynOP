//! Hardware accelerator backends (`057`–`061`): CUDA, ROCm/HIP, Metal, Vulkan & Unified Registry.

pub mod cuda;
pub mod metal;
pub mod rocm;
pub mod vulkan;

use std::sync::Arc;

use crate::core::{HalResult, HardwareDevice};
use crate::cpu::CpuDevice;

/// Probes and enumerates every available hardware device across CPU, CUDA, ROCm, Metal, and Vulkan
/// into a unified `Vec<Arc<dyn HardwareDevice>>` (never panics on missing vendor drivers).
pub fn enumerate_all_devices() -> HalResult<Vec<Arc<dyn HardwareDevice>>> {
    let mut devices: Vec<Arc<dyn HardwareDevice>> = Vec::new();
    devices.push(CpuDevice::new(0));
    for d in cuda::CudaDevice::enumerate_all()? {
        devices.push(d);
    }
    for d in rocm::RocmDevice::enumerate_all()? {
        devices.push(d);
    }
    for d in metal::MetalDevice::enumerate_all()? {
        devices.push(d);
    }
    for d in vulkan::VulkanDevice::enumerate_all()? {
        devices.push(d);
    }
    Ok(devices)
}
