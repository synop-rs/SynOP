//! Hardware accelerator backends (`057`–`063`):
//! - `057`–`058`: NVIDIA CUDA (`libcuda.so.1`, `libnvrtc.so.12`, `libcublasLt.so.12`, `libcufft.so.11`, VMM, Graph, GreenContext)
//! - `059`: AMD ROCm / HIP (`libamdhip64.so` + `libhiprtc.so`)
//! - `060`: Apple Metal (`Metal.framework` + `libobjc.A.dylib`, UMA + MSL/metallib + `MTLSharedEvent`)
//! - `061`: Portable Vulkan 1.3 Compute (`libvulkan.so.1`, SPIR-V + storage buffers + push constants + `VkFence`)
//! - `062`: Google TPU / OpenXLA PJRT C API (`libtpu.so` / `PJRT_PLUGIN_PATH`, StableHLO/HLO)
//! - `063`: Dynamic Out-of-Tree (`DeviceKind::Oot` / `DeviceKind::Npu`) Plugin Registry

pub mod cuda;
pub mod metal;
pub mod rocm;
pub mod tpu;
pub mod vulkan;

use std::sync::{Arc, OnceLock, RwLock};

use crate::core::{DeviceKind, HalResult, HardwareDevice};
use crate::cpu::CpuDevice;

static OOT_REGISTRY: OnceLock<RwLock<Vec<Arc<dyn HardwareDevice>>>> = OnceLock::new();

fn oot_store() -> &'static RwLock<Vec<Arc<dyn HardwareDevice>>> {
    OOT_REGISTRY.get_or_init(|| RwLock::new(Vec::new()))
}

/// Process-global dynamic device registry (`063`) for Out-of-Tree (`DeviceKind::Oot`),
/// NPU (`DeviceKind::Npu`), and third-party OpenXLA PJRT plugins.
pub struct HalDeviceRegistry;

impl HalDeviceRegistry {
    /// Registers a custom `Arc<dyn HardwareDevice>` (e.g., third-party NPU/OOT/in-process PJRT).
    pub fn register_device(dev: Arc<dyn HardwareDevice>) {
        let mut g = oot_store().write().expect("oot registry poisoned");
        g.push(dev);
    }

    /// Dynamically loads an OpenXLA PJRT C API `.so` plugin from `path` and registers all
    /// addressable devices under `kind` (e.g., `DeviceKind::Tpu`, `DeviceKind::Npu`, or `DeviceKind::Oot`).
    pub fn register_pjrt_plugin(path: &str, kind: DeviceKind) -> HalResult<usize> {
        let devs = tpu::TpuDevice::enumerate_from_plugin_path(path, kind)?;
        let count = devs.len();
        let mut g = oot_store().write().expect("oot registry poisoned");
        for d in devs {
            g.push(d);
        }
        Ok(count)
    }

    /// Returns a snapshot of all dynamically registered OOT/NPU/PJRT devices.
    pub fn registered_devices() -> Vec<Arc<dyn HardwareDevice>> {
        oot_store()
            .read()
            .expect("oot registry poisoned")
            .clone()
    }

    /// Clears dynamically registered OOT devices (primarily for isolated test teardown).
    pub fn clear_registered() {
        oot_store().write().expect("oot registry poisoned").clear();
    }
}

/// Probes and enumerates every available hardware device across CPU, CUDA, ROCm, Metal, Vulkan,
/// Google TPU (PJRT), and dynamically registered OOT/NPU plugins into a unified
/// `Vec<Arc<dyn HardwareDevice>>` (never panics on missing vendor drivers).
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
    for d in tpu::TpuDevice::enumerate_all()? {
        devices.push(d);
    }
    for d in HalDeviceRegistry::registered_devices() {
        devices.push(d);
    }
    Ok(devices)
}
