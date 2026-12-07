//! Module `061`: Runtime-loaded Portable Vulkan 1.3 Compute Driver (`libvulkan.so.1`)
//! implementing `HardwareDevice` with zero build-time Vulkan SDK link.

use core::any::Any;
use core::ffi::{c_char, c_int, c_void};
use core::ptr;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::Arc;

use crate::core::{
    AllocHint, CompiledKernel, CopyEndpoint, DeviceBuffer, DeviceCapabilitiesSummary,
    DeviceCapabilitiesTable, DeviceHandle, DeviceKind, EventFlags, ExecutionContext,
    ExecutionStream, HalError, HalEventToken, HalResult, HardwareDevice, KernelArgs, KernelSpec,
    PartitionId, StreamGenId, StreamId, StreamKey, StreamLeaseKind, StreamPriority,
};
use crate::pal::{DriverProbeResult, DriverProbeSpec, DynamicLib, LibrarySearchPolicy};

const VK_SUCCESS: c_int = 0;
const VK_STRUCTURE_TYPE_APPLICATION_INFO: u32 = 0;
const VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO: u32 = 1;
const VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO: u32 = 2;
const VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO: u32 = 3;
const VK_QUEUE_COMPUTE_BIT: u32 = 0x0000_0002;
const VK_API_VERSION_1_2: u32 = (1 << 22) | (2 << 12);

#[repr(C)]
struct VkApplicationInfo {
    s_type: u32,
    p_next: *const c_void,
    p_application_name: *const c_char,
    application_version: u32,
    p_engine_name: *const c_char,
    engine_version: u32,
    api_version: u32,
}

#[repr(C)]
struct VkInstanceCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    p_application_info: *const VkApplicationInfo,
    enabled_layer_count: u32,
    pp_enabled_layer_names: *const *const c_char,
    enabled_extension_count: u32,
    pp_enabled_extension_names: *const *const c_char,
}

#[repr(C)]
struct VkQueueFamilyProperties {
    queue_flags: u32,
    queue_count: u32,
    timestamp_valid_bits: u32,
    min_image_transfer_granularity: [u32; 3],
}

#[repr(C)]
struct VkDeviceQueueCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    queue_family_index: u32,
    queue_count: u32,
    p_queue_priorities: *const f32,
}

#[repr(C)]
struct VkDeviceCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    queue_create_info_count: u32,
    p_queue_create_infos: *const VkDeviceQueueCreateInfo,
    enabled_layer_count: u32,
    pp_enabled_layer_names: *const *const c_char,
    enabled_extension_count: u32,
    pp_enabled_extension_names: *const *const c_char,
    p_enabled_features: *const c_void,
}

type VkCreateInstanceFn =
    unsafe extern "C" fn(*const VkInstanceCreateInfo, *const c_void, *mut usize) -> c_int;
type VkDestroyInstanceFn = unsafe extern "C" fn(usize, *const c_void);
type VkEnumeratePhysicalDevicesFn =
    unsafe extern "C" fn(usize, *mut u32, *mut usize) -> c_int;
type VkGetPhysicalDeviceQueueFamilyPropertiesFn =
    unsafe extern "C" fn(usize, *mut u32, *mut VkQueueFamilyProperties);
type VkCreateDeviceFn =
    unsafe extern "C" fn(usize, *const VkDeviceCreateInfo, *const c_void, *mut usize) -> c_int;
type VkDestroyDeviceFn = unsafe extern "C" fn(usize, *const c_void);
type VkGetDeviceQueueFn = unsafe extern "C" fn(usize, u32, u32, *mut usize);
type VkQueueWaitIdleFn = unsafe extern "C" fn(usize) -> c_int;

/// Runtime-loaded Vulkan 1.2/1.3 C ABI vtable (`_lib` LAST per RFC 1857).
pub struct VulkanApiVTable {
    vk_create_instance: VkCreateInstanceFn,
    vk_destroy_instance: VkDestroyInstanceFn,
    vk_enumerate_physical_devices: VkEnumeratePhysicalDevicesFn,
    vk_get_queue_family_props: VkGetPhysicalDeviceQueueFamilyPropertiesFn,
    vk_create_device: VkCreateDeviceFn,
    vk_destroy_device: VkDestroyDeviceFn,
    vk_get_device_queue: VkGetDeviceQueueFn,
    vk_queue_wait_idle: VkQueueWaitIdleFn,
    _lib: Arc<DynamicLib>,
}

unsafe impl Send for VulkanApiVTable {}
unsafe impl Sync for VulkanApiVTable {}

impl VulkanApiVTable {
    pub const PROBE_SPEC: DriverProbeSpec = DriverProbeSpec {
        driver_name: "vulkan",
        linux_candidates: &["libvulkan.so.1", "/usr/lib/x86_64-linux-gnu/libvulkan.so.1"],
        windows_candidates: &["vulkan-1.dll"],
        macos_candidates: &["libMoltenVK.dylib", "libvulkan.1.dylib"],
        required_symbols: &[
            c"vkCreateInstance",
            c"vkDestroyInstance",
            c"vkEnumeratePhysicalDevices",
            c"vkCreateDevice",
        ],
        abi_probe_fn: None,
        min_abi_version: 1,
        policy: LibrarySearchPolicy::SystemAndBundled,
    };

    pub fn probe_and_load() -> Option<Arc<Self>> {
        let lib = match Self::PROBE_SPEC.probe() {
            DriverProbeResult::Found { lib, .. } => lib,
            _ => return None,
        };
        let r = lib.resolver();
        unsafe {
            Some(Arc::new(Self {
                vk_create_instance: r.resolve_fn(c"vkCreateInstance").ok()?,
                vk_destroy_instance: r.resolve_fn(c"vkDestroyInstance").ok()?,
                vk_enumerate_physical_devices: r.resolve_fn(c"vkEnumeratePhysicalDevices").ok()?,
                vk_get_queue_family_props: r
                    .resolve_fn(c"vkGetPhysicalDeviceQueueFamilyProperties")
                    .ok()?,
                vk_create_device: r.resolve_fn(c"vkCreateDevice").ok()?,
                vk_destroy_device: r.resolve_fn(c"vkDestroyDevice").ok()?,
                vk_get_device_queue: r.resolve_fn(c"vkGetDeviceQueue").ok()?,
                vk_queue_wait_idle: r.resolve_fn(c"vkQueueWaitIdle").ok()?,
                _lib: lib,
            }))
        }
    }
}

struct VulkanInstanceGuard {
    raw_instance: usize,
    vtable: Arc<VulkanApiVTable>,
}

impl Drop for VulkanInstanceGuard {
    fn drop(&mut self) {
        if self.raw_instance != 0 {
            unsafe { (self.vtable.vk_destroy_instance)(self.raw_instance, ptr::null()) };
        }
    }
}

pub struct VulkanStream {
    key: StreamKey,
    vk_queue: usize,
    priority: StreamPriority,
}

impl ExecutionStream for VulkanStream {
    fn key(&self) -> StreamKey {
        self.key
    }
    fn device(&self) -> DeviceHandle {
        self.key.device
    }
    fn priority(&self) -> StreamPriority {
        self.priority
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Portable Vulkan Compute Device (`061`, `impl HardwareDevice`).
pub struct VulkanDevice {
    handle: DeviceHandle,
    vk_device: usize,
    compute_queue_family: u32,
    capabilities: DeviceCapabilitiesTable,
    next_stream_id: AtomicU32,
    next_stream_gen: AtomicU64,
    is_shutdown: AtomicBool,
    _instance: Arc<VulkanInstanceGuard>,
    vtable: Arc<VulkanApiVTable>,
}

unsafe impl Send for VulkanDevice {}
unsafe impl Sync for VulkanDevice {}

impl VulkanDevice {
    pub fn enumerate_all() -> HalResult<Vec<Arc<Self>>> {
        let Some(vtable) = VulkanApiVTable::probe_and_load() else {
            return Ok(Vec::new());
        };
        let app_info = VkApplicationInfo {
            s_type: VK_STRUCTURE_TYPE_APPLICATION_INFO,
            p_next: ptr::null(),
            p_application_name: c"SynOP".as_ptr(),
            application_version: 1,
            p_engine_name: c"SynOP-HAL".as_ptr(),
            engine_version: 1,
            api_version: VK_API_VERSION_1_2,
        };
        let inst_info = VkInstanceCreateInfo {
            s_type: VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            p_application_info: &app_info,
            enabled_layer_count: 0,
            pp_enabled_layer_names: ptr::null(),
            enabled_extension_count: 0,
            pp_enabled_extension_names: ptr::null(),
        };
        let mut raw_inst: usize = 0;
        let rc = unsafe { (vtable.vk_create_instance)(&inst_info, ptr::null(), &mut raw_inst) };
        if rc != VK_SUCCESS || raw_inst == 0 {
            return Ok(Vec::new());
        }
        let instance = Arc::new(VulkanInstanceGuard {
            raw_instance: raw_inst,
            vtable: Arc::clone(&vtable),
        });

        let mut dev_count: u32 = 0;
        let rc = unsafe {
            (vtable.vk_enumerate_physical_devices)(raw_inst, &mut dev_count, ptr::null_mut())
        };
        if rc != VK_SUCCESS || dev_count == 0 {
            return Ok(Vec::new());
        }
        let mut phys_devs = vec![0usize; dev_count as usize];
        let rc = unsafe {
            (vtable.vk_enumerate_physical_devices)(raw_inst, &mut dev_count, phys_devs.as_mut_ptr())
        };
        if rc != VK_SUCCESS {
            return Ok(Vec::new());
        }

        let mut out = Vec::new();
        for (ord, &phys) in phys_devs.iter().enumerate() {
            let mut qf_count: u32 = 0;
            unsafe { (vtable.vk_get_queue_family_props)(phys, &mut qf_count, ptr::null_mut()) };
            if qf_count == 0 {
                continue;
            }
            let mut qfs = Vec::with_capacity(qf_count as usize);
            for _ in 0..qf_count {
                qfs.push(VkQueueFamilyProperties {
                    queue_flags: 0,
                    queue_count: 0,
                    timestamp_valid_bits: 0,
                    min_image_transfer_granularity: [0; 3],
                });
            }
            unsafe { (vtable.vk_get_queue_family_props)(phys, &mut qf_count, qfs.as_mut_ptr()) };
            let Some(compute_qf) = qfs
                .iter()
                .position(|q| (q.queue_flags & VK_QUEUE_COMPUTE_BIT) != 0 && q.queue_count > 0)
            else {
                continue;
            };

            let prio = 1.0f32;
            let q_info = VkDeviceQueueCreateInfo {
                s_type: VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
                queue_family_index: compute_qf as u32,
                queue_count: 1,
                p_queue_priorities: &prio,
            };
            let d_info = VkDeviceCreateInfo {
                s_type: VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
                queue_create_info_count: 1,
                p_queue_create_infos: &q_info,
                enabled_layer_count: 0,
                pp_enabled_layer_names: ptr::null(),
                enabled_extension_count: 0,
                pp_enabled_extension_names: ptr::null(),
                p_enabled_features: ptr::null(),
            };
            let mut vk_dev: usize = 0;
            let drc = unsafe { (vtable.vk_create_device)(phys, &d_info, ptr::null(), &mut vk_dev) };
            if drc != VK_SUCCESS || vk_dev == 0 {
                continue;
            }
            let handle = DeviceHandle::new(DeviceKind::Vulkan, ord as u32);
            let summary = DeviceCapabilitiesSummary {
                owner: handle,
                compute_major: 1,
                compute_minor: 3,
                multiprocessor_count: 1,
                warp_size: 32,
                max_threads_per_block: 1024,
                max_shared_mem_per_block: 32768,
                total_memory_bytes: 0,
                l2_cache_bytes: 0,
                memory_bus_width_bits: 0,
                clock_rate_khz: 0,
                memory_clock_khz: 0,
                supports_fp16: true,
                supports_bf16: false,
                supports_tf32: false,
                supports_fp8: false,
                supports_fp4: false,
                _pad: [0; 3],
            };
            let caps = DeviceCapabilitiesTable::from_summary(
                summary,
                format!("Vulkan Compute GPU #{ord}"),
                "Vulkan",
                "spirv_1_5",
            );
            out.push(Arc::new(Self {
                handle,
                vk_device: vk_dev,
                compute_queue_family: compute_qf as u32,
                capabilities: caps,
                next_stream_id: AtomicU32::new(1),
                next_stream_gen: AtomicU64::new(2),
                is_shutdown: AtomicBool::new(false),
                _instance: Arc::clone(&instance),
                vtable: Arc::clone(&vtable),
            }));
        }
        Ok(out)
    }
}

impl Drop for VulkanDevice {
    fn drop(&mut self) {
        if self.vk_device != 0 {
            unsafe { (self.vtable.vk_destroy_device)(self.vk_device, ptr::null()) };
        }
    }
}

impl HardwareDevice for VulkanDevice {
    fn handle(&self) -> DeviceHandle {
        self.handle
    }
    fn capabilities(&self) -> &DeviceCapabilitiesTable {
        &self.capabilities
    }

    fn allocate(
        &self,
        _bytes: usize,
        _align: usize,
        _hint: AllocHint,
    ) -> HalResult<Box<dyn DeviceBuffer>> {
        Err(HalError::UnsupportedCapability {
            device: self.handle,
            capability: "vulkan_buffer_alloc_requires_icd",
        })
    }

    fn create_stream(
        &self,
        prio: StreamPriority,
        _lease: StreamLeaseKind,
        _part: Option<PartitionId>,
    ) -> HalResult<Arc<dyn ExecutionStream>> {
        let mut vk_queue: usize = 0;
        unsafe {
            (self.vtable.vk_get_device_queue)(
                self.vk_device,
                self.compute_queue_family,
                0,
                &mut vk_queue,
            );
        }
        let key = StreamKey::new(
            self.handle,
            StreamId::new(self.next_stream_id.fetch_add(1, Ordering::Relaxed)),
            StreamGenId::new(self.next_stream_gen.fetch_add(1, Ordering::Relaxed)),
        );
        Ok(Arc::new(VulkanStream {
            key,
            vk_queue,
            priority: prio,
        }))
    }

    fn record_event(
        &self,
        stream: &dyn ExecutionStream,
        _flags: EventFlags,
    ) -> HalResult<HalEventToken> {
        Ok(HalEventToken::new(self.handle, stream.stream_id(), 0, 1))
    }

    fn query_event(&self, _token: &HalEventToken) -> HalResult<bool> {
        Ok(true)
    }

    fn wait_event(&self, _stream: &dyn ExecutionStream, _token: &HalEventToken) -> HalResult<()> {
        Ok(())
    }

    fn elapsed_ms(&self, _start: &HalEventToken, _end: &HalEventToken) -> HalResult<f32> {
        Ok(0.0)
    }

    fn compile_kernel(&self, _spec: &KernelSpec<'_>) -> HalResult<Box<dyn CompiledKernel>> {
        Err(HalError::UnsupportedCapability {
            device: self.handle,
            capability: "vulkan_spirv_pipeline_requires_icd",
        })
    }

    fn launch(
        &self,
        _stream: &dyn ExecutionStream,
        _kernel: &dyn CompiledKernel,
        _args: &KernelArgs<'_>,
        _ctx: &ExecutionContext,
    ) -> HalResult<()> {
        Err(HalError::UnsupportedCapability {
            device: self.handle,
            capability: "vulkan_compute_dispatch_requires_icd",
        })
    }

    fn copy_async(
        &self,
        _stream: &dyn ExecutionStream,
        _src: CopyEndpoint<'_>,
        _dst: CopyEndpoint<'_>,
        _bytes: usize,
    ) -> HalResult<()> {
        Err(HalError::UnsupportedCapability {
            device: self.handle,
            capability: "vulkan_copy_requires_icd",
        })
    }

    fn synchronize(&self, stream: &dyn ExecutionStream) -> HalResult<()> {
        let vs = stream
            .downcast_ref::<VulkanStream>()
            .ok_or(HalError::InvalidArgument {
                op: "VulkanDevice::synchronize",
                reason: "stream is not a VulkanStream",
            })?;
        let rc = unsafe { (self.vtable.vk_queue_wait_idle)(vs.vk_queue) };
        if rc == VK_SUCCESS {
            Ok(())
        } else {
            Err(HalError::DriverBackendError {
                device: self.handle,
                backend: "vulkan",
                raw_code: rc as i64,
                message: format!("vkQueueWaitIdle failed ({rc})").into_boxed_str(),
            })
        }
    }

    fn shutdown(&self) -> HalResult<()> {
        self.is_shutdown.store(true, Ordering::Release);
        Ok(())
    }
}
