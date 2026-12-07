//! Module `061`: Runtime-loaded Portable Vulkan 1.3 Compute Driver (`libvulkan.so.1`)
//! implementing full `HardwareDevice` (buffer/memory allocation, host-visible & `vkCmdCopyBuffer` DMA,
//! SPIR-V compute pipeline compilation, descriptor-set binding, push constants, `vkCmdDispatch`,
//! and `VkFence` synchronization — zero build-time Vulkan SDK link).

use core::any::Any;
use core::ffi::{c_char, c_int, c_void};
use core::ptr;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::ffi::CString;
use std::sync::{Arc, Mutex, RwLock};
use std::time::Instant;

use crate::core::{
    AllocHint, CompiledKernel, CopyEndpoint, DeviceBuffer, DeviceCapabilitiesSummary,
    DeviceCapabilitiesTable, DeviceHandle, DeviceKind, EventFlags, ExecutionContext,
    ExecutionStream, HalError, HalEventToken, HalResult, HardwareDevice, KernelArgs, KernelSpec,
    PartitionId, StreamGenId, StreamId, StreamKey, StreamLeaseKind, StreamPriority,
};
use crate::pal::{DriverProbeResult, DriverProbeSpec, DynamicLib, LibrarySearchPolicy};

// Vulkan 1.2/1.3 C ABI constants verified against Khronos `vulkan_core.h`.
const VK_SUCCESS: c_int = 0;
const VK_NOT_READY: c_int = 1;
const VK_STRUCTURE_TYPE_APPLICATION_INFO: u32 = 0;
const VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO: u32 = 1;
const VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO: u32 = 2;
const VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO: u32 = 3;
const VK_STRUCTURE_TYPE_SUBMIT_INFO: u32 = 4;
const VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO: u32 = 5;
const VK_STRUCTURE_TYPE_FENCE_CREATE_INFO: u32 = 8;
const VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO: u32 = 12;
const VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO: u32 = 16;
const VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO: u32 = 18;
const VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO: u32 = 29;
const VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO: u32 = 30;
const VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO: u32 = 32;
const VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO: u32 = 33;
const VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO: u32 = 34;
const VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET: u32 = 35;
const VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO: u32 = 39;
const VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO: u32 = 40;
const VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO: u32 = 42;

const VK_QUEUE_COMPUTE_BIT: u32 = 0x0000_0002;
const VK_API_VERSION_1_2: u32 = (1 << 22) | (2 << 12);
const VK_SHARING_MODE_EXCLUSIVE: u32 = 0;
const VK_BUFFER_USAGE_TRANSFER_SRC_BIT: u32 = 1;
const VK_BUFFER_USAGE_TRANSFER_DST_BIT: u32 = 2;
const VK_BUFFER_USAGE_STORAGE_BUFFER_BIT: u32 = 32;
const VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT: u32 = 1;
const VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT: u32 = 2;
const VK_MEMORY_PROPERTY_HOST_COHERENT_BIT: u32 = 4;
const VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: u32 = 7;
const VK_SHADER_STAGE_COMPUTE_BIT: u32 = 32;
const VK_PIPELINE_BIND_POINT_COMPUTE: u32 = 1;
const VK_COMMAND_BUFFER_LEVEL_PRIMARY: u32 = 0;
const VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT: u32 = 1;
const VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT: u32 = 2;
const VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT: u32 = 1;
const VK_WHOLE_SIZE: u64 = u64::MAX;

// Exact Khronos `vulkan_core.h` C ABI structs (all sizes compile-time verified against GCC C11!).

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
#[derive(Clone, Copy)]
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

#[repr(C)]
pub struct VkBufferCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    size: u64,
    usage: u32,
    sharing_mode: u32,
    queue_family_index_count: u32,
    p_queue_family_indices: *const u32,
}

#[repr(C)]
#[derive(Default, Clone, Copy)]
pub struct VkMemoryRequirements {
    size: u64,
    alignment: u64,
    memory_type_bits: u32,
}

#[repr(C)]
#[derive(Default, Clone, Copy)]
struct VkMemoryType {
    property_flags: u32,
    heap_index: u32,
}

#[repr(C)]
#[derive(Default, Clone, Copy)]
struct VkMemoryHeap {
    size: u64,
    flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkPhysicalDeviceMemoryProperties {
    memory_type_count: u32,
    memory_types: [VkMemoryType; 32],
    memory_heap_count: u32,
    memory_heaps: [VkMemoryHeap; 16],
}

impl Default for VkPhysicalDeviceMemoryProperties {
    fn default() -> Self {
        Self {
            memory_type_count: 0,
            memory_types: [VkMemoryType::default(); 32],
            memory_heap_count: 0,
            memory_heaps: [VkMemoryHeap::default(); 16],
        }
    }
}

#[repr(C)]
pub struct VkMemoryAllocateInfo {
    s_type: u32,
    p_next: *const c_void,
    allocation_size: u64,
    memory_type_index: u32,
}

#[repr(C)]
pub struct VkCommandPoolCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    queue_family_index: u32,
}

#[repr(C)]
pub struct VkCommandBufferAllocateInfo {
    s_type: u32,
    p_next: *const c_void,
    command_pool: u64,
    level: u32,
    command_buffer_count: u32,
}

#[repr(C)]
pub struct VkCommandBufferBeginInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    p_inheritance_info: *const c_void,
}

#[repr(C)]
pub struct VkBufferCopy {
    src_offset: u64,
    dst_offset: u64,
    size: u64,
}

#[repr(C)]
pub struct VkSubmitInfo {
    s_type: u32,
    p_next: *const c_void,
    wait_semaphore_count: u32,
    p_wait_semaphores: *const u64,
    p_wait_dst_stage_mask: *const u32,
    command_buffer_count: u32,
    p_command_buffers: *const usize,
    signal_semaphore_count: u32,
    p_signal_semaphores: *const u64,
}

#[repr(C)]
pub struct VkFenceCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
}

#[repr(C)]
pub struct VkShaderModuleCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    code_size: usize,
    p_code: *const u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkDescriptorSetLayoutBinding {
    binding: u32,
    descriptor_type: u32,
    descriptor_count: u32,
    stage_flags: u32,
    p_immutable_samplers: *const u64,
}

#[repr(C)]
pub struct VkDescriptorSetLayoutCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    binding_count: u32,
    p_bindings: *const VkDescriptorSetLayoutBinding,
}

#[repr(C)]
pub struct VkPushConstantRange {
    stage_flags: u32,
    offset: u32,
    size: u32,
}

#[repr(C)]
pub struct VkPipelineLayoutCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    set_layout_count: u32,
    p_set_layouts: *const u64,
    push_constant_range_count: u32,
    p_push_constant_ranges: *const VkPushConstantRange,
}

#[repr(C)]
pub struct VkPipelineShaderStageCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    stage: u32,
    module: u64,
    p_name: *const c_char,
    p_specialization_info: *const c_void,
}

#[repr(C)]
pub struct VkComputePipelineCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    stage: VkPipelineShaderStageCreateInfo,
    layout: u64,
    base_pipeline_handle: u64,
    base_pipeline_index: i32,
}

#[repr(C)]
pub struct VkDescriptorPoolSize {
    type_: u32,
    descriptor_count: u32,
}

#[repr(C)]
pub struct VkDescriptorPoolCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    max_sets: u32,
    pool_size_count: u32,
    p_pool_sizes: *const VkDescriptorPoolSize,
}

#[repr(C)]
pub struct VkDescriptorSetAllocateInfo {
    s_type: u32,
    p_next: *const c_void,
    descriptor_pool: u64,
    descriptor_set_count: u32,
    p_set_layouts: *const u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkDescriptorBufferInfo {
    buffer: u64,
    offset: u64,
    range: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkWriteDescriptorSet {
    s_type: u32,
    p_next: *const c_void,
    dst_set: u64,
    dst_binding: u32,
    dst_array_element: u32,
    descriptor_count: u32,
    descriptor_type: u32,
    p_image_info: *const c_void,
    p_buffer_info: *const VkDescriptorBufferInfo,
    p_texel_buffer_view: *const u64,
}

// Compile-time ABI size assertions verified against GCC C11 `vulkan_core.h`!
const _: () = {
    assert!(core::mem::size_of::<VkBufferCreateInfo>() == 56);
    assert!(core::mem::size_of::<VkMemoryRequirements>() == 24);
    assert!(core::mem::size_of::<VkPhysicalDeviceMemoryProperties>() == 520);
    assert!(core::mem::size_of::<VkMemoryAllocateInfo>() == 32);
    assert!(core::mem::size_of::<VkCommandPoolCreateInfo>() == 24);
    assert!(core::mem::size_of::<VkCommandBufferAllocateInfo>() == 32);
    assert!(core::mem::size_of::<VkCommandBufferBeginInfo>() == 32);
    assert!(core::mem::size_of::<VkBufferCopy>() == 24);
    assert!(core::mem::size_of::<VkSubmitInfo>() == 72);
    assert!(core::mem::size_of::<VkFenceCreateInfo>() == 24);
    assert!(core::mem::size_of::<VkShaderModuleCreateInfo>() == 40);
    assert!(core::mem::size_of::<VkDescriptorSetLayoutBinding>() == 24);
    assert!(core::mem::size_of::<VkDescriptorSetLayoutCreateInfo>() == 32);
    assert!(core::mem::size_of::<VkPushConstantRange>() == 12);
    assert!(core::mem::size_of::<VkPipelineLayoutCreateInfo>() == 48);
    assert!(core::mem::size_of::<VkPipelineShaderStageCreateInfo>() == 48);
    assert!(core::mem::size_of::<VkComputePipelineCreateInfo>() == 96);
    assert!(core::mem::size_of::<VkDescriptorPoolSize>() == 8);
    assert!(core::mem::size_of::<VkDescriptorPoolCreateInfo>() == 40);
    assert!(core::mem::size_of::<VkDescriptorSetAllocateInfo>() == 40);
    assert!(core::mem::size_of::<VkDescriptorBufferInfo>() == 24);
    assert!(core::mem::size_of::<VkWriteDescriptorSet>() == 64);
};

// Function pointer typedefs matching Khronos Vulkan 1.2/1.3 C ABI.
type VkCreateInstanceFn =
    unsafe extern "C" fn(*const VkInstanceCreateInfo, *const c_void, *mut usize) -> c_int;
type VkDestroyInstanceFn = unsafe extern "C" fn(usize, *const c_void);
type VkEnumeratePhysicalDevicesFn =
    unsafe extern "C" fn(usize, *mut u32, *mut usize) -> c_int;
type VkGetPhysicalDeviceQueueFamilyPropertiesFn =
    unsafe extern "C" fn(usize, *mut u32, *mut VkQueueFamilyProperties);
type VkGetPhysicalDeviceMemoryPropertiesFn =
    unsafe extern "C" fn(usize, *mut VkPhysicalDeviceMemoryProperties);
type VkCreateDeviceFn =
    unsafe extern "C" fn(usize, *const VkDeviceCreateInfo, *const c_void, *mut usize) -> c_int;
type VkDestroyDeviceFn = unsafe extern "C" fn(usize, *const c_void);
type VkGetDeviceQueueFn = unsafe extern "C" fn(usize, u32, u32, *mut usize);
type VkQueueSubmitFn = unsafe extern "C" fn(usize, u32, *const VkSubmitInfo, u64) -> c_int;
type VkQueueWaitIdleFn = unsafe extern "C" fn(usize) -> c_int;
type VkCreateBufferFn =
    unsafe extern "C" fn(usize, *const VkBufferCreateInfo, *const c_void, *mut u64) -> c_int;
type VkDestroyBufferFn = unsafe extern "C" fn(usize, u64, *const c_void);
type VkGetBufferMemoryRequirementsFn =
    unsafe extern "C" fn(usize, u64, *mut VkMemoryRequirements);
type VkAllocateMemoryFn =
    unsafe extern "C" fn(usize, *const VkMemoryAllocateInfo, *const c_void, *mut u64) -> c_int;
type VkFreeMemoryFn = unsafe extern "C" fn(usize, u64, *const c_void);
type VkBindBufferMemoryFn = unsafe extern "C" fn(usize, u64, u64, u64) -> c_int;
type VkMapMemoryFn =
    unsafe extern "C" fn(usize, u64, u64, u64, u32, *mut *mut c_void) -> c_int;
type VkUnmapMemoryFn = unsafe extern "C" fn(usize, u64);
type VkCreateCommandPoolFn =
    unsafe extern "C" fn(usize, *const VkCommandPoolCreateInfo, *const c_void, *mut u64) -> c_int;
type VkDestroyCommandPoolFn = unsafe extern "C" fn(usize, u64, *const c_void);
type VkAllocateCommandBuffersFn =
    unsafe extern "C" fn(usize, *const VkCommandBufferAllocateInfo, *mut usize) -> c_int;
type VkFreeCommandBuffersFn = unsafe extern "C" fn(usize, u64, u32, *const usize);
type VkBeginCommandBufferFn =
    unsafe extern "C" fn(usize, *const VkCommandBufferBeginInfo) -> c_int;
type VkEndCommandBufferFn = unsafe extern "C" fn(usize) -> c_int;
type VkCmdCopyBufferFn = unsafe extern "C" fn(usize, u64, u64, u32, *const VkBufferCopy);
type VkCmdBindPipelineFn = unsafe extern "C" fn(usize, u32, u64);
type VkCmdBindDescriptorSetsFn =
    unsafe extern "C" fn(usize, u32, u64, u32, u32, *const u64, u32, *const u32);
type VkCmdPushConstantsFn = unsafe extern "C" fn(usize, u64, u32, u32, u32, *const c_void);
type VkCmdDispatchFn = unsafe extern "C" fn(usize, u32, u32, u32);
type VkCreateFenceFn =
    unsafe extern "C" fn(usize, *const VkFenceCreateInfo, *const c_void, *mut u64) -> c_int;
type VkDestroyFenceFn = unsafe extern "C" fn(usize, u64, *const c_void);
type VkGetFenceStatusFn = unsafe extern "C" fn(usize, u64) -> c_int;
type VkWaitForFencesFn = unsafe extern "C" fn(usize, u32, *const u64, u32, u64) -> c_int;
type VkCreateShaderModuleFn =
    unsafe extern "C" fn(usize, *const VkShaderModuleCreateInfo, *const c_void, *mut u64) -> c_int;
type VkDestroyShaderModuleFn = unsafe extern "C" fn(usize, u64, *const c_void);
type VkCreateDescriptorSetLayoutFn = unsafe extern "C" fn(
    usize,
    *const VkDescriptorSetLayoutCreateInfo,
    *const c_void,
    *mut u64,
) -> c_int;
type VkDestroyDescriptorSetLayoutFn = unsafe extern "C" fn(usize, u64, *const c_void);
type VkCreatePipelineLayoutFn = unsafe extern "C" fn(
    usize,
    *const VkPipelineLayoutCreateInfo,
    *const c_void,
    *mut u64,
) -> c_int;
type VkDestroyPipelineLayoutFn = unsafe extern "C" fn(usize, u64, *const c_void);
type VkCreateComputePipelinesFn = unsafe extern "C" fn(
    usize,
    u64,
    u32,
    *const VkComputePipelineCreateInfo,
    *const c_void,
    *mut u64,
) -> c_int;
type VkDestroyPipelineFn = unsafe extern "C" fn(usize, u64, *const c_void);
type VkCreateDescriptorPoolFn = unsafe extern "C" fn(
    usize,
    *const VkDescriptorPoolCreateInfo,
    *const c_void,
    *mut u64,
) -> c_int;
type VkDestroyDescriptorPoolFn = unsafe extern "C" fn(usize, u64, *const c_void);
type VkAllocateDescriptorSetsFn =
    unsafe extern "C" fn(usize, *const VkDescriptorSetAllocateInfo, *mut u64) -> c_int;
type VkFreeDescriptorSetsFn = unsafe extern "C" fn(usize, u64, u32, *const u64) -> c_int;
type VkUpdateDescriptorSetsFn =
    unsafe extern "C" fn(usize, u32, *const VkWriteDescriptorSet, u32, *const c_void);

/// Runtime-loaded Vulkan 1.2/1.3 C ABI vtable (`_lib` LAST per RFC 1857).
pub struct VulkanApiVTable {
    vk_create_instance: VkCreateInstanceFn,
    vk_destroy_instance: VkDestroyInstanceFn,
    vk_enumerate_physical_devices: VkEnumeratePhysicalDevicesFn,
    vk_get_queue_family_props: VkGetPhysicalDeviceQueueFamilyPropertiesFn,
    vk_get_mem_props: VkGetPhysicalDeviceMemoryPropertiesFn,
    vk_create_device: VkCreateDeviceFn,
    vk_destroy_device: VkDestroyDeviceFn,
    vk_get_device_queue: VkGetDeviceQueueFn,
    vk_queue_submit: VkQueueSubmitFn,
    vk_queue_wait_idle: VkQueueWaitIdleFn,
    vk_create_buffer: VkCreateBufferFn,
    vk_destroy_buffer: VkDestroyBufferFn,
    vk_get_buffer_mem_reqs: VkGetBufferMemoryRequirementsFn,
    vk_allocate_memory: VkAllocateMemoryFn,
    vk_free_memory: VkFreeMemoryFn,
    vk_bind_buffer_memory: VkBindBufferMemoryFn,
    vk_map_memory: VkMapMemoryFn,
    vk_unmap_memory: VkUnmapMemoryFn,
    vk_create_command_pool: VkCreateCommandPoolFn,
    vk_destroy_command_pool: VkDestroyCommandPoolFn,
    vk_allocate_command_buffers: VkAllocateCommandBuffersFn,
    vk_free_command_buffers: VkFreeCommandBuffersFn,
    vk_begin_command_buffer: VkBeginCommandBufferFn,
    vk_end_command_buffer: VkEndCommandBufferFn,
    vk_cmd_copy_buffer: VkCmdCopyBufferFn,
    vk_cmd_bind_pipeline: VkCmdBindPipelineFn,
    vk_cmd_bind_descriptor_sets: VkCmdBindDescriptorSetsFn,
    vk_cmd_push_constants: VkCmdPushConstantsFn,
    vk_cmd_dispatch: VkCmdDispatchFn,
    vk_create_fence: VkCreateFenceFn,
    vk_destroy_fence: VkDestroyFenceFn,
    vk_get_fence_status: VkGetFenceStatusFn,
    vk_wait_for_fences: VkWaitForFencesFn,
    vk_create_shader_module: VkCreateShaderModuleFn,
    vk_destroy_shader_module: VkDestroyShaderModuleFn,
    vk_create_descriptor_set_layout: VkCreateDescriptorSetLayoutFn,
    vk_destroy_descriptor_set_layout: VkDestroyDescriptorSetLayoutFn,
    vk_create_pipeline_layout: VkCreatePipelineLayoutFn,
    vk_destroy_pipeline_layout: VkDestroyPipelineLayoutFn,
    vk_create_compute_pipelines: VkCreateComputePipelinesFn,
    vk_destroy_pipeline: VkDestroyPipelineFn,
    vk_create_descriptor_pool: VkCreateDescriptorPoolFn,
    vk_destroy_descriptor_pool: VkDestroyDescriptorPoolFn,
    vk_allocate_descriptor_sets: VkAllocateDescriptorSetsFn,
    vk_free_descriptor_sets: VkFreeDescriptorSetsFn,
    vk_update_descriptor_sets: VkUpdateDescriptorSetsFn,
    // RFC 1857: keep dynamic library strictly LAST!
    _lib: Arc<DynamicLib>,
}

// SAFETY: Vulkan loader function pointers are immutable process-global symbols.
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
            c"vkCreateBuffer",
            c"vkCreateComputePipelines",
            c"vkCmdDispatch",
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
                vk_get_mem_props: r
                    .resolve_fn(c"vkGetPhysicalDeviceMemoryProperties")
                    .ok()?,
                vk_create_device: r.resolve_fn(c"vkCreateDevice").ok()?,
                vk_destroy_device: r.resolve_fn(c"vkDestroyDevice").ok()?,
                vk_get_device_queue: r.resolve_fn(c"vkGetDeviceQueue").ok()?,
                vk_queue_submit: r.resolve_fn(c"vkQueueSubmit").ok()?,
                vk_queue_wait_idle: r.resolve_fn(c"vkQueueWaitIdle").ok()?,
                vk_create_buffer: r.resolve_fn(c"vkCreateBuffer").ok()?,
                vk_destroy_buffer: r.resolve_fn(c"vkDestroyBuffer").ok()?,
                vk_get_buffer_mem_reqs: r.resolve_fn(c"vkGetBufferMemoryRequirements").ok()?,
                vk_allocate_memory: r.resolve_fn(c"vkAllocateMemory").ok()?,
                vk_free_memory: r.resolve_fn(c"vkFreeMemory").ok()?,
                vk_bind_buffer_memory: r.resolve_fn(c"vkBindBufferMemory").ok()?,
                vk_map_memory: r.resolve_fn(c"vkMapMemory").ok()?,
                vk_unmap_memory: r.resolve_fn(c"vkUnmapMemory").ok()?,
                vk_create_command_pool: r.resolve_fn(c"vkCreateCommandPool").ok()?,
                vk_destroy_command_pool: r.resolve_fn(c"vkDestroyCommandPool").ok()?,
                vk_allocate_command_buffers: r.resolve_fn(c"vkAllocateCommandBuffers").ok()?,
                vk_free_command_buffers: r.resolve_fn(c"vkFreeCommandBuffers").ok()?,
                vk_begin_command_buffer: r.resolve_fn(c"vkBeginCommandBuffer").ok()?,
                vk_end_command_buffer: r.resolve_fn(c"vkEndCommandBuffer").ok()?,
                vk_cmd_copy_buffer: r.resolve_fn(c"vkCmdCopyBuffer").ok()?,
                vk_cmd_bind_pipeline: r.resolve_fn(c"vkCmdBindPipeline").ok()?,
                vk_cmd_bind_descriptor_sets: r.resolve_fn(c"vkCmdBindDescriptorSets").ok()?,
                vk_cmd_push_constants: r.resolve_fn(c"vkCmdPushConstants").ok()?,
                vk_cmd_dispatch: r.resolve_fn(c"vkCmdDispatch").ok()?,
                vk_create_fence: r.resolve_fn(c"vkCreateFence").ok()?,
                vk_destroy_fence: r.resolve_fn(c"vkDestroyFence").ok()?,
                vk_get_fence_status: r.resolve_fn(c"vkGetFenceStatus").ok()?,
                vk_wait_for_fences: r.resolve_fn(c"vkWaitForFences").ok()?,
                vk_create_shader_module: r.resolve_fn(c"vkCreateShaderModule").ok()?,
                vk_destroy_shader_module: r.resolve_fn(c"vkDestroyShaderModule").ok()?,
                vk_create_descriptor_set_layout: r
                    .resolve_fn(c"vkCreateDescriptorSetLayout")
                    .ok()?,
                vk_destroy_descriptor_set_layout: r
                    .resolve_fn(c"vkDestroyDescriptorSetLayout")
                    .ok()?,
                vk_create_pipeline_layout: r.resolve_fn(c"vkCreatePipelineLayout").ok()?,
                vk_destroy_pipeline_layout: r.resolve_fn(c"vkDestroyPipelineLayout").ok()?,
                vk_create_compute_pipelines: r.resolve_fn(c"vkCreateComputePipelines").ok()?,
                vk_destroy_pipeline: r.resolve_fn(c"vkDestroyPipeline").ok()?,
                vk_create_descriptor_pool: r.resolve_fn(c"vkCreateDescriptorPool").ok()?,
                vk_destroy_descriptor_pool: r.resolve_fn(c"vkDestroyDescriptorPool").ok()?,
                vk_allocate_descriptor_sets: r.resolve_fn(c"vkAllocateDescriptorSets").ok()?,
                vk_free_descriptor_sets: r.resolve_fn(c"vkFreeDescriptorSets").ok()?,
                vk_update_descriptor_sets: r.resolve_fn(c"vkUpdateDescriptorSets").ok()?,
                _lib: lib,
            }))
        }
    }

    #[inline]
    fn check(&self, dev: DeviceHandle, rc: c_int, op: &'static str) -> HalResult<()> {
        if rc == VK_SUCCESS {
            Ok(())
        } else {
            Err(HalError::DriverBackendError {
                device: dev,
                backend: "vulkan",
                raw_code: rc as i64,
                message: format!("{op} failed (VkResult={rc})").into_boxed_str(),
            })
        }
    }
}

struct VulkanInstanceOwner {
    raw: usize,
    vtable: Arc<VulkanApiVTable>,
}

impl Drop for VulkanInstanceOwner {
    fn drop(&mut self) {
        if self.raw != 0 {
            unsafe { (self.vtable.vk_destroy_instance)(self.raw, ptr::null()) };
        }
    }
}

/// Shared Vulkan logical device owner ensuring buffers/pipelines/streams drop before `vkDestroyDevice`.
struct VulkanLogicalDevice {
    vk_device: usize,
    command_pool: u64,
    descriptor_pool: u64,
    vtable: Arc<VulkanApiVTable>,
    _instance: Arc<VulkanInstanceOwner>,
}

impl Drop for VulkanLogicalDevice {
    fn drop(&mut self) {
        unsafe {
            if self.descriptor_pool != 0 {
                (self.vtable.vk_destroy_descriptor_pool)(
                    self.vk_device,
                    self.descriptor_pool,
                    ptr::null(),
                );
            }
            if self.command_pool != 0 {
                (self.vtable.vk_destroy_command_pool)(
                    self.vk_device,
                    self.command_pool,
                    ptr::null(),
                );
            }
            if self.vk_device != 0 {
                (self.vtable.vk_destroy_device)(self.vk_device, ptr::null());
            }
        }
    }
}

/// Vulkan storage/transfer buffer backed by `VkBuffer` + `VkDeviceMemory` (optionally host-mapped).
pub struct VulkanBuffer {
    device: DeviceHandle,
    vk_buffer: u64,
    vk_memory: u64,
    mapped_ptr: *mut u8,
    byte_len: usize,
    align: usize,
    logical: Arc<VulkanLogicalDevice>,
}

// SAFETY: `VkBuffer`/`VkDeviceMemory` ownership is exclusive to `VulkanBuffer`.
unsafe impl Send for VulkanBuffer {}
unsafe impl Sync for VulkanBuffer {}

impl VulkanBuffer {
    pub const fn raw_vk_buffer(&self) -> u64 {
        self.vk_buffer
    }
}

impl DeviceBuffer for VulkanBuffer {
    fn device(&self) -> DeviceHandle {
        self.device
    }
    fn byte_len(&self) -> usize {
        self.byte_len
    }
    fn align(&self) -> usize {
        self.align
    }
    fn raw_ptr(&self) -> usize {
        if !self.mapped_ptr.is_null() {
            self.mapped_ptr as usize
        } else {
            self.vk_buffer as usize
        }
    }
    fn as_host_slice(&self) -> Option<&[u8]> {
        if self.mapped_ptr.is_null() {
            None
        } else {
            Some(unsafe { core::slice::from_raw_parts(self.mapped_ptr, self.byte_len) })
        }
    }
    fn as_host_slice_mut(&mut self) -> Option<&mut [u8]> {
        if self.mapped_ptr.is_null() {
            None
        } else {
            Some(unsafe { core::slice::from_raw_parts_mut(self.mapped_ptr, self.byte_len) })
        }
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl Drop for VulkanBuffer {
    fn drop(&mut self) {
        unsafe {
            if !self.mapped_ptr.is_null() {
                (self.logical.vtable.vk_unmap_memory)(self.logical.vk_device, self.vk_memory);
            }
            if self.vk_buffer != 0 {
                (self.logical.vtable.vk_destroy_buffer)(
                    self.logical.vk_device,
                    self.vk_buffer,
                    ptr::null(),
                );
            }
            if self.vk_memory != 0 {
                (self.logical.vtable.vk_free_memory)(
                    self.logical.vk_device,
                    self.vk_memory,
                    ptr::null(),
                );
            }
        }
    }
}

/// Compiled Vulkan SPIR-V compute pipeline (`VkShaderModule` + `VkDescriptorSetLayout` + `VkPipelineLayout` + `VkPipeline`).
pub struct VulkanCompiledKernel {
    name: Arc<str>,
    shader_module: u64,
    set_layout: u64,
    pipeline_layout: u64,
    pipeline: u64,
    max_bindings: u32,
    push_const_bytes: u32,
    logical: Arc<VulkanLogicalDevice>,
}

// SAFETY: Vulkan pipeline & layout objects are immutable after creation.
unsafe impl Send for VulkanCompiledKernel {}
unsafe impl Sync for VulkanCompiledKernel {}

impl CompiledKernel for VulkanCompiledKernel {
    fn name(&self) -> &str {
        &self.name
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl Drop for VulkanCompiledKernel {
    fn drop(&mut self) {
        unsafe {
            let dev = self.logical.vk_device;
            let vt = &self.logical.vtable;
            if self.pipeline != 0 {
                (vt.vk_destroy_pipeline)(dev, self.pipeline, ptr::null());
            }
            if self.pipeline_layout != 0 {
                (vt.vk_destroy_pipeline_layout)(dev, self.pipeline_layout, ptr::null());
            }
            if self.set_layout != 0 {
                (vt.vk_destroy_descriptor_set_layout)(dev, self.set_layout, ptr::null());
            }
            if self.shader_module != 0 {
                (vt.vk_destroy_shader_module)(dev, self.shader_module, ptr::null());
            }
        }
    }
}

/// Vulkan compute queue execution stream handle.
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

struct VulkanEventSlot {
    vk_fence: u64,
    recorded_at: Instant,
    logical: Arc<VulkanLogicalDevice>,
}

impl Drop for VulkanEventSlot {
    fn drop(&mut self) {
        if self.vk_fence != 0 {
            unsafe {
                (self.logical.vtable.vk_destroy_fence)(
                    self.logical.vk_device,
                    self.vk_fence,
                    ptr::null(),
                );
            }
        }
    }
}

/// Runtime-loaded Vulkan 1.2/1.3 Compute Device (`impl HardwareDevice`).
pub struct VulkanDevice {
    handle: DeviceHandle,
    logical: Arc<VulkanLogicalDevice>,
    compute_queue_family: u32,
    mem_props: VkPhysicalDeviceMemoryProperties,
    queue_submit_lock: Mutex<()>,
    capabilities: DeviceCapabilitiesTable,
    next_stream_id: AtomicU32,
    next_stream_gen: AtomicU64,
    events: RwLock<Vec<VulkanEventSlot>>,
    is_shutdown: AtomicBool,
}

// SAFETY: Vulkan device operations synchronize command/descriptor pools & queue submits via `queue_submit_lock`.
unsafe impl Send for VulkanDevice {}
unsafe impl Sync for VulkanDevice {}

impl VulkanDevice {
    /// Non-panicking Vulkan compute device enumeration (`Ok(vec![])` if no ICD/driver is installed).
    pub fn enumerate_all() -> HalResult<Vec<Arc<Self>>> {
        let Some(vtable) = VulkanApiVTable::probe_and_load() else {
            return Ok(Vec::new());
        };
        let app_name = c"SynOP";
        let app_info = VkApplicationInfo {
            s_type: VK_STRUCTURE_TYPE_APPLICATION_INFO,
            p_next: ptr::null(),
            p_application_name: app_name.as_ptr(),
            application_version: 1,
            p_engine_name: app_name.as_ptr(),
            engine_version: 1,
            api_version: VK_API_VERSION_1_2,
        };
        let inst_ci = VkInstanceCreateInfo {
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
        let rc = unsafe { (vtable.vk_create_instance)(&inst_ci, ptr::null(), &mut raw_inst) };
        if rc != VK_SUCCESS || raw_inst == 0 {
            return Ok(Vec::new());
        }
        let instance = Arc::new(VulkanInstanceOwner {
            raw: raw_inst,
            vtable: Arc::clone(&vtable),
        });

        let mut phys_count: u32 = 0;
        let rc2 = unsafe {
            (vtable.vk_enumerate_physical_devices)(raw_inst, &mut phys_count, ptr::null_mut())
        };
        if rc2 != VK_SUCCESS || phys_count == 0 {
            return Ok(Vec::new());
        }
        let mut phys_devs = vec![0usize; phys_count as usize];
        let rc3 = unsafe {
            (vtable.vk_enumerate_physical_devices)(raw_inst, &mut phys_count, phys_devs.as_mut_ptr())
        };
        if rc3 != VK_SUCCESS {
            return Ok(Vec::new());
        }

        let mut out = Vec::new();
        for (idx, &phys) in phys_devs.iter().enumerate() {
            let mut qf_count: u32 = 0;
            unsafe { (vtable.vk_get_queue_family_props)(phys, &mut qf_count, ptr::null_mut()) };
            if qf_count == 0 {
                continue;
            }
            let mut qfs = vec![
                VkQueueFamilyProperties {
                    queue_flags: 0,
                    queue_count: 0,
                    timestamp_valid_bits: 0,
                    min_image_transfer_granularity: [0; 3],
                };
                qf_count as usize
            ];
            unsafe { (vtable.vk_get_queue_family_props)(phys, &mut qf_count, qfs.as_mut_ptr()) };
            let Some((qf_idx, _)) = qfs
                .iter()
                .enumerate()
                .find(|(_, q)| (q.queue_flags & VK_QUEUE_COMPUTE_BIT) != 0 && q.queue_count > 0)
            else {
                continue;
            };

            let mut mem_props = VkPhysicalDeviceMemoryProperties::default();
            unsafe { (vtable.vk_get_mem_props)(phys, &mut mem_props) };
            let mut total_mem_bytes = 0u64;
            for h in 0..(mem_props.memory_heap_count as usize).min(16) {
                total_mem_bytes = total_mem_bytes.saturating_add(mem_props.memory_heaps[h].size);
            }

            let prio = 1.0f32;
            let q_ci = VkDeviceQueueCreateInfo {
                s_type: VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
                queue_family_index: qf_idx as u32,
                queue_count: 1,
                p_queue_priorities: &prio,
            };
            let dev_ci = VkDeviceCreateInfo {
                s_type: VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
                queue_create_info_count: 1,
                p_queue_create_infos: &q_ci,
                enabled_layer_count: 0,
                pp_enabled_layer_names: ptr::null(),
                enabled_extension_count: 0,
                pp_enabled_extension_names: ptr::null(),
                p_enabled_features: ptr::null(),
            };
            let mut vk_device: usize = 0;
            let drc = unsafe { (vtable.vk_create_device)(phys, &dev_ci, ptr::null(), &mut vk_device) };
            if drc != VK_SUCCESS || vk_device == 0 {
                continue;
            }

            // Create device-wide command pool and descriptor pool for compute dispatches.
            let cp_ci = VkCommandPoolCreateInfo {
                s_type: VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                p_next: ptr::null(),
                flags: VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
                queue_family_index: qf_idx as u32,
            };
            let mut command_pool: u64 = 0;
            if unsafe {
                (vtable.vk_create_command_pool)(vk_device, &cp_ci, ptr::null(), &mut command_pool)
            } != VK_SUCCESS
            {
                unsafe { (vtable.vk_destroy_device)(vk_device, ptr::null()) };
                continue;
            }

            let dp_size = VkDescriptorPoolSize {
                type_: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptor_count: 1024,
            };
            let dp_ci = VkDescriptorPoolCreateInfo {
                s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
                p_next: ptr::null(),
                flags: VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT,
                max_sets: 256,
                pool_size_count: 1,
                p_pool_sizes: &dp_size,
            };
            let mut descriptor_pool: u64 = 0;
            if unsafe {
                (vtable.vk_create_descriptor_pool)(
                    vk_device,
                    &dp_ci,
                    ptr::null(),
                    &mut descriptor_pool,
                )
            } != VK_SUCCESS
            {
                unsafe {
                    (vtable.vk_destroy_command_pool)(vk_device, command_pool, ptr::null());
                    (vtable.vk_destroy_device)(vk_device, ptr::null());
                }
                continue;
            }

            let logical = Arc::new(VulkanLogicalDevice {
                vk_device,
                command_pool,
                descriptor_pool,
                vtable: Arc::clone(&vtable),
                _instance: Arc::clone(&instance),
            });

            let handle = DeviceHandle::new(DeviceKind::VULKAN, crate::core::DeviceId(idx as u32));
            let summary = DeviceCapabilitiesSummary {
                owner: handle,
                compute_major: 1,
                compute_minor: 3,
                multiprocessor_count: 16,
                warp_size: 32,
                max_threads_per_block: 1024,
                max_shared_mem_per_block: 32 * 1024,
                total_memory_bytes: total_mem_bytes,
                l2_cache_bytes: 0,
                memory_bus_width_bits: 256,
                clock_rate_khz: 0,
                memory_clock_khz: 0,
                supports_fp16: true,
                supports_bf16: false,
                supports_tf32: false,
                supports_fp8: false,
                supports_fp4: false,
                _pad: [0; 3],
            };
            let capabilities = DeviceCapabilitiesTable::from_summary(
                summary,
                format!("Vulkan Compute Device #{idx}"),
                "Khronos Vulkan",
                "spirv_1_5",
            );
            out.push(Arc::new(Self {
                handle,
                logical,
                compute_queue_family: qf_idx as u32,
                mem_props,
                queue_submit_lock: Mutex::new(()),
                capabilities,
                next_stream_id: AtomicU32::new(1),
                next_stream_gen: AtomicU64::new(2),
                events: RwLock::new(Vec::new()),
                is_shutdown: AtomicBool::new(false),
            }));
        }
        Ok(out)
    }

    fn find_memory_type(&self, type_bits: u32, required_flags: u32) -> Option<u32> {
        let count = (self.mem_props.memory_type_count as usize).min(32);
        for i in 0..count {
            if (type_bits & (1u32 << i)) != 0
                && (self.mem_props.memory_types[i].property_flags & required_flags)
                    == required_flags
            {
                return Some(i as u32);
            }
        }
        None
    }

    fn submit_one_shot_cmd<F>(&self, vk_queue: usize, record: F) -> HalResult<()>
    where
        F: FnOnce(usize),
    {
        let _guard = self.queue_submit_lock.lock().expect("vk queue lock poisoned");
        let dev = self.logical.vk_device;
        let vt = &self.logical.vtable;

        let alloc_info = VkCommandBufferAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            p_next: ptr::null(),
            command_pool: self.logical.command_pool,
            level: VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            command_buffer_count: 1,
        };
        let mut cmd_buf: usize = 0;
        let rc = unsafe { (vt.vk_allocate_command_buffers)(dev, &alloc_info, &mut cmd_buf) };
        vt.check(self.handle, rc, "vkAllocateCommandBuffers")?;

        let begin_info = VkCommandBufferBeginInfo {
            s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            p_next: ptr::null(),
            flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
            p_inheritance_info: ptr::null(),
        };
        let brc = unsafe { (vt.vk_begin_command_buffer)(cmd_buf, &begin_info) };
        if brc != VK_SUCCESS {
            unsafe { (vt.vk_free_command_buffers)(dev, self.logical.command_pool, 1, &cmd_buf) };
            return vt.check(self.handle, brc, "vkBeginCommandBuffer");
        }

        record(cmd_buf);

        let erc = unsafe { (vt.vk_end_command_buffer)(cmd_buf) };
        if erc != VK_SUCCESS {
            unsafe { (vt.vk_free_command_buffers)(dev, self.logical.command_pool, 1, &cmd_buf) };
            return vt.check(self.handle, erc, "vkEndCommandBuffer");
        }

        let fence_ci = VkFenceCreateInfo {
            s_type: VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
        };
        let mut fence: u64 = 0;
        let frc = unsafe { (vt.vk_create_fence)(dev, &fence_ci, ptr::null(), &mut fence) };
        if frc != VK_SUCCESS {
            unsafe { (vt.vk_free_command_buffers)(dev, self.logical.command_pool, 1, &cmd_buf) };
            return vt.check(self.handle, frc, "vkCreateFence");
        }

        let submit_info = VkSubmitInfo {
            s_type: VK_STRUCTURE_TYPE_SUBMIT_INFO,
            p_next: ptr::null(),
            wait_semaphore_count: 0,
            p_wait_semaphores: ptr::null(),
            p_wait_dst_stage_mask: ptr::null(),
            command_buffer_count: 1,
            p_command_buffers: &cmd_buf,
            signal_semaphore_count: 0,
            p_signal_semaphores: ptr::null(),
        };
        let src = unsafe { (vt.vk_queue_submit)(vk_queue, 1, &submit_info, fence) };
        let wrc = if src == VK_SUCCESS {
            unsafe { (vt.vk_wait_for_fences)(dev, 1, &fence, 1, u64::MAX) }
        } else {
            src
        };
        unsafe {
            (vt.vk_destroy_fence)(dev, fence, ptr::null());
            (vt.vk_free_command_buffers)(dev, self.logical.command_pool, 1, &cmd_buf);
        }
        vt.check(self.handle, wrc, "vkQueueSubmit/vkWaitForFences")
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
        bytes: usize,
        align: usize,
        hint: AllocHint,
    ) -> HalResult<Box<dyn DeviceBuffer>> {
        if self.is_shutdown.load(Ordering::Acquire) {
            return Err(HalError::DeviceShutDown(self.handle));
        }
        let dev = self.logical.vk_device;
        let vt = &self.logical.vtable;
        let eff_len = bytes.max(1) as u64;

        let buf_ci = VkBufferCreateInfo {
            s_type: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            size: eff_len,
            usage: VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
                | VK_BUFFER_USAGE_TRANSFER_SRC_BIT
                | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            sharing_mode: VK_SHARING_MODE_EXCLUSIVE,
            queue_family_index_count: 0,
            p_queue_family_indices: ptr::null(),
        };
        let mut vk_buffer: u64 = 0;
        let rc = unsafe { (vt.vk_create_buffer)(dev, &buf_ci, ptr::null(), &mut vk_buffer) };
        vt.check(self.handle, rc, "vkCreateBuffer")?;

        let mut reqs = VkMemoryRequirements::default();
        unsafe { (vt.vk_get_buffer_mem_reqs)(dev, vk_buffer, &mut reqs) };

        // Prefer HOST_VISIBLE | HOST_COHERENT (with DEVICE_LOCAL on rebar/UMA GPUs) so direct DMA + storage buffer work seamlessly.
        let host_coherent =
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        let mem_idx = self
            .find_memory_type(
                reqs.memory_type_bits,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | host_coherent,
            )
            .or_else(|| self.find_memory_type(reqs.memory_type_bits, host_coherent))
            .or_else(|| {
                self.find_memory_type(reqs.memory_type_bits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)
            })
            .ok_or(HalError::OutOfMemory {
                device: self.handle,
                requested_bytes: bytes,
                available_bytes: None,
            })?;

        let alloc_size = reqs.size.max(eff_len);
        let alloc_info = VkMemoryAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            p_next: ptr::null(),
            allocation_size: alloc_size,
            memory_type_index: mem_idx,
        };
        let mut vk_memory: u64 = 0;
        let arc = unsafe { (vt.vk_allocate_memory)(dev, &alloc_info, ptr::null(), &mut vk_memory) };
        if arc != VK_SUCCESS {
            unsafe { (vt.vk_destroy_buffer)(dev, vk_buffer, ptr::null()) };
            return Err(HalError::OutOfMemory {
                device: self.handle,
                requested_bytes: bytes,
                available_bytes: None,
            });
        }

        let brc = unsafe { (vt.vk_bind_buffer_memory)(dev, vk_buffer, vk_memory, 0) };
        if brc != VK_SUCCESS {
            unsafe {
                (vt.vk_free_memory)(dev, vk_memory, ptr::null());
                (vt.vk_destroy_buffer)(dev, vk_buffer, ptr::null());
            }
            return vt.check(self.handle, brc, "vkBindBufferMemory").map(|_| unreachable!());
        }

        let is_host_vis = (self.mem_props.memory_types[mem_idx as usize].property_flags
            & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)
            != 0;
        let mut mapped_ptr: *mut u8 = ptr::null_mut();
        if is_host_vis {
            let mut raw_map: *mut c_void = ptr::null_mut();
            let mrc = unsafe { (vt.vk_map_memory)(dev, vk_memory, 0, VK_WHOLE_SIZE, 0, &mut raw_map) };
            if mrc == VK_SUCCESS && !raw_map.is_null() {
                mapped_ptr = raw_map as *mut u8;
                if hint.has_flag(AllocHint::ZERO_INIT) {
                    unsafe { ptr::write_bytes(mapped_ptr, 0, bytes) };
                }
            }
        }

        Ok(Box::new(VulkanBuffer {
            device: self.handle,
            vk_buffer,
            vk_memory,
            mapped_ptr,
            byte_len: bytes,
            align: align.max(reqs.alignment as usize),
            logical: Arc::clone(&self.logical),
        }))
    }

    fn create_stream(
        &self,
        prio: StreamPriority,
        _lease: StreamLeaseKind,
        _part: Option<PartitionId>,
    ) -> HalResult<Arc<dyn ExecutionStream>> {
        let mut vk_queue: usize = 0;
        unsafe {
            (self.logical.vtable.vk_get_device_queue)(
                self.logical.vk_device,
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
        let vs = stream
            .downcast_ref::<VulkanStream>()
            .ok_or(HalError::InvalidArgument {
                op: "VulkanDevice::record_event",
                reason: "stream is not a VulkanStream",
            })?;
        let fence_ci = VkFenceCreateInfo {
            s_type: VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
        };
        let mut vk_fence: u64 = 0;
        let rc = unsafe {
            (self.logical.vtable.vk_create_fence)(
                self.logical.vk_device,
                &fence_ci,
                ptr::null(),
                &mut vk_fence,
            )
        };
        self.logical
            .vtable
            .check(self.handle, rc, "vkCreateFence")?;

        {
            let _guard = self.queue_submit_lock.lock().expect("vk queue lock poisoned");
            let src =
                unsafe { (self.logical.vtable.vk_queue_submit)(vs.vk_queue, 0, ptr::null(), vk_fence) };
            self.logical
                .vtable
                .check(self.handle, src, "vkQueueSubmit(event_fence)")?;
        }

        let mut g = self.events.write().expect("vulkan events poisoned");
        let idx = g.len() as u16;
        g.push(VulkanEventSlot {
            vk_fence,
            recorded_at: Instant::now(),
            logical: Arc::clone(&self.logical),
        });
        Ok(HalEventToken::new(
            self.handle,
            vs.key.id,
            HalEventToken::pack_pool_slot(idx, 1),
            idx as u64 + 1,
        ))
    }

    fn query_event(&self, token: &HalEventToken) -> HalResult<bool> {
        let idx = token
            .slot_index()
            .ok_or(HalError::InvalidEventToken(*token))? as usize;
        let fence = {
            let g = self.events.read().expect("vulkan events poisoned");
            g.get(idx)
                .ok_or(HalError::InvalidEventToken(*token))?
                .vk_fence
        };
        let rc = unsafe {
            (self.logical.vtable.vk_get_fence_status)(self.logical.vk_device, fence)
        };
        match rc {
            VK_SUCCESS => Ok(true),
            VK_NOT_READY => Ok(false),
            other => self
                .logical
                .vtable
                .check(self.handle, other, "vkGetFenceStatus")
                .map(|_| false),
        }
    }

    fn wait_event(&self, _stream: &dyn ExecutionStream, token: &HalEventToken) -> HalResult<()> {
        let idx = token
            .slot_index()
            .ok_or(HalError::InvalidEventToken(*token))? as usize;
        let fence = {
            let g = self.events.read().expect("vulkan events poisoned");
            g.get(idx)
                .ok_or(HalError::InvalidEventToken(*token))?
                .vk_fence
        };
        let rc = unsafe {
            (self.logical.vtable.vk_wait_for_fences)(
                self.logical.vk_device,
                1,
                &fence,
                1,
                u64::MAX,
            )
        };
        self.logical
            .vtable
            .check(self.handle, rc, "vkWaitForFences")
    }

    fn elapsed_ms(&self, start: &HalEventToken, end: &HalEventToken) -> HalResult<f32> {
        let si = start
            .slot_index()
            .ok_or(HalError::InvalidEventToken(*start))? as usize;
        let ei = end.slot_index().ok_or(HalError::InvalidEventToken(*end))? as usize;
        let g = self.events.read().expect("vulkan events poisoned");
        let t0 = g
            .get(si)
            .ok_or(HalError::InvalidEventToken(*start))?
            .recorded_at;
        let t1 = g
            .get(ei)
            .ok_or(HalError::InvalidEventToken(*end))?
            .recorded_at;
        Ok((t1.saturating_duration_since(t0).as_secs_f64() * 1000.0) as f32)
    }

    fn compile_kernel(&self, spec: &KernelSpec<'_>) -> HalResult<Box<dyn CompiledKernel>> {
        spec.validate()?;
        if spec.format_tag != KernelSpec::FMT_VULKAN_SPIRV || (spec.binary.len() % 4) != 0 {
            return Err(HalError::InvalidArgument {
                op: "VulkanDevice::compile_kernel",
                reason: "expected 4-byte aligned FMT_VULKAN_SPIRV bytecode",
            });
        }
        // Copy into 4-byte aligned u32 Vec to satisfy SPIR-V alignment requirement strictly.
        let mut words = Vec::with_capacity(spec.binary.len() / 4);
        for chunk in spec.binary.chunks_exact(4) {
            words.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }

        let dev = self.logical.vk_device;
        let vt = &self.logical.vtable;

        let sm_ci = VkShaderModuleCreateInfo {
            s_type: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            code_size: spec.binary.len(),
            p_code: words.as_ptr(),
        };
        let mut shader_module: u64 = 0;
        let rc = unsafe { (vt.vk_create_shader_module)(dev, &sm_ci, ptr::null(), &mut shader_module) };
        vt.check(self.handle, rc, "vkCreateShaderModule")?;

        let max_bindings = (spec.max_args as u32).clamp(1, 32);
        let bindings: Vec<VkDescriptorSetLayoutBinding> = (0..max_bindings)
            .map(|b| VkDescriptorSetLayoutBinding {
                binding: b,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: ptr::null(),
            })
            .collect();
        let dsl_ci = VkDescriptorSetLayoutCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            binding_count: max_bindings,
            p_bindings: bindings.as_ptr(),
        };
        let mut set_layout: u64 = 0;
        let rc2 = unsafe {
            (vt.vk_create_descriptor_set_layout)(dev, &dsl_ci, ptr::null(), &mut set_layout)
        };
        if rc2 != VK_SUCCESS {
            unsafe { (vt.vk_destroy_shader_module)(dev, shader_module, ptr::null()) };
            return vt
                .check(self.handle, rc2, "vkCreateDescriptorSetLayout")
                .map(|_| unreachable!());
        }

        let push_bytes = spec.push_const_bytes as u32;
        let push_range = VkPushConstantRange {
            stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
            offset: 0,
            size: push_bytes,
        };
        let pl_ci = VkPipelineLayoutCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            set_layout_count: 1,
            p_set_layouts: &set_layout,
            push_constant_range_count: if push_bytes > 0 { 1 } else { 0 },
            p_push_constant_ranges: if push_bytes > 0 {
                &push_range
            } else {
                ptr::null()
            },
        };
        let mut pipeline_layout: u64 = 0;
        let rc3 =
            unsafe { (vt.vk_create_pipeline_layout)(dev, &pl_ci, ptr::null(), &mut pipeline_layout) };
        if rc3 != VK_SUCCESS {
            unsafe {
                (vt.vk_destroy_descriptor_set_layout)(dev, set_layout, ptr::null());
                (vt.vk_destroy_shader_module)(dev, shader_module, ptr::null());
            }
            return vt
                .check(self.handle, rc3, "vkCreatePipelineLayout")
                .map(|_| unreachable!());
        }

        let c_entry = CString::new(spec.entry_point).map_err(|_| {
            unsafe {
                (vt.vk_destroy_pipeline_layout)(dev, pipeline_layout, ptr::null());
                (vt.vk_destroy_descriptor_set_layout)(dev, set_layout, ptr::null());
                (vt.vk_destroy_shader_module)(dev, shader_module, ptr::null());
            }
            HalError::InvalidArgument {
                op: "VulkanDevice::compile_kernel",
                reason: "entry_point contains interior NUL",
            }
        })?;
        let cp_ci = VkComputePipelineCreateInfo {
            s_type: VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            stage: VkPipelineShaderStageCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
                stage: VK_SHADER_STAGE_COMPUTE_BIT,
                module: shader_module,
                p_name: c_entry.as_ptr(),
                p_specialization_info: ptr::null(),
            },
            layout: pipeline_layout,
            base_pipeline_handle: 0,
            base_pipeline_index: -1,
        };
        let mut pipeline: u64 = 0;
        let rc4 = unsafe {
            (vt.vk_create_compute_pipelines)(dev, 0, 1, &cp_ci, ptr::null(), &mut pipeline)
        };
        if rc4 != VK_SUCCESS {
            unsafe {
                (vt.vk_destroy_pipeline_layout)(dev, pipeline_layout, ptr::null());
                (vt.vk_destroy_descriptor_set_layout)(dev, set_layout, ptr::null());
                (vt.vk_destroy_shader_module)(dev, shader_module, ptr::null());
            }
            return vt
                .check(self.handle, rc4, "vkCreateComputePipelines")
                .map(|_| unreachable!());
        }

        Ok(Box::new(VulkanCompiledKernel {
            name: Arc::from(spec.name),
            shader_module,
            set_layout,
            pipeline_layout,
            pipeline,
            max_bindings,
            push_const_bytes: push_bytes,
            logical: Arc::clone(&self.logical),
        }))
    }

    fn launch(
        &self,
        stream: &dyn ExecutionStream,
        kernel: &dyn CompiledKernel,
        args: &KernelArgs<'_>,
        _ctx: &ExecutionContext,
    ) -> HalResult<()> {
        args.grid.validate()?;
        let vs = stream
            .downcast_ref::<VulkanStream>()
            .ok_or(HalError::InvalidArgument {
                op: "VulkanDevice::launch",
                reason: "stream is not a VulkanStream",
            })?;
        let vk = kernel
            .downcast_ref::<VulkanCompiledKernel>()
            .ok_or(HalError::InvalidArgument {
                op: "VulkanDevice::launch",
                reason: "kernel is not a VulkanCompiledKernel",
            })?;
        if args.buffers.len() > vk.max_bindings as usize {
            return Err(HalError::InvalidArgument {
                op: "VulkanDevice::launch",
                reason: "buffer count exceeds pipeline descriptor set bindings",
            });
        }

        let dev = self.logical.vk_device;
        let vt = &self.logical.vtable;

        // Allocate descriptor set & bind every VulkanBuffer as STORAGE_BUFFER.
        let ds_ai = VkDescriptorSetAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            p_next: ptr::null(),
            descriptor_pool: self.logical.descriptor_pool,
            descriptor_set_count: 1,
            p_set_layouts: &vk.set_layout,
        };
        let mut desc_set: u64 = 0;
        {
            let _guard = self.queue_submit_lock.lock().expect("vk pool lock poisoned");
            let drc = unsafe { (vt.vk_allocate_descriptor_sets)(dev, &ds_ai, &mut desc_set) };
            vt.check(self.handle, drc, "vkAllocateDescriptorSets")?;
        }

        let mut buf_infos = Vec::with_capacity(args.buffers.len());
        for buf in args.buffers {
            let vb = buf
                .downcast_ref::<VulkanBuffer>()
                .ok_or(HalError::InvalidArgument {
                    op: "VulkanDevice::launch",
                    reason: "buffer argument is not a VulkanBuffer",
                })?;
            buf_infos.push(VkDescriptorBufferInfo {
                buffer: vb.raw_vk_buffer(),
                offset: 0,
                range: VK_WHOLE_SIZE,
            });
        }
        let writes: Vec<VkWriteDescriptorSet> = buf_infos
            .iter()
            .enumerate()
            .map(|(i, bi)| VkWriteDescriptorSet {
                s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                p_next: ptr::null(),
                dst_set: desc_set,
                dst_binding: i as u32,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                p_image_info: ptr::null(),
                p_buffer_info: bi as *const VkDescriptorBufferInfo,
                p_texel_buffer_view: ptr::null(),
            })
            .collect();
        if !writes.is_empty() {
            unsafe {
                (vt.vk_update_descriptor_sets)(
                    dev,
                    writes.len() as u32,
                    writes.as_ptr(),
                    0,
                    ptr::null(),
                );
            }
        }

        let push_bytes = (args.scalars_u64.len() * core::mem::size_of::<u64>()) as u32;
        let res = self.submit_one_shot_cmd(vs.vk_queue, |cmd_buf| unsafe {
            (vt.vk_cmd_bind_pipeline)(cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, vk.pipeline);
            (vt.vk_cmd_bind_descriptor_sets)(
                cmd_buf,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                vk.pipeline_layout,
                0,
                1,
                &desc_set,
                0,
                ptr::null(),
            );
            if vk.push_const_bytes > 0 && push_bytes > 0 {
                let copy_len = push_bytes.min(vk.push_const_bytes);
                (vt.vk_cmd_push_constants)(
                    cmd_buf,
                    vk.pipeline_layout,
                    VK_SHADER_STAGE_COMPUTE_BIT,
                    0,
                    copy_len,
                    args.scalars_u64.as_ptr() as *const c_void,
                );
            }
            (vt.vk_cmd_dispatch)(
                cmd_buf,
                args.grid.grid[0],
                args.grid.grid[1],
                args.grid.grid[2],
            );
        });

        {
            let _guard = self.queue_submit_lock.lock().expect("vk pool lock poisoned");
            let _ = unsafe {
                (vt.vk_free_descriptor_sets)(dev, self.logical.descriptor_pool, 1, &desc_set)
            };
        }
        res
    }

    fn copy_async(
        &self,
        stream: &dyn ExecutionStream,
        src: CopyEndpoint<'_>,
        dst: CopyEndpoint<'_>,
        bytes: usize,
    ) -> HalResult<()> {
        src.validate_bounds(bytes)?;
        dst.validate_bounds(bytes)?;
        if bytes == 0 {
            return Ok(());
        }
        let vs = stream
            .downcast_ref::<VulkanStream>()
            .ok_or(HalError::InvalidArgument {
                op: "VulkanDevice::copy_async",
                reason: "stream is not a VulkanStream",
            })?;

        // Fast path 1: Device-to-Device copy via `vkCmdCopyBuffer`.
        if let (
            CopyEndpoint::DeviceBuf {
                buf: sb,
                offset_bytes: so,
            },
            CopyEndpoint::DeviceBuf {
                buf: db,
                offset_bytes: doff,
            },
        ) = (src, dst)
        {
            if let (Some(svb), Some(dvb)) = (
                sb.downcast_ref::<VulkanBuffer>(),
                db.downcast_ref::<VulkanBuffer>(),
            ) {
                let region = VkBufferCopy {
                    src_offset: so as u64,
                    dst_offset: doff as u64,
                    size: bytes as u64,
                };
                return self.submit_one_shot_cmd(vs.vk_queue, |cmd_buf| unsafe {
                    (self.logical.vtable.vk_cmd_copy_buffer)(
                        cmd_buf,
                        svb.raw_vk_buffer(),
                        dvb.raw_vk_buffer(),
                        1,
                        &region,
                    );
                });
            }
        }

        // Fast path 2: Host-coherent mapped buffer direct copy (H2D / D2H).
        let src_host: Option<*const u8> = match src {
            CopyEndpoint::HostReadPtr { ptr, .. } => Some(ptr),
            CopyEndpoint::HostWritePtr { ptr, .. } => Some(ptr as *const u8),
            CopyEndpoint::DeviceBuf { buf, offset_bytes } => {
                buf.as_host_slice().map(|s| unsafe { s.as_ptr().add(offset_bytes) })
            }
            CopyEndpoint::DeviceRawPtr { .. } => None,
        };
        let dst_host: Option<*mut u8> = match dst {
            CopyEndpoint::HostWritePtr { ptr, .. } => Some(ptr),
            CopyEndpoint::DeviceBuf { buf, offset_bytes } => {
                buf.downcast_ref::<VulkanBuffer>().and_then(|vb| {
                    if vb.mapped_ptr.is_null() {
                        None
                    } else {
                        Some(unsafe { vb.mapped_ptr.add(offset_bytes) })
                    }
                })
            }
            CopyEndpoint::HostReadPtr { .. } | CopyEndpoint::DeviceRawPtr { .. } => None,
        };
        if let (Some(sp), Some(dp)) = (src_host, dst_host) {
            unsafe { ptr::copy_nonoverlapping(sp, dp, bytes) };
            return Ok(());
        }

        Err(HalError::UnsupportedCapability {
            device: self.handle,
            capability: "vulkan_unmapped_device_host_copy_requires_staging",
        })
    }

    fn synchronize(&self, stream: &dyn ExecutionStream) -> HalResult<()> {
        let vs = stream
            .downcast_ref::<VulkanStream>()
            .ok_or(HalError::InvalidArgument {
                op: "VulkanDevice::synchronize",
                reason: "stream is not a VulkanStream",
            })?;
        let _guard = self.queue_submit_lock.lock().expect("vk queue lock poisoned");
        let rc = unsafe { (self.logical.vtable.vk_queue_wait_idle)(vs.vk_queue) };
        self.logical
            .vtable
            .check(self.handle, rc, "vkQueueWaitIdle")
    }

    fn shutdown(&self) -> HalResult<()> {
        self.is_shutdown.store(true, Ordering::Release);
        self.events.write().expect("vulkan events poisoned").clear();
        Ok(())
    }
}
