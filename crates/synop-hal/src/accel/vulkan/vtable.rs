//! Runtime-loaded Vulkan 1.2/1.3 C ABI function typedefs and [`VulkanApiVTable`].

use core::ffi::{c_int, c_void};
use std::sync::Arc;

use crate::core::{DeviceHandle, HalError, HalResult};
use crate::pal::{DriverProbeResult, DriverProbeSpec, DynamicLib, LibrarySearchPolicy};

use super::ffi_types::{
    VkBufferCopy, VkBufferCreateInfo, VkCommandBufferAllocateInfo, VkCommandBufferBeginInfo,
    VkCommandPoolCreateInfo, VkComputePipelineCreateInfo, VkDescriptorPoolCreateInfo,
    VkDescriptorSetAllocateInfo, VkDescriptorSetLayoutCreateInfo, VkDeviceCreateInfo,
    VkFenceCreateInfo, VkInstanceCreateInfo, VkMemoryAllocateInfo, VkMemoryRequirements,
    VkPhysicalDeviceMemoryProperties, VkPipelineLayoutCreateInfo, VkQueueFamilyProperties,
    VkShaderModuleCreateInfo, VkSubmitInfo, VkWriteDescriptorSet, VK_SUCCESS,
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
    pub(super) vk_create_instance: VkCreateInstanceFn,
    pub(super) vk_destroy_instance: VkDestroyInstanceFn,
    pub(super) vk_enumerate_physical_devices: VkEnumeratePhysicalDevicesFn,
    pub(super) vk_get_queue_family_props: VkGetPhysicalDeviceQueueFamilyPropertiesFn,
    pub(super) vk_get_mem_props: VkGetPhysicalDeviceMemoryPropertiesFn,
    pub(super) vk_create_device: VkCreateDeviceFn,
    pub(super) vk_destroy_device: VkDestroyDeviceFn,
    pub(super) vk_get_device_queue: VkGetDeviceQueueFn,
    pub(super) vk_queue_submit: VkQueueSubmitFn,
    pub(super) vk_queue_wait_idle: VkQueueWaitIdleFn,
    pub(super) vk_create_buffer: VkCreateBufferFn,
    pub(super) vk_destroy_buffer: VkDestroyBufferFn,
    pub(super) vk_get_buffer_mem_reqs: VkGetBufferMemoryRequirementsFn,
    pub(super) vk_allocate_memory: VkAllocateMemoryFn,
    pub(super) vk_free_memory: VkFreeMemoryFn,
    pub(super) vk_bind_buffer_memory: VkBindBufferMemoryFn,
    pub(super) vk_map_memory: VkMapMemoryFn,
    pub(super) vk_unmap_memory: VkUnmapMemoryFn,
    pub(super) vk_create_command_pool: VkCreateCommandPoolFn,
    pub(super) vk_destroy_command_pool: VkDestroyCommandPoolFn,
    pub(super) vk_allocate_command_buffers: VkAllocateCommandBuffersFn,
    pub(super) vk_free_command_buffers: VkFreeCommandBuffersFn,
    pub(super) vk_begin_command_buffer: VkBeginCommandBufferFn,
    pub(super) vk_end_command_buffer: VkEndCommandBufferFn,
    pub(super) vk_cmd_copy_buffer: VkCmdCopyBufferFn,
    pub(super) vk_cmd_bind_pipeline: VkCmdBindPipelineFn,
    pub(super) vk_cmd_bind_descriptor_sets: VkCmdBindDescriptorSetsFn,
    pub(super) vk_cmd_push_constants: VkCmdPushConstantsFn,
    pub(super) vk_cmd_dispatch: VkCmdDispatchFn,
    pub(super) vk_create_fence: VkCreateFenceFn,
    pub(super) vk_destroy_fence: VkDestroyFenceFn,
    pub(super) vk_get_fence_status: VkGetFenceStatusFn,
    pub(super) vk_wait_for_fences: VkWaitForFencesFn,
    pub(super) vk_create_shader_module: VkCreateShaderModuleFn,
    pub(super) vk_destroy_shader_module: VkDestroyShaderModuleFn,
    pub(super) vk_create_descriptor_set_layout: VkCreateDescriptorSetLayoutFn,
    pub(super) vk_destroy_descriptor_set_layout: VkDestroyDescriptorSetLayoutFn,
    pub(super) vk_create_pipeline_layout: VkCreatePipelineLayoutFn,
    pub(super) vk_destroy_pipeline_layout: VkDestroyPipelineLayoutFn,
    pub(super) vk_create_compute_pipelines: VkCreateComputePipelinesFn,
    pub(super) vk_destroy_pipeline: VkDestroyPipelineFn,
    pub(super) vk_create_descriptor_pool: VkCreateDescriptorPoolFn,
    pub(super) vk_destroy_descriptor_pool: VkDestroyDescriptorPoolFn,
    pub(super) vk_allocate_descriptor_sets: VkAllocateDescriptorSetsFn,
    pub(super) vk_free_descriptor_sets: VkFreeDescriptorSetsFn,
    pub(super) vk_update_descriptor_sets: VkUpdateDescriptorSetsFn,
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
    pub(super) fn check(&self, dev: DeviceHandle, rc: c_int, op: &'static str) -> HalResult<()> {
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
