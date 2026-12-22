//! RAII Vulkan instance, logical device, buffer, pipeline, stream, and fence resources.

use core::any::Any;
use core::ptr;
use std::sync::Arc;
use std::time::Instant;

use crate::core::{
    CompiledKernel, DeviceBuffer, DeviceHandle, ExecutionStream, StreamKey, StreamPriority,
};

use super::vtable::VulkanApiVTable;

pub(super) struct VulkanInstanceOwner {
    pub(super) raw: usize,
    pub(super) vtable: Arc<VulkanApiVTable>,
}

impl Drop for VulkanInstanceOwner {
    fn drop(&mut self) {
        if self.raw != 0 {
            unsafe { (self.vtable.vk_destroy_instance)(self.raw, ptr::null()) };
        }
    }
}

/// Shared Vulkan logical device owner ensuring buffers/pipelines/streams drop before `vkDestroyDevice`.
pub(super) struct VulkanLogicalDevice {
    pub(super) vk_device: usize,
    pub(super) command_pool: u64,
    pub(super) descriptor_pool: u64,
    pub(super) vtable: Arc<VulkanApiVTable>,
    pub(super) _instance: Arc<VulkanInstanceOwner>,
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
    pub(super) device: DeviceHandle,
    pub(super) vk_buffer: u64,
    pub(super) vk_memory: u64,
    pub(super) mapped_ptr: *mut u8,
    pub(super) byte_len: usize,
    pub(super) align: usize,
    pub(super) logical: Arc<VulkanLogicalDevice>,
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
    pub(super) name: Arc<str>,
    pub(super) shader_module: u64,
    pub(super) set_layout: u64,
    pub(super) pipeline_layout: u64,
    pub(super) pipeline: u64,
    pub(super) max_bindings: u32,
    pub(super) push_const_bytes: u32,
    pub(super) logical: Arc<VulkanLogicalDevice>,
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
    pub(super) key: StreamKey,
    pub(super) vk_queue: usize,
    pub(super) priority: StreamPriority,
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

pub(super) struct VulkanEventSlot {
    pub(super) vk_fence: u64,
    pub(super) recorded_at: Instant,
    pub(super) logical: Arc<VulkanLogicalDevice>,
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
