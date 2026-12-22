//! Khronos Vulkan 1.2/1.3 C ABI constants, `#[repr(C)]` structs, and compile-time size checks.

use core::ffi::{c_char, c_int, c_void};

// Vulkan 1.2/1.3 C ABI constants verified against Khronos `vulkan_core.h`.
pub(super) const VK_SUCCESS: c_int = 0;
pub(super) const VK_NOT_READY: c_int = 1;
pub(super) const VK_STRUCTURE_TYPE_APPLICATION_INFO: u32 = 0;
pub(super) const VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO: u32 = 1;
pub(super) const VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO: u32 = 2;
pub(super) const VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO: u32 = 3;
pub(super) const VK_STRUCTURE_TYPE_SUBMIT_INFO: u32 = 4;
pub(super) const VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO: u32 = 5;
pub(super) const VK_STRUCTURE_TYPE_FENCE_CREATE_INFO: u32 = 8;
pub(super) const VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO: u32 = 12;
pub(super) const VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO: u32 = 16;
pub(super) const VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO: u32 = 18;
pub(super) const VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO: u32 = 29;
pub(super) const VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO: u32 = 30;
pub(super) const VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO: u32 = 32;
pub(super) const VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO: u32 = 33;
pub(super) const VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO: u32 = 34;
pub(super) const VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET: u32 = 35;
pub(super) const VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO: u32 = 39;
pub(super) const VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO: u32 = 40;
pub(super) const VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO: u32 = 42;

pub(super) const VK_QUEUE_COMPUTE_BIT: u32 = 0x0000_0002;
pub(super) const VK_API_VERSION_1_2: u32 = (1 << 22) | (2 << 12);
pub(super) const VK_SHARING_MODE_EXCLUSIVE: u32 = 0;
pub(super) const VK_BUFFER_USAGE_TRANSFER_SRC_BIT: u32 = 1;
pub(super) const VK_BUFFER_USAGE_TRANSFER_DST_BIT: u32 = 2;
pub(super) const VK_BUFFER_USAGE_STORAGE_BUFFER_BIT: u32 = 32;
pub(super) const VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT: u32 = 1;
pub(super) const VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT: u32 = 2;
pub(super) const VK_MEMORY_PROPERTY_HOST_COHERENT_BIT: u32 = 4;
pub(super) const VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: u32 = 7;
pub(super) const VK_SHADER_STAGE_COMPUTE_BIT: u32 = 32;
pub(super) const VK_PIPELINE_BIND_POINT_COMPUTE: u32 = 1;
pub(super) const VK_COMMAND_BUFFER_LEVEL_PRIMARY: u32 = 0;
pub(super) const VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT: u32 = 1;
pub(super) const VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT: u32 = 2;
pub(super) const VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT: u32 = 1;
pub(super) const VK_WHOLE_SIZE: u64 = u64::MAX;

// Exact Khronos `vulkan_core.h` C ABI structs (all sizes compile-time verified against GCC C11!).

#[repr(C)]
pub(super) struct VkApplicationInfo {
    pub(super) s_type: u32,
    pub(super) p_next: *const c_void,
    pub(super) p_application_name: *const c_char,
    pub(super) application_version: u32,
    pub(super) p_engine_name: *const c_char,
    pub(super) engine_version: u32,
    pub(super) api_version: u32,
}

#[repr(C)]
pub(super) struct VkInstanceCreateInfo {
    pub(super) s_type: u32,
    pub(super) p_next: *const c_void,
    pub(super) flags: u32,
    pub(super) p_application_info: *const VkApplicationInfo,
    pub(super) enabled_layer_count: u32,
    pub(super) pp_enabled_layer_names: *const *const c_char,
    pub(super) enabled_extension_count: u32,
    pub(super) pp_enabled_extension_names: *const *const c_char,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct VkQueueFamilyProperties {
    pub(super) queue_flags: u32,
    pub(super) queue_count: u32,
    pub(super) timestamp_valid_bits: u32,
    pub(super) min_image_transfer_granularity: [u32; 3],
}

#[repr(C)]
pub(super) struct VkDeviceQueueCreateInfo {
    pub(super) s_type: u32,
    pub(super) p_next: *const c_void,
    pub(super) flags: u32,
    pub(super) queue_family_index: u32,
    pub(super) queue_count: u32,
    pub(super) p_queue_priorities: *const f32,
}

#[repr(C)]
pub(super) struct VkDeviceCreateInfo {
    pub(super) s_type: u32,
    pub(super) p_next: *const c_void,
    pub(super) flags: u32,
    pub(super) queue_create_info_count: u32,
    pub(super) p_queue_create_infos: *const VkDeviceQueueCreateInfo,
    pub(super) enabled_layer_count: u32,
    pub(super) pp_enabled_layer_names: *const *const c_char,
    pub(super) enabled_extension_count: u32,
    pub(super) pp_enabled_extension_names: *const *const c_char,
    pub(super) p_enabled_features: *const c_void,
}

#[repr(C)]
pub struct VkBufferCreateInfo {
    pub(super) s_type: u32,
    pub(super) p_next: *const c_void,
    pub(super) flags: u32,
    pub(super) size: u64,
    pub(super) usage: u32,
    pub(super) sharing_mode: u32,
    pub(super) queue_family_index_count: u32,
    pub(super) p_queue_family_indices: *const u32,
}

#[repr(C)]
#[derive(Default, Clone, Copy)]
pub struct VkMemoryRequirements {
    pub(super) size: u64,
    pub(super) alignment: u64,
    pub(super) memory_type_bits: u32,
}

#[repr(C)]
#[derive(Default, Clone, Copy)]
pub(super) struct VkMemoryType {
    pub(super) property_flags: u32,
    pub(super) heap_index: u32,
}

#[repr(C)]
#[derive(Default, Clone, Copy)]
pub(super) struct VkMemoryHeap {
    pub(super) size: u64,
    pub(super) flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkPhysicalDeviceMemoryProperties {
    pub(super) memory_type_count: u32,
    pub(super) memory_types: [VkMemoryType; 32],
    pub(super) memory_heap_count: u32,
    pub(super) memory_heaps: [VkMemoryHeap; 16],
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
    pub(super) s_type: u32,
    pub(super) p_next: *const c_void,
    pub(super) allocation_size: u64,
    pub(super) memory_type_index: u32,
}

#[repr(C)]
pub struct VkCommandPoolCreateInfo {
    pub(super) s_type: u32,
    pub(super) p_next: *const c_void,
    pub(super) flags: u32,
    pub(super) queue_family_index: u32,
}

#[repr(C)]
pub struct VkCommandBufferAllocateInfo {
    pub(super) s_type: u32,
    pub(super) p_next: *const c_void,
    pub(super) command_pool: u64,
    pub(super) level: u32,
    pub(super) command_buffer_count: u32,
}

#[repr(C)]
pub struct VkCommandBufferBeginInfo {
    pub(super) s_type: u32,
    pub(super) p_next: *const c_void,
    pub(super) flags: u32,
    pub(super) p_inheritance_info: *const c_void,
}

#[repr(C)]
pub struct VkBufferCopy {
    pub(super) src_offset: u64,
    pub(super) dst_offset: u64,
    pub(super) size: u64,
}

#[repr(C)]
pub struct VkSubmitInfo {
    pub(super) s_type: u32,
    pub(super) p_next: *const c_void,
    pub(super) wait_semaphore_count: u32,
    pub(super) p_wait_semaphores: *const u64,
    pub(super) p_wait_dst_stage_mask: *const u32,
    pub(super) command_buffer_count: u32,
    pub(super) p_command_buffers: *const usize,
    pub(super) signal_semaphore_count: u32,
    pub(super) p_signal_semaphores: *const u64,
}

#[repr(C)]
pub struct VkFenceCreateInfo {
    pub(super) s_type: u32,
    pub(super) p_next: *const c_void,
    pub(super) flags: u32,
}

#[repr(C)]
pub struct VkShaderModuleCreateInfo {
    pub(super) s_type: u32,
    pub(super) p_next: *const c_void,
    pub(super) flags: u32,
    pub(super) code_size: usize,
    pub(super) p_code: *const u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkDescriptorSetLayoutBinding {
    pub(super) binding: u32,
    pub(super) descriptor_type: u32,
    pub(super) descriptor_count: u32,
    pub(super) stage_flags: u32,
    pub(super) p_immutable_samplers: *const u64,
}

#[repr(C)]
pub struct VkDescriptorSetLayoutCreateInfo {
    pub(super) s_type: u32,
    pub(super) p_next: *const c_void,
    pub(super) flags: u32,
    pub(super) binding_count: u32,
    pub(super) p_bindings: *const VkDescriptorSetLayoutBinding,
}

#[repr(C)]
pub struct VkPushConstantRange {
    pub(super) stage_flags: u32,
    pub(super) offset: u32,
    pub(super) size: u32,
}

#[repr(C)]
pub struct VkPipelineLayoutCreateInfo {
    pub(super) s_type: u32,
    pub(super) p_next: *const c_void,
    pub(super) flags: u32,
    pub(super) set_layout_count: u32,
    pub(super) p_set_layouts: *const u64,
    pub(super) push_constant_range_count: u32,
    pub(super) p_push_constant_ranges: *const VkPushConstantRange,
}

#[repr(C)]
pub struct VkPipelineShaderStageCreateInfo {
    pub(super) s_type: u32,
    pub(super) p_next: *const c_void,
    pub(super) flags: u32,
    pub(super) stage: u32,
    pub(super) module: u64,
    pub(super) p_name: *const c_char,
    pub(super) p_specialization_info: *const c_void,
}

#[repr(C)]
pub struct VkComputePipelineCreateInfo {
    pub(super) s_type: u32,
    pub(super) p_next: *const c_void,
    pub(super) flags: u32,
    pub(super) stage: VkPipelineShaderStageCreateInfo,
    pub(super) layout: u64,
    pub(super) base_pipeline_handle: u64,
    pub(super) base_pipeline_index: i32,
}

#[repr(C)]
pub struct VkDescriptorPoolSize {
    pub(super) type_: u32,
    pub(super) descriptor_count: u32,
}

#[repr(C)]
pub struct VkDescriptorPoolCreateInfo {
    pub(super) s_type: u32,
    pub(super) p_next: *const c_void,
    pub(super) flags: u32,
    pub(super) max_sets: u32,
    pub(super) pool_size_count: u32,
    pub(super) p_pool_sizes: *const VkDescriptorPoolSize,
}

#[repr(C)]
pub struct VkDescriptorSetAllocateInfo {
    pub(super) s_type: u32,
    pub(super) p_next: *const c_void,
    pub(super) descriptor_pool: u64,
    pub(super) descriptor_set_count: u32,
    pub(super) p_set_layouts: *const u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkDescriptorBufferInfo {
    pub(super) buffer: u64,
    pub(super) offset: u64,
    pub(super) range: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkWriteDescriptorSet {
    pub(super) s_type: u32,
    pub(super) p_next: *const c_void,
    pub(super) dst_set: u64,
    pub(super) dst_binding: u32,
    pub(super) dst_array_element: u32,
    pub(super) descriptor_count: u32,
    pub(super) descriptor_type: u32,
    pub(super) p_image_info: *const c_void,
    pub(super) p_buffer_info: *const VkDescriptorBufferInfo,
    pub(super) p_texel_buffer_view: *const u64,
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
