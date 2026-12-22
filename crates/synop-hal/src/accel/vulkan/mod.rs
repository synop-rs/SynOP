//! Module `061`: Runtime-loaded Portable Vulkan 1.3 Compute Driver (`libvulkan.so.1`)
//! implementing full `HardwareDevice` (buffer/memory allocation, host-visible & `vkCmdCopyBuffer` DMA,
//! SPIR-V compute pipeline compilation, descriptor-set binding, push constants, `vkCmdDispatch`,
//! and `VkFence` synchronization — zero build-time Vulkan SDK link).

mod backend;
mod device;
mod ffi_types;
mod resources;
mod vtable;

pub use device::VulkanDevice;
pub use ffi_types::{
    VkBufferCopy, VkBufferCreateInfo, VkCommandBufferAllocateInfo, VkCommandBufferBeginInfo,
    VkCommandPoolCreateInfo, VkComputePipelineCreateInfo, VkDescriptorBufferInfo,
    VkDescriptorPoolCreateInfo, VkDescriptorPoolSize, VkDescriptorSetAllocateInfo,
    VkDescriptorSetLayoutBinding, VkDescriptorSetLayoutCreateInfo, VkFenceCreateInfo,
    VkMemoryAllocateInfo, VkMemoryRequirements, VkPhysicalDeviceMemoryProperties,
    VkPipelineLayoutCreateInfo, VkPipelineShaderStageCreateInfo, VkPushConstantRange,
    VkShaderModuleCreateInfo, VkSubmitInfo, VkWriteDescriptorSet,
};
pub use resources::{VulkanBuffer, VulkanCompiledKernel, VulkanStream};
pub use vtable::VulkanApiVTable;
