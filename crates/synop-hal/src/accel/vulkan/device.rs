//! [`VulkanDevice`] enumeration, memory type selection, and one-shot command submission.

use core::ptr;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64};
use std::sync::{Arc, Mutex, RwLock};

use crate::core::{
    DeviceCapabilitiesSummary, DeviceCapabilitiesTable, DeviceHandle, DeviceKind, HalResult,
};

use super::ffi_types::{
    VkApplicationInfo, VkCommandBufferAllocateInfo, VkCommandBufferBeginInfo,
    VkCommandPoolCreateInfo, VkDescriptorPoolCreateInfo, VkDescriptorPoolSize, VkDeviceCreateInfo,
    VkDeviceQueueCreateInfo, VkFenceCreateInfo, VkInstanceCreateInfo,
    VkPhysicalDeviceMemoryProperties, VkQueueFamilyProperties, VkSubmitInfo, VK_API_VERSION_1_2,
    VK_COMMAND_BUFFER_LEVEL_PRIMARY, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
    VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
    VK_QUEUE_COMPUTE_BIT, VK_STRUCTURE_TYPE_APPLICATION_INFO,
    VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
    VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
    VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
    VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
    VK_STRUCTURE_TYPE_SUBMIT_INFO, VK_SUCCESS,
};
use super::resources::{VulkanEventSlot, VulkanInstanceOwner, VulkanLogicalDevice};
use super::vtable::VulkanApiVTable;

/// Runtime-loaded Vulkan 1.2/1.3 Compute Device (`impl HardwareDevice`).
pub struct VulkanDevice {
    pub(super) handle: DeviceHandle,
    pub(super) logical: Arc<VulkanLogicalDevice>,
    pub(super) compute_queue_family: u32,
    pub(super) mem_props: VkPhysicalDeviceMemoryProperties,
    pub(super) queue_submit_lock: Mutex<()>,
    pub(super) capabilities: DeviceCapabilitiesTable,
    pub(super) next_stream_id: AtomicU32,
    pub(super) next_stream_gen: AtomicU64,
    pub(super) events: RwLock<Vec<VulkanEventSlot>>,
    pub(super) is_shutdown: AtomicBool,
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
            let heap_count = (mem_props.memory_heap_count as usize).min(16);
            for heap in &mem_props.memory_heaps[..heap_count] {
                total_mem_bytes = total_mem_bytes.saturating_add(heap.size);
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

    pub(super) fn find_memory_type(&self, type_bits: u32, required_flags: u32) -> Option<u32> {
        let count = (self.mem_props.memory_type_count as usize).min(32);
        for (i, mem_type) in self.mem_props.memory_types[..count].iter().enumerate() {
            if (type_bits & (1u32 << i)) != 0
                && (mem_type.property_flags & required_flags) == required_flags
            {
                return Some(i as u32);
            }
        }
        None
    }

    pub(super) fn submit_one_shot_cmd<F>(&self, vk_queue: usize, record: F) -> HalResult<()>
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
