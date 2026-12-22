//! [`HardwareDevice`] trait implementation for [`VulkanDevice`].

use core::ffi::c_void;
use core::ptr;
use core::sync::atomic::Ordering;
use std::ffi::CString;
use std::sync::Arc;
use std::time::Instant;

use crate::core::{
    AllocHint, CompiledKernel, CopyEndpoint, DeviceBuffer, DeviceCapabilitiesTable, DeviceHandle,
    EventFlags, ExecutionContext, ExecutionStream, HalError, HalEventToken, HalResult,
    HardwareDevice, KernelArgs, KernelSpec, PartitionId, StreamGenId, StreamId, StreamKey,
    StreamLeaseKind, StreamPriority,
};

use super::device::VulkanDevice;
use super::ffi_types::{
    VkBufferCopy, VkBufferCreateInfo, VkComputePipelineCreateInfo, VkDescriptorBufferInfo,
    VkDescriptorSetAllocateInfo, VkDescriptorSetLayoutBinding, VkDescriptorSetLayoutCreateInfo,
    VkFenceCreateInfo, VkMemoryAllocateInfo, VkMemoryRequirements, VkPipelineLayoutCreateInfo,
    VkPipelineShaderStageCreateInfo, VkPushConstantRange, VkShaderModuleCreateInfo,
    VkWriteDescriptorSet, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
    VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, VK_NOT_READY, VK_PIPELINE_BIND_POINT_COMPUTE,
    VK_SHADER_STAGE_COMPUTE_BIT, VK_SHARING_MODE_EXCLUSIVE, VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
    VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
    VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
    VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
    VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
    VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
    VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
    VK_SUCCESS, VK_WHOLE_SIZE,
};
use super::resources::{VulkanBuffer, VulkanCompiledKernel, VulkanEventSlot, VulkanStream};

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
