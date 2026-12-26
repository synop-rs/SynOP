//! [`CudaDevice`] discovery, initialization, and [`HardwareDevice`] trait implementation.

use core::ffi::{c_char, c_int, c_void};
use core::ptr;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

use crate::core::{
    AllocHint, CompiledKernel, CopyEndpoint, DeviceBuffer, DeviceCapabilitiesSummary,
    DeviceCapabilitiesTable, DeviceHandle, DeviceKind, EventFlags, ExecutionContext,
    ExecutionStream, HalError, HalEventToken, HalResult, HardwareDevice, KernelArgs, KernelSpec,
    L2AccessPolicyWindow, L2CacheCapabilities, MemoryCopyKind, PartitionId, StreamGenId, StreamId,
    StreamKey, StreamLeaseKind, StreamPriority,
};
use crate::pal::ForkEpochStamp;

use super::ffi_vtable::{
    CuStreamAttrValue, CudaDriverApiVTable, NvrtcCompiler, CUDA_ERROR_OUT_OF_MEMORY, CUDA_SUCCESS,
    CU_DEVICE_ATTRIBUTE_ASYNC_ENGINE_COUNT, CU_DEVICE_ATTRIBUTE_CLOCK_RATE,
    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
    CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH, CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE,
    CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE, CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X,
    CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y, CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z,
    CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X, CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y,
    CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z, CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE,
    CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK, CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
    CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
    CU_DEVICE_ATTRIBUTE_WARP_SIZE, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
    CU_LIMIT_PERSISTING_L2_CACHE_SIZE, CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW,
};
use super::resources::{
    CudaBuffer, CudaCompiledKernel, CudaEventSlot, CudaPrimaryContext, CudaStream,
};

// ============================================================================
// CudaDevice (implements HardwareDevice)
// ============================================================================

pub struct CudaDevice {
    handle: DeviceHandle,
    cu_device: i32,
    sm_arch: u32,
    capabilities: DeviceCapabilitiesTable,
    l2_caps: L2CacheCapabilities,
    default_stream: Arc<CudaStream>,
    events: RwLock<Vec<Arc<CudaEventSlot>>>,
    nvrtc: Option<Arc<NvrtcCompiler>>,
    next_stream_id: AtomicU32,
    next_stream_gen: AtomicU64,
    is_shutdown: AtomicBool,
    fork_epoch: ForkEpochStamp,
    primary_ctx: Arc<CudaPrimaryContext>,
    vtable: Arc<CudaDriverApiVTable>,
}

impl CudaDevice {
    pub fn enumerate_all() -> HalResult<Vec<Arc<Self>>> {
        let Some(vtable) = CudaDriverApiVTable::probe_and_load()
            .map_err(|e| e.into_hal(DeviceHandle::cuda(0)))?
        else {
            return Ok(Vec::new());
        };
        let mut count: c_int = 0;
        // SAFETY: `cuInit` already succeeded during `probe_and_load`.
        let rc = unsafe { (vtable.cu_device_get_count)(&mut count) };
        vtable
            .check_rc(rc, "cuDeviceGetCount")
            .map_err(|e| e.into_hal(DeviceHandle::cuda(0)))?;

        let nvrtc = NvrtcCompiler::probe_and_load();
        let mut devices = Vec::with_capacity(count.max(0) as usize);
        for ordinal in 0..count {
            let dev = Self::open_ordinal(Arc::clone(&vtable), nvrtc.clone(), ordinal)?;
            devices.push(dev);
        }
        Ok(devices)
    }

    pub fn open_device(ordinal: u32) -> HalResult<Arc<Self>> {
        let vtable = CudaDriverApiVTable::probe_and_load()
            .map_err(|e| e.into_hal(DeviceHandle::cuda(ordinal)))?
            .ok_or_else(|| HalError::DeviceNotFound(DeviceHandle::cuda(ordinal)))?;
        let nvrtc = NvrtcCompiler::probe_and_load();
        Self::open_ordinal(vtable, nvrtc, ordinal as i32)
    }

    fn open_ordinal(
        vtable: Arc<CudaDriverApiVTable>,
        nvrtc: Option<Arc<NvrtcCompiler>>,
        ordinal: i32,
    ) -> HalResult<Arc<Self>> {
        let handle = DeviceHandle::cuda(ordinal as u32);
        let mut cu_device: c_int = 0;
        let rc = unsafe { (vtable.cu_device_get)(&mut cu_device, ordinal) };
        vtable
            .check_rc(rc, "cuDeviceGet")
            .map_err(|e| e.into_hal(handle))?;

        let get_attr = |attr: i32| -> i32 {
            let mut val: c_int = 0;
            let _ = unsafe { (vtable.cu_device_get_attribute)(&mut val, attr, cu_device) };
            val
        };

        let mut name_buf = [0u8; 256];
        let _ = unsafe {
            (vtable.cu_device_get_name)(
                name_buf.as_mut_ptr() as *mut c_char,
                name_buf.len() as c_int,
                cu_device,
            )
        };
        let name_end = name_buf
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(name_buf.len());
        let dev_name = String::from_utf8_lossy(&name_buf[..name_end]).into_owned();

        let mut total_mem: usize = 0;
        let _ = unsafe { (vtable.cu_device_total_mem_v2)(&mut total_mem, cu_device) };

        let major = get_attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR).max(0) as u16;
        let minor = get_attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR).max(0) as u16;
        let sm_arch = (major as u32) * 10 + (minor as u32);

        let summary = DeviceCapabilitiesSummary {
            owner: handle,
            compute_major: major,
            compute_minor: minor,
            multiprocessor_count: get_attr(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT).max(0) as u32,
            warp_size: get_attr(CU_DEVICE_ATTRIBUTE_WARP_SIZE).max(32) as u32,
            max_threads_per_block: get_attr(CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK).max(1) as u32,
            max_shared_mem_per_block: get_attr(CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK)
                .max(0) as u32,
            total_memory_bytes: total_mem as u64,
            l2_cache_bytes: get_attr(CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE).max(0) as u32,
            memory_bus_width_bits: get_attr(CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH).max(0)
                as u32,
            clock_rate_khz: get_attr(CU_DEVICE_ATTRIBUTE_CLOCK_RATE).max(0) as u32,
            memory_clock_khz: get_attr(CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE).max(0) as u32,
            supports_fp16: sm_arch >= 53,
            supports_bf16: sm_arch >= 80,
            supports_tf32: sm_arch >= 80,
            supports_fp8: sm_arch >= 89,
            supports_fp4: sm_arch >= 100,
            _pad: [0; 3],
        };

        let mut capabilities = DeviceCapabilitiesTable::from_summary(
            summary,
            dev_name,
            "NVIDIA",
            format!("sm_{sm_arch}"),
        );
        capabilities.driver_version =
            format!("{}.{}", vtable.driver_version / 1000, (vtable.driver_version % 1000) / 10)
                .into_boxed_str();
        capabilities.abi_version = vtable.driver_version as u32;
        capabilities.max_grid_dims = [
            get_attr(CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X).max(1) as u32,
            get_attr(CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y).max(1) as u32,
            get_attr(CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z).max(1) as u32,
        ];
        capabilities.max_block_dims = [
            get_attr(CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X).max(1) as u32,
            get_attr(CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y).max(1) as u32,
            get_attr(CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z).max(1) as u32,
        ];
        capabilities.async_engine_count =
            get_attr(CU_DEVICE_ATTRIBUTE_ASYNC_ENGINE_COUNT).clamp(1, 255) as u8;

        let get_attr_opt = |attr: i32| -> usize {
            let mut val: c_int = 0;
            // SAFETY: `cu_device` is a valid device handle returned by `cuDeviceGet`.
            let rc = unsafe { (vtable.cu_device_get_attribute)(&mut val, attr, cu_device) };
            if rc == CUDA_SUCCESS && val > 0 {
                val as usize
            } else {
                0
            }
        };

        let l2_cache_bytes = summary.l2_cache_bytes as usize;
        let max_persisting_l2_bytes =
            get_attr_opt(CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE);
        let max_access_policy_window_bytes =
            get_attr_opt(CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE);
        let supports_l2_pinning = vtable.supports_l2_persistence_api()
            && max_persisting_l2_bytes > 0
            && max_access_policy_window_bytes > 0;
        let l2_caps = L2CacheCapabilities {
            l2_cache_bytes,
            max_persisting_l2_bytes,
            max_access_policy_window_bytes,
            supports_l2_pinning,
        };

        let fork_epoch = ForkEpochStamp::current();
        let primary_ctx = CudaPrimaryContext::retain(Arc::clone(&vtable), cu_device, fork_epoch)
            .map_err(|e| e.into_hal(handle))?;

        let default_key = StreamKey::new(handle, StreamId::DEFAULT, StreamGenId::FIRST);
        let default_stream = CudaStream::new(
            default_key,
            StreamPriority::Normal,
            StreamLeaseKind::Dedicated,
            Arc::clone(&primary_ctx),
            Arc::clone(&vtable),
        )
        .map_err(|e| e.into_hal(handle))?;

        Ok(Arc::new(Self {
            handle,
            cu_device,
            sm_arch,
            capabilities,
            l2_caps,
            default_stream,
            events: RwLock::new(Vec::new()),
            nvrtc,
            next_stream_id: AtomicU32::new(1),
            next_stream_gen: AtomicU64::new(2),
            is_shutdown: AtomicBool::new(false),
            fork_epoch,
            primary_ctx,
            vtable,
        }))
    }

    pub const fn sm_arch(&self) -> u32 {
        self.sm_arch
    }

    pub const fn cu_device(&self) -> i32 {
        self.cu_device
    }

    /// Binds this GPU's primary CUDA context as current on the calling OS thread (for external C-ABI services like NCCL).
    pub fn bind_current_ctx(&self) -> HalResult<()> {
        self.primary_ctx
            .bind_current()
            .map_err(|e| e.into_hal(self.handle))
    }

    pub fn default_stream(&self) -> Arc<CudaStream> {
        Arc::clone(&self.default_stream)
    }

    pub(crate) fn primary_ctx(&self) -> Arc<CudaPrimaryContext> {
        Arc::clone(&self.primary_ctx)
    }

    pub(crate) fn driver_vtable(&self) -> Arc<CudaDriverApiVTable> {
        Arc::clone(&self.vtable)
    }

    pub(crate) fn fork_epoch(&self) -> ForkEpochStamp {
        self.fork_epoch
    }

    /// Queries `(free_bytes, total_bytes)` on this GPU via `cuMemGetInfo_v2`.
    pub fn memory_info(&self) -> HalResult<(usize, usize)> {
        self.check_ready()?;
        let mut free_b: usize = 0;
        let mut total_b: usize = 0;
        // SAFETY: primary context is bound via `check_ready`.
        let rc = unsafe { (self.vtable.cu_mem_get_info_v2)(&mut free_b, &mut total_b) };
        self.vtable
            .check_rc(rc, "cuMemGetInfo_v2")
            .map_err(|e| e.into_hal(self.handle))?;
        Ok((free_b, total_b))
    }

    fn check_ready(&self) -> HalResult<()> {
        if self.is_shutdown.load(Ordering::Acquire) {
            return Err(HalError::DeviceShutDown(self.handle));
        }
        if let Err((expected_epoch, actual_epoch)) = self.fork_epoch.verify_current() {
            return Err(HalError::ForkedChildContextInvalid {
                device: self.handle,
                expected_epoch,
                actual_epoch,
            });
        }
        self.primary_ctx
            .bind_current()
            .map_err(|e| e.into_hal(self.handle))
    }

    fn downcast_stream<'a>(&self, stream: &'a dyn ExecutionStream) -> HalResult<&'a CudaStream> {
        if stream.device() != self.handle {
            return Err(HalError::DeviceMismatch {
                expected: self.handle,
                actual: stream.device(),
            });
        }
        stream
            .downcast_ref::<CudaStream>()
            .ok_or(HalError::InvalidArgument {
                op: "CudaDevice",
                reason: "stream is not a CudaStream",
            })
    }

    fn resolve_event(&self, token: &HalEventToken) -> HalResult<Arc<CudaEventSlot>> {
        if !token.is_valid() || token.device != self.handle {
            return Err(HalError::InvalidEventToken(*token));
        }
        let idx = token
            .slot_index()
            .ok_or(HalError::InvalidEventToken(*token))? as usize;
        let guard = self.events.read().expect("events rwlock poisoned");
        let slot = guard
            .get(idx)
            .ok_or(HalError::InvalidEventToken(*token))?;
        if slot.slot_gen != token.slot_generation() {
            return Err(HalError::InvalidEventToken(*token));
        }
        Ok(Arc::clone(slot))
    }
}

impl HardwareDevice for CudaDevice {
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
        self.check_ready()?;
        let effective_bytes = bytes.max(1);
        if hint.has_flag(AllocHint::HOST_PINNED) {
            let mut host_ptr: *mut c_void = core::ptr::null_mut();
            // SAFETY: primary context is bound; `cuMemHostAlloc` returns page-locked DMA-capable host memory.
            let rc = unsafe { (self.vtable.cu_mem_host_alloc)(&mut host_ptr, effective_bytes, 0) };
            if rc == CUDA_ERROR_OUT_OF_MEMORY {
                return Err(HalError::OutOfMemory {
                    device: self.handle,
                    requested_bytes: bytes,
                    available_bytes: None,
                });
            }
            self.vtable
                .check_rc(rc, "cuMemHostAlloc")
                .map_err(|e| e.into_hal(self.handle))?;
            if hint.has_flag(AllocHint::ZERO_INIT) && bytes > 0 {
                // SAFETY: `host_ptr` is valid for `effective_bytes` writable bytes.
                unsafe { core::ptr::write_bytes(host_ptr as *mut u8, 0, bytes) };
            }
            return Ok(Box::new(CudaPinnedHostBuffer {
                device: self.handle,
                host_ptr: host_ptr as usize,
                byte_len: bytes,
                align: align.max(256),
                fork_epoch: self.fork_epoch,
                primary_ctx: Arc::clone(&self.primary_ctx),
                vtable: Arc::clone(&self.vtable),
            }));
        }
        let mut dev_ptr: u64 = 0;
        // SAFETY: primary context is bound; `cuMemAlloc_v2` returns 256B-aligned device memory.
        let rc = unsafe { (self.vtable.cu_mem_alloc_v2)(&mut dev_ptr, effective_bytes) };
        if rc == CUDA_ERROR_OUT_OF_MEMORY {
            let avail = self.memory_info().ok().map(|(f, _)| f);
            return Err(HalError::OutOfMemory {
                device: self.handle,
                requested_bytes: bytes,
                available_bytes: avail,
            });
        }
        self.vtable
            .check_rc(rc, "cuMemAlloc_v2")
            .map_err(|e| e.into_hal(self.handle))?;

        if hint.has_flag(AllocHint::ZERO_INIT) && bytes > 0 {
            let z_rc = unsafe {
                (self.vtable.cu_memset_d8_async)(
                    dev_ptr,
                    0,
                    bytes,
                    self.default_stream.raw_stream(),
                )
            };
            self.vtable
                .check_rc(z_rc, "cuMemsetD8Async")
                .map_err(|e| e.into_hal(self.handle))?;
        }

        Ok(Box::new(CudaBuffer {
            device: self.handle,
            dev_ptr,
            byte_len: bytes,
            align: align.max(256),
            owns_memory: true,
            fork_epoch: self.fork_epoch,
            primary_ctx: Arc::clone(&self.primary_ctx),
            vtable: Arc::clone(&self.vtable),
        }))
    }

    fn create_stream(
        &self,
        prio: StreamPriority,
        lease: StreamLeaseKind,
        _part: Option<PartitionId>,
    ) -> HalResult<Arc<dyn ExecutionStream>> {
        self.check_ready()?;
        let sid = StreamId::new(self.next_stream_id.fetch_add(1, Ordering::Relaxed));
        let sgen = StreamGenId::new(self.next_stream_gen.fetch_add(1, Ordering::Relaxed));
        let key = StreamKey::new(self.handle, sid, sgen);
        let stream = CudaStream::new(
            key,
            prio,
            lease,
            Arc::clone(&self.primary_ctx),
            Arc::clone(&self.vtable),
        )
        .map_err(|e| e.into_hal(self.handle))?;
        Ok(stream)
    }

    fn record_event(
        &self,
        stream: &dyn ExecutionStream,
        flags: EventFlags,
    ) -> HalResult<HalEventToken> {
        self.check_ready()?;
        let cu_stream = self.downcast_stream(stream)?;
        let tl = cu_stream.next_timeline_value();
        let mut guard = self.events.write().expect("events rwlock poisoned");
        if guard.len() >= u16::MAX as usize {
            return Err(HalError::EventPoolExhausted {
                device: self.handle,
                capacity: u16::MAX as usize,
            });
        }
        let idx = guard.len() as u16;
        let slot = Arc::new(
            CudaEventSlot::new(
                Arc::clone(&self.primary_ctx),
                Arc::clone(&self.vtable),
                idx,
                1,
                flags,
            )
            .map_err(|e| e.into_hal(self.handle))?,
        );
        slot.record_on(cu_stream, tl)
            .map_err(|e| e.into_hal(self.handle))?;
        let packed = slot.packed_slot();
        guard.push(slot);
        Ok(HalEventToken::new(self.handle, cu_stream.key().id, packed, tl))
    }

    fn query_event(&self, token: &HalEventToken) -> HalResult<bool> {
        self.check_ready()?;
        let slot = self.resolve_event(token)?;
        slot.query_nonblocking().map_err(|e| e.into_hal(self.handle))
    }

    fn wait_event(&self, stream: &dyn ExecutionStream, token: &HalEventToken) -> HalResult<()> {
        self.check_ready()?;
        let cu_stream = self.downcast_stream(stream)?;
        let slot = self.resolve_event(token)?;
        // SAFETY: valid stream and event handles.
        let rc = unsafe {
            (self.vtable.cu_stream_wait_event)(cu_stream.raw_stream(), slot.raw_event(), 0)
        };
        self.vtable
            .check_rc(rc, "cuStreamWaitEvent")
            .map_err(|e| e.into_hal(self.handle))
    }

    fn elapsed_ms(&self, start: &HalEventToken, end: &HalEventToken) -> HalResult<f32> {
        self.check_ready()?;
        let s_slot = self.resolve_event(start)?;
        let e_slot = self.resolve_event(end)?;
        e_slot
            .elapsed_ms_since(&s_slot)
            .map_err(|e| e.into_hal(self.handle))
    }

    fn compile_kernel(&self, spec: &KernelSpec<'_>) -> HalResult<Box<dyn CompiledKernel>> {
        self.check_ready()?;
        spec.validate()?;
        if spec.target_kind != DeviceKind::CUDA {
            return Err(HalError::InvalidArgument {
                op: "CudaDevice::compile_kernel",
                reason: "KernelSpec target_kind is not DeviceKind::CUDA",
            });
        }

        let ptx_owned;
        let image_bytes: &[u8] = match spec.format_tag {
            KernelSpec::FMT_CUDA_PTX | KernelSpec::FMT_CUDA_CUBIN => spec.binary,
            KernelSpec::FMT_CUDA_NVRTC_SRC => {
                let nvrtc = self.nvrtc.as_ref().ok_or(HalError::UnsupportedCapability {
                    device: self.handle,
                    capability: "libnvrtc",
                })?;
                let src_str = core::str::from_utf8(spec.binary).map_err(|_| {
                    HalError::InvalidArgument {
                        op: "CudaDevice::compile_kernel",
                        reason: "NVRTC source is not valid UTF-8",
                    }
                })?;
                ptx_owned = nvrtc
                    .compile_to_ptx(src_str, spec.name, self.sm_arch)
                    .map_err(|e| e.into_hal(self.handle))?;
                &ptx_owned
            }
            _ => {
                return Err(HalError::InvalidArgument {
                    op: "CudaDevice::compile_kernel",
                    reason: "unsupported CUDA kernel format tag",
                });
            }
        };

        let kernel = CudaCompiledKernel::load_module(
            spec.name,
            spec.entry_point,
            spec.fallback_entry_point,
            image_bytes,
            Arc::clone(&self.primary_ctx),
            Arc::clone(&self.vtable),
        )
        .map_err(|e| e.into_hal(self.handle))?;
        Ok(Box::new(kernel))
    }

    fn launch(
        &self,
        stream: &dyn ExecutionStream,
        kernel: &dyn CompiledKernel,
        args: &KernelArgs<'_>,
        ctx: &ExecutionContext,
    ) -> HalResult<()> {
        self.check_ready()?;
        args.grid.validate()?;
        let cu_stream = self.downcast_stream(stream)?;
        let cu_kernel =
            kernel
                .downcast_ref::<CudaCompiledKernel>()
                .ok_or(HalError::InvalidArgument {
                    op: "CudaDevice::launch",
                    reason: "kernel is not a CudaCompiledKernel",
                })?;

        let total_args = args.total_arg_count();
        // Pack device pointers + u64 scalars into stable stack-backed arrays (<= 32 args zero-heap).
        let mut dev_ptrs = [0u64; 32];
        let mut scalars = [0u64; 32];
        let mut param_ptrs: [*mut c_void; 32] = [ptr::null_mut(); 32];
        if total_args > 32 {
            return Err(HalError::InvalidArgument {
                op: "CudaDevice::launch",
                reason: "kernel exceeds 32 stack-packed arguments",
            });
        }
        for (i, buf) in args.buffers.iter().enumerate() {
            if buf.device() != self.handle {
                return Err(HalError::DeviceMismatch {
                    expected: self.handle,
                    actual: buf.device(),
                });
            }
            dev_ptrs[i] = buf.raw_ptr() as u64;
            param_ptrs[i] = (&mut dev_ptrs[i] as *mut u64) as *mut c_void;
        }
        let b_len = args.buffers.len();
        for (j, &s) in args.scalars_u64.iter().enumerate() {
            scalars[j] = s;
            param_ptrs[b_len + j] = (&mut scalars[j] as *mut u64) as *mut c_void;
        }

        let tma_ok = !ctx.deterministic
            && self.capabilities.supports_tma
            && (args.grid.flags & crate::core::LaunchGrid::FLAG_USE_NON_TMA_FALLBACK) == 0;
        let func = cu_kernel.select_entry(tma_ok);

        // Opt into extended dynamic shared memory (> 48 KiB, e.g. Gemma-3 head_dim=256 FlashAttn
        // requiring 64 KiB SMEM on SM80/86/89/90/100/120!) at most once per high-water mark.
        let req_smem = args.grid.shared_mem_bytes;
        if req_smem > cu_kernel.max_dynamic_smem.load(Ordering::Relaxed) {
            if let Some(set_attr) = self.vtable.cu_func_set_attribute {
                // SAFETY: `func` is a valid CUfunction in the current primary CUDA context.
                let attr_rc = unsafe {
                    set_attr(
                        func,
                        CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                        req_smem as c_int,
                    )
                };
                if attr_rc != CUDA_SUCCESS {
                    return Err(HalError::KernelLaunchFailed {
                        device: self.handle,
                        kernel_name: Box::from(cu_kernel.name()),
                        code: attr_rc as i64,
                    });
                }
                cu_kernel.max_dynamic_smem.fetch_max(req_smem, Ordering::Relaxed);
            }
        }

        // SAFETY: `func`, `cu_stream`, and `param_ptrs` point to live values for the duration of `cuLaunchKernel`.
        let rc = unsafe {
            (self.vtable.cu_launch_kernel)(
                func,
                args.grid.grid[0],
                args.grid.grid[1],
                args.grid.grid[2],
                args.grid.block[0],
                args.grid.block[1],
                args.grid.block[2],
                args.grid.shared_mem_bytes,
                cu_stream.raw_stream(),
                param_ptrs.as_mut_ptr(),
                ptr::null_mut(),
            )
        };
        if rc != CUDA_SUCCESS {
            return Err(HalError::KernelLaunchFailed {
                device: self.handle,
                kernel_name: Box::from(cu_kernel.name()),
                code: rc as i64,
            });
        }
        Ok(())
    }

    fn copy_async(
        &self,
        stream: &dyn ExecutionStream,
        src: CopyEndpoint<'_>,
        dst: CopyEndpoint<'_>,
        bytes: usize,
    ) -> HalResult<()> {
        self.check_ready()?;
        src.validate_bounds(bytes)?;
        dst.validate_bounds(bytes)?;
        if bytes == 0 {
            return Ok(());
        }
        let cu_stream = self.downcast_stream(stream)?;
        let kind = CopyEndpoint::classify_copy(&src, &dst);

        let dev_addr = |ep: CopyEndpoint<'_>| -> HalResult<u64> {
            match ep {
                CopyEndpoint::DeviceBuf { buf, offset_bytes } => {
                    if buf.device() != self.handle {
                        return Err(HalError::DeviceMismatch {
                            expected: self.handle,
                            actual: buf.device(),
                        });
                    }
                    Ok((buf.raw_ptr() + offset_bytes) as u64)
                }
                CopyEndpoint::DeviceRawPtr { device, ptr } => {
                    if device != self.handle {
                        return Err(HalError::DeviceMismatch {
                            expected: self.handle,
                            actual: device,
                        });
                    }
                    Ok(ptr as u64)
                }
                _ => Err(HalError::InvalidArgument {
                    op: "copy_async",
                    reason: "expected device endpoint",
                }),
            }
        };

        match kind {
            MemoryCopyKind::HostToDevice => {
                let CopyEndpoint::HostReadPtr { ptr: h_ptr, .. } = src else {
                    return Err(HalError::InvalidArgument {
                        op: "copy_async",
                        reason: "H2D source must be HostReadPtr",
                    });
                };
                let d_ptr = dev_addr(dst)?;
                // SAFETY: bounds validated; stream and pointers are valid.
                let rc = unsafe {
                    (self.vtable.cu_memcpy_htod_async_v2)(
                        d_ptr,
                        h_ptr as *const c_void,
                        bytes,
                        cu_stream.raw_stream(),
                    )
                };
                self.vtable
                    .check_rc(rc, "cuMemcpyHtoDAsync_v2")
                    .map_err(|e| e.into_hal(self.handle))
            }
            MemoryCopyKind::DeviceToHost => {
                let d_ptr = dev_addr(src)?;
                let CopyEndpoint::HostWritePtr { ptr: h_ptr, .. } = dst else {
                    return Err(HalError::InvalidArgument {
                        op: "copy_async",
                        reason: "D2H destination must be HostWritePtr",
                    });
                };
                // SAFETY: bounds validated; stream and pointers are valid.
                let rc = unsafe {
                    (self.vtable.cu_memcpy_dtoh_async_v2)(
                        h_ptr as *mut c_void,
                        d_ptr,
                        bytes,
                        cu_stream.raw_stream(),
                    )
                };
                self.vtable
                    .check_rc(rc, "cuMemcpyDtoHAsync_v2")
                    .map_err(|e| e.into_hal(self.handle))
            }
            MemoryCopyKind::DeviceToDevice => {
                let s_ptr = dev_addr(src)?;
                let d_ptr = dev_addr(dst)?;
                // SAFETY: bounds validated; both pointers reside on this device.
                let rc = unsafe {
                    (self.vtable.cu_memcpy_dtod_async_v2)(
                        d_ptr,
                        s_ptr,
                        bytes,
                        cu_stream.raw_stream(),
                    )
                };
                self.vtable
                    .check_rc(rc, "cuMemcpyDtoDAsync_v2")
                    .map_err(|e| e.into_hal(self.handle))
            }
            _ => Err(HalError::UnsupportedCapability {
                device: self.handle,
                capability: "copy_kind",
            }),
        }
    }

    fn synchronize(&self, stream: &dyn ExecutionStream) -> HalResult<()> {
        self.check_ready()?;
        let cu_stream = self.downcast_stream(stream)?;
        // SAFETY: primary context is bound and stream is live.
        let rc = unsafe { (self.vtable.cu_stream_synchronize)(cu_stream.raw_stream()) };
        self.vtable
            .check_rc(rc, "cuStreamSynchronize")
            .map_err(|e| e.into_hal(self.handle))
    }

    fn shutdown(&self) -> HalResult<()> {
        if self.is_shutdown.swap(true, Ordering::AcqRel) {
            return Ok(());
        }
        let _ = self.primary_ctx.synchronize();
        self.events.write().expect("events rwlock poisoned").clear();
        Ok(())
    }

    fn l2_cache_capabilities(&self) -> L2CacheCapabilities {
        self.l2_caps
    }

    fn set_persisting_l2_cache_size(&self, bytes: usize) -> HalResult<usize> {
        self.check_ready()?;
        if !self.l2_caps.supports_l2_pinning {
            return Err(HalError::UnsupportedCapability {
                device: self.handle,
                capability: "l2_cache_persistence",
            });
        }
        let Some(set_limit) = self.vtable.cu_ctx_set_limit else {
            return Err(HalError::UnsupportedCapability {
                device: self.handle,
                capability: "cuCtxSetLimit",
            });
        };
        let clamped = bytes.min(self.l2_caps.max_persisting_l2_bytes);
        // SAFETY: primary context is bound via `check_ready`; `clamped <= max_persisting_l2_bytes`.
        let rc = unsafe { set_limit(CU_LIMIT_PERSISTING_L2_CACHE_SIZE, clamped) };
        self.vtable
            .check_rc(rc, "cuCtxSetLimit(CU_LIMIT_PERSISTING_L2_CACHE_SIZE)")
            .map_err(|e| e.into_hal(self.handle))?;
        Ok(clamped)
    }

    fn reset_persisting_l2_cache(&self) -> HalResult<()> {
        self.check_ready()?;
        if !self.l2_caps.supports_l2_pinning {
            return Err(HalError::UnsupportedCapability {
                device: self.handle,
                capability: "l2_cache_persistence",
            });
        }
        let Some(reset_fn) = self.vtable.cu_ctx_reset_persisting_l2_cache else {
            return Err(HalError::UnsupportedCapability {
                device: self.handle,
                capability: "cuCtxResetPersistingL2Cache",
            });
        };
        // SAFETY: primary context is bound via `check_ready`.
        let rc = unsafe { reset_fn() };
        self.vtable
            .check_rc(rc, "cuCtxResetPersistingL2Cache")
            .map_err(|e| e.into_hal(self.handle))
    }

    fn set_stream_l2_access_window(
        &self,
        stream: &dyn ExecutionStream,
        window: &L2AccessPolicyWindow,
    ) -> HalResult<()> {
        self.check_ready()?;
        if !self.l2_caps.supports_l2_pinning {
            return Err(HalError::UnsupportedCapability {
                device: self.handle,
                capability: "l2_cache_persistence",
            });
        }
        let Some(set_attr) = self.vtable.cu_stream_set_attribute else {
            return Err(HalError::UnsupportedCapability {
                device: self.handle,
                capability: "cuStreamSetAttribute",
            });
        };
        let cu_stream = self.downcast_stream(stream)?;
        window.validate()?;
        if window.num_bytes > self.l2_caps.max_access_policy_window_bytes {
            return Err(HalError::InvalidArgument {
                op: "CudaDevice::set_stream_l2_access_window",
                reason: "window.num_bytes exceeds device max_access_policy_window_bytes",
            });
        }
        let attr = CuStreamAttrValue::from_access_policy_window(window);
        // SAFETY: primary context is bound via `check_ready`; `cu_stream` is a live CUstream on
        // this context; `attr` is a zero-padded 64-byte `CUstreamAttrValue`.
        let rc = unsafe {
            set_attr(
                cu_stream.raw_stream(),
                CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW,
                &attr as *const CuStreamAttrValue,
            )
        };
        self.vtable
            .check_rc(rc, "cuStreamSetAttribute(ACCESS_POLICY_WINDOW)")
            .map_err(|e| e.into_hal(self.handle))
    }
}

/// Page-locked (`cuMemHostAlloc`) host buffer enabling true async PCIe DMA (`cuMemcpyDtoHAsync_v2`).
pub struct CudaPinnedHostBuffer {
    device: DeviceHandle,
    host_ptr: usize,
    byte_len: usize,
    align: usize,
    fork_epoch: ForkEpochStamp,
    primary_ctx: Arc<CudaPrimaryContext>,
    vtable: Arc<CudaDriverApiVTable>,
}

// SAFETY: page-locked host memory address is valid across threads in the same process.
unsafe impl Send for CudaPinnedHostBuffer {}
unsafe impl Sync for CudaPinnedHostBuffer {}

impl DeviceBuffer for CudaPinnedHostBuffer {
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
        self.host_ptr
    }
    fn as_host_slice(&self) -> Option<&[u8]> {
        if self.host_ptr == 0 {
            return None;
        }
        // SAFETY: `host_ptr` is valid page-locked memory for `byte_len` bytes while `self` is alive.
        Some(unsafe { core::slice::from_raw_parts(self.host_ptr as *const u8, self.byte_len) })
    }
    fn as_host_slice_mut(&mut self) -> Option<&mut [u8]> {
        if self.host_ptr == 0 {
            return None;
        }
        // SAFETY: `&mut self` guarantees exclusive access to `byte_len` page-locked bytes.
        Some(unsafe { core::slice::from_raw_parts_mut(self.host_ptr as *mut u8, self.byte_len) })
    }
    fn as_any(&self) -> &dyn core::any::Any {
        self
    }
}

impl Drop for CudaPinnedHostBuffer {
    fn drop(&mut self) {
        if self.host_ptr != 0 && ForkEpochStamp::current() == self.fork_epoch {
            if self.primary_ctx.bind_current().is_ok() {
                // SAFETY: `host_ptr` was allocated via `cuMemHostAlloc` in this process.
                let _ = unsafe { (self.vtable.cu_mem_free_host)(self.host_ptr as *mut c_void) };
            }
        }
    }
}
