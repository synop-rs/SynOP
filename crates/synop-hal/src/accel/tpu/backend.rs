//! [`TpuDevice`] enumeration and [`HardwareDevice`] trait implementation over OpenXLA PJRT.

use core::ffi::{c_char, c_int, c_void};
use core::ptr;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Instant;

use crate::core::{
    AllocHint, CompiledKernel, CopyEndpoint, DeviceBuffer, DeviceCapabilitiesSummary,
    DeviceCapabilitiesTable, DeviceHandle, DeviceId, DeviceKind, EventFlags, ExecutionContext,
    ExecutionStream, HalError, HalEventToken, HalResult, HardwareDevice, KernelArgs, KernelSpec,
    PartitionId, StreamGenId, StreamId, StreamKey, StreamLeaseKind, StreamPriority,
};

use super::pjrt_ffi::{
    PjrtApiVTable, PjrtBufferToHostBufferArgs, PjrtClientAddressableDevicesArgs,
    PjrtClientBufferFromHostBufferArgs, PjrtClientCompileArgs, PjrtClientCreateArgs,
    PjrtClientPlatformNameArgs, PjrtDeviceDescriptionIdArgs, PjrtDeviceDescriptionKindArgs,
    PjrtDeviceDescriptionToStringArgs, PjrtDeviceGetDescriptionArgs, PjrtEventIsReadyArgs,
    PjrtExecuteOptions, PjrtLoadedExecutableExecuteArgs, PjrtProgram, PJRT_BUFFER_TYPE_U8,
    PJRT_HOST_BUFFER_SEMANTICS_IMMUTABLE_ONLY_DURING_CALL,
};
use super::resources::{
    PjrtClientOwner, TpuBuffer, TpuCompiledExecutable, TpuEventSlot, TpuStream,
};

/// Google TPU / OpenXLA PJRT Accelerator Device (`impl HardwareDevice`).
pub struct TpuDevice {
    handle: DeviceHandle,
    raw_device: *mut c_void,
    client: Arc<PjrtClientOwner>,
    capabilities: DeviceCapabilitiesTable,
    next_stream_id: AtomicU32,
    next_stream_gen: AtomicU64,
    events: RwLock<Vec<TpuEventSlot>>,
    is_shutdown: AtomicBool,
}

// SAFETY: `PJRT_Device*` is immutable and owned by `PjrtClientOwner`.
unsafe impl Send for TpuDevice {}
unsafe impl Sync for TpuDevice {}

impl TpuDevice {
    /// Non-panicking enumeration via `PJRT_PLUGIN_PATH` or `libtpu.so`. Returns `Ok(vec![])` if absent.
    pub fn enumerate_all() -> HalResult<Vec<Arc<Self>>> {
        let Some(vtable) = PjrtApiVTable::probe_and_load() else {
            return Ok(Vec::new());
        };
        Self::enumerate_from_vtable(vtable, DeviceKind::TPU)
    }

    /// Loads any third-party OpenXLA PJRT plugin `.so` (TPU, XLA GPU/CPU, or NPU) and enumerates devices.
    pub fn enumerate_from_plugin_path(path: &str, kind: DeviceKind) -> HalResult<Vec<Arc<Self>>> {
        let vtable = PjrtApiVTable::load_from_path(path)?;
        Self::enumerate_from_vtable(vtable, kind)
    }

    /// Enumerates addressable devices directly from an already-loaded `PjrtApiVTable` (also enables
    /// in-process C ABI PJRT plugins and ABI verification).
    pub fn enumerate_from_vtable(
        vtable: Arc<PjrtApiVTable>,
        kind: DeviceKind,
    ) -> HalResult<Vec<Arc<Self>>> {
        let raw = vtable.raw();
        let create_fn = raw.pjrt_client_create.ok_or(HalError::InvalidArgument {
            op: "TpuDevice::enumerate_from_vtable",
            reason: "PJRT_Client_Create missing",
        })?;
        let mut cargs = PjrtClientCreateArgs {
            struct_size: core::mem::size_of::<PjrtClientCreateArgs>(),
            extension_start: ptr::null_mut(),
            create_options: ptr::null(),
            num_options: 0,
            kv_get_callback: ptr::null(),
            kv_get_user_arg: ptr::null_mut(),
            kv_put_callback: ptr::null(),
            kv_put_user_arg: ptr::null_mut(),
            client: ptr::null_mut(),
            kv_try_get_callback: ptr::null(),
            kv_try_get_user_arg: ptr::null_mut(),
        };
        let err = unsafe { create_fn(&mut cargs) };
        vtable.check_err(DeviceHandle::new(kind, DeviceId(0)), err, "PJRT_Client_Create")?;
        if cargs.client.is_null() {
            return Ok(Vec::new());
        }

        let client = Arc::new(PjrtClientOwner {
            raw_client: cargs.client,
            vtable: Arc::clone(&vtable),
        });

        let mut platform_name = String::from("tpu");
        if let Some(pn_fn) = raw.pjrt_client_platform_name {
            let mut pargs = PjrtClientPlatformNameArgs {
                struct_size: core::mem::size_of::<PjrtClientPlatformNameArgs>(),
                extension_start: ptr::null_mut(),
                client: client.raw_client,
                platform_name: ptr::null(),
                platform_name_size: 0,
            };
            let perr = unsafe { pn_fn(&mut pargs) };
            if perr.is_null() && !pargs.platform_name.is_null() && pargs.platform_name_size > 0 {
                let s = unsafe {
                    core::slice::from_raw_parts(
                        pargs.platform_name as *const u8,
                        pargs.platform_name_size,
                    )
                };
                platform_name = String::from_utf8_lossy(s).into_owned();
            } else {
                let _ = vtable.check_err(DeviceHandle::new(kind, DeviceId(0)), perr, "PJRT_Client_PlatformName");
            }
        }

        let addr_fn = raw
            .pjrt_client_addressable_devices
            .ok_or(HalError::InvalidArgument {
                op: "TpuDevice::enumerate_from_vtable",
                reason: "PJRT_Client_AddressableDevices missing",
            })?;
        let mut dargs = PjrtClientAddressableDevicesArgs {
            struct_size: core::mem::size_of::<PjrtClientAddressableDevicesArgs>(),
            extension_start: ptr::null_mut(),
            client: client.raw_client,
            addressable_devices: ptr::null(),
            num_addressable_devices: 0,
        };
        let derr = unsafe { addr_fn(&mut dargs) };
        vtable.check_err(
            DeviceHandle::new(kind, DeviceId(0)),
            derr,
            "PJRT_Client_AddressableDevices",
        )?;

        if dargs.addressable_devices.is_null() || dargs.num_addressable_devices == 0 {
            return Ok(Vec::new());
        }
        let dev_ptrs = unsafe {
            core::slice::from_raw_parts(dargs.addressable_devices, dargs.num_addressable_devices)
        };

        let mut out = Vec::with_capacity(dev_ptrs.len());
        for (idx, &raw_dev) in dev_ptrs.iter().enumerate() {
            let mut dev_id = idx as u32;
            let mut dev_name = format!("PJRT {platform_name} Device #{idx}");
            let mut dev_kind_str = platform_name.clone();

            if let Some(get_desc) = raw.pjrt_device_get_description {
                let mut desc_args = PjrtDeviceGetDescriptionArgs {
                    struct_size: core::mem::size_of::<PjrtDeviceGetDescriptionArgs>(),
                    extension_start: ptr::null_mut(),
                    device: raw_dev,
                    device_description: ptr::null_mut(),
                };
                let e = unsafe { get_desc(&mut desc_args) };
                if e.is_null() && !desc_args.device_description.is_null() {
                    let desc = desc_args.device_description;
                    if let Some(id_fn) = raw.pjrt_device_description_id {
                        let mut ia = PjrtDeviceDescriptionIdArgs {
                            struct_size: core::mem::size_of::<PjrtDeviceDescriptionIdArgs>(),
                            extension_start: ptr::null_mut(),
                            device_description: desc,
                            id: idx as c_int,
                        };
                        if unsafe { id_fn(&mut ia) }.is_null() && ia.id >= 0 {
                            dev_id = ia.id as u32;
                        }
                    }
                    if let Some(kind_fn) = raw.pjrt_device_description_kind {
                        let mut ka = PjrtDeviceDescriptionKindArgs {
                            struct_size: core::mem::size_of::<PjrtDeviceDescriptionKindArgs>(),
                            extension_start: ptr::null_mut(),
                            device_description: desc,
                            device_kind: ptr::null(),
                            device_kind_size: 0,
                        };
                        if unsafe { kind_fn(&mut ka) }.is_null()
                            && !ka.device_kind.is_null()
                            && ka.device_kind_size > 0
                        {
                            let s = unsafe {
                                core::slice::from_raw_parts(
                                    ka.device_kind as *const u8,
                                    ka.device_kind_size,
                                )
                            };
                            dev_kind_str = String::from_utf8_lossy(s).into_owned();
                        }
                    }
                    if let Some(ts_fn) = raw.pjrt_device_description_to_string {
                        let mut ta = PjrtDeviceDescriptionToStringArgs {
                            struct_size: core::mem::size_of::<PjrtDeviceDescriptionToStringArgs>(),
                            extension_start: ptr::null_mut(),
                            device_description: desc,
                            to_string: ptr::null(),
                            to_string_size: 0,
                        };
                        if unsafe { ts_fn(&mut ta) }.is_null()
                            && !ta.to_string.is_null()
                            && ta.to_string_size > 0
                        {
                            let s = unsafe {
                                core::slice::from_raw_parts(
                                    ta.to_string as *const u8,
                                    ta.to_string_size,
                                )
                            };
                            dev_name = String::from_utf8_lossy(s).into_owned();
                        }
                    }
                }
            }

            let handle = DeviceHandle::new(kind, DeviceId(dev_id));
            let summary = DeviceCapabilitiesSummary {
                owner: handle,
                compute_major: raw.pjrt_api_version.major_version.max(0) as u16,
                compute_minor: raw.pjrt_api_version.minor_version.max(0) as u16,
                multiprocessor_count: 2, // MXU cores per TPU chip
                warp_size: 128,          // TPU 128x128 MXU systolic array width
                max_threads_per_block: 128,
                max_shared_mem_per_block: 16 * 1024 * 1024,
                total_memory_bytes: 0,
                l2_cache_bytes: 0,
                memory_bus_width_bits: 4096,
                clock_rate_khz: 0,
                memory_clock_khz: 0,
                supports_fp16: true,
                supports_bf16: true,
                supports_tf32: false,
                supports_fp8: true,
                supports_fp4: false,
                _pad: [0; 3],
            };
            let mut capabilities = DeviceCapabilitiesTable::from_summary(
                summary,
                dev_name,
                if platform_name == "tpu" {
                    "Google TPU (OpenXLA PJRT)"
                } else {
                    "OpenXLA PJRT"
                },
                "stablehlo",
            );
            capabilities.arch_name = dev_kind_str.into_boxed_str();
            capabilities.supports_uma_zero_copy = false;
            capabilities.supports_graph_capture = true;

            out.push(Arc::new(Self {
                handle,
                raw_device: raw_dev,
                client: Arc::clone(&client),
                capabilities,
                next_stream_id: AtomicU32::new(1),
                next_stream_gen: AtomicU64::new(2),
                events: RwLock::new(Vec::new()),
                is_shutdown: AtomicBool::new(false),
            }));
        }
        Ok(out)
    }

    fn upload_u8_buffer(&self, bytes: &[u8]) -> HalResult<*mut c_void> {
        let raw = self.client.vtable.raw();
        let from_host = raw
            .pjrt_client_buffer_from_host_buffer
            .ok_or(HalError::UnsupportedCapability {
                device: self.handle,
                capability: "PJRT_Client_BufferFromHostBuffer",
            })?;
        let dim = bytes.len() as i64;
        let mut args = PjrtClientBufferFromHostBufferArgs {
            struct_size: core::mem::size_of::<PjrtClientBufferFromHostBufferArgs>(),
            extension_start: ptr::null_mut(),
            client: self.client.raw_client,
            data: bytes.as_ptr() as *const c_void,
            type_: PJRT_BUFFER_TYPE_U8,
            dims: &dim,
            num_dims: 1,
            byte_strides: ptr::null(),
            num_byte_strides: 0,
            host_buffer_semantics: PJRT_HOST_BUFFER_SEMANTICS_IMMUTABLE_ONLY_DURING_CALL,
            device: self.raw_device,
            memory: ptr::null_mut(),
            device_layout: ptr::null_mut(),
            done_with_host_buffer: ptr::null_mut(),
            buffer: ptr::null_mut(),
        };
        let err = unsafe { from_host(&mut args) };
        self.client
            .vtable
            .check_err(self.handle, err, "PJRT_Client_BufferFromHostBuffer")?;
        if !args.done_with_host_buffer.is_null() {
            self.client
                .vtable
                .await_and_destroy_event(self.handle, args.done_with_host_buffer)?;
        }
        Ok(args.buffer)
    }
}

impl HardwareDevice for TpuDevice {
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
        _hint: AllocHint,
    ) -> HalResult<Box<dyn DeviceBuffer>> {
        if self.is_shutdown.load(Ordering::Acquire) {
            return Err(HalError::DeviceShutDown(self.handle));
        }
        let zeros = vec![0u8; bytes.max(1)];
        let raw_buf = self.upload_u8_buffer(&zeros[..bytes])?;
        Ok(Box::new(TpuBuffer {
            device: self.handle,
            raw_buf: Mutex::new(raw_buf as usize),
            byte_len: bytes,
            align: align.max(128),
            client: Arc::clone(&self.client),
        }))
    }

    fn create_stream(
        &self,
        prio: StreamPriority,
        _lease: StreamLeaseKind,
        _part: Option<PartitionId>,
    ) -> HalResult<Arc<dyn ExecutionStream>> {
        let key = StreamKey::new(
            self.handle,
            StreamId::new(self.next_stream_id.fetch_add(1, Ordering::Relaxed)),
            StreamGenId::new(self.next_stream_gen.fetch_add(1, Ordering::Relaxed)),
        );
        Ok(Arc::new(TpuStream {
            key,
            priority: prio,
            pending_event: Mutex::new(0),
            client: Arc::clone(&self.client),
        }))
    }

    fn record_event(
        &self,
        stream: &dyn ExecutionStream,
        _flags: EventFlags,
    ) -> HalResult<HalEventToken> {
        let ts = stream
            .downcast_ref::<TpuStream>()
            .ok_or(HalError::InvalidArgument {
                op: "TpuDevice::record_event",
                reason: "stream is not a TpuStream",
            })?;
        let ev = ts.take_pending_event();
        let mut g = self.events.write().expect("tpu events poisoned");
        let idx = g.len() as u16;
        g.push(TpuEventSlot {
            pjrt_event: Mutex::new(ev as usize),
            recorded_at: Instant::now(),
            device: self.handle,
            client: Arc::clone(&self.client),
        });
        Ok(HalEventToken::new(
            self.handle,
            ts.key.id,
            HalEventToken::pack_pool_slot(idx, 1),
            idx as u64 + 1,
        ))
    }

    fn query_event(&self, token: &HalEventToken) -> HalResult<bool> {
        let idx = token
            .slot_index()
            .ok_or(HalError::InvalidEventToken(*token))? as usize;
        let g = self.events.read().expect("tpu events poisoned");
        let slot = g.get(idx).ok_or(HalError::InvalidEventToken(*token))?;
        let ev = (*slot.pjrt_event.lock().expect("tpu event poisoned")) as *mut c_void;
        if ev.is_null() {
            return Ok(true);
        }
        let Some(is_ready_fn) = self.client.vtable.raw().pjrt_event_is_ready else {
            return Ok(true);
        };
        let mut rargs = PjrtEventIsReadyArgs {
            struct_size: core::mem::size_of::<PjrtEventIsReadyArgs>(),
            extension_start: ptr::null_mut(),
            event: ev,
            is_ready: false,
        };
        let err = unsafe { is_ready_fn(&mut rargs) };
        self.client
            .vtable
            .check_err(self.handle, err, "PJRT_Event_IsReady")?;
        Ok(rargs.is_ready)
    }

    fn wait_event(&self, _stream: &dyn ExecutionStream, token: &HalEventToken) -> HalResult<()> {
        let idx = token
            .slot_index()
            .ok_or(HalError::InvalidEventToken(*token))? as usize;
        let ev = {
            let g = self.events.read().expect("tpu events poisoned");
            let slot = g.get(idx).ok_or(HalError::InvalidEventToken(*token))?;
            let mut eg = slot.pjrt_event.lock().expect("tpu event poisoned");
            let v = *eg as *mut c_void;
            *eg = 0;
            v
        };
        self.client.vtable.await_and_destroy_event(self.handle, ev)
    }

    fn elapsed_ms(&self, start: &HalEventToken, end: &HalEventToken) -> HalResult<f32> {
        let si = start
            .slot_index()
            .ok_or(HalError::InvalidEventToken(*start))? as usize;
        let ei = end.slot_index().ok_or(HalError::InvalidEventToken(*end))? as usize;
        let g = self.events.read().expect("tpu events poisoned");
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
        let format_str: &[u8] = match spec.format_tag {
            KernelSpec::FMT_TPU_STABLEHLO => b"mlir",
            KernelSpec::FMT_NPU_SUBGRAPH => b"hlo",
            _ => {
                return Err(HalError::InvalidArgument {
                    op: "TpuDevice::compile_kernel",
                    reason: "expected FMT_TPU_STABLEHLO (mlir) or FMT_NPU_SUBGRAPH (hlo)",
                });
            }
        };
        let compile_fn =
            self.client
                .vtable
                .raw()
                .pjrt_client_compile
                .ok_or(HalError::UnsupportedCapability {
                    device: self.handle,
                    capability: "PJRT_Client_Compile",
                })?;

        let prog = PjrtProgram {
            struct_size: core::mem::size_of::<PjrtProgram>(),
            extension_start: ptr::null_mut(),
            code: spec.binary.as_ptr() as *mut c_char,
            code_size: spec.binary.len(),
            format: format_str.as_ptr() as *const c_char,
            format_size: format_str.len(),
        };
        let mut cargs = PjrtClientCompileArgs {
            struct_size: core::mem::size_of::<PjrtClientCompileArgs>(),
            extension_start: ptr::null_mut(),
            client: self.client.raw_client,
            program: &prog,
            compile_options: ptr::null(),
            compile_options_size: 0,
            executable: ptr::null_mut(),
        };
        let err = unsafe { compile_fn(&mut cargs) };
        self.client
            .vtable
            .check_err(self.handle, err, "PJRT_Client_Compile")?;
        if cargs.executable.is_null() {
            return Err(HalError::DriverBackendError {
                device: self.handle,
                backend: "pjrt_tpu",
                raw_code: -1,
                message: "PJRT_Client_Compile returned null executable".into(),
            });
        }
        Ok(Box::new(TpuCompiledExecutable {
            device: self.handle,
            name: Arc::from(spec.name),
            raw_exec: cargs.executable,
            client: Arc::clone(&self.client),
        }))
    }

    fn launch(
        &self,
        stream: &dyn ExecutionStream,
        kernel: &dyn CompiledKernel,
        args: &KernelArgs<'_>,
        _ctx: &ExecutionContext,
    ) -> HalResult<()> {
        let ts = stream
            .downcast_ref::<TpuStream>()
            .ok_or(HalError::InvalidArgument {
                op: "TpuDevice::launch",
                reason: "stream is not a TpuStream",
            })?;
        let exec = kernel
            .downcast_ref::<TpuCompiledExecutable>()
            .ok_or(HalError::InvalidArgument {
                op: "TpuDevice::launch",
                reason: "kernel is not a TpuCompiledExecutable",
            })?;
        let exec_fn = self
            .client
            .vtable
            .raw()
            .pjrt_loaded_executable_execute
            .ok_or(HalError::UnsupportedCapability {
                device: self.handle,
                capability: "PJRT_LoadedExecutable_Execute",
            })?;

        // Convention: if `scalars_u64[0]` is supplied, it specifies `num_inputs` and the remaining
        // `buffers[num_inputs..]` receive the PJRT outputs; otherwise the last buffer is the single output.
        let total = args.buffers.len();
        let num_inputs = if let Some(&n_in) = args.scalars_u64.first() {
            (n_in as usize).min(total)
        } else {
            total.saturating_sub(1)
        };
        let num_outputs = total - num_inputs;

        let mut in_raw: Vec<*mut c_void> = Vec::with_capacity(num_inputs);
        for b in &args.buffers[..num_inputs] {
            let tb = b
                .downcast_ref::<TpuBuffer>()
                .ok_or(HalError::InvalidArgument {
                    op: "TpuDevice::launch",
                    reason: "input buffer is not a TpuBuffer",
                })?;
            in_raw.push(tb.current_raw());
        }
        let mut out_tpu_bufs: Vec<&TpuBuffer> = Vec::with_capacity(num_outputs);
        for b in &args.buffers[num_inputs..] {
            let tb = b
                .downcast_ref::<TpuBuffer>()
                .ok_or(HalError::InvalidArgument {
                    op: "TpuDevice::launch",
                    reason: "output buffer is not a TpuBuffer",
                })?;
            out_tpu_bufs.push(tb);
        }

        let mut out_raw: Vec<*mut c_void> = vec![ptr::null_mut(); num_outputs];
        let in_list_ptr: *const *mut c_void = in_raw.as_ptr();
        let out_list_ptr: *mut *mut c_void = out_raw.as_mut_ptr();
        let mut complete_ev: *mut c_void = ptr::null_mut();
        let mut options = PjrtExecuteOptions::zeroed();

        let mut eargs = PjrtLoadedExecutableExecuteArgs {
            struct_size: core::mem::size_of::<PjrtLoadedExecutableExecuteArgs>(),
            extension_start: ptr::null_mut(),
            executable: exec.raw_exec,
            options: &mut options,
            argument_lists: &in_list_ptr,
            num_devices: 1,
            num_args: num_inputs,
            output_lists: &out_list_ptr,
            device_complete_events: &mut complete_ev,
            execute_device: self.raw_device,
        };
        let err = unsafe { exec_fn(&mut eargs) };
        self.client
            .vtable
            .check_err(self.handle, err, "PJRT_LoadedExecutable_Execute")?;

        for (tb, new_raw) in out_tpu_bufs.iter().zip(out_raw.into_iter()) {
            if !new_raw.is_null() {
                tb.replace_raw(new_raw);
            }
        }
        if !complete_ev.is_null() {
            ts.set_pending_event(complete_ev);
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
        src.validate_bounds(bytes)?;
        dst.validate_bounds(bytes)?;
        if bytes == 0 {
            return Ok(());
        }
        let ts = stream
            .downcast_ref::<TpuStream>()
            .ok_or(HalError::InvalidArgument {
                op: "TpuDevice::copy_async",
                reason: "stream is not a TpuStream",
            })?;

        match (src, dst) {
            // Host -> TPU HBM (`PJRT_Client_BufferFromHostBuffer`)
            (
                CopyEndpoint::HostReadPtr { ptr, .. },
                CopyEndpoint::DeviceBuf {
                    buf,
                    offset_bytes: 0,
                },
            ) => {
                let tb = buf
                    .downcast_ref::<TpuBuffer>()
                    .ok_or(HalError::InvalidArgument {
                        op: "TpuDevice::copy_async",
                        reason: "destination is not a TpuBuffer",
                    })?;
                let slice = unsafe { core::slice::from_raw_parts(ptr, bytes) };
                let new_raw = self.upload_u8_buffer(slice)?;
                tb.replace_raw(new_raw);
                Ok(())
            }
            // TPU HBM -> Host (`PJRT_Buffer_ToHostBuffer`)
            (
                CopyEndpoint::DeviceBuf {
                    buf,
                    offset_bytes: 0,
                },
                CopyEndpoint::HostWritePtr { ptr, .. },
            ) => {
                let tb = buf
                    .downcast_ref::<TpuBuffer>()
                    .ok_or(HalError::InvalidArgument {
                        op: "TpuDevice::copy_async",
                        reason: "source is not a TpuBuffer",
                    })?;
                let to_host = self
                    .client
                    .vtable
                    .raw()
                    .pjrt_buffer_to_host_buffer
                    .ok_or(HalError::UnsupportedCapability {
                        device: self.handle,
                        capability: "PJRT_Buffer_ToHostBuffer",
                    })?;
                let mut targs = PjrtBufferToHostBufferArgs {
                    struct_size: core::mem::size_of::<PjrtBufferToHostBufferArgs>(),
                    extension_start: ptr::null_mut(),
                    src: tb.current_raw(),
                    host_layout: ptr::null_mut(),
                    dst: ptr as *mut c_void,
                    dst_size: bytes,
                    event: ptr::null_mut(),
                };
                let err = unsafe { to_host(&mut targs) };
                self.client
                    .vtable
                    .check_err(self.handle, err, "PJRT_Buffer_ToHostBuffer")?;
                if !targs.event.is_null() {
                    ts.set_pending_event(targs.event);
                }
                Ok(())
            }
            _ => Err(HalError::UnsupportedCapability {
                device: self.handle,
                capability: "tpu_pjrt_copy_endpoint_mode",
            }),
        }
    }

    fn synchronize(&self, stream: &dyn ExecutionStream) -> HalResult<()> {
        let ts = stream
            .downcast_ref::<TpuStream>()
            .ok_or(HalError::InvalidArgument {
                op: "TpuDevice::synchronize",
                reason: "stream is not a TpuStream",
            })?;
        let ev = ts.take_pending_event();
        self.client.vtable.await_and_destroy_event(self.handle, ev)
    }

    fn shutdown(&self) -> HalResult<()> {
        self.is_shutdown.store(true, Ordering::Release);
        self.events.write().expect("tpu events poisoned").clear();
        Ok(())
    }
}
