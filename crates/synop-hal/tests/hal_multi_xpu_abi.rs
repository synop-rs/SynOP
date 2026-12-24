//! Multi-XPU L0 HAL verification suite (`059`–`063`):
//! - End-to-end binary C ABI execution of `TpuDevice` (`impl HardwareDevice`) through an
//!   in-process OpenXLA `PJRT_Api` C ABI plugin (`allocate`, H2D, `FMT_TPU_STABLEHLO` compile,
//!   `PJRT_LoadedExecutable_Execute`, `PJRT_Event` sync, D2H, error propagation, zero-leak `Drop`).
//! - Dynamic `HalDeviceRegistry` OOT/NPU/TPU registration + unified `enumerate_all_devices()`.
//! - Non-panicking runtime driver probes for ROCm/HIP/hipRTC, Metal, Vulkan, and TPU PJRT.

use core::ffi::{c_char, c_int, c_void};
use core::ptr;
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;

use synop_hal::{
    AllocHint, CopyEndpoint, DeviceHandle, DeviceId, DeviceKind, EventFlags, ExecutionContext,
    HalDeviceRegistry, HalError, HardwareDevice, HiprtcCompiler, KernelArgs, KernelSpec,
    LaunchGrid, MetalDevice, MtlSize, PjrtApiRaw, PjrtApiVTable, PjrtApiVersion,
    PjrtBufferDeleteArgs, PjrtBufferDestroyArgs, PjrtBufferToHostBufferArgs,
    PjrtClientAddressableDevicesArgs, PjrtClientBufferFromHostBufferArgs, PjrtClientCompileArgs,
    PjrtClientCreateArgs, PjrtClientDestroyArgs, PjrtClientPlatformNameArgs,
    PjrtDeviceDescriptionIdArgs, PjrtDeviceDescriptionKindArgs, PjrtDeviceDescriptionToStringArgs,
    PjrtDeviceGetDescriptionArgs, PjrtErrorDestroyArgs, PjrtErrorGetCodeArgs, PjrtErrorMessageArgs,
    PjrtEventAwaitArgs, PjrtEventDestroyArgs, PjrtEventIsReadyArgs,
    PjrtLoadedExecutableDestroyArgs, PjrtLoadedExecutableExecuteArgs, PjrtPluginInitializeArgs,
    RocmDevice, StreamLeaseKind, StreamPriority, TpuDevice, VulkanDevice, enumerate_all_devices,
};

// ============================================================================
// Real In-Process OpenXLA PJRT C ABI Plugin (implements `PJRT_Api` v0.54)
// ============================================================================

static INIT_CALLED: AtomicBool = AtomicBool::new(false);
static CLIENTS_LIVE: AtomicUsize = AtomicUsize::new(0);
static BUFFERS_LIVE: AtomicUsize = AtomicUsize::new(0);
static EXECS_LIVE: AtomicUsize = AtomicUsize::new(0);
static EVENTS_LIVE: AtomicUsize = AtomicUsize::new(0);
static ERRORS_LIVE: AtomicUsize = AtomicUsize::new(0);

struct FakePjrtError {
    code: c_int,
    msg: String,
}

struct FakePjrtEvent {
    ready: bool,
}

struct FakePjrtBuffer {
    bytes: Vec<u8>,
}

struct FakePjrtExec {
    op_tag: String,
}

struct FakePjrtDevice {
    id: c_int,
}

struct FakePjrtClient {
    devices: Vec<*mut c_void>,
}

unsafe extern "C" fn pjrt_err_destroy(args: *mut PjrtErrorDestroyArgs) {
    let e = unsafe { (*args).error as *mut FakePjrtError };
    if !e.is_null() {
        drop(unsafe { Box::from_raw(e) });
        ERRORS_LIVE.fetch_sub(1, Ordering::SeqCst);
    }
}

unsafe extern "C" fn pjrt_err_message(args: *mut PjrtErrorMessageArgs) {
    let a = unsafe { &mut *args };
    let e = unsafe { &*(a.error as *const FakePjrtError) };
    a.message = e.msg.as_ptr() as *const c_char;
    a.message_size = e.msg.len();
}

unsafe extern "C" fn pjrt_err_code(args: *mut PjrtErrorGetCodeArgs) -> *mut c_void {
    let a = unsafe { &mut *args };
    let e = unsafe { &*(a.error as *const FakePjrtError) };
    a.code = e.code;
    ptr::null_mut()
}

fn make_err(code: c_int, msg: &str) -> *mut c_void {
    ERRORS_LIVE.fetch_add(1, Ordering::SeqCst);
    Box::into_raw(Box::new(FakePjrtError {
        code,
        msg: msg.to_owned(),
    })) as *mut c_void
}

unsafe extern "C" fn pjrt_plugin_init(args: *mut PjrtPluginInitializeArgs) -> *mut c_void {
    assert_eq!(
        unsafe { (*args).struct_size },
        core::mem::size_of::<PjrtPluginInitializeArgs>()
    );
    INIT_CALLED.store(true, Ordering::SeqCst);
    ptr::null_mut()
}

unsafe extern "C" fn pjrt_event_destroy(args: *mut PjrtEventDestroyArgs) -> *mut c_void {
    let ev = unsafe { (*args).event as *mut FakePjrtEvent };
    if !ev.is_null() {
        drop(unsafe { Box::from_raw(ev) });
        EVENTS_LIVE.fetch_sub(1, Ordering::SeqCst);
    }
    ptr::null_mut()
}

unsafe extern "C" fn pjrt_event_is_ready(args: *mut PjrtEventIsReadyArgs) -> *mut c_void {
    let a = unsafe { &mut *args };
    let ev = unsafe { &*(a.event as *const FakePjrtEvent) };
    a.is_ready = ev.ready;
    ptr::null_mut()
}

unsafe extern "C" fn pjrt_event_await(args: *mut PjrtEventAwaitArgs) -> *mut c_void {
    let ev = unsafe { &mut *((*args).event as *mut FakePjrtEvent) };
    ev.ready = true;
    ptr::null_mut()
}

unsafe extern "C" fn pjrt_client_create(args: *mut PjrtClientCreateArgs) -> *mut c_void {
    let a = unsafe { &mut *args };
    assert_eq!(a.struct_size, core::mem::size_of::<PjrtClientCreateArgs>());
    let d0 = Box::into_raw(Box::new(FakePjrtDevice { id: 0 })) as *mut c_void;
    let d1 = Box::into_raw(Box::new(FakePjrtDevice { id: 1 })) as *mut c_void;
    let cli = Box::into_raw(Box::new(FakePjrtClient {
        devices: vec![d0, d1],
    }));
    CLIENTS_LIVE.fetch_add(1, Ordering::SeqCst);
    a.client = cli as *mut c_void;
    ptr::null_mut()
}

unsafe extern "C" fn pjrt_client_destroy(args: *mut PjrtClientDestroyArgs) -> *mut c_void {
    let cli_ptr = unsafe { (*args).client as *mut FakePjrtClient };
    if !cli_ptr.is_null() {
        let cli = unsafe { Box::from_raw(cli_ptr) };
        for d in cli.devices {
            drop(unsafe { Box::from_raw(d as *mut FakePjrtDevice) });
        }
        CLIENTS_LIVE.fetch_sub(1, Ordering::SeqCst);
    }
    ptr::null_mut()
}

unsafe extern "C" fn pjrt_client_platform_name(
    args: *mut PjrtClientPlatformNameArgs,
) -> *mut c_void {
    let a = unsafe { &mut *args };
    const NAME: &[u8] = b"tpu";
    a.platform_name = NAME.as_ptr() as *const c_char;
    a.platform_name_size = NAME.len();
    ptr::null_mut()
}

unsafe extern "C" fn pjrt_client_addressable_devices(
    args: *mut PjrtClientAddressableDevicesArgs,
) -> *mut c_void {
    let a = unsafe { &mut *args };
    let cli = unsafe { &*(a.client as *const FakePjrtClient) };
    a.addressable_devices = cli.devices.as_ptr();
    a.num_addressable_devices = cli.devices.len();
    ptr::null_mut()
}

unsafe extern "C" fn pjrt_device_get_desc(args: *mut PjrtDeviceGetDescriptionArgs) -> *mut c_void {
    let a = unsafe { &mut *args };
    a.device_description = a.device;
    ptr::null_mut()
}

unsafe extern "C" fn pjrt_desc_id(args: *mut PjrtDeviceDescriptionIdArgs) -> *mut c_void {
    let a = unsafe { &mut *args };
    let d = unsafe { &*(a.device_description as *const FakePjrtDevice) };
    a.id = d.id;
    ptr::null_mut()
}

unsafe extern "C" fn pjrt_desc_kind(args: *mut PjrtDeviceDescriptionKindArgs) -> *mut c_void {
    let a = unsafe { &mut *args };
    const KIND: &[u8] = b"TPU v5e";
    a.device_kind = KIND.as_ptr() as *const c_char;
    a.device_kind_size = KIND.len();
    ptr::null_mut()
}

unsafe extern "C" fn pjrt_desc_to_string(
    args: *mut PjrtDeviceDescriptionToStringArgs,
) -> *mut c_void {
    let a = unsafe { &mut *args };
    const DESC: &[u8] = b"Google Cloud TPU v5e (PJRT C ABI)";
    a.to_string = DESC.as_ptr() as *const c_char;
    a.to_string_size = DESC.len();
    ptr::null_mut()
}

unsafe extern "C" fn pjrt_buf_from_host(
    args: *mut PjrtClientBufferFromHostBufferArgs,
) -> *mut c_void {
    let a = unsafe { &mut *args };
    assert_eq!(
        a.struct_size,
        core::mem::size_of::<PjrtClientBufferFromHostBufferArgs>()
    );
    let len = if a.num_dims == 1 {
        unsafe { *a.dims as usize }
    } else {
        0
    };
    let slice = if len > 0 {
        unsafe { core::slice::from_raw_parts(a.data as *const u8, len) }
    } else {
        &[]
    };
    BUFFERS_LIVE.fetch_add(1, Ordering::SeqCst);
    EVENTS_LIVE.fetch_add(1, Ordering::SeqCst);
    a.buffer = Box::into_raw(Box::new(FakePjrtBuffer {
        bytes: slice.to_vec(),
    })) as *mut c_void;
    a.done_with_host_buffer = Box::into_raw(Box::new(FakePjrtEvent { ready: true })) as *mut c_void;
    ptr::null_mut()
}

unsafe extern "C" fn pjrt_buf_delete(_args: *mut PjrtBufferDeleteArgs) -> *mut c_void {
    ptr::null_mut()
}

unsafe extern "C" fn pjrt_buf_destroy(args: *mut PjrtBufferDestroyArgs) -> *mut c_void {
    let b = unsafe { (*args).buffer as *mut FakePjrtBuffer };
    if !b.is_null() {
        drop(unsafe { Box::from_raw(b) });
        BUFFERS_LIVE.fetch_sub(1, Ordering::SeqCst);
    }
    ptr::null_mut()
}

unsafe extern "C" fn pjrt_buf_to_host(args: *mut PjrtBufferToHostBufferArgs) -> *mut c_void {
    let a = unsafe { &mut *args };
    let b = unsafe { &*(a.src as *const FakePjrtBuffer) };
    if a.dst_size > b.bytes.len() {
        return make_err(3, "dst_size exceeds buffer size");
    }
    unsafe { ptr::copy_nonoverlapping(b.bytes.as_ptr(), a.dst as *mut u8, a.dst_size) };
    EVENTS_LIVE.fetch_add(1, Ordering::SeqCst);
    a.event = Box::into_raw(Box::new(FakePjrtEvent { ready: false })) as *mut c_void;
    ptr::null_mut()
}

unsafe extern "C" fn pjrt_compile(args: *mut PjrtClientCompileArgs) -> *mut c_void {
    let a = unsafe { &mut *args };
    let prog = unsafe { &*a.program };
    let fmt = unsafe { core::slice::from_raw_parts(prog.format as *const u8, prog.format_size) };
    if fmt != b"mlir" && fmt != b"hlo" {
        return make_err(3, "unsupported program format");
    }
    let code = unsafe { core::slice::from_raw_parts(prog.code as *const u8, prog.code_size) };
    let code_str = String::from_utf8_lossy(code).into_owned();
    if code_str.contains("INVALID_HLO") {
        return make_err(3, "StableHLO verification failed: INVALID_HLO");
    }
    EXECS_LIVE.fetch_add(1, Ordering::SeqCst);
    a.executable = Box::into_raw(Box::new(FakePjrtExec { op_tag: code_str })) as *mut c_void;
    ptr::null_mut()
}

unsafe extern "C" fn pjrt_exec_destroy(args: *mut PjrtLoadedExecutableDestroyArgs) -> *mut c_void {
    let e = unsafe { (*args).executable as *mut FakePjrtExec };
    if !e.is_null() {
        drop(unsafe { Box::from_raw(e) });
        EXECS_LIVE.fetch_sub(1, Ordering::SeqCst);
    }
    ptr::null_mut()
}

unsafe extern "C" fn pjrt_exec_execute(args: *mut PjrtLoadedExecutableExecuteArgs) -> *mut c_void {
    let a = unsafe { &mut *args };
    let exec = unsafe { &*(a.executable as *const FakePjrtExec) };
    assert_eq!(a.num_devices, 1);
    assert_eq!(a.num_args, 2);
    let in_ptrs = unsafe { core::slice::from_raw_parts(*a.argument_lists, a.num_args) };
    let b0 = unsafe { &*(in_ptrs[0] as *const FakePjrtBuffer) };
    let b1 = unsafe { &*(in_ptrs[1] as *const FakePjrtBuffer) };
    assert_eq!(b0.bytes.len(), b1.bytes.len());
    assert!(exec.op_tag.contains("stablehlo.add"));

    let mut out_bytes = vec![0u8; b0.bytes.len()];
    for i in (0..b0.bytes.len()).step_by(4) {
        let v0 = f32::from_le_bytes(b0.bytes[i..i + 4].try_into().unwrap());
        let v1 = f32::from_le_bytes(b1.bytes[i..i + 4].try_into().unwrap());
        out_bytes[i..i + 4].copy_from_slice(&(v0 + v1).to_le_bytes());
    }
    BUFFERS_LIVE.fetch_add(1, Ordering::SeqCst);
    let out_buf = Box::into_raw(Box::new(FakePjrtBuffer { bytes: out_bytes })) as *mut c_void;
    unsafe {
        *(*a.output_lists) = out_buf;
        if !a.device_complete_events.is_null() {
            EVENTS_LIVE.fetch_add(1, Ordering::SeqCst);
            *a.device_complete_events =
                Box::into_raw(Box::new(FakePjrtEvent { ready: false })) as *mut c_void;
        }
    }
    ptr::null_mut()
}

fn make_test_pjrt_api() -> PjrtApiRaw {
    PjrtApiRaw {
        struct_size: core::mem::size_of::<PjrtApiRaw>(),
        extension_start: ptr::null_mut(),
        pjrt_api_version: PjrtApiVersion {
            struct_size: core::mem::size_of::<PjrtApiVersion>(),
            extension_start: ptr::null_mut(),
            major_version: 0,
            minor_version: 54,
        },
        pjrt_error_destroy: Some(pjrt_err_destroy),
        pjrt_error_message: Some(pjrt_err_message),
        pjrt_error_get_code: Some(pjrt_err_code),
        pjrt_plugin_initialize: Some(pjrt_plugin_init),
        pjrt_plugin_attributes: ptr::null(),
        pjrt_event_destroy: Some(pjrt_event_destroy),
        pjrt_event_is_ready: Some(pjrt_event_is_ready),
        pjrt_event_error: None,
        pjrt_event_await: Some(pjrt_event_await),
        pjrt_event_on_ready: ptr::null(),
        pjrt_client_create: Some(pjrt_client_create),
        pjrt_client_destroy: Some(pjrt_client_destroy),
        pjrt_client_platform_name: Some(pjrt_client_platform_name),
        pjrt_client_process_index: ptr::null(),
        pjrt_client_platform_version: ptr::null(),
        pjrt_client_devices: ptr::null(),
        pjrt_client_addressable_devices: Some(pjrt_client_addressable_devices),
        pjrt_client_lookup_device: ptr::null(),
        pjrt_client_lookup_addressable_device: ptr::null(),
        pjrt_client_addressable_memories: ptr::null(),
        pjrt_client_compile: Some(pjrt_compile),
        pjrt_client_default_device_assignment: ptr::null(),
        pjrt_client_buffer_from_host_buffer: Some(pjrt_buf_from_host),
        pjrt_device_description_id: Some(pjrt_desc_id),
        pjrt_device_description_process_index: ptr::null(),
        pjrt_device_description_attributes: ptr::null(),
        pjrt_device_description_kind: Some(pjrt_desc_kind),
        pjrt_device_description_debug_string: ptr::null(),
        pjrt_device_description_to_string: Some(pjrt_desc_to_string),
        pjrt_device_get_description: Some(pjrt_device_get_desc),
        pjrt_device_is_addressable: ptr::null(),
        pjrt_device_local_hardware_id: ptr::null(),
        pjrt_device_addressable_memories: ptr::null(),
        pjrt_device_default_memory: ptr::null(),
        pjrt_device_memory_stats: ptr::null(),
        pjrt_memory_id: ptr::null(),
        pjrt_memory_kind: ptr::null(),
        pjrt_memory_debug_string: ptr::null(),
        pjrt_memory_to_string: ptr::null(),
        pjrt_memory_addressable_by_devices: ptr::null(),
        pjrt_executable_destroy: ptr::null(),
        pjrt_executable_name: ptr::null(),
        pjrt_executable_num_replicas: ptr::null(),
        pjrt_executable_num_partitions: ptr::null(),
        pjrt_executable_num_outputs: ptr::null(),
        pjrt_executable_size_of_generated_code_in_bytes: ptr::null(),
        pjrt_executable_get_cost_analysis: ptr::null(),
        pjrt_executable_output_memory_kinds: ptr::null(),
        pjrt_executable_optimized_program: ptr::null(),
        pjrt_executable_serialize: ptr::null(),
        pjrt_loaded_executable_destroy: Some(pjrt_exec_destroy),
        pjrt_loaded_executable_get_executable: ptr::null(),
        pjrt_loaded_executable_addressable_devices: ptr::null(),
        pjrt_loaded_executable_delete: ptr::null(),
        pjrt_loaded_executable_is_deleted: ptr::null(),
        pjrt_loaded_executable_execute: Some(pjrt_exec_execute),
        pjrt_executable_deserialize_and_load: ptr::null(),
        pjrt_loaded_executable_fingerprint: ptr::null(),
        pjrt_buffer_destroy: Some(pjrt_buf_destroy),
        pjrt_buffer_element_type: ptr::null(),
        pjrt_buffer_dimensions: ptr::null(),
        pjrt_buffer_unpadded_dimensions: ptr::null(),
        pjrt_buffer_dynamic_dimension_indices: ptr::null(),
        pjrt_buffer_get_memory_layout: ptr::null(),
        pjrt_buffer_on_device_size_in_bytes: None,
        pjrt_buffer_device: ptr::null(),
        pjrt_buffer_memory: ptr::null(),
        pjrt_buffer_delete: Some(pjrt_buf_delete),
        pjrt_buffer_is_deleted: ptr::null(),
        pjrt_buffer_copy_to_device: ptr::null(),
        pjrt_buffer_to_host_buffer: Some(pjrt_buf_to_host),
    }
}

#[test]
fn test_tpu_pjrt_c_abi_end_to_end_and_oot_registry() {
    let raw_api = Box::leak(Box::new(make_test_pjrt_api()));
    {
        let vt = unsafe { PjrtApiVTable::from_raw(raw_api as *const PjrtApiRaw, None) }
            .expect("PjrtApiVTable::from_raw failed");
        assert!(INIT_CALLED.load(Ordering::SeqCst));

        let tpu_devs = TpuDevice::enumerate_from_vtable(vt, DeviceKind::TPU)
            .expect("TpuDevice enumeration failed");
        assert_eq!(tpu_devs.len(), 2);
        assert_eq!(tpu_devs[0].handle(), DeviceHandle::new(DeviceKind::TPU, DeviceId(0)));
        assert_eq!(tpu_devs[1].handle(), DeviceHandle::new(DeviceKind::TPU, DeviceId(1)));
        assert_eq!(tpu_devs[0].capabilities().arch_name.as_ref(), "TPU v5e");
        assert!(tpu_devs[0].capabilities().summary.supports_bf16);

        // Register TPU #0 dynamically in OOT/PJRT registry & confirm unified `enumerate_all_devices()` sees it!
        HalDeviceRegistry::register_device(Arc::clone(&tpu_devs[0]) as Arc<dyn HardwareDevice>);
        let unified = enumerate_all_devices().expect("enumerate_all_devices failed");
        assert!(unified.iter().any(|d| d.handle().kind == DeviceKind::CPU));
        assert!(unified.iter().any(|d| d.handle().kind == DeviceKind::TPU));
        HalDeviceRegistry::clear_registered();

        let dev = &tpu_devs[0];
        let stream = dev
            .create_stream(StreamPriority::Normal, StreamLeaseKind::Dedicated, None)
            .unwrap();

        // Allocate 3 HBM buffers (a, b, out) of 16 f32s = 64 bytes each.
        let n = 16usize;
        let bytes = n * 4;
        let ba = dev.allocate(bytes, 128, AllocHint::device_local()).unwrap();
        let bb = dev.allocate(bytes, 128, AllocHint::device_local()).unwrap();
        let bout = dev.allocate(bytes, 128, AllocHint::device_local()).unwrap();

        let ha: Vec<f32> = (0..n).map(|i| (i as f32) * 1.5 + 0.25).collect();
        let hb: Vec<f32> = (0..n).map(|i| (i as f32) * -0.5 + 10.0).collect();
        let ha_bytes = unsafe { std::slice::from_raw_parts(ha.as_ptr() as *const u8, bytes) };
        let hb_bytes = unsafe { std::slice::from_raw_parts(hb.as_ptr() as *const u8, bytes) };

        dev.copy_async(
            stream.as_ref(),
            CopyEndpoint::host_slice(ha_bytes, false),
            CopyEndpoint::device_buf(ba.as_ref(), 0),
            bytes,
        )
        .unwrap();
        dev.copy_async(
            stream.as_ref(),
            CopyEndpoint::host_slice(hb_bytes, false),
            CopyEndpoint::device_buf(bb.as_ref(), 0),
            bytes,
        )
        .unwrap();

        // Compile StableHLO MLIR module via PJRT_Client_Compile!
        let mlir = b"module @vec_add { func.func @main(%a: tensor<16xf32>, %b: tensor<16xf32>) -> tensor<16xf32> { %0 = stablehlo.add %a, %b : tensor<16xf32> return %0 : tensor<16xf32> } }";
        let spec = KernelSpec::new(
            "tpu_vec_add",
            "main",
            DeviceKind::TPU,
            KernelSpec::FMT_TPU_STABLEHLO,
            mlir,
        );
        let compiled = dev.compile_kernel(&spec).expect("StableHLO compile failed");
        assert_eq!(compiled.name(), "tpu_vec_add");

        // Error path verification: invalid StableHLO must propagate PJRT_Error message & destroy error!
        let bad_spec = KernelSpec::new(
            "bad_hlo",
            "main",
            DeviceKind::TPU,
            KernelSpec::FMT_TPU_STABLEHLO,
            b"INVALID_HLO",
        );
        let err = dev.compile_kernel(&bad_spec).err().expect("expected PJRT error");
        match err {
            HalError::DriverBackendError {
                backend,
                raw_code,
                message,
                ..
            } => {
                assert_eq!(backend, "pjrt_tpu");
                assert_eq!(raw_code, 3);
                assert!(message.contains("INVALID_HLO"), "got: {message}");
            }
            other => panic!("unexpected error variant: {other:?}"),
        }
        assert_eq!(ERRORS_LIVE.load(Ordering::SeqCst), 0, "PJRT_Error leaked");

        // Execute on TPU stream: buffers = [ba, bb, bout], default 2 inputs -> 1 output.
        let bufs: [&dyn synop_hal::DeviceBuffer; 3] = [ba.as_ref(), bb.as_ref(), bout.as_ref()];
        let args = KernelArgs::new(LaunchGrid::new_1d(1, 1), &bufs, &[]);
        dev.launch(stream.as_ref(), compiled.as_ref(), &args, &ExecutionContext::default())
            .expect("PJRT_LoadedExecutable_Execute failed");

        // Record & await real PJRT_Event!
        let ev = dev
            .record_event(stream.as_ref(), EventFlags::DEFAULT)
            .unwrap();
        assert!(!dev.query_event(&ev).unwrap());
        dev.wait_event(stream.as_ref(), &ev).unwrap();
        assert!(dev.query_event(&ev).unwrap());

        // Copy result back D2H + synchronize stream!
        let mut hout = vec![0.0f32; n];
        let hout_bytes =
            unsafe { std::slice::from_raw_parts_mut(hout.as_mut_ptr() as *mut u8, bytes) };
        dev.copy_async(
            stream.as_ref(),
            CopyEndpoint::device_buf(bout.as_ref(), 0),
            CopyEndpoint::host_slice_mut(hout_bytes, false),
            bytes,
        )
        .unwrap();
        dev.synchronize(stream.as_ref()).unwrap();

        for i in 0..n {
            assert_eq!(
                hout[i].to_bits(),
                (ha[i] + hb[i]).to_bits(),
                "TPU PJRT vec_add mismatch at {i}"
            );
        }
        println!(
            "[TPU OpenXLA PJRT C ABI] v0.54 end-to-end StableHLO compile+execute+H2D/D2H+event PASS (16/16 bit-exact)"
        );
    }

    // Verify 100% RAII cleanup across every PJRT handle type (zero leaks!).
    assert_eq!(BUFFERS_LIVE.load(Ordering::SeqCst), 0, "PJRT_Buffer leaked");
    assert_eq!(EXECS_LIVE.load(Ordering::SeqCst), 0, "PJRT_LoadedExecutable leaked");
    assert_eq!(EVENTS_LIVE.load(Ordering::SeqCst), 0, "PJRT_Event leaked");
    assert_eq!(CLIENTS_LIVE.load(Ordering::SeqCst), 0, "PJRT_Client leaked");
    assert_eq!(ERRORS_LIVE.load(Ordering::SeqCst), 0, "PJRT_Error leaked");
}

#[test]
fn test_all_multi_xpu_abi_constants_and_non_panicking_probes() {
    assert_eq!(core::mem::size_of::<MtlSize>(), 24);
    assert_eq!(KernelSpec::FMT_CUDA_NVRTC_SRC, 11);
    assert_eq!(KernelSpec::FMT_ROCM_HIPRTC_SRC, 12);

    // Non-panicking probes across heterogeneous hosts.
    let _ = RocmDevice::enumerate_all().unwrap();
    let _ = HiprtcCompiler::probe_and_load();
    let metal_devs = MetalDevice::enumerate_all().unwrap();
    #[cfg(not(target_os = "macos"))]
    assert!(metal_devs.is_empty());
    #[cfg(target_os = "macos")]
    let _ = metal_devs;
    let _ = VulkanDevice::enumerate_all().unwrap();
    let _ = TpuDevice::enumerate_all().unwrap();
}


#[test]
fn test_dlopen_external_c11_pjrt_so_when_provided() {
    let Ok(so_path) = std::env::var("SYNOP_TEST_PJRT_SO") else {
        return;
    };
    let devs = TpuDevice::enumerate_from_plugin_path(&so_path, DeviceKind::TPU)
        .expect("dlopen C11 PJRT .so failed");
    assert_eq!(devs.len(), 1);
    let dev = &devs[0];
    assert_eq!(dev.handle(), DeviceHandle::new(DeviceKind::TPU, DeviceId(7)));
    assert_eq!(dev.capabilities().arch_name.as_ref(), "TPU_C11_GCC");
    assert_eq!(
        dev.capabilities().device_name.as_ref(),
        "GCC C11 Official pjrt_c_api.h Plugin"
    );

    let stream = dev
        .create_stream(StreamPriority::Normal, StreamLeaseKind::Dedicated, None)
        .unwrap();
    let payload: Vec<u8> = (0u8..32).collect();
    let bin = dev.allocate(32, 128, AllocHint::device_local()).unwrap();
    let bout = dev.allocate(32, 128, AllocHint::device_local()).unwrap();
    dev.copy_async(
        stream.as_ref(),
        CopyEndpoint::host_slice(&payload, false),
        CopyEndpoint::device_buf(bin.as_ref(), 0),
        32,
    )
    .unwrap();

    let spec = KernelSpec::new(
        "c11_xor5a",
        "main",
        DeviceKind::TPU,
        KernelSpec::FMT_TPU_STABLEHLO,
        b"module @xor5a {}",
    );
    let exec = dev.compile_kernel(&spec).unwrap();
    let bufs: [&dyn synop_hal::DeviceBuffer; 2] = [bin.as_ref(), bout.as_ref()];
    let args = KernelArgs::new(LaunchGrid::new_1d(1, 1), &bufs, &[]);
    dev.launch(stream.as_ref(), exec.as_ref(), &args, &ExecutionContext::default())
        .unwrap();

    let mut out = vec![0u8; 32];
    dev.copy_async(
        stream.as_ref(),
        CopyEndpoint::device_buf(bout.as_ref(), 0),
        CopyEndpoint::host_slice_mut(&mut out, false),
        32,
    )
    .unwrap();
    dev.synchronize(stream.as_ref()).unwrap();

    for i in 0..32 {
        assert_eq!(out[i], payload[i] ^ 0x5A, "C11 PJRT .so mismatch at byte {i}");
    }
    println!(
        "[TPU dlopen GCC C11 pjrt_c_api.h .so] PASS: device='{}' (id=7, arch=TPU_C11_GCC, 32/32 bytes exact)",
        dev.capabilities().device_name
    );
}
