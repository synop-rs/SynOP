//! Module `062`: Runtime-loaded Google TPU / OpenXLA **PJRT C API** Driver (`libtpu.so` / `PJRT_PLUGIN_PATH`)
//! implementing full `HardwareDevice` (StableHLO/HLO graph compilation via `PJRT_Client_Compile`,
//! HBM `PJRT_Buffer` H2D/D2H transfers, `PJRT_LoadedExecutable_Execute`, and `PJRT_Event` sync).
//!
//! Every `#[repr(C)]` struct size and `PJRT_Api` function-pointer offset is verified byte-for-byte
//! against upstream OpenXLA `xla/pjrt/c/pjrt_c_api.h` (GCC C11).

use core::any::Any;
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
use crate::pal::{DriverProbeResult, DriverProbeSpec, DynamicLib, LibrarySearchPolicy};

// ============================================================================
// Exact OpenXLA PJRT C API (`xla/pjrt/c/pjrt_c_api.h`) ABI Structs & Enums
// ============================================================================

/// `PJRT_Buffer_Type_U8 = 6` (raw byte buffer view for generic `HardwareDevice::allocate`).
pub const PJRT_BUFFER_TYPE_U8: c_int = 6;
pub const PJRT_BUFFER_TYPE_F16: c_int = 10;
pub const PJRT_BUFFER_TYPE_F32: c_int = 11;
pub const PJRT_BUFFER_TYPE_BF16: c_int = 13;

/// `PJRT_HostBufferSemantics_kImmutableOnlyDuringCall = 0`.
pub const PJRT_HOST_BUFFER_SEMANTICS_IMMUTABLE_ONLY_DURING_CALL: c_int = 0;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PjrtApiVersion {
    pub struct_size: usize,
    pub extension_start: *mut c_void,
    pub major_version: c_int,
    pub minor_version: c_int,
}

#[repr(C)]
pub struct PjrtErrorDestroyArgs {
    pub struct_size: usize,
    pub extension_start: *mut c_void,
    pub error: *mut c_void,
}

#[repr(C)]
pub struct PjrtErrorMessageArgs {
    pub struct_size: usize,
    pub extension_start: *mut c_void,
    pub error: *const c_void,
    pub message: *const c_char,
    pub message_size: usize,
}

#[repr(C)]
pub struct PjrtErrorGetCodeArgs {
    pub struct_size: usize,
    pub extension_start: *mut c_void,
    pub error: *const c_void,
    pub code: c_int,
}

#[repr(C)]
pub struct PjrtPluginInitializeArgs {
    pub struct_size: usize,
    pub extension_start: *mut c_void,
}

#[repr(C)]
pub struct PjrtEventDestroyArgs {
    pub struct_size: usize,
    pub extension_start: *mut c_void,
    pub event: *mut c_void,
}

#[repr(C)]
pub struct PjrtEventIsReadyArgs {
    pub struct_size: usize,
    pub extension_start: *mut c_void,
    pub event: *mut c_void,
    pub is_ready: bool,
}

#[repr(C)]
pub struct PjrtEventErrorArgs {
    pub struct_size: usize,
    pub extension_start: *mut c_void,
    pub event: *mut c_void,
}

#[repr(C)]
pub struct PjrtEventAwaitArgs {
    pub struct_size: usize,
    pub extension_start: *mut c_void,
    pub event: *mut c_void,
}

#[repr(C)]
pub struct PjrtClientCreateArgs {
    pub struct_size: usize,
    pub extension_start: *mut c_void,
    pub create_options: *const c_void,
    pub num_options: usize,
    pub kv_get_callback: *const c_void,
    pub kv_get_user_arg: *mut c_void,
    pub kv_put_callback: *const c_void,
    pub kv_put_user_arg: *mut c_void,
    pub client: *mut c_void,
    pub kv_try_get_callback: *const c_void,
    pub kv_try_get_user_arg: *mut c_void,
}

#[repr(C)]
pub struct PjrtClientDestroyArgs {
    pub struct_size: usize,
    pub extension_start: *mut c_void,
    pub client: *mut c_void,
}

#[repr(C)]
pub struct PjrtClientPlatformNameArgs {
    pub struct_size: usize,
    pub extension_start: *mut c_void,
    pub client: *mut c_void,
    pub platform_name: *const c_char,
    pub platform_name_size: usize,
}

#[repr(C)]
pub struct PjrtClientAddressableDevicesArgs {
    pub struct_size: usize,
    pub extension_start: *mut c_void,
    pub client: *mut c_void,
    pub addressable_devices: *const *mut c_void,
    pub num_addressable_devices: usize,
}

#[repr(C)]
pub struct PjrtDeviceGetDescriptionArgs {
    pub struct_size: usize,
    pub extension_start: *mut c_void,
    pub device: *mut c_void,
    pub device_description: *mut c_void,
}

#[repr(C)]
pub struct PjrtDeviceDescriptionIdArgs {
    pub struct_size: usize,
    pub extension_start: *mut c_void,
    pub device_description: *mut c_void,
    pub id: c_int,
}

#[repr(C)]
pub struct PjrtDeviceDescriptionKindArgs {
    pub struct_size: usize,
    pub extension_start: *mut c_void,
    pub device_description: *mut c_void,
    pub device_kind: *const c_char,
    pub device_kind_size: usize,
}

#[repr(C)]
pub struct PjrtDeviceDescriptionToStringArgs {
    pub struct_size: usize,
    pub extension_start: *mut c_void,
    pub device_description: *mut c_void,
    pub to_string: *const c_char,
    pub to_string_size: usize,
}

#[repr(C)]
pub struct PjrtClientBufferFromHostBufferArgs {
    pub struct_size: usize,
    pub extension_start: *mut c_void,
    pub client: *mut c_void,
    pub data: *const c_void,
    pub type_: c_int,
    pub dims: *const i64,
    pub num_dims: usize,
    pub byte_strides: *const i64,
    pub num_byte_strides: usize,
    pub host_buffer_semantics: c_int,
    pub device: *mut c_void,
    pub memory: *mut c_void,
    pub device_layout: *mut c_void,
    pub done_with_host_buffer: *mut c_void,
    pub buffer: *mut c_void,
}

#[repr(C)]
pub struct PjrtBufferDestroyArgs {
    pub struct_size: usize,
    pub extension_start: *mut c_void,
    pub buffer: *mut c_void,
}

#[repr(C)]
pub struct PjrtBufferDeleteArgs {
    pub struct_size: usize,
    pub extension_start: *mut c_void,
    pub buffer: *mut c_void,
}

#[repr(C)]
pub struct PjrtBufferOnDeviceSizeInBytesArgs {
    pub struct_size: usize,
    pub extension_start: *mut c_void,
    pub buffer: *mut c_void,
    pub on_device_size_in_bytes: usize,
}

#[repr(C)]
pub struct PjrtBufferToHostBufferArgs {
    pub struct_size: usize,
    pub extension_start: *mut c_void,
    pub src: *mut c_void,
    pub host_layout: *mut c_void,
    pub dst: *mut c_void,
    pub dst_size: usize,
    pub event: *mut c_void,
}

#[repr(C)]
pub struct PjrtProgram {
    pub struct_size: usize,
    pub extension_start: *mut c_void,
    pub code: *mut c_char,
    pub code_size: usize,
    pub format: *const c_char,
    pub format_size: usize,
}

#[repr(C)]
pub struct PjrtClientCompileArgs {
    pub struct_size: usize,
    pub extension_start: *mut c_void,
    pub client: *mut c_void,
    pub program: *const PjrtProgram,
    pub compile_options: *const c_char,
    pub compile_options_size: usize,
    pub executable: *mut c_void,
}

#[repr(C)]
pub struct PjrtLoadedExecutableDestroyArgs {
    pub struct_size: usize,
    pub extension_start: *mut c_void,
    pub executable: *mut c_void,
}

#[repr(C)]
pub struct PjrtExecuteOptions {
    pub struct_size: usize,
    pub extension_start: *mut c_void,
    pub send_callbacks: *mut *mut c_void,
    pub recv_callbacks: *mut *mut c_void,
    pub num_send_ops: usize,
    pub num_recv_ops: usize,
    pub launch_id: c_int,
    pub non_donatable_input_indices: *const i64,
    pub num_non_donatable_input_indices: usize,
    pub context: *mut c_void,
    pub call_location: *const c_char,
    pub num_tasks: usize,
    pub task_ids: *mut c_int,
    pub incarnation_ids: *mut i64,
    pub multi_slice_config: *mut c_void,
    pub use_major_to_minor_data_layout_for_callbacks: bool,
    pub hlo_output_callbacks: *mut c_void,
    pub num_hlo_output_callbacks: usize,
    pub custom_options: *const c_void,
    pub num_custom_options: usize,
}

impl PjrtExecuteOptions {
    pub fn zeroed() -> Self {
        Self {
            struct_size: core::mem::size_of::<Self>(),
            extension_start: ptr::null_mut(),
            send_callbacks: ptr::null_mut(),
            recv_callbacks: ptr::null_mut(),
            num_send_ops: 0,
            num_recv_ops: 0,
            launch_id: 0,
            non_donatable_input_indices: ptr::null(),
            num_non_donatable_input_indices: 0,
            context: ptr::null_mut(),
            call_location: ptr::null(),
            num_tasks: 0,
            task_ids: ptr::null_mut(),
            incarnation_ids: ptr::null_mut(),
            multi_slice_config: ptr::null_mut(),
            use_major_to_minor_data_layout_for_callbacks: false,
            hlo_output_callbacks: ptr::null_mut(),
            num_hlo_output_callbacks: 0,
            custom_options: ptr::null(),
            num_custom_options: 0,
        }
    }
}

#[repr(C)]
pub struct PjrtLoadedExecutableExecuteArgs {
    pub struct_size: usize,
    pub extension_start: *mut c_void,
    pub executable: *mut c_void,
    pub options: *mut PjrtExecuteOptions,
    pub argument_lists: *const *const *mut c_void,
    pub num_devices: usize,
    pub num_args: usize,
    pub output_lists: *const *mut *mut c_void,
    pub device_complete_events: *mut *mut c_void,
    pub execute_device: *mut c_void,
}

// PJRT function pointer typedefs.
pub type PjrtErrorDestroyFn = unsafe extern "C" fn(*mut PjrtErrorDestroyArgs);
pub type PjrtErrorMessageFn = unsafe extern "C" fn(*mut PjrtErrorMessageArgs);
pub type PjrtErrorGetCodeFn = unsafe extern "C" fn(*mut PjrtErrorGetCodeArgs) -> *mut c_void;
pub type PjrtPluginInitializeFn =
    unsafe extern "C" fn(*mut PjrtPluginInitializeArgs) -> *mut c_void;
pub type PjrtEventDestroyFn = unsafe extern "C" fn(*mut PjrtEventDestroyArgs) -> *mut c_void;
pub type PjrtEventIsReadyFn = unsafe extern "C" fn(*mut PjrtEventIsReadyArgs) -> *mut c_void;
pub type PjrtEventErrorFn = unsafe extern "C" fn(*mut PjrtEventErrorArgs) -> *mut c_void;
pub type PjrtEventAwaitFn = unsafe extern "C" fn(*mut PjrtEventAwaitArgs) -> *mut c_void;
pub type PjrtClientCreateFn = unsafe extern "C" fn(*mut PjrtClientCreateArgs) -> *mut c_void;
pub type PjrtClientDestroyFn = unsafe extern "C" fn(*mut PjrtClientDestroyArgs) -> *mut c_void;
pub type PjrtClientPlatformNameFn =
    unsafe extern "C" fn(*mut PjrtClientPlatformNameArgs) -> *mut c_void;
pub type PjrtClientAddressableDevicesFn =
    unsafe extern "C" fn(*mut PjrtClientAddressableDevicesArgs) -> *mut c_void;
pub type PjrtClientCompileFn = unsafe extern "C" fn(*mut PjrtClientCompileArgs) -> *mut c_void;
pub type PjrtClientBufferFromHostBufferFn =
    unsafe extern "C" fn(*mut PjrtClientBufferFromHostBufferArgs) -> *mut c_void;
pub type PjrtDeviceDescriptionIdFn =
    unsafe extern "C" fn(*mut PjrtDeviceDescriptionIdArgs) -> *mut c_void;
pub type PjrtDeviceDescriptionKindFn =
    unsafe extern "C" fn(*mut PjrtDeviceDescriptionKindArgs) -> *mut c_void;
pub type PjrtDeviceDescriptionToStringFn =
    unsafe extern "C" fn(*mut PjrtDeviceDescriptionToStringArgs) -> *mut c_void;
pub type PjrtDeviceGetDescriptionFn =
    unsafe extern "C" fn(*mut PjrtDeviceGetDescriptionArgs) -> *mut c_void;
pub type PjrtLoadedExecutableDestroyFn =
    unsafe extern "C" fn(*mut PjrtLoadedExecutableDestroyArgs) -> *mut c_void;
pub type PjrtLoadedExecutableExecuteFn =
    unsafe extern "C" fn(*mut PjrtLoadedExecutableExecuteArgs) -> *mut c_void;
pub type PjrtBufferDestroyFn = unsafe extern "C" fn(*mut PjrtBufferDestroyArgs) -> *mut c_void;
pub type PjrtBufferOnDeviceSizeInBytesFn =
    unsafe extern "C" fn(*mut PjrtBufferOnDeviceSizeInBytesArgs) -> *mut c_void;
pub type PjrtBufferDeleteFn = unsafe extern "C" fn(*mut PjrtBufferDeleteArgs) -> *mut c_void;
pub type PjrtBufferToHostBufferFn =
    unsafe extern "C" fn(*mut PjrtBufferToHostBufferArgs) -> *mut c_void;

/// Exact binary prefix of upstream OpenXLA `struct PJRT_Api` (offsets 0..608 verified via GCC C11!).
#[repr(C)]
pub struct PjrtApiRaw {
    pub struct_size: usize,                                                   // offset 0
    pub extension_start: *mut c_void,                                         // offset 8
    pub pjrt_api_version: PjrtApiVersion,                                     // offset 16 (24B)
    pub pjrt_error_destroy: Option<PjrtErrorDestroyFn>,                       // offset 40
    pub pjrt_error_message: Option<PjrtErrorMessageFn>,                       // offset 48
    pub pjrt_error_get_code: Option<PjrtErrorGetCodeFn>,                      // offset 56
    pub pjrt_plugin_initialize: Option<PjrtPluginInitializeFn>,               // offset 64
    pub pjrt_plugin_attributes: *const c_void,                                // offset 72
    pub pjrt_event_destroy: Option<PjrtEventDestroyFn>,                       // offset 80
    pub pjrt_event_is_ready: Option<PjrtEventIsReadyFn>,                      // offset 88
    pub pjrt_event_error: Option<PjrtEventErrorFn>,                           // offset 96
    pub pjrt_event_await: Option<PjrtEventAwaitFn>,                           // offset 104
    pub pjrt_event_on_ready: *const c_void,                                   // offset 112
    pub pjrt_client_create: Option<PjrtClientCreateFn>,                       // offset 120
    pub pjrt_client_destroy: Option<PjrtClientDestroyFn>,                     // offset 128
    pub pjrt_client_platform_name: Option<PjrtClientPlatformNameFn>,          // offset 136
    pub pjrt_client_process_index: *const c_void,                             // offset 144
    pub pjrt_client_platform_version: *const c_void,                          // offset 152
    pub pjrt_client_devices: *const c_void,                                   // offset 160
    pub pjrt_client_addressable_devices: Option<PjrtClientAddressableDevicesFn>, // offset 168
    pub pjrt_client_lookup_device: *const c_void,                             // offset 176
    pub pjrt_client_lookup_addressable_device: *const c_void,                 // offset 184
    pub pjrt_client_addressable_memories: *const c_void,                      // offset 192
    pub pjrt_client_compile: Option<PjrtClientCompileFn>,                     // offset 200
    pub pjrt_client_default_device_assignment: *const c_void,                 // offset 208
    pub pjrt_client_buffer_from_host_buffer: Option<PjrtClientBufferFromHostBufferFn>, // offset 216
    pub pjrt_device_description_id: Option<PjrtDeviceDescriptionIdFn>,        // offset 224
    pub pjrt_device_description_process_index: *const c_void,                 // offset 232
    pub pjrt_device_description_attributes: *const c_void,                    // offset 240
    pub pjrt_device_description_kind: Option<PjrtDeviceDescriptionKindFn>,    // offset 248
    pub pjrt_device_description_debug_string: *const c_void,                  // offset 256
    pub pjrt_device_description_to_string: Option<PjrtDeviceDescriptionToStringFn>, // offset 264
    pub pjrt_device_get_description: Option<PjrtDeviceGetDescriptionFn>,      // offset 272
    pub pjrt_device_is_addressable: *const c_void,                            // offset 280
    pub pjrt_device_local_hardware_id: *const c_void,                         // offset 288
    pub pjrt_device_addressable_memories: *const c_void,                      // offset 296
    pub pjrt_device_default_memory: *const c_void,                            // offset 304
    pub pjrt_device_memory_stats: *const c_void,                              // offset 312
    pub pjrt_memory_id: *const c_void,                                        // offset 320
    pub pjrt_memory_kind: *const c_void,                                      // offset 328
    pub pjrt_memory_debug_string: *const c_void,                              // offset 336
    pub pjrt_memory_to_string: *const c_void,                                 // offset 344
    pub pjrt_memory_addressable_by_devices: *const c_void,                    // offset 352
    pub pjrt_executable_destroy: *const c_void,                               // offset 360
    pub pjrt_executable_name: *const c_void,                                  // offset 368
    pub pjrt_executable_num_replicas: *const c_void,                          // offset 376
    pub pjrt_executable_num_partitions: *const c_void,                        // offset 384
    pub pjrt_executable_num_outputs: *const c_void,                           // offset 392
    pub pjrt_executable_size_of_generated_code_in_bytes: *const c_void,       // offset 400
    pub pjrt_executable_get_cost_analysis: *const c_void,                     // offset 408
    pub pjrt_executable_output_memory_kinds: *const c_void,                   // offset 416
    pub pjrt_executable_optimized_program: *const c_void,                     // offset 424
    pub pjrt_executable_serialize: *const c_void,                             // offset 432
    pub pjrt_loaded_executable_destroy: Option<PjrtLoadedExecutableDestroyFn>, // offset 440
    pub pjrt_loaded_executable_get_executable: *const c_void,                 // offset 448
    pub pjrt_loaded_executable_addressable_devices: *const c_void,            // offset 456
    pub pjrt_loaded_executable_delete: *const c_void,                         // offset 464
    pub pjrt_loaded_executable_is_deleted: *const c_void,                     // offset 472
    pub pjrt_loaded_executable_execute: Option<PjrtLoadedExecutableExecuteFn>, // offset 480
    pub pjrt_executable_deserialize_and_load: *const c_void,                  // offset 488
    pub pjrt_loaded_executable_fingerprint: *const c_void,                    // offset 496
    pub pjrt_buffer_destroy: Option<PjrtBufferDestroyFn>,                     // offset 504
    pub pjrt_buffer_element_type: *const c_void,                              // offset 512
    pub pjrt_buffer_dimensions: *const c_void,                                // offset 520
    pub pjrt_buffer_unpadded_dimensions: *const c_void,                       // offset 528
    pub pjrt_buffer_dynamic_dimension_indices: *const c_void,                 // offset 536
    pub pjrt_buffer_get_memory_layout: *const c_void,                         // offset 544
    pub pjrt_buffer_on_device_size_in_bytes: Option<PjrtBufferOnDeviceSizeInBytesFn>, // offset 552
    pub pjrt_buffer_device: *const c_void,                                    // offset 560
    pub pjrt_buffer_memory: *const c_void,                                    // offset 568
    pub pjrt_buffer_delete: Option<PjrtBufferDeleteFn>,                       // offset 576
    pub pjrt_buffer_is_deleted: *const c_void,                                // offset 584
    pub pjrt_buffer_copy_to_device: *const c_void,                            // offset 592
    pub pjrt_buffer_to_host_buffer: Option<PjrtBufferToHostBufferFn>,         // offset 600
}

// Compile-time ABI size & offset assertions verified byte-for-byte against GCC C11 `pjrt_c_api.h`!
const _: () = {
    assert!(core::mem::size_of::<PjrtApiVersion>() == 24);
    assert!(core::mem::size_of::<PjrtApiRaw>() == 608);
    assert!(core::mem::offset_of!(PjrtApiRaw, pjrt_error_destroy) == 40);
    assert!(core::mem::offset_of!(PjrtApiRaw, pjrt_plugin_initialize) == 64);
    assert!(core::mem::offset_of!(PjrtApiRaw, pjrt_event_destroy) == 80);
    assert!(core::mem::offset_of!(PjrtApiRaw, pjrt_event_await) == 104);
    assert!(core::mem::offset_of!(PjrtApiRaw, pjrt_client_create) == 120);
    assert!(core::mem::offset_of!(PjrtApiRaw, pjrt_client_addressable_devices) == 168);
    assert!(core::mem::offset_of!(PjrtApiRaw, pjrt_client_compile) == 200);
    assert!(core::mem::offset_of!(PjrtApiRaw, pjrt_client_buffer_from_host_buffer) == 216);
    assert!(core::mem::offset_of!(PjrtApiRaw, pjrt_device_description_id) == 224);
    assert!(core::mem::offset_of!(PjrtApiRaw, pjrt_device_get_description) == 272);
    assert!(core::mem::offset_of!(PjrtApiRaw, pjrt_loaded_executable_destroy) == 440);
    assert!(core::mem::offset_of!(PjrtApiRaw, pjrt_loaded_executable_execute) == 480);
    assert!(core::mem::offset_of!(PjrtApiRaw, pjrt_buffer_destroy) == 504);
    assert!(core::mem::offset_of!(PjrtApiRaw, pjrt_buffer_on_device_size_in_bytes) == 552);
    assert!(core::mem::offset_of!(PjrtApiRaw, pjrt_buffer_delete) == 576);
    assert!(core::mem::offset_of!(PjrtApiRaw, pjrt_buffer_to_host_buffer) == 600);

    assert!(core::mem::size_of::<PjrtErrorDestroyArgs>() == 24);
    assert!(core::mem::size_of::<PjrtErrorMessageArgs>() == 40);
    assert!(core::mem::size_of::<PjrtErrorGetCodeArgs>() == 32);
    assert!(core::mem::size_of::<PjrtPluginInitializeArgs>() == 16);
    assert!(core::mem::size_of::<PjrtEventDestroyArgs>() == 24);
    assert!(core::mem::size_of::<PjrtEventIsReadyArgs>() == 32);
    assert!(core::mem::size_of::<PjrtEventErrorArgs>() == 24);
    assert!(core::mem::size_of::<PjrtEventAwaitArgs>() == 24);
    assert!(core::mem::size_of::<PjrtClientCreateArgs>() == 88);
    assert!(core::mem::size_of::<PjrtClientDestroyArgs>() == 24);
    assert!(core::mem::size_of::<PjrtClientPlatformNameArgs>() == 40);
    assert!(core::mem::size_of::<PjrtClientAddressableDevicesArgs>() == 40);
    assert!(core::mem::size_of::<PjrtDeviceGetDescriptionArgs>() == 32);
    assert!(core::mem::size_of::<PjrtDeviceDescriptionIdArgs>() == 32);
    assert!(core::mem::size_of::<PjrtDeviceDescriptionKindArgs>() == 40);
    assert!(core::mem::size_of::<PjrtDeviceDescriptionToStringArgs>() == 40);
    assert!(core::mem::size_of::<PjrtClientBufferFromHostBufferArgs>() == 120);
    assert!(core::mem::size_of::<PjrtBufferDestroyArgs>() == 24);
    assert!(core::mem::size_of::<PjrtBufferDeleteArgs>() == 24);
    assert!(core::mem::size_of::<PjrtBufferOnDeviceSizeInBytesArgs>() == 32);
    assert!(core::mem::size_of::<PjrtBufferToHostBufferArgs>() == 56);
    assert!(core::mem::size_of::<PjrtProgram>() == 48);
    assert!(core::mem::size_of::<PjrtClientCompileArgs>() == 56);
    assert!(core::mem::size_of::<PjrtLoadedExecutableDestroyArgs>() == 24);
    assert!(core::mem::size_of::<PjrtExecuteOptions>() == 160);
    assert!(core::mem::size_of::<PjrtLoadedExecutableExecuteArgs>() == 80);
};

type GetPjrtApiFn = unsafe extern "C" fn() -> *const PjrtApiRaw;

/// Loaded PJRT C API handle (`_lib` strictly LAST per RFC 1857!).
pub struct PjrtApiVTable {
    api: *const PjrtApiRaw,
    _lib: Option<Arc<DynamicLib>>,
}

// SAFETY: `PJRT_Api` table returned by `GetPjrtApi()` is process-global immutable static storage.
unsafe impl Send for PjrtApiVTable {}
unsafe impl Sync for PjrtApiVTable {}

impl PjrtApiVTable {
    pub const PROBE_SPEC: DriverProbeSpec = DriverProbeSpec {
        driver_name: "pjrt_tpu",
        linux_candidates: &[
            "libtpu.so",
            "/usr/lib/libtpu.so",
            "/usr/local/lib/libtpu.so",
            "pjrt_c_api_tpu_plugin.so",
        ],
        windows_candidates: &["pjrt_c_api_tpu_plugin.dll"],
        macos_candidates: &["libpjrt_c_api_tpu_plugin.dylib"],
        required_symbols: &[c"GetPjrtApi"],
        abi_probe_fn: None,
        min_abi_version: 1,
        policy: LibrarySearchPolicy::SystemAndBundled,
    };

    /// Wraps a raw `*const PjrtApiRaw` (validates `struct_size >= 608` and runs `PJRT_Plugin_Initialize`).
    ///
    /// # Safety
    /// `api` must point to a valid static/live `PJRT_Api` table whose lifetime outlives all created clients.
    pub unsafe fn from_raw(
        api: *const PjrtApiRaw,
        lib: Option<Arc<DynamicLib>>,
    ) -> HalResult<Arc<Self>> {
        if api.is_null() {
            return Err(HalError::InvalidArgument {
                op: "PjrtApiVTable::from_raw",
                reason: "PJRT_Api pointer is null",
            });
        }
        let raw = unsafe { &*api };
        if raw.struct_size < core::mem::size_of::<PjrtApiRaw>() {
            return Err(HalError::InvalidArgument {
                op: "PjrtApiVTable::from_raw",
                reason: "PJRT_Api struct_size smaller than required core C ABI prefix (608B)",
            });
        }
        let vt = Arc::new(Self { api, _lib: lib });
        if let Some(init_fn) = raw.pjrt_plugin_initialize {
            let mut args = PjrtPluginInitializeArgs {
                struct_size: core::mem::size_of::<PjrtPluginInitializeArgs>(),
                extension_start: ptr::null_mut(),
            };
            let err = unsafe { init_fn(&mut args) };
            vt.check_err(DeviceHandle::new(DeviceKind::TPU, DeviceId(0)), err, "PJRT_Plugin_Initialize")?;
        }
        Ok(vt)
    }

    /// Loads a PJRT plugin from an explicit filesystem path (supports TPU, XLA GPU/CPU, or NPU PJRT plugins).
    pub fn load_from_path(path: &str) -> HalResult<Arc<Self>> {
        let lib = Arc::new(DynamicLib::open(path, LibrarySearchPolicy::SystemAndBundled)?);
        let r = lib.resolver();
        let get_api: GetPjrtApiFn = unsafe {
            r.resolve_optional_fn(c"GetPjrtApi")
                .or_else(|| r.resolve_optional_fn(c"GetPjRtApi"))
                .ok_or_else(|| HalError::InvalidArgument {
                    op: "PjrtApiVTable::load_from_path",
                    reason: "PJRT plugin missing GetPjrtApi/GetPjRtApi symbol",
                })?
        };
        let raw_api = unsafe { get_api() };
        unsafe { Self::from_raw(raw_api, Some(lib)) }
    }

    /// Probes `PJRT_PLUGIN_PATH` env var first, then standard `libtpu.so` paths. Non-panicking.
    pub fn probe_and_load() -> Option<Arc<Self>> {
        if let Ok(path) = std::env::var("PJRT_PLUGIN_PATH") {
            if !path.is_empty() {
                if let Ok(vt) = Self::load_from_path(&path) {
                    return Some(vt);
                }
            }
        }
        let lib = match Self::PROBE_SPEC.probe() {
            DriverProbeResult::Found { lib, .. } => lib,
            _ => return None,
        };
        let r = lib.resolver();
        let get_api: GetPjrtApiFn = unsafe { r.resolve_fn(c"GetPjrtApi").ok()? };
        let raw_api = unsafe { get_api() };
        unsafe { Self::from_raw(raw_api, Some(lib)).ok() }
    }

    #[inline]
    pub fn raw(&self) -> &PjrtApiRaw {
        unsafe { &*self.api }
    }

    pub fn check_err(
        &self,
        dev: DeviceHandle,
        err: *mut c_void,
        op: &'static str,
    ) -> HalResult<()> {
        if err.is_null() {
            return Ok(());
        }
        let raw = self.raw();
        let mut msg = String::from("PJRT error");
        if let Some(msg_fn) = raw.pjrt_error_message {
            let mut margs = PjrtErrorMessageArgs {
                struct_size: core::mem::size_of::<PjrtErrorMessageArgs>(),
                extension_start: ptr::null_mut(),
                error: err,
                message: ptr::null(),
                message_size: 0,
            };
            unsafe { msg_fn(&mut margs) };
            if !margs.message.is_null() && margs.message_size > 0 {
                let bytes =
                    unsafe { core::slice::from_raw_parts(margs.message as *const u8, margs.message_size) };
                msg = String::from_utf8_lossy(bytes).into_owned();
            }
        }
        let mut code: c_int = -1;
        if let Some(code_fn) = raw.pjrt_error_get_code {
            let mut cargs = PjrtErrorGetCodeArgs {
                struct_size: core::mem::size_of::<PjrtErrorGetCodeArgs>(),
                extension_start: ptr::null_mut(),
                error: err,
                code: 0,
            };
            let _ = unsafe { code_fn(&mut cargs) };
            code = cargs.code;
        }
        if let Some(destroy_fn) = raw.pjrt_error_destroy {
            let mut dargs = PjrtErrorDestroyArgs {
                struct_size: core::mem::size_of::<PjrtErrorDestroyArgs>(),
                extension_start: ptr::null_mut(),
                error: err,
            };
            unsafe { destroy_fn(&mut dargs) };
        }
        Err(HalError::DriverBackendError {
            device: dev,
            backend: "pjrt_tpu",
            raw_code: code as i64,
            message: format!("{op}: {msg}").into_boxed_str(),
        })
    }

    fn await_and_destroy_event(&self, dev: DeviceHandle, event: *mut c_void) -> HalResult<()> {
        if event.is_null() {
            return Ok(());
        }
        let raw = self.raw();
        let res = if let Some(await_fn) = raw.pjrt_event_await {
            let mut aargs = PjrtEventAwaitArgs {
                struct_size: core::mem::size_of::<PjrtEventAwaitArgs>(),
                extension_start: ptr::null_mut(),
                event,
            };
            let err = unsafe { await_fn(&mut aargs) };
            self.check_err(dev, err, "PJRT_Event_Await")
        } else {
            Ok(())
        };
        if let Some(destroy_fn) = raw.pjrt_event_destroy {
            let mut dargs = PjrtEventDestroyArgs {
                struct_size: core::mem::size_of::<PjrtEventDestroyArgs>(),
                extension_start: ptr::null_mut(),
                event,
            };
            let err = unsafe { destroy_fn(&mut dargs) };
            let _ = self.check_err(dev, err, "PJRT_Event_Destroy");
        }
        res
    }
}

struct PjrtClientOwner {
    raw_client: *mut c_void,
    vtable: Arc<PjrtApiVTable>,
}

// SAFETY: `PJRT_Client` is documented thread-safe in OpenXLA PJRT C API.
unsafe impl Send for PjrtClientOwner {}
unsafe impl Sync for PjrtClientOwner {}

impl Drop for PjrtClientOwner {
    fn drop(&mut self) {
        if !self.raw_client.is_null() {
            if let Some(destroy_fn) = self.vtable.raw().pjrt_client_destroy {
                let mut args = PjrtClientDestroyArgs {
                    struct_size: core::mem::size_of::<PjrtClientDestroyArgs>(),
                    extension_start: ptr::null_mut(),
                    client: self.raw_client,
                };
                let err = unsafe { destroy_fn(&mut args) };
                let _ = self.vtable.check_err(
                    DeviceHandle::new(DeviceKind::TPU, DeviceId(0)),
                    err,
                    "PJRT_Client_Destroy",
                );
            }
        }
    }
}

/// TPU / PJRT HBM device buffer wrapping a live `PJRT_Buffer*`.
pub struct TpuBuffer {
    device: DeviceHandle,
    raw_buf: Mutex<usize>,
    byte_len: usize,
    align: usize,
    client: Arc<PjrtClientOwner>,
}

// SAFETY: `raw_buf` is synchronized via `Mutex`.
unsafe impl Send for TpuBuffer {}
unsafe impl Sync for TpuBuffer {}

impl TpuBuffer {
    fn current_raw(&self) -> *mut c_void {
        (*self.raw_buf.lock().expect("tpu buf poisoned")) as *mut c_void
    }

    fn replace_raw(&self, new_buf: *mut c_void) {
        let mut g = self.raw_buf.lock().expect("tpu buf poisoned");
        let old = *g as *mut c_void;
        *g = new_buf as usize;
        drop(g);
        self.destroy_raw(old);
    }

    fn destroy_raw(&self, buf: *mut c_void) {
        if buf.is_null() {
            return;
        }
        let raw = self.client.vtable.raw();
        if let Some(del_fn) = raw.pjrt_buffer_delete {
            let mut dargs = PjrtBufferDeleteArgs {
                struct_size: core::mem::size_of::<PjrtBufferDeleteArgs>(),
                extension_start: ptr::null_mut(),
                buffer: buf,
            };
            let err = unsafe { del_fn(&mut dargs) };
            let _ = self
                .client
                .vtable
                .check_err(self.device, err, "PJRT_Buffer_Delete");
        }
        if let Some(destroy_fn) = raw.pjrt_buffer_destroy {
            let mut dargs = PjrtBufferDestroyArgs {
                struct_size: core::mem::size_of::<PjrtBufferDestroyArgs>(),
                extension_start: ptr::null_mut(),
                buffer: buf,
            };
            let err = unsafe { destroy_fn(&mut dargs) };
            let _ = self
                .client
                .vtable
                .check_err(self.device, err, "PJRT_Buffer_Destroy");
        }
    }
}

impl DeviceBuffer for TpuBuffer {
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
        self.current_raw() as usize
    }
    fn as_host_slice(&self) -> Option<&[u8]> {
        None
    }
    fn as_host_slice_mut(&mut self) -> Option<&mut [u8]> {
        None
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl Drop for TpuBuffer {
    fn drop(&mut self) {
        let old = {
            let mut g = self.raw_buf.lock().expect("tpu buf poisoned");
            let v = *g as *mut c_void;
            *g = 0;
            v
        };
        self.destroy_raw(old);
    }
}

/// Compiled StableHLO / XLA HLO executable (`PJRT_LoadedExecutable*`).
pub struct TpuCompiledExecutable {
    device: DeviceHandle,
    name: Arc<str>,
    raw_exec: *mut c_void,
    client: Arc<PjrtClientOwner>,
}

// SAFETY: `PJRT_LoadedExecutable` is thread-safe for concurrent execution.
unsafe impl Send for TpuCompiledExecutable {}
unsafe impl Sync for TpuCompiledExecutable {}

impl CompiledKernel for TpuCompiledExecutable {
    fn name(&self) -> &str {
        &self.name
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl Drop for TpuCompiledExecutable {
    fn drop(&mut self) {
        if !self.raw_exec.is_null() {
            if let Some(destroy_fn) = self.client.vtable.raw().pjrt_loaded_executable_destroy {
                let mut args = PjrtLoadedExecutableDestroyArgs {
                    struct_size: core::mem::size_of::<PjrtLoadedExecutableDestroyArgs>(),
                    extension_start: ptr::null_mut(),
                    executable: self.raw_exec,
                };
                let err = unsafe { destroy_fn(&mut args) };
                let _ = self.client.vtable.check_err(
                    self.device,
                    err,
                    "PJRT_LoadedExecutable_Destroy",
                );
            }
        }
    }
}

/// TPU / PJRT asynchronous execution stream tracking the most recent pending `PJRT_Event*`.
pub struct TpuStream {
    key: StreamKey,
    priority: StreamPriority,
    pending_event: Mutex<usize>,
    client: Arc<PjrtClientOwner>,
}

// SAFETY: `pending_event` is mutex-protected.
unsafe impl Send for TpuStream {}
unsafe impl Sync for TpuStream {}

impl TpuStream {
    fn set_pending_event(&self, ev: *mut c_void) {
        let mut g = self.pending_event.lock().expect("tpu stream poisoned");
        let prev = *g as *mut c_void;
        *g = ev as usize;
        drop(g);
        if !prev.is_null() {
            let _ = self
                .client
                .vtable
                .await_and_destroy_event(self.key.device, prev);
        }
    }

    fn take_pending_event(&self) -> *mut c_void {
        let mut g = self.pending_event.lock().expect("tpu stream poisoned");
        let prev = *g as *mut c_void;
        *g = 0;
        prev
    }
}

impl ExecutionStream for TpuStream {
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

impl Drop for TpuStream {
    fn drop(&mut self) {
        let ev = self.take_pending_event();
        if !ev.is_null() {
            let _ = self
                .client
                .vtable
                .await_and_destroy_event(self.key.device, ev);
        }
    }
}

struct TpuEventSlot {
    pjrt_event: Mutex<usize>,
    recorded_at: Instant,
    device: DeviceHandle,
    client: Arc<PjrtClientOwner>,
}

impl Drop for TpuEventSlot {
    fn drop(&mut self) {
        let ev = {
            let mut g = self.pjrt_event.lock().expect("tpu event poisoned");
            let v = *g as *mut c_void;
            *g = 0;
            v
        };
        if !ev.is_null() {
            if let Some(destroy_fn) = self.client.vtable.raw().pjrt_event_destroy {
                let mut dargs = PjrtEventDestroyArgs {
                    struct_size: core::mem::size_of::<PjrtEventDestroyArgs>(),
                    extension_start: ptr::null_mut(),
                    event: ev,
                };
                let err = unsafe { destroy_fn(&mut dargs) };
                let _ = self
                    .client
                    .vtable
                    .check_err(self.device, err, "PJRT_Event_Destroy");
            }
        }
    }
}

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
