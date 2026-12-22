//! Exact OpenXLA PJRT C API (`xla/pjrt/c/pjrt_c_api.h`) ABI structs, function typedefs,
//! compile-time layout assertions, and [`PjrtApiVTable`].

use core::ffi::{c_char, c_int, c_void};
use core::ptr;
use std::sync::Arc;

use crate::core::{DeviceHandle, DeviceId, DeviceKind, HalError, HalResult};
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

    pub(super) fn await_and_destroy_event(&self, dev: DeviceHandle, event: *mut c_void) -> HalResult<()> {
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
