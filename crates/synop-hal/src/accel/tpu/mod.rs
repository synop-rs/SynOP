//! Module `062`: Runtime-loaded Google TPU / OpenXLA **PJRT C API** Driver (`libtpu.so` / `PJRT_PLUGIN_PATH`)
//! implementing full `HardwareDevice` (StableHLO/HLO graph compilation via `PJRT_Client_Compile`,
//! HBM `PJRT_Buffer` H2D/D2H transfers, `PJRT_LoadedExecutable_Execute`, and `PJRT_Event` sync).
//!
//! Every `#[repr(C)]` struct size and `PJRT_Api` function-pointer offset is verified byte-for-byte
//! against upstream OpenXLA `xla/pjrt/c/pjrt_c_api.h` (GCC C11).

mod backend;
mod pjrt_ffi;
mod resources;

pub use backend::TpuDevice;
pub use pjrt_ffi::{
    PJRT_BUFFER_TYPE_BF16,
    PJRT_BUFFER_TYPE_F16,
    PJRT_BUFFER_TYPE_F32,
    PJRT_BUFFER_TYPE_U8,
    PJRT_HOST_BUFFER_SEMANTICS_IMMUTABLE_ONLY_DURING_CALL,
    PjrtApiRaw,
    PjrtApiVTable,
    PjrtApiVersion,
    PjrtBufferDeleteArgs,
    PjrtBufferDeleteFn,
    PjrtBufferDestroyArgs,
    PjrtBufferDestroyFn,
    PjrtBufferOnDeviceSizeInBytesArgs,
    PjrtBufferOnDeviceSizeInBytesFn,
    PjrtBufferToHostBufferArgs,
    PjrtBufferToHostBufferFn,
    PjrtClientAddressableDevicesArgs,
    PjrtClientAddressableDevicesFn,
    PjrtClientBufferFromHostBufferArgs,
    PjrtClientBufferFromHostBufferFn,
    PjrtClientCompileArgs,
    PjrtClientCompileFn,
    PjrtClientCreateArgs,
    PjrtClientCreateFn,
    PjrtClientDestroyArgs,
    PjrtClientDestroyFn,
    PjrtClientPlatformNameArgs,
    PjrtClientPlatformNameFn,
    PjrtDeviceDescriptionIdArgs,
    PjrtDeviceDescriptionIdFn,
    PjrtDeviceDescriptionKindArgs,
    PjrtDeviceDescriptionKindFn,
    PjrtDeviceDescriptionToStringArgs,
    PjrtDeviceDescriptionToStringFn,
    PjrtDeviceGetDescriptionArgs,
    PjrtDeviceGetDescriptionFn,
    PjrtErrorDestroyArgs,
    PjrtErrorDestroyFn,
    PjrtErrorGetCodeArgs,
    PjrtErrorGetCodeFn,
    PjrtErrorMessageArgs,
    PjrtErrorMessageFn,
    PjrtEventAwaitArgs,
    PjrtEventAwaitFn,
    PjrtEventDestroyArgs,
    PjrtEventDestroyFn,
    PjrtEventErrorArgs,
    PjrtEventErrorFn,
    PjrtEventIsReadyArgs,
    PjrtEventIsReadyFn,
    PjrtExecuteOptions,
    PjrtLoadedExecutableDestroyArgs,
    PjrtLoadedExecutableDestroyFn,
    PjrtLoadedExecutableExecuteArgs,
    PjrtLoadedExecutableExecuteFn,
    PjrtPluginInitializeArgs,
    PjrtPluginInitializeFn,
    PjrtProgram,
};
pub use resources::{TpuBuffer, TpuCompiledExecutable, TpuStream};
