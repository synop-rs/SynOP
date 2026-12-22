//! Module `057`: Runtime-loaded CUDA Driver API (`libcuda.so.1`, `cuGetProcAddress_v2` ABI 12000+),
//! optional `libnvrtc.so.12` runtime compiler, 1-cycle TLS context cache, and RFC 1857 drop-safe resources.

mod backend;
mod ffi_vtable;
mod resources;

pub use backend::CudaDevice;
pub use ffi_vtable::{CudaDriverApiVTable, CudaError, NvrtcCompiler};
pub use resources::{
    CudaBuffer, CudaCompiledKernel, CudaEventSlot, CudaPrimaryContext, CudaStream,
};
