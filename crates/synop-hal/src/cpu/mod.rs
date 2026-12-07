//! CPU Backend (`043`–`050`): Runtime ISA probe, AVX2+FMA/F16C microkernels, BLIS cache-blocked GEMM,
//! AVX2 fused quantized GEMV, and `CpuDevice` (`impl HardwareDevice`).

pub mod device;
pub mod simd;

pub use device::{CpuBuffer, CpuDevice, CpuStream};
pub use simd::{
    Avx2FmaBackend, CpuIsaLevel, DenormalGuard, DenormalMode, IsaCapabilityProbe, MaskedTailPolicy,
    ScalarIsaBackend, SimdKernelVTable,
};
