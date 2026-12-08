//! CPU Backend (`043`–`050`): Runtime ISA probe, AVX2+FMA+F16C microkernels, BLIS cache-blocked GEMM,
//! persistent work-stealing pool (`044`), Linux THP NUMA slab allocator (`047`), and `CpuDevice`.

pub mod allocator;
pub mod device;
pub mod jit;
pub mod pool;
pub mod simd;

pub use allocator::{NumaSlabAllocator, SlabAllocation, SlabBacking, THP_THRESHOLD_BYTES};
pub use device::{CpuBuffer, CpuDevice, CpuStream};
pub use jit::{CpuCompiledKernel, CpuJitEntryFn, WxCodeBuffer};
pub use pool::{CpuWorkStealingPool, WorkStealingDeque};
pub use simd::{
    blis_gemm_f32, Avx2FmaBackend, CpuIsaLevel, DenormalGuard, DenormalMode, IsaCapabilityProbe,
    MaskedTailPolicy, ScalarIsaBackend, SimdKernelVTable,
};
