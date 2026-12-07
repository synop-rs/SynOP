//! Hardware-specialized compute kernels (CPU multi-core AVX2+FMA & GPU CUDA NVRTC+cuBLASLt).

pub mod cpu;
pub mod cuda;
pub mod specialized_cpu;
pub mod specialized_cuda;
pub mod universal_cpu;
pub mod universal_cuda;
