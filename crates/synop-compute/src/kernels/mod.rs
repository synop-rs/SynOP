//! Hardware-specialized compute kernels (CPU multi-core AVX2+FMA & GPU CUDA NVRTC+cuBLASLt).

pub mod cpu;
pub mod cuda;
pub mod dtype_cuda;
pub mod optim_cpu;
pub mod optim_cuda;
pub mod serving_attn_cpu;
pub mod serving_attn_cuda;
pub mod specialized_cpu;
pub mod specialized_cuda;
pub mod tensor_core_cpu;
pub mod tensor_core_cuda;
pub mod universal_cpu;
pub mod universal_cuda;
pub mod vision_ext_cpu;
pub mod vision_ext_cuda;
