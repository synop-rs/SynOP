//! Hardware-specialized compute kernels (CPU multi-core AVX2+FMA & GPU CUDA NVRTC+cuBLASLt).

#[forbid(unsafe_code)]
pub mod audio_arch_cpu;
pub mod audio_arch_cuda;
#[forbid(unsafe_code)]
pub mod core_arch_bwd;
#[forbid(unsafe_code)]
pub mod cpu;
pub mod cuda;
pub mod cuda_common;
pub mod dtype_cuda;
pub mod fft_cuda;
#[forbid(unsafe_code)]
pub mod fused_decode_cpu;
pub mod fused_decode_cuda;
#[forbid(unsafe_code)]
pub mod geo_graph_arch_cpu;
pub mod geo_graph_arch_cuda;
#[forbid(unsafe_code)]
pub mod moe_sparse_cpu;
pub mod moe_sparse_cuda;
#[forbid(unsafe_code)]
pub mod multimodal_frontier_cpu;
pub mod multimodal_frontier_cuda;
pub mod portable_shaders;
#[forbid(unsafe_code)]
pub mod quant_linear_cpu;
pub mod quant_linear_cuda;
#[forbid(unsafe_code)]
pub mod seq_arch_cpu;
pub mod seq_arch_cuda;
#[forbid(unsafe_code)]
pub mod ssm_flex_cpu;
pub mod ssm_flex_cuda;
#[forbid(unsafe_code)]
pub mod subcubic_cpu;
pub mod subcubic_cuda;
pub mod sparse_cuda;
#[forbid(unsafe_code)]
pub mod optim_cpu;
pub mod optim_cuda;
#[forbid(unsafe_code)]
pub mod hybrid_ops_cpu;
pub mod hybrid_ops_cuda;
#[forbid(unsafe_code)]
pub mod kv_compress_cpu;
pub mod kv_compress_cuda;
#[forbid(unsafe_code)]
pub mod serving_attn_cpu;
pub mod serving_attn_cuda;
#[forbid(unsafe_code)]
pub mod turboquant_cpu;
pub mod turboquant_cuda;
#[forbid(unsafe_code)]
pub mod specialized_cpu;
pub mod specialized_cuda;
pub mod strided_cuda;
#[forbid(unsafe_code)]
pub mod tensor_core_cpu;
pub mod tensor_core_cuda;
pub mod tensor_manip_cuda;
#[forbid(unsafe_code)]
pub mod universal_cpu;
pub mod universal_cuda;
pub mod cpu_pool;
pub mod tilert_cuda;
#[forbid(unsafe_code)]
pub mod video_arch_cpu;
pub mod video_arch_cuda;
#[forbid(unsafe_code)]
pub mod vision_arch_cpu;
pub mod vision_arch_cuda;
pub mod vision_ext_cpu;
pub mod vision_ext_cuda;
