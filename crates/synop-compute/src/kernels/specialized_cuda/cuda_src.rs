//! Specialized CUDA NVRTC kernel source and compiler helper.

use synop_hal::KernelSpec;

use crate::tensor::{ComputeContext, ComputeResult};

pub(super) const CUDA_SPECIALIZED_KERNELS_SRC: &str = include_str!("shaders/specialized.cu");

pub(super) fn compile_s_fn(
    ctx: &ComputeContext,
    entry: &'static str,
) -> ComputeResult<std::sync::Arc<dyn synop_hal::CompiledKernel>> {
    ctx.get_or_compile_source(
        entry,
        entry,
        KernelSpec::FMT_CUDA_NVRTC_SRC,
        CUDA_SPECIALIZED_KERNELS_SRC.as_bytes(),
    )
}
