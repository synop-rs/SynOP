//! Modular L1 CUDA NVRTC shader loader.
//!
//! Splits the L1 CUDA kernels into three independent compilation units so NVRTC only
//! compiles the slice actually invoked (`elem_norm`, `sdpa_fwd`, or `sdpa_bwd`), while
//! sharing `common_ptx.cuh` and `l1_fa_ptx.cuh` as single sources of truth.

use std::sync::OnceLock;

use crate::kernels::cuda_common::CUDA_COMMON_PTX_HELPERS;

const L1_FA_PTX_CUH: &str = include_str!("shaders/l1_fa_ptx.cuh");
const L1_ELEM_NORM_CU: &str = include_str!("shaders/l1_elem_norm.cu");
const L1_SDPA_FWD_CU: &str = include_str!("shaders/l1_sdpa_fwd.cu");
const L1_SDPA_BWD_CU: &str = include_str!("shaders/l1_sdpa_bwd.cu");

/// Returns the minimal concatenated CUDA NVRTC source containing `entry`.
pub(super) fn l1_kernel_source_for(entry: &str) -> &'static [u8] {
    if (entry.starts_with("synop_fa2_") || entry.starts_with("synop_fa3_"))
        && entry.ends_with("_fwd")
    {
        static SRC_FWD: OnceLock<String> = OnceLock::new();
        SRC_FWD
            .get_or_init(|| format!("{CUDA_COMMON_PTX_HELPERS}\n{L1_FA_PTX_CUH}\n{L1_SDPA_FWD_CU}"))
            .as_bytes()
    } else if (entry.starts_with("synop_fa2_") && entry.ends_with("_bwd"))
        || entry == "synop_cast_f32_to_bf16_vec4"
        || entry.starts_with("synop_sdpa_bwd_")
    {
        static SRC_BWD: OnceLock<String> = OnceLock::new();
        SRC_BWD
            .get_or_init(|| format!("{CUDA_COMMON_PTX_HELPERS}\n{L1_FA_PTX_CUH}\n{L1_SDPA_BWD_CU}"))
            .as_bytes()
    } else {
        static SRC_ELEM: OnceLock<String> = OnceLock::new();
        SRC_ELEM
            .get_or_init(|| format!("{CUDA_COMMON_PTX_HELPERS}\n{L1_ELEM_NORM_CU}"))
            .as_bytes()
    }
}
