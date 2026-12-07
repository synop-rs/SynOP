//! Classes `101`–`102`: Exact, Iterative (Krylov), Randomized Spectral Linear Algebra & Runtime `cuSOLVER`.

pub mod backend;
pub mod cusolver_sys;
pub mod exact;
pub mod gpu_krylov;
pub mod randomized;

pub use backend::{CpuLinalgBackend, CudaLinalgBackend, LinalgBackend, LinalgBackendRegistry};
pub use cusolver_sys::{
    cusolver_handle_creates, cusolver_svd_calls, CudaSolverHandle, CusolverDnVTable,
};
pub use exact::{
    DenseLinearOperator, EighResult, ExactDecompositionEngine, KrylovIterativeSolver,
    LinearOperator, LuResult, QrResult, SvdResult,
};
pub use gpu_krylov::{
    gpu_axpby_f32, gpu_axpy_f32, gpu_dot_f32, gpu_krylov_kernel_launches, gpu_lincomb3_f32,
    gpu_scale_copy_f32, gpu_sub_f32,
};
pub use randomized::RandomizedSpectralEngine;
