//! Classes `101`–`102`: Exact, Iterative (Krylov), Randomized Spectral Linear Algebra & Runtime `cuSOLVER`.

pub mod cusolver_sys;
pub mod exact;
pub mod randomized;

pub use cusolver_sys::{CudaSolverHandle, CusolverDnVTable};
pub use exact::{
    DenseLinearOperator, EighResult, ExactDecompositionEngine, KrylovIterativeSolver,
    LinearOperator, LuResult, QrResult, SvdResult,
};
pub use randomized::RandomizedSpectralEngine;
