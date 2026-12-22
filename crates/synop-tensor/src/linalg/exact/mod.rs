//! Class `101` — Gate 0 `LinearOperator` DIP Trait (`0 E0191`), `ExactDecompositionEngine`
//! (SVD, QR, Eigh, Cholesky, LU, Solve, TriangularSolve, Inv, Pinv, Det, Slogdet, Norm, NuclearNorm, Cond —
//! with live GPU `cuSOLVER` + FP64-accumulated pure-Rust LAPACK), and `KrylovIterativeSolver`
//! (Matrix-Free `CG`, `GMRES(m)`, `BiCGSTAB`, `MINRES`).

mod decompositions;
mod krylov;
mod matrix_functions;

pub use decompositions::{
    EighResult, ExactDecompositionEngine, LuResult, QrResult, SvdResult,
};
pub use krylov::{DenseLinearOperator, KrylovIterativeSolver, LinearOperator};

use synop_compute::ComputeContext;
use synop_dtype::ScalarDType;

use crate::meta::{Tensor, TensorResult};

fn from_f64_back(ctx: &ComputeContext, shape: &[i64], data: &[f64], dt: ScalarDType) -> TensorResult<Tensor> {
    if dt == ScalarDType::F64 {
        Tensor::from_f64(ctx, shape, data)
    } else {
        let f32v: Vec<f32> = data.iter().map(|&x| x as f32).collect();
        Tensor::from_f32(ctx, shape, &f32v)
    }
}
