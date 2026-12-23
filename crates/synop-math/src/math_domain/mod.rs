//! Tensor-level Mathematical Domain Control Layer (`math_domain`).
//!
//! Keeps raw [`synop_compute::DenseTensor`] completely pure and overhead-free while enforcing
//! mathematical axioms, differential visibility, and cross-branch lifts at the domain boundary:
//! - [`math_tensor`]: `MathTensor<S: MathSpace>` — axiom-verified tensor wrapper supporting
//!   guarded transforms (`try_map`, `try_binary`), Riemannian updates, and `MathBridge` lifts.
//! - [`analytic_scope`]: `AnalyticScope` — explicitly activates `Tape` + [`crate::Differential`]
//!   inside `AnalysisEngine` while blocking differentiation on discrete algebraic domains.
//! - [`controller`]: `MathDomainController` & `DomainAuditReport` — heterogeneous multi-parameter
//!   controller managing audit, projection repair, and Riemannian `Differential` steps across
//!   `Algebra`, `Geometry`, `Analysis`, and `Probability` spaces simultaneously.

pub mod analytic_scope;
pub mod controller;
pub mod math_tensor;

pub use analytic_scope::AnalyticScope;
pub use controller::{DomainAuditEntry, DomainAuditReport, MathDomainController};
pub use math_tensor::MathTensor;

use synop_compute::{ComputeContext, ComputeError, ComputeResult, DenseTensor};
use synop_dtype::{BF16, F16, ScalarCodec, ScalarDType};

/// Extracts concrete shape dimensions `&[i64]` of a `DenseTensor`.
pub(crate) fn tensor_dims_i64(t: &DenseTensor) -> Vec<i64> {
    let raw = t.dims();
    raw[..t.rank()].iter().map(|&d| d as i64).collect()
}

/// Converts a `DenseTensor` of any supported numeric [`ScalarDType`] into high-precision `Vec<f64>`
/// for exact mathematical space evaluation (zero FP32 hardcoding).
pub(crate) fn tensor_to_f64(ctx: &ComputeContext, t: &DenseTensor) -> ComputeResult<Vec<f64>> {
    match t.dtype() {
        ScalarDType::F64 => t.to_vec::<f64>(ctx),
        ScalarDType::F32 => Ok(t.to_vec::<f32>(ctx)?.into_iter().map(f64::from).collect()),
        ScalarDType::BF16 => Ok(t
            .to_vec::<BF16>(ctx)?
            .into_iter()
            .map(|v| f64::from(v.to_f32()))
            .collect()),
        ScalarDType::F16 => Ok(t
            .to_vec::<F16>(ctx)?
            .into_iter()
            .map(|v| f64::from(v.to_f32()))
            .collect()),
        ScalarDType::I64 => Ok(t.to_vec::<i64>(ctx)?.into_iter().map(|v| v as f64).collect()),
        ScalarDType::I32 => Ok(t.to_vec::<i32>(ctx)?.into_iter().map(f64::from).collect()),
        ScalarDType::U64 => Ok(t.to_vec::<u64>(ctx)?.into_iter().map(|v| v as f64).collect()),
        ScalarDType::U32 => Ok(t.to_vec::<u32>(ctx)?.into_iter().map(f64::from).collect()),
        _ => Err(ComputeError::InvalidArgument(
            "math_domain: unsupported ScalarDType for f64 mathematical space conversion",
        )),
    }
}

/// Materializes a `DenseTensor` from `f64` values preserving target `dims` and `dtype`.
pub(crate) fn f64_to_tensor(
    ctx: &ComputeContext,
    dims: &[i64],
    dtype: ScalarDType,
    data: &[f64],
) -> ComputeResult<DenseTensor> {
    match dtype {
        ScalarDType::F64 => DenseTensor::from_slice::<f64>(ctx, dims, data),
        ScalarDType::F32 => {
            let v: Vec<f32> = data.iter().map(|&x| x as f32).collect();
            DenseTensor::from_slice::<f32>(ctx, dims, &v)
        }
        ScalarDType::BF16 => {
            let v: Vec<BF16> = data.iter().map(|&x| BF16::from_f32(x as f32)).collect();
            DenseTensor::from_slice::<BF16>(ctx, dims, &v)
        }
        ScalarDType::F16 => {
            let v: Vec<F16> = data.iter().map(|&x| F16::from_f32(x as f32)).collect();
            DenseTensor::from_slice::<F16>(ctx, dims, &v)
        }
        ScalarDType::I64 => {
            let v: Vec<i64> = data.iter().map(|&x| x.round() as i64).collect();
            DenseTensor::from_slice::<i64>(ctx, dims, &v)
        }
        ScalarDType::I32 => {
            let v: Vec<i32> = data.iter().map(|&x| x.round() as i32).collect();
            DenseTensor::from_slice::<i32>(ctx, dims, &v)
        }
        ScalarDType::U64 => {
            let v: Vec<u64> = data.iter().map(|&x| x.round().max(0.0) as u64).collect();
            DenseTensor::from_slice::<u64>(ctx, dims, &v)
        }
        ScalarDType::U32 => {
            let v: Vec<u32> = data.iter().map(|&x| x.round().max(0.0) as u32).collect();
            DenseTensor::from_slice::<u32>(ctx, dims, &v)
        }
        _ => Err(ComputeError::InvalidArgument(
            "math_domain: unsupported ScalarDType for tensor reconstruction",
        )),
    }
}
