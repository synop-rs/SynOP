//! Pure C Node-API v9 (`napi-rs`) native addon for `@synop-rs/synop`.
//!
//! Exposes SynOP's pure-Rust multi-hardware engine directly to Node.js 20+ / Bun / Deno / Electron
//! with zero V8 C++ ABI headers, zero `node-gyp`, `Float32Array` typed-array interop, and
//! deterministic `dispose()` support (wired to TC39 `[Symbol.dispose]()` in TypeScript).

#![deny(clippy::all)]
#![allow(
    clippy::too_many_arguments,
    clippy::field_reassign_with_default,
    clippy::map_clone
)]

pub mod audio;
pub mod autograd;
pub mod compute;
pub mod diagnostics;
pub mod dist;
pub mod foundation;
pub mod framework;
pub mod graph;
pub mod hal;
pub mod inspect;
pub mod io;
pub mod model;
pub mod nn;
pub mod rl;
pub mod rl_trainers;
pub mod serve;
pub mod tensor;
pub mod three_d;
pub mod translate;
pub mod vision;

use std::sync::{Arc, OnceLock};

use napi::bindgen_prelude::*;
use napi_derive::napi;

use synop::rl as synop_rl;
use synop_compute::{
    add as rust_add, matmul as rust_matmul, mul as rust_mul, softmax as rust_softmax,
    sub as rust_sub, ComputeContext, ComputeError, DenseTensor,
};
use synop_opschema::{CoreOpTableView, SCHEMA_ABI_VERSION};

static CPU_CTX: OnceLock<Arc<ComputeContext>> = OnceLock::new();

pub(crate) fn cpu_ctx() -> Result<Arc<ComputeContext>> {
    if let Some(ctx) = CPU_CTX.get() {
        return Ok(Arc::clone(ctx));
    }
    let ctx = ComputeContext::cpu(1).map_err(compute_err)?;
    let _ = CPU_CTX.set(Arc::clone(&ctx));
    Ok(CPU_CTX.get().map(Arc::clone).unwrap_or(ctx))
}

pub(crate) fn compute_err(e: ComputeError) -> Error {
    Error::from_reason(format!("synop-compute error: {e:?}"))
}

fn rl_err<E: std::fmt::Display>(e: E) -> Error {
    Error::from_reason(format!("synop-rl error: {e}"))
}

/// Returns the SynOP Rust crate version string.
#[napi]
pub fn version() -> String {
    synop::version().to_string()
}

/// Returns the `synop-opschema` C99/TS SSOT ABI version (`0x00010300`).
#[napi]
pub fn abi_version() -> u32 {
    SCHEMA_ABI_VERSION
}

/// Returns the live pinned core op count from `synop-opschema` `.rodata`.
#[napi]
pub fn core_op_count() -> u32 {
    CoreOpTableView::pin_core_op_table().len() as u32
}

/// Returns the multi-hardware target backends supported by SynOP.
#[napi]
pub fn target_backends() -> Vec<String> {
    synop::target_backends()
        .iter()
        .map(|s| (*s).to_string())
        .collect()
}

/// Native Rust `DenseTensor` handle with deterministic `dispose()` (TC39 `Symbol.dispose` RAII).
#[napi]
pub struct NativeTensor {
    inner: Option<DenseTensor>,
}

impl NativeTensor {
    pub(crate) fn from_inner(inner: DenseTensor) -> Self {
        Self { inner: Some(inner) }
    }

    pub(crate) fn tensor_ref(&self) -> Result<&DenseTensor> {
        self.inner
            .as_ref()
            .ok_or_else(|| Error::from_reason("Tensor has already been disposed"))
    }

    pub(crate) fn tensor_mut(&mut self) -> Result<&mut DenseTensor> {
        self.inner
            .as_mut()
            .ok_or_else(|| Error::from_reason("Tensor has already been disposed"))
    }
}

#[napi]
impl NativeTensor {
 /// Creates an F32 tensor from a `Float32Array` and explicit shape.
    #[napi(factory)]
    pub fn from_float32_array(data: Float32Array, shape: Vec<i64>) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let t = DenseTensor::from_f32_slice(&ctx, &shape, data.as_ref()).map_err(compute_err)?;
        Ok(Self { inner: Some(t) })
    }

 /// Creates a zero-initialized F32 tensor with the given shape.
    #[napi(factory)]
    pub fn zeros(shape: Vec<i64>) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let t = DenseTensor::zeros_f32(&ctx, &shape).map_err(compute_err)?;
        Ok(Self { inner: Some(t) })
    }

 /// Creates a ones-initialized F32 tensor with the given shape.
    #[napi(factory)]
    pub fn ones(shape: Vec<i64>) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let numel: usize = shape
            .iter()
            .try_fold(1usize, |acc, &d| {
                if d < 0 {
                    None
                } else {
                    acc.checked_mul(d as usize)
                }
            })
            .ok_or_else(|| Error::from_reason("invalid shape for ones()"))?;
        let data = vec![1.0f32; numel];
        let t = DenseTensor::from_f32_slice(&ctx, &shape, &data).map_err(compute_err)?;
        Ok(Self { inner: Some(t) })
    }

 /// Returns whether this tensor handle has already been explicitly disposed.
    #[napi(getter)]
    pub fn is_disposed(&self) -> bool {
        self.inner.is_none()
    }

 /// Deterministically releases the underlying Rust tensor storage (idempotent).
    #[napi]
    pub fn dispose(&mut self) {
        self.inner = None;
    }

    #[napi(getter)]
    pub fn shape(&self) -> Result<Vec<i64>> {
        let t = self.tensor_ref()?;
        Ok(t.dims()[..t.rank()].iter().map(|&d| d as i64).collect())
    }

    #[napi(getter)]
    pub fn rank(&self) -> Result<u32> {
        Ok(self.tensor_ref()?.rank() as u32)
    }

    #[napi(getter)]
    pub fn numel(&self) -> Result<u32> {
        Ok(self.tensor_ref()?.numel() as u32)
    }

    #[napi(getter)]
    pub fn dtype(&self) -> Result<String> {
        Ok(self.tensor_ref()?.dtype().canonical_name().to_string())
    }

 /// Copies the tensor's F32 values into a new JavaScript `Float32Array`.
    #[napi]
    pub fn to_float32_array(&self) -> Result<Float32Array> {
        let ctx = cpu_ctx()?;
        let v = self.tensor_ref()?.to_f32_vec(&ctx).map_err(compute_err)?;
        Ok(Float32Array::new(v))
    }

    #[napi]
    pub fn add(&self, other: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        let out = rust_add(&ctx, self.tensor_ref()?, other.tensor_ref()?).map_err(compute_err)?;
        Ok(NativeTensor { inner: Some(out) })
    }

    #[napi]
    pub fn sub(&self, other: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        let out = rust_sub(&ctx, self.tensor_ref()?, other.tensor_ref()?).map_err(compute_err)?;
        Ok(NativeTensor { inner: Some(out) })
    }

    #[napi]
    pub fn mul(&self, other: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        let out = rust_mul(&ctx, self.tensor_ref()?, other.tensor_ref()?).map_err(compute_err)?;
        Ok(NativeTensor { inner: Some(out) })
    }

    #[napi]
    pub fn matmul(&self, other: &NativeTensor, transpose_b: Option<bool>) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        let out = rust_matmul(
            &ctx,
            self.tensor_ref()?,
            other.tensor_ref()?,
            transpose_b.unwrap_or(false),
        )
        .map_err(compute_err)?;
        Ok(NativeTensor { inner: Some(out) })
    }

    #[napi]
    pub fn softmax(&self) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        let out = rust_softmax(&ctx, self.tensor_ref()?).map_err(compute_err)?;
        Ok(NativeTensor { inner: Some(out) })
    }
}

/// Result of a GRPO clipped policy-gradient loss step (`synop::rl::grpo_loss`).
#[napi(object)]
pub struct GrpoLossResult {
    pub total_loss: f64,
    pub policy_loss: f64,
    pub kl_loss: f64,
    pub clip_fraction: f64,
    pub approx_kl: f64,
}

/// Evaluates SynOP Layer 6 universal GRPO loss directly from TypeScript.
#[napi]
#[allow(clippy::too_many_arguments)]
pub fn rl_grpo_loss(
    policy_logprobs: Float32Array,
    old_logprobs: Float32Array,
    advantages: Float32Array,
    ref_logprobs: Option<Float32Array>,
    clip_low: Option<f64>,
    clip_high: Option<f64>,
    kl_beta: Option<f64>,
) -> Result<GrpoLossResult> {
    let ref_slice: Option<&[f32]> = ref_logprobs.as_ref().map(|a| a.as_ref());
    let out = synop_rl::grpo_loss(
        policy_logprobs.as_ref(),
        old_logprobs.as_ref(),
        ref_slice,
        advantages.as_ref(),
        clip_low.unwrap_or(0.2),
        clip_high.unwrap_or(0.2),
        kl_beta.unwrap_or(0.04),
        synop_rl::KlEstimator::K3,
    )
    .map_err(rl_err)?;
    Ok(GrpoLossResult {
        total_loss: out.total_loss,
        policy_loss: out.policy_loss,
        kl_loss: out.kl_loss,
        clip_fraction: out.clip_fraction,
        approx_kl: out.approx_kl,
    })
}

/// Evaluates SynOP Layer 6 On-Policy Distillation (OPD) divergence loss directly from TypeScript.
#[napi]
pub fn rl_opd_divergence_loss(
    student_log_probs: Float32Array,
    teacher_log_probs: Float32Array,
) -> Result<f64> {
    let out = synop_framework::distill::opd_divergence_loss(
        student_log_probs.as_ref(),
        teacher_log_probs.as_ref(),
        None,
        synop_framework::distill::OpdDivergenceKind::ReverseKl,
    )
    .map_err(rl_err)?;
    Ok(out.loss)
}

/// Sets the runtime active CPU worker thread limit (`1..=pool_max`) from JavaScript/TypeScript.
#[napi]
pub fn set_num_threads(num_threads: u32) {
    synop_compute::set_num_threads(num_threads as usize);
}

/// Returns the current runtime active CPU worker thread limit from JavaScript/TypeScript.
#[napi]
pub fn get_num_threads() -> u32 {
    synop_compute::get_num_threads() as u32
}
