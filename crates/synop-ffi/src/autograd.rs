//! Pure C99 ABI (`extern "C"`) bindings for SynOP Layer 3a Autograd
//! (`synop-autograd`, 55/55 `pub use` parity).
//!
//! Exposes reverse-mode autodiff (`Tape`, `TrackedTensor`, `GradStore`, `NodeId`),
//! all 12 optimizers (`AdamW`, `Adam`, `Sgd`, `Rmsprop`, `Adagrad`, `Adadelta`, `NAdam`,
//! `RAdam`, `Lion`, `Adafactor`, `Muon` + `muon_newton_schulz_5`, `Lbfgs`), `ParamGroup`,
//! `OptimizerStateDict`, `VerifiedGrads`, `GradScaler`, `GradAccumulator`, `clip_grad_norm_`,
//! all 9 LR schedulers (`LrScheduler` suite + `ReduceLROnPlateau`), forward-mode AD
//! (`DiffLevelId`, `ForwardDualGuard`, `DualTensor`, `jvp`, `kth_directional_derivative`,
//! `HvpLinearOperator`), and implicit/scientific AD (`pinn_pde_derivatives`,
//! `ImplicitIftSolver`, `NeuralOdeAdjoint`) behind `crate::firewall::ffi_guard`,
//! `NonNull` / `CStr` / slice validation, fixed-layout `#[repr(C)]` POD structs,
//! and 8-byte opaque RAII handles.

use core::cell::RefCell;
use core::ffi::{c_char, c_void, CStr};
use core::ptr::NonNull;
use std::collections::HashMap;

use synop_autograd::{
    clip_grad_norm_ as rust_clip_grad_norm, jvp as rust_jvp,
    kth_directional_derivative as rust_kth_directional_derivative,
    muon_newton_schulz_5 as rust_muon_newton_schulz_5,
    pinn_pde_derivatives as rust_pinn_pde_derivatives, Adadelta, AdadeltaConfig, Adafactor,
    AdafactorConfig, Adagrad, AdagradConfig, Adam, AdamConfig, AdamW, AdamWConfig,
    CosineAnnealingWarmRestarts, CosineWarmupScheduler, DiffLevelId, DualTensor, ExponentialLR,
    ForwardDualGuard, GradAccumulator, GradScaler, GradStore, HvpLinearOperator, ImplicitIftSolver,
    Lbfgs, LbfgsConfig, LinearLR, Lion, LionConfig, LrScheduler, MultiStepLR, Muon, MuonConfig,
    NAdam, NAdamConfig, NeuralOdeAdjoint, NodeId, OneCycleLR, Optimizer, OptimizerStateDict,
    ParamGroup, PolynomialLR, RAdam, RAdamConfig, ReduceLROnPlateau, Rmsprop, RmspropConfig, Sgd,
    SgdConfig, StepLR, Tape, TrackedTensor, VerifiedGrads,
};
use synop_compute::{
    matmul as rust_matmul, ComputeContext, ComputeError, ComputeResult, DenseTensor, LossReduction,
};
use synop_dtype::{DomainScalarError, PositiveF32};
use synop_tensor::{LinearOperator, Tensor as L2Tensor};

use crate::firewall::{
    ffi_guard, map_compute_err, require_non_null, require_non_null_mut, require_slice,
    require_slice_mut, FfiResult, SynopStatus, SYNOP_ERR_COMPUTE, SYNOP_ERR_INVALID_ARG,
    SYNOP_ERR_NON_FINITE, SYNOP_ERR_NULL_POINTER, SYNOP_ERR_OUT_OF_DOMAIN, SYNOP_OK,
};
use crate::{cpu_ctx, SynopTensorHandle};

// ============================================================================
// Internal Helpers
// ============================================================================

#[inline]
fn map_domain_err(e: DomainScalarError) -> (SynopStatus, String) {
    match e {
        DomainScalarError::NonFinite(nf) => (SYNOP_ERR_NON_FINITE, format!("non-finite: {nf}")),
        DomainScalarError::OutOfDomain(msg) => (SYNOP_ERR_OUT_OF_DOMAIN, msg.to_string()),
    }
}

#[inline]
fn require_cstr<'a>(ptr: *const c_char, name: &str) -> FfiResult<&'a str> {
    let nn = NonNull::new(ptr as *mut c_char)
        .ok_or_else(|| (SYNOP_ERR_NULL_POINTER, format!("null C string pointer: {name}")))?;
    // SAFETY: `nn` was verified non-null above; caller guarantees a valid NUL-terminated C string
    // living for the duration of this FFI call.
    let cstr = unsafe { CStr::from_ptr(nn.as_ptr()) };
    cstr.to_str()
        .map_err(|e| (SYNOP_ERR_INVALID_ARG, format!("invalid UTF-8 in {name}: {e}")))
}

#[inline]
fn write_cstr_buf(
    s: &str,
    out_buf: *mut c_char,
    buf_cap: usize,
    out_len: *mut usize,
) -> FfiResult<()> {
    let bytes = s.as_bytes();
    if let Some(olen) = NonNull::new(out_len) {
        // SAFETY: `olen` is non-null and writable per C API contract.
        unsafe {
            *olen.as_ptr() = bytes.len();
        }
    }
    if out_buf.is_null() && buf_cap == 0 {
        if out_len.is_null() {
            return Err((
                SYNOP_ERR_NULL_POINTER,
                "both out_buf and out_len are null".to_string(),
            ));
        }
        return Ok(());
    }
    let dst = require_slice_mut(out_buf as *mut u8, buf_cap, "out_buf")?;
    if buf_cap < bytes.len() + 1 {
        return Err((
            SYNOP_ERR_INVALID_ARG,
            format!("out_buf too small: need {}, got {buf_cap}", bytes.len() + 1),
        ));
    }
    dst[..bytes.len()].copy_from_slice(bytes);
    dst[bytes.len()] = 0;
    Ok(())
}

#[inline]
fn parse_reduction_tag(tag: u32) -> FfiResult<LossReduction> {
    match tag {
        0 => Ok(LossReduction::Mean),
        1 => Ok(LossReduction::Sum),
        2 => Ok(LossReduction::None),
        other => Err((
            SYNOP_ERR_INVALID_ARG,
            format!("unknown reduction tag {other} (expected 0=Mean, 1=Sum, 2=None)"),
        )),
    }
}

fn collect_const_tensors(
    ptrs: *const *const SynopTensorHandle,
    count: usize,
    name: &str,
) -> FfiResult<Vec<DenseTensor>> {
    let slice = require_slice(ptrs, count, name)?;
    let mut out = Vec::with_capacity(count);
    for (i, &p) in slice.iter().enumerate() {
        let h = require_non_null(p, &format!("{name}[{i}]"))?;
        out.push(h.as_dense().clone());
    }
    Ok(out)
}

fn collect_mut_tensor_ptrs(
    ptrs: *const *mut SynopTensorHandle,
    count: usize,
    name: &str,
) -> FfiResult<(Vec<NonNull<SynopTensorHandle>>, Vec<DenseTensor>)> {
    let slice = require_slice(ptrs, count, name)?;
    let mut nns = Vec::with_capacity(count);
    let mut owned = Vec::with_capacity(count);
    for (i, &p) in slice.iter().enumerate() {
        let nn = NonNull::new(p)
            .ok_or_else(|| (SYNOP_ERR_NULL_POINTER, format!("null handle at {name}[{i}]")))?;
        if nns.contains(&nn) {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("aliased mutable tensor handle at {name}[{i}]"),
            ));
        }
        // SAFETY: `nn` is validated non-null and unique among all entries in `slice`.
        let cloned = unsafe { nn.as_ref().as_dense().clone() };
        nns.push(nn);
        owned.push(cloned);
    }
    Ok((nns, owned))
}

fn write_back_mut_tensors(
    nns: &[NonNull<SynopTensorHandle>],
    updated: Vec<DenseTensor>,
) {
    for (&nn, tensor) in nns.iter().zip(updated.into_iter()) {
        // SAFETY: Each `nn` was validated non-null and mutually distinct in `collect_mut_tensor_ptrs`.
        unsafe {
            *(*nn.as_ptr()).as_dense_mut() = tensor;
        }
    }
}

fn matvec_dense(
    ctx: &ComputeContext,
    mat: &DenseTensor,
    vec_or_mat: &DenseTensor,
) -> ComputeResult<DenseTensor> {
    if vec_or_mat.rank() == 1 {
        let n = vec_or_mat.dims()[0] as i64;
        let col = vec_or_mat.reshape(&[n, 1])?;
        let out = rust_matmul(ctx, mat, &col, false)?;
        let out_rows = out.dims()[0] as i64;
        out.reshape(&[out_rows])
    } else {
        rust_matmul(ctx, mat, vec_or_mat, false)
    }
}

// ============================================================================
// C99 Callback Function Pointer Types
// ============================================================================

/// C99 callback evaluating a `DualTensor -> DualTensor` function (`jvp`, `kth`, `pinn`, `hvp`).
/// The callback MUST write a newly allocated `SynopDualTensorHandle*` to `*out_dual` on `SYNOP_OK`;
/// Rust takes ownership and frees it automatically.
pub type SynopDualFn = extern "C" fn(
    dual_in: *const SynopDualTensorHandle,
    user_data: *mut c_void,
    out_dual: *mut *mut SynopDualTensorHandle,
) -> SynopStatus;

/// C99 callback evaluating L-BFGS `(loss, grad)` at `x[0..len]`.
pub type SynopLbfgsEvalFn = extern "C" fn(
    x: *const f64,
    len: usize,
    user_data: *mut c_void,
    out_loss: *mut f64,
    out_grad: *mut f64,
) -> SynopStatus;

/// C99 callback evaluating a unary tensor mapping `z -> g(z)` for fixed-point IFT.
/// On `SYNOP_OK`, `*out_tensor` MUST hold a newly allocated `SynopTensorHandle*` owned by Rust.
pub type SynopTensorUnaryFn = extern "C" fn(
    z: *const SynopTensorHandle,
    user_data: *mut c_void,
    out_tensor: *mut *mut SynopTensorHandle,
) -> SynopStatus;

/// C99 callback evaluating ODE dynamics `f(z, t) -> dz/dt`.
/// On `SYNOP_OK`, `*out_dz` MUST hold a newly allocated `SynopTensorHandle*` owned by Rust.
pub type SynopOdeDynamicsFn = extern "C" fn(
    z: *const SynopTensorHandle,
    t: f32,
    user_data: *mut c_void,
    out_dz: *mut *mut SynopTensorHandle,
) -> SynopStatus;

/// C99 callback evaluating ODE vector-Jacobian product `vjp(z, az, t) -> out_vjp`.
/// On `SYNOP_OK`, `*out_vjp` MUST hold a newly allocated `SynopTensorHandle*` owned by Rust.
pub type SynopOdeVjpFn = extern "C" fn(
    z: *const SynopTensorHandle,
    az: *const SynopTensorHandle,
    t: f32,
    user_data: *mut c_void,
    out_vjp: *mut *mut SynopTensorHandle,
) -> SynopStatus;

fn invoke_dual_c_callback(
    func: SynopDualFn,
    user_data: *mut c_void,
    dual: &DualTensor,
    err_slot: &RefCell<Option<(SynopStatus, String)>>,
    label: &'static str,
) -> ComputeResult<DualTensor> {
    if err_slot.borrow().is_some() {
        return Err(ComputeError::InvalidArgument(label));
    }
    let tmp = SynopDualTensorHandle {
        inner: dual.clone(),
    };
    let mut out_ptr: *mut SynopDualTensorHandle = core::ptr::null_mut();
    let st = func(&tmp as *const SynopDualTensorHandle, user_data, &mut out_ptr);
    if st != SYNOP_OK {
        *err_slot.borrow_mut() = Some((st, format!("{label} failed with status {st}")));
        return Err(ComputeError::InvalidArgument(label));
    }
    let Some(nn) = NonNull::new(out_ptr) else {
        *err_slot.borrow_mut() = Some((
            SYNOP_ERR_NULL_POINTER,
            format!("{label} returned null out_dual"),
        ));
        return Err(ComputeError::InvalidArgument(label));
    };
    // SAFETY: Per `SynopDualFn` contract, `nn` was allocated via `SynopDualTensorHandle::into_raw`
    // and ownership transfers to Rust here.
    let owned = unsafe { Box::from_raw(nn.as_ptr()) };
    Ok(owned.inner)
}

// ============================================================================
// Fixed-Layout C99 POD Structs
// ============================================================================

/// C99 POD loss + node handle returned by `Tape::*_loss` (`16` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopTapeLossNode {
    pub loss: f64,
    pub node_id: u32,
    pub _pad0: u32,
}

/// C99 POD configuration for `AdamW` (`24` bytes, `align(4)`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SynopAdamWConfig {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    pub amsgrad: u8,
    pub _pad0: [u8; 3],
}

/// C99 POD configuration for `Adam` (`24` bytes, `align(4)`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SynopAdamConfig {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    pub amsgrad: u8,
    pub _pad0: [u8; 3],
}

/// C99 POD configuration for `Sgd` (`16` bytes, `align(4)`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SynopSgdConfig {
    pub lr: f32,
    pub momentum: f32,
    pub weight_decay: f32,
    pub nesterov: u8,
    pub _pad0: [u8; 3],
}

/// C99 POD configuration for `Rmsprop` (`24` bytes, `align(4)`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SynopRmspropConfig {
    pub lr: f32,
    pub alpha: f32,
    pub eps: f32,
    pub weight_decay: f32,
    pub momentum: f32,
    pub centered: u8,
    pub _pad0: [u8; 3],
}

/// C99 POD configuration for `Adagrad` (`16` bytes, `align(4)`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SynopAdagradConfig {
    pub lr: f32,
    pub lr_decay: f32,
    pub weight_decay: f32,
    pub eps: f32,
}

/// C99 POD configuration for `Adadelta` (`16` bytes, `align(4)`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SynopAdadeltaConfig {
    pub lr: f32,
    pub rho: f32,
    pub eps: f32,
    pub weight_decay: f32,
}

/// C99 POD configuration for `NAdam` (`24` bytes, `align(4)`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SynopNAdamConfig {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    pub momentum_decay: f32,
}

/// C99 POD configuration for `RAdam` (`20` bytes, `align(4)`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SynopRAdamConfig {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
}

/// C99 POD configuration for `Lion` (`16` bytes, `align(4)`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SynopLionConfig {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub weight_decay: f32,
}

/// C99 POD configuration for `Adafactor` (`20` bytes, `align(4)`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SynopAdafactorConfig {
    pub lr: f32,
    pub decay_rate: f32,
    pub eps1: f32,
    pub clip_threshold: f32,
    pub weight_decay: f32,
}

/// C99 POD configuration for `Muon` (`24` bytes, `align(4)`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SynopMuonConfig {
    pub lr: f32,
    pub momentum: f32,
    pub weight_decay: f32,
    pub eps: f32,
    pub ns_steps: u32,
    pub nesterov: u8,
    pub match_rms_scale: u8,
    pub _pad0: [u8; 2],
}

/// C99 POD configuration for `Lbfgs` (`32` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SynopLbfgsConfig {
    pub lr: f64,
    pub c1_armijo: f64,
    pub tol_grad: f64,
    pub history_size: u32,
    pub max_line_search: u32,
}

/// C99 POD step diagnostics for `Lbfgs::step_closure` (`16` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopLbfgsStepResult {
    pub loss: f64,
    pub grad_norm: f64,
}

/// C99 POD diagnostics for `ImplicitIftSolver::solve_fixed_point` (`16` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopFixedPointInfo {
    pub residual: f64,
    pub iterations: u32,
    pub _pad0: u32,
}

/// C99 POD diagnostics for `ImplicitIftSolver::implicit_vjp` (`16` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopImplicitVjpInfo {
    pub residual: f64,
    pub gmres_iters: u32,
    pub _pad0: u32,
}

/// C99 POD Layer 3a autograd capability catalog (`24` bytes, `align(4)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopAutogradRuntimeCatalog {
    pub exported_symbol_count: u32,
    pub optimizer_count: u32,
    pub scheduler_count: u32,
    pub max_forward_dual_nesting: u32,
    pub forward_dual_guard_bytes: u32,
    pub diff_level_id_bytes: u32,
}

const _: () = {
    assert!(core::mem::size_of::<SynopTapeLossNode>() == 16);
    assert!(!core::mem::needs_drop::<SynopTapeLossNode>());
    assert!(core::mem::size_of::<SynopAdamWConfig>() == 24);
    assert!(!core::mem::needs_drop::<SynopAdamWConfig>());
    assert!(core::mem::size_of::<SynopAdamConfig>() == 24);
    assert!(!core::mem::needs_drop::<SynopAdamConfig>());
    assert!(core::mem::size_of::<SynopSgdConfig>() == 16);
    assert!(!core::mem::needs_drop::<SynopSgdConfig>());
    assert!(core::mem::size_of::<SynopRmspropConfig>() == 24);
    assert!(!core::mem::needs_drop::<SynopRmspropConfig>());
    assert!(core::mem::size_of::<SynopAdagradConfig>() == 16);
    assert!(!core::mem::needs_drop::<SynopAdagradConfig>());
    assert!(core::mem::size_of::<SynopAdadeltaConfig>() == 16);
    assert!(!core::mem::needs_drop::<SynopAdadeltaConfig>());
    assert!(core::mem::size_of::<SynopNAdamConfig>() == 24);
    assert!(!core::mem::needs_drop::<SynopNAdamConfig>());
    assert!(core::mem::size_of::<SynopRAdamConfig>() == 20);
    assert!(!core::mem::needs_drop::<SynopRAdamConfig>());
    assert!(core::mem::size_of::<SynopLionConfig>() == 16);
    assert!(!core::mem::needs_drop::<SynopLionConfig>());
    assert!(core::mem::size_of::<SynopAdafactorConfig>() == 20);
    assert!(!core::mem::needs_drop::<SynopAdafactorConfig>());
    assert!(core::mem::size_of::<SynopMuonConfig>() == 24);
    assert!(!core::mem::needs_drop::<SynopMuonConfig>());
    assert!(core::mem::size_of::<SynopLbfgsConfig>() == 32);
    assert!(!core::mem::needs_drop::<SynopLbfgsConfig>());
    assert!(core::mem::size_of::<SynopLbfgsStepResult>() == 16);
    assert!(!core::mem::needs_drop::<SynopLbfgsStepResult>());
    assert!(core::mem::size_of::<SynopFixedPointInfo>() == 16);
    assert!(!core::mem::needs_drop::<SynopFixedPointInfo>());
    assert!(core::mem::size_of::<SynopImplicitVjpInfo>() == 16);
    assert!(!core::mem::needs_drop::<SynopImplicitVjpInfo>());
    assert!(core::mem::size_of::<SynopAutogradRuntimeCatalog>() == 24);
    assert!(!core::mem::needs_drop::<SynopAutogradRuntimeCatalog>());
};

// ============================================================================
// Opaque 8-Byte RAII Handles
// ============================================================================

/// Opaque 8-byte C handle owning a reverse-mode `synop_autograd::Tape`.
pub struct SynopTapeHandle {
    inner: Tape,
}

impl SynopTapeHandle {
    fn into_raw(inner: Tape) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

/// Opaque 8-byte C handle owning a `synop_autograd::TrackedTensor`.
pub struct SynopTrackedTensorHandle {
    inner: TrackedTensor,
}

impl SynopTrackedTensorHandle {
    fn into_raw(inner: TrackedTensor) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

/// Opaque 8-byte C handle owning a `synop_autograd::GradStore`.
pub struct SynopGradStoreHandle {
    inner: GradStore,
}

impl SynopGradStoreHandle {
    fn into_raw(inner: GradStore) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

/// Opaque 8-byte C handle owning a `synop_autograd::ParamGroup`.
pub struct SynopParamGroupHandle {
    inner: ParamGroup,
}

impl SynopParamGroupHandle {
    fn into_raw(inner: ParamGroup) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

/// Opaque 8-byte C handle owning a `synop_autograd::OptimizerStateDict`.
pub struct SynopOptimizerStateDictHandle {
    inner: OptimizerStateDict,
}

impl SynopOptimizerStateDictHandle {
    fn into_raw(inner: OptimizerStateDict) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

enum OptimizerInner {
    AdamW(AdamW),
    Adam(Adam),
    Sgd(Sgd),
    Rmsprop(Rmsprop),
    Adagrad(Adagrad),
    Adadelta(Adadelta),
    NAdam(NAdam),
    RAdam(RAdam),
    Lion(Lion),
    Adafactor(Adafactor),
}

impl Optimizer for OptimizerInner {
    fn step(
        &mut self,
        params: &mut [&mut DenseTensor],
        grads: &[&DenseTensor],
    ) -> ComputeResult<()> {
        match self {
            Self::AdamW(o) => o.step(params, grads),
            Self::Adam(o) => o.step(params, grads),
            Self::Sgd(o) => o.step(params, grads),
            Self::Rmsprop(o) => o.step(params, grads),
            Self::Adagrad(o) => o.step(params, grads),
            Self::Adadelta(o) => o.step(params, grads),
            Self::NAdam(o) => o.step(params, grads),
            Self::RAdam(o) => o.step(params, grads),
            Self::Lion(o) => o.step(params, grads),
            Self::Adafactor(o) => o.step(params, grads),
        }
    }

    fn lr(&self) -> f32 {
        match self {
            Self::AdamW(o) => o.lr(),
            Self::Adam(o) => o.lr(),
            Self::Sgd(o) => o.lr(),
            Self::Rmsprop(o) => o.lr(),
            Self::Adagrad(o) => o.lr(),
            Self::Adadelta(o) => o.lr(),
            Self::NAdam(o) => o.lr(),
            Self::RAdam(o) => o.lr(),
            Self::Lion(o) => o.lr(),
            Self::Adafactor(o) => o.lr(),
        }
    }

    fn set_lr(&mut self, lr: f32) {
        match self {
            Self::AdamW(o) => o.set_lr(lr),
            Self::Adam(o) => o.set_lr(lr),
            Self::Sgd(o) => o.set_lr(lr),
            Self::Rmsprop(o) => o.set_lr(lr),
            Self::Adagrad(o) => o.set_lr(lr),
            Self::Adadelta(o) => o.set_lr(lr),
            Self::NAdam(o) => o.set_lr(lr),
            Self::RAdam(o) => o.set_lr(lr),
            Self::Lion(o) => o.set_lr(lr),
            Self::Adafactor(o) => o.set_lr(lr),
        }
    }

    fn state_dict(&self) -> ComputeResult<OptimizerStateDict> {
        match self {
            Self::AdamW(o) => o.state_dict(),
            Self::Adam(o) => o.state_dict(),
            Self::Sgd(o) => o.state_dict(),
            Self::Rmsprop(o) => o.state_dict(),
            Self::Adagrad(o) => o.state_dict(),
            Self::Adadelta(o) => o.state_dict(),
            Self::NAdam(o) => o.state_dict(),
            Self::RAdam(o) => o.state_dict(),
            Self::Lion(o) => o.state_dict(),
            Self::Adafactor(o) => o.state_dict(),
        }
    }

    fn load_state_dict(&mut self, state: &OptimizerStateDict) -> ComputeResult<()> {
        match self {
            Self::AdamW(o) => o.load_state_dict(state),
            Self::Adam(o) => o.load_state_dict(state),
            Self::Sgd(o) => o.load_state_dict(state),
            Self::Rmsprop(o) => o.load_state_dict(state),
            Self::Adagrad(o) => o.load_state_dict(state),
            Self::Adadelta(o) => o.load_state_dict(state),
            Self::NAdam(o) => o.load_state_dict(state),
            Self::RAdam(o) => o.load_state_dict(state),
            Self::Lion(o) => o.load_state_dict(state),
            Self::Adafactor(o) => o.load_state_dict(state),
        }
    }
}

/// Opaque 8-byte C handle owning any of the 10 fused `synop_autograd::Optimizer` implementations.
pub struct SynopOptimizerHandle {
    inner: OptimizerInner,
}

impl SynopOptimizerHandle {
    fn into_raw(inner: OptimizerInner) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

/// Opaque 8-byte C handle owning a `synop_autograd::Muon` optimizer.
pub struct SynopMuonHandle {
    inner: Muon,
}

impl SynopMuonHandle {
    fn into_raw(inner: Muon) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

/// Opaque 8-byte C handle owning a `synop_autograd::Lbfgs` optimizer.
pub struct SynopLbfgsHandle {
    inner: Lbfgs,
}

impl SynopLbfgsHandle {
    fn into_raw(inner: Lbfgs) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

/// Opaque 8-byte C handle owning a `synop_autograd::GradScaler`.
pub struct SynopGradScalerHandle {
    inner: GradScaler,
}

impl SynopGradScalerHandle {
    fn into_raw(inner: GradScaler) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

/// Opaque 8-byte C handle owning a `synop_autograd::GradAccumulator`.
pub struct SynopGradAccumulatorHandle {
    inner: GradAccumulator,
    tensor_count: usize,
}

impl SynopGradAccumulatorHandle {
    fn into_raw(inner: GradAccumulator) -> *mut Self {
        Box::into_raw(Box::new(Self {
            inner,
            tensor_count: 0,
        }))
    }
}

/// Opaque 8-byte C handle owning a `synop_autograd::ReduceLROnPlateau` scheduler.
pub struct SynopReduceLrOnPlateauHandle {
    inner: ReduceLROnPlateau,
}

impl SynopReduceLrOnPlateauHandle {
    fn into_raw(inner: ReduceLROnPlateau) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

/// Opaque 8-byte C handle owning a `synop_autograd::DualTensor`.
pub struct SynopDualTensorHandle {
    inner: DualTensor,
}

impl SynopDualTensorHandle {
    fn into_raw(inner: DualTensor) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

/// Opaque 8-byte C handle owning a thread-local `synop_autograd::ForwardDualGuard` scope token.
pub struct SynopForwardDualGuardHandle {
    inner: ForwardDualGuard,
}

impl SynopForwardDualGuardHandle {
    fn into_raw(inner: ForwardDualGuard) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

/// Opaque 8-byte C handle owning a `synop_autograd::ImplicitIftSolver`.
pub struct SynopImplicitIftSolverHandle {
    inner: ImplicitIftSolver,
}

impl SynopImplicitIftSolverHandle {
    fn into_raw(inner: ImplicitIftSolver) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

/// Opaque 8-byte C handle owning a `synop_autograd::NeuralOdeAdjoint`.
pub struct SynopNeuralOdeAdjointHandle {
    inner: NeuralOdeAdjoint,
}

impl SynopNeuralOdeAdjointHandle {
    fn into_raw(inner: NeuralOdeAdjoint) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

// ============================================================================
// 1. Reverse-Mode Autograd Tape, TrackedTensor & GradStore
// ============================================================================

/// Frees a `SynopTrackedTensorHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_autograd_tracked_free(handle: *mut SynopTrackedTensorHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `SynopTrackedTensorHandle::into_raw` and is freed at most once.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

/// Queries the tape `NodeId` of a tracked tensor.
#[no_mangle]
pub extern "C" fn synop_autograd_tracked_id(
    handle: *const SynopTrackedTensorHandle,
    out_id: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_id, "out_id")?;
        *out = h.inner.id().0 as u32;
        Ok(())
    })
}

/// Queries whether a tracked tensor requires gradients.
#[no_mangle]
pub extern "C" fn synop_autograd_tracked_requires_grad(
    handle: *const SynopTrackedTensorHandle,
    out_req: *mut bool,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_req, "out_req")?;
        *out = h.inner.requires_grad();
        Ok(())
    })
}

/// Clones the underlying `DenseTensor` of a tracked tensor into a new `SynopTensorHandle`.
#[no_mangle]
pub extern "C" fn synop_autograd_tracked_tensor(
    handle: *const SynopTrackedTensorHandle,
    out_tensor: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out_slot = require_non_null_mut(out_tensor, "out_tensor")?;
        *out_slot = SynopTensorHandle::into_raw(h.inner.data().clone());
        Ok(())
    })
}

/// Frees a `SynopGradStoreHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_autograd_grad_store_free(handle: *mut SynopGradStoreHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `SynopGradStoreHandle::into_raw` and is freed at most once.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

/// Looks up the gradient for `tracked`; sets `*out_found = true` and `*out_grad` if present.
#[no_mangle]
pub extern "C" fn synop_autograd_grad_store_get(
    store: *const SynopGradStoreHandle,
    tracked: *const SynopTrackedTensorHandle,
    out_grad: *mut *mut SynopTensorHandle,
    out_found: *mut bool,
) -> SynopStatus {
    ffi_guard(|| {
        let s = require_non_null(store, "store")?;
        let t = require_non_null(tracked, "tracked")?;
        let out_slot = require_non_null_mut(out_grad, "out_grad")?;
        let found_slot = require_non_null_mut(out_found, "out_found")?;
        match s.inner.get(&t.inner) {
            Some(g) => {
                *out_slot = SynopTensorHandle::into_raw(g.clone());
                *found_slot = true;
            }
            None => {
                *out_slot = core::ptr::null_mut();
                *found_slot = false;
            }
        }
        Ok(())
    })
}

/// Looks up the gradient by raw `NodeId`; sets `*out_found = true` and `*out_grad` if present.
#[no_mangle]
pub extern "C" fn synop_autograd_grad_store_get_by_id(
    store: *const SynopGradStoreHandle,
    node_id: u32,
    out_grad: *mut *mut SynopTensorHandle,
    out_found: *mut bool,
) -> SynopStatus {
    ffi_guard(|| {
        let s = require_non_null(store, "store")?;
        let out_slot = require_non_null_mut(out_grad, "out_grad")?;
        let found_slot = require_non_null_mut(out_found, "out_found")?;
        match s.inner.get_by_id(NodeId(node_id as usize)) {
            Some(g) => {
                *out_slot = SynopTensorHandle::into_raw(g.clone());
                *found_slot = true;
            }
            None => {
                *out_slot = core::ptr::null_mut();
                *found_slot = false;
            }
        }
        Ok(())
    })
}

/// Creates a new reverse-mode `Tape` bound to the shared CPU compute context.
#[no_mangle]
pub extern "C" fn synop_autograd_tape_new(out_handle: *mut *mut SynopTapeHandle) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        *out_slot = SynopTapeHandle::into_raw(Tape::new(ctx));
        Ok(())
    })
}

/// Frees a `SynopTapeHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_autograd_tape_free(handle: *mut SynopTapeHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `SynopTapeHandle::into_raw` and is freed at most once.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

/// Registers a leaf tensor on the tape.
#[no_mangle]
pub extern "C" fn synop_autograd_tape_leaf(
    tape: *mut SynopTapeHandle,
    tensor: *const SynopTensorHandle,
    requires_grad: bool,
    out_tracked: *mut *mut SynopTrackedTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let t = require_non_null_mut(tape, "tape")?;
        let h = require_non_null(tensor, "tensor")?;
        let out_slot = require_non_null_mut(out_tracked, "out_tracked")?;
        let tr = t.inner.leaf(h.as_dense().clone(), requires_grad);
        *out_slot = SynopTrackedTensorHandle::into_raw(tr);
        Ok(())
    })
}

macro_rules! tape_binary_op {
    ($fn_name:ident, $method:ident) => {
        #[no_mangle]
        pub extern "C" fn $fn_name(
            tape: *mut SynopTapeHandle,
            a: *const SynopTrackedTensorHandle,
            b: *const SynopTrackedTensorHandle,
            out_tracked: *mut *mut SynopTrackedTensorHandle,
        ) -> SynopStatus {
            ffi_guard(|| {
                let t = require_non_null_mut(tape, "tape")?;
                let ha = require_non_null(a, "a")?;
                let hb = require_non_null(b, "b")?;
                let out_slot = require_non_null_mut(out_tracked, "out_tracked")?;
                let res = t.inner.$method(&ha.inner, &hb.inner).map_err(map_compute_err)?;
                *out_slot = SynopTrackedTensorHandle::into_raw(res);
                Ok(())
            })
        }
    };
}

macro_rules! tape_unary_op {
    ($fn_name:ident, $method:ident) => {
        #[no_mangle]
        pub extern "C" fn $fn_name(
            tape: *mut SynopTapeHandle,
            x: *const SynopTrackedTensorHandle,
            out_tracked: *mut *mut SynopTrackedTensorHandle,
        ) -> SynopStatus {
            ffi_guard(|| {
                let t = require_non_null_mut(tape, "tape")?;
                let hx = require_non_null(x, "x")?;
                let out_slot = require_non_null_mut(out_tracked, "out_tracked")?;
                let res = t.inner.$method(&hx.inner).map_err(map_compute_err)?;
                *out_slot = SynopTrackedTensorHandle::into_raw(res);
                Ok(())
            })
        }
    };
}

tape_binary_op!(synop_autograd_tape_add, add);
tape_binary_op!(synop_autograd_tape_sub, sub);
tape_binary_op!(synop_autograd_tape_mul, mul);
tape_binary_op!(synop_autograd_tape_div, div);
tape_binary_op!(synop_autograd_tape_swiglu, swiglu);

tape_unary_op!(synop_autograd_tape_softmax, softmax);
tape_unary_op!(synop_autograd_tape_log_softmax, log_softmax);
tape_unary_op!(synop_autograd_tape_relu, relu);
tape_unary_op!(synop_autograd_tape_gelu, gelu);
tape_unary_op!(synop_autograd_tape_silu, silu);
tape_unary_op!(synop_autograd_tape_sigmoid, sigmoid);
tape_unary_op!(synop_autograd_tape_tanh, tanh);
tape_unary_op!(synop_autograd_tape_exp, exp);
tape_unary_op!(synop_autograd_tape_log, log);
tape_unary_op!(synop_autograd_tape_sqrt, sqrt);
tape_unary_op!(synop_autograd_tape_abs, abs);
tape_unary_op!(synop_autograd_tape_neg, neg);
tape_unary_op!(synop_autograd_tape_sin, sin);
tape_unary_op!(synop_autograd_tape_cos, cos);

#[no_mangle]
pub extern "C" fn synop_autograd_tape_scale(
    tape: *mut SynopTapeHandle,
    x: *const SynopTrackedTensorHandle,
    factor: f32,
    out_tracked: *mut *mut SynopTrackedTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let t = require_non_null_mut(tape, "tape")?;
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_tracked, "out_tracked")?;
        let res = t.inner.scale(&hx.inner, factor).map_err(map_compute_err)?;
        *out_slot = SynopTrackedTensorHandle::into_raw(res);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_tape_matmul(
    tape: *mut SynopTapeHandle,
    a: *const SynopTrackedTensorHandle,
    b: *const SynopTrackedTensorHandle,
    transpose_b: bool,
    out_tracked: *mut *mut SynopTrackedTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let t = require_non_null_mut(tape, "tape")?;
        let ha = require_non_null(a, "a")?;
        let hb = require_non_null(b, "b")?;
        let out_slot = require_non_null_mut(out_tracked, "out_tracked")?;
        let res = t
            .inner
            .matmul(&ha.inner, &hb.inner, transpose_b)
            .map_err(map_compute_err)?;
        *out_slot = SynopTrackedTensorHandle::into_raw(res);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_tape_add_bias(
    tape: *mut SynopTapeHandle,
    x: *const SynopTrackedTensorHandle,
    bias: *const SynopTrackedTensorHandle,
    axis: usize,
    out_tracked: *mut *mut SynopTrackedTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let t = require_non_null_mut(tape, "tape")?;
        let hx = require_non_null(x, "x")?;
        let hb = require_non_null(bias, "bias")?;
        let out_slot = require_non_null_mut(out_tracked, "out_tracked")?;
        let res = t
            .inner
            .add_bias(&hx.inner, &hb.inner, axis)
            .map_err(map_compute_err)?;
        *out_slot = SynopTrackedTensorHandle::into_raw(res);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_tape_reshape(
    tape: *mut SynopTapeHandle,
    x: *const SynopTrackedTensorHandle,
    dims: *const i64,
    rank: usize,
    out_tracked: *mut *mut SynopTrackedTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let t = require_non_null_mut(tape, "tape")?;
        let hx = require_non_null(x, "x")?;
        let dims_s = require_slice(dims, rank, "dims")?;
        let out_slot = require_non_null_mut(out_tracked, "out_tracked")?;
        let res = t.inner.reshape(&hx.inner, dims_s).map_err(map_compute_err)?;
        *out_slot = SynopTrackedTensorHandle::into_raw(res);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_tape_permute(
    tape: *mut SynopTapeHandle,
    x: *const SynopTrackedTensorHandle,
    perm: *const usize,
    rank: usize,
    out_tracked: *mut *mut SynopTrackedTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let t = require_non_null_mut(tape, "tape")?;
        let hx = require_non_null(x, "x")?;
        let perm_s = require_slice(perm, rank, "perm")?;
        let out_slot = require_non_null_mut(out_tracked, "out_tracked")?;
        let res = t.inner.permute(&hx.inner, perm_s).map_err(map_compute_err)?;
        *out_slot = SynopTrackedTensorHandle::into_raw(res);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_tape_cat(
    tape: *mut SynopTapeHandle,
    tensors: *const *const SynopTrackedTensorHandle,
    count: usize,
    dim: usize,
    out_tracked: *mut *mut SynopTrackedTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let t = require_non_null_mut(tape, "tape")?;
        let ptrs = require_slice(tensors, count, "tensors")?;
        let out_slot = require_non_null_mut(out_tracked, "out_tracked")?;
        let mut refs = Vec::with_capacity(count);
        for (i, &p) in ptrs.iter().enumerate() {
            let h = require_non_null(p, &format!("tensors[{i}]"))?;
            refs.push(&h.inner);
        }
        let res = t.inner.cat(&refs, dim).map_err(map_compute_err)?;
        *out_slot = SynopTrackedTensorHandle::into_raw(res);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_tape_stack(
    tape: *mut SynopTapeHandle,
    tensors: *const *const SynopTrackedTensorHandle,
    count: usize,
    dim: usize,
    out_tracked: *mut *mut SynopTrackedTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let t = require_non_null_mut(tape, "tape")?;
        let ptrs = require_slice(tensors, count, "tensors")?;
        let out_slot = require_non_null_mut(out_tracked, "out_tracked")?;
        let mut refs = Vec::with_capacity(count);
        for (i, &p) in ptrs.iter().enumerate() {
            let h = require_non_null(p, &format!("tensors[{i}]"))?;
            refs.push(&h.inner);
        }
        let res = t.inner.stack(&refs, dim).map_err(map_compute_err)?;
        *out_slot = SynopTrackedTensorHandle::into_raw(res);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_tape_sum_dim(
    tape: *mut SynopTapeHandle,
    x: *const SynopTrackedTensorHandle,
    dim: usize,
    keepdim: bool,
    out_tracked: *mut *mut SynopTrackedTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let t = require_non_null_mut(tape, "tape")?;
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_tracked, "out_tracked")?;
        let res = t
            .inner
            .sum_dim(&hx.inner, dim, keepdim)
            .map_err(map_compute_err)?;
        *out_slot = SynopTrackedTensorHandle::into_raw(res);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_tape_mean_dim(
    tape: *mut SynopTapeHandle,
    x: *const SynopTrackedTensorHandle,
    dim: usize,
    keepdim: bool,
    out_tracked: *mut *mut SynopTrackedTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let t = require_non_null_mut(tape, "tape")?;
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_tracked, "out_tracked")?;
        let res = t
            .inner
            .mean_dim(&hx.inner, dim, keepdim)
            .map_err(map_compute_err)?;
        *out_slot = SynopTrackedTensorHandle::into_raw(res);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_tape_rmsnorm(
    tape: *mut SynopTapeHandle,
    x: *const SynopTrackedTensorHandle,
    w: *const SynopTrackedTensorHandle,
    eps: f32,
    out_tracked: *mut *mut SynopTrackedTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let t = require_non_null_mut(tape, "tape")?;
        let hx = require_non_null(x, "x")?;
        let hw = require_non_null(w, "w")?;
        let out_slot = require_non_null_mut(out_tracked, "out_tracked")?;
        let res = t
            .inner
            .rmsnorm(&hx.inner, &hw.inner, eps)
            .map_err(map_compute_err)?;
        *out_slot = SynopTrackedTensorHandle::into_raw(res);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_tape_layernorm(
    tape: *mut SynopTapeHandle,
    x: *const SynopTrackedTensorHandle,
    gamma: *const SynopTrackedTensorHandle,
    beta: *const SynopTrackedTensorHandle,
    eps: f32,
    out_tracked: *mut *mut SynopTrackedTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let t = require_non_null_mut(tape, "tape")?;
        let hx = require_non_null(x, "x")?;
        let hg = require_non_null(gamma, "gamma")?;
        let hb = require_non_null(beta, "beta")?;
        let out_slot = require_non_null_mut(out_tracked, "out_tracked")?;
        let res = t
            .inner
            .layernorm(&hx.inner, &hg.inner, &hb.inner, eps)
            .map_err(map_compute_err)?;
        *out_slot = SynopTrackedTensorHandle::into_raw(res);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_tape_groupnorm(
    tape: *mut SynopTapeHandle,
    x: *const SynopTrackedTensorHandle,
    gamma: *const SynopTrackedTensorHandle,
    beta: *const SynopTrackedTensorHandle,
    num_groups: usize,
    eps: f32,
    out_tracked: *mut *mut SynopTrackedTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let t = require_non_null_mut(tape, "tape")?;
        let hx = require_non_null(x, "x")?;
        let hg = require_non_null(gamma, "gamma")?;
        let hb = require_non_null(beta, "beta")?;
        let out_slot = require_non_null_mut(out_tracked, "out_tracked")?;
        let res = t
            .inner
            .groupnorm(&hx.inner, &hg.inner, &hb.inner, num_groups, eps)
            .map_err(map_compute_err)?;
        *out_slot = SynopTrackedTensorHandle::into_raw(res);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_tape_sdpa(
    tape: *mut SynopTapeHandle,
    q: *const SynopTrackedTensorHandle,
    k: *const SynopTrackedTensorHandle,
    v: *const SynopTrackedTensorHandle,
    is_causal: bool,
    out_tracked: *mut *mut SynopTrackedTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let t = require_non_null_mut(tape, "tape")?;
        let hq = require_non_null(q, "q")?;
        let hk = require_non_null(k, "k")?;
        let hv = require_non_null(v, "v")?;
        let out_slot = require_non_null_mut(out_tracked, "out_tracked")?;
        let res = t
            .inner
            .sdpa(&hq.inner, &hk.inner, &hv.inner, is_causal)
            .map_err(map_compute_err)?;
        *out_slot = SynopTrackedTensorHandle::into_raw(res);
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_autograd_tape_conv1d(
    tape: *mut SynopTapeHandle,
    x: *const SynopTrackedTensorHandle,
    w: *const SynopTrackedTensorHandle,
    bias: *const SynopTrackedTensorHandle,
    stride: usize,
    padding: usize,
    dilation: usize,
    groups: usize,
    out_tracked: *mut *mut SynopTrackedTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let t = require_non_null_mut(tape, "tape")?;
        let hx = require_non_null(x, "x")?;
        let hw = require_non_null(w, "w")?;
        let bias_opt = if bias.is_null() {
            None
        } else {
            Some(&require_non_null(bias, "bias")?.inner)
        };
        let out_slot = require_non_null_mut(out_tracked, "out_tracked")?;
        let res = t
            .inner
            .conv1d(&hx.inner, &hw.inner, bias_opt, stride, padding, dilation, groups)
            .map_err(map_compute_err)?;
        *out_slot = SynopTrackedTensorHandle::into_raw(res);
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_autograd_tape_conv2d(
    tape: *mut SynopTapeHandle,
    x: *const SynopTrackedTensorHandle,
    w: *const SynopTrackedTensorHandle,
    bias: *const SynopTrackedTensorHandle,
    stride_h: usize,
    stride_w: usize,
    pad_h: usize,
    pad_w: usize,
    dil_h: usize,
    dil_w: usize,
    groups: usize,
    out_tracked: *mut *mut SynopTrackedTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let t = require_non_null_mut(tape, "tape")?;
        let hx = require_non_null(x, "x")?;
        let hw = require_non_null(w, "w")?;
        let bias_opt = if bias.is_null() {
            None
        } else {
            Some(&require_non_null(bias, "bias")?.inner)
        };
        let out_slot = require_non_null_mut(out_tracked, "out_tracked")?;
        let res = t
            .inner
            .conv2d(
                &hx.inner,
                &hw.inner,
                bias_opt,
                [stride_h, stride_w],
                [pad_h, pad_w],
                [dil_h, dil_w],
                groups,
            )
            .map_err(map_compute_err)?;
        *out_slot = SynopTrackedTensorHandle::into_raw(res);
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_autograd_tape_max_pool2d(
    tape: *mut SynopTapeHandle,
    x: *const SynopTrackedTensorHandle,
    kernel_h: usize,
    kernel_w: usize,
    stride_h: usize,
    stride_w: usize,
    pad_h: usize,
    pad_w: usize,
    out_tracked: *mut *mut SynopTrackedTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let t = require_non_null_mut(tape, "tape")?;
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_tracked, "out_tracked")?;
        let res = t
            .inner
            .max_pool2d(&hx.inner, [kernel_h, kernel_w], [stride_h, stride_w], [pad_h, pad_w])
            .map_err(map_compute_err)?;
        *out_slot = SynopTrackedTensorHandle::into_raw(res);
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_autograd_tape_avg_pool2d(
    tape: *mut SynopTapeHandle,
    x: *const SynopTrackedTensorHandle,
    kernel_h: usize,
    kernel_w: usize,
    stride_h: usize,
    stride_w: usize,
    pad_h: usize,
    pad_w: usize,
    out_tracked: *mut *mut SynopTrackedTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let t = require_non_null_mut(tape, "tape")?;
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_tracked, "out_tracked")?;
        let res = t
            .inner
            .avg_pool2d(&hx.inner, [kernel_h, kernel_w], [stride_h, stride_w], [pad_h, pad_w])
            .map_err(map_compute_err)?;
        *out_slot = SynopTrackedTensorHandle::into_raw(res);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_tape_adaptive_avg_pool2d(
    tape: *mut SynopTapeHandle,
    x: *const SynopTrackedTensorHandle,
    out_h: usize,
    out_w: usize,
    out_tracked: *mut *mut SynopTrackedTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let t = require_non_null_mut(tape, "tape")?;
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_tracked, "out_tracked")?;
        let res = t
            .inner
            .adaptive_avg_pool2d(&hx.inner, [out_h, out_w])
            .map_err(map_compute_err)?;
        *out_slot = SynopTrackedTensorHandle::into_raw(res);
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_autograd_tape_lif_step(
    tape: *mut SynopTapeHandle,
    x: *const SynopTrackedTensorHandle,
    v_prev: *const SynopTrackedTensorHandle,
    beta: f32,
    threshold: f32,
    surrogate_alpha: f32,
    out_spikes: *mut *mut SynopTrackedTensorHandle,
    out_v_next: *mut *mut SynopTrackedTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let t = require_non_null_mut(tape, "tape")?;
        let hx = require_non_null(x, "x")?;
        let hv = require_non_null(v_prev, "v_prev")?;
        let out_s = require_non_null_mut(out_spikes, "out_spikes")?;
        let out_v = require_non_null_mut(out_v_next, "out_v_next")?;
        let (spikes, v_next) = t
            .inner
            .lif_step(&hx.inner, &hv.inner, beta, threshold, surrogate_alpha)
            .map_err(map_compute_err)?;
        *out_s = SynopTrackedTensorHandle::into_raw(spikes);
        *out_v = SynopTrackedTensorHandle::into_raw(v_next);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_tape_ssm_scan(
    tape: *mut SynopTapeHandle,
    x: *const SynopTrackedTensorHandle,
    a: *const SynopTrackedTensorHandle,
    b_in: *const SynopTrackedTensorHandle,
    c_out: *const SynopTrackedTensorHandle,
    out_tracked: *mut *mut SynopTrackedTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let t = require_non_null_mut(tape, "tape")?;
        let hx = require_non_null(x, "x")?;
        let ha = require_non_null(a, "a")?;
        let hb = require_non_null(b_in, "b_in")?;
        let hc = require_non_null(c_out, "c_out")?;
        let out_slot = require_non_null_mut(out_tracked, "out_tracked")?;
        let res = t
            .inner
            .ssm_scan(&hx.inner, &ha.inner, &hb.inner, &hc.inner)
            .map_err(map_compute_err)?;
        *out_slot = SynopTrackedTensorHandle::into_raw(res);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_tape_dropout(
    tape: *mut SynopTapeHandle,
    x: *const SynopTrackedTensorHandle,
    p: f32,
    seed: u64,
    out_tracked: *mut *mut SynopTrackedTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let t = require_non_null_mut(tape, "tape")?;
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_tracked, "out_tracked")?;
        let res = t
            .inner
            .dropout(&hx.inner, p, seed)
            .map_err(map_compute_err)?;
        *out_slot = SynopTrackedTensorHandle::into_raw(res);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_tape_pow_scalar(
    tape: *mut SynopTapeHandle,
    x: *const SynopTrackedTensorHandle,
    p: f32,
    out_tracked: *mut *mut SynopTrackedTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let t = require_non_null_mut(tape, "tape")?;
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_tracked, "out_tracked")?;
        let res = t.inner.pow_scalar(&hx.inner, p).map_err(map_compute_err)?;
        *out_slot = SynopTrackedTensorHandle::into_raw(res);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_tape_clamp(
    tape: *mut SynopTapeHandle,
    x: *const SynopTrackedTensorHandle,
    lo: f32,
    hi: f32,
    out_tracked: *mut *mut SynopTrackedTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let t = require_non_null_mut(tape, "tape")?;
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_tracked, "out_tracked")?;
        let res = t.inner.clamp(&hx.inner, lo, hi).map_err(map_compute_err)?;
        *out_slot = SynopTrackedTensorHandle::into_raw(res);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_tape_cross_entropy_loss(
    tape: *mut SynopTapeHandle,
    logits: *const SynopTrackedTensorHandle,
    targets: *const SynopTensorHandle,
    out: *mut SynopTapeLossNode,
) -> SynopStatus {
    ffi_guard(|| {
        let t = require_non_null_mut(tape, "tape")?;
        let hl = require_non_null(logits, "logits")?;
        let ht = require_non_null(targets, "targets")?;
        let out_ref = require_non_null_mut(out, "out")?;
        let (loss, id) = t
            .inner
            .cross_entropy_loss(&hl.inner, ht.as_dense())
            .map_err(map_compute_err)?;
        *out_ref = SynopTapeLossNode {
            loss: loss as f64,
            node_id: id.0 as u32,
            _pad0: 0,
        };
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_tape_nll_loss(
    tape: *mut SynopTapeHandle,
    log_probs: *const SynopTrackedTensorHandle,
    targets: *const SynopTensorHandle,
    has_ignore_index: bool,
    ignore_index: u32,
    reduction: u32,
    out: *mut SynopTapeLossNode,
) -> SynopStatus {
    ffi_guard(|| {
        let t = require_non_null_mut(tape, "tape")?;
        let hl = require_non_null(log_probs, "log_probs")?;
        let ht = require_non_null(targets, "targets")?;
        let out_ref = require_non_null_mut(out, "out")?;
        let red = parse_reduction_tag(reduction)?;
        let ign = if has_ignore_index {
            Some(ignore_index)
        } else {
            None
        };
        let (loss, id) = t
            .inner
            .nll_loss(&hl.inner, ht.as_dense(), ign, red)
            .map_err(map_compute_err)?;
        *out_ref = SynopTapeLossNode {
            loss: loss as f64,
            node_id: id.0 as u32,
            _pad0: 0,
        };
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_tape_mse_loss(
    tape: *mut SynopTapeHandle,
    pred: *const SynopTrackedTensorHandle,
    target: *const SynopTensorHandle,
    out: *mut SynopTapeLossNode,
) -> SynopStatus {
    ffi_guard(|| {
        let t = require_non_null_mut(tape, "tape")?;
        let hp = require_non_null(pred, "pred")?;
        let ht = require_non_null(target, "target")?;
        let out_ref = require_non_null_mut(out, "out")?;
        let (loss, id) = t
            .inner
            .mse_loss(&hp.inner, ht.as_dense())
            .map_err(map_compute_err)?;
        *out_ref = SynopTapeLossNode {
            loss: loss as f64,
            node_id: id.0 as u32,
            _pad0: 0,
        };
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_tape_l1_loss(
    tape: *mut SynopTapeHandle,
    pred: *const SynopTrackedTensorHandle,
    target: *const SynopTensorHandle,
    out: *mut SynopTapeLossNode,
) -> SynopStatus {
    ffi_guard(|| {
        let t = require_non_null_mut(tape, "tape")?;
        let hp = require_non_null(pred, "pred")?;
        let ht = require_non_null(target, "target")?;
        let out_ref = require_non_null_mut(out, "out")?;
        let (loss, id) = t
            .inner
            .l1_loss(&hp.inner, ht.as_dense())
            .map_err(map_compute_err)?;
        *out_ref = SynopTapeLossNode {
            loss: loss as f64,
            node_id: id.0 as u32,
            _pad0: 0,
        };
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_tape_huber_loss(
    tape: *mut SynopTapeHandle,
    pred: *const SynopTrackedTensorHandle,
    target: *const SynopTensorHandle,
    delta: f32,
    out: *mut SynopTapeLossNode,
) -> SynopStatus {
    ffi_guard(|| {
        let t = require_non_null_mut(tape, "tape")?;
        let hp = require_non_null(pred, "pred")?;
        let ht = require_non_null(target, "target")?;
        let out_ref = require_non_null_mut(out, "out")?;
        let (loss, id) = t
            .inner
            .huber_loss(&hp.inner, ht.as_dense(), delta)
            .map_err(map_compute_err)?;
        *out_ref = SynopTapeLossNode {
            loss: loss as f64,
            node_id: id.0 as u32,
            _pad0: 0,
        };
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_tape_smooth_l1_loss(
    tape: *mut SynopTapeHandle,
    pred: *const SynopTrackedTensorHandle,
    target: *const SynopTensorHandle,
    beta: f32,
    reduction: u32,
    out: *mut SynopTapeLossNode,
) -> SynopStatus {
    ffi_guard(|| {
        let t = require_non_null_mut(tape, "tape")?;
        let hp = require_non_null(pred, "pred")?;
        let ht = require_non_null(target, "target")?;
        let out_ref = require_non_null_mut(out, "out")?;
        let red = parse_reduction_tag(reduction)?;
        let (loss, id) = t
            .inner
            .smooth_l1_loss(&hp.inner, ht.as_dense(), beta, red)
            .map_err(map_compute_err)?;
        *out_ref = SynopTapeLossNode {
            loss: loss as f64,
            node_id: id.0 as u32,
            _pad0: 0,
        };
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_tape_bce_with_logits_loss(
    tape: *mut SynopTapeHandle,
    logits: *const SynopTrackedTensorHandle,
    targets: *const SynopTensorHandle,
    out: *mut SynopTapeLossNode,
) -> SynopStatus {
    ffi_guard(|| {
        let t = require_non_null_mut(tape, "tape")?;
        let hl = require_non_null(logits, "logits")?;
        let ht = require_non_null(targets, "targets")?;
        let out_ref = require_non_null_mut(out, "out")?;
        let (loss, id) = t
            .inner
            .bce_with_logits_loss(&hl.inner, ht.as_dense())
            .map_err(map_compute_err)?;
        *out_ref = SynopTapeLossNode {
            loss: loss as f64,
            node_id: id.0 as u32,
            _pad0: 0,
        };
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_tape_kl_div_loss(
    tape: *mut SynopTapeHandle,
    log_probs: *const SynopTrackedTensorHandle,
    target_probs: *const SynopTensorHandle,
    out: *mut SynopTapeLossNode,
) -> SynopStatus {
    ffi_guard(|| {
        let t = require_non_null_mut(tape, "tape")?;
        let hl = require_non_null(log_probs, "log_probs")?;
        let ht = require_non_null(target_probs, "target_probs")?;
        let out_ref = require_non_null_mut(out, "out")?;
        let (loss, id) = t
            .inner
            .kl_div_loss(&hl.inner, ht.as_dense())
            .map_err(map_compute_err)?;
        *out_ref = SynopTapeLossNode {
            loss: loss as f64,
            node_id: id.0 as u32,
            _pad0: 0,
        };
        Ok(())
    })
}

/// Runs reverse-mode backpropagation from `root` with optional `grad_out` (NULL => ones).
#[no_mangle]
pub extern "C" fn synop_autograd_tape_backward(
    tape: *const SynopTapeHandle,
    root: *const SynopTrackedTensorHandle,
    grad_out: *const SynopTensorHandle,
    out_grads: *mut *mut SynopGradStoreHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let t = require_non_null(tape, "tape")?;
        let hr = require_non_null(root, "root")?;
        let out_slot = require_non_null_mut(out_grads, "out_grads")?;
        let ctx = cpu_ctx()?;
        let dy = if grad_out.is_null() {
            let d = hr.inner.data();
            let shp: Vec<i64> = d.dims()[..d.rank()].iter().map(|&v| v as i64).collect();
            let ones = vec![1.0f32; d.numel()];
            DenseTensor::from_f32_slice(&ctx, &shp, &ones).map_err(map_compute_err)?
        } else {
            require_non_null(grad_out, "grad_out")?.as_dense().clone()
        };
        let store = t.inner.backward(&hr.inner, dy).map_err(map_compute_err)?;
        *out_slot = SynopGradStoreHandle::into_raw(store);
        Ok(())
    })
}

/// Runs reverse-mode backpropagation from a scalar loss `NodeId`.
#[no_mangle]
pub extern "C" fn synop_autograd_tape_backward_from_loss(
    tape: *const SynopTapeHandle,
    loss_id: u32,
    out_grads: *mut *mut SynopGradStoreHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let t = require_non_null(tape, "tape")?;
        let out_slot = require_non_null_mut(out_grads, "out_grads")?;
        let store = t
            .inner
            .backward_from_loss(NodeId(loss_id as usize))
            .map_err(map_compute_err)?;
        *out_slot = SynopGradStoreHandle::into_raw(store);
        Ok(())
    })
}

// ============================================================================
// 2. ParamGroup & OptimizerStateDict
// ============================================================================

/// Creates a `SynopParamGroupHandle`.
#[no_mangle]
pub extern "C" fn synop_autograd_param_group_new(
    param_indices: *const usize,
    count: usize,
    lr: f32,
    weight_decay: f32,
    out_handle: *mut *mut SynopParamGroupHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let idx = require_slice(param_indices, count, "param_indices")?;
        *out_slot = SynopParamGroupHandle::into_raw(ParamGroup {
            param_indices: idx.to_vec(),
            lr,
            weight_decay,
        });
        Ok(())
    })
}

/// Frees a `SynopParamGroupHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_autograd_param_group_free(handle: *mut SynopParamGroupHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `SynopParamGroupHandle::into_raw`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_autograd_param_group_lr(
    handle: *const SynopParamGroupHandle,
    out_lr: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_lr, "out_lr")?;
        *out = h.inner.lr;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_param_group_weight_decay(
    handle: *const SynopParamGroupHandle,
    out_wd: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_wd, "out_wd")?;
        *out = h.inner.weight_decay;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_param_group_indices(
    handle: *const SynopParamGroupHandle,
    out_indices: *mut usize,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let src = &h.inner.param_indices;
        if let Some(olen) = NonNull::new(out_len) {
            // SAFETY: `olen` is non-null and writable per C API contract.
            unsafe {
                *olen.as_ptr() = src.len();
            }
        }
        if out_indices.is_null() && cap == 0 {
            if out_len.is_null() {
                return Err((
                    SYNOP_ERR_NULL_POINTER,
                    "both out_indices and out_len are null".to_string(),
                ));
            }
            return Ok(());
        }
        let dst = require_slice_mut(out_indices, cap, "out_indices")?;
        if cap < src.len() {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("out_indices capacity {cap} < len {}", src.len()),
            ));
        }
        dst[..src.len()].copy_from_slice(src);
        Ok(())
    })
}

/// Creates an empty `SynopOptimizerStateDictHandle`.
#[no_mangle]
pub extern "C" fn synop_autograd_state_dict_new(
    optimizer_type_cstr: *const c_char,
    step_count: u32,
    out_handle: *mut *mut SynopOptimizerStateDictHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let opt_type = require_cstr(optimizer_type_cstr, "optimizer_type_cstr")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = SynopOptimizerStateDictHandle::into_raw(OptimizerStateDict {
            optimizer_type: opt_type.to_string(),
            step_count,
            tensors: HashMap::new(),
        });
        Ok(())
    })
}

/// Frees a `SynopOptimizerStateDictHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_autograd_state_dict_free(handle: *mut SynopOptimizerStateDictHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `SynopOptimizerStateDictHandle::into_raw`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_autograd_state_dict_optimizer_type(
    handle: *const SynopOptimizerStateDictHandle,
    out_buf: *mut c_char,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        write_cstr_buf(&h.inner.optimizer_type, out_buf, cap, out_len)
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_state_dict_step_count(
    handle: *const SynopOptimizerStateDictHandle,
    out_step_count: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_step_count, "out_step_count")?;
        *out = h.inner.step_count;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_state_dict_tensor_count(
    handle: *const SynopOptimizerStateDictHandle,
    out_count: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_count, "out_count")?;
        *out = h.inner.tensors.len();
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_state_dict_tensor_key_at(
    handle: *const SynopOptimizerStateDictHandle,
    index: usize,
    out_buf: *mut c_char,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let mut keys: Vec<&String> = h.inner.tensors.keys().collect();
        keys.sort();
        let key = keys.get(index).ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                format!("state_dict key index {index} out of range (len={})", keys.len()),
            )
        })?;
        write_cstr_buf(key, out_buf, cap, out_len)
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_state_dict_insert_tensor(
    handle: *mut SynopOptimizerStateDictHandle,
    key_cstr: *const c_char,
    dims: *const i64,
    rank: usize,
    values: *const f32,
    values_len: usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let key = require_cstr(key_cstr, "key_cstr")?;
        let dims_s = require_slice(dims, rank, "dims")?;
        let vals_s = require_slice(values, values_len, "values")?;
        h.inner
            .tensors
            .insert(key.to_string(), (dims_s.to_vec(), vals_s.to_vec()));
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_autograd_state_dict_get_tensor(
    handle: *const SynopOptimizerStateDictHandle,
    key_cstr: *const c_char,
    out_dims: *mut i64,
    dims_cap: usize,
    out_rank: *mut usize,
    out_values: *mut f32,
    values_cap: usize,
    out_values_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let key = require_cstr(key_cstr, "key_cstr")?;
        let (shape, vals) = h.inner.tensors.get(key).ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                format!("tensor '{key}' not found in OptimizerStateDict"),
            )
        })?;
        if let Some(or) = NonNull::new(out_rank) {
            // SAFETY: `or` is non-null and writable per C API contract.
            unsafe {
                *or.as_ptr() = shape.len();
            }
        }
        if let Some(ol) = NonNull::new(out_values_len) {
            // SAFETY: `ol` is non-null and writable per C API contract.
            unsafe {
                *ol.as_ptr() = vals.len();
            }
        }
        if !(out_dims.is_null() && dims_cap == 0) {
            let dst_d = require_slice_mut(out_dims, dims_cap, "out_dims")?;
            if dims_cap < shape.len() {
                return Err((
                    SYNOP_ERR_INVALID_ARG,
                    format!("out_dims cap {dims_cap} < rank {}", shape.len()),
                ));
            }
            dst_d[..shape.len()].copy_from_slice(shape);
        }
        if !(out_values.is_null() && values_cap == 0) {
            let dst_v = require_slice_mut(out_values, values_cap, "out_values")?;
            if values_cap < vals.len() {
                return Err((
                    SYNOP_ERR_INVALID_ARG,
                    format!("out_values cap {values_cap} < len {}", vals.len()),
                ));
            }
            dst_v[..vals.len()].copy_from_slice(vals);
        }
        Ok(())
    })
}

// ============================================================================
// 3. Complete 12-Optimizer Suite (10 Unified + Muon + L-BFGS)
// ============================================================================

/// Creates a fused `AdamW` optimizer.
#[no_mangle]
pub extern "C" fn synop_autograd_adamw_new(
    params: *const *const SynopTensorHandle,
    param_count: usize,
    cfg: *const SynopAdamWConfig,
    out_handle: *mut *mut SynopOptimizerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let c = require_non_null(cfg, "cfg")?;
        let owned = collect_const_tensors(params, param_count, "params")?;
        let refs: Vec<&DenseTensor> = owned.iter().collect();
        let ctx = cpu_ctx()?;
        let rcfg = AdamWConfig {
            lr: c.lr,
            beta1: c.beta1,
            beta2: c.beta2,
            eps: c.eps,
            weight_decay: c.weight_decay,
        };
        let opt = AdamW::new_ex(ctx, &refs, rcfg, c.amsgrad != 0, Vec::new())
            .map_err(map_compute_err)?;
        *out_slot = SynopOptimizerHandle::into_raw(OptimizerInner::AdamW(opt));
        Ok(())
    })
}

/// Creates a fused `AdamW` optimizer with explicit `ParamGroup` overrides.
#[no_mangle]
pub extern "C" fn synop_autograd_adamw_with_param_groups(
    params: *const *const SynopTensorHandle,
    param_count: usize,
    groups: *const *const SynopParamGroupHandle,
    group_count: usize,
    cfg: *const SynopAdamWConfig,
    out_handle: *mut *mut SynopOptimizerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let c = require_non_null(cfg, "cfg")?;
        let owned = collect_const_tensors(params, param_count, "params")?;
        let refs: Vec<&DenseTensor> = owned.iter().collect();
        let g_ptrs = require_slice(groups, group_count, "groups")?;
        let mut param_groups = Vec::with_capacity(group_count);
        for (i, &gp) in g_ptrs.iter().enumerate() {
            let g = require_non_null(gp, &format!("groups[{i}]"))?;
            param_groups.push(g.inner.clone());
        }
        let ctx = cpu_ctx()?;
        let rcfg = AdamWConfig {
            lr: c.lr,
            beta1: c.beta1,
            beta2: c.beta2,
            eps: c.eps,
            weight_decay: c.weight_decay,
        };
        let opt = AdamW::new_ex(ctx, &refs, rcfg, c.amsgrad != 0, param_groups)
            .map_err(map_compute_err)?;
        *out_slot = SynopOptimizerHandle::into_raw(OptimizerInner::AdamW(opt));
        Ok(())
    })
}

/// Creates a fused `Adam` optimizer.
#[no_mangle]
pub extern "C" fn synop_autograd_adam_new(
    params: *const *const SynopTensorHandle,
    param_count: usize,
    cfg: *const SynopAdamConfig,
    out_handle: *mut *mut SynopOptimizerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let c = require_non_null(cfg, "cfg")?;
        let owned = collect_const_tensors(params, param_count, "params")?;
        let refs: Vec<&DenseTensor> = owned.iter().collect();
        let ctx = cpu_ctx()?;
        let rcfg = AdamConfig {
            lr: c.lr,
            beta1: c.beta1,
            beta2: c.beta2,
            eps: c.eps,
            weight_decay: c.weight_decay,
            amsgrad: c.amsgrad != 0,
        };
        let opt = Adam::new(ctx, &refs, rcfg).map_err(map_compute_err)?;
        *out_slot = SynopOptimizerHandle::into_raw(OptimizerInner::Adam(opt));
        Ok(())
    })
}

/// Creates a fused `Sgd` optimizer.
#[no_mangle]
pub extern "C" fn synop_autograd_sgd_new(
    params: *const *const SynopTensorHandle,
    param_count: usize,
    cfg: *const SynopSgdConfig,
    out_handle: *mut *mut SynopOptimizerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let c = require_non_null(cfg, "cfg")?;
        let owned = collect_const_tensors(params, param_count, "params")?;
        let refs: Vec<&DenseTensor> = owned.iter().collect();
        let ctx = cpu_ctx()?;
        let rcfg = SgdConfig {
            lr: c.lr,
            momentum: c.momentum,
            weight_decay: c.weight_decay,
            nesterov: c.nesterov != 0,
        };
        let opt = Sgd::new(ctx, &refs, rcfg).map_err(map_compute_err)?;
        *out_slot = SynopOptimizerHandle::into_raw(OptimizerInner::Sgd(opt));
        Ok(())
    })
}

/// Creates a fused `Rmsprop` optimizer.
#[no_mangle]
pub extern "C" fn synop_autograd_rmsprop_new(
    params: *const *const SynopTensorHandle,
    param_count: usize,
    cfg: *const SynopRmspropConfig,
    out_handle: *mut *mut SynopOptimizerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let c = require_non_null(cfg, "cfg")?;
        let owned = collect_const_tensors(params, param_count, "params")?;
        let refs: Vec<&DenseTensor> = owned.iter().collect();
        let ctx = cpu_ctx()?;
        let rcfg = RmspropConfig {
            lr: c.lr,
            alpha: c.alpha,
            eps: c.eps,
            weight_decay: c.weight_decay,
            momentum: c.momentum,
            centered: c.centered != 0,
        };
        let opt = Rmsprop::new(ctx, &refs, rcfg).map_err(map_compute_err)?;
        *out_slot = SynopOptimizerHandle::into_raw(OptimizerInner::Rmsprop(opt));
        Ok(())
    })
}

/// Creates a fused `Adagrad` optimizer.
#[no_mangle]
pub extern "C" fn synop_autograd_adagrad_new(
    params: *const *const SynopTensorHandle,
    param_count: usize,
    cfg: *const SynopAdagradConfig,
    out_handle: *mut *mut SynopOptimizerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let c = require_non_null(cfg, "cfg")?;
        let owned = collect_const_tensors(params, param_count, "params")?;
        let refs: Vec<&DenseTensor> = owned.iter().collect();
        let ctx = cpu_ctx()?;
        let rcfg = AdagradConfig {
            lr: c.lr,
            lr_decay: c.lr_decay,
            weight_decay: c.weight_decay,
            eps: c.eps,
        };
        let opt = Adagrad::new(ctx, &refs, rcfg).map_err(map_compute_err)?;
        *out_slot = SynopOptimizerHandle::into_raw(OptimizerInner::Adagrad(opt));
        Ok(())
    })
}

/// Creates a fused `Adadelta` optimizer.
#[no_mangle]
pub extern "C" fn synop_autograd_adadelta_new(
    params: *const *const SynopTensorHandle,
    param_count: usize,
    cfg: *const SynopAdadeltaConfig,
    out_handle: *mut *mut SynopOptimizerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let c = require_non_null(cfg, "cfg")?;
        let owned = collect_const_tensors(params, param_count, "params")?;
        let refs: Vec<&DenseTensor> = owned.iter().collect();
        let ctx = cpu_ctx()?;
        let rcfg = AdadeltaConfig {
            lr: c.lr,
            rho: c.rho,
            eps: c.eps,
            weight_decay: c.weight_decay,
        };
        let opt = Adadelta::new(ctx, &refs, rcfg).map_err(map_compute_err)?;
        *out_slot = SynopOptimizerHandle::into_raw(OptimizerInner::Adadelta(opt));
        Ok(())
    })
}

/// Creates a fused `NAdam` optimizer.
#[no_mangle]
pub extern "C" fn synop_autograd_nadam_new(
    params: *const *const SynopTensorHandle,
    param_count: usize,
    cfg: *const SynopNAdamConfig,
    out_handle: *mut *mut SynopOptimizerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let c = require_non_null(cfg, "cfg")?;
        let owned = collect_const_tensors(params, param_count, "params")?;
        let refs: Vec<&DenseTensor> = owned.iter().collect();
        let ctx = cpu_ctx()?;
        let rcfg = NAdamConfig {
            lr: c.lr,
            beta1: c.beta1,
            beta2: c.beta2,
            eps: c.eps,
            weight_decay: c.weight_decay,
            momentum_decay: c.momentum_decay,
        };
        let opt = NAdam::new(ctx, &refs, rcfg).map_err(map_compute_err)?;
        *out_slot = SynopOptimizerHandle::into_raw(OptimizerInner::NAdam(opt));
        Ok(())
    })
}

/// Creates a fused `RAdam` optimizer.
#[no_mangle]
pub extern "C" fn synop_autograd_radam_new(
    params: *const *const SynopTensorHandle,
    param_count: usize,
    cfg: *const SynopRAdamConfig,
    out_handle: *mut *mut SynopOptimizerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let c = require_non_null(cfg, "cfg")?;
        let owned = collect_const_tensors(params, param_count, "params")?;
        let refs: Vec<&DenseTensor> = owned.iter().collect();
        let ctx = cpu_ctx()?;
        let rcfg = RAdamConfig {
            lr: c.lr,
            beta1: c.beta1,
            beta2: c.beta2,
            eps: c.eps,
            weight_decay: c.weight_decay,
        };
        let opt = RAdam::new(ctx, &refs, rcfg).map_err(map_compute_err)?;
        *out_slot = SynopOptimizerHandle::into_raw(OptimizerInner::RAdam(opt));
        Ok(())
    })
}

/// Creates a fused `Lion` optimizer.
#[no_mangle]
pub extern "C" fn synop_autograd_lion_new(
    params: *const *const SynopTensorHandle,
    param_count: usize,
    cfg: *const SynopLionConfig,
    out_handle: *mut *mut SynopOptimizerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let c = require_non_null(cfg, "cfg")?;
        let owned = collect_const_tensors(params, param_count, "params")?;
        let refs: Vec<&DenseTensor> = owned.iter().collect();
        let ctx = cpu_ctx()?;
        let rcfg = LionConfig {
            lr: c.lr,
            beta1: c.beta1,
            beta2: c.beta2,
            weight_decay: c.weight_decay,
        };
        let opt = Lion::new(ctx, &refs, rcfg).map_err(map_compute_err)?;
        *out_slot = SynopOptimizerHandle::into_raw(OptimizerInner::Lion(opt));
        Ok(())
    })
}

/// Creates a sublinear-memory `Adafactor` optimizer.
#[no_mangle]
pub extern "C" fn synop_autograd_adafactor_new(
    params: *const *const SynopTensorHandle,
    param_count: usize,
    cfg: *const SynopAdafactorConfig,
    out_handle: *mut *mut SynopOptimizerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let c = require_non_null(cfg, "cfg")?;
        let owned = collect_const_tensors(params, param_count, "params")?;
        let refs: Vec<&DenseTensor> = owned.iter().collect();
        let ctx = cpu_ctx()?;
        let rcfg = AdafactorConfig {
            lr: c.lr,
            decay_rate: c.decay_rate,
            eps1: c.eps1,
            clip_threshold: c.clip_threshold,
            weight_decay: c.weight_decay,
        };
        let opt = Adafactor::new(ctx, &refs, rcfg).map_err(map_compute_err)?;
        *out_slot = SynopOptimizerHandle::into_raw(OptimizerInner::Adafactor(opt));
        Ok(())
    })
}

/// Frees a `SynopOptimizerHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_autograd_optimizer_free(handle: *mut SynopOptimizerHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `SynopOptimizerHandle::into_raw`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_autograd_optimizer_lr(
    handle: *const SynopOptimizerHandle,
    out_lr: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_lr, "out_lr")?;
        *out = h.inner.lr();
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_optimizer_set_lr(
    handle: *mut SynopOptimizerHandle,
    lr: f32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        h.inner.set_lr(lr);
        Ok(())
    })
}

/// Sets per-group learning rate on an `AdamW` optimizer.
#[no_mangle]
pub extern "C" fn synop_autograd_optimizer_set_group_lr(
    handle: *mut SynopOptimizerHandle,
    group_idx: usize,
    lr: f32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        match &mut h.inner {
            OptimizerInner::AdamW(o) => {
                o.set_group_lr(group_idx, lr);
                Ok(())
            }
            _ => Err((
                SYNOP_ERR_INVALID_ARG,
                "set_group_lr is only supported on AdamW optimizers".to_string(),
            )),
        }
    })
}

/// Queries the completed step count of an optimizer.
#[no_mangle]
pub extern "C" fn synop_autograd_optimizer_step_count(
    handle: *const SynopOptimizerHandle,
    out_step_count: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_step_count, "out_step_count")?;
        *out = match &h.inner {
            OptimizerInner::AdamW(o) => o.step_count(),
            other => other.state_dict().map_err(map_compute_err)?.step_count,
        };
        Ok(())
    })
}

/// Queries the factored state element count on an `Adafactor` optimizer.
#[no_mangle]
pub extern "C" fn synop_autograd_optimizer_state_numel(
    handle: *const SynopOptimizerHandle,
    out_numel: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_numel, "out_numel")?;
        match &h.inner {
            OptimizerInner::Adafactor(o) => {
                *out = o.state_numel();
                Ok(())
            }
            _ => Err((
                SYNOP_ERR_INVALID_ARG,
                "state_numel is only supported on Adafactor optimizers".to_string(),
            )),
        }
    })
}

/// Executes an in-place optimizer step over `params[0..count]` using `grads[0..count]`.
#[no_mangle]
pub extern "C" fn synop_autograd_optimizer_step(
    handle: *mut SynopOptimizerHandle,
    params: *const *mut SynopTensorHandle,
    grads: *const *const SynopTensorHandle,
    count: usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let (p_nns, mut p_owned) = collect_mut_tensor_ptrs(params, count, "params")?;
        let g_owned = collect_const_tensors(grads, count, "grads")?;
        let grefs: Vec<&DenseTensor> = g_owned.iter().collect();
        {
            let mut prefs: Vec<&mut DenseTensor> = p_owned.iter_mut().collect();
            h.inner.step(&mut prefs, &grefs).map_err(map_compute_err)?;
        }
        write_back_mut_tensors(&p_nns, p_owned);
        Ok(())
    })
}

/// Executes a verified in-place optimizer step: fused `VerifiedGrads::clip_and_verify` (if
/// `clip_max_norm > 0.0`) or `VerifiedGrads::verify` followed by `Optimizer::step_verified`.
#[no_mangle]
pub extern "C" fn synop_autograd_optimizer_step_verified(
    handle: *mut SynopOptimizerHandle,
    params: *const *mut SynopTensorHandle,
    grads: *const *mut SynopTensorHandle,
    count: usize,
    clip_max_norm: f32,
    out_total_norm: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let (p_nns, mut p_owned) = collect_mut_tensor_ptrs(params, count, "params")?;
        let (g_nns, mut g_owned) = collect_mut_tensor_ptrs(grads, count, "grads")?;
        let ctx = cpu_ctx()?;
        let norm = if clip_max_norm > 0.0 {
            let max_pos = PositiveF32::try_new(clip_max_norm).map_err(map_domain_err)?;
            let verified =
                VerifiedGrads::clip_and_verify(&ctx, &mut g_owned, max_pos)
                    .map_err(map_compute_err)?;
            let n = verified.total_norm().get();
            let mut prefs: Vec<&mut DenseTensor> = p_owned.iter_mut().collect();
            h.inner
                .step_verified(&mut prefs, verified)
                .map_err(map_compute_err)?;
            n
        } else {
            let verified = VerifiedGrads::verify(&ctx, &g_owned).map_err(map_compute_err)?;
            let n = verified.total_norm().get();
            let mut prefs: Vec<&mut DenseTensor> = p_owned.iter_mut().collect();
            h.inner
                .step_verified(&mut prefs, verified)
                .map_err(map_compute_err)?;
            n
        };
        write_back_mut_tensors(&p_nns, p_owned);
        write_back_mut_tensors(&g_nns, g_owned);
        if let Some(on) = NonNull::new(out_total_norm) {
            // SAFETY: `on` is non-null and writable per C API contract.
            unsafe {
                *on.as_ptr() = norm;
            }
        }
        Ok(())
    })
}

/// Captures an exact `OptimizerStateDict` snapshot from an optimizer.
#[no_mangle]
pub extern "C" fn synop_autograd_optimizer_state_dict(
    handle: *const SynopOptimizerHandle,
    out_state: *mut *mut SynopOptimizerStateDictHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out_slot = require_non_null_mut(out_state, "out_state")?;
        let sd = h.inner.state_dict().map_err(map_compute_err)?;
        *out_slot = SynopOptimizerStateDictHandle::into_raw(sd);
        Ok(())
    })
}

/// Restores optimizer state from a previously captured `OptimizerStateDict`.
#[no_mangle]
pub extern "C" fn synop_autograd_optimizer_load_state_dict(
    handle: *mut SynopOptimizerHandle,
    state: *const SynopOptimizerStateDictHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let s = require_non_null(state, "state")?;
        h.inner.load_state_dict(&s.inner).map_err(map_compute_err)
    })
}

/// 5th-order Newton-Schulz matrix orthogonalization used by `Muon`.
#[no_mangle]
pub extern "C" fn synop_autograd_muon_newton_schulz_5(
    g: *const f32,
    rows: usize,
    cols: usize,
    steps: usize,
    eps: f32,
    out_ortho: *mut f32,
    out_cap: usize,
) -> SynopStatus {
    ffi_guard(|| {
        let expected = rows
            .checked_mul(cols)
            .ok_or_else(|| (SYNOP_ERR_INVALID_ARG, "rows * cols overflow".to_string()))?;
        let g_s = require_slice(g, expected, "g")?;
        let dst = require_slice_mut(out_ortho, out_cap, "out_ortho")?;
        if out_cap < expected {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("out_ortho cap {out_cap} < rows*cols {expected}"),
            ));
        }
        let res = rust_muon_newton_schulz_5(g_s, rows, cols, steps, eps);
        dst[..res.len()].copy_from_slice(&res);
        Ok(())
    })
}

/// Creates a `SynopMuonHandle`.
#[no_mangle]
pub extern "C" fn synop_autograd_muon_new(
    cfg: *const SynopMuonConfig,
    out_handle: *mut *mut SynopMuonHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let c = require_non_null(cfg, "cfg")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let opt = Muon::new(MuonConfig {
            lr: c.lr,
            momentum: c.momentum,
            nesterov: c.nesterov != 0,
            ns_steps: c.ns_steps as usize,
            weight_decay: c.weight_decay,
            eps: c.eps,
            match_rms_scale: c.match_rms_scale != 0,
        });
        *out_slot = SynopMuonHandle::into_raw(opt);
        Ok(())
    })
}

/// Frees a `SynopMuonHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_autograd_muon_free(handle: *mut SynopMuonHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `SynopMuonHandle::into_raw`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_autograd_muon_step_count(
    handle: *const SynopMuonHandle,
    out_step_count: *mut u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_step_count, "out_step_count")?;
        *out = h.inner.step_count();
        Ok(())
    })
}

/// Applies an in-place `Muon` step over `params[0..count]` with `grads[0..count]`.
#[no_mangle]
pub extern "C" fn synop_autograd_muon_step(
    handle: *mut SynopMuonHandle,
    params: *const *mut SynopTensorHandle,
    grads: *const *const SynopTensorHandle,
    count: usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let (p_nns, mut p_owned) = collect_mut_tensor_ptrs(params, count, "params")?;
        let g_owned = collect_const_tensors(grads, count, "grads")?;
        let grefs: Vec<&DenseTensor> = g_owned.iter().collect();
        let ctx = cpu_ctx()?;
        {
            let mut prefs: Vec<&mut DenseTensor> = p_owned.iter_mut().collect();
            h.inner
                .step_params(&ctx, &mut prefs, &grefs)
                .map_err(map_compute_err)?;
        }
        write_back_mut_tensors(&p_nns, p_owned);
        Ok(())
    })
}

/// Creates a `SynopLbfgsHandle`.
#[no_mangle]
pub extern "C" fn synop_autograd_lbfgs_new(
    cfg: *const SynopLbfgsConfig,
    out_handle: *mut *mut SynopLbfgsHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let c = require_non_null(cfg, "cfg")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let opt = Lbfgs::new(LbfgsConfig {
            lr: c.lr,
            history_size: c.history_size as usize,
            max_line_search: c.max_line_search as usize,
            c1_armijo: c.c1_armijo,
            tol_grad: c.tol_grad,
        });
        *out_slot = SynopLbfgsHandle::into_raw(opt);
        Ok(())
    })
}

/// Frees a `SynopLbfgsHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_autograd_lbfgs_free(handle: *mut SynopLbfgsHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `SynopLbfgsHandle::into_raw`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

/// Resets L-BFGS curvature history buffers.
#[no_mangle]
pub extern "C" fn synop_autograd_lbfgs_reset(handle: *mut SynopLbfgsHandle) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        h.inner.reset();
        Ok(())
    })
}

/// Runs one Armijo backtracking L-BFGS step in-place on `x[0..len]` using a C99 `SynopLbfgsEvalFn`.
#[no_mangle]
pub extern "C" fn synop_autograd_lbfgs_step_closure(
    handle: *mut SynopLbfgsHandle,
    x: *mut f64,
    len: usize,
    eval_fn: SynopLbfgsEvalFn,
    user_data: *mut c_void,
    out_result: *mut SynopLbfgsStepResult,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let x_slice = require_slice_mut(x, len, "x")?;
        let out_ref = require_non_null_mut(out_result, "out_result")?;
        let mut cb_err: Option<(SynopStatus, String)> = None;
        let res = h.inner.try_step_closure(x_slice, |cur| {
            if cb_err.is_some() {
                return (f64::INFINITY, vec![0.0; cur.len()]);
            }
            let mut loss = f64::NAN;
            let mut grad = vec![0.0f64; cur.len()];
            let st = eval_fn(
                cur.as_ptr(),
                cur.len(),
                user_data,
                &mut loss,
                grad.as_mut_ptr(),
            );
            if st != SYNOP_OK {
                cb_err = Some((st, format!("lbfgs eval_fn failed with status {st}")));
                return (f64::INFINITY, vec![0.0; cur.len()]);
            }
            (loss, grad)
        });
        if let Some(e) = cb_err {
            return Err(e);
        }
        let (loss, grad_norm) = res.map_err(map_compute_err)?;
        *out_ref = SynopLbfgsStepResult { loss, grad_norm };
        Ok(())
    })
}

// ============================================================================
// 4. clip_grad_norm_, VerifiedGrads, GradScaler & GradAccumulator
// ============================================================================

/// Clips global L2 gradient norm in-place over `grads[0..count]` (`clip_grad_norm_`).
#[no_mangle]
pub extern "C" fn synop_autograd_clip_grad_norm(
    grads: *const *mut SynopTensorHandle,
    count: usize,
    max_norm: f32,
    out_total_norm: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let (g_nns, mut g_owned) = collect_mut_tensor_ptrs(grads, count, "grads")?;
        let ctx = cpu_ctx()?;
        let total = rust_clip_grad_norm(&ctx, &mut g_owned, max_norm).map_err(map_compute_err)?;
        write_back_mut_tensors(&g_nns, g_owned);
        if let Some(on) = NonNull::new(out_total_norm) {
            // SAFETY: `on` is non-null and writable per C API contract.
            unsafe {
                *on.as_ptr() = total;
            }
        }
        Ok(())
    })
}

/// Fused single-pass finite verification + global L2 norm computation (`VerifiedGrads::verify`).
#[no_mangle]
pub extern "C" fn synop_autograd_verify_grads(
    grads: *const *const SynopTensorHandle,
    count: usize,
    out_total_norm: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let g_owned = collect_const_tensors(grads, count, "grads")?;
        let ctx = cpu_ctx()?;
        let verified = VerifiedGrads::verify(&ctx, &g_owned).map_err(map_compute_err)?;
        if let Some(on) = NonNull::new(out_total_norm) {
            // SAFETY: `on` is non-null and writable per C API contract.
            unsafe {
                *on.as_ptr() = verified.total_norm().get();
            }
        }
        Ok(())
    })
}

/// Creates a `SynopGradScalerHandle`.
#[no_mangle]
pub extern "C" fn synop_autograd_grad_scaler_new(
    init_scale: f32,
    growth_factor: f32,
    backoff_factor: f32,
    growth_interval: usize,
    out_handle: *mut *mut SynopGradScalerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = SynopGradScalerHandle::into_raw(GradScaler::new(
            init_scale,
            growth_factor,
            backoff_factor,
            growth_interval,
        ));
        Ok(())
    })
}

/// Frees a `SynopGradScalerHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_autograd_grad_scaler_free(handle: *mut SynopGradScalerHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `SynopGradScalerHandle::into_raw`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_autograd_grad_scaler_scale(
    handle: *const SynopGradScalerHandle,
    out_scale: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_scale, "out_scale")?;
        *out = h.inner.scale;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_grad_scaler_skipped_steps(
    handle: *const SynopGradScalerHandle,
    out_skipped: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_skipped, "out_skipped")?;
        *out = h.inner.skipped_steps;
        Ok(())
    })
}

/// Scales `grads[0..count]` in-place by the current loss scale factor.
#[no_mangle]
pub extern "C" fn synop_autograd_grad_scaler_scale_grads_inplace(
    handle: *const SynopGradScalerHandle,
    grads: *const *mut SynopTensorHandle,
    count: usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let (g_nns, mut g_owned) = collect_mut_tensor_ptrs(grads, count, "grads")?;
        let ctx = cpu_ctx()?;
        h.inner
            .scale_grads_inplace(&ctx, &mut g_owned)
            .map_err(map_compute_err)?;
        write_back_mut_tensors(&g_nns, g_owned);
        Ok(())
    })
}

/// Unscales `grads`, checks finiteness, applies `opt.step()` iff all finite, and updates scale.
#[no_mangle]
pub extern "C" fn synop_autograd_grad_scaler_step_and_update(
    handle: *mut SynopGradScalerHandle,
    opt: *mut SynopOptimizerHandle,
    params: *const *mut SynopTensorHandle,
    grads: *const *mut SynopTensorHandle,
    count: usize,
    out_applied: *mut bool,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let o = require_non_null_mut(opt, "opt")?;
        let applied_ref = require_non_null_mut(out_applied, "out_applied")?;
        let (p_nns, mut p_owned) = collect_mut_tensor_ptrs(params, count, "params")?;
        let (g_nns, mut g_owned) = collect_mut_tensor_ptrs(grads, count, "grads")?;
        let ctx = cpu_ctx()?;
        let applied = {
            let mut prefs: Vec<&mut DenseTensor> = p_owned.iter_mut().collect();
            h.inner
                .step_and_update(&ctx, &mut o.inner, &mut prefs, &mut g_owned)
                .map_err(map_compute_err)?
        };
        write_back_mut_tensors(&p_nns, p_owned);
        write_back_mut_tensors(&g_nns, g_owned);
        *applied_ref = applied;
        Ok(())
    })
}

/// Creates a `SynopGradAccumulatorHandle`.
#[no_mangle]
pub extern "C" fn synop_autograd_grad_accumulator_new(
    out_handle: *mut *mut SynopGradAccumulatorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = SynopGradAccumulatorHandle::into_raw(GradAccumulator::new());
        Ok(())
    })
}

/// Frees a `SynopGradAccumulatorHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_autograd_grad_accumulator_free(handle: *mut SynopGradAccumulatorHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `SynopGradAccumulatorHandle::into_raw`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_autograd_grad_accumulator_micro_steps(
    handle: *const SynopGradAccumulatorHandle,
    out_steps: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_steps, "out_steps")?;
        *out = h.inner.micro_steps();
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_grad_accumulator_tensor_count(
    handle: *const SynopGradAccumulatorHandle,
    out_count: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_count, "out_count")?;
        *out = h.tensor_count;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_grad_accumulator_add_micro_grads(
    handle: *mut SynopGradAccumulatorHandle,
    grads: *const *const SynopTensorHandle,
    count: usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let owned = collect_const_tensors(grads, count, "grads")?;
        let ctx = cpu_ctx()?;
        h.inner
            .add_micro_grads(&ctx, owned)
            .map_err(map_compute_err)?;
        h.tensor_count = count;
        Ok(())
    })
}

/// Finalizes and drains accumulated gradients into `out_grads[0..cap]` (mean over micro-steps).
#[no_mangle]
pub extern "C" fn synop_autograd_grad_accumulator_finish_mean(
    handle: *mut SynopGradAccumulatorHandle,
    out_grads: *mut *mut SynopTensorHandle,
    cap: usize,
    out_count: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let expected = h.tensor_count;
        if let Some(oc) = NonNull::new(out_count) {
            // SAFETY: `oc` is non-null and writable per C API contract.
            unsafe {
                *oc.as_ptr() = expected;
            }
        }
        if expected == 0 {
            return Ok(());
        }
        let dst = require_slice_mut(out_grads, cap, "out_grads")?;
        if cap < expected {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("out_grads cap {cap} < accumulated tensor count {expected}"),
            ));
        }
        let ctx = cpu_ctx()?;
        let mean_grads = h.inner.finish_mean(&ctx).map_err(map_compute_err)?;
        h.tensor_count = 0;
        for (slot, tensor) in dst.iter_mut().zip(mean_grads.into_iter()) {
            *slot = SynopTensorHandle::into_raw(tensor);
        }
        Ok(())
    })
}

// ============================================================================
// 5. Complete 9-Scheduler Suite
// ============================================================================

#[no_mangle]
pub extern "C" fn synop_autograd_cosine_warmup_lr(
    base_lr: f32,
    min_lr: f32,
    warmup_steps: usize,
    total_steps: usize,
    step: usize,
    out_lr: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let out = require_non_null_mut(out_lr, "out_lr")?;
        let sched = CosineWarmupScheduler {
            base_lr,
            min_lr,
            warmup_steps,
            total_steps,
        };
        *out = LrScheduler::lr_at(&sched, step);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_step_lr(
    base_lr: f32,
    step_size: usize,
    gamma: f32,
    step: usize,
    out_lr: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let out = require_non_null_mut(out_lr, "out_lr")?;
        let sched = StepLR {
            base_lr,
            step_size,
            gamma,
        };
        *out = sched.lr_at(step);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_multi_step_lr(
    base_lr: f32,
    milestones: *const usize,
    milestone_count: usize,
    gamma: f32,
    step: usize,
    out_lr: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let out = require_non_null_mut(out_lr, "out_lr")?;
        let ms = require_slice(milestones, milestone_count, "milestones")?;
        let sched = MultiStepLR {
            base_lr,
            milestones: ms.to_vec(),
            gamma,
        };
        *out = sched.lr_at(step);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_exponential_lr(
    base_lr: f32,
    gamma: f32,
    step: usize,
    out_lr: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let out = require_non_null_mut(out_lr, "out_lr")?;
        let sched = ExponentialLR { base_lr, gamma };
        *out = sched.lr_at(step);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_linear_lr(
    base_lr: f32,
    start_factor: f32,
    end_factor: f32,
    total_iters: usize,
    step: usize,
    out_lr: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let out = require_non_null_mut(out_lr, "out_lr")?;
        let sched = LinearLR {
            base_lr,
            start_factor,
            end_factor,
            total_iters,
        };
        *out = sched.lr_at(step);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_polynomial_lr(
    base_lr: f32,
    end_lr: f32,
    total_iters: usize,
    power: f32,
    step: usize,
    out_lr: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let out = require_non_null_mut(out_lr, "out_lr")?;
        let sched = PolynomialLR {
            base_lr,
            end_lr,
            total_iters,
            power,
        };
        *out = sched.lr_at(step);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_one_cycle_lr(
    max_lr: f32,
    total_steps: usize,
    pct_start: f32,
    div_factor: f32,
    final_div_factor: f32,
    step: usize,
    out_lr: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let out = require_non_null_mut(out_lr, "out_lr")?;
        let sched = OneCycleLR {
            max_lr,
            total_steps,
            pct_start,
            div_factor,
            final_div_factor,
        };
        *out = sched.lr_at(step);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_cosine_warm_restarts_lr(
    base_lr: f32,
    t_0: usize,
    t_mult: usize,
    eta_min: f32,
    step: usize,
    out_lr: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let out = require_non_null_mut(out_lr, "out_lr")?;
        let sched = CosineAnnealingWarmRestarts {
            base_lr,
            eta_min,
            t_0,
            t_mult,
        };
        *out = sched.lr_at(step);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_reduce_lr_on_plateau_new(
    initial_lr: f32,
    factor: f32,
    patience: usize,
    min_lr: f32,
    out_handle: *mut *mut SynopReduceLrOnPlateauHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = SynopReduceLrOnPlateauHandle::into_raw(ReduceLROnPlateau::new(
            initial_lr, factor, patience, min_lr,
        ));
        Ok(())
    })
}

/// Frees a `SynopReduceLrOnPlateauHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_autograd_reduce_lr_on_plateau_free(
    handle: *mut SynopReduceLrOnPlateauHandle,
) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `SynopReduceLrOnPlateauHandle::into_raw`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_autograd_reduce_lr_on_plateau_lr(
    handle: *const SynopReduceLrOnPlateauHandle,
    out_lr: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_lr, "out_lr")?;
        *out = h.inner.lr;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_reduce_lr_on_plateau_step_metric(
    handle: *mut SynopReduceLrOnPlateauHandle,
    metric: f32,
    out_lr: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let out = require_non_null_mut(out_lr, "out_lr")?;
        *out = h.inner.step_metric(metric);
        Ok(())
    })
}

// ============================================================================
// 6. Forward-Mode AD (`ForwardDualGuard`, `DualTensor`, `jvp`, `kth`, `pinn`, `HvpLinearOperator`)
// ============================================================================

/// Returns `ForwardDualGuard::MAX_NESTING_DEPTH` (`32`).
#[no_mangle]
pub extern "C" fn synop_autograd_forward_dual_guard_max_depth() -> u32 {
    ForwardDualGuard::MAX_NESTING_DEPTH as u32
}

/// Returns the active thread-local `DiffLevelId` raw tag (`0` if no guard is active).
#[no_mangle]
pub extern "C" fn synop_autograd_forward_dual_guard_current_level() -> u32 {
    ForwardDualGuard::current_level().map_or(0, DiffLevelId::raw)
}

/// Enters a new nested forward-mode differentiation level and returns an RAII guard handle.
#[no_mangle]
pub extern "C" fn synop_autograd_forward_dual_guard_enter(
    out_handle: *mut *mut SynopForwardDualGuardHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let guard = ForwardDualGuard::enter().map_err(map_compute_err)?;
        *out_slot = SynopForwardDualGuardHandle::into_raw(guard);
        Ok(())
    })
}

/// Frees a `SynopForwardDualGuardHandle`, popping its thread-local differentiation level (NULL-safe).
#[no_mangle]
pub extern "C" fn synop_autograd_forward_dual_guard_free(handle: *mut SynopForwardDualGuardHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `SynopForwardDualGuardHandle::into_raw` on the same thread.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_autograd_forward_dual_guard_level(
    handle: *const SynopForwardDualGuardHandle,
    out_level: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_level, "out_level")?;
        *out = h.inner.level().raw();
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_forward_dual_guard_parent_level(
    handle: *const SynopForwardDualGuardHandle,
    out_parent_level: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_parent_level, "out_parent_level")?;
        *out = h.inner.parent_level().map_or(0, DiffLevelId::raw);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_forward_dual_guard_nesting_depth(
    handle: *const SynopForwardDualGuardHandle,
    out_depth: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_depth, "out_depth")?;
        *out = h.inner.nesting_depth() as u32;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_forward_dual_guard_make_dual(
    guard: *const SynopForwardDualGuardHandle,
    primal: *const SynopTensorHandle,
    tangent: *const SynopTensorHandle,
    out_dual: *mut *mut SynopDualTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let g = require_non_null(guard, "guard")?;
        let hp = require_non_null(primal, "primal")?;
        let ht = require_non_null(tangent, "tangent")?;
        let out_slot = require_non_null_mut(out_dual, "out_dual")?;
        let dual = g
            .inner
            .make_dual(hp.as_dense().clone(), ht.as_dense().clone())
            .map_err(map_compute_err)?;
        *out_slot = SynopDualTensorHandle::into_raw(dual);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_forward_dual_guard_unpack_tangent(
    guard: *const SynopForwardDualGuardHandle,
    dual: *const SynopDualTensorHandle,
    out_tangent: *mut *mut SynopTensorHandle,
    out_found: *mut bool,
) -> SynopStatus {
    ffi_guard(|| {
        let g = require_non_null(guard, "guard")?;
        let hd = require_non_null(dual, "dual")?;
        let out_slot = require_non_null_mut(out_tangent, "out_tangent")?;
        let found_slot = require_non_null_mut(out_found, "out_found")?;
        match g.inner.unpack_tangent(&hd.inner) {
            Some(t) => {
                *out_slot = SynopTensorHandle::into_raw(t);
                *found_slot = true;
            }
            None => {
                *out_slot = core::ptr::null_mut();
                *found_slot = false;
            }
        }
        Ok(())
    })
}

/// Enters `depth` nested forward-AD dual levels and verifies RAII LIFO unwind.
#[no_mangle]
pub extern "C" fn synop_autograd_forward_dual_guard_verify_nested_enter(
    depth: usize,
    out_entered: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let out = require_non_null_mut(out_entered, "out_entered")?;
        let mut guards = Vec::with_capacity(depth);
        for _ in 0..depth {
            guards.push(ForwardDualGuard::enter().map_err(map_compute_err)?);
        }
        *out = guards.len() as u32;
        Ok(())
    })
}

/// Creates a constant (zero-tangent) `SynopDualTensorHandle`.
#[no_mangle]
pub extern "C" fn synop_autograd_dual_constant(
    primal: *const SynopTensorHandle,
    out_dual: *mut *mut SynopDualTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hp = require_non_null(primal, "primal")?;
        let out_slot = require_non_null_mut(out_dual, "out_dual")?;
        *out_slot = SynopDualTensorHandle::into_raw(DualTensor::constant(hp.as_dense().clone()));
        Ok(())
    })
}

/// Creates a `SynopDualTensorHandle` at differentiation level `level` (`>= 1`).
#[no_mangle]
pub extern "C" fn synop_autograd_dual_new(
    primal: *const SynopTensorHandle,
    tangent: *const SynopTensorHandle,
    level: u32,
    out_dual: *mut *mut SynopDualTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hp = require_non_null(primal, "primal")?;
        let ht = require_non_null(tangent, "tangent")?;
        let out_slot = require_non_null_mut(out_dual, "out_dual")?;
        let lvl = DiffLevelId::new(level).ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                "DiffLevelId must be non-zero (>= 1)".to_string(),
            )
        })?;
        let dual = DualTensor::new(hp.as_dense().clone(), lvl, ht.as_dense().clone())
            .map_err(map_compute_err)?;
        *out_slot = SynopDualTensorHandle::into_raw(dual);
        Ok(())
    })
}

/// Frees a `SynopDualTensorHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_autograd_dual_free(handle: *mut SynopDualTensorHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `SynopDualTensorHandle::into_raw`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_autograd_dual_nesting_order(
    handle: *const SynopDualTensorHandle,
    out_order: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_order, "out_order")?;
        *out = h.inner.nesting_order() as u32;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_dual_primal(
    handle: *const SynopDualTensorHandle,
    out_primal: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out_slot = require_non_null_mut(out_primal, "out_primal")?;
        *out_slot = SynopTensorHandle::into_raw(h.inner.primal().clone());
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_dual_tangent(
    handle: *const SynopDualTensorHandle,
    level: u32,
    out_tangent: *mut *mut SynopTensorHandle,
    out_found: *mut bool,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out_slot = require_non_null_mut(out_tangent, "out_tangent")?;
        let found_slot = require_non_null_mut(out_found, "out_found")?;
        let Some(lvl) = DiffLevelId::new(level) else {
            *out_slot = core::ptr::null_mut();
            *found_slot = false;
            return Ok(());
        };
        match h.inner.tangent_at(lvl) {
            Some(t) => {
                *out_slot = SynopTensorHandle::into_raw(t.clone());
                *found_slot = true;
            }
            None => {
                *out_slot = core::ptr::null_mut();
                *found_slot = false;
            }
        }
        Ok(())
    })
}

macro_rules! dual_binary_op {
    ($fn_name:ident, $method:ident) => {
        #[no_mangle]
        pub extern "C" fn $fn_name(
            lhs: *const SynopDualTensorHandle,
            rhs: *const SynopDualTensorHandle,
            out_dual: *mut *mut SynopDualTensorHandle,
        ) -> SynopStatus {
            ffi_guard(|| {
                let hl = require_non_null(lhs, "lhs")?;
                let hr = require_non_null(rhs, "rhs")?;
                let out_slot = require_non_null_mut(out_dual, "out_dual")?;
                let ctx = cpu_ctx()?;
                let res = hl.inner.$method(&ctx, &hr.inner).map_err(map_compute_err)?;
                *out_slot = SynopDualTensorHandle::into_raw(res);
                Ok(())
            })
        }
    };
}

macro_rules! dual_unary_op {
    ($fn_name:ident, $method:ident) => {
        #[no_mangle]
        pub extern "C" fn $fn_name(
            x: *const SynopDualTensorHandle,
            out_dual: *mut *mut SynopDualTensorHandle,
        ) -> SynopStatus {
            ffi_guard(|| {
                let hx = require_non_null(x, "x")?;
                let out_slot = require_non_null_mut(out_dual, "out_dual")?;
                let ctx = cpu_ctx()?;
                let res = hx.inner.$method(&ctx).map_err(map_compute_err)?;
                *out_slot = SynopDualTensorHandle::into_raw(res);
                Ok(())
            })
        }
    };
}

dual_binary_op!(synop_autograd_dual_add, add);
dual_binary_op!(synop_autograd_dual_sub, sub);
dual_binary_op!(synop_autograd_dual_mul, mul);
dual_binary_op!(synop_autograd_dual_div, div);
dual_binary_op!(synop_autograd_dual_matmul, matmul);

dual_unary_op!(synop_autograd_dual_recip, recip);
dual_unary_op!(synop_autograd_dual_sin, sin);
dual_unary_op!(synop_autograd_dual_cos, cos);
dual_unary_op!(synop_autograd_dual_exp, exp);
dual_unary_op!(synop_autograd_dual_log, log);
dual_unary_op!(synop_autograd_dual_sqrt, sqrt);
dual_unary_op!(synop_autograd_dual_tanh, tanh);
dual_unary_op!(synop_autograd_dual_sigmoid, sigmoid);
dual_unary_op!(synop_autograd_dual_silu, silu);
dual_unary_op!(synop_autograd_dual_gelu, gelu);
dual_unary_op!(synop_autograd_dual_relu, relu);
dual_unary_op!(synop_autograd_dual_softmax_last, softmax_last);
dual_unary_op!(synop_autograd_dual_sum_all, sum_all);

#[no_mangle]
pub extern "C" fn synop_autograd_dual_scale(
    x: *const SynopDualTensorHandle,
    s: f32,
    out_dual: *mut *mut SynopDualTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_dual, "out_dual")?;
        let ctx = cpu_ctx()?;
        let res = hx.inner.scale(&ctx, s).map_err(map_compute_err)?;
        *out_slot = SynopDualTensorHandle::into_raw(res);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_dual_add_scalar(
    x: *const SynopDualTensorHandle,
    c: f32,
    out_dual: *mut *mut SynopDualTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_dual, "out_dual")?;
        let ctx = cpu_ctx()?;
        let res = hx.inner.add_scalar(&ctx, c).map_err(map_compute_err)?;
        *out_slot = SynopDualTensorHandle::into_raw(res);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_dual_sum_axis(
    x: *const SynopDualTensorHandle,
    dim: usize,
    keepdim: bool,
    out_dual: *mut *mut SynopDualTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_dual, "out_dual")?;
        let ctx = cpu_ctx()?;
        let res = hx
            .inner
            .sum_axis(&ctx, dim, keepdim)
            .map_err(map_compute_err)?;
        *out_slot = SynopDualTensorHandle::into_raw(res);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_dual_reshape(
    x: *const SynopDualTensorHandle,
    dims: *const i64,
    rank: usize,
    out_dual: *mut *mut SynopDualTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let dims_s = require_slice(dims, rank, "dims")?;
        let out_slot = require_non_null_mut(out_dual, "out_dual")?;
        let res = hx.inner.reshape(dims_s).map_err(map_compute_err)?;
        *out_slot = SynopDualTensorHandle::into_raw(res);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_dual_transpose(
    x: *const SynopDualTensorHandle,
    dim0: usize,
    dim1: usize,
    out_dual: *mut *mut SynopDualTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_dual, "out_dual")?;
        let ctx = cpu_ctx()?;
        let res = hx
            .inner
            .transpose(&ctx, dim0, dim1)
            .map_err(map_compute_err)?;
        *out_slot = SynopDualTensorHandle::into_raw(res);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_dual_pow_u32(
    x: *const SynopDualTensorHandle,
    exp: u32,
    out_dual: *mut *mut SynopDualTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_dual, "out_dual")?;
        let ctx = cpu_ctx()?;
        let res = hx.inner.pow_u32(&ctx, exp).map_err(map_compute_err)?;
        *out_slot = SynopDualTensorHandle::into_raw(res);
        Ok(())
    })
}

/// Forward-mode Jacobian-Vector Product `jvp(func, primal, tangent)` -> `(out_primal, out_tangent)`.
#[no_mangle]
pub extern "C" fn synop_autograd_jvp(
    func: SynopDualFn,
    user_data: *mut c_void,
    primal: *const SynopTensorHandle,
    tangent: *const SynopTensorHandle,
    out_primal: *mut *mut SynopTensorHandle,
    out_tangent: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hp = require_non_null(primal, "primal")?;
        let ht = require_non_null(tangent, "tangent")?;
        let out_p = require_non_null_mut(out_primal, "out_primal")?;
        let out_t = require_non_null_mut(out_tangent, "out_tangent")?;
        let ctx = cpu_ctx()?;
        let err_slot: RefCell<Option<(SynopStatus, String)>> = RefCell::new(None);
        let res = rust_jvp(
            &ctx,
            |_c, d| invoke_dual_c_callback(func, user_data, d, &err_slot, "jvp callback"),
            hp.as_dense(),
            ht.as_dense(),
        );
        if let Some(e) = err_slot.into_inner() {
            return Err(e);
        }
        let (p, t) = res.map_err(map_compute_err)?;
        *out_p = SynopTensorHandle::into_raw(p);
        *out_t = SynopTensorHandle::into_raw(t);
        Ok(())
    })
}

/// Arbitrary k-th order directional derivative `D^order_v f(x)` via nested forward-mode `DualTensor`.
#[no_mangle]
pub extern "C" fn synop_autograd_kth_directional_derivative(
    func: SynopDualFn,
    user_data: *mut c_void,
    primal: *const SynopTensorHandle,
    direction: *const SynopTensorHandle,
    order: usize,
    out_deriv: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hp = require_non_null(primal, "primal")?;
        let hd = require_non_null(direction, "direction")?;
        let out_slot = require_non_null_mut(out_deriv, "out_deriv")?;
        let ctx = cpu_ctx()?;
        let err_slot: RefCell<Option<(SynopStatus, String)>> = RefCell::new(None);
        let res = rust_kth_directional_derivative(
            &ctx,
            |_c, d| {
                invoke_dual_c_callback(
                    func,
                    user_data,
                    d,
                    &err_slot,
                    "kth_directional_derivative callback",
                )
            },
            hp.as_dense(),
            hd.as_dense(),
            order,
        );
        if let Some(e) = err_slot.into_inner() {
            return Err(e);
        }
        *out_slot = SynopTensorHandle::into_raw(res.map_err(map_compute_err)?);
        Ok(())
    })
}

/// Exact Physics-Informed Neural Network (PINN) derivatives `(u, du/dx, d^2u/dx^2)` along `direction`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_autograd_pinn_pde_derivatives(
    func: SynopDualFn,
    user_data: *mut c_void,
    coords: *const SynopTensorHandle,
    direction: *const SynopTensorHandle,
    out_u: *mut *mut SynopTensorHandle,
    out_d1: *mut *mut SynopTensorHandle,
    out_d2: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hc = require_non_null(coords, "coords")?;
        let hd = require_non_null(direction, "direction")?;
        let slot_u = require_non_null_mut(out_u, "out_u")?;
        let slot_d1 = require_non_null_mut(out_d1, "out_d1")?;
        let slot_d2 = require_non_null_mut(out_d2, "out_d2")?;
        let ctx = cpu_ctx()?;
        let err_slot: RefCell<Option<(SynopStatus, String)>> = RefCell::new(None);
        let res = rust_pinn_pde_derivatives(
            &ctx,
            |_c, d| {
                invoke_dual_c_callback(
                    func,
                    user_data,
                    d,
                    &err_slot,
                    "pinn_pde_derivatives callback",
                )
            },
            hc.as_dense(),
            hd.as_dense(),
        );
        if let Some(e) = err_slot.into_inner() {
            return Err(e);
        }
        let (u, d1, d2) = res.map_err(map_compute_err)?;
        *slot_u = SynopTensorHandle::into_raw(u);
        *slot_d1 = SynopTensorHandle::into_raw(d1);
        *slot_d2 = SynopTensorHandle::into_raw(d2);
        Ok(())
    })
}

/// Exact Hessian-vector product `H(x) @ v` via forward-mode JVP of `grad_fn(dual)`.
#[no_mangle]
pub extern "C" fn synop_autograd_hvp(
    grad_fn: SynopDualFn,
    user_data: *mut c_void,
    point: *const SynopTensorHandle,
    vector: *const SynopTensorHandle,
    out_hv: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hp = require_non_null(point, "point")?;
        let hv = require_non_null(vector, "vector")?;
        let out_slot = require_non_null_mut(out_hv, "out_hv")?;
        let ctx = cpu_ctx()?;
        let err_slot: RefCell<Option<(SynopStatus, String)>> = RefCell::new(None);
        let res = rust_jvp(
            &ctx,
            |_c, d| invoke_dual_c_callback(grad_fn, user_data, d, &err_slot, "hvp callback"),
            hp.as_dense(),
            hv.as_dense(),
        );
        if let Some(e) = err_slot.into_inner() {
            return Err(e);
        }
        let (_, tangent) = res.map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(tangent);
        Ok(())
    })
}

/// Matrix-free Hessian-vector product `H(x) @ v` backed by `HvpLinearOperator` (`impl LinearOperator`).
#[no_mangle]
pub extern "C" fn synop_autograd_hvp_quadratic(
    hessian_matrix: *const SynopTensorHandle,
    point: *const SynopTensorHandle,
    vector: *const SynopTensorHandle,
    out_hv: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hh = require_non_null(hessian_matrix, "hessian_matrix")?;
        let hp = require_non_null(point, "point")?;
        let hv = require_non_null(vector, "vector")?;
        let out_slot = require_non_null_mut(out_hv, "out_hv")?;
        let ctx = cpu_ctx()?;
        let h_mat = hh.as_dense().clone();
        let p_ref = hp.as_dense();
        let is_1d = p_ref.rank() == 1;
        let n = p_ref.dims()[0] as i64;
        let op = HvpLinearOperator::new(p_ref.clone(), move |c, dual| {
            let h_dual = DualTensor::constant(h_mat.clone());
            if is_1d {
                let col = dual.reshape(&[n, 1])?;
                let out = h_dual.matmul(c, &col)?;
                out.reshape(&[n])
            } else {
                h_dual.matmul(c, dual)
            }
        });
        let v_l2 = L2Tensor::from_dense(hv.as_dense().clone());
        let out = op
            .matvec(&ctx, &v_l2)
            .map_err(|e| (SYNOP_ERR_COMPUTE, format!("HvpLinearOperator error: {e:?}")))?;
        *out_slot = SynopTensorHandle::into_raw(out.into_dense());
        Ok(())
    })
}

// ============================================================================
// 7. Implicit Function Theorem (`ImplicitIftSolver`) & Neural ODE (`NeuralOdeAdjoint`)
// ============================================================================

/// Creates a `SynopImplicitIftSolverHandle`.
#[no_mangle]
pub extern "C" fn synop_autograd_ift_solver_new(
    max_fwd_iters: usize,
    fwd_tol: f64,
    out_handle: *mut *mut SynopImplicitIftSolverHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let solver = ImplicitIftSolver {
            max_fwd_iters: if max_fwd_iters > 0 { max_fwd_iters } else { 200 },
            fwd_tol: if fwd_tol > 0.0 { fwd_tol } else { 1e-6 },
            ..ImplicitIftSolver::default()
        };
        *out_slot = SynopImplicitIftSolverHandle::into_raw(solver);
        Ok(())
    })
}

/// Frees a `SynopImplicitIftSolverHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_autograd_ift_solver_free(handle: *mut SynopImplicitIftSolverHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `SynopImplicitIftSolverHandle::into_raw`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

/// Finds fixed point `z* = g(z*)` via C99 callback `g_fn`.
#[no_mangle]
pub extern "C" fn synop_autograd_ift_solve_fixed_point(
    solver: *const SynopImplicitIftSolverHandle,
    z0: *const SynopTensorHandle,
    g_fn: SynopTensorUnaryFn,
    user_data: *mut c_void,
    out_z_star: *mut *mut SynopTensorHandle,
    out_info: *mut SynopFixedPointInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let s = require_non_null(solver, "solver")?;
        let hz0 = require_non_null(z0, "z0")?;
        let slot_z = require_non_null_mut(out_z_star, "out_z_star")?;
        let info_ref = require_non_null_mut(out_info, "out_info")?;
        let ctx = cpu_ctx()?;
        let err_slot: RefCell<Option<(SynopStatus, String)>> = RefCell::new(None);
        let res = s.inner.solve_fixed_point(&ctx, hz0.as_dense(), |_c, z| {
            if err_slot.borrow().is_some() {
                return Err(ComputeError::InvalidArgument("solve_fixed_point callback failed"));
            }
            let tmp = SynopTensorHandle { inner: z.clone() };
            let mut out_ptr: *mut SynopTensorHandle = core::ptr::null_mut();
            let st = g_fn(&tmp as *const SynopTensorHandle, user_data, &mut out_ptr);
            if st != SYNOP_OK {
                *err_slot.borrow_mut() = Some((
                    st,
                    format!("solve_fixed_point callback failed with status {st}"),
                ));
                return Err(ComputeError::InvalidArgument("solve_fixed_point callback failed"));
            }
            let Some(nn) = NonNull::new(out_ptr) else {
                *err_slot.borrow_mut() = Some((
                    SYNOP_ERR_NULL_POINTER,
                    "solve_fixed_point callback returned null tensor".to_string(),
                ));
                return Err(ComputeError::InvalidArgument("solve_fixed_point callback returned null"));
            };
            // SAFETY: Per `SynopTensorUnaryFn` contract, `nn` is a newly allocated handle owned by Rust.
            let owned = unsafe { Box::from_raw(nn.as_ptr()) };
            Ok(owned.inner)
        });
        if let Some(e) = err_slot.into_inner() {
            return Err(e);
        }
        let (z_star, iters, residual) = res.map_err(map_compute_err)?;
        *slot_z = SynopTensorHandle::into_raw(z_star);
        *info_ref = SynopFixedPointInfo {
            residual,
            iterations: iters as u32,
            _pad0: 0,
        };
        Ok(())
    })
}

/// Solves exact O(1)-memory implicit gradient `(I - J_z^T) w = dl_dz`, `grad_theta = J_theta^T w` via GMRES.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_autograd_ift_implicit_vjp_linear(
    solver: *const SynopImplicitIftSolverHandle,
    z_star: *const SynopTensorHandle,
    dl_dz: *const SynopTensorHandle,
    jacobian_z_t: *const SynopTensorHandle,
    jacobian_theta_t: *const SynopTensorHandle,
    out_grad_theta: *mut *mut SynopTensorHandle,
    out_info: *mut SynopImplicitVjpInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let s = require_non_null(solver, "solver")?;
        let hz = require_non_null(z_star, "z_star")?;
        let hd = require_non_null(dl_dz, "dl_dz")?;
        let hjz = require_non_null(jacobian_z_t, "jacobian_z_t")?;
        let hjt = require_non_null(jacobian_theta_t, "jacobian_theta_t")?;
        let slot_gt = require_non_null_mut(out_grad_theta, "out_grad_theta")?;
        let info_ref = require_non_null_mut(out_info, "out_info")?;
        let ctx = cpu_ctx()?;
        let jz_t = hjz.as_dense().clone();
        let jt_t = hjt.as_dense().clone();
        let (grad_theta, gmres_iters, residual) = s
            .inner
            .implicit_vjp(
                &ctx,
                hz.as_dense(),
                hd.as_dense(),
                move |c, v| matvec_dense(c, &jz_t, v),
                move |c, w| matvec_dense(c, &jt_t, w),
            )
            .map_err(map_compute_err)?;
        *slot_gt = SynopTensorHandle::into_raw(grad_theta);
        *info_ref = SynopImplicitVjpInfo {
            residual,
            gmres_iters,
            _pad0: 0,
        };
        Ok(())
    })
}

/// Creates a `SynopNeuralOdeAdjointHandle` with `num_steps` RK4 substeps.
#[no_mangle]
pub extern "C" fn synop_autograd_ode_adjoint_new(
    num_steps: usize,
    out_handle: *mut *mut SynopNeuralOdeAdjointHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = SynopNeuralOdeAdjointHandle::into_raw(NeuralOdeAdjoint::new(num_steps));
        Ok(())
    })
}

/// Frees a `SynopNeuralOdeAdjointHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_autograd_ode_adjoint_free(handle: *mut SynopNeuralOdeAdjointHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `SynopNeuralOdeAdjointHandle::into_raw`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_autograd_ode_adjoint_num_steps(
    handle: *const SynopNeuralOdeAdjointHandle,
    out_steps: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_steps, "out_steps")?;
        *out = h.inner.num_steps;
        Ok(())
    })
}

/// Integrates `dz/dt = f(z, t)` from `t0` to `t1` using RK4 with C99 callback `f_fn`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_autograd_ode_integrate_rk4(
    ode: *const SynopNeuralOdeAdjointHandle,
    z0: *const SynopTensorHandle,
    t0: f32,
    t1: f32,
    f_fn: SynopOdeDynamicsFn,
    user_data: *mut c_void,
    out_z1: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(ode, "ode")?;
        let hz0 = require_non_null(z0, "z0")?;
        let out_slot = require_non_null_mut(out_z1, "out_z1")?;
        let ctx = cpu_ctx()?;
        let err_slot: RefCell<Option<(SynopStatus, String)>> = RefCell::new(None);
        let res = h
            .inner
            .integrate_rk4(&ctx, hz0.as_dense(), t0, t1, |_c, z, t| {
                if err_slot.borrow().is_some() {
                    return Err(ComputeError::InvalidArgument("ode f_fn callback failed"));
                }
                let tmp = SynopTensorHandle { inner: z.clone() };
                let mut out_ptr: *mut SynopTensorHandle = core::ptr::null_mut();
                let st = f_fn(&tmp as *const SynopTensorHandle, t, user_data, &mut out_ptr);
                if st != SYNOP_OK {
                    *err_slot.borrow_mut() =
                        Some((st, format!("ode f_fn callback failed with status {st}")));
                    return Err(ComputeError::InvalidArgument("ode f_fn callback failed"));
                }
                let Some(nn) = NonNull::new(out_ptr) else {
                    *err_slot.borrow_mut() = Some((
                        SYNOP_ERR_NULL_POINTER,
                        "ode f_fn callback returned null".to_string(),
                    ));
                    return Err(ComputeError::InvalidArgument("ode f_fn returned null"));
                };
                // SAFETY: Per `SynopOdeDynamicsFn` contract, `nn` is a newly allocated handle owned by Rust.
                let owned = unsafe { Box::from_raw(nn.as_ptr()) };
                Ok(owned.inner)
            });
        if let Some(e) = err_slot.into_inner() {
            return Err(e);
        }
        *out_slot = SynopTensorHandle::into_raw(res.map_err(map_compute_err)?);
        Ok(())
    })
}

/// O(1)-memory backward augmented adjoint ODE (`t1 -> t0`) via C99 callbacks.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_autograd_ode_backward_adjoint(
    ode: *const SynopNeuralOdeAdjointHandle,
    z1: *const SynopTensorHandle,
    dl_dz1: *const SynopTensorHandle,
    theta_dims: *const i64,
    theta_rank: usize,
    t0: f32,
    t1: f32,
    f_fn: SynopOdeDynamicsFn,
    vjp_z_fn: SynopOdeVjpFn,
    vjp_theta_fn: SynopOdeVjpFn,
    user_data: *mut c_void,
    out_z0_reconstructed: *mut *mut SynopTensorHandle,
    out_grad_z0: *mut *mut SynopTensorHandle,
    out_grad_theta: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(ode, "ode")?;
        let hz1 = require_non_null(z1, "z1")?;
        let hd = require_non_null(dl_dz1, "dl_dz1")?;
        let t_dims = require_slice(theta_dims, theta_rank, "theta_dims")?;
        let slot_z0 = require_non_null_mut(out_z0_reconstructed, "out_z0_reconstructed")?;
        let slot_gz0 = require_non_null_mut(out_grad_z0, "out_grad_z0")?;
        let slot_gt = require_non_null_mut(out_grad_theta, "out_grad_theta")?;
        let ctx = cpu_ctx()?;
        let err_slot: RefCell<Option<(SynopStatus, String)>> = RefCell::new(None);
        let res = h.inner.backward_adjoint(
            &ctx,
            hz1.as_dense(),
            hd.as_dense(),
            t_dims,
            t0,
            t1,
            |_c, z, t| {
                if err_slot.borrow().is_some() {
                    return Err(ComputeError::InvalidArgument("ode backward f_fn failed"));
                }
                let tmp = SynopTensorHandle { inner: z.clone() };
                let mut out_ptr: *mut SynopTensorHandle = core::ptr::null_mut();
                let st = f_fn(&tmp as *const SynopTensorHandle, t, user_data, &mut out_ptr);
                if st != SYNOP_OK {
                    *err_slot.borrow_mut() =
                        Some((st, format!("ode backward f_fn failed with status {st}")));
                    return Err(ComputeError::InvalidArgument("ode backward f_fn failed"));
                }
                let Some(nn) = NonNull::new(out_ptr) else {
                    *err_slot.borrow_mut() = Some((
                        SYNOP_ERR_NULL_POINTER,
                        "ode backward f_fn returned null".to_string(),
                    ));
                    return Err(ComputeError::InvalidArgument("ode backward f_fn returned null"));
                };
                // SAFETY: Per `SynopOdeDynamicsFn` contract, `nn` is a newly allocated handle owned by Rust.
                Ok(unsafe { Box::from_raw(nn.as_ptr()) }.inner)
            },
            |_c, z, az, t| {
                if err_slot.borrow().is_some() {
                    return Err(ComputeError::InvalidArgument("ode backward vjp_z failed"));
                }
                let tz = SynopTensorHandle { inner: z.clone() };
                let taz = SynopTensorHandle { inner: az.clone() };
                let mut out_ptr: *mut SynopTensorHandle = core::ptr::null_mut();
                let st = vjp_z_fn(
                    &tz as *const SynopTensorHandle,
                    &taz as *const SynopTensorHandle,
                    t,
                    user_data,
                    &mut out_ptr,
                );
                if st != SYNOP_OK {
                    *err_slot.borrow_mut() =
                        Some((st, format!("ode backward vjp_z failed with status {st}")));
                    return Err(ComputeError::InvalidArgument("ode backward vjp_z failed"));
                }
                let Some(nn) = NonNull::new(out_ptr) else {
                    *err_slot.borrow_mut() = Some((
                        SYNOP_ERR_NULL_POINTER,
                        "ode backward vjp_z returned null".to_string(),
                    ));
                    return Err(ComputeError::InvalidArgument("ode backward vjp_z returned null"));
                };
                // SAFETY: Per `SynopOdeVjpFn` contract, `nn` is a newly allocated handle owned by Rust.
                Ok(unsafe { Box::from_raw(nn.as_ptr()) }.inner)
            },
            |_c, z, az, t| {
                if err_slot.borrow().is_some() {
                    return Err(ComputeError::InvalidArgument("ode backward vjp_theta failed"));
                }
                let tz = SynopTensorHandle { inner: z.clone() };
                let taz = SynopTensorHandle { inner: az.clone() };
                let mut out_ptr: *mut SynopTensorHandle = core::ptr::null_mut();
                let st = vjp_theta_fn(
                    &tz as *const SynopTensorHandle,
                    &taz as *const SynopTensorHandle,
                    t,
                    user_data,
                    &mut out_ptr,
                );
                if st != SYNOP_OK {
                    *err_slot.borrow_mut() =
                        Some((st, format!("ode backward vjp_theta failed with status {st}")));
                    return Err(ComputeError::InvalidArgument("ode backward vjp_theta failed"));
                }
                let Some(nn) = NonNull::new(out_ptr) else {
                    *err_slot.borrow_mut() = Some((
                        SYNOP_ERR_NULL_POINTER,
                        "ode backward vjp_theta returned null".to_string(),
                    ));
                    return Err(ComputeError::InvalidArgument(
                        "ode backward vjp_theta returned null",
                    ));
                };
                // SAFETY: Per `SynopOdeVjpFn` contract, `nn` is a newly allocated handle owned by Rust.
                Ok(unsafe { Box::from_raw(nn.as_ptr()) }.inner)
            },
        );
        if let Some(e) = err_slot.into_inner() {
            return Err(e);
        }
        let (z0_rec, gz0, gtheta) = res.map_err(map_compute_err)?;
        *slot_z0 = SynopTensorHandle::into_raw(z0_rec);
        *slot_gz0 = SynopTensorHandle::into_raw(gz0);
        *slot_gt = SynopTensorHandle::into_raw(gtheta);
        Ok(())
    })
}

// ============================================================================
// 8. Live 55-Symbol Runtime Capability Catalog
// ============================================================================

/// Populates `SynopAutogradRuntimeCatalog` with compile-time witness over all 55 `synop-autograd`
/// `pub use` symbols.
#[no_mangle]
#[allow(clippy::type_complexity)]
pub extern "C" fn synop_autograd_runtime_catalog(
    out: *mut SynopAutogradRuntimeCatalog,
) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out, "out")?;
        let _verified_witness: Option<VerifiedGrads<'static>> = None;
        let _type_witness: Option<(
            (
                DiffLevelId,
                DualTensor,
                ForwardDualGuard,
                ImplicitIftSolver,
                NeuralOdeAdjoint,
                GradStore,
                NodeId,
                Tape,
                TrackedTensor,
            ),
            (
                Adadelta,
                AdadeltaConfig,
                Adafactor,
                AdafactorConfig,
                Adagrad,
                AdagradConfig,
                Adam,
                AdamConfig,
                AdamW,
                AdamWConfig,
                GradAccumulator,
                GradScaler,
                Lbfgs,
                LbfgsConfig,
                Lion,
                LionConfig,
            ),
            (
                Muon,
                MuonConfig,
                NAdam,
                NAdamConfig,
                OptimizerStateDict,
                ParamGroup,
                RAdam,
                RAdamConfig,
                Rmsprop,
                RmspropConfig,
                Sgd,
                SgdConfig,
                Box<dyn Optimizer>,
                Box<dyn LrScheduler>,
            ),
            (
                CosineAnnealingWarmRestarts,
                CosineWarmupScheduler,
                ExponentialLR,
                LinearLR,
                MultiStepLR,
                OneCycleLR,
                PolynomialLR,
                ReduceLROnPlateau,
                StepLR,
            ),
        )> = None;
        *out_ref = SynopAutogradRuntimeCatalog {
            exported_symbol_count: 55,
            optimizer_count: 12,
            scheduler_count: 9,
            max_forward_dual_nesting: ForwardDualGuard::MAX_NESTING_DEPTH as u32,
            forward_dual_guard_bytes: core::mem::size_of::<ForwardDualGuard>() as u32,
            diff_level_id_bytes: core::mem::size_of::<DiffLevelId>() as u32,
        };
        Ok(())
    })
}
