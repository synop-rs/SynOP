use core::cell::RefCell;
use core::ffi::{CStr, c_char, c_void};
use core::ptr::NonNull;
use synop_autograd::{
    Adadelta, Adafactor, Adagrad, Adam, AdamW, DualTensor, ForwardDualGuard, GradAccumulator,
    GradScaler, GradStore, ImplicitIftSolver, Lbfgs, Lion, Muon, NAdam, NeuralOdeAdjoint,
    Optimizer, OptimizerStateDict, ParamGroup, RAdam, ReduceLROnPlateau, Rmsprop, Sgd, Tape,
    TrackedTensor,
};
use synop_compute::{
    ComputeContext, ComputeError, ComputeResult, DenseTensor, LossReduction,
    matmul as rust_matmul,
};
use synop_dtype::DomainScalarError;
use crate::SynopTensorHandle;
use crate::firewall::{
    FfiResult, SYNOP_ERR_INVALID_ARG, SYNOP_ERR_NON_FINITE, SYNOP_ERR_NULL_POINTER,
    SYNOP_ERR_OUT_OF_DOMAIN, SYNOP_OK, SynopStatus, require_non_null, require_slice,
    require_slice_mut,
};

// ============================================================================
// Internal Helpers
// ============================================================================

#[inline]
pub(super) fn map_domain_err(e: DomainScalarError) -> (SynopStatus, String) {
    match e {
        DomainScalarError::NonFinite(nf) => (SYNOP_ERR_NON_FINITE, format!("non-finite: {nf}")),
        DomainScalarError::OutOfDomain(msg) => (SYNOP_ERR_OUT_OF_DOMAIN, msg.to_string()),
    }
}

#[inline]
pub(super) fn require_cstr<'a>(ptr: *const c_char, name: &str) -> FfiResult<&'a str> {
    let nn = NonNull::new(ptr as *mut c_char)
        .ok_or_else(|| (SYNOP_ERR_NULL_POINTER, format!("null C string pointer: {name}")))?;
    // SAFETY: `nn` was verified non-null above; caller guarantees a valid NUL-terminated C string
    // living for the duration of this FFI call.
    let cstr = unsafe { CStr::from_ptr(nn.as_ptr()) };
    cstr.to_str()
        .map_err(|e| (SYNOP_ERR_INVALID_ARG, format!("invalid UTF-8 in {name}: {e}")))
}

#[inline]
pub(super) fn write_cstr_buf(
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
pub(super) fn parse_reduction_tag(tag: u32) -> FfiResult<LossReduction> {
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

pub(super) fn collect_const_tensors(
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

pub(super) fn collect_mut_tensor_ptrs(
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

pub(super) fn write_back_mut_tensors(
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

pub(super) fn matvec_dense(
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

pub(super) fn invoke_dual_c_callback(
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
    pub(super) inner: Tape,
}

impl SynopTapeHandle {
    pub(super) fn into_raw(inner: Tape) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

/// Opaque 8-byte C handle owning a `synop_autograd::TrackedTensor`.
pub struct SynopTrackedTensorHandle {
    pub(super) inner: TrackedTensor,
}

impl SynopTrackedTensorHandle {
    pub(super) fn into_raw(inner: TrackedTensor) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

/// Opaque 8-byte C handle owning a `synop_autograd::GradStore`.
pub struct SynopGradStoreHandle {
    pub(super) inner: GradStore,
}

impl SynopGradStoreHandle {
    pub(super) fn into_raw(inner: GradStore) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

/// Opaque 8-byte C handle owning a `synop_autograd::ParamGroup`.
pub struct SynopParamGroupHandle {
    pub(super) inner: ParamGroup,
}

impl SynopParamGroupHandle {
    pub(super) fn into_raw(inner: ParamGroup) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

/// Opaque 8-byte C handle owning a `synop_autograd::OptimizerStateDict`.
pub struct SynopOptimizerStateDictHandle {
    pub(super) inner: OptimizerStateDict,
}

impl SynopOptimizerStateDictHandle {
    pub(super) fn into_raw(inner: OptimizerStateDict) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

pub(super) enum OptimizerInner {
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
    pub(super) inner: OptimizerInner,
}

impl SynopOptimizerHandle {
    pub(super) fn into_raw(inner: OptimizerInner) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

/// Opaque 8-byte C handle owning a `synop_autograd::Muon` optimizer.
pub struct SynopMuonHandle {
    pub(super) inner: Muon,
}

impl SynopMuonHandle {
    pub(super) fn into_raw(inner: Muon) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

/// Opaque 8-byte C handle owning a `synop_autograd::Lbfgs` optimizer.
pub struct SynopLbfgsHandle {
    pub(super) inner: Lbfgs,
}

impl SynopLbfgsHandle {
    pub(super) fn into_raw(inner: Lbfgs) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

/// Opaque 8-byte C handle owning a `synop_autograd::GradScaler`.
pub struct SynopGradScalerHandle {
    pub(super) inner: GradScaler,
}

impl SynopGradScalerHandle {
    pub(super) fn into_raw(inner: GradScaler) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

/// Opaque 8-byte C handle owning a `synop_autograd::GradAccumulator`.
pub struct SynopGradAccumulatorHandle {
    pub(super) inner: GradAccumulator,
    pub(super) tensor_count: usize,
}

impl SynopGradAccumulatorHandle {
    pub(super) fn into_raw(inner: GradAccumulator) -> *mut Self {
        Box::into_raw(Box::new(Self {
            inner,
            tensor_count: 0,
        }))
    }
}

/// Opaque 8-byte C handle owning a `synop_autograd::ReduceLROnPlateau` scheduler.
pub struct SynopReduceLrOnPlateauHandle {
    pub(super) inner: ReduceLROnPlateau,
}

impl SynopReduceLrOnPlateauHandle {
    pub(super) fn into_raw(inner: ReduceLROnPlateau) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

/// Opaque 8-byte C handle owning a `synop_autograd::DualTensor`.
pub struct SynopDualTensorHandle {
    pub(super) inner: DualTensor,
}

impl SynopDualTensorHandle {
    pub(super) fn into_raw(inner: DualTensor) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

/// Opaque 8-byte C handle owning a thread-local `synop_autograd::ForwardDualGuard` scope token.
pub struct SynopForwardDualGuardHandle {
    pub(super) inner: ForwardDualGuard,
}

impl SynopForwardDualGuardHandle {
    pub(super) fn into_raw(inner: ForwardDualGuard) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

/// Opaque 8-byte C handle owning a `synop_autograd::ImplicitIftSolver`.
pub struct SynopImplicitIftSolverHandle {
    pub(super) inner: ImplicitIftSolver,
}

impl SynopImplicitIftSolverHandle {
    pub(super) fn into_raw(inner: ImplicitIftSolver) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

/// Opaque 8-byte C handle owning a `synop_autograd::NeuralOdeAdjoint`.
pub struct SynopNeuralOdeAdjointHandle {
    pub(super) inner: NeuralOdeAdjoint,
}

impl SynopNeuralOdeAdjointHandle {
    pub(super) fn into_raw(inner: NeuralOdeAdjoint) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

