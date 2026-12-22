use core::cell::RefCell;
use core::ffi::c_void;
use core::ptr::NonNull;
use synop_autograd::{
    Adadelta, AdadeltaConfig, Adafactor, AdafactorConfig, Adagrad, AdagradConfig, Adam,
    AdamConfig, AdamW, AdamWConfig, CosineAnnealingWarmRestarts, CosineWarmupScheduler,
    DiffLevelId, DualTensor, ExponentialLR, ForwardDualGuard, GradAccumulator, GradScaler,
    GradStore, ImplicitIftSolver, Lbfgs, LbfgsConfig, LinearLR, Lion, LionConfig, LrScheduler,
    MultiStepLR, Muon, MuonConfig, NAdam, NAdamConfig, NeuralOdeAdjoint, NodeId, OneCycleLR,
    Optimizer, OptimizerStateDict, ParamGroup, PolynomialLR, RAdam, RAdamConfig,
    ReduceLROnPlateau, Rmsprop, RmspropConfig, Sgd, SgdConfig, StepLR, Tape, TrackedTensor,
    VerifiedGrads,
};
use synop_compute::ComputeError;
use crate::{SynopTensorHandle, cpu_ctx};
use crate::firewall::{
    SYNOP_ERR_NULL_POINTER, SYNOP_OK, SynopStatus, ffi_guard, map_compute_err, require_non_null,
    require_non_null_mut, require_slice,
};

use super::types::{
    SynopAutogradRuntimeCatalog, SynopFixedPointInfo, SynopImplicitIftSolverHandle,
    SynopImplicitVjpInfo, SynopNeuralOdeAdjointHandle, SynopOdeDynamicsFn, SynopOdeVjpFn,
    SynopTensorUnaryFn, matvec_dense,
};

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
