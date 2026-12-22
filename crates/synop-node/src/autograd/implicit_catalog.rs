use std::cell::RefCell;

use napi::bindgen_prelude::*;
use napi_derive::napi;

use synop_autograd::{
    Adadelta, AdadeltaConfig, Adafactor, AdafactorConfig, Adagrad, AdagradConfig, Adam,
    AdamConfig, AdamW, AdamWConfig, CosineAnnealingWarmRestarts, CosineWarmupScheduler,
    DiffLevelId, DualTensor, ExponentialLR, ForwardDualGuard, GradAccumulator, GradScaler,
    GradStore, ImplicitIftSolver, Lbfgs, LbfgsConfig, LinearLR, Lion, LionConfig, LrScheduler,
    MultiStepLR, Muon, MuonConfig, NAdam, NAdamConfig, NeuralOdeAdjoint, NodeId, OneCycleLR,
    Optimizer, OptimizerStateDict, ParamGroup, PolynomialLR, RAdam, RAdamConfig,
    ReduceLROnPlateau, Rmsprop, RmspropConfig, Sgd, SgdConfig, StepLR, Tape, TrackedTensor,
};
use synop_compute::{ComputeError, DenseTensor};

use crate::{NativeTensor, compute_err, cpu_ctx};

use super::common::matvec_dense;

#[napi]
pub struct NativeFixedPointResult {
    z_star: DenseTensor,
    iterations: u32,
    residual: f64,
}

#[napi]
impl NativeFixedPointResult {
    #[napi]
    pub fn z_star(&self) -> NativeTensor {
        NativeTensor::from_inner(self.z_star.clone())
    }

    #[napi(getter)]
    pub fn iterations(&self) -> u32 {
        self.iterations
    }

    #[napi(getter)]
    pub fn residual(&self) -> f64 {
        self.residual
    }
}

#[napi]
pub struct NativeImplicitVjpResult {
    grad_theta: DenseTensor,
    gmres_iters: u32,
    residual: f64,
}

#[napi]
impl NativeImplicitVjpResult {
    #[napi]
    pub fn grad_theta(&self) -> NativeTensor {
        NativeTensor::from_inner(self.grad_theta.clone())
    }

    #[napi(getter)]
    pub fn gmres_iters(&self) -> u32 {
        self.gmres_iters
    }

    #[napi(getter)]
    pub fn residual(&self) -> f64 {
        self.residual
    }
}

#[napi]
pub struct NativeImplicitIftSolver {
    inner: ImplicitIftSolver,
}

#[napi]
impl NativeImplicitIftSolver {
    #[napi(constructor)]
    pub fn new(max_fwd_iters: Option<u32>, fwd_tol: Option<f64>) -> Self {
        let mut inner = ImplicitIftSolver::default();
        if let Some(m) = max_fwd_iters {
            inner.max_fwd_iters = m as usize;
        }
        if let Some(t) = fwd_tol {
            inner.fwd_tol = t;
        }
        Self { inner }
    }

    /// Finds fixed point `z* = g(z*)` using JS callback `gFn(z: NativeTensor) -> NativeTensor`.
    #[napi]
    pub fn solve_fixed_point(
        &self,
        z0: &NativeTensor,
        g_fn: JsFunction,
    ) -> Result<NativeFixedPointResult> {
        let ctx = cpu_ctx()?;
        let err_slot: RefCell<Option<Error>> = RefCell::new(None);
        let res = self.inner.solve_fixed_point(&ctx, z0.tensor_ref()?, |_c, z| {
            if err_slot.borrow().is_some() {
                return Err(ComputeError::InvalidArgument(
                    "solve_fixed_point JS callback failed",
                ));
            }
            match g_fn.call1::<NativeTensor, ClassInstance<NativeTensor>>(
                NativeTensor::from_inner(z.clone()),
            ) {
                Ok(out) => match out.tensor_ref() {
                    Ok(t) => Ok(t.clone()),
                    Err(e) => {
                        *err_slot.borrow_mut() = Some(e);
                        Err(ComputeError::InvalidArgument(
                            "solve_fixed_point callback returned disposed tensor",
                        ))
                    }
                },
                Err(e) => {
                    *err_slot.borrow_mut() = Some(e);
                    Err(ComputeError::InvalidArgument(
                        "solve_fixed_point JS callback failed",
                    ))
                }
            }
        });
        if let Some(e) = err_slot.into_inner() {
            return Err(e);
        }
        let (z_star, iters, residual) = res.map_err(compute_err)?;
        Ok(NativeFixedPointResult {
            z_star,
            iterations: iters as u32,
            residual,
        })
    }

    /// Solves exact O(1)-memory implicit gradient `(I - J_z^T) w = dl_dz`, `grad_theta = J_theta^T w` via GMRES.
    #[napi]
    pub fn implicit_vjp_linear(
        &self,
        z_star: &NativeTensor,
        dl_dz: &NativeTensor,
        jacobian_z_t: &NativeTensor,
        jacobian_theta_t: &NativeTensor,
    ) -> Result<NativeImplicitVjpResult> {
        let ctx = cpu_ctx()?;
        let jz_t = jacobian_z_t.tensor_ref()?.clone();
        let jt_t = jacobian_theta_t.tensor_ref()?.clone();
        let (grad_theta, gmres_iters, residual) = self
            .inner
            .implicit_vjp(
                &ctx,
                z_star.tensor_ref()?,
                dl_dz.tensor_ref()?,
                move |c, v| matvec_dense(c, &jz_t, v),
                move |c, w| matvec_dense(c, &jt_t, w),
            )
            .map_err(compute_err)?;
        Ok(NativeImplicitVjpResult {
            grad_theta,
            gmres_iters,
            residual,
        })
    }
}

#[napi]
pub struct NativeOdeAdjointResult {
    z0_reconstructed: DenseTensor,
    grad_z0: DenseTensor,
    grad_theta: DenseTensor,
}

#[napi]
impl NativeOdeAdjointResult {
    #[napi]
    pub fn z0_reconstructed(&self) -> NativeTensor {
        NativeTensor::from_inner(self.z0_reconstructed.clone())
    }

    #[napi]
    pub fn grad_z0(&self) -> NativeTensor {
        NativeTensor::from_inner(self.grad_z0.clone())
    }

    #[napi]
    pub fn grad_theta(&self) -> NativeTensor {
        NativeTensor::from_inner(self.grad_theta.clone())
    }
}

#[napi]
pub struct NativeNeuralOdeAdjoint {
    inner: NeuralOdeAdjoint,
}

#[napi]
impl NativeNeuralOdeAdjoint {
    #[napi(constructor)]
    pub fn new(num_steps: Option<u32>) -> Self {
        Self {
            inner: NeuralOdeAdjoint::new(num_steps.unwrap_or(16) as usize),
        }
    }

    #[napi(getter)]
    pub fn num_steps(&self) -> u32 {
        self.inner.num_steps as u32
    }

    /// Integrates `dz/dt = f(z, t)` from `t0` to `t1` using RK4 with JS callback `fFn(z, t) -> NativeTensor`.
    #[napi]
    pub fn integrate_rk4(
        &self,
        z0: &NativeTensor,
        t0: f64,
        t1: f64,
        f_fn: JsFunction,
    ) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        let err_slot: RefCell<Option<Error>> = RefCell::new(None);
        let res = self.inner.integrate_rk4(
            &ctx,
            z0.tensor_ref()?,
            t0 as f32,
            t1 as f32,
            |_c, z, t| {
                if err_slot.borrow().is_some() {
                    return Err(ComputeError::InvalidArgument(
                        "integrate_rk4 JS callback failed",
                    ));
                }
                match f_fn.call2::<NativeTensor, f64, ClassInstance<NativeTensor>>(
                    NativeTensor::from_inner(z.clone()),
                    t as f64,
                ) {
                    Ok(out) => match out.tensor_ref() {
                        Ok(ten) => Ok(ten.clone()),
                        Err(e) => {
                            *err_slot.borrow_mut() = Some(e);
                            Err(ComputeError::InvalidArgument(
                                "integrate_rk4 callback returned disposed tensor",
                            ))
                        }
                    },
                    Err(e) => {
                        *err_slot.borrow_mut() = Some(e);
                        Err(ComputeError::InvalidArgument(
                            "integrate_rk4 JS callback failed",
                        ))
                    }
                }
            },
        );
        if let Some(e) = err_slot.into_inner() {
            return Err(e);
        }
        Ok(NativeTensor::from_inner(res.map_err(compute_err)?))
    }

    /// O(1)-memory backward augmented adjoint ODE (`t1 -> t0`) with JS callbacks `fFn(z, t)`,
    /// `vjpZFn(z, az, t)`, and `vjpThetaFn(z, az, t)`.
    #[napi]
    #[allow(clippy::too_many_arguments)]
    pub fn backward_adjoint(
        &self,
        z1: &NativeTensor,
        dl_dz1: &NativeTensor,
        theta_shape: Vec<i64>,
        t0: f64,
        t1: f64,
        f_fn: JsFunction,
        vjp_z_fn: JsFunction,
        vjp_theta_fn: JsFunction,
    ) -> Result<NativeOdeAdjointResult> {
        let ctx = cpu_ctx()?;
        let err_slot: RefCell<Option<Error>> = RefCell::new(None);
        let res = self.inner.backward_adjoint(
            &ctx,
            z1.tensor_ref()?,
            dl_dz1.tensor_ref()?,
            &theta_shape,
            t0 as f32,
            t1 as f32,
            |_c, z, t| {
                if err_slot.borrow().is_some() {
                    return Err(ComputeError::InvalidArgument(
                        "backward_adjoint f_fn JS callback failed",
                    ));
                }
                match f_fn.call2::<NativeTensor, f64, ClassInstance<NativeTensor>>(
                    NativeTensor::from_inner(z.clone()),
                    t as f64,
                ) {
                    Ok(out) => match out.tensor_ref() {
                        Ok(ten) => Ok(ten.clone()),
                        Err(e) => {
                            *err_slot.borrow_mut() = Some(e);
                            Err(ComputeError::InvalidArgument(
                                "backward_adjoint f_fn returned disposed tensor",
                            ))
                        }
                    },
                    Err(e) => {
                        *err_slot.borrow_mut() = Some(e);
                        Err(ComputeError::InvalidArgument(
                            "backward_adjoint f_fn JS callback failed",
                        ))
                    }
                }
            },
            |_c, z, az, t| {
                if err_slot.borrow().is_some() {
                    return Err(ComputeError::InvalidArgument(
                        "backward_adjoint vjp_z JS callback failed",
                    ));
                }
                match vjp_z_fn.call3::<NativeTensor, NativeTensor, f64, ClassInstance<NativeTensor>>(
                    NativeTensor::from_inner(z.clone()),
                    NativeTensor::from_inner(az.clone()),
                    t as f64,
                ) {
                    Ok(out) => match out.tensor_ref() {
                        Ok(ten) => Ok(ten.clone()),
                        Err(e) => {
                            *err_slot.borrow_mut() = Some(e);
                            Err(ComputeError::InvalidArgument(
                                "backward_adjoint vjp_z returned disposed tensor",
                            ))
                        }
                    },
                    Err(e) => {
                        *err_slot.borrow_mut() = Some(e);
                        Err(ComputeError::InvalidArgument(
                            "backward_adjoint vjp_z JS callback failed",
                        ))
                    }
                }
            },
            |_c, z, az, t| {
                if err_slot.borrow().is_some() {
                    return Err(ComputeError::InvalidArgument(
                        "backward_adjoint vjp_theta JS callback failed",
                    ));
                }
                match vjp_theta_fn
                    .call3::<NativeTensor, NativeTensor, f64, ClassInstance<NativeTensor>>(
                        NativeTensor::from_inner(z.clone()),
                        NativeTensor::from_inner(az.clone()),
                        t as f64,
                    ) {
                    Ok(out) => match out.tensor_ref() {
                        Ok(ten) => Ok(ten.clone()),
                        Err(e) => {
                            *err_slot.borrow_mut() = Some(e);
                            Err(ComputeError::InvalidArgument(
                                "backward_adjoint vjp_theta returned disposed tensor",
                            ))
                        }
                    },
                    Err(e) => {
                        *err_slot.borrow_mut() = Some(e);
                        Err(ComputeError::InvalidArgument(
                            "backward_adjoint vjp_theta JS callback failed",
                        ))
                    }
                }
            },
        );
        if let Some(e) = err_slot.into_inner() {
            return Err(e);
        }
        let (z0_reconstructed, grad_z0, grad_theta) = res.map_err(compute_err)?;
        Ok(NativeOdeAdjointResult {
            z0_reconstructed,
            grad_z0,
            grad_theta,
        })
    }
}

#[napi(object)]
pub struct AutogradRuntimeCatalog {
    pub exported_symbol_count: u32,
    pub optimizer_count: u32,
    pub scheduler_count: u32,
    pub max_forward_dual_nesting: u32,
    pub forward_dual_guard_bytes: u32,
    pub diff_level_id_bytes: u32,
    pub optimizers: Vec<String>,
    pub schedulers: Vec<String>,
}

/// Zero-extra-pass fused gradient L2 norm + finite verification + optional in-place clipping.
#[napi]
pub fn autograd_clip_and_verify_grads(grads: Vec<&NativeTensor>, max_norm: f64) -> Result<f64> {
    let ctx = cpu_ctx()?;
    let max_pos = synop_dtype::PositiveF32::try_new(max_norm as f32)
        .map_err(|e| Error::new(Status::InvalidArg, format!("max_norm: {e}")))?;
    let mut owned = Vec::with_capacity(grads.len());
    for g in &grads {
        owned.push(g.tensor_ref()?.clone());
    }
    let verified = synop_autograd::VerifiedGrads::clip_and_verify(&ctx, &mut owned, max_pos)
        .map_err(compute_err)?;
    Ok(verified.total_norm().get() as f64)
}

/// Live Layer 3a autograd capability catalog with compile-time witness over all `synop_autograd` `pub use` symbols.
#[napi]
#[allow(clippy::type_complexity)]
pub fn autograd_runtime_catalog() -> AutogradRuntimeCatalog {
    let _verified_witness: Option<synop_autograd::VerifiedGrads<'static>> = None;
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
    AutogradRuntimeCatalog {
        exported_symbol_count: 54,
        optimizer_count: 12,
        scheduler_count: 9,
        max_forward_dual_nesting: ForwardDualGuard::MAX_NESTING_DEPTH as u32,
        forward_dual_guard_bytes: std::mem::size_of::<ForwardDualGuard>() as u32,
        diff_level_id_bytes: std::mem::size_of::<DiffLevelId>() as u32,
        optimizers: vec![
            "AdamW".to_string(),
            "Adam".to_string(),
            "Sgd".to_string(),
            "Rmsprop".to_string(),
            "Adagrad".to_string(),
            "Adadelta".to_string(),
            "NAdam".to_string(),
            "RAdam".to_string(),
            "Lion".to_string(),
            "Adafactor".to_string(),
            "Muon".to_string(),
            "Lbfgs".to_string(),
        ],
        schedulers: vec![
            "CosineWarmupScheduler".to_string(),
            "StepLR".to_string(),
            "MultiStepLR".to_string(),
            "ExponentialLR".to_string(),
            "LinearLR".to_string(),
            "PolynomialLR".to_string(),
            "OneCycleLR".to_string(),
            "CosineAnnealingWarmRestarts".to_string(),
            "ReduceLROnPlateau".to_string(),
        ],
    }
}
