use std::cell::RefCell;

use napi::bindgen_prelude::*;
use napi_derive::napi;

use synop_autograd::{
    DiffLevelId, DualTensor, ForwardDualGuard, HvpLinearOperator, jvp as rust_jvp,
    kth_directional_derivative as rust_kth_directional_derivative,
    pinn_pde_derivatives as rust_pinn_pde_derivatives,
};
use synop_compute::DenseTensor;
use synop_tensor::{LinearOperator, Tensor as L2Tensor};

use crate::{NativeTensor, compute_err, cpu_ctx};

use super::common::invoke_dual_callback;

// ============================================================================
// Forward-Mode AD (DualTensor, ForwardDualGuard, jvp, kth, PINN, HVP) & Implicit/ODE
// ============================================================================

#[napi]
pub struct NativeDualTensor {
    pub(super) inner: DualTensor,
}

#[napi]
impl NativeDualTensor {
    #[napi(factory)]
    pub fn constant(primal: &NativeTensor) -> Result<Self> {
        Ok(Self {
            inner: DualTensor::constant(primal.tensor_ref()?.clone()),
        })
    }

    #[napi(factory)]
    pub fn new_dual(
        primal: &NativeTensor,
        tangent: &NativeTensor,
        level: Option<u32>,
    ) -> Result<Self> {
        let lvl = DiffLevelId::new(level.unwrap_or(1).max(1)).unwrap();
        Ok(Self {
            inner: DualTensor::new(
                primal.tensor_ref()?.clone(),
                lvl,
                tangent.tensor_ref()?.clone(),
            )
            .map_err(compute_err)?,
        })
    }

    #[napi(getter)]
    pub fn nesting_order(&self) -> u32 {
        self.inner.nesting_order() as u32
    }

    #[napi]
    pub fn primal(&self) -> NativeTensor {
        NativeTensor::from_inner(self.inner.primal().clone())
    }

    #[napi]
    pub fn tangent(&self, level: Option<u32>) -> Option<NativeTensor> {
        let lvl = DiffLevelId::new(level.unwrap_or(1).max(1))?;
        self.inner
            .tangent_at(lvl)
            .cloned()
            .map(NativeTensor::from_inner)
    }

    #[napi]
    pub fn add(&self, rhs: &NativeDualTensor) -> Result<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: self.inner.add(&ctx, &rhs.inner).map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn sub(&self, rhs: &NativeDualTensor) -> Result<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: self.inner.sub(&ctx, &rhs.inner).map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn mul(&self, rhs: &NativeDualTensor) -> Result<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: self.inner.mul(&ctx, &rhs.inner).map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn div(&self, rhs: &NativeDualTensor) -> Result<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: self.inner.div(&ctx, &rhs.inner).map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn matmul(&self, rhs: &NativeDualTensor) -> Result<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: self.inner.matmul(&ctx, &rhs.inner).map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn scale(&self, s: f64) -> Result<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: self.inner.scale(&ctx, s as f32).map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn add_scalar(&self, c: f64) -> Result<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: self.inner.add_scalar(&ctx, c as f32).map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn recip(&self) -> Result<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: self.inner.recip(&ctx).map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn sin(&self) -> Result<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: self.inner.sin(&ctx).map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn cos(&self) -> Result<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: self.inner.cos(&ctx).map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn exp(&self) -> Result<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: self.inner.exp(&ctx).map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn log(&self) -> Result<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: self.inner.log(&ctx).map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn sqrt(&self) -> Result<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: self.inner.sqrt(&ctx).map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn tanh(&self) -> Result<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: self.inner.tanh(&ctx).map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn sigmoid(&self) -> Result<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: self.inner.sigmoid(&ctx).map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn silu(&self) -> Result<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: self.inner.silu(&ctx).map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn gelu(&self) -> Result<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: self.inner.gelu(&ctx).map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn relu(&self) -> Result<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: self.inner.relu(&ctx).map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn softmax_last(&self) -> Result<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: self.inner.softmax_last(&ctx).map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn sum_axis(&self, dim: u32, keepdim: Option<bool>) -> Result<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: self
                .inner
                .sum_axis(&ctx, dim as usize, keepdim.unwrap_or(false))
                .map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn reshape(&self, dims: Vec<i64>) -> Result<Self> {
        Ok(Self {
            inner: self.inner.reshape(&dims).map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn transpose(&self, dim0: u32, dim1: u32) -> Result<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: self
                .inner
                .transpose(&ctx, dim0 as usize, dim1 as usize)
                .map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn pow_u32(&self, exp: u32) -> Result<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: self.inner.pow_u32(&ctx, exp).map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn sum_all(&self) -> Result<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: self.inner.sum_all(&ctx).map_err(compute_err)?,
        })
    }
}

/// Forward-mode nesting guard metadata & lifecycle verifier (`synop_autograd::ForwardDualGuard`).
#[napi]
pub struct NativeForwardDualGuard {
    max_depth: u32,
}

impl Default for NativeForwardDualGuard {
    fn default() -> Self {
        Self::new()
    }
}

#[napi]
impl NativeForwardDualGuard {
    #[napi(constructor)]
    pub fn new() -> Self {
        Self {
            max_depth: ForwardDualGuard::MAX_NESTING_DEPTH as u32,
        }
    }

    #[napi(getter)]
    pub fn max_depth(&self) -> u32 {
        self.max_depth
    }

    #[napi]
    pub fn max_nesting_depth() -> u32 {
        ForwardDualGuard::MAX_NESTING_DEPTH as u32
    }

    #[napi]
    pub fn current_level() -> Option<u32> {
        ForwardDualGuard::current_level().map(DiffLevelId::raw)
    }

    /// Enters `depth` nested forward-AD dual levels and validates stack guard lifecycle.
    #[napi]
    pub fn verify_nested_enter(depth: Option<u32>) -> Result<u32> {
        let d = depth.unwrap_or(1) as usize;
        let mut guards = Vec::with_capacity(d);
        for _ in 0..d {
            guards.push(ForwardDualGuard::enter().map_err(compute_err)?);
        }
        Ok(guards.len() as u32)
    }
}

#[napi]
pub struct NativeJvpResult {
    primal: DenseTensor,
    tangent: DenseTensor,
}

#[napi]
impl NativeJvpResult {
    #[napi]
    pub fn primal(&self) -> NativeTensor {
        NativeTensor::from_inner(self.primal.clone())
    }

    #[napi]
    pub fn tangent(&self) -> NativeTensor {
        NativeTensor::from_inner(self.tangent.clone())
    }
}

/// Forward-mode Jacobian-Vector Product `autogradJvp(fn, primal, tangent)`.
#[napi]
pub fn autograd_jvp(
    func: JsFunction,
    primal: &NativeTensor,
    tangent: &NativeTensor,
) -> Result<NativeJvpResult> {
    let ctx = cpu_ctx()?;
    let err_slot: RefCell<Option<Error>> = RefCell::new(None);
    let res = rust_jvp(
        &ctx,
        |_c, d| invoke_dual_callback(&func, d, &err_slot, "jvp JS callback failed"),
        primal.tensor_ref()?,
        tangent.tensor_ref()?,
    );
    if let Some(e) = err_slot.into_inner() {
        return Err(e);
    }
    let (p, t) = res.map_err(compute_err)?;
    Ok(NativeJvpResult {
        primal: p,
        tangent: t,
    })
}

/// Arbitrary k-th order directional derivative `D^order_v f(x)` via nested forward-mode `DualTensor`.
#[napi]
pub fn autograd_kth_directional_derivative(
    func: JsFunction,
    primal: &NativeTensor,
    direction: &NativeTensor,
    order: Option<u32>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let err_slot: RefCell<Option<Error>> = RefCell::new(None);
    let res = rust_kth_directional_derivative(
        &ctx,
        |_c, d| {
            invoke_dual_callback(
                &func,
                d,
                &err_slot,
                "kth_directional_derivative JS callback failed",
            )
        },
        primal.tensor_ref()?,
        direction.tensor_ref()?,
        order.unwrap_or(2) as usize,
    );
    if let Some(e) = err_slot.into_inner() {
        return Err(e);
    }
    Ok(NativeTensor::from_inner(res.map_err(compute_err)?))
}

#[napi]
pub struct NativePinnDerivatives {
    u: DenseTensor,
    d1: DenseTensor,
    d2: DenseTensor,
}

#[napi]
impl NativePinnDerivatives {
    #[napi]
    pub fn u(&self) -> NativeTensor {
        NativeTensor::from_inner(self.u.clone())
    }

    #[napi]
    pub fn d1(&self) -> NativeTensor {
        NativeTensor::from_inner(self.d1.clone())
    }

    #[napi]
    pub fn d2(&self) -> NativeTensor {
        NativeTensor::from_inner(self.d2.clone())
    }
}

/// Exact Physics-Informed Neural Network (PINN) derivatives `(u, du/dx, d^2u/dx^2)` along `direction`.
#[napi]
pub fn autograd_pinn_pde_derivatives(
    func: JsFunction,
    coords: &NativeTensor,
    direction: &NativeTensor,
) -> Result<NativePinnDerivatives> {
    let ctx = cpu_ctx()?;
    let err_slot: RefCell<Option<Error>> = RefCell::new(None);
    let res = rust_pinn_pde_derivatives(
        &ctx,
        |_c, d| {
            invoke_dual_callback(
                &func,
                d,
                &err_slot,
                "pinn_pde_derivatives JS callback failed",
            )
        },
        coords.tensor_ref()?,
        direction.tensor_ref()?,
    );
    if let Some(e) = err_slot.into_inner() {
        return Err(e);
    }
    let (u, d1, d2) = res.map_err(compute_err)?;
    Ok(NativePinnDerivatives { u, d1, d2 })
}

/// Exact Hessian-vector product `H(x) @ v` via forward-mode JVP of JS gradient callback `gradFn(dual)`.
#[napi]
pub fn autograd_hvp(
    grad_fn: JsFunction,
    point: &NativeTensor,
    vector: &NativeTensor,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let err_slot: RefCell<Option<Error>> = RefCell::new(None);
    let res = rust_jvp(
        &ctx,
        |_c, d| invoke_dual_callback(&grad_fn, d, &err_slot, "hvp grad_fn JS callback failed"),
        point.tensor_ref()?,
        vector.tensor_ref()?,
    );
    if let Some(e) = err_slot.into_inner() {
        return Err(e);
    }
    let (_, hv) = res.map_err(compute_err)?;
    Ok(NativeTensor::from_inner(hv))
}

/// Matrix-free Hessian-vector product `H(x) @ v` backed directly by `synop_autograd::HvpLinearOperator`
/// (`impl synop_tensor::LinearOperator`) for a symmetric quadratic gradient `grad(x) = H @ x`.
#[napi]
pub fn autograd_hvp_quadratic(
    hessian_matrix: &NativeTensor,
    point: &NativeTensor,
    vector: &NativeTensor,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let h_mat = hessian_matrix.tensor_ref()?.clone();
    let p_ref = point.tensor_ref()?;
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
    let v_l2 = L2Tensor::from_dense(vector.tensor_ref()?.clone());
    let out = op
        .matvec(&ctx, &v_l2)
        .map_err(|e| Error::from_reason(format!("HvpLinearOperator error: {e:?}")))?;
    Ok(NativeTensor::from_inner(out.into_dense()))
}
