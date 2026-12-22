use core::cell::RefCell;
use core::ffi::c_void;
use core::ptr::NonNull;
use synop_autograd::{
    DiffLevelId, DualTensor, ForwardDualGuard, HvpLinearOperator, jvp as rust_jvp,
    kth_directional_derivative as rust_kth_directional_derivative,
    pinn_pde_derivatives as rust_pinn_pde_derivatives,
};
use synop_tensor::{LinearOperator, Tensor as L2Tensor};
use crate::{SynopTensorHandle, cpu_ctx};
use crate::firewall::{
    SYNOP_ERR_COMPUTE, SYNOP_ERR_INVALID_ARG, SynopStatus, ffi_guard, map_compute_err,
    require_non_null, require_non_null_mut, require_slice,
};

use super::types::{
    SynopDualFn, SynopDualTensorHandle, SynopForwardDualGuardHandle, invoke_dual_c_callback,
};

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

