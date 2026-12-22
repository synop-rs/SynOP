use core::ffi::c_char;
use core::ptr::NonNull;
use synop_compute::DenseTensor;
use synop_nn::{
    AttentionResidualConnection, BirkhoffProjector, GatedResidualConnection, HyperConnection,
    ManifoldHyperConnection, RaonHelmertRadialProjector, ResidualConnection,
    ResidualStreamState, SinkhornKnoppProjector, StandardResidual,
    build_helmert_basis as rust_build_helmert_basis, join_param_path as rust_join_param_path,
};
use crate::{SynopTensorHandle, cpu_ctx};
use crate::firewall::{
    SYNOP_ERR_INVALID_ARG, SYNOP_ERR_NULL_POINTER, SynopStatus, ffi_guard, map_compute_err,
    require_non_null, require_non_null_mut, require_slice,
};

use super::handles::{
    ResidualConnInner, SynopNnAttnResidualHandle, SynopNnRaonProjectorHandle,
    SynopNnResidualConnHandle, SynopNnSinkhornProjectorHandle,
};
use super::types::{SynopNnRaonProjectionMetrics, require_cstr, write_cstr_buf, write_slice_out};

// ============================================================================
// 2. Residual Highways & Birkhoff Polytope (Raon-Helmert / Sinkhorn / mHC / AttnRes)
// ============================================================================

#[no_mangle]
pub extern "C" fn synop_nn_build_helmert_basis(
    n: usize,
    out_buf: *mut f32,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let q = rust_build_helmert_basis(n).map_err(map_compute_err)?;
        write_slice_out(&q, out_buf, cap, out_len, "out_buf")
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_join_param_path(
    prefix_cstr: *const c_char,
    name_cstr: *const c_char,
    out_buf: *mut c_char,
    buf_cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let prefix = require_cstr(prefix_cstr, "prefix_cstr")?;
        let name = require_cstr(name_cstr, "name_cstr")?;
        let joined = rust_join_param_path(prefix, name);
        write_cstr_buf(&joined, out_buf, buf_cap, out_len)
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_raon_projector_new(
    num_branches: usize,
    eta: f32,
    out_handle: *mut *mut SynopNnRaonProjectorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let p = RaonHelmertRadialProjector::new(num_branches, eta).map_err(map_compute_err)?;
        *out_slot = SynopNnRaonProjectorHandle::into_raw(p);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_raon_projector_param_len(
    handle: *const SynopNnRaonProjectorHandle,
    out_param_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_param_len, "out_param_len")?;
        *out = h.inner.param_len();
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_raon_projector_project(
    handle: *const SynopNnRaonProjectorHandle,
    z_params: *const f32,
    z_len: usize,
    out_matrix: *mut f32,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let z = require_slice(z_params, z_len, "z_params")?;
        let mat = h.inner.project(z).map_err(map_compute_err)?;
        write_slice_out(&mat, out_matrix, cap, out_len, "out_matrix")
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_nn_raon_projector_project_detailed(
    handle: *const SynopNnRaonProjectorHandle,
    z_params: *const f32,
    z_len: usize,
    eta_override: f32,
    has_eta_override: bool,
    out_matrix: *mut f32,
    cap: usize,
    out_len: *mut usize,
    out_metrics: *mut SynopNnRaonProjectionMetrics,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let z = require_slice(z_params, z_len, "z_params")?;
        let eta_opt = if has_eta_override {
            Some(eta_override)
        } else {
            None
        };
        let (mat, _phi, _e, rho, gamma) = h
            .inner
            .project_detailed(z, eta_opt)
            .map_err(map_compute_err)?;
        write_slice_out(&mat, out_matrix, cap, out_len, "out_matrix")?;
        if let Some(om) = NonNull::new(out_metrics) {
            // SAFETY: `om` is non-null and writable.
            unsafe {
                *om.as_ptr() = SynopNnRaonProjectionMetrics {
                    rho: rho as f64,
                    gamma: gamma as f64,
                };
            }
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_sinkhorn_projector_new(
    num_branches: usize,
    iters: usize,
    out_handle: *mut *mut SynopNnSinkhornProjectorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let p = SinkhornKnoppProjector::new(num_branches, iters).map_err(map_compute_err)?;
        *out_slot = SynopNnSinkhornProjectorHandle::into_raw(p);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_sinkhorn_projector_project(
    handle: *const SynopNnSinkhornProjectorHandle,
    params: *const f32,
    len: usize,
    out_matrix: *mut f32,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let p = require_slice(params, len, "params")?;
        let mat = h.inner.project(p).map_err(map_compute_err)?;
        write_slice_out(&mat, out_matrix, cap, out_len, "out_matrix")
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_residual_standard_new(
    out_handle: *mut *mut SynopNnResidualConnHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot =
            SynopNnResidualConnHandle::into_raw(ResidualConnInner::Standard(StandardResidual));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_residual_hyper_new(
    num_branches: usize,
    seed: u64,
    out_handle: *mut *mut SynopNnResidualConnHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let hc = HyperConnection::new(num_branches, seed).map_err(map_compute_err)?;
        *out_slot = SynopNnResidualConnHandle::into_raw(ResidualConnInner::Hyper(hc));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_residual_gated_new(
    d_model: usize,
    num_branches: usize,
    seed: u64,
    out_handle: *mut *mut SynopNnResidualConnHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let gr = GatedResidualConnection::new(&ctx, d_model, num_branches, seed)
            .map_err(map_compute_err)?;
        *out_slot = SynopNnResidualConnHandle::into_raw(ResidualConnInner::Gated(gr));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_residual_mhc_raon_new(
    num_branches: usize,
    eta: f32,
    seed: u64,
    out_handle: *mut *mut SynopNnResidualConnHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let mhc = ManifoldHyperConnection::new_raon_helmert(num_branches, eta, seed)
            .map_err(map_compute_err)?;
        *out_slot = SynopNnResidualConnHandle::into_raw(ResidualConnInner::Manifold(mhc));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_residual_mhc_sinkhorn_new(
    num_branches: usize,
    iters: usize,
    seed: u64,
    out_handle: *mut *mut SynopNnResidualConnHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let mhc = ManifoldHyperConnection::new_sinkhorn(num_branches, iters, seed)
            .map_err(map_compute_err)?;
        *out_slot = SynopNnResidualConnHandle::into_raw(ResidualConnInner::Manifold(mhc));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_residual_name(
    handle: *const SynopNnResidualConnHandle,
    out_buf: *mut c_char,
    buf_cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let name = match &h.inner {
            ResidualConnInner::Standard(c) => c.connection_name(),
            ResidualConnInner::Hyper(c) => c.connection_name(),
            ResidualConnInner::Gated(c) => c.connection_name(),
            ResidualConnInner::Manifold(c) => c.connection_name(),
        };
        write_cstr_buf(name, out_buf, buf_cap, out_len)
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_residual_num_branches(
    handle: *const SynopNnResidualConnHandle,
    out_num_branches: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_num_branches, "out_num_branches")?;
        *out = match &h.inner {
            ResidualConnInner::Standard(c) => c.num_branches(),
            ResidualConnInner::Hyper(c) => c.num_branches(),
            ResidualConnInner::Gated(c) => c.num_branches(),
            ResidualConnInner::Manifold(c) => c.num_branches(),
        };
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_residual_apply_step(
    handle: *const SynopNnResidualConnHandle,
    x: *const SynopTensorHandle,
    sublayer_out: *const SynopTensorHandle,
    out_y: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hx = require_non_null(x, "x")?;
        let hs = require_non_null(sublayer_out, "sublayer_out")?;
        let out_slot = require_non_null_mut(out_y, "out_y")?;
        let ctx = cpu_ctx()?;
        let y = match &h.inner {
            ResidualConnInner::Standard(c) => {
                let st = ResidualStreamState::single(hx.as_dense().clone());
                let merged = c
                    .merge_sublayer_output(&ctx, &st, hs.as_dense())
                    .map_err(map_compute_err)?;
                c.collapse_to_single(&ctx, &merged)
                    .map_err(map_compute_err)?
            }
            ResidualConnInner::Hyper(c) => {
                let st = ResidualStreamState::init_multi_branch(
                    &ctx,
                    hx.as_dense(),
                    c.num_branches(),
                )
                .map_err(map_compute_err)?;
                let merged = c
                    .merge_sublayer_output(&ctx, &st, hs.as_dense())
                    .map_err(map_compute_err)?;
                c.collapse_to_single(&ctx, &merged)
                    .map_err(map_compute_err)?
            }
            ResidualConnInner::Gated(c) => {
                let st = ResidualStreamState::init_multi_branch(
                    &ctx,
                    hx.as_dense(),
                    c.num_branches(),
                )
                .map_err(map_compute_err)?;
                let merged = c
                    .merge_sublayer_output(&ctx, &st, hs.as_dense())
                    .map_err(map_compute_err)?;
                c.collapse_to_single(&ctx, &merged)
                    .map_err(map_compute_err)?
            }
            ResidualConnInner::Manifold(c) => {
                let st = ResidualStreamState::init_multi_branch(
                    &ctx,
                    hx.as_dense(),
                    c.num_branches(),
                )
                .map_err(map_compute_err)?;
                let merged = c
                    .merge_sublayer_output(&ctx, &st, hs.as_dense())
                    .map_err(map_compute_err)?;
                c.collapse_to_single(&ctx, &merged)
                    .map_err(map_compute_err)?
            }
        };
        *out_slot = SynopTensorHandle::into_raw(y);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_residual_mhc_mixing_matrix(
    handle: *const SynopNnResidualConnHandle,
    out_matrix: *mut f32,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let mhc = match &h.inner {
            ResidualConnInner::Manifold(m) => m,
            _ => {
                return Err((
                    SYNOP_ERR_INVALID_ARG,
                    "mixing_matrix is only supported on ManifoldHyperConnection handles"
                        .to_string(),
                ))
            }
        };
        let mat = mhc.mixing_matrix().map_err(map_compute_err)?;
        write_slice_out(&mat, out_matrix, cap, out_len, "out_matrix")
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_attn_residual_full_new(
    d_model: usize,
    seed: u64,
    out_handle: *mut *mut SynopNnAttnResidualHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = SynopNnAttnResidualHandle::into_raw(
            AttentionResidualConnection::full_attn_res(d_model, seed),
        );
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_attn_residual_block_new(
    d_model: usize,
    seed: u64,
    out_handle: *mut *mut SynopNnAttnResidualHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = SynopNnAttnResidualHandle::into_raw(
            AttentionResidualConnection::block_attn_res(d_model, seed),
        );
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_attn_residual_attend(
    handle: *const SynopNnAttnResidualHandle,
    candidates: *const *const SynopTensorHandle,
    count: usize,
    out_y: *mut *mut SynopTensorHandle,
    out_weights: *mut f32,
    weights_cap: usize,
    out_weights_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let ptrs = require_slice(candidates, count, "candidates")?;
        let out_slot = require_non_null_mut(out_y, "out_y")?;
        let ctx = cpu_ctx()?;
        let mut refs: Vec<&DenseTensor> = Vec::with_capacity(count);
        for (i, &p) in ptrs.iter().enumerate() {
            let nn = NonNull::new(p as *mut SynopTensorHandle).ok_or_else(|| {
                (
                    SYNOP_ERR_NULL_POINTER,
                    format!("null candidate handle at index {i}"),
                )
            })?;
            // SAFETY: `nn` is non-null and points to a live `SynopTensorHandle` for this call.
            refs.push(unsafe { nn.as_ref().as_dense() });
        }
        let (y, weights) = h
            .inner
            .attend_over_depth(&ctx, &refs)
            .map_err(map_compute_err)?;
        if !out_weights.is_null() || !out_weights_len.is_null() {
            write_slice_out(
                &weights,
                out_weights,
                weights_cap,
                out_weights_len,
                "out_weights",
            )?;
        }
        *out_slot = SynopTensorHandle::into_raw(y);
        Ok(())
    })
}

