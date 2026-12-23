//! Pure C99 ABI (`extern "C"`) bindings for Layer 1 Algebra (`PrimeField`, `SO3`, `SE3`),
//! Layer 2 Geometry (`MetricTensor`, `wedge_product`), and Layer 3 Analysis (`Domain`, `Manifold`,
//! `vector_norm`, `quadrature_nodes_weights`).
//!
//! All symbols pass through `crate::firewall::ffi_guard` and `require_non_null`.

use synop_autograd::{
    Manifold, MetricTensor, NormKind, PrimeField, QuadratureRule, SE3, SO3,
    quadrature_nodes_weights, vector_norm, wedge_product,
};

use crate::firewall::{
    SYNOP_ERR_INVALID_ARG, SynopStatus, ffi_guard, map_compute_err, require_non_null_mut,
    require_slice, require_slice_mut,
};

fn slice_f64<'a>(ptr: *const f64, len: usize, name: &str) -> Result<&'a [f64], (SynopStatus, String)> {
    require_slice(ptr, len, name)
}

fn slice_f64_mut<'a>(
    ptr: *mut f64,
    len: usize,
    name: &str,
) -> Result<&'a mut [f64], (SynopStatus, String)> {
    require_slice_mut(ptr, len, name)
}

fn parse_norm_tag(tag: u32) -> Result<NormKind, (SynopStatus, String)> {
    match tag {
        0 => Ok(NormKind::L1),
        1 => Ok(NormKind::L2),
        2 => Ok(NormKind::Linf),
        other => Err((
            SYNOP_ERR_INVALID_ARG,
            format!("unknown NormKind tag {other} (expected 0=L1, 1=L2, 2=Linf)"),
        )),
    }
}

fn parse_quad_rule_tag(tag: u32) -> Result<QuadratureRule, (SynopStatus, String)> {
    match tag {
        0 => Ok(QuadratureRule::Trapezoid),
        1 => Ok(QuadratureRule::Simpson),
        2 => Ok(QuadratureRule::GaussLegendre4),
        other => Err((
            SYNOP_ERR_INVALID_ARG,
            format!("unknown QuadratureRule tag {other} (expected 0=Trapezoid, 1=Simpson, 2=GL4)"),
        )),
    }
}

// ── Layer 1: Algebra (PrimeField, SO3, SE3) ──────────────────────────────────

#[unsafe(no_mangle)]
pub extern "C" fn synop_algebra_prime_field_mul(
    p: u64,
    a: u64,
    b: u64,
    out: *mut u64,
) -> SynopStatus {
    ffi_guard(|| {
        let dst = require_non_null_mut(out, "out")?;
        let gf = PrimeField::new(p).map_err(map_compute_err)?;
        *dst = gf.mul(a, b);
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn synop_algebra_prime_field_inv(p: u64, a: u64, out: *mut u64) -> SynopStatus {
    ffi_guard(|| {
        let dst = require_non_null_mut(out, "out")?;
        let gf = PrimeField::new(p).map_err(map_compute_err)?;
        *dst = gf.inv(a).map_err(map_compute_err)?;
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn synop_algebra_so3_exp_map(
    omega3: *const f64,
    out_r9: *mut f64,
) -> SynopStatus {
    ffi_guard(|| {
        let w = slice_f64(omega3, 3, "omega3")?;
        let dst = slice_f64_mut(out_r9, 9, "out_r9")?;
        let r = SO3::exp_map([w[0], w[1], w[2]]).map_err(map_compute_err)?;
        dst.copy_from_slice(&r.r);
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn synop_algebra_so3_log_map(
    r9: *const f64,
    out_omega3: *mut f64,
) -> SynopStatus {
    ffi_guard(|| {
        let r = slice_f64(r9, 9, "r9")?;
        let dst = slice_f64_mut(out_omega3, 3, "out_omega3")?;
        let mut arr = [0.0f64; 9];
        arr.copy_from_slice(r);
        let so3 = SO3::from_matrix(arr, 1e-5).map_err(map_compute_err)?;
        dst.copy_from_slice(&so3.log_map());
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn synop_algebra_so3_compose(
    r1_9: *const f64,
    r2_9: *const f64,
    out_r9: *mut f64,
) -> SynopStatus {
    ffi_guard(|| {
        let s1 = slice_f64(r1_9, 9, "r1_9")?;
        let s2 = slice_f64(r2_9, 9, "r2_9")?;
        let dst = slice_f64_mut(out_r9, 9, "out_r9")?;
        let mut a1 = [0.0f64; 9];
        let mut a2 = [0.0f64; 9];
        a1.copy_from_slice(s1);
        a2.copy_from_slice(s2);
        let r1 = SO3::from_matrix(a1, 1e-5).map_err(map_compute_err)?;
        let r2 = SO3::from_matrix(a2, 1e-5).map_err(map_compute_err)?;
        dst.copy_from_slice(&r1.compose(&r2).r);
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn synop_algebra_so3_act(
    r9: *const f64,
    v3: *const f64,
    out_v3: *mut f64,
) -> SynopStatus {
    ffi_guard(|| {
        let r = slice_f64(r9, 9, "r9")?;
        let v = slice_f64(v3, 3, "v3")?;
        let dst = slice_f64_mut(out_v3, 3, "out_v3")?;
        let mut arr = [0.0f64; 9];
        arr.copy_from_slice(r);
        let so3 = SO3::from_matrix(arr, 1e-5).map_err(map_compute_err)?;
        dst.copy_from_slice(&so3.act([v[0], v[1], v[2]]));
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn synop_algebra_se3_act(
    r9: *const f64,
    t3: *const f64,
    p3: *const f64,
    out_p3: *mut f64,
) -> SynopStatus {
    ffi_guard(|| {
        let r = slice_f64(r9, 9, "r9")?;
        let t = slice_f64(t3, 3, "t3")?;
        let p = slice_f64(p3, 3, "p3")?;
        let dst = slice_f64_mut(out_p3, 3, "out_p3")?;
        let mut arr = [0.0f64; 9];
        arr.copy_from_slice(r);
        let rot = SO3::from_matrix(arr, 1e-5).map_err(map_compute_err)?;
        let g = SE3::new(rot, [t[0], t[1], t[2]]).map_err(map_compute_err)?;
        dst.copy_from_slice(&g.act([p[0], p[1], p[2]]));
        Ok(())
    })
}

// ── Layer 2: Geometry (MetricTensor, wedge_product) ──────────────────────────

#[unsafe(no_mangle)]
pub extern "C" fn synop_geometry_metric_lower_index(
    dim: usize,
    g: *const f64,
    v_contra: *const f64,
    out_cov: *mut f64,
) -> SynopStatus {
    ffi_guard(|| {
        let g_sl = slice_f64(g, dim * dim, "g")?;
        let v_sl = slice_f64(v_contra, dim, "v_contra")?;
        let dst = slice_f64_mut(out_cov, dim, "out_cov")?;
        let m = MetricTensor::new(dim, g_sl.to_vec()).map_err(map_compute_err)?;
        let res = m.lower_index(v_sl).map_err(map_compute_err)?;
        dst.copy_from_slice(&res);
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn synop_geometry_metric_raise_index(
    dim: usize,
    g: *const f64,
    v_cov: *const f64,
    out_contra: *mut f64,
) -> SynopStatus {
    ffi_guard(|| {
        let g_sl = slice_f64(g, dim * dim, "g")?;
        let v_sl = slice_f64(v_cov, dim, "v_cov")?;
        let dst = slice_f64_mut(out_contra, dim, "out_contra")?;
        let m = MetricTensor::new(dim, g_sl.to_vec()).map_err(map_compute_err)?;
        let res = m.raise_index(v_sl).map_err(map_compute_err)?;
        dst.copy_from_slice(&res);
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn synop_geometry_metric_det(
    dim: usize,
    g: *const f64,
    out_det: *mut f64,
) -> SynopStatus {
    ffi_guard(|| {
        let g_sl = slice_f64(g, dim * dim, "g")?;
        let dst = require_non_null_mut(out_det, "out_det")?;
        let m = MetricTensor::new(dim, g_sl.to_vec()).map_err(map_compute_err)?;
        *dst = m.det();
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn synop_geometry_wedge_product(
    dim: usize,
    u: *const f64,
    v: *const f64,
    out_mat: *mut f64,
) -> SynopStatus {
    ffi_guard(|| {
        let u_sl = slice_f64(u, dim, "u")?;
        let v_sl = slice_f64(v, dim, "v")?;
        let dst = slice_f64_mut(out_mat, dim * dim, "out_mat")?;
        let w = wedge_product(u_sl, v_sl).map_err(map_compute_err)?;
        dst.copy_from_slice(&w);
        Ok(())
    })
}

// ── Layer 3: Analysis (Manifold, Norm, Quadrature) ───────────────────────────

#[unsafe(no_mangle)]
pub extern "C" fn synop_analysis_simplex_project(
    dim: usize,
    x: *const f64,
    out: *mut f64,
) -> SynopStatus {
    ffi_guard(|| {
        let x_sl = slice_f64(x, dim, "x")?;
        let dst = slice_f64_mut(out, dim, "out")?;
        let proj = Manifold::Simplex.project(x_sl).map_err(map_compute_err)?;
        dst.copy_from_slice(&proj);
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn synop_analysis_sphere_riemannian_step(
    dim: usize,
    x: *const f64,
    grad: *const f64,
    lr: f64,
    out: *mut f64,
) -> SynopStatus {
    ffi_guard(|| {
        let x_sl = slice_f64(x, dim, "x")?;
        let g_sl = slice_f64(grad, dim, "grad")?;
        let dst = slice_f64_mut(out, dim, "out")?;
        let moved = Manifold::Sphere
            .riemannian_step(x_sl, g_sl, lr)
            .map_err(map_compute_err)?;
        dst.copy_from_slice(&moved);
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn synop_analysis_birkhoff_project(
    n: usize,
    sinkhorn_iters: usize,
    x: *const f64,
    out: *mut f64,
) -> SynopStatus {
    ffi_guard(|| {
        let len = n * n;
        let x_sl = slice_f64(x, len, "x")?;
        let dst = slice_f64_mut(out, len, "out")?;
        let proj = Manifold::Birkhoff { n, sinkhorn_iters }
            .project(x_sl)
            .map_err(map_compute_err)?;
        dst.copy_from_slice(&proj);
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn synop_analysis_birkhoff_riemannian_step(
    n: usize,
    sinkhorn_iters: usize,
    x: *const f64,
    grad: *const f64,
    lr: f64,
    out: *mut f64,
) -> SynopStatus {
    ffi_guard(|| {
        let len = n * n;
        let x_sl = slice_f64(x, len, "x")?;
        let g_sl = slice_f64(grad, len, "grad")?;
        let dst = slice_f64_mut(out, len, "out")?;
        let moved = Manifold::Birkhoff { n, sinkhorn_iters }
            .riemannian_step(x_sl, g_sl, lr)
            .map_err(map_compute_err)?;
        dst.copy_from_slice(&moved);
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn synop_analysis_vector_norm(
    dim: usize,
    x: *const f64,
    norm_kind: u32,
    out: *mut f64,
) -> SynopStatus {
    ffi_guard(|| {
        let x_sl = slice_f64(x, dim, "x")?;
        let dst = require_non_null_mut(out, "out")?;
        let kind = parse_norm_tag(norm_kind)?;
        *dst = vector_norm(x_sl, kind).map_err(map_compute_err)?;
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn synop_analysis_quadrature_nodes_weights(
    a: f64,
    b: f64,
    n_panels: usize,
    rule_tag: u32,
    out_nodes: *mut f64,
    out_weights: *mut f64,
    capacity: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let rule = parse_quad_rule_tag(rule_tag)?;
        let pts = quadrature_nodes_weights(a, b, n_panels, rule).map_err(map_compute_err)?;
        let len_dst = require_non_null_mut(out_len, "out_len")?;
        if pts.len() > capacity {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("quadrature output buffer capacity {capacity} < required {}", pts.len()),
            ));
        }
        let n_dst = slice_f64_mut(out_nodes, pts.len(), "out_nodes")?;
        let w_dst = slice_f64_mut(out_weights, pts.len(), "out_weights")?;
        for (i, (node, weight)) in pts.iter().enumerate() {
            n_dst[i] = *node;
            w_dst[i] = *weight;
        }
        *len_dst = pts.len();
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::firewall::SYNOP_OK;

    #[test]
    fn c99_ffi_algebra_geometry_and_analysis_roundtrip() {
        let mut inv = 0u64;
        assert_eq!(synop_algebra_prime_field_inv(17, 5, &mut inv), SYNOP_OK);
        let mut prod = 0u64;
        assert_eq!(synop_algebra_prime_field_mul(17, 5, inv, &mut prod), SYNOP_OK);
        assert_eq!(prod, 1);

        let omega = [0.2, -0.3, 0.4];
        let mut r = [0.0f64; 9];
        let mut omega_back = [0.0f64; 3];
        assert_eq!(synop_algebra_so3_exp_map(omega.as_ptr(), r.as_mut_ptr()), SYNOP_OK);
        assert_eq!(synop_algebra_so3_log_map(r.as_ptr(), omega_back.as_mut_ptr()), SYNOP_OK);
        for i in 0..3 {
            assert!((omega[i] - omega_back[i]).abs() < 1e-10);
        }

        let g = [2.0, 0.0, 0.0, 4.0];
        let mut det = 0.0f64;
        assert_eq!(synop_geometry_metric_det(2, g.as_ptr(), &mut det), SYNOP_OK);
        assert!((det - 8.0).abs() < 1e-12);

        let x = [2.0, 1.0, 1.0, 3.0];
        let mut birk = [0.0f64; 4];
        assert_eq!(synop_analysis_birkhoff_project(2, 25, x.as_ptr(), birk.as_mut_ptr()), SYNOP_OK);
        assert!(((birk[0] + birk[1]) - 1.0).abs() < 1e-8);
        assert!(((birk[0] + birk[2]) - 1.0).abs() < 1e-8);
    }
}
