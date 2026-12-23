//! Node-API v9 bindings for Layer 1 Algebra (`PrimeField`, `SO3`, `SE3`, `AlgebraEngine`),
//! Layer 2 Geometry (`MetricTensor`, `wedge_product`), and Layer 3 Analysis (`Domain`, `Manifold`,
//! `SpaceSpec`, `vector_norm`, `quadrature_nodes_weights`).

use napi::bindgen_prelude::*;
use napi_derive::napi;

use synop_autograd::{
    AlgebraEngine, Manifold, MetricTensor, NormKind, PrimeField, QuadratureRule, SE3, SO3,
    quadrature_nodes_weights, vector_norm, wedge_product,
};

fn compute_err(e: synop_compute::ComputeError) -> Error {
    Error::from_reason(format!("{e:?}"))
}

fn parse_norm(kind: &str) -> Result<NormKind> {
    match kind.to_ascii_lowercase().as_str() {
        "l1" | "1" => Ok(NormKind::L1),
        "l2" | "2" => Ok(NormKind::L2),
        "linf" | "inf" | "max" => Ok(NormKind::Linf),
        other => Err(Error::from_reason(format!(
            "unknown norm kind '{other}' (expected 'l1', 'l2', 'linf')"
        ))),
    }
}

fn parse_quad_rule(rule: &str) -> Result<QuadratureRule> {
    match rule.to_ascii_lowercase().as_str() {
        "trapezoid" | "trap" => Ok(QuadratureRule::Trapezoid),
        "simpson" => Ok(QuadratureRule::Simpson),
        "gauss_legendre4" | "gl4" | "gauss" => Ok(QuadratureRule::GaussLegendre4),
        other => Err(Error::from_reason(format!(
            "unknown quadrature rule '{other}' (expected 'trapezoid', 'simpson', 'gauss_legendre4')"
        ))),
    }
}

#[napi(object)]
pub struct QuadraturePoint {
    pub node: f64,
    pub weight: f64,
}

#[napi]
pub fn algebra_prime_field_mul(p: BigInt, a: BigInt, b: BigInt) -> Result<BigInt> {
    let (_, pv, _) = p.get_u64();
    let (_, av, _) = a.get_u64();
    let (_, bv, _) = b.get_u64();
    let gf = PrimeField::new(pv).map_err(compute_err)?;
    Ok(BigInt::from(gf.mul(av, bv)))
}

#[napi]
pub fn algebra_prime_field_inv(p: BigInt, a: BigInt) -> Result<BigInt> {
    let (_, pv, _) = p.get_u64();
    let (_, av, _) = a.get_u64();
    let gf = PrimeField::new(pv).map_err(compute_err)?;
    let inv = gf.inv(av).map_err(compute_err)?;
    Ok(BigInt::from(inv))
}

#[napi]
pub fn algebra_so3_exp_map(omega: Vec<f64>) -> Result<Vec<f64>> {
    if omega.len() != 3 {
        return Err(Error::from_reason("algebra_so3_exp_map: expected 3-element omega"));
    }
    let r = SO3::exp_map([omega[0], omega[1], omega[2]]).map_err(compute_err)?;
    Ok(r.r.to_vec())
}

#[napi]
pub fn algebra_so3_log_map(r: Vec<f64>) -> Result<Vec<f64>> {
    if r.len() != 9 {
        return Err(Error::from_reason("algebra_so3_log_map: expected 9-element matrix"));
    }
    let mut arr = [0.0f64; 9];
    arr.copy_from_slice(&r);
    let so3 = SO3::from_matrix(arr, 1e-5).map_err(compute_err)?;
    Ok(so3.log_map().to_vec())
}

#[napi]
pub fn algebra_so3_fold_chain(matrices: Vec<Vec<f64>>) -> Result<Vec<f64>> {
    let mut rs = Vec::with_capacity(matrices.len());
    for m in matrices {
        if m.len() != 9 {
            return Err(Error::from_reason("algebra_so3_fold_chain: each matrix must have 9 elements"));
        }
        let mut arr = [0.0f64; 9];
        arr.copy_from_slice(&m);
        rs.push(SO3::from_matrix(arr, 1e-5).map_err(compute_err)?);
    }
    Ok(AlgebraEngine::fold_so3_chain(&rs).r.to_vec())
}

#[napi]
pub fn algebra_se3_act(r: Vec<f64>, t: Vec<f64>, p: Vec<f64>) -> Result<Vec<f64>> {
    if r.len() != 9 || t.len() != 3 || p.len() != 3 {
        return Err(Error::from_reason("algebra_se3_act: expected r[9], t[3], p[3]"));
    }
    let mut arr = [0.0f64; 9];
    arr.copy_from_slice(&r);
    let rot = SO3::from_matrix(arr, 1e-5).map_err(compute_err)?;
    let g = SE3::new(rot, [t[0], t[1], t[2]]).map_err(compute_err)?;
    Ok(g.act([p[0], p[1], p[2]]).to_vec())
}

#[napi]
pub fn geometry_metric_lower_index(dim: u32, g: Vec<f64>, v_contra: Vec<f64>) -> Result<Vec<f64>> {
    let m = MetricTensor::new(dim as usize, g).map_err(compute_err)?;
    m.lower_index(&v_contra).map_err(compute_err)
}

#[napi]
pub fn geometry_metric_raise_index(dim: u32, g: Vec<f64>, v_cov: Vec<f64>) -> Result<Vec<f64>> {
    let m = MetricTensor::new(dim as usize, g).map_err(compute_err)?;
    m.raise_index(&v_cov).map_err(compute_err)
}

#[napi]
pub fn geometry_wedge_product(u: Vec<f64>, v: Vec<f64>) -> Result<Vec<f64>> {
    wedge_product(&u, &v).map_err(compute_err)
}

#[napi]
pub fn analysis_simplex_project(x: Vec<f64>) -> Result<Vec<f64>> {
    Manifold::Simplex.project(&x).map_err(compute_err)
}

#[napi]
pub fn analysis_sphere_riemannian_step(x: Vec<f64>, grad: Vec<f64>, lr: f64) -> Result<Vec<f64>> {
    Manifold::Sphere
        .riemannian_step(&x, &grad, lr)
        .map_err(compute_err)
}

#[napi]
pub fn analysis_birkhoff_project(n: u32, sinkhorn_iters: u32, x: Vec<f64>) -> Result<Vec<f64>> {
    Manifold::Birkhoff {
        n: n as usize,
        sinkhorn_iters: sinkhorn_iters as usize,
    }
    .project(&x)
    .map_err(compute_err)
}

#[napi]
pub fn analysis_birkhoff_riemannian_step(
    n: u32,
    sinkhorn_iters: u32,
    x: Vec<f64>,
    grad: Vec<f64>,
    lr: f64,
) -> Result<Vec<f64>> {
    Manifold::Birkhoff {
        n: n as usize,
        sinkhorn_iters: sinkhorn_iters as usize,
    }
    .riemannian_step(&x, &grad, lr)
    .map_err(compute_err)
}

#[napi]
pub fn analysis_vector_norm(x: Vec<f64>, kind: Option<String>) -> Result<f64> {
    let k = parse_norm(kind.as_deref().unwrap_or("l2"))?;
    vector_norm(&x, k).map_err(compute_err)
}

#[napi]
pub fn analysis_quadrature_nodes_weights(
    a: f64,
    b: f64,
    n_panels: u32,
    rule: Option<String>,
) -> Result<Vec<QuadraturePoint>> {
    let qrule = parse_quad_rule(rule.as_deref().unwrap_or("gauss_legendre4"))?;
    let pts = quadrature_nodes_weights(a, b, n_panels as usize, qrule).map_err(compute_err)?;
    Ok(pts
        .into_iter()
        .map(|(node, weight)| QuadraturePoint { node, weight })
        .collect())
}
