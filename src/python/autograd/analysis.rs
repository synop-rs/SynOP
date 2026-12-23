//! PyO3 bindings for `synop_autograd::analysis`: `Domain`, `Manifold`, `vector_norm`, `vector_distance`.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use synop_autograd::{Domain, Manifold, NormKind, vector_distance, vector_norm};
use synop_dtype::{PhiloxRng, RngDomain};

use super::compute_err;

fn parse_norm_kind(s: &str) -> PyResult<NormKind> {
    match s.to_ascii_lowercase().as_str() {
        "l1" | "1" => Ok(NormKind::L1),
        "l2" | "2" => Ok(NormKind::L2),
        "linf" | "inf" | "max" => Ok(NormKind::Linf),
        other => Err(PyValueError::new_err(format!(
            "unknown norm kind '{other}' (expected 'l1', 'l2', 'linf')"
        ))),
    }
}

#[pyclass(name = "Domain")]
#[derive(Clone)]
pub struct PyDomain {
    pub(crate) inner: Domain,
}

#[pymethods]
impl PyDomain {
    #[staticmethod]
    fn interval(low: f64, high: f64) -> PyResult<Self> {
        Ok(Self {
            inner: Domain::interval(low, high).map_err(compute_err)?,
        })
    }

    #[staticmethod]
    fn box_domain(low: Vec<f64>, high: Vec<f64>) -> PyResult<Self> {
        Ok(Self {
            inner: Domain::box_domain(low, high).map_err(compute_err)?,
        })
    }

    #[staticmethod]
    fn ball(center: Vec<f64>, radius: f64) -> PyResult<Self> {
        Ok(Self {
            inner: Domain::ball(center, radius).map_err(compute_err)?,
        })
    }

    #[staticmethod]
    fn simplex(dim: usize) -> PyResult<Self> {
        Ok(Self {
            inner: Domain::simplex(dim).map_err(compute_err)?,
        })
    }

    #[staticmethod]
    fn positive_cone(dim: usize) -> PyResult<Self> {
        Ok(Self {
            inner: Domain::positive_cone(dim).map_err(compute_err)?,
        })
    }

    #[getter]
    fn dim(&self) -> usize {
        self.inner.dim()
    }

    #[pyo3(signature = (x, tol=1e-9))]
    fn contains(&self, x: Vec<f64>, tol: f64) -> PyResult<bool> {
        self.inner.contains(&x, tol).map_err(compute_err)
    }

    fn project(&self, x: Vec<f64>) -> PyResult<Vec<f64>> {
        self.inner.project(&x).map_err(compute_err)
    }

    fn measure(&self) -> Option<f64> {
        self.inner.measure()
    }

    #[pyo3(signature = (n_samples, seed=42))]
    fn sample_uniform(&self, n_samples: usize, seed: u64) -> PyResult<Vec<Vec<f64>>> {
        let mut rng = PhiloxRng::from_seed(seed, RngDomain::DATA_SHUFFLE);
        let mut out = Vec::with_capacity(n_samples);
        for _ in 0..n_samples {
            out.push(self.inner.sample_uniform(&mut rng).map_err(compute_err)?);
        }
        Ok(out)
    }

    fn __repr__(&self) -> String {
        format!("{:?}", self.inner)
    }
}

#[pyclass(name = "Manifold")]
#[derive(Clone, Copy)]
pub struct PyManifold {
    pub(crate) inner: Manifold,
}

#[pymethods]
impl PyManifold {
    #[staticmethod]
    fn euclidean() -> Self {
        Self {
            inner: Manifold::Euclidean,
        }
    }

    #[staticmethod]
    fn sphere() -> Self {
        Self {
            inner: Manifold::Sphere,
        }
    }

    #[staticmethod]
    fn simplex() -> Self {
        Self {
            inner: Manifold::Simplex,
        }
    }

    #[staticmethod]
    #[pyo3(signature = (n, sinkhorn_iters=25))]
    fn birkhoff(n: usize, sinkhorn_iters: usize) -> Self {
        Self {
            inner: Manifold::Birkhoff { n, sinkhorn_iters },
        }
    }

    fn project(&self, x: Vec<f64>) -> PyResult<Vec<f64>> {
        self.inner.project(&x).map_err(compute_err)
    }

    fn tangent_project(&self, x: Vec<f64>, g: Vec<f64>) -> PyResult<Vec<f64>> {
        self.inner.tangent_project(&x, &g).map_err(compute_err)
    }

    fn retract(&self, x: Vec<f64>, v: Vec<f64>) -> PyResult<Vec<f64>> {
        self.inner.retract(&x, &v).map_err(compute_err)
    }

    fn geodesic_dist(&self, x: Vec<f64>, y: Vec<f64>) -> PyResult<f64> {
        self.inner.geodesic_dist(&x, &y).map_err(compute_err)
    }

    fn vector_transport(&self, x_next: Vec<f64>, v: Vec<f64>) -> PyResult<Vec<f64>> {
        self.inner.vector_transport(&x_next, &v).map_err(compute_err)
    }

    fn riemannian_step(&self, x: Vec<f64>, euclid_grad: Vec<f64>, lr: f64) -> PyResult<Vec<f64>> {
        self.inner
            .riemannian_step(&x, &euclid_grad, lr)
            .map_err(compute_err)
    }

    fn __repr__(&self) -> String {
        format!("{:?}", self.inner)
    }
}

#[pyfunction]
#[pyo3(signature = (x, kind="l2"))]
pub fn py_vector_norm(x: Vec<f64>, kind: &str) -> PyResult<f64> {
    let k = parse_norm_kind(kind)?;
    vector_norm(&x, k).map_err(compute_err)
}

#[pyfunction]
#[pyo3(signature = (x, y, kind="l2"))]
pub fn py_vector_distance(x: Vec<f64>, y: Vec<f64>, kind: &str) -> PyResult<f64> {
    let k = parse_norm_kind(kind)?;
    vector_distance(&x, &y, k).map_err(compute_err)
}
