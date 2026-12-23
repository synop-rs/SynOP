//! PyO3 bindings for Layer 1 Algebra (`PrimeField`, `ModRing`, `SO3`, `SE3`),
//! Layer 2 Geometry (`MetricTensor`, `wedge_product`), and `SpaceSpec`.

use pyo3::prelude::*;
use pyo3::types::PyDict;

use synop_autograd::{
    AlgebraEngine, MetricTensor, ModRing, MorphismSpec, PrimeField, SE3, SO3, SpaceSpec,
    wedge_product,
};

use super::analysis::{PyDomain, PyManifold};
use super::compute_err;

#[pyclass(name = "PrimeField")]
#[derive(Clone, Copy)]
pub struct PyPrimeField {
    inner: PrimeField,
}

#[pymethods]
impl PyPrimeField {
    #[new]
    fn new(p: u64) -> PyResult<Self> {
        Ok(Self {
            inner: PrimeField::new(p).map_err(compute_err)?,
        })
    }

    #[getter]
    fn modulus(&self) -> u64 { self.inner.modulus() }
    fn elem(&self, a: i64) -> u64 { self.inner.elem(a) }
    fn add(&self, a: u64, b: u64) -> u64 { self.inner.add(a, b) }
    fn sub(&self, a: u64, b: u64) -> u64 { self.inner.sub(a, b) }
    fn neg(&self, a: u64) -> u64 { self.inner.neg(a) }
    fn mul(&self, a: u64, b: u64) -> u64 { self.inner.mul(a, b) }
    fn pow(&self, base: u64, exp: u64) -> u64 { self.inner.pow(base, exp) }
    fn inv(&self, a: u64) -> PyResult<u64> { self.inner.inv(a).map_err(compute_err) }
    fn div(&self, a: u64, b: u64) -> PyResult<u64> { self.inner.div(a, b).map_err(compute_err) }
}

#[pyclass(name = "ModRing")]
#[derive(Clone, Copy)]
pub struct PyModRing {
    inner: ModRing,
}

#[pymethods]
impl PyModRing {
    #[new]
    fn new(n: u64) -> PyResult<Self> {
        Ok(Self {
            inner: ModRing::new(n).map_err(compute_err)?,
        })
    }

    #[getter]
    fn modulus(&self) -> u64 { self.inner.modulus() }
    fn add(&self, a: u64, b: u64) -> u64 { self.inner.add(a, b) }
    fn mul(&self, a: u64, b: u64) -> u64 { self.inner.mul(a, b) }
    fn try_inv(&self, a: u64) -> Option<u64> { self.inner.try_inv(a) }
}

#[pyclass(name = "SO3")]
#[derive(Clone, Copy)]
pub struct PySO3 {
    pub(crate) inner: SO3,
}

#[pymethods]
impl PySO3 {
    #[staticmethod]
    fn identity() -> Self { Self { inner: SO3::identity() } }

    #[staticmethod]
    #[pyo3(signature = (r, tol=1e-6))]
    fn from_matrix(r: [f64; 9], tol: f64) -> PyResult<Self> {
        Ok(Self { inner: SO3::from_matrix(r, tol).map_err(compute_err)? })
    }

    #[staticmethod]
    fn exp_map(omega: [f64; 3]) -> PyResult<Self> {
        Ok(Self { inner: SO3::exp_map(omega).map_err(compute_err)? })
    }

    fn log_map(&self) -> [f64; 3] { self.inner.log_map() }
    fn compose(&self, other: &Self) -> Self { Self { inner: self.inner.compose(&other.inner) } }
    fn inverse(&self) -> Self { Self { inner: self.inner.inverse() } }
    fn act(&self, v: [f64; 3]) -> [f64; 3] { self.inner.act(v) }
    fn det(&self) -> f64 { self.inner.det() }
    #[pyo3(signature = (tol=1e-6))]
    fn is_valid(&self, tol: f64) -> bool { self.inner.is_valid(tol) }
    #[getter]
    fn matrix(&self) -> [f64; 9] { self.inner.r }
}

#[pyclass(name = "SE3")]
#[derive(Clone, Copy)]
pub struct PySE3 {
    inner: SE3,
}

#[pymethods]
impl PySE3 {
    #[new]
    fn new(rot: &PySO3, trans: [f64; 3]) -> PyResult<Self> {
        Ok(Self { inner: SE3::new(rot.inner, trans).map_err(compute_err)? })
    }

    #[staticmethod]
    fn identity() -> Self { Self { inner: SE3::identity() } }
    fn compose(&self, other: &Self) -> Self { Self { inner: self.inner.compose(&other.inner) } }
    fn inverse(&self) -> Self { Self { inner: self.inner.inverse() } }
    fn act(&self, p: [f64; 3]) -> [f64; 3] { self.inner.act(p) }
    #[getter]
    fn rot(&self) -> PySO3 { PySO3 { inner: self.inner.rot } }
    #[getter]
    fn trans(&self) -> [f64; 3] { self.inner.trans }
}

#[pyclass(name = "MetricTensor")]
#[derive(Clone)]
pub struct PyMetricTensor {
    inner: MetricTensor,
}

#[pymethods]
impl PyMetricTensor {
    #[new]
    fn new(dim: usize, g: Vec<f64>) -> PyResult<Self> {
        Ok(Self { inner: MetricTensor::new(dim, g).map_err(compute_err)? })
    }

    #[staticmethod]
    fn euclidean(dim: usize) -> PyResult<Self> {
        Ok(Self { inner: MetricTensor::euclidean(dim).map_err(compute_err)? })
    }

    #[getter]
    fn dim(&self) -> usize { self.inner.dim() }
    #[getter]
    fn components(&self) -> Vec<f64> { self.inner.components().to_vec() }
    #[getter]
    fn inverse_components(&self) -> Vec<f64> { self.inner.inverse_components().to_vec() }
    fn det(&self) -> f64 { self.inner.det() }
    fn volume_element(&self) -> f64 { self.inner.volume_element() }
    fn inner_product(&self, u: Vec<f64>, v: Vec<f64>) -> PyResult<f64> {
        self.inner.inner_product(&u, &v).map_err(compute_err)
    }
    fn lower_index(&self, v_contra: Vec<f64>) -> PyResult<Vec<f64>> {
        self.inner.lower_index(&v_contra).map_err(compute_err)
    }
    fn raise_index(&self, v_cov: Vec<f64>) -> PyResult<Vec<f64>> {
        self.inner.raise_index(&v_cov).map_err(compute_err)
    }
}

#[pyfunction]
pub fn py_wedge_product(u: Vec<f64>, v: Vec<f64>) -> PyResult<Vec<f64>> {
    wedge_product(&u, &v).map_err(compute_err)
}

#[pyclass(name = "SpaceSpec")]
#[derive(Clone)]
pub struct PySpaceSpec {
    pub(crate) inner: SpaceSpec,
}

#[pymethods]
impl PySpaceSpec {
    #[staticmethod]
    fn free() -> Self {
        Self { inner: SpaceSpec::Free }
    }

    #[staticmethod]
    fn projected(domain: &PyDomain) -> Self {
        Self { inner: SpaceSpec::Projected(domain.inner.clone()) }
    }

    #[staticmethod]
    fn intrinsic(manifold: &PyManifold) -> Self {
        Self { inner: SpaceSpec::Intrinsic(manifold.inner) }
    }

    #[getter]
    fn mode(&self) -> &'static str {
        match &self.inner {
            SpaceSpec::Free => "free",
            SpaceSpec::Projected(_) => "projected",
            SpaceSpec::Intrinsic(_) => "intrinsic",
        }
    }

    #[pyo3(signature = (x, tol=1e-6))]
    fn contains(&self, x: Vec<f64>, tol: f64) -> PyResult<bool> {
        self.inner.contains(&x, tol).map_err(compute_err)
    }

    fn apply_step(&self, x: Vec<f64>, euclid_grad: Vec<f64>, lr: f64) -> PyResult<Vec<f64>> {
        self.inner.apply_step(&x, &euclid_grad, lr).map_err(compute_err)
    }

    fn project_if_needed(&self, x: Vec<f64>) -> PyResult<Vec<f64>> {
        match &self.inner {
            SpaceSpec::Free => Ok(x),
            SpaceSpec::Projected(d) => d.project(&x).map_err(compute_err),
            SpaceSpec::Intrinsic(m) => m.project(&x).map_err(compute_err),
        }
    }

    fn __repr__(&self) -> String {
        format!("{:?}", self.inner)
    }
}

#[pyclass(name = "MorphismSpec")]
#[derive(Clone)]
pub struct PyMorphismSpec {
    inner: MorphismSpec,
}

#[pymethods]
impl PyMorphismSpec {
    #[new]
    fn new(name: String, input_space: &PySpaceSpec, output_space: &PySpaceSpec) -> Self {
        Self {
            inner: MorphismSpec::new(name, input_space.inner.clone(), output_space.inner.clone()),
        }
    }

    #[getter]
    fn name(&self) -> &str {
        &self.inner.name
    }
}

#[pyfunction]
pub fn py_verify_composition<'py>(
    py: Python<'py>,
    chain: Vec<PyRef<'_, PyMorphismSpec>>,
) -> PyResult<Bound<'py, PyDict>> {
    let specs: Vec<MorphismSpec> = chain.iter().map(|s| s.inner.clone()).collect();
    let rep = AlgebraEngine::verify_composition(&specs);
    let d = PyDict::new(py);
    d.set_item("valid", rep.valid)?;
    d.set_item("mismatch_index", rep.mismatch_index)?;
    d.set_item("detail", rep.detail)?;
    Ok(d)
}

#[pyfunction]
pub fn py_fold_so3_chain(rotations: Vec<PyRef<'_, PySO3>>) -> PySO3 {
    let rs: Vec<SO3> = rotations.iter().map(|r| r.inner).collect();
    PySO3 {
        inner: AlgebraEngine::fold_so3_chain(&rs),
    }
}

#[pyfunction]
pub fn py_fold_se3_chain(transforms: Vec<PyRef<'_, PySE3>>) -> PySE3 {
    let ts: Vec<SE3> = transforms.iter().map(|t| t.inner).collect();
    PySE3 {
        inner: AlgebraEngine::fold_se3_chain(&ts),
    }
}
