use std::sync::Arc;
use synop_math::{
    CalculusNodeInfo, CalculusOpKind, CalculusPolicy, DifferentialTransform, GradStore, NodeId,
    QuadratureRule, Tape, TapeIntegrandFn, TrackedTensor,
};
use synop_compute::{ComputeError, DenseTensor};

use pyo3::prelude::*;

use crate::python::PyTensor;

use super::{compute_err, parse_reduction};

// ============================================================================
// Reverse-Mode Autograd Tape
// ============================================================================

#[pyclass(name = "TrackedTensor")]
#[derive(Clone)]
pub struct PyTrackedTensor {
    pub(crate) inner: TrackedTensor,
}

#[pymethods]
impl PyTrackedTensor {
    #[getter]
    fn id(&self) -> usize {
        self.inner.id().0
    }

    #[getter]
    fn requires_grad(&self) -> bool {
        self.inner.requires_grad()
    }

    #[getter]
    fn shape(&self) -> Vec<i64> {
        let d = self.inner.data().dims();
        d[..self.inner.data().rank()]
            .iter()
            .map(|&v| v as i64)
            .collect()
    }

    fn tensor(&self) -> PyTensor {
        PyTensor {
            inner: self.inner.data().clone(),
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "TrackedTensor(id={}, shape={:?}, requires_grad={})",
            self.inner.id().0,
            self.shape(),
            self.inner.requires_grad()
        )
    }
}

#[pyclass(name = "GradStore")]
pub struct PyGradStore {
    inner: GradStore,
}

#[pymethods]
impl PyGradStore {
    fn get(&self, tracked: &PyTrackedTensor) -> Option<PyTensor> {
        self.inner
            .get(&tracked.inner)
            .cloned()
            .map(|inner| PyTensor { inner })
    }

    fn get_by_id(&self, node_id: usize) -> Option<PyTensor> {
        self.inner
            .get_by_id(NodeId(node_id))
            .cloned()
            .map(|inner| PyTensor { inner })
    }
}

#[pyclass(name = "Tape")]
pub struct PyTape {
    pub(crate) inner: Tape,
}

#[pymethods]
impl PyTape {
    #[new]
    #[pyo3(signature = (device=None))]
    fn new(device: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        let ctx = crate::python::ctx_for_py_device(device)?;
        Ok(Self {
            inner: Tape::new(ctx),
        })
    }

    #[pyo3(signature = (tensor, requires_grad=true))]
    fn leaf(&mut self, tensor: &PyTensor, requires_grad: bool) -> PyTrackedTensor {
        PyTrackedTensor {
            inner: self.inner.leaf(tensor.inner.clone(), requires_grad),
        }
    }

    fn add(&mut self, a: &PyTrackedTensor, b: &PyTrackedTensor) -> PyResult<PyTrackedTensor> {
        Ok(PyTrackedTensor {
            inner: self.inner.add(&a.inner, &b.inner).map_err(compute_err)?,
        })
    }

    fn sub(&mut self, a: &PyTrackedTensor, b: &PyTrackedTensor) -> PyResult<PyTrackedTensor> {
        Ok(PyTrackedTensor {
            inner: self.inner.sub(&a.inner, &b.inner).map_err(compute_err)?,
        })
    }

    fn mul(&mut self, a: &PyTrackedTensor, b: &PyTrackedTensor) -> PyResult<PyTrackedTensor> {
        Ok(PyTrackedTensor {
            inner: self.inner.mul(&a.inner, &b.inner).map_err(compute_err)?,
        })
    }

    fn div(&mut self, a: &PyTrackedTensor, b: &PyTrackedTensor) -> PyResult<PyTrackedTensor> {
        Ok(PyTrackedTensor {
            inner: self.inner.div(&a.inner, &b.inner).map_err(compute_err)?,
        })
    }

    fn scale(&mut self, x: &PyTrackedTensor, factor: f32) -> PyResult<PyTrackedTensor> {
        Ok(PyTrackedTensor {
            inner: self.inner.scale(&x.inner, factor).map_err(compute_err)?,
        })
    }

    #[pyo3(signature = (a, b, transpose_b=false))]
    fn matmul(
        &mut self,
        a: &PyTrackedTensor,
        b: &PyTrackedTensor,
        transpose_b: bool,
    ) -> PyResult<PyTrackedTensor> {
        Ok(PyTrackedTensor {
            inner: self
                .inner
                .matmul(&a.inner, &b.inner, transpose_b)
                .map_err(compute_err)?,
        })
    }

    fn add_bias(
        &mut self,
        x: &PyTrackedTensor,
        bias: &PyTrackedTensor,
        axis: usize,
    ) -> PyResult<PyTrackedTensor> {
        Ok(PyTrackedTensor {
            inner: self
                .inner
                .add_bias(&x.inner, &bias.inner, axis)
                .map_err(compute_err)?,
        })
    }

    fn reshape(&mut self, x: &PyTrackedTensor, new_dims: Vec<i64>) -> PyResult<PyTrackedTensor> {
        Ok(PyTrackedTensor {
            inner: self.inner.reshape(&x.inner, &new_dims).map_err(compute_err)?,
        })
    }

    fn permute(&mut self, x: &PyTrackedTensor, perm: Vec<usize>) -> PyResult<PyTrackedTensor> {
        Ok(PyTrackedTensor {
            inner: self.inner.permute(&x.inner, &perm).map_err(compute_err)?,
        })
    }

    fn cat(&mut self, tensors: Vec<PyRef<'_, PyTrackedTensor>>, dim: usize) -> PyResult<PyTrackedTensor> {
        let refs: Vec<&TrackedTensor> = tensors.iter().map(|t| &t.inner).collect();
        Ok(PyTrackedTensor {
            inner: self.inner.cat(&refs, dim).map_err(compute_err)?,
        })
    }

    fn stack(&mut self, tensors: Vec<PyRef<'_, PyTrackedTensor>>, dim: usize) -> PyResult<PyTrackedTensor> {
        let refs: Vec<&TrackedTensor> = tensors.iter().map(|t| &t.inner).collect();
        Ok(PyTrackedTensor {
            inner: self.inner.stack(&refs, dim).map_err(compute_err)?,
        })
    }

    #[pyo3(signature = (x, dim, keepdim=false))]
    fn sum_dim(&mut self, x: &PyTrackedTensor, dim: usize, keepdim: bool) -> PyResult<PyTrackedTensor> {
        Ok(PyTrackedTensor {
            inner: self.inner.sum_dim(&x.inner, dim, keepdim).map_err(compute_err)?,
        })
    }

    #[pyo3(signature = (x, dim, keepdim=false))]
    fn mean_dim(&mut self, x: &PyTrackedTensor, dim: usize, keepdim: bool) -> PyResult<PyTrackedTensor> {
        Ok(PyTrackedTensor {
            inner: self.inner.mean_dim(&x.inner, dim, keepdim).map_err(compute_err)?,
        })
    }

    #[pyo3(signature = (x, w, eps=1e-5))]
    fn rmsnorm(
        &mut self,
        x: &PyTrackedTensor,
        w: &PyTrackedTensor,
        eps: f32,
    ) -> PyResult<PyTrackedTensor> {
        Ok(PyTrackedTensor {
            inner: self.inner.rmsnorm(&x.inner, &w.inner, eps).map_err(compute_err)?,
        })
    }

    #[pyo3(signature = (x, gamma, beta, eps=1e-5))]
    fn layernorm(
        &mut self,
        x: &PyTrackedTensor,
        gamma: &PyTrackedTensor,
        beta: &PyTrackedTensor,
        eps: f32,
    ) -> PyResult<PyTrackedTensor> {
        Ok(PyTrackedTensor {
            inner: self
                .inner
                .layernorm(&x.inner, &gamma.inner, &beta.inner, eps)
                .map_err(compute_err)?,
        })
    }

    #[pyo3(signature = (x, gamma, beta, num_groups, eps=1e-5))]
    fn groupnorm(
        &mut self,
        x: &PyTrackedTensor,
        gamma: &PyTrackedTensor,
        beta: &PyTrackedTensor,
        num_groups: usize,
        eps: f32,
    ) -> PyResult<PyTrackedTensor> {
        Ok(PyTrackedTensor {
            inner: self
                .inner
                .groupnorm(&x.inner, &gamma.inner, &beta.inner, num_groups, eps)
                .map_err(compute_err)?,
        })
    }

    fn softmax(&mut self, x: &PyTrackedTensor) -> PyResult<PyTrackedTensor> {
        Ok(PyTrackedTensor {
            inner: self.inner.softmax(&x.inner).map_err(compute_err)?,
        })
    }

    fn log_softmax(&mut self, x: &PyTrackedTensor) -> PyResult<PyTrackedTensor> {
        Ok(PyTrackedTensor {
            inner: self.inner.log_softmax(&x.inner).map_err(compute_err)?,
        })
    }

    fn swiglu(&mut self, gate: &PyTrackedTensor, up: &PyTrackedTensor) -> PyResult<PyTrackedTensor> {
        Ok(PyTrackedTensor {
            inner: self.inner.swiglu(&gate.inner, &up.inner).map_err(compute_err)?,
        })
    }

    #[pyo3(signature = (q, k, v, is_causal=false))]
    fn sdpa(
        &mut self,
        q: &PyTrackedTensor,
        k: &PyTrackedTensor,
        v: &PyTrackedTensor,
        is_causal: bool,
    ) -> PyResult<PyTrackedTensor> {
        Ok(PyTrackedTensor {
            inner: self
                .inner
                .sdpa(&q.inner, &k.inner, &v.inner, is_causal)
                .map_err(compute_err)?,
        })
    }

    #[pyo3(signature = (x, w, bias=None, stride=1, padding=0, dilation=1, groups=1))]
    #[allow(clippy::too_many_arguments)]
    fn conv1d(
        &mut self,
        x: &PyTrackedTensor,
        w: &PyTrackedTensor,
        bias: Option<&PyTrackedTensor>,
        stride: usize,
        padding: usize,
        dilation: usize,
        groups: usize,
    ) -> PyResult<PyTrackedTensor> {
        Ok(PyTrackedTensor {
            inner: self
                .inner
                .conv1d(&x.inner, &w.inner, bias.map(|b| &b.inner), stride, padding, dilation, groups)
                .map_err(compute_err)?,
        })
    }

    #[pyo3(signature = (x, w, bias=None, stride=[1, 1], padding=[0, 0], dilation=[1, 1], groups=1))]
    #[allow(clippy::too_many_arguments)]
    fn conv2d(
        &mut self,
        x: &PyTrackedTensor,
        w: &PyTrackedTensor,
        bias: Option<&PyTrackedTensor>,
        stride: [usize; 2],
        padding: [usize; 2],
        dilation: [usize; 2],
        groups: usize,
    ) -> PyResult<PyTrackedTensor> {
        Ok(PyTrackedTensor {
            inner: self
                .inner
                .conv2d(&x.inner, &w.inner, bias.map(|b| &b.inner), stride, padding, dilation, groups)
                .map_err(compute_err)?,
        })
    }

    #[pyo3(signature = (x, kernel, stride=None, padding=[0, 0]))]
    fn max_pool2d(
        &mut self,
        x: &PyTrackedTensor,
        kernel: [usize; 2],
        stride: Option<[usize; 2]>,
        padding: [usize; 2],
    ) -> PyResult<PyTrackedTensor> {
        Ok(PyTrackedTensor {
            inner: self
                .inner
                .max_pool2d(&x.inner, kernel, stride.unwrap_or(kernel), padding)
                .map_err(compute_err)?,
        })
    }

    #[pyo3(signature = (x, kernel, stride=None, padding=[0, 0]))]
    fn avg_pool2d(
        &mut self,
        x: &PyTrackedTensor,
        kernel: [usize; 2],
        stride: Option<[usize; 2]>,
        padding: [usize; 2],
    ) -> PyResult<PyTrackedTensor> {
        Ok(PyTrackedTensor {
            inner: self
                .inner
                .avg_pool2d(&x.inner, kernel, stride.unwrap_or(kernel), padding)
                .map_err(compute_err)?,
        })
    }

    fn adaptive_avg_pool2d(
        &mut self,
        x: &PyTrackedTensor,
        out_hw: [usize; 2],
    ) -> PyResult<PyTrackedTensor> {
        Ok(PyTrackedTensor {
            inner: self
                .inner
                .adaptive_avg_pool2d(&x.inner, out_hw)
                .map_err(compute_err)?,
        })
    }

    #[pyo3(signature = (x, p=0.1, seed=42))]
    fn dropout(&mut self, x: &PyTrackedTensor, p: f32, seed: u64) -> PyResult<PyTrackedTensor> {
        Ok(PyTrackedTensor {
            inner: self.inner.dropout(&x.inner, p, seed).map_err(compute_err)?,
        })
    }

    #[pyo3(signature = (x, v_prev, beta=0.9, threshold=1.0, surrogate_alpha=2.0))]
    fn lif_step(
        &mut self,
        x: &PyTrackedTensor,
        v_prev: &PyTrackedTensor,
        beta: f32,
        threshold: f32,
        surrogate_alpha: f32,
    ) -> PyResult<(PyTrackedTensor, PyTrackedTensor)> {
        let (sp, vn) = self
            .inner
            .lif_step(&x.inner, &v_prev.inner, beta, threshold, surrogate_alpha)
            .map_err(compute_err)?;
        Ok((PyTrackedTensor { inner: sp }, PyTrackedTensor { inner: vn }))
    }

    fn ssm_scan(
        &mut self,
        x: &PyTrackedTensor,
        a: &PyTrackedTensor,
        b_in: &PyTrackedTensor,
        c_out: &PyTrackedTensor,
    ) -> PyResult<PyTrackedTensor> {
        Ok(PyTrackedTensor {
            inner: self
                .inner
                .ssm_scan(&x.inner, &a.inner, &b_in.inner, &c_out.inner)
                .map_err(compute_err)?,
        })
    }

    fn relu(&mut self, x: &PyTrackedTensor) -> PyResult<PyTrackedTensor> {
        Ok(PyTrackedTensor { inner: self.inner.relu(&x.inner).map_err(compute_err)? })
    }
    fn gelu(&mut self, x: &PyTrackedTensor) -> PyResult<PyTrackedTensor> {
        Ok(PyTrackedTensor { inner: self.inner.gelu(&x.inner).map_err(compute_err)? })
    }
    fn silu(&mut self, x: &PyTrackedTensor) -> PyResult<PyTrackedTensor> {
        Ok(PyTrackedTensor { inner: self.inner.silu(&x.inner).map_err(compute_err)? })
    }
    fn sigmoid(&mut self, x: &PyTrackedTensor) -> PyResult<PyTrackedTensor> {
        Ok(PyTrackedTensor { inner: self.inner.sigmoid(&x.inner).map_err(compute_err)? })
    }
    fn tanh(&mut self, x: &PyTrackedTensor) -> PyResult<PyTrackedTensor> {
        Ok(PyTrackedTensor { inner: self.inner.tanh(&x.inner).map_err(compute_err)? })
    }
    fn exp(&mut self, x: &PyTrackedTensor) -> PyResult<PyTrackedTensor> {
        Ok(PyTrackedTensor { inner: self.inner.exp(&x.inner).map_err(compute_err)? })
    }
    fn log(&mut self, x: &PyTrackedTensor) -> PyResult<PyTrackedTensor> {
        Ok(PyTrackedTensor { inner: self.inner.log(&x.inner).map_err(compute_err)? })
    }
    fn sqrt(&mut self, x: &PyTrackedTensor) -> PyResult<PyTrackedTensor> {
        Ok(PyTrackedTensor { inner: self.inner.sqrt(&x.inner).map_err(compute_err)? })
    }
    fn abs(&mut self, x: &PyTrackedTensor) -> PyResult<PyTrackedTensor> {
        Ok(PyTrackedTensor { inner: self.inner.abs(&x.inner).map_err(compute_err)? })
    }
    fn neg(&mut self, x: &PyTrackedTensor) -> PyResult<PyTrackedTensor> {
        Ok(PyTrackedTensor { inner: self.inner.neg(&x.inner).map_err(compute_err)? })
    }
    fn sin(&mut self, x: &PyTrackedTensor) -> PyResult<PyTrackedTensor> {
        Ok(PyTrackedTensor { inner: self.inner.sin(&x.inner).map_err(compute_err)? })
    }
    fn cos(&mut self, x: &PyTrackedTensor) -> PyResult<PyTrackedTensor> {
        Ok(PyTrackedTensor { inner: self.inner.cos(&x.inner).map_err(compute_err)? })
    }
    fn pow_scalar(&mut self, x: &PyTrackedTensor, p: f32) -> PyResult<PyTrackedTensor> {
        Ok(PyTrackedTensor { inner: self.inner.pow_scalar(&x.inner, p).map_err(compute_err)? })
    }
    fn clamp(&mut self, x: &PyTrackedTensor, lo: f32, hi: f32) -> PyResult<PyTrackedTensor> {
        Ok(PyTrackedTensor { inner: self.inner.clamp(&x.inner, lo, hi).map_err(compute_err)? })
    }

    fn cross_entropy_loss(
        &mut self,
        logits: &PyTrackedTensor,
        targets: &PyTensor,
    ) -> PyResult<(f32, usize)> {
        let (loss, id) = self
            .inner
            .cross_entropy_loss(&logits.inner, &targets.inner)
            .map_err(compute_err)?;
        Ok((loss, id.0))
    }

    #[pyo3(signature = (log_probs, targets, ignore_index=None, reduction="mean"))]
    fn nll_loss(
        &mut self,
        log_probs: &PyTrackedTensor,
        targets: &PyTensor,
        ignore_index: Option<u32>,
        reduction: &str,
    ) -> PyResult<(f32, usize)> {
        let red = parse_reduction(reduction)?;
        let (loss, id) = self
            .inner
            .nll_loss(&log_probs.inner, &targets.inner, ignore_index, red)
            .map_err(compute_err)?;
        Ok((loss, id.0))
    }

    #[pyo3(signature = (pred, target, beta=1.0, reduction="mean"))]
    fn smooth_l1_loss(
        &mut self,
        pred: &PyTrackedTensor,
        target: &PyTensor,
        beta: f32,
        reduction: &str,
    ) -> PyResult<(f32, usize)> {
        let red = parse_reduction(reduction)?;
        let (loss, id) = self
            .inner
            .smooth_l1_loss(&pred.inner, &target.inner, beta, red)
            .map_err(compute_err)?;
        Ok((loss, id.0))
    }

    fn mse_loss(&mut self, pred: &PyTrackedTensor, target: &PyTensor) -> PyResult<(f32, usize)> {
        let (loss, id) = self.inner.mse_loss(&pred.inner, &target.inner).map_err(compute_err)?;
        Ok((loss, id.0))
    }

    /// Registers a Python-supplied custom VJP boundary node on this Rust `Tape`.
    ///
    /// `vjp_fn(grad_out: Tensor) -> list[Tensor | None]` is invoked during `Tape::backward()`
    /// with the upstream cotangent `grad_out` and must return one gradient tensor (or `None`,
    /// which maps to zeros) per registered input in matching order and shape.
    fn record_custom_vjp(
        &mut self,
        inputs: Vec<PyRef<'_, PyTrackedTensor>>,
        output: &PyTensor,
        vjp_fn: PyObject,
    ) -> PyResult<PyTrackedTensor> {
        let refs: Vec<&synop_math::TrackedTensor> = inputs.iter().map(|t| &t.inner).collect();
        let in_metas: Vec<(Vec<i64>, synop_dtype::ScalarDType)> = inputs
            .iter()
            .map(|t| {
                let d = t.inner.data();
                let shape = (0..d.rank()).map(|i| d.dims()[i] as i64).collect();
                (shape, d.dtype())
            })
            .collect();
        let expected = inputs.len();
        let vjp_cb: synop_math::BoundaryVjpFn =
            Box::new(move |ctx: &synop_compute::ComputeContext, grad_out: &synop_compute::DenseTensor| {
                Python::with_gil(|py| {
                    let g_py = PyTensor {
                        inner: grad_out.clone(),
                    };
                    let res = vjp_fn.call1(py, (g_py,)).map_err(|_| {
                        synop_compute::ComputeError::InvalidArgument(
                            "Python custom VJP callback raised an exception",
                        )
                    })?;
                    let items: Vec<Option<PyRef<'_, PyTensor>>> =
                        res.extract(py).map_err(|_| {
                            synop_compute::ComputeError::InvalidArgument(
                                "Python custom VJP callback must return a sequence of Optional[Tensor]",
                            )
                        })?;
                    if items.len() != expected {
                        return Err(synop_compute::ComputeError::InvalidArgument(
                            "Python custom VJP returned wrong number of gradients",
                        ));
                    }
                    let mut out_grads = Vec::with_capacity(expected);
                    for (idx, opt_g) in items.into_iter().enumerate() {
                        match opt_g {
                            Some(t) => out_grads.push(t.inner.clone()),
                            None => {
                                let (ref shp, dt) = in_metas[idx];
                                out_grads.push(synop_compute::DenseTensor::zeros(ctx, shp, dt)?);
                            }
                        }
                    }
                    Ok(out_grads)
                })
            });
        let tracked = self
            .inner
            .register_boundary(&refs, output.inner.clone(), "py_custom_vjp", vjp_cb)
            .map_err(compute_err)?;
        Ok(PyTrackedTensor { inner: tracked })
    }

    fn l1_loss(&mut self, pred: &PyTrackedTensor, target: &PyTensor) -> PyResult<(f32, usize)> {
        let (loss, id) = self.inner.l1_loss(&pred.inner, &target.inner).map_err(compute_err)?;
        Ok((loss, id.0))
    }

    #[pyo3(signature = (pred, target, delta=1.0))]
    fn huber_loss(
        &mut self,
        pred: &PyTrackedTensor,
        target: &PyTensor,
        delta: f32,
    ) -> PyResult<(f32, usize)> {
        let (loss, id) = self
            .inner
            .huber_loss(&pred.inner, &target.inner, delta)
            .map_err(compute_err)?;
        Ok((loss, id.0))
    }

    fn bce_with_logits_loss(
        &mut self,
        logits: &PyTrackedTensor,
        targets: &PyTensor,
    ) -> PyResult<(f32, usize)> {
        let (loss, id) = self
            .inner
            .bce_with_logits_loss(&logits.inner, &targets.inner)
            .map_err(compute_err)?;
        Ok((loss, id.0))
    }

    fn kl_div_loss(
        &mut self,
        log_probs: &PyTrackedTensor,
        target_probs: &PyTensor,
    ) -> PyResult<(f32, usize)> {
        let (loss, id) = self
            .inner
            .kl_div_loss(&log_probs.inner, &target_probs.inner)
            .map_err(compute_err)?;
        Ok((loss, id.0))
    }

    #[pyo3(signature = (root, grad_out=None))]
    fn backward(
        &self,
        root: &PyTrackedTensor,
        grad_out: Option<&PyTensor>,
    ) -> PyResult<PyGradStore> {
        let ctx = self.inner.ctx();
        let dy = match grad_out {
            Some(g) => g.inner.clone(),
            None => {
                let shp = root.shape();
                let numel = root.inner.data().numel();
                DenseTensor::from_f32_slice(ctx, &shp, &vec![1.0f32; numel])
                    .map_err(compute_err)?
            }
        };
        let store = self.inner.backward(&root.inner, dy).map_err(compute_err)?;
        Ok(PyGradStore { inner: store })
    }

    fn backward_from_loss(&self, loss_id: usize) -> PyResult<PyGradStore> {
        let store = self
            .inner
            .backward_from_loss(NodeId(loss_id))
            .map_err(compute_err)?;
        Ok(PyGradStore { inner: store })
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    /// Lists all first-class calculus operator nodes recorded on this tape.
    fn calculus_ops(&self) -> Vec<PyCalculusNodeInfo> {
        self.inner
            .calculus_ops()
            .into_iter()
            .map(PyCalculusNodeInfo::from_rust)
            .collect()
    }

    /// Inspects a specific node by ID to check if it is a first-class calculus operator.
    fn calculus_op_of(&self, node_id: usize) -> Option<PyCalculusNodeInfo> {
        self.inner
            .calculus_op_of(NodeId(node_id))
            .map(PyCalculusNodeInfo::from_rust)
    }

    /// First-class fixed-bound definite integral `∫_a^b f(t; params) dt` on the tape.
    /// `integrand` is a Python callable `(sub_tape, t, sub_params) -> TrackedTensor`.
    #[pyo3(signature = (params, a, b, integrand, n_panels=8, rule="gauss_legendre_4", policy="leibniz_exact"))]
    #[allow(clippy::too_many_arguments)]
    fn integrate_definite(
        &mut self,
        params: Vec<PyRef<'_, PyTrackedTensor>>,
        a: f64,
        b: f64,
        integrand: Py<PyAny>,
        n_panels: usize,
        rule: &str,
        policy: &str,
    ) -> PyResult<PyTrackedTensor> {
        let q_rule = parse_quadrature_rule(rule)?;
        let c_policy = parse_calculus_policy(policy)?;
        let param_refs: Vec<&TrackedTensor> = params.iter().map(|p| &p.inner).collect();
        let rust_integrand = wrap_py_integrand(integrand);
        let out = self
            .inner
            .integrate_definite(&param_refs, a, b, n_panels, q_rule, c_policy, rust_integrand)
            .map_err(compute_err)?;
        Ok(PyTrackedTensor { inner: out })
    }

    /// First-class variable-bound definite integral `∫_a^b f(t; params) dt` (Leibniz / FTC) on the tape.
    #[pyo3(signature = (a, b, params, integrand, n_panels=8, rule="gauss_legendre_4", policy="leibniz_exact"))]
    #[allow(clippy::too_many_arguments)]
    fn integrate_variable_bounds(
        &mut self,
        a: &PyTrackedTensor,
        b: &PyTrackedTensor,
        params: Vec<PyRef<'_, PyTrackedTensor>>,
        integrand: Py<PyAny>,
        n_panels: usize,
        rule: &str,
        policy: &str,
    ) -> PyResult<PyTrackedTensor> {
        let q_rule = parse_quadrature_rule(rule)?;
        let c_policy = parse_calculus_policy(policy)?;
        let param_refs: Vec<&TrackedTensor> = params.iter().map(|p| &p.inner).collect();
        let rust_integrand = wrap_py_integrand(integrand);
        let out = self
            .inner
            .integrate_variable_bounds(
                &a.inner,
                &b.inner,
                &param_refs,
                n_panels,
                q_rule,
                c_policy,
                rust_integrand,
            )
            .map_err(compute_err)?;
        Ok(PyTrackedTensor { inner: out })
    }

    /// First-class ODE initial-value solve `z(t1) = z0 + ∫_{t0}^{t1} f(z, theta, t) dt`
    /// with O(1)-memory Adjoint ODE backpropagation.
    #[pyo3(signature = (z0, theta, t0, t1, f_dyn, vjp_z, vjp_theta, steps=20, policy="adjoint_o1"))]
    #[allow(clippy::too_many_arguments)]
    fn ode_solve_rk4(
        &mut self,
        z0: &PyTrackedTensor,
        theta: &PyTrackedTensor,
        t0: f64,
        t1: f64,
        f_dyn: Py<PyAny>,
        vjp_z: Py<PyAny>,
        vjp_theta: Py<PyAny>,
        steps: usize,
        policy: &str,
    ) -> PyResult<PyTrackedTensor> {
        let c_policy = parse_calculus_policy(policy)?;
        let f_cb = Arc::new(f_dyn);
        let vz_cb = Arc::new(vjp_z);
        let vt_cb = Arc::new(vjp_theta);

        let out = self
            .inner
            .ode_solve_rk4(
                &z0.inner,
                &theta.inner,
                t0,
                t1,
                steps,
                c_policy,
                move |_c, z, th, t| {
                    Python::with_gil(|py| {
                        let py_z = Py::new(py, PyTensor { inner: z.clone() })
                            .map_err(|_| ComputeError::InvalidArgument("ode f_dyn PyTensor"))?;
                        let py_th = Py::new(py, PyTensor { inner: th.clone() })
                            .map_err(|_| ComputeError::InvalidArgument("ode f_dyn PyTensor"))?;
                        let res = f_cb
                            .call1(py, (py_z, py_th, t))
                            .map_err(|_| ComputeError::InvalidArgument("Python ode f_dyn failed"))?;
                        let out_t: PyRef<'_, PyTensor> = res.extract(py).map_err(|_| {
                            ComputeError::InvalidArgument("Python ode f_dyn must return Tensor")
                        })?;
                        Ok(out_t.inner.clone())
                    })
                },
                move |_c, z, th, az, t| {
                    Python::with_gil(|py| {
                        let py_z = Py::new(py, PyTensor { inner: z.clone() })
                            .map_err(|_| ComputeError::InvalidArgument("ode vjp_z PyTensor"))?;
                        let py_th = Py::new(py, PyTensor { inner: th.clone() })
                            .map_err(|_| ComputeError::InvalidArgument("ode vjp_z PyTensor"))?;
                        let py_az = Py::new(py, PyTensor { inner: az.clone() })
                            .map_err(|_| ComputeError::InvalidArgument("ode vjp_z PyTensor"))?;
                        let res = vz_cb
                            .call1(py, (py_z, py_th, py_az, t))
                            .map_err(|_| ComputeError::InvalidArgument("Python ode vjp_z failed"))?;
                        let out_t: PyRef<'_, PyTensor> = res.extract(py).map_err(|_| {
                            ComputeError::InvalidArgument("Python ode vjp_z must return Tensor")
                        })?;
                        Ok(out_t.inner.clone())
                    })
                },
                move |_c, z, th, az, t| {
                    Python::with_gil(|py| {
                        let py_z = Py::new(py, PyTensor { inner: z.clone() })
                            .map_err(|_| ComputeError::InvalidArgument("ode vjp_theta PyTensor"))?;
                        let py_th = Py::new(py, PyTensor { inner: th.clone() })
                            .map_err(|_| ComputeError::InvalidArgument("ode vjp_theta PyTensor"))?;
                        let py_az = Py::new(py, PyTensor { inner: az.clone() })
                            .map_err(|_| ComputeError::InvalidArgument("ode vjp_theta PyTensor"))?;
                        let res = vt_cb.call1(py, (py_z, py_th, py_az, t)).map_err(|_| {
                            ComputeError::InvalidArgument("Python ode vjp_theta failed")
                        })?;
                        let out_t: PyRef<'_, PyTensor> = res.extract(py).map_err(|_| {
                            ComputeError::InvalidArgument("Python ode vjp_theta must return Tensor")
                        })?;
                        Ok(out_t.inner.clone())
                    })
                },
            )
            .map_err(compute_err)?;
        Ok(PyTrackedTensor { inner: out })
    }

    /// Runs `DifferentialTransform::vjp_with_audit` and returns `(GradStore, list[CalculusNodeInfo])`.
    #[pyo3(signature = (root, grad_out=None))]
    fn backward_with_audit(
        &self,
        root: &PyTrackedTensor,
        grad_out: Option<&PyTensor>,
    ) -> PyResult<(PyGradStore, Vec<PyCalculusNodeInfo>)> {
        let ctx = self.inner.ctx();
        let dy = match grad_out {
            Some(g) => g.inner.clone(),
            None => {
                let shp = root.shape();
                let numel = root.inner.data().numel();
                DenseTensor::from_f32_slice(ctx, &shp, &vec![1.0f32; numel])
                    .map_err(compute_err)?
            }
        };
        let (store, audit) = DifferentialTransform::vjp_with_audit(&self.inner, &root.inner, dy)
            .map_err(compute_err)?;
        Ok((
            PyGradStore { inner: store },
            audit.into_iter().map(PyCalculusNodeInfo::from_rust).collect(),
        ))
    }
}

/// Inspection record for a first-class calculus operator node on a `Tape`.
#[pyclass(name = "CalculusNodeInfo")]
#[derive(Clone)]
pub struct PyCalculusNodeInfo {
    #[pyo3(get)]
    pub node_id: usize,
    #[pyo3(get)]
    pub kind: String,
    #[pyo3(get)]
    pub policy: String,
    #[pyo3(get)]
    pub tag: String,
}

impl PyCalculusNodeInfo {
    fn from_rust(info: CalculusNodeInfo) -> Self {
        let kind = match info.kind {
            CalculusOpKind::DefiniteIntegral { a, b, n_panels, .. } => {
                format!("DefiniteIntegral(a={a}, b={b}, n_panels={n_panels})")
            }
            CalculusOpKind::VariableBoundIntegral {
                n_panels,
                has_var_a,
                has_var_b,
                ..
            } => format!(
                "VariableBoundIntegral(n_panels={n_panels}, has_var_a={has_var_a}, has_var_b={has_var_b})"
            ),
            CalculusOpKind::OdeSolve { t0, t1, steps } => {
                format!("OdeSolve(t0={t0}, t1={t1}, steps={steps})")
            }
        };
        let policy = match info.policy {
            CalculusPolicy::FtcShortCircuit => "ftc_short_circuit",
            CalculusPolicy::LeibnizExact => "leibniz_exact",
            CalculusPolicy::AdjointO1 => "adjoint_o1",
            CalculusPolicy::UnrollTape => "unroll_tape",
        }
        .to_string();
        Self {
            node_id: info.node_id.0,
            kind,
            policy,
            tag: info.tag.to_string(),
        }
    }
}

#[pymethods]
impl PyCalculusNodeInfo {
    fn __repr__(&self) -> String {
        format!(
            "CalculusNodeInfo(node_id={}, kind='{}', policy='{}', tag='{}')",
            self.node_id, self.kind, self.policy, self.tag
        )
    }
}

fn parse_quadrature_rule(rule: &str) -> PyResult<QuadratureRule> {
    match rule {
        "trapezoid" => Ok(QuadratureRule::Trapezoid),
        "simpson" => Ok(QuadratureRule::Simpson),
        "gauss_legendre_4" | "gl4" => Ok(QuadratureRule::GaussLegendre4),
        _ => Err(pyo3::exceptions::PyValueError::new_err(format!(
            "unknown quadrature rule '{rule}' (expected 'trapezoid', 'simpson', or 'gauss_legendre_4')"
        ))),
    }
}

fn parse_calculus_policy(policy: &str) -> PyResult<CalculusPolicy> {
    match policy {
        "ftc_short_circuit" => Ok(CalculusPolicy::FtcShortCircuit),
        "leibniz_exact" => Ok(CalculusPolicy::LeibnizExact),
        "adjoint_o1" => Ok(CalculusPolicy::AdjointO1),
        "unroll_tape" => Ok(CalculusPolicy::UnrollTape),
        _ => Err(pyo3::exceptions::PyValueError::new_err(format!(
            "unknown calculus policy '{policy}' (expected 'ftc_short_circuit', 'leibniz_exact', 'adjoint_o1', or 'unroll_tape')"
        ))),
    }
}

fn wrap_py_integrand(py_fn: Py<PyAny>) -> TapeIntegrandFn {
    let shared_fn = Arc::new(py_fn);
    Arc::new(move |sub: &mut Tape, t: f64, params: &[TrackedTensor]| {
        Python::with_gil(|py| {
            let dummy = Tape::new(Arc::clone(sub.ctx()));
            let py_sub = Py::new(py, PyTape { inner: dummy }).map_err(|_| {
                ComputeError::InvalidArgument("failed to allocate PyTape for calculus integrand")
            })?;
            {
                let mut borrowed = py_sub.borrow_mut(py);
                std::mem::swap(&mut borrowed.inner, sub);
            }
            let py_params: Vec<Py<PyTrackedTensor>> = params
                .iter()
                .map(|p| Py::new(py, PyTrackedTensor { inner: p.clone() }))
                .collect::<PyResult<_>>()
                .map_err(|_| {
                    ComputeError::InvalidArgument("failed to wrap TrackedTensor params for Python")
                })?;

            let call_res = shared_fn.call1(py, (py_sub.clone_ref(py), t, py_params));

            {
                let mut borrowed = py_sub.borrow_mut(py);
                std::mem::swap(&mut borrowed.inner, sub);
            }

            let out_obj = call_res.map_err(|_| {
                ComputeError::InvalidArgument("Python calculus integrand raised an exception")
            })?;
            let out_tracked: PyRef<'_, PyTrackedTensor> = out_obj.extract(py).map_err(|_| {
                ComputeError::InvalidArgument(
                    "Python calculus integrand must return a TrackedTensor",
                )
            })?;
            Ok(out_tracked.inner.clone())
        })
    })
}
