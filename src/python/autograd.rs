//! Layer 3a (`synop-autograd`) PyO3 bindings exposed as `synop._core.autograd`:
//! - Reverse-mode `Tape`, `TrackedTensor`, `GradStore` (elementwise, norm, conv, pool, SDPA, SNN, SSM, losses)
//! - Complete 12-Optimizer Suite (`AdamW`, `Adam`, `Sgd`, `Rmsprop`, `Adagrad`, `Adadelta`,
//!   `NAdam`, `RAdam`, `Lion`, `Adafactor`, `Muon` + `muon_newton_schulz_5`, `Lbfgs`)
//! - `GradScaler`, `GradAccumulator`, `clip_grad_norm`
//! - Complete 9-Scheduler Suite (`CosineWarmupScheduler`, `StepLR`, `MultiStepLR`, `ExponentialLR`,
//!   `LinearLR`, `PolynomialLR`, `OneCycleLR`, `CosineAnnealingWarmRestarts`, `ReduceLROnPlateau`)
//! - Forward-mode AD (`DualTensor`, `jvp`, `kth_directional_derivative`)
//! - Implicit / Scientific AD (`ImplicitIftSolver`, `NeuralOdeAdjoint`)

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use synop_autograd::{
    clip_grad_norm_ as rust_clip_grad_norm, jvp as rust_jvp,
    kth_directional_derivative as rust_kth_directional_derivative,
    muon_newton_schulz_5 as rust_muon_newton_schulz_5,
    pinn_pde_derivatives as rust_pinn_pde_derivatives, Adadelta, AdadeltaConfig, Adafactor,
    AdafactorConfig, Adagrad, AdagradConfig, Adam, AdamConfig, AdamW, AdamWConfig,
    CosineAnnealingWarmRestarts, CosineWarmupScheduler, DiffLevelId, DualTensor, ExponentialLR,
    ForwardDualGuard, GradAccumulator, GradScaler, GradStore, HvpLinearOperator,
    ImplicitIftSolver, Lbfgs, LbfgsConfig, LinearLR, Lion, LionConfig, LrScheduler, MultiStepLR,
    Muon, MuonConfig, NAdam, NAdamConfig, NeuralOdeAdjoint, NodeId, OneCycleLR, Optimizer,
    OptimizerStateDict, ParamGroup, PolynomialLR, RAdam, RAdamConfig, ReduceLROnPlateau, Rmsprop,
    RmspropConfig, Sgd, SgdConfig, StepLR, Tape, TrackedTensor,
};
use synop_compute::{ComputeError, DenseTensor, LossReduction};
use synop_tensor::{LinearOperator, Tensor as L2Tensor};

use super::{cpu_ctx, PyTensor};

fn compute_err(e: ComputeError) -> PyErr {
    match e {
        ComputeError::InvalidArgument(_) => PyValueError::new_err(format!("{e:?}")),
        _ => PyRuntimeError::new_err(format!("{e:?}")),
    }
}

fn parse_reduction(name: &str) -> PyResult<LossReduction> {
    match name.to_ascii_lowercase().as_str() {
        "mean" => Ok(LossReduction::Mean),
        "sum" => Ok(LossReduction::Sum),
        "none" => Ok(LossReduction::None),
        other => Err(PyValueError::new_err(format!(
            "unknown reduction '{other}' (expected 'mean', 'sum', 'none')"
        ))),
    }
}

fn step_optimizer<O: Optimizer>(
    opt: &mut O,
    params: Vec<PyRef<'_, PyTensor>>,
    grads: Vec<PyRef<'_, PyTensor>>,
) -> PyResult<Vec<PyTensor>> {
    if params.len() != grads.len() {
        return Err(PyValueError::new_err("params and grads length mismatch"));
    }
    let mut owned: Vec<DenseTensor> = params.iter().map(|p| p.inner.clone()).collect();
    let grefs: Vec<&DenseTensor> = grads.iter().map(|g| &g.inner).collect();
    {
        let mut prefs: Vec<&mut DenseTensor> = owned.iter_mut().collect();
        opt.step(&mut prefs, &grefs).map_err(compute_err)?;
    }
    Ok(owned.into_iter().map(|inner| PyTensor { inner }).collect())
}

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
    fn new() -> PyResult<Self> {
        let ctx = cpu_ctx()?;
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
        let ctx = cpu_ctx()?;
        let dy = match grad_out {
            Some(g) => g.inner.clone(),
            None => {
                let shp = root.shape();
                let numel = root.inner.data().numel();
                DenseTensor::from_f32_slice(&ctx, &shp, &vec![1.0f32; numel])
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
}

// ============================================================================
// Complete 12-Optimizer Suite + GradScaler + GradAccumulator + clip_grad_norm
// ============================================================================

#[pyclass(name = "AdamW")]
pub struct PyAdamW {
    inner: AdamW,
}

#[pymethods]
impl PyAdamW {
    #[new]
    #[pyo3(signature = (params, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.01, amsgrad=false))]
    fn new(
        params: Vec<PyRef<'_, PyTensor>>,
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        weight_decay: f32,
        amsgrad: bool,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let refs: Vec<&DenseTensor> = params.iter().map(|p| &p.inner).collect();
        let cfg = AdamWConfig { lr, beta1, beta2, eps, weight_decay };
        let inner = AdamW::new_ex(ctx, &refs, cfg, amsgrad, Vec::new()).map_err(compute_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn lr(&self) -> f32 { self.inner.lr() }
    fn set_lr(&mut self, lr: f32) { self.inner.set_lr(lr); }
    #[getter]
    fn step_count(&self) -> u32 { self.inner.step_count() }

    fn step(
        &mut self,
        params: Vec<PyRef<'_, PyTensor>>,
        grads: Vec<PyRef<'_, PyTensor>>,
    ) -> PyResult<Vec<PyTensor>> {
        step_optimizer(&mut self.inner, params, grads)
    }
}

#[pyclass(name = "Adam")]
pub struct PyAdam {
    inner: Adam,
}

#[pymethods]
impl PyAdam {
    #[new]
    #[pyo3(signature = (params, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0, amsgrad=false))]
    fn new(
        params: Vec<PyRef<'_, PyTensor>>,
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        weight_decay: f32,
        amsgrad: bool,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let refs: Vec<&DenseTensor> = params.iter().map(|p| &p.inner).collect();
        let cfg = AdamConfig { lr, beta1, beta2, eps, weight_decay, amsgrad };
        Ok(Self { inner: Adam::new(ctx, &refs, cfg).map_err(compute_err)? })
    }

    #[getter]
    fn lr(&self) -> f32 { self.inner.lr() }
    fn set_lr(&mut self, lr: f32) { self.inner.set_lr(lr); }
    fn step(
        &mut self,
        params: Vec<PyRef<'_, PyTensor>>,
        grads: Vec<PyRef<'_, PyTensor>>,
    ) -> PyResult<Vec<PyTensor>> {
        step_optimizer(&mut self.inner, params, grads)
    }
}

#[pyclass(name = "Sgd")]
pub struct PySgd {
    inner: Sgd,
}

#[pymethods]
impl PySgd {
    #[new]
    #[pyo3(signature = (params, lr=1e-2, momentum=0.9, weight_decay=0.0, nesterov=false))]
    fn new(
        params: Vec<PyRef<'_, PyTensor>>,
        lr: f32,
        momentum: f32,
        weight_decay: f32,
        nesterov: bool,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let refs: Vec<&DenseTensor> = params.iter().map(|p| &p.inner).collect();
        let cfg = SgdConfig { lr, momentum, weight_decay, nesterov };
        Ok(Self { inner: Sgd::new(ctx, &refs, cfg).map_err(compute_err)? })
    }

    #[getter]
    fn lr(&self) -> f32 { self.inner.lr() }
    fn set_lr(&mut self, lr: f32) { self.inner.set_lr(lr); }
    fn step(
        &mut self,
        params: Vec<PyRef<'_, PyTensor>>,
        grads: Vec<PyRef<'_, PyTensor>>,
    ) -> PyResult<Vec<PyTensor>> {
        step_optimizer(&mut self.inner, params, grads)
    }
}

#[pyclass(name = "Rmsprop")]
pub struct PyRmsprop {
    inner: Rmsprop,
}

#[pymethods]
impl PyRmsprop {
    #[new]
    #[pyo3(signature = (params, lr=1e-2, alpha=0.99, eps=1e-8, weight_decay=0.0, momentum=0.0, centered=false))]
    fn new(
        params: Vec<PyRef<'_, PyTensor>>,
        lr: f32,
        alpha: f32,
        eps: f32,
        weight_decay: f32,
        momentum: f32,
        centered: bool,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let refs: Vec<&DenseTensor> = params.iter().map(|p| &p.inner).collect();
        let cfg = RmspropConfig { lr, alpha, eps, weight_decay, momentum, centered };
        Ok(Self { inner: Rmsprop::new(ctx, &refs, cfg).map_err(compute_err)? })
    }

    #[getter]
    fn lr(&self) -> f32 { self.inner.lr() }
    fn set_lr(&mut self, lr: f32) { self.inner.set_lr(lr); }
    fn step(
        &mut self,
        params: Vec<PyRef<'_, PyTensor>>,
        grads: Vec<PyRef<'_, PyTensor>>,
    ) -> PyResult<Vec<PyTensor>> {
        step_optimizer(&mut self.inner, params, grads)
    }
}

#[pyclass(name = "Adagrad")]
pub struct PyAdagrad {
    inner: Adagrad,
}

#[pymethods]
impl PyAdagrad {
    #[new]
    #[pyo3(signature = (params, lr=1e-2, lr_decay=0.0, weight_decay=0.0, eps=1e-10))]
    fn new(
        params: Vec<PyRef<'_, PyTensor>>,
        lr: f32,
        lr_decay: f32,
        weight_decay: f32,
        eps: f32,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let refs: Vec<&DenseTensor> = params.iter().map(|p| &p.inner).collect();
        let cfg = AdagradConfig { lr, lr_decay, weight_decay, eps };
        Ok(Self { inner: Adagrad::new(ctx, &refs, cfg).map_err(compute_err)? })
    }

    #[getter]
    fn lr(&self) -> f32 { self.inner.lr() }
    fn set_lr(&mut self, lr: f32) { self.inner.set_lr(lr); }
    fn step(
        &mut self,
        params: Vec<PyRef<'_, PyTensor>>,
        grads: Vec<PyRef<'_, PyTensor>>,
    ) -> PyResult<Vec<PyTensor>> {
        step_optimizer(&mut self.inner, params, grads)
    }
}

#[pyclass(name = "Adadelta")]
pub struct PyAdadelta {
    inner: Adadelta,
}

#[pymethods]
impl PyAdadelta {
    #[new]
    #[pyo3(signature = (params, lr=1.0, rho=0.9, eps=1e-6, weight_decay=0.0))]
    fn new(
        params: Vec<PyRef<'_, PyTensor>>,
        lr: f32,
        rho: f32,
        eps: f32,
        weight_decay: f32,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let refs: Vec<&DenseTensor> = params.iter().map(|p| &p.inner).collect();
        let cfg = AdadeltaConfig { lr, rho, eps, weight_decay };
        Ok(Self { inner: Adadelta::new(ctx, &refs, cfg).map_err(compute_err)? })
    }

    #[getter]
    fn lr(&self) -> f32 { self.inner.lr() }
    fn set_lr(&mut self, lr: f32) { self.inner.set_lr(lr); }
    fn step(
        &mut self,
        params: Vec<PyRef<'_, PyTensor>>,
        grads: Vec<PyRef<'_, PyTensor>>,
    ) -> PyResult<Vec<PyTensor>> {
        step_optimizer(&mut self.inner, params, grads)
    }
}

#[pyclass(name = "NAdam")]
pub struct PyNAdam {
    inner: NAdam,
}

#[pymethods]
impl PyNAdam {
    #[new]
    #[pyo3(signature = (params, lr=2e-3, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0, momentum_decay=4e-3))]
    fn new(
        params: Vec<PyRef<'_, PyTensor>>,
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        weight_decay: f32,
        momentum_decay: f32,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let refs: Vec<&DenseTensor> = params.iter().map(|p| &p.inner).collect();
        let cfg = NAdamConfig { lr, beta1, beta2, eps, weight_decay, momentum_decay };
        Ok(Self { inner: NAdam::new(ctx, &refs, cfg).map_err(compute_err)? })
    }

    #[getter]
    fn lr(&self) -> f32 { self.inner.lr() }
    fn set_lr(&mut self, lr: f32) { self.inner.set_lr(lr); }
    fn step(
        &mut self,
        params: Vec<PyRef<'_, PyTensor>>,
        grads: Vec<PyRef<'_, PyTensor>>,
    ) -> PyResult<Vec<PyTensor>> {
        step_optimizer(&mut self.inner, params, grads)
    }
}

#[pyclass(name = "RAdam")]
pub struct PyRAdam {
    inner: RAdam,
}

#[pymethods]
impl PyRAdam {
    #[new]
    #[pyo3(signature = (params, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0))]
    fn new(
        params: Vec<PyRef<'_, PyTensor>>,
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        weight_decay: f32,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let refs: Vec<&DenseTensor> = params.iter().map(|p| &p.inner).collect();
        let cfg = RAdamConfig { lr, beta1, beta2, eps, weight_decay };
        Ok(Self { inner: RAdam::new(ctx, &refs, cfg).map_err(compute_err)? })
    }

    #[getter]
    fn lr(&self) -> f32 { self.inner.lr() }
    fn set_lr(&mut self, lr: f32) { self.inner.set_lr(lr); }
    fn step(
        &mut self,
        params: Vec<PyRef<'_, PyTensor>>,
        grads: Vec<PyRef<'_, PyTensor>>,
    ) -> PyResult<Vec<PyTensor>> {
        step_optimizer(&mut self.inner, params, grads)
    }
}

#[pyclass(name = "Lion")]
pub struct PyLion {
    inner: Lion,
}

#[pymethods]
impl PyLion {
    #[new]
    #[pyo3(signature = (params, lr=1e-4, beta1=0.9, beta2=0.99, weight_decay=0.0))]
    fn new(
        params: Vec<PyRef<'_, PyTensor>>,
        lr: f32,
        beta1: f32,
        beta2: f32,
        weight_decay: f32,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let refs: Vec<&DenseTensor> = params.iter().map(|p| &p.inner).collect();
        let cfg = LionConfig { lr, beta1, beta2, weight_decay };
        Ok(Self { inner: Lion::new(ctx, &refs, cfg).map_err(compute_err)? })
    }

    #[getter]
    fn lr(&self) -> f32 { self.inner.lr() }
    fn set_lr(&mut self, lr: f32) { self.inner.set_lr(lr); }
    fn step(
        &mut self,
        params: Vec<PyRef<'_, PyTensor>>,
        grads: Vec<PyRef<'_, PyTensor>>,
    ) -> PyResult<Vec<PyTensor>> {
        step_optimizer(&mut self.inner, params, grads)
    }
}

#[pyclass(name = "Adafactor")]
pub struct PyAdafactor {
    inner: Adafactor,
}

#[pymethods]
impl PyAdafactor {
    #[new]
    #[pyo3(signature = (params, lr=1e-3, decay_rate=-0.8, eps1=1e-30, clip_threshold=1.0, weight_decay=0.0))]
    fn new(
        params: Vec<PyRef<'_, PyTensor>>,
        lr: f32,
        decay_rate: f32,
        eps1: f32,
        clip_threshold: f32,
        weight_decay: f32,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let refs: Vec<&DenseTensor> = params.iter().map(|p| &p.inner).collect();
        let cfg = AdafactorConfig { lr, decay_rate, eps1, clip_threshold, weight_decay };
        Ok(Self { inner: Adafactor::new(ctx, &refs, cfg).map_err(compute_err)? })
    }

    #[getter]
    fn lr(&self) -> f32 { self.inner.lr() }
    fn set_lr(&mut self, lr: f32) { self.inner.set_lr(lr); }
    #[getter]
    fn state_numel(&self) -> usize { self.inner.state_numel() }
    fn step(
        &mut self,
        params: Vec<PyRef<'_, PyTensor>>,
        grads: Vec<PyRef<'_, PyTensor>>,
    ) -> PyResult<Vec<PyTensor>> {
        step_optimizer(&mut self.inner, params, grads)
    }
}

#[pyfunction]
#[pyo3(signature = (g, rows, cols, steps=5, eps=1e-7))]
fn muon_newton_schulz_5(
    g: Vec<f32>,
    rows: usize,
    cols: usize,
    steps: usize,
    eps: f32,
) -> PyResult<Vec<f32>> {
    if g.len() != rows * cols {
        return Err(PyValueError::new_err("g length must equal rows * cols"));
    }
    Ok(rust_muon_newton_schulz_5(&g, rows, cols, steps, eps))
}

#[pyclass(name = "Muon")]
pub struct PyMuon {
    inner: Muon,
}

#[pymethods]
impl PyMuon {
    #[new]
    #[pyo3(signature = (lr=0.02, momentum=0.95, nesterov=true, ns_steps=5, weight_decay=0.0, eps=1e-7, match_rms_scale=true))]
    fn new(
        lr: f32,
        momentum: f32,
        nesterov: bool,
        ns_steps: usize,
        weight_decay: f32,
        eps: f32,
        match_rms_scale: bool,
    ) -> Self {
        Self {
            inner: Muon::new(MuonConfig {
                lr,
                momentum,
                nesterov,
                ns_steps,
                weight_decay,
                eps,
                match_rms_scale,
            }),
        }
    }

    #[getter]
    fn step_count(&self) -> u64 {
        self.inner.step_count()
    }

    fn step(
        &mut self,
        params: Vec<PyRef<'_, PyTensor>>,
        grads: Vec<PyRef<'_, PyTensor>>,
    ) -> PyResult<Vec<PyTensor>> {
        if params.len() != grads.len() {
            return Err(PyValueError::new_err("params and grads length mismatch"));
        }
        let ctx = cpu_ctx()?;
        let mut owned: Vec<DenseTensor> = params.iter().map(|p| p.inner.clone()).collect();
        let grefs: Vec<&DenseTensor> = grads.iter().map(|g| &g.inner).collect();
        {
            let mut prefs: Vec<&mut DenseTensor> = owned.iter_mut().collect();
            self.inner
                .step_params(&ctx, &mut prefs, &grefs)
                .map_err(compute_err)?;
        }
        Ok(owned.into_iter().map(|inner| PyTensor { inner }).collect())
    }
}

#[pyclass(name = "Lbfgs")]
pub struct PyLbfgs {
    inner: Lbfgs,
}

#[pymethods]
impl PyLbfgs {
    #[new]
    #[pyo3(signature = (lr=1.0, history_size=10, max_line_search=20, c1_armijo=1e-4, tol_grad=1e-6))]
    fn new(
        lr: f64,
        history_size: usize,
        max_line_search: usize,
        c1_armijo: f64,
        tol_grad: f64,
    ) -> Self {
        Self {
            inner: Lbfgs::new(LbfgsConfig {
                lr,
                history_size,
                max_line_search,
                c1_armijo,
                tol_grad,
            }),
        }
    }

    fn reset(&mut self) {
        self.inner.reset();
    }

    /// Runs one strong-Wolfe/Armijo L-BFGS step using Python callable `eval_fn(x: list[float]) -> (loss, grad)`.
    /// Returns `(new_x, loss, grad_norm)`.
    fn step_closure(
        &mut self,
        x: Vec<f64>,
        eval_fn: &Bound<'_, PyAny>,
    ) -> PyResult<(Vec<f64>, f64, f64)> {
        let mut x_mut = x;
        let mut py_err: Option<PyErr> = None;
        let (loss, gnorm) = self.inner.step_closure(&mut x_mut, |cur| {
            if py_err.is_some() {
                return (f64::INFINITY, vec![0.0; cur.len()]);
            }
            match eval_fn
                .call1((cur.to_vec(),))
                .and_then(|res| res.extract::<(f64, Vec<f64>)>())
            {
                Ok(pair) => pair,
                Err(e) => {
                    py_err = Some(e);
                    (f64::INFINITY, vec![0.0; cur.len()])
                }
            }
        });
        if let Some(e) = py_err {
            return Err(e);
        }
        Ok((x_mut, loss, gnorm))
    }
}

#[pyclass(name = "GradScaler")]
pub struct PyGradScaler {
    inner: GradScaler,
}

#[pymethods]
impl PyGradScaler {
    #[new]
    #[pyo3(signature = (init_scale=65536.0, growth_factor=2.0, backoff_factor=0.5, growth_interval=2000))]
    fn new(
        init_scale: f32,
        growth_factor: f32,
        backoff_factor: f32,
        growth_interval: usize,
    ) -> Self {
        Self {
            inner: GradScaler::new(init_scale, growth_factor, backoff_factor, growth_interval),
        }
    }

    #[getter]
    fn scale(&self) -> f32 { self.inner.scale }
    #[getter]
    fn skipped_steps(&self) -> usize { self.inner.skipped_steps }

    fn scale_grads(&self, grads: Vec<PyRef<'_, PyTensor>>) -> PyResult<Vec<PyTensor>> {
        let ctx = cpu_ctx()?;
        let mut owned: Vec<DenseTensor> = grads.iter().map(|g| g.inner.clone()).collect();
        self.inner
            .scale_grads_inplace(&ctx, &mut owned)
            .map_err(compute_err)?;
        Ok(owned.into_iter().map(|inner| PyTensor { inner }).collect())
    }

    /// Unscales `grads`, checks finiteness, applies `AdamW.step()` if all finite, and updates scale.
    /// Returns `(step_applied, updated_params)`.
    fn step_adamw(
        &mut self,
        opt: &mut PyAdamW,
        params: Vec<PyRef<'_, PyTensor>>,
        grads: Vec<PyRef<'_, PyTensor>>,
    ) -> PyResult<(bool, Vec<PyTensor>)> {
        let ctx = cpu_ctx()?;
        let mut p_owned: Vec<DenseTensor> = params.iter().map(|p| p.inner.clone()).collect();
        let mut g_owned: Vec<DenseTensor> = grads.iter().map(|g| g.inner.clone()).collect();
        let applied = {
            let mut prefs: Vec<&mut DenseTensor> = p_owned.iter_mut().collect();
            self.inner
                .step_and_update(&ctx, &mut opt.inner, &mut prefs, &mut g_owned)
                .map_err(compute_err)?
        };
        Ok((
            applied,
            p_owned.into_iter().map(|inner| PyTensor { inner }).collect(),
        ))
    }
}

#[pyclass(name = "GradAccumulator")]
pub struct PyGradAccumulator {
    inner: GradAccumulator,
}

#[pymethods]
impl PyGradAccumulator {
    #[new]
    fn new() -> Self {
        Self {
            inner: GradAccumulator::new(),
        }
    }

    #[getter]
    fn micro_steps(&self) -> usize {
        self.inner.micro_steps()
    }

    fn add_micro_grads(&mut self, grads: Vec<PyRef<'_, PyTensor>>) -> PyResult<()> {
        let ctx = cpu_ctx()?;
        let owned: Vec<DenseTensor> = grads.iter().map(|g| g.inner.clone()).collect();
        self.inner
            .add_micro_grads(&ctx, owned)
            .map_err(compute_err)
    }

    fn finish_mean(&mut self) -> PyResult<Vec<PyTensor>> {
        let ctx = cpu_ctx()?;
        let out = self.inner.finish_mean(&ctx).map_err(compute_err)?;
        Ok(out.into_iter().map(|inner| PyTensor { inner }).collect())
    }
}

#[pyfunction]
fn clip_grad_norm(grads: Vec<PyRef<'_, PyTensor>>, max_norm: f32) -> PyResult<(f32, Vec<PyTensor>)> {
    let ctx = cpu_ctx()?;
    let mut owned: Vec<DenseTensor> = grads.iter().map(|g| g.inner.clone()).collect();
    let total_norm = rust_clip_grad_norm(&ctx, &mut owned, max_norm).map_err(compute_err)?;
    Ok((
        total_norm,
        owned.into_iter().map(|inner| PyTensor { inner }).collect(),
    ))
}

// ============================================================================
// Complete 9-Scheduler Suite
// ============================================================================

#[pyclass(name = "CosineWarmupScheduler", frozen)]
#[derive(Clone, Copy)]
pub struct PyCosineWarmupScheduler {
    inner: CosineWarmupScheduler,
}
#[pymethods]
impl PyCosineWarmupScheduler {
    #[new]
    fn new(base_lr: f32, min_lr: f32, warmup_steps: usize, total_steps: usize) -> Self {
        Self {
            inner: CosineWarmupScheduler { base_lr, min_lr, warmup_steps, total_steps },
        }
    }
    fn lr_at(&self, step: usize) -> f32 { self.inner.lr_at(step) }
}

#[pyclass(name = "StepLR", frozen)]
#[derive(Clone, Copy)]
pub struct PyStepLR {
    inner: StepLR,
}
#[pymethods]
impl PyStepLR {
    #[new]
    fn new(base_lr: f32, step_size: usize, gamma: f32) -> Self {
        Self { inner: StepLR { base_lr, step_size, gamma } }
    }
    fn lr_at(&self, step: usize) -> f32 { self.inner.lr_at(step) }
}

#[pyclass(name = "MultiStepLR", frozen)]
#[derive(Clone)]
pub struct PyMultiStepLR {
    inner: MultiStepLR,
}
#[pymethods]
impl PyMultiStepLR {
    #[new]
    fn new(base_lr: f32, milestones: Vec<usize>, gamma: f32) -> Self {
        Self { inner: MultiStepLR { base_lr, milestones, gamma } }
    }
    fn lr_at(&self, step: usize) -> f32 { self.inner.lr_at(step) }
}

#[pyclass(name = "ExponentialLR", frozen)]
#[derive(Clone, Copy)]
pub struct PyExponentialLR {
    inner: ExponentialLR,
}
#[pymethods]
impl PyExponentialLR {
    #[new]
    fn new(base_lr: f32, gamma: f32) -> Self {
        Self { inner: ExponentialLR { base_lr, gamma } }
    }
    fn lr_at(&self, step: usize) -> f32 { self.inner.lr_at(step) }
}

#[pyclass(name = "LinearLR", frozen)]
#[derive(Clone, Copy)]
pub struct PyLinearLR {
    inner: LinearLR,
}
#[pymethods]
impl PyLinearLR {
    #[new]
    #[pyo3(signature = (base_lr, start_factor=0.33333334, end_factor=1.0, total_iters=5))]
    fn new(base_lr: f32, start_factor: f32, end_factor: f32, total_iters: usize) -> Self {
        Self { inner: LinearLR { base_lr, start_factor, end_factor, total_iters } }
    }
    fn lr_at(&self, step: usize) -> f32 { self.inner.lr_at(step) }
}

#[pyclass(name = "PolynomialLR", frozen)]
#[derive(Clone, Copy)]
pub struct PyPolynomialLR {
    inner: PolynomialLR,
}
#[pymethods]
impl PyPolynomialLR {
    #[new]
    #[pyo3(signature = (base_lr, end_lr=0.0, total_iters=100, power=1.0))]
    fn new(base_lr: f32, end_lr: f32, total_iters: usize, power: f32) -> Self {
        Self { inner: PolynomialLR { base_lr, end_lr, total_iters, power } }
    }
    fn lr_at(&self, step: usize) -> f32 { self.inner.lr_at(step) }
}

#[pyclass(name = "OneCycleLR", frozen)]
#[derive(Clone, Copy)]
pub struct PyOneCycleLR {
    inner: OneCycleLR,
}
#[pymethods]
impl PyOneCycleLR {
    #[new]
    #[pyo3(signature = (max_lr, total_steps, pct_start=0.3, div_factor=25.0, final_div_factor=1e4))]
    fn new(
        max_lr: f32,
        total_steps: usize,
        pct_start: f32,
        div_factor: f32,
        final_div_factor: f32,
    ) -> Self {
        Self {
            inner: OneCycleLR { max_lr, total_steps, pct_start, div_factor, final_div_factor },
        }
    }
    fn lr_at(&self, step: usize) -> f32 { self.inner.lr_at(step) }
}

#[pyclass(name = "CosineAnnealingWarmRestarts", frozen)]
#[derive(Clone, Copy)]
pub struct PyCosineAnnealingWarmRestarts {
    inner: CosineAnnealingWarmRestarts,
}
#[pymethods]
impl PyCosineAnnealingWarmRestarts {
    #[new]
    #[pyo3(signature = (base_lr, t_0, t_mult=1, eta_min=0.0))]
    fn new(base_lr: f32, t_0: usize, t_mult: usize, eta_min: f32) -> Self {
        Self { inner: CosineAnnealingWarmRestarts { base_lr, eta_min, t_0, t_mult } }
    }
    fn lr_at(&self, step: usize) -> f32 { self.inner.lr_at(step) }
}

#[pyclass(name = "ReduceLROnPlateau")]
pub struct PyReduceLROnPlateau {
    inner: ReduceLROnPlateau,
}
#[pymethods]
impl PyReduceLROnPlateau {
    #[new]
    #[pyo3(signature = (initial_lr, factor=0.1, patience=10, min_lr=0.0))]
    fn new(initial_lr: f32, factor: f32, patience: usize, min_lr: f32) -> Self {
        Self { inner: ReduceLROnPlateau::new(initial_lr, factor, patience, min_lr) }
    }

    #[getter]
    fn lr(&self) -> f32 { self.inner.lr }

    fn step_metric(&mut self, metric: f32) -> f32 {
        self.inner.step_metric(metric)
    }
}

// ============================================================================
// Forward-Mode AD (DualTensor, jvp, kth_directional_derivative) & Implicit/ODE
// ============================================================================

#[pyclass(name = "DualTensor")]
#[derive(Clone)]
pub struct PyDualTensor {
    inner: DualTensor,
}

#[pymethods]
impl PyDualTensor {
    #[staticmethod]
    fn constant(primal: &PyTensor) -> Self {
        Self { inner: DualTensor::constant(primal.inner.clone()) }
    }

    #[staticmethod]
    #[pyo3(signature = (primal, tangent, level=1))]
    fn new_dual(primal: &PyTensor, tangent: &PyTensor, level: u32) -> PyResult<Self> {
        let lvl = DiffLevelId::new(level.max(1)).unwrap();
        Ok(Self {
            inner: DualTensor::new(primal.inner.clone(), lvl, tangent.inner.clone())
                .map_err(compute_err)?,
        })
    }

    #[getter]
    fn nesting_order(&self) -> usize {
        self.inner.nesting_order()
    }

    fn primal(&self) -> PyTensor {
        PyTensor { inner: self.inner.primal().clone() }
    }

    #[pyo3(signature = (level=1))]
    fn tangent(&self, level: u32) -> Option<PyTensor> {
        let lvl = DiffLevelId::new(level.max(1))?;
        self.inner.tangent_at(lvl).cloned().map(|inner| PyTensor { inner })
    }

    fn add(&self, rhs: &PyDualTensor) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self { inner: self.inner.add(&ctx, &rhs.inner).map_err(compute_err)? })
    }
    fn sub(&self, rhs: &PyDualTensor) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self { inner: self.inner.sub(&ctx, &rhs.inner).map_err(compute_err)? })
    }
    fn mul(&self, rhs: &PyDualTensor) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self { inner: self.inner.mul(&ctx, &rhs.inner).map_err(compute_err)? })
    }
    fn div(&self, rhs: &PyDualTensor) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self { inner: self.inner.div(&ctx, &rhs.inner).map_err(compute_err)? })
    }
    fn matmul(&self, rhs: &PyDualTensor) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self { inner: self.inner.matmul(&ctx, &rhs.inner).map_err(compute_err)? })
    }
    fn scale(&self, s: f32) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self { inner: self.inner.scale(&ctx, s).map_err(compute_err)? })
    }
    fn sin(&self) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self { inner: self.inner.sin(&ctx).map_err(compute_err)? })
    }
    fn cos(&self) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self { inner: self.inner.cos(&ctx).map_err(compute_err)? })
    }
    fn exp(&self) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self { inner: self.inner.exp(&ctx).map_err(compute_err)? })
    }
    fn log(&self) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self { inner: self.inner.log(&ctx).map_err(compute_err)? })
    }
    fn sqrt(&self) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self { inner: self.inner.sqrt(&ctx).map_err(compute_err)? })
    }
    fn tanh(&self) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self { inner: self.inner.tanh(&ctx).map_err(compute_err)? })
    }
    fn sigmoid(&self) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self { inner: self.inner.sigmoid(&ctx).map_err(compute_err)? })
    }
    fn silu(&self) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self { inner: self.inner.silu(&ctx).map_err(compute_err)? })
    }
    fn gelu(&self) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self { inner: self.inner.gelu(&ctx).map_err(compute_err)? })
    }
    fn relu(&self) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self { inner: self.inner.relu(&ctx).map_err(compute_err)? })
    }
    fn pow_u32(&self, exp: u32) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self { inner: self.inner.pow_u32(&ctx, exp).map_err(compute_err)? })
    }
    fn sum_all(&self) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self { inner: self.inner.sum_all(&ctx).map_err(compute_err)? })
    }
    fn __add__(&self, rhs: &PyDualTensor) -> PyResult<Self> { self.add(rhs) }
    fn __sub__(&self, rhs: &PyDualTensor) -> PyResult<Self> { self.sub(rhs) }
    fn __mul__(&self, rhs: &PyDualTensor) -> PyResult<Self> { self.mul(rhs) }
    fn __truediv__(&self, rhs: &PyDualTensor) -> PyResult<Self> { self.div(rhs) }
    fn __matmul__(&self, rhs: &PyDualTensor) -> PyResult<Self> { self.matmul(rhs) }
}

/// Forward-mode Jacobian-Vector Product `jvp(fn, primal, tangent) -> (out_primal, out_tangent)`.
#[pyfunction]
fn jvp(
    func: &Bound<'_, PyAny>,
    primal: &PyTensor,
    tangent: &PyTensor,
) -> PyResult<(PyTensor, PyTensor)> {
    let ctx = cpu_ctx()?;
    let py_err: std::cell::RefCell<Option<PyErr>> = std::cell::RefCell::new(None);
    let res = rust_jvp(
        &ctx,
        |_c, d| {
            let py_d = PyDualTensor { inner: d.clone() };
            match func
                .call1((py_d,))
                .and_then(|out| out.extract::<PyDualTensor>())
            {
                Ok(out_d) => Ok(out_d.inner),
                Err(e) => {
                    *py_err.borrow_mut() = Some(e);
                    Err(ComputeError::InvalidArgument("jvp Python callback failed"))
                }
            }
        },
        &primal.inner,
        &tangent.inner,
    );
    if let Some(e) = py_err.into_inner() {
        return Err(e);
    }
    let (p, t) = res.map_err(compute_err)?;
    Ok((PyTensor { inner: p }, PyTensor { inner: t }))
}

/// Arbitrary k-th order directional derivative `D^order_v f(x)` via nested forward-mode `DualTensor`.
#[pyfunction]
#[pyo3(signature = (func, primal, direction, order=2))]
fn kth_directional_derivative(
    func: &Bound<'_, PyAny>,
    primal: &PyTensor,
    direction: &PyTensor,
    order: usize,
) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    let py_err: std::cell::RefCell<Option<PyErr>> = std::cell::RefCell::new(None);
    let res = rust_kth_directional_derivative(
        &ctx,
        |_c, d| {
            let py_d = PyDualTensor { inner: d.clone() };
            match func
                .call1((py_d,))
                .and_then(|out| out.extract::<PyDualTensor>())
            {
                Ok(out_d) => Ok(out_d.inner),
                Err(e) => {
                    *py_err.borrow_mut() = Some(e);
                    Err(ComputeError::InvalidArgument(
                        "kth_directional_derivative Python callback failed",
                    ))
                }
            }
        },
        &primal.inner,
        &direction.inner,
        order,
    );
    if let Some(e) = py_err.into_inner() {
        return Err(e);
    }
    Ok(PyTensor { inner: res.map_err(compute_err)? })
}

/// Exact Physics-Informed Neural Network (PINN) derivatives `(u, du/dx, d^2u/dx^2)` along `direction`.
#[pyfunction]
fn pinn_pde_derivatives(
    func: &Bound<'_, PyAny>,
    coords: &PyTensor,
    direction: &PyTensor,
) -> PyResult<(PyTensor, PyTensor, PyTensor)> {
    let ctx = cpu_ctx()?;
    let py_err: std::cell::RefCell<Option<PyErr>> = std::cell::RefCell::new(None);
    let res = rust_pinn_pde_derivatives(
        &ctx,
        |_c, d| {
            let py_d = PyDualTensor { inner: d.clone() };
            match func
                .call1((py_d,))
                .and_then(|out| out.extract::<PyDualTensor>())
            {
                Ok(out_d) => Ok(out_d.inner),
                Err(e) => {
                    *py_err.borrow_mut() = Some(e);
                    Err(ComputeError::InvalidArgument(
                        "pinn_pde_derivatives Python callback failed",
                    ))
                }
            }
        },
        &coords.inner,
        &direction.inner,
    );
    if let Some(e) = py_err.into_inner() {
        return Err(e);
    }
    let (u, d1, d2) = res.map_err(compute_err)?;
    Ok((
        PyTensor { inner: u },
        PyTensor { inner: d1 },
        PyTensor { inner: d2 },
    ))
}

#[pyclass(name = "ImplicitIftSolver")]
pub struct PyImplicitIftSolver {
    inner: ImplicitIftSolver,
}

#[pymethods]
impl PyImplicitIftSolver {
    #[new]
    #[pyo3(signature = (max_fwd_iters=200, fwd_tol=1e-6))]
    fn new(max_fwd_iters: usize, fwd_tol: f64) -> Self {
        let mut inner = ImplicitIftSolver::default();
        inner.max_fwd_iters = max_fwd_iters;
        inner.fwd_tol = fwd_tol;
        Self { inner }
    }

    /// Finds fixed point `z* = g(z*)` returning `(z_star, iterations, residual)`.
    fn solve_fixed_point(
        &self,
        z0: &PyTensor,
        g_fn: &Bound<'_, PyAny>,
    ) -> PyResult<(PyTensor, usize, f64)> {
        let ctx = cpu_ctx()?;
        let py_err: std::cell::RefCell<Option<PyErr>> = std::cell::RefCell::new(None);
        let res = self.inner.solve_fixed_point(&ctx, &z0.inner, |_c, z| {
            let py_z = PyTensor { inner: z.clone() };
            match g_fn.call1((py_z,)).and_then(|o| o.extract::<PyTensor>()) {
                Ok(out) => Ok(out.inner),
                Err(e) => {
                    *py_err.borrow_mut() = Some(e);
                    Err(ComputeError::InvalidArgument("solve_fixed_point callback failed"))
                }
            }
        });
        if let Some(e) = py_err.into_inner() {
            return Err(e);
        }
        let (z_star, iters, diff) = res.map_err(compute_err)?;
        Ok((PyTensor { inner: z_star }, iters, diff))
    }
}

#[pyclass(name = "NeuralOdeAdjoint")]
pub struct PyNeuralOdeAdjoint {
    inner: NeuralOdeAdjoint,
}

#[pymethods]
impl PyNeuralOdeAdjoint {
    #[new]
    #[pyo3(signature = (num_steps=16))]
    fn new(num_steps: usize) -> Self {
        Self { inner: NeuralOdeAdjoint::new(num_steps) }
    }

    /// Integrates `dz/dt = f(z, t)` from `t0` to `t1` using RK4.
    fn integrate_rk4(
        &self,
        z0: &PyTensor,
        t0: f32,
        t1: f32,
        f_fn: &Bound<'_, PyAny>,
    ) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        let py_err: std::cell::RefCell<Option<PyErr>> = std::cell::RefCell::new(None);
        let res = self.inner.integrate_rk4(&ctx, &z0.inner, t0, t1, |_c, z, t| {
            let py_z = PyTensor { inner: z.clone() };
            match f_fn.call1((py_z, t)).and_then(|o| o.extract::<PyTensor>()) {
                Ok(out) => Ok(out.inner),
                Err(e) => {
                    *py_err.borrow_mut() = Some(e);
                    Err(ComputeError::InvalidArgument("integrate_rk4 callback failed"))
                }
            }
        });
        if let Some(e) = py_err.into_inner() {
            return Err(e);
        }
        Ok(PyTensor { inner: res.map_err(compute_err)? })
    }
}

/// Per-parameter-group LR / weight-decay specification (`synop_autograd::ParamGroup`).
#[pyclass(name = "ParamGroup")]
#[derive(Clone)]
pub struct PyParamGroup {
    inner: ParamGroup,
}

#[pymethods]
impl PyParamGroup {
    #[new]
    #[pyo3(signature = (param_indices, lr, weight_decay=0.0))]
    fn new(param_indices: Vec<usize>, lr: f32, weight_decay: f32) -> Self {
        Self {
            inner: ParamGroup {
                param_indices,
                lr,
                weight_decay,
            },
        }
    }

    #[getter]
    fn param_indices(&self) -> Vec<usize> {
        self.inner.param_indices.clone()
    }
    #[getter]
    fn lr(&self) -> f32 {
        self.inner.lr
    }
    #[getter]
    fn weight_decay(&self) -> f32 {
        self.inner.weight_decay
    }
}

/// Serializable optimizer state dictionary (`synop_autograd::OptimizerStateDict`).
#[pyclass(name = "OptimizerStateDict")]
#[derive(Clone)]
pub struct PyOptimizerStateDict {
    inner: OptimizerStateDict,
}

#[pymethods]
impl PyOptimizerStateDict {
    #[new]
    #[pyo3(signature = (optimizer_type, step_count=0))]
    fn new(optimizer_type: String, step_count: u32) -> Self {
        Self {
            inner: OptimizerStateDict {
                optimizer_type,
                step_count,
                tensors: std::collections::HashMap::new(),
            },
        }
    }

    #[getter]
    fn optimizer_type(&self) -> &str {
        &self.inner.optimizer_type
    }

    #[getter]
    fn step_count(&self) -> u32 {
        self.inner.step_count
    }

    fn tensor_keys(&self) -> Vec<String> {
        let mut keys: Vec<String> = self.inner.tensors.keys().cloned().collect();
        keys.sort();
        keys
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("optimizer_type", &self.inner.optimizer_type)?;
        d.set_item("step_count", self.inner.step_count)?;
        let td = PyDict::new(py);
        for (k, (shape, vals)) in &self.inner.tensors {
            td.set_item(k, (shape.clone(), vals.clone()))?;
        }
        d.set_item("tensors", td)?;
        Ok(d)
    }
}

/// Forward-mode nesting guard metadata (`synop_autograd::ForwardDualGuard`).
#[pyclass(name = "ForwardDualGuard", frozen)]
pub struct PyForwardDualGuard;

#[pymethods]
impl PyForwardDualGuard {
    #[staticmethod]
    fn max_nesting_depth() -> u16 {
        ForwardDualGuard::MAX_NESTING_DEPTH
    }

    /// Enters `depth` nested forward-AD dual levels and validates stack guard lifecycle.
    #[staticmethod]
    #[pyo3(signature = (depth=1))]
    fn verify_nested_enter(depth: usize) -> PyResult<usize> {
        let mut guards = Vec::with_capacity(depth);
        for _ in 0..depth {
            guards.push(ForwardDualGuard::enter().map_err(compute_err)?);
        }
        Ok(guards.len())
    }
}

/// Exact Hessian-vector product `H(x) @ v` via `synop_autograd::HvpLinearOperator`.
#[pyfunction]
fn hvp(
    grad_fn: Py<PyAny>,
    point: &PyTensor,
    vector: &PyTensor,
) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    let err_slot: std::sync::Mutex<Option<PyErr>> = std::sync::Mutex::new(None);
    let op = HvpLinearOperator::new(point.inner.clone(), |_c, dual| {
        Python::with_gil(|py| {
            let py_d = PyDualTensor {
                inner: dual.clone(),
            };
            match grad_fn.bind(py).call1((py_d,)).and_then(|o| o.extract::<PyDualTensor>()) {
                Ok(out) => Ok(out.inner),
                Err(e) => {
                    *err_slot.lock().unwrap() = Some(e);
                    Err(ComputeError::InvalidArgument("hvp grad_fn callback failed"))
                }
            }
        })
    });
    let v_l2 = L2Tensor::from_dense(vector.inner.clone());
    let res = op.matvec(&ctx, &v_l2);
    if let Some(e) = err_slot.into_inner().unwrap() {
        return Err(e);
    }
    Ok(PyTensor {
        inner: res
            .map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?
            .into_dense(),
    })
}

/// Zero-extra-pass fused gradient L2 norm + finite verification + optional in-place clipping.
#[pyfunction]
fn clip_and_verify_grads(grads: Vec<PyRefMut<'_, PyTensor>>, max_norm: f32) -> PyResult<f32> {
    let ctx = cpu_ctx()?;
    let max_pos = synop_dtype::PositiveF32::try_new(max_norm)
        .map_err(|e| PyValueError::new_err(format!("clip_and_verify_grads max_norm: {e}")))?;
    let mut owned: Vec<synop_compute::DenseTensor> = grads.iter().map(|g| g.inner.clone()).collect();
    let verified = synop_autograd::VerifiedGrads::clip_and_verify(&ctx, &mut owned, max_pos)
        .map_err(|e| PyRuntimeError::new_err(format!("clip_and_verify_grads: {e}")))?;
    let total_norm = verified.total_norm().get();
    for (mut py_g, new_g) in grads.into_iter().zip(owned.into_iter()) {
        py_g.inner = new_g;
    }
    Ok(total_norm)
}

pub fn register_autograd_module(py: Python<'_>, parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let m = PyModule::new(py, "autograd")?;
    m.add_class::<PyTrackedTensor>()?;
    m.add_class::<PyGradStore>()?;
    m.add_class::<PyTape>()?;
    m.add_class::<PyParamGroup>()?;
    m.add_class::<PyOptimizerStateDict>()?;
    m.add_class::<PyForwardDualGuard>()?;
    m.add_class::<PyAdamW>()?;
    m.add_class::<PyAdam>()?;
    m.add_class::<PySgd>()?;
    m.add_class::<PyRmsprop>()?;
    m.add_class::<PyAdagrad>()?;
    m.add_class::<PyAdadelta>()?;
    m.add_class::<PyNAdam>()?;
    m.add_class::<PyRAdam>()?;
    m.add_class::<PyLion>()?;
    m.add_class::<PyAdafactor>()?;
    m.add_class::<PyMuon>()?;
    m.add_class::<PyLbfgs>()?;
    m.add_class::<PyGradScaler>()?;
    m.add_class::<PyGradAccumulator>()?;
    m.add_class::<PyCosineWarmupScheduler>()?;
    m.add_class::<PyStepLR>()?;
    m.add_class::<PyMultiStepLR>()?;
    m.add_class::<PyExponentialLR>()?;
    m.add_class::<PyLinearLR>()?;
    m.add_class::<PyPolynomialLR>()?;
    m.add_class::<PyOneCycleLR>()?;
    m.add_class::<PyCosineAnnealingWarmRestarts>()?;
    m.add_class::<PyReduceLROnPlateau>()?;
    m.add_class::<PyDualTensor>()?;
    m.add_class::<PyImplicitIftSolver>()?;
    m.add_class::<PyNeuralOdeAdjoint>()?;
    m.add_function(wrap_pyfunction!(clip_grad_norm, &m)?)?;
    m.add_function(wrap_pyfunction!(clip_and_verify_grads, &m)?)?;
    m.add_function(wrap_pyfunction!(muon_newton_schulz_5, &m)?)?;
    m.add_function(wrap_pyfunction!(jvp, &m)?)?;
    m.add_function(wrap_pyfunction!(kth_directional_derivative, &m)?)?;
    m.add_function(wrap_pyfunction!(pinn_pde_derivatives, &m)?)?;
    m.add_function(wrap_pyfunction!(hvp, &m)?)?;
    parent.add_submodule(&m)?;
    Ok(())
}
