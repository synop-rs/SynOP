use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use synop_math::{
    Adadelta, AdadeltaConfig, Adafactor, AdafactorConfig, Adagrad, AdagradConfig, Adam,
    AdamConfig, AdamW, AdamWConfig, AsyncGradOffloader, GradAccumulator, GradScaler, Lbfgs,
    LbfgsConfig, Lion, LionConfig, Muon, MuonConfig, NAdam, NAdamConfig, OffloadOptimizerKind,
    Optimizer, RAdam, RAdamConfig, Rmsprop, RmspropConfig, Sam, SamConfig, Sgd, SgdConfig,
    clip_grad_norm_ as rust_clip_grad_norm, muon_newton_schulz_5 as rust_muon_newton_schulz_5,
};
use synop_compute::DenseTensor;

use crate::python::{PyTensor, cpu_ctx, ctx_for_py_device, ctx_for_tensor};

use super::{compute_err, step_optimizer};

fn ctx_for_tensors(
    ts: &[PyRef<'_, PyTensor>],
) -> PyResult<std::sync::Arc<synop_compute::ComputeContext>> {
    match ts.first() {
        Some(t) => ctx_for_tensor(&t.inner),
        None => cpu_ctx(),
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
        let ctx = ctx_for_tensors(&params)?;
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
        let ctx = ctx_for_tensors(&params)?;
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
        let ctx = ctx_for_tensors(&params)?;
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
        let ctx = ctx_for_tensors(&params)?;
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
        let ctx = ctx_for_tensors(&params)?;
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
        let ctx = ctx_for_tensors(&params)?;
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
        let ctx = ctx_for_tensors(&params)?;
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
        let ctx = ctx_for_tensors(&params)?;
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
        let ctx = ctx_for_tensors(&params)?;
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
        let ctx = ctx_for_tensors(&params)?;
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
pub(super) fn muon_newton_schulz_5(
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
        let ctx = ctx_for_tensors(&params)?;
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
        let ctx = ctx_for_tensors(&grads)?;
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
        let ctx = ctx_for_tensors(&params)?;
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
pub(super) fn clip_grad_norm(grads: Vec<PyRef<'_, PyTensor>>, max_norm: f32) -> PyResult<(f32, Vec<PyTensor>)> {
    let ctx = ctx_for_tensors(&grads)?;
    let mut owned: Vec<DenseTensor> = grads.iter().map(|g| g.inner.clone()).collect();
    let total_norm = rust_clip_grad_norm(&ctx, &mut owned, max_norm).map_err(compute_err)?;
    Ok((
        total_norm,
        owned.into_iter().map(|inner| PyTensor { inner }).collect(),
    ))
}

/// Asynchronous Gradient Offloader & Multi-Optimizer Host-RAM engine exposed to Python.
#[pyclass(name = "AsyncGradOffloader")]
pub struct PyAsyncGradOffloader {
    inner: AsyncGradOffloader,
}

#[pymethods]
impl PyAsyncGradOffloader {
    #[new]
    #[pyo3(signature = (params, optimizer="adamw", lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.01, momentum=0.9, alpha=0.99, ns_steps=5))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        params: Vec<PyRef<'_, PyTensor>>,
        optimizer: &str,
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        weight_decay: f32,
        momentum: f32,
        alpha: f32,
        ns_steps: usize,
    ) -> PyResult<Self> {
        let ctx = ctx_for_tensors(&params)?;
        let refs: Vec<&DenseTensor> = params.iter().map(|p| &p.inner).collect();
        let kind = match optimizer {
            "sgd" => OffloadOptimizerKind::Sgd {
                lr,
                momentum,
                weight_decay,
            },
            "adam" => OffloadOptimizerKind::Adam {
                lr,
                beta1,
                beta2,
                eps,
                weight_decay,
            },
            "adamw" => OffloadOptimizerKind::AdamW {
                lr,
                beta1,
                beta2,
                eps,
                weight_decay,
            },
            "lion" => OffloadOptimizerKind::Lion {
                lr,
                beta1,
                beta2,
                weight_decay,
            },
            "rmsprop" => OffloadOptimizerKind::Rmsprop {
                lr,
                alpha,
                eps,
                momentum,
                weight_decay,
            },
            "adagrad" => OffloadOptimizerKind::Adagrad {
                lr,
                eps,
                weight_decay,
            },
            "muon" => OffloadOptimizerKind::Muon {
                lr,
                momentum,
                weight_decay,
                ns_steps,
            },
            _ => {
                return Err(PyValueError::new_err(format!(
                    "unknown offload optimizer '{optimizer}' (expected sgd/adam/adamw/lion/rmsprop/adagrad/muon)"
                )))
            }
        };
        let inner =
            AsyncGradOffloader::with_optimizer(ctx, &refs, kind).map_err(compute_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn optimizer(&self) -> &'static str {
        self.inner.optimizer_kind().name()
    }

    #[getter]
    fn host_optimizer_state_bytes(&self) -> usize {
        self.inner.host_optimizer_state_bytes()
    }

    fn enqueue_grad(&mut self, param_idx: usize, grad: &PyTensor) -> PyResult<()> {
        self.inner
            .enqueue_grad(param_idx, grad.inner.clone())
            .map_err(compute_err)
    }

    fn finish_micro_batch(&mut self) {
        self.inner.finish_micro_batch();
    }

    fn step_host(&mut self, params: Vec<PyRef<'_, PyTensor>>) -> PyResult<(Vec<PyTensor>, u64, usize)> {
        let mut owned: Vec<DenseTensor> = params.iter().map(|p| p.inner.clone()).collect();
        let mut muts: Vec<&mut DenseTensor> = owned.iter_mut().collect();
        let stats = self.inner.step_host(&mut muts).map_err(compute_err)?;
        Ok((
            owned.into_iter().map(|inner| PyTensor { inner }).collect(),
            stats.step,
            stats.host_optimizer_state_bytes,
        ))
    }
}

/// Sharpness-Aware Minimization (`SAM` / Adaptive `ASAM`) 1:1 Python wrapper.
#[pyclass(name = "Sam")]
pub struct PySam {
    inner: Sam,
}

#[pymethods]
impl PySam {
    #[new]
    #[pyo3(signature = (num_params, rho=0.05, adaptive=false, eps=1e-12, device=None))]
    fn new(
        num_params: usize,
        rho: f32,
        adaptive: bool,
        eps: f32,
        device: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let ctx = ctx_for_py_device(device)?;
        let cfg = SamConfig { rho, adaptive, eps };
        let inner = Sam::new(ctx, num_params, cfg).map_err(compute_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn rho(&self) -> f32 {
        self.inner.config().rho
    }

    #[getter]
    fn adaptive(&self) -> bool {
        self.inner.config().adaptive
    }

    #[getter]
    fn is_perturbed(&self) -> bool {
        self.inner.is_perturbed()
    }

    /// Step 1: returns `(perturbed_params, grad_norm)` after moving `w <- w + ε(w)`.
    fn first_step(
        &mut self,
        params: Vec<PyRef<'_, PyTensor>>,
        grads: Vec<PyRef<'_, PyTensor>>,
    ) -> PyResult<(Vec<PyTensor>, f64)> {
        let mut owned: Vec<DenseTensor> = params.iter().map(|p| p.inner.clone()).collect();
        let mut p_muts: Vec<&mut DenseTensor> = owned.iter_mut().collect();
        let g_refs: Vec<&DenseTensor> = grads.iter().map(|g| &g.inner).collect();
        let norm = self
            .inner
            .first_step(&mut p_muts, &g_refs)
            .map_err(compute_err)?;
        Ok((
            owned.into_iter().map(|inner| PyTensor { inner }).collect(),
            norm,
        ))
    }

    /// Restores `w + ε(w) -> w` and returns the restored parameter tensors.
    fn restore(&mut self, params: Vec<PyRef<'_, PyTensor>>) -> PyResult<Vec<PyTensor>> {
        let mut owned: Vec<DenseTensor> = params.iter().map(|p| p.inner.clone()).collect();
        let mut p_muts: Vec<&mut DenseTensor> = owned.iter_mut().collect();
        self.inner.restore(&mut p_muts).map_err(compute_err)?;
        Ok(owned.into_iter().map(|inner| PyTensor { inner }).collect())
    }

    /// Step 2: restores `w <- w - ε(w)` and delegates the update to any Python base optimizer
    /// (`AdamW`, `Sgd`, `Lion`, `Muon`, etc.) via `.step(restored_params, adv_grads)`.
    fn second_step(
        &mut self,
        py: Python<'_>,
        params: Vec<PyRef<'_, PyTensor>>,
        adv_grads: Py<PyAny>,
        base_optimizer: Py<PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let restored = self.restore(params)?;
        let py_restored: Vec<Py<PyTensor>> = restored
            .into_iter()
            .map(|t| Py::new(py, t))
            .collect::<PyResult<_>>()?;
        base_optimizer.call_method1(py, "step", (py_restored, adv_grads))
    }
}
