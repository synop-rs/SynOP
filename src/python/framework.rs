//! Layer 6 (`synop-framework::core`) PyO3 bindings exposed as `synop._core.framework`:
//! - `TrainConfig`, `GradAccumController`, `clip_grad_norm_l2`
//! - `InMemoryCheckpointStore` (flat parameter/metric/extras snapshot persistence)

use std::collections::BTreeMap;
use std::sync::Arc;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

use synop_framework::{
    clip_grad_norm_l2 as rust_clip_grad_norm_l2, Callback, CallbackAction, CallbackChain,
    CheckpointMeta, CheckpointPort, CheckpointSnapshot, DiagnosticsCallback,
    DiagnosticsCallbackConfig, FrameworkError, FrameworkResult, GradAccumController,
    HistoryCallback, InMemoryCheckpointStore, MetricMap, StepSummary, TrainConfig, TrainEvent,
    TrainRunSummary,
};

fn fw_err(e: FrameworkError) -> PyErr {
    PyValueError::new_err(e.to_string())
}

#[pyclass(name = "TrainConfig")]
#[derive(Clone)]
pub struct PyTrainConfig {
    inner: TrainConfig,
}

#[pymethods]
impl PyTrainConfig {
    #[new]
    #[pyo3(signature = (max_steps=100, grad_accum_steps=1, learning_rate=1e-4, max_grad_norm=Some(1.0), seed=42, log_every=1, eval_every=None, checkpoint_every=None, weight_sync_every=Some(1)))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        max_steps: usize,
        grad_accum_steps: usize,
        learning_rate: f64,
        max_grad_norm: Option<f64>,
        seed: u64,
        log_every: usize,
        eval_every: Option<usize>,
        checkpoint_every: Option<usize>,
        weight_sync_every: Option<usize>,
    ) -> PyResult<Self> {
        let inner = TrainConfig {
            max_steps,
            grad_accum_steps,
            learning_rate,
            max_grad_norm,
            seed,
            log_every,
            eval_every,
            checkpoint_every,
            weight_sync_every,
        };
        inner.validate().map_err(fw_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn max_steps(&self) -> usize {
        self.inner.max_steps
    }
    #[getter]
    fn grad_accum_steps(&self) -> usize {
        self.inner.grad_accum_steps
    }
    #[getter]
    fn learning_rate(&self) -> f64 {
        self.inner.learning_rate
    }
    #[getter]
    fn max_grad_norm(&self) -> Option<f64> {
        self.inner.max_grad_norm
    }
    #[getter]
    fn seed(&self) -> u64 {
        self.inner.seed
    }
    #[getter]
    fn log_every(&self) -> usize {
        self.inner.log_every
    }
    #[getter]
    fn eval_every(&self) -> Option<usize> {
        self.inner.eval_every
    }
    #[getter]
    fn checkpoint_every(&self) -> Option<usize> {
        self.inner.checkpoint_every
    }
    #[getter]
    fn weight_sync_every(&self) -> Option<usize> {
        self.inner.weight_sync_every
    }

    fn validate(&self) -> PyResult<()> {
        self.inner.validate().map_err(fw_err)
    }

    fn __repr__(&self) -> String {
        format!(
            "TrainConfig(max_steps={}, grad_accum_steps={}, lr={}, seed={})",
            self.inner.max_steps,
            self.inner.grad_accum_steps,
            self.inner.learning_rate,
            self.inner.seed
        )
    }
}

#[pyclass(name = "GradAccumController")]
pub struct PyGradAccumController {
    inner: GradAccumController,
}

#[pymethods]
impl PyGradAccumController {
    #[new]
    fn new(accum_steps: usize) -> Self {
        Self {
            inner: GradAccumController::new(accum_steps),
        }
    }

    fn record_micro_step(&mut self) -> bool {
        self.inner.record_micro_step()
    }

    #[getter]
    fn optimizer_step(&self) -> usize {
        self.inner.optimizer_step()
    }

    #[getter]
    fn accum_scale(&self) -> f32 {
        self.inner.accum_scale()
    }
}

#[pyfunction]
fn clip_grad_norm_l2(mut grads: Vec<f32>, max_norm: f64) -> (f64, Vec<f32>) {
    let norm = rust_clip_grad_norm_l2(&mut grads, max_norm);
    (norm, grads)
}

#[pyclass(name = "InMemoryCheckpointStore")]
pub struct PyInMemoryCheckpointStore {
    inner: Arc<InMemoryCheckpointStore>,
}

#[pymethods]
impl PyInMemoryCheckpointStore {
    #[new]
    fn new() -> Self {
        Self {
            inner: InMemoryCheckpointStore::new(),
        }
    }

    #[pyo3(signature = (tag, step, weight_generation, params, metrics=None, extras=None))]
    fn save(
        &self,
        tag: String,
        step: usize,
        weight_generation: u64,
        params: BTreeMap<String, Vec<f32>>,
        metrics: Option<BTreeMap<String, f64>>,
        extras: Option<BTreeMap<String, Vec<u8>>>,
    ) -> PyResult<String> {
        let mut mm = MetricMap::new();
        if let Some(m) = metrics {
            for (k, v) in m {
                mm.insert(k, v);
            }
        }
        let snap = CheckpointSnapshot {
            meta: CheckpointMeta {
                step,
                tag,
                weight_generation,
                metrics: mm,
            },
            params,
            extras: extras.unwrap_or_default(),
        };
        self.inner.save(&snap).map_err(fw_err)
    }

    fn load<'py>(&self, py: Python<'py>, tag: &str) -> PyResult<Bound<'py, PyDict>> {
        let snap = self.inner.load(tag).map_err(fw_err)?;
        let d = PyDict::new(py);
        d.set_item("tag", snap.meta.tag)?;
        d.set_item("step", snap.meta.step)?;
        d.set_item("weight_generation", snap.meta.weight_generation)?;
        d.set_item("metrics", snap.meta.metrics.scalars)?;
        d.set_item("params", snap.params)?;
        let extras = PyDict::new(py);
        for (k, v) in snap.extras {
            extras.set_item(k, PyBytes::new(py, &v))?;
        }
        d.set_item("extras", extras)?;
        Ok(d)
    }

    fn list_tags(&self) -> PyResult<Vec<String>> {
        self.inner.list_tags().map_err(fw_err)
    }
}

#[pyclass(name = "HistoryCallback")]
pub struct PyHistoryCallback {
    inner: Arc<HistoryCallback>,
}

#[pymethods]
impl PyHistoryCallback {
    #[new]
    fn new() -> Self {
        Self { inner: HistoryCallback::new() }
    }

    #[pyo3(signature = (step, loss, metrics=None))]
    fn record_step(&self, step: usize, loss: f64, metrics: Option<BTreeMap<String, f64>>) -> PyResult<()> {
        let mut mm = MetricMap::new();
        mm.insert("loss", loss);
        if let Some(extra) = metrics {
            for (k, v) in extra {
                mm.insert(k, v);
            }
        }
        let _ = self
            .inner
            .on_event(TrainEvent::StepEnd { step, metrics: &mm })
            .map_err(fw_err)?;
        Ok(())
    }

    fn step_history(&self) -> Vec<(usize, BTreeMap<String, f64>)> {
        self.inner
            .step_history()
            .into_iter()
            .map(|(s, m)| (s, m.scalars))
            .collect()
    }
}

struct PyFnCallback {
    func: Py<PyAny>,
}

impl Callback for PyFnCallback {
    fn on_event(&self, event: TrainEvent<'_>) -> FrameworkResult<CallbackAction> {
        let stop = Python::with_gil(|py| -> bool {
            let step = match event {
                TrainEvent::StepEnd { step, .. } => step,
                _ => 0,
            };
            match self.func.bind(py).call1((step,)) {
                Ok(obj) => obj
                    .extract::<String>()
                    .map(|s| s.eq_ignore_ascii_case("stop"))
                    .unwrap_or(false),
                Err(_) => false,
            }
        });
        Ok(if stop {
            CallbackAction::StopTraining
        } else {
            CallbackAction::Continue
        })
    }
}

#[pyclass(name = "DiagnosticsCallback")]
pub struct PyDiagnosticsCallback {
    inner: Arc<DiagnosticsCallback>,
}

#[pymethods]
impl PyDiagnosticsCallback {
    #[new]
    #[pyo3(signature = (model_name="synop_model", every_n_steps=1, max_history=128, spike_z_threshold=4.5, stop_on_critical=false))]
    fn new(
        model_name: &str,
        every_n_steps: usize,
        max_history: usize,
        spike_z_threshold: f64,
        stop_on_critical: bool,
    ) -> Self {
        let cfg = DiagnosticsCallbackConfig {
            model_name: model_name.to_owned(),
            every_n_steps: every_n_steps.max(1),
            max_history: max_history.max(1),
            spike_z_threshold,
            stop_on_critical,
        };
        Self { inner: DiagnosticsCallback::new(cfg) }
    }

    #[pyo3(signature = (step, metrics))]
    fn on_step_end(&self, step: usize, metrics: BTreeMap<String, f64>) -> PyResult<&'static str> {
        let mut mm = MetricMap::new();
        for (k, v) in metrics {
            mm.insert(k, v);
        }
        let act = self
            .inner
            .on_event(TrainEvent::StepEnd { step, metrics: &mm })
            .map_err(fw_err)?;
        Ok(match act {
            CallbackAction::Continue => "continue",
            CallbackAction::StopTraining => "stop",
        })
    }

    #[getter]
    fn snapshot_count(&self) -> usize {
        self.inner.snapshot_history().len()
    }

    fn export_latest_json(&self) -> Option<String> {
        self.inner.export_latest_json()
    }

    fn export_latest_markdown(&self) -> Option<String> {
        self.inner.export_latest_markdown()
    }

    fn export_latest_html(&self) -> Option<String> {
        self.inner.export_latest_html()
    }
}

#[pyclass(name = "CallbackChain")]
pub struct PyCallbackChain {
    inner: CallbackChain,
}

#[pymethods]
impl PyCallbackChain {
    #[new]
    fn new() -> Self {
        Self { inner: CallbackChain::new() }
    }

    fn push_history(&mut self, hist: &PyHistoryCallback) {
        self.inner.push(Arc::clone(&hist.inner) as Arc<dyn Callback>);
    }

    fn push_diagnostics(&mut self, diag: &PyDiagnosticsCallback) {
        self.inner.push(Arc::clone(&diag.inner) as Arc<dyn Callback>);
    }

    fn push_callable(&mut self, func: Py<PyAny>) {
        self.inner.push(Arc::new(PyFnCallback { func }));
    }

    #[getter]
    fn is_empty(&self) -> bool { self.inner.is_empty() }

    #[pyo3(signature = (step, loss, metrics=None))]
    fn emit_step_end(
        &self,
        step: usize,
        loss: f64,
        metrics: Option<BTreeMap<String, f64>>,
    ) -> PyResult<&'static str> {
        let mut mm = MetricMap::new();
        mm.insert("loss", loss);
        if let Some(extra) = metrics {
            for (k, v) in extra {
                mm.insert(k, v);
            }
        }
        let act = self
            .inner
            .emit(TrainEvent::StepEnd { step, metrics: &mm })
            .map_err(fw_err)?;
        Ok(match act {
            CallbackAction::Continue => "continue",
            CallbackAction::StopTraining => "stop",
        })
    }
}

#[pyclass(name = "StepSummary", frozen)]
#[derive(Clone)]
pub struct PyStepSummary {
    inner: StepSummary,
}

#[pymethods]
impl PyStepSummary {
    #[new]
    #[pyo3(signature = (step, loss, grad_norm=0.0, weight_generation=0, metrics=None))]
    fn new(
        step: usize,
        loss: f64,
        grad_norm: f64,
        weight_generation: u64,
        metrics: Option<BTreeMap<String, f64>>,
    ) -> Self {
        let mut mm = MetricMap::new();
        if let Some(m) = metrics {
            for (k, v) in m {
                mm.insert(k, v);
            }
        }
        Self {
            inner: StepSummary {
                step,
                loss,
                grad_norm,
                weight_generation,
                metrics: mm,
            },
        }
    }

    #[getter]
    fn step(&self) -> usize { self.inner.step }
    #[getter]
    fn loss(&self) -> f64 { self.inner.loss }
    #[getter]
    fn grad_norm(&self) -> f64 { self.inner.grad_norm }
    #[getter]
    fn weight_generation(&self) -> u64 { self.inner.weight_generation }
    #[getter]
    fn metrics(&self) -> BTreeMap<String, f64> { self.inner.metrics.scalars.clone() }
}

#[pyclass(name = "TrainRunSummary", frozen)]
#[derive(Clone)]
pub struct PyTrainRunSummary {
    inner: TrainRunSummary,
}

#[pymethods]
impl PyTrainRunSummary {
    #[new]
    #[pyo3(signature = (total_steps, stopped_early, final_loss, final_weight_generation=0, last_metrics=None))]
    fn new(
        total_steps: usize,
        stopped_early: bool,
        final_loss: f64,
        final_weight_generation: u64,
        last_metrics: Option<BTreeMap<String, f64>>,
    ) -> Self {
        let mut mm = MetricMap::new();
        if let Some(m) = last_metrics {
            for (k, v) in m {
                mm.insert(k, v);
            }
        }
        Self {
            inner: TrainRunSummary {
                total_steps,
                stopped_early,
                final_loss,
                final_weight_generation,
                last_metrics: mm,
            },
        }
    }

    #[getter]
    fn total_steps(&self) -> usize { self.inner.total_steps }
    #[getter]
    fn stopped_early(&self) -> bool { self.inner.stopped_early }
    #[getter]
    fn final_loss(&self) -> f64 { self.inner.final_loss }
    #[getter]
    fn final_weight_generation(&self) -> u64 { self.inner.final_weight_generation }
    #[getter]
    fn last_metrics(&self) -> BTreeMap<String, f64> { self.inner.last_metrics.scalars.clone() }
}

pub fn register_framework_module(py: Python<'_>, parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let m = PyModule::new(py, "framework")?;
    m.add_class::<PyTrainConfig>()?;
    m.add_class::<PyGradAccumController>()?;
    m.add_class::<PyInMemoryCheckpointStore>()?;
    m.add_class::<PyHistoryCallback>()?;
    m.add_class::<PyDiagnosticsCallback>()?;
    m.add_class::<PyCallbackChain>()?;
    m.add_class::<PyStepSummary>()?;
    m.add_class::<PyTrainRunSummary>()?;
    m.add_function(wrap_pyfunction!(clip_grad_norm_l2, &m)?)?;
    parent.add_submodule(&m)?;
    Ok(())
}
