use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use synop_nn::{
    dloop_stage_confidence as rust_dloop_stage_confidence, ConditionedDiTBlock,
    ConditionedDiTConfig, DFlashBlockDiffusionDrafter, DLoopConfidenceMetric,
    DSparkConfidenceDrafter, DiscreteDiffusionScheduler, DraftContext, LatentCycleShiftSchedule,
    MtpModuleChain, NoiseFlowScheduler, NoopParamOverlay, RtcChunkStitcher, SpeculativeDrafter,
    SplitMix64, StaticVerificationScheduler,
};

use crate::python::{cpu_ctx, ctx_for_tensor, PyTensor};

use super::compute_err;

// ============================================================================
// Diffusion / Flow / Discrete Diffusion (LLaDA / TiDAR / DiffusionGemma)
// ============================================================================

#[pyclass(name = "NoiseFlowScheduler", frozen)]
pub struct PyNoiseFlowScheduler { inner: NoiseFlowScheduler }

#[pymethods]
impl PyNoiseFlowScheduler {
    #[staticmethod]
    #[pyo3(signature = (shift=1.0))]
    fn rectified_flow(shift: f32) -> PyResult<Self> {
        Ok(Self { inner: NoiseFlowScheduler::rectified_flow(shift).map_err(compute_err)? })
    }
    #[staticmethod]
    #[pyo3(signature = (num_train_steps=1000, eta=0.0))]
    fn ddim_default(num_train_steps: usize, eta: f32) -> PyResult<Self> {
        Ok(Self { inner: NoiseFlowScheduler::ddim_default(num_train_steps, eta).map_err(compute_err)? })
    }
    fn timesteps(&self, num_inference_steps: usize) -> PyResult<Vec<f32>> {
        self.inner.timesteps(num_inference_steps).map_err(compute_err)
    }
    fn add_noise(&self, clean_x0: &PyTensor, noise: &PyTensor, t_norm: f32) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor {
            inner: self.inner.add_noise(&ctx, &clean_x0.inner, &noise.inner, t_norm).map_err(compute_err)?,
        })
    }
    #[pyo3(signature = (model_output, t_curr, t_next, x_t, seed=None))]
    fn step(
        &self,
        model_output: &PyTensor,
        t_curr: f32,
        t_next: f32,
        x_t: &PyTensor,
        seed: Option<(u64, u64)>,
    ) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor {
            inner: self
                .inner
                .step(&ctx, &model_output.inner, t_curr, t_next, &x_t.inner, seed)
                .map_err(compute_err)?,
        })
    }
    #[staticmethod]
    #[pyo3(signature = (batch, mean=0.0, std=1.0, seed=42, step_idx=0))]
    fn sample_logit_normal_timesteps(
        batch: usize,
        mean: f32,
        std: f32,
        seed: u64,
        step_idx: u64,
    ) -> Vec<f32> {
        NoiseFlowScheduler::sample_logit_normal_timesteps(batch, mean, std, seed, step_idx)
    }
    #[staticmethod]
    #[pyo3(signature = (timesteps, dim, max_period=10000.0))]
    fn sinusoidal_timestep_embedding(timesteps: Vec<f32>, dim: usize, max_period: f32) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor {
            inner: NoiseFlowScheduler::sinusoidal_timestep_embedding(&ctx, &timesteps, dim, max_period)
                .map_err(compute_err)?,
        })
    }
}

#[pyclass(name = "ConditionedDiTBlock")]
pub struct PyConditionedDiTBlock { inner: ConditionedDiTBlock }

#[pymethods]
impl PyConditionedDiTBlock {
    #[new]
    #[pyo3(signature = (d_model, d_cond, n_heads, d_ff=None, seed=42))]
    fn new(
        d_model: usize,
        d_cond: usize,
        n_heads: usize,
        d_ff: Option<usize>,
        seed: u64,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let cfg = ConditionedDiTConfig::standard(d_model, d_cond, n_heads, d_ff.unwrap_or(d_model * 4));
        Ok(Self { inner: ConditionedDiTBlock::new(&ctx, &cfg, &mut rng).map_err(compute_err)? })
    }
    fn forward(&self, hidden: &PyTensor, cond: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor {
            inner: self
                .inner
                .forward_dit_with_overlay(&ctx, &hidden.inner, &cond.inner, None, None, None, "", &NoopParamOverlay)
                .map_err(compute_err)?,
        })
    }
}

#[pyclass(name = "DiscreteDiffusionScheduler", frozen)]
pub struct PyDiscreteDiffusionScheduler { inner: DiscreteDiffusionScheduler }

#[pymethods]
impl PyDiscreteDiffusionScheduler {
    #[staticmethod]
    fn llada_default(vocab_size: usize, mask_token_id: u32) -> Self {
        Self { inner: DiscreteDiffusionScheduler::llada_default(vocab_size, mask_token_id) }
    }
    #[staticmethod]
    fn diffusion_gemma_default(vocab_size: usize, mask_token_id: u32, block_size: usize) -> Self {
        Self {
            inner: DiscreteDiffusionScheduler::diffusion_gemma_default(vocab_size, mask_token_id, block_size),
        }
    }
    #[staticmethod]
    fn tidar_default(vocab_size: usize, mask_token_id: u32) -> Self {
        Self { inner: DiscreteDiffusionScheduler::tidar_default(vocab_size, mask_token_id) }
    }
    #[pyo3(signature = (clean_ids, prompt_len, t, seed=42))]
    fn forward_corrupt_tokens(
        &self,
        clean_ids: Vec<u32>,
        prompt_len: usize,
        t: f32,
        seed: u64,
    ) -> (Vec<u32>, Vec<bool>) {
        self.inner.forward_corrupt_tokens(&clean_ids, prompt_len, t, seed)
    }
    fn compute_masked_diffusion_elbo_loss(
        &self,
        logits: &PyTensor,
        clean_ids: Vec<Vec<u32>>,
        mask_flags: Vec<Vec<bool>>,
        t: f32,
    ) -> PyResult<(f32, usize)> {
        let ctx = cpu_ctx()?;
        self.inner
            .compute_masked_diffusion_elbo_loss(&ctx, &logits.inner, &clean_ids, &mask_flags, t)
            .map_err(compute_err)
    }
}

// ============================================================================
// Speculative Drafters: MTP, DFlash, DSpark
// ============================================================================

fn draft_proposal_to_dict<'py>(
    py: Python<'py>,
    prop: synop_nn::DraftProposal,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("draft_tokens", prop.draft_tokens)?;
    d.set_item("draft_probs", prop.draft_probs)?;
    d.set_item("step_confidences", prop.step_confidences)?;
    d.set_item("drafter_forward_passes", prop.drafter_forward_passes)?;
    Ok(d)
}

#[pyclass(name = "MtpModuleChain")]
pub struct PyMtpModuleChain { inner: MtpModuleChain }

#[pymethods]
impl PyMtpModuleChain {
    #[new]
    #[pyo3(signature = (vocab_size, d_model, depth=3, loss_weight=0.3, seed=42))]
    fn new(vocab_size: usize, d_model: usize, depth: usize, loss_weight: f32, seed: u64) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: MtpModuleChain::new(&ctx, vocab_size, d_model, depth, loss_weight, seed)
                .map_err(compute_err)?,
        })
    }
    fn compute_mtp_training_loss(
        &self,
        h_seq: &PyTensor,
        token_ids: Vec<Vec<u32>>,
    ) -> PyResult<(f32, Vec<f32>)> {
        let ctx = cpu_ctx()?;
        self.inner
            .compute_mtp_training_loss(&ctx, &h_seq.inner, &token_ids)
            .map_err(compute_err)
    }
    #[pyo3(signature = (last_hidden, anchor_tokens, draft_len=3))]
    fn propose_draft<'py>(
        &self,
        py: Python<'py>,
        last_hidden: &PyTensor,
        anchor_tokens: Vec<u32>,
        draft_len: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        let ctx = cpu_ctx()?;
        let dctx = DraftContext {
            last_hidden: last_hidden.inner.clone(),
            anchor_tokens,
            target_layer_contexts: Vec::new(),
        };
        let sched = StaticVerificationScheduler { draft_len };
        let prop = self
            .inner
            .propose_draft(&ctx, &dctx, &sched, "", &NoopParamOverlay)
            .map_err(compute_err)?;
        draft_proposal_to_dict(py, prop)
    }
}

#[pyclass(name = "DFlashBlockDiffusionDrafter")]
pub struct PyDFlashBlockDiffusionDrafter { inner: DFlashBlockDiffusionDrafter }

#[pymethods]
impl PyDFlashBlockDiffusionDrafter {
    #[new]
    #[pyo3(signature = (vocab_size, d_model, block_len=4, num_injected_layers=2, seed=42))]
    fn new(
        vocab_size: usize,
        d_model: usize,
        block_len: usize,
        num_injected_layers: usize,
        seed: u64,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: DFlashBlockDiffusionDrafter::new(
                &ctx, vocab_size, d_model, block_len, num_injected_layers, seed,
            )
            .map_err(compute_err)?,
        })
    }
    #[pyo3(signature = (last_hidden, anchor_tokens, target_layer_contexts=vec![], draft_len=4))]
    fn propose_draft<'py>(
        &self,
        py: Python<'py>,
        last_hidden: &PyTensor,
        anchor_tokens: Vec<u32>,
        target_layer_contexts: Vec<PyRef<'_, PyTensor>>,
        draft_len: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        let ctx = cpu_ctx()?;
        let dctx = DraftContext {
            last_hidden: last_hidden.inner.clone(),
            anchor_tokens,
            target_layer_contexts: target_layer_contexts.iter().map(|t| t.inner.clone()).collect(),
        };
        let sched = StaticVerificationScheduler { draft_len };
        let prop = self
            .inner
            .propose_draft(&ctx, &dctx, &sched, "", &NoopParamOverlay)
            .map_err(compute_err)?;
        draft_proposal_to_dict(py, prop)
    }
}

#[pyclass(name = "DSparkConfidenceDrafter")]
pub struct PyDSparkConfidenceDrafter { inner: DSparkConfidenceDrafter }

#[pymethods]
impl PyDSparkConfidenceDrafter {
    #[new]
    #[pyo3(signature = (vocab_size, d_model, low_rank=16, max_steps=6, seed=42))]
    fn new(
        vocab_size: usize,
        d_model: usize,
        low_rank: usize,
        max_steps: usize,
        seed: u64,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: DSparkConfidenceDrafter::new(&ctx, vocab_size, d_model, low_rank, max_steps, seed)
                .map_err(compute_err)?,
        })
    }
    #[pyo3(signature = (last_hidden, anchor_tokens, draft_len=4))]
    fn propose_draft<'py>(
        &self,
        py: Python<'py>,
        last_hidden: &PyTensor,
        anchor_tokens: Vec<u32>,
        draft_len: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        let ctx = cpu_ctx()?;
        let dctx = DraftContext {
            last_hidden: last_hidden.inner.clone(),
            anchor_tokens,
            target_layer_contexts: Vec::new(),
        };
        let sched = StaticVerificationScheduler { draft_len };
        let prop = self
            .inner
            .propose_draft(&ctx, &dctx, &sched, "", &NoopParamOverlay)
            .map_err(compute_err)?;
        draft_proposal_to_dict(py, prop)
    }
}

fn parse_dloop_confidence_metric(metric: &str) -> PyResult<DLoopConfidenceMetric> {
    match metric.trim().to_ascii_lowercase().as_str() {
        "sum_log_prob" | "sum-log-prob" | "sumlogprob" => Ok(DLoopConfidenceMetric::SumLogProb),
        "mean_log_prob" | "mean-log-prob" | "meanlogprob" => Ok(DLoopConfidenceMetric::MeanLogProb),
        "product_prob" | "product-prob" | "productprob" => Ok(DLoopConfidenceMetric::ProductProb),
        other => Err(PyValueError::new_err(format!(
            "unknown DLoop confidence metric '{other}' (expected 'sum_log_prob', 'mean_log_prob', or 'product_prob')"
        ))),
    }
}

#[pyfunction]
#[pyo3(signature = (probs, metric="sum_log_prob"))]
pub(super) fn dloop_stage_confidence(probs: Vec<f32>, metric: &str) -> PyResult<f64> {
    let parsed_metric = parse_dloop_confidence_metric(metric)?;
    let score = rust_dloop_stage_confidence(&probs, parsed_metric).map_err(compute_err)?;
    Ok(f64::from(score))
}

#[pyfunction]
#[pyo3(signature = (
    prev_chunk,
    proposed_chunk,
    horizon,
    action_dim,
    committed_prefix_len,
    delay_steps,
    soft_mask_decay=2.0,
))]
#[allow(clippy::too_many_arguments)]
pub(super) fn rtc_blend_prefix_inpaint(
    prev_chunk: Vec<f32>,
    proposed_chunk: Vec<f32>,
    horizon: usize,
    action_dim: usize,
    committed_prefix_len: usize,
    delay_steps: usize,
    soft_mask_decay: f32,
) -> PyResult<Vec<f32>> {
    RtcChunkStitcher::blend_prefix_inpaint(
        &prev_chunk,
        &proposed_chunk,
        horizon,
        action_dim,
        committed_prefix_len,
        delay_steps,
        soft_mask_decay,
    )
    .map_err(compute_err)
}

#[pyfunction]
#[pyo3(signature = (video_latent, shift_offset, inverse=false))]
pub(super) fn latent_cycle_shift_frames(
    video_latent: &PyTensor,
    shift_offset: usize,
    inverse: bool,
) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&video_latent.inner)?;
    let out = if inverse {
        LatentCycleShiftSchedule::unshift_frames(&ctx, &video_latent.inner, shift_offset)
    } else {
        LatentCycleShiftSchedule::shift_frames(&ctx, &video_latent.inner, shift_offset)
    }
    .map_err(compute_err)?;
    Ok(PyTensor { inner: out })
}
