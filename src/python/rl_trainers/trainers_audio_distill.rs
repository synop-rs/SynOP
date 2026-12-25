use std::sync::Arc;

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use synop_framework::alignment::{AudioLmDpoConfig, AudioLmDpoTrainer, PreferencePair};
use synop_framework::rl::{AudioLmGrpoConfig, AudioLmGrpoTrainer};
use synop_framework::distill::{AudioLmOpdConfig, AudioLmOpdTrainer, DmdBatchItem, DmdConfig, DmdTrainer, ScmBatchItem, ScmConfig, ScmTrainer};

use super::bridges_llm::{
    PyPolicyBackend, PyRewardFn, PyRolloutBackend, PyTeacherPolicy, resolve_ref_policy,
    resolve_weight_sync,
};
use super::bridges_world_gen::{PyGeneratorBackend, PyScoreCriticBackend};
use super::convert::{DefaultPayloadKind, dict_get, parse_audio_lm_rollout, parse_prompts};
use super::helpers::{
    fw_err_to_py, make_train_config, parse_advantage_kind, parse_audio_opd_mode,
    parse_dpo_loss_kind, parse_kl_kind, parse_opd_divergence, step_summary_to_py,
};

// ============================================================================
// 16..20: Audio LM & Distillation (DMD / DMD2 / sCM) Trainers
// ============================================================================

#[pyclass(name = "AudioLmGrpoTrainer")]
pub struct PyAudioLmGrpoTrainer {
    inner: AudioLmGrpoTrainer<PyPolicyBackend>,
    step_count: usize,
}

#[pymethods]
impl PyAudioLmGrpoTrainer {
    #[new]
    #[pyo3(signature = (
        policy,
        rollout,
        reward_fn,
        *,
        ref_policy=None,
        use_cached_ref=false,
        weight_sync=None,
        learning_rate=1e-4,
        max_grad_norm=Some(1.0),
        group_size=4,
        ppo_epochs=1,
        clip_low=0.2,
        clip_high=0.2,
        kl_beta=0.04,
        kl_kind="k3",
        advantage_kind="standard",
        text_weight=1.0,
        codebook_weights=None,
        alignment_penalty_weight=0.05,
        min_frames_per_tok=1.0,
        max_frames_per_tok=8.0,
        weight_sync_every=Some(1),
        seed=42
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        policy: &Bound<'_, PyAny>,
        rollout: &Bound<'_, PyAny>,
        reward_fn: &Bound<'_, PyAny>,
        ref_policy: Option<&Bound<'_, PyAny>>,
        use_cached_ref: bool,
        weight_sync: Option<&Bound<'_, PyAny>>,
        learning_rate: f64,
        max_grad_norm: Option<f64>,
        group_size: usize,
        ppo_epochs: usize,
        clip_low: f64,
        clip_high: f64,
        kl_beta: f64,
        kl_kind: &str,
        advantage_kind: &str,
        text_weight: f64,
        codebook_weights: Option<Vec<f64>>,
        alignment_penalty_weight: f64,
        min_frames_per_tok: f64,
        max_frames_per_tok: f64,
        weight_sync_every: Option<usize>,
        seed: u64,
    ) -> PyResult<Self> {
        let cfg = AudioLmGrpoConfig {
            train: make_train_config(learning_rate, max_grad_norm, weight_sync_every, seed),
            group_size,
            ppo_epochs,
            clip_low,
            clip_high,
            kl_beta,
            kl_estimator: parse_kl_kind(kl_kind)?,
            advantage_kind: parse_advantage_kind(advantage_kind)?,
            text_weight,
            codebook_weights: codebook_weights.unwrap_or_else(|| vec![1.0, 0.5, 0.25, 0.25]),
            alignment_penalty_weight,
            min_frames_per_tok,
            max_frames_per_tok,
        };
        let pol = PyPolicyBackend::from_py(py, policy)?;
        let roll = Arc::new(PyRolloutBackend::from_py(
            rollout,
            DefaultPayloadKind::AudioLm,
        )?);
        let rew = Arc::new(PyRewardFn::from_py(reward_fn)?);
        let mut trainer = AudioLmGrpoTrainer::new(cfg, pol, roll, rew).map_err(fw_err_to_py)?;
        if let Some(rp) = resolve_ref_policy(ref_policy, use_cached_ref)? {
            trainer = trainer.with_ref_policy(rp);
        }
        if let Some(ws) = resolve_weight_sync(weight_sync)? {
            trainer = trainer.with_weight_sync(ws);
        }
        Ok(Self {
            inner: trainer,
            step_count: 0,
        })
    }

    #[getter]
    fn step_count(&self) -> usize {
        self.step_count
    }

    fn step<'py>(
        &mut self,
        py: Python<'py>,
        prompts: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let parsed = parse_prompts(prompts, false)?;
        let summary = self.inner.train_step(&parsed).map_err(fw_err_to_py)?;
        self.step_count = summary.step;
        step_summary_to_py(py, &summary)
    }
}

#[pyclass(name = "AudioLmDpoTrainer")]
pub struct PyAudioLmDpoTrainer {
    inner: AudioLmDpoTrainer<PyPolicyBackend>,
    step_count: usize,
}

#[pymethods]
impl PyAudioLmDpoTrainer {
    #[new]
    #[pyo3(signature = (
        policy,
        *,
        ref_policy=None,
        use_cached_ref=false,
        learning_rate=1e-4,
        max_grad_norm=Some(1.0),
        beta=0.1,
        loss_kind="sigmoid",
        label_smoothing=0.0,
        simpo_gamma=0.5,
        text_weight=1.0,
        codebook_weights=None,
        length_normalize=true,
        seed=42
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        policy: &Bound<'_, PyAny>,
        ref_policy: Option<&Bound<'_, PyAny>>,
        use_cached_ref: bool,
        learning_rate: f64,
        max_grad_norm: Option<f64>,
        beta: f64,
        loss_kind: &str,
        label_smoothing: f64,
        simpo_gamma: f64,
        text_weight: f64,
        codebook_weights: Option<Vec<f64>>,
        length_normalize: bool,
        seed: u64,
    ) -> PyResult<Self> {
        let cfg = AudioLmDpoConfig {
            train: make_train_config(learning_rate, max_grad_norm, None, seed),
            beta,
            loss_kind: parse_dpo_loss_kind(loss_kind, label_smoothing, simpo_gamma)?,
            text_weight,
            codebook_weights: codebook_weights.unwrap_or_else(|| vec![1.0, 0.5, 0.25, 0.25]),
            length_normalize,
        };
        let pol = PyPolicyBackend::from_py(py, policy)?;
        let rp = resolve_ref_policy(ref_policy, use_cached_ref)?;
        let trainer = AudioLmDpoTrainer::new(cfg, pol, rp).map_err(fw_err_to_py)?;
        Ok(Self {
            inner: trainer,
            step_count: 0,
        })
    }

    #[getter]
    fn step_count(&self) -> usize {
        self.step_count
    }

    fn step<'py>(
        &mut self,
        py: Python<'py>,
        pairs: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let mut parsed = Vec::new();
        for (idx, item) in pairs.try_iter()?.enumerate() {
            let item = item?;
            let d = item
                .downcast::<PyDict>()
                .map_err(|_| PyTypeError::new_err("each audio preference pair must be a dict"))?;
            let prompt_id: u64 = dict_get(d, "prompt_id")?
                .map(|v| v.extract())
                .transpose()?
                .unwrap_or(idx as u64);
            let chosen = parse_audio_lm_rollout(
                dict_get(d, "chosen")?
                    .ok_or_else(|| PyValueError::new_err("audio pair missing 'chosen'"))?
                    .downcast::<PyDict>()
                    .map_err(|_| PyTypeError::new_err("'chosen' must be a dict"))?,
            )?;
            let rejected = parse_audio_lm_rollout(
                dict_get(d, "rejected")?
                    .ok_or_else(|| PyValueError::new_err("audio pair missing 'rejected'"))?
                    .downcast::<PyDict>()
                    .map_err(|_| PyTypeError::new_err("'rejected' must be a dict"))?,
            )?;
            parsed.push(PreferencePair {
                prompt_id,
                chosen,
                rejected,
            });
        }
        let summary = self.inner.train_step(&parsed).map_err(fw_err_to_py)?;
        self.step_count = summary.step;
        step_summary_to_py(py, &summary)
    }
}

#[pyclass(name = "AudioLmOpdTrainer")]
pub struct PyAudioLmOpdTrainer {
    inner: AudioLmOpdTrainer<PyPolicyBackend>,
    step_count: usize,
}

#[pymethods]
impl PyAudioLmOpdTrainer {
    #[new]
    #[pyo3(signature = (
        student,
        rollout,
        teacher,
        *,
        acoustic_ref=None,
        use_cached_ref=false,
        weight_sync=None,
        learning_rate=1e-4,
        max_grad_norm=Some(1.0),
        group_size=2,
        mode="speech_to_speech",
        divergence="reverse_kl",
        jsd_beta=0.5,
        skew_alpha=0.1,
        text_weight=1.0,
        codebook_weights=None,
        acoustic_anchor_weight=0.2,
        weight_sync_every=Some(1),
        seed=42
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        student: &Bound<'_, PyAny>,
        rollout: &Bound<'_, PyAny>,
        teacher: &Bound<'_, PyAny>,
        acoustic_ref: Option<&Bound<'_, PyAny>>,
        use_cached_ref: bool,
        weight_sync: Option<&Bound<'_, PyAny>>,
        learning_rate: f64,
        max_grad_norm: Option<f64>,
        group_size: usize,
        mode: &str,
        divergence: &str,
        jsd_beta: f64,
        skew_alpha: f64,
        text_weight: f64,
        codebook_weights: Option<Vec<f64>>,
        acoustic_anchor_weight: f64,
        weight_sync_every: Option<usize>,
        seed: u64,
    ) -> PyResult<Self> {
        let cfg = AudioLmOpdConfig {
            train: make_train_config(learning_rate, max_grad_norm, weight_sync_every, seed),
            group_size,
            mode: parse_audio_opd_mode(mode)?,
            divergence: parse_opd_divergence(divergence, jsd_beta, skew_alpha)?,
            text_weight,
            codebook_weights: codebook_weights.unwrap_or_else(|| vec![1.0, 0.5, 0.25, 0.25]),
            acoustic_anchor_weight,
        };
        let stu = PyPolicyBackend::from_py(py, student)?;
        let roll = Arc::new(PyRolloutBackend::from_py(
            rollout,
            DefaultPayloadKind::AudioLm,
        )?);
        let tea = Arc::new(PyTeacherPolicy::from_py(teacher)?);
        let mut trainer = AudioLmOpdTrainer::new(cfg, stu, roll, tea).map_err(fw_err_to_py)?;
        if let Some(rp) = resolve_ref_policy(acoustic_ref, use_cached_ref)? {
            trainer = trainer.with_acoustic_ref(rp);
        }
        if let Some(ws) = resolve_weight_sync(weight_sync)? {
            trainer = trainer.with_weight_sync(ws);
        }
        Ok(Self {
            inner: trainer,
            step_count: 0,
        })
    }

    #[getter]
    fn step_count(&self) -> usize {
        self.step_count
    }

    fn step<'py>(
        &mut self,
        py: Python<'py>,
        prompts: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let parsed = parse_prompts(prompts, false)?;
        let summary = self.inner.train_step(&parsed).map_err(fw_err_to_py)?;
        self.step_count = summary.step;
        step_summary_to_py(py, &summary)
    }
}

#[pyclass(name = "DmdTrainer")]
pub struct PyDmdTrainer {
    inner: DmdTrainer<PyGeneratorBackend, PyScoreCriticBackend>,
    step_count: usize,
}

#[pymethods]
impl PyDmdTrainer {
    #[new]
    #[pyo3(signature = (
        generator,
        score_critic,
        *,
        gan_discriminator=None,
        weight_sync=None,
        learning_rate=1e-4,
        max_grad_norm=Some(1.0),
        fake_score_lr=1e-4,
        fake_score_steps_per_gen_step=2,
        normalize_dmd_grad=true,
        gan_weight=0.0,
        regression_anchor_weight=0.0,
        weight_sync_every=Some(1),
        seed=42
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        generator: &Bound<'_, PyAny>,
        score_critic: &Bound<'_, PyAny>,
        gan_discriminator: Option<&Bound<'_, PyAny>>,
        weight_sync: Option<&Bound<'_, PyAny>>,
        learning_rate: f64,
        max_grad_norm: Option<f64>,
        fake_score_lr: f64,
        fake_score_steps_per_gen_step: usize,
        normalize_dmd_grad: bool,
        gan_weight: f64,
        regression_anchor_weight: f64,
        weight_sync_every: Option<usize>,
        seed: u64,
    ) -> PyResult<Self> {
        let cfg = DmdConfig {
            train: make_train_config(learning_rate, max_grad_norm, weight_sync_every, seed),
            fake_score_lr,
            fake_score_steps_per_gen_step,
            normalize_dmd_grad,
            gan_weight,
            regression_anchor_weight,
        };
        let gen = PyGeneratorBackend::from_py(py, generator)?;
        let critic = PyScoreCriticBackend::from_py(score_critic, gan_discriminator)?;
        let mut trainer = DmdTrainer::new(cfg, gen, critic).map_err(fw_err_to_py)?;
        if let Some(ws) = resolve_weight_sync(weight_sync)? {
            trainer = trainer.with_weight_sync(ws);
        }
        Ok(Self {
            inner: trainer,
            step_count: 0,
        })
    }

    #[getter]
    fn step_count(&self) -> usize {
        self.step_count
    }

    fn step<'py>(
        &mut self,
        py: Python<'py>,
        batch: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let mut parsed = Vec::new();
        for item in batch.try_iter()? {
            let item = item?;
            let d = item
                .downcast::<PyDict>()
                .map_err(|_| PyTypeError::new_err("each DMD batch item must be a dict"))?;
            let noise: Vec<f32> = dict_get(d, "noise")?
                .ok_or_else(|| PyValueError::new_err("DMD item missing 'noise'"))?
                .extract()?;
            let conditioning: Vec<f32> = dict_get(d, "conditioning")?
                .map(|v| v.extract())
                .transpose()?
                .unwrap_or_default();
            let diffusion_noise: Vec<f32> = dict_get(d, "diffusion_noise")?
                .ok_or_else(|| PyValueError::new_err("DMD item missing 'diffusion_noise'"))?
                .extract()?;
            let timestep: f32 = dict_get(d, "timestep")?
                .ok_or_else(|| PyValueError::new_err("DMD item missing 'timestep'"))?
                .extract()?;
            let real_sample: Option<Vec<f32>> = dict_get(d, "real_sample")?
                .map(|v| v.extract())
                .transpose()?;
            let ode_anchor: Option<Vec<f32>> = dict_get(d, "ode_anchor")?
                .map(|v| v.extract())
                .transpose()?;
            parsed.push(DmdBatchItem {
                noise,
                conditioning,
                diffusion_noise,
                timestep,
                real_sample,
                ode_anchor,
            });
        }
        let summary = self.inner.train_step(&parsed).map_err(fw_err_to_py)?;
        self.step_count = summary.step;
        step_summary_to_py(py, &summary)
    }
}

#[pyclass(name = "ScmTrainer")]
pub struct PyScmTrainer {
    inner: ScmTrainer<PyGeneratorBackend>,
    step_count: usize,
}

#[pymethods]
impl PyScmTrainer {
    #[new]
    #[pyo3(signature = (
        generator,
        *,
        learning_rate=1e-4,
        max_grad_norm=Some(1.0),
        huber_c=0.05,
        tangent_warmup_steps=10,
        seed=42
    ))]
    fn new(
        py: Python<'_>,
        generator: &Bound<'_, PyAny>,
        learning_rate: f64,
        max_grad_norm: Option<f64>,
        huber_c: f64,
        tangent_warmup_steps: usize,
        seed: u64,
    ) -> PyResult<Self> {
        let cfg = ScmConfig {
            train: make_train_config(learning_rate, max_grad_norm, None, seed),
            huber_c,
            tangent_warmup_steps,
        };
        let gen = PyGeneratorBackend::from_py(py, generator)?;
        let trainer = ScmTrainer::new(cfg, gen).map_err(fw_err_to_py)?;
        Ok(Self {
            inner: trainer,
            step_count: 0,
        })
    }

    #[getter]
    fn step_count(&self) -> usize {
        self.step_count
    }

    fn step<'py>(
        &mut self,
        py: Python<'py>,
        batch: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let mut parsed = Vec::new();
        for item in batch.try_iter()? {
            let item = item?;
            let d = item
                .downcast::<PyDict>()
                .map_err(|_| PyTypeError::new_err("each sCM batch item must be a dict"))?;
            let clean_sample: Vec<f32> = dict_get(d, "clean_sample")?
                .ok_or_else(|| PyValueError::new_err("sCM item missing 'clean_sample'"))?
                .extract()?;
            let noise: Vec<f32> = dict_get(d, "noise")?
                .ok_or_else(|| PyValueError::new_err("sCM item missing 'noise'"))?
                .extract()?;
            let conditioning: Vec<f32> = dict_get(d, "conditioning")?
                .map(|v| v.extract())
                .transpose()?
                .unwrap_or_default();
            let t_high: f32 = dict_get(d, "t_high")?
                .ok_or_else(|| PyValueError::new_err("sCM item missing 't_high'"))?
                .extract()?;
            let t_low: f32 = dict_get(d, "t_low")?
                .ok_or_else(|| PyValueError::new_err("sCM item missing 't_low'"))?
                .extract()?;
            parsed.push(ScmBatchItem {
                clean_sample,
                noise,
                conditioning,
                t_high,
                t_low,
            });
        }
        let summary = self.inner.train_step(&parsed).map_err(fw_err_to_py)?;
        self.step_count = summary.step;
        step_summary_to_py(py, &summary)
    }
}
