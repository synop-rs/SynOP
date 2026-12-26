//! PyO3 bindings for Layer 6 `synop::rl` (`synop._core.rl`).

use std::sync::{Arc, Mutex};

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use synop_framework::distill::{
    audio_text_alignment_loss, depth_distillation_step, depth_ladder_schedule,
    dmd2_gan_critic_loss, dmd2_gan_generator_loss, dmd_regression_anchor_loss,
    dmd_score_matching_grad, fake_score_denoising_loss, opd_divergence_loss, opd_hybrid_advantage,
    refl_direct_reward_loss, scm_consistency_loss, video_temporal_consistency_loss,
    DepthDistillationConfig, DepthDistillationMode, OpdDivergenceKind,
};
use synop_framework::alignment::{bradley_terry_reward_loss, diffusion_dpo_loss, dpo_loss, kto_loss, orpo_loss, DpoLossKind};
use synop_framework::rl::{
    calibrated_decision_loss, cispo_loss_masked, cql_conservative_penalty, ddpo_flow_grpo_loss,
    double_dqn_huber_loss, dreamer_lambda_returns, grpo_loss, gspo_loss_masked, iql_expectile_loss,
    kl_divergence, monte_carlo_returns, n_step_td_targets, ppo_clip_loss, ppo_clip_loss_masked,
    rlcd_reward_from_outcome, rvq_multi_codebook_grpo_loss, sac_actor_loss, sac_alpha_loss,
    sac_critic_loss, td3_actor_loss, world_dynamics_kl_loss, Action, AlignmentSpan,
    CalibratedDecisionObjective, DecisionTarget, EnvTransition, GaeEstimator, GrpoGroupNormalizer,
    KlEstimator, PolicyLossOutput, PrioritizedReplayBuffer, ProperScoringRule, ReplayBuffer,
    RlooEstimator, UniformReplayBuffer,
};
use synop_framework::supervised::sft_masked_ce_loss;

fn to_py_err<E: std::fmt::Display>(e: E) -> PyErr {
    PyValueError::new_err(e.to_string())
}

fn parse_kl_kind(kind: &str) -> PyResult<KlEstimator> {
    match kind.to_ascii_lowercase().as_str() {
        "k1" => Ok(KlEstimator::K1),
        "k2" => Ok(KlEstimator::K2),
        "k3" => Ok(KlEstimator::K3),
        other => Err(PyValueError::new_err(format!(
            "unknown kl_kind '{other}' (expected 'k1', 'k2', or 'k3')"
        ))),
    }
}

#[pyfunction]
#[pyo3(signature = (group_ids, rewards, scale_by_std=true, eps=1e-6))]
fn grpo_advantages(
    group_ids: Vec<u64>,
    rewards: Vec<f32>,
    scale_by_std: bool,
    eps: f64,
) -> PyResult<Vec<f32>> {
    GrpoGroupNormalizer { scale_by_std, eps }
        .compute(&group_ids, &rewards)
        .map_err(to_py_err)
}

#[pyfunction]
fn rloo_advantages(group_ids: Vec<u64>, rewards: Vec<f32>) -> PyResult<Vec<f32>> {
    RlooEstimator
        .compute(&group_ids, &rewards)
        .map_err(to_py_err)
}

#[pyfunction]
#[pyo3(signature = (rewards, values, dones, last_value=0.0, gamma=0.99, gae_lambda=0.95, normalize=true))]
fn gae_advantages(
    rewards: Vec<f32>,
    values: Vec<f32>,
    dones: Vec<bool>,
    last_value: f32,
    gamma: f64,
    gae_lambda: f64,
    normalize: bool,
) -> PyResult<(Vec<f32>, Vec<f32>)> {
    let out = GaeEstimator {
        gamma,
        lambda: gae_lambda,
        normalize,
    }
    .compute(&rewards, &values, &dones, last_value)
    .map_err(to_py_err)?;
    Ok((out.advantages, out.returns))
}

#[pyfunction]
#[pyo3(signature = (new_log_probs, old_log_probs, advantages, clip_low=0.2, clip_high=0.2, entropy_coef=0.0, ref_log_probs=None, kl_coef=0.0, kl_kind="k3"))]
#[allow(clippy::too_many_arguments)]
fn py_ppo_clip_loss<'py>(
    py: Python<'py>,
    new_log_probs: Vec<f32>,
    old_log_probs: Vec<f32>,
    advantages: Vec<f32>,
    clip_low: f64,
    clip_high: f64,
    entropy_coef: f64,
    ref_log_probs: Option<Vec<f32>>,
    kl_coef: f64,
    kl_kind: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let kl = parse_kl_kind(kl_kind)?;
    let out = ppo_clip_loss(
        &new_log_probs,
        &old_log_probs,
        &advantages,
        clip_low,
        clip_high,
        entropy_coef,
        ref_log_probs.as_deref(),
        kl_coef,
        kl,
    )
    .map_err(to_py_err)?;
    let d = PyDict::new(py);
    d.set_item("total_loss", out.total_loss)?;
    d.set_item("policy_loss", out.policy_loss)?;
    d.set_item("kl_loss", out.kl_loss)?;
    d.set_item("entropy_bonus", out.entropy_bonus)?;
    d.set_item("clip_fraction", out.clip_fraction)?;
    d.set_item("approx_kl", out.approx_kl)?;
    d.set_item("log_prob_grads", out.log_prob_grads)?;
    Ok(d)
}

#[pyfunction]
#[pyo3(signature = (policy_chosen_logp, policy_rejected_logp, ref_chosen_logp=None, ref_rejected_logp=None, beta=0.1, kind="sigmoid", label_smoothing=0.0, simpo_gamma=0.5))]
#[allow(clippy::too_many_arguments)]
fn py_dpo_loss<'py>(
    py: Python<'py>,
    policy_chosen_logp: Vec<f32>,
    policy_rejected_logp: Vec<f32>,
    ref_chosen_logp: Option<Vec<f32>>,
    ref_rejected_logp: Option<Vec<f32>>,
    beta: f64,
    kind: &str,
    label_smoothing: f64,
    simpo_gamma: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let loss_kind = match kind.to_ascii_lowercase().as_str() {
        "sigmoid" | "dpo" => DpoLossKind::Sigmoid,
        "ipo" => DpoLossKind::Ipo,
        "cdpo" => DpoLossKind::Cdpo { label_smoothing },
        "simpo" => DpoLossKind::SimPo { gamma: simpo_gamma },
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown dpo kind '{other}' (expected sigmoid/ipo/cdpo/simpo)"
            )))
        }
    };
    let out = dpo_loss(
        &policy_chosen_logp,
        &policy_rejected_logp,
        ref_chosen_logp.as_deref(),
        ref_rejected_logp.as_deref(),
        beta,
        loss_kind,
    )
    .map_err(to_py_err)?;
    let d = PyDict::new(py);
    d.set_item("loss", out.loss)?;
    d.set_item("chosen_reward_mean", out.chosen_reward_mean)?;
    d.set_item("rejected_reward_mean", out.rejected_reward_mean)?;
    d.set_item("margin_mean", out.margin_mean)?;
    d.set_item("accuracy", out.accuracy)?;
    d.set_item("chosen_grads", out.chosen_grads)?;
    d.set_item("rejected_grads", out.rejected_grads)?;
    Ok(d)
}

#[pyfunction]
#[pyo3(signature = (student_log_probs, teacher_log_probs, weights=None, kind="reverse_kl", beta=0.5, alpha=0.1))]
fn py_opd_divergence_loss<'py>(
    py: Python<'py>,
    student_log_probs: Vec<f32>,
    teacher_log_probs: Vec<f32>,
    weights: Option<Vec<f32>>,
    kind: &str,
    beta: f64,
    alpha: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let div = match kind.to_ascii_lowercase().as_str() {
        "reverse_kl" => OpdDivergenceKind::ReverseKl,
        "forward_kl" => OpdDivergenceKind::ForwardKl,
        "jsd" | "generalized_jsd" => OpdDivergenceKind::GeneralizedJsd { beta },
        "skew_kl" => OpdDivergenceKind::SkewKl { alpha },
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown opd divergence '{other}' (expected reverse_kl/forward_kl/jsd/skew_kl)"
            )))
        }
    };
    let out = opd_divergence_loss(
        &student_log_probs,
        &teacher_log_probs,
        weights.as_deref(),
        div,
    )
    .map_err(to_py_err)?;
    let d = PyDict::new(py);
    d.set_item("loss", out.loss)?;
    d.set_item("mean_log_ratio", out.mean_log_ratio)?;
    d.set_item("student_log_prob_grads", out.student_log_prob_grads)?;
    Ok(d)
}

#[pyfunction]
#[pyo3(signature = (x_fake, real_score_pred, fake_score_pred, timestep_weight=1.0, normalize=true))]
fn py_dmd_score_matching_grad(
    x_fake: Vec<f32>,
    real_score_pred: Vec<f32>,
    fake_score_pred: Vec<f32>,
    timestep_weight: f64,
    normalize: bool,
) -> PyResult<(f64, Vec<f32>)> {
    dmd_score_matching_grad(
        &x_fake,
        &real_score_pred,
        &fake_score_pred,
        timestep_weight,
        normalize,
    )
    .map_err(to_py_err)
}

#[pyfunction]
#[pyo3(signature = (pred_t, target_t_minus_dt, huber_c=0.05, weight=1.0))]
fn py_scm_consistency_loss(
    pred_t: Vec<f32>,
    target_t_minus_dt: Vec<f32>,
    huber_c: f64,
    weight: f64,
) -> PyResult<(f64, Vec<f32>)> {
    scm_consistency_loss(&pred_t, &target_t_minus_dt, huber_c, weight).map_err(to_py_err)
}

#[pyfunction]
#[pyo3(signature = (frame_latents, first_order_weight=0.1, flicker_weight=0.2))]
fn py_video_temporal_consistency_loss(
    frame_latents: Vec<Vec<f32>>,
    first_order_weight: f64,
    flicker_weight: f64,
) -> PyResult<f64> {
    video_temporal_consistency_loss(&frame_latents, first_order_weight, flicker_weight)
        .map_err(to_py_err)
}

#[pyfunction]
#[pyo3(signature = (new_text_lp, old_text_lp, new_cb_lps, old_cb_lps, text_weight, codebook_weights, advantage, ref_text_lp=None, ref_cb_lps=None, clip_low=0.2, clip_high=0.2, kl_beta=0.04, kl_kind="k3"))]
#[allow(clippy::too_many_arguments)]
fn py_rvq_multi_codebook_grpo_loss<'py>(
    py: Python<'py>,
    new_text_lp: Vec<f32>,
    old_text_lp: Vec<f32>,
    new_cb_lps: Vec<Vec<f32>>,
    old_cb_lps: Vec<Vec<f32>>,
    text_weight: f64,
    codebook_weights: Vec<f64>,
    advantage: f32,
    ref_text_lp: Option<Vec<f32>>,
    ref_cb_lps: Option<Vec<Vec<f32>>>,
    clip_low: f64,
    clip_high: f64,
    kl_beta: f64,
    kl_kind: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let kl = parse_kl_kind(kl_kind)?;
    let out = rvq_multi_codebook_grpo_loss(
        &new_text_lp,
        &old_text_lp,
        ref_text_lp.as_deref(),
        &new_cb_lps,
        &old_cb_lps,
        ref_cb_lps.as_deref(),
        text_weight,
        &codebook_weights,
        advantage,
        clip_low,
        clip_high,
        kl_beta,
        kl,
    )
    .map_err(to_py_err)?;
    let d = PyDict::new(py);
    d.set_item("total_loss", out.total_loss)?;
    d.set_item("policy_loss", out.policy_loss)?;
    d.set_item("kl_loss", out.kl_loss)?;
    d.set_item("clip_fraction", out.clip_fraction)?;
    d.set_item("log_prob_grads", out.log_prob_grads)?;
    Ok(d)
}

#[pyfunction]
#[pyo3(signature = (rewards, values, continues, gamma=0.99, gae_lambda=0.95))]
fn py_dreamer_lambda_returns(
    rewards: Vec<f32>,
    values: Vec<f32>,
    continues: Vec<f32>,
    gamma: f64,
    gae_lambda: f64,
) -> PyResult<Vec<f32>> {
    dreamer_lambda_returns(&rewards, &values, &continues, gamma, gae_lambda).map_err(to_py_err)
}

#[pyfunction]
#[pyo3(signature = (new_log_probs, old_log_probs, advantages, ref_log_probs=None, clip_low=0.2, clip_high=0.2, kl_beta=0.04, kl_kind="k3"))]
#[allow(clippy::too_many_arguments)]
fn py_grpo_loss<'py>(
    py: Python<'py>,
    new_log_probs: Vec<f32>,
    old_log_probs: Vec<f32>,
    advantages: Vec<f32>,
    ref_log_probs: Option<Vec<f32>>,
    clip_low: f64,
    clip_high: f64,
    kl_beta: f64,
    kl_kind: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let kl = parse_kl_kind(kl_kind)?;
    let out = grpo_loss(
        &new_log_probs,
        &old_log_probs,
        ref_log_probs.as_deref(),
        &advantages,
        clip_low,
        clip_high,
        kl_beta,
        kl,
    )
    .map_err(to_py_err)?;
    let d = PyDict::new(py);
    d.set_item("total_loss", out.total_loss)?;
    d.set_item("policy_loss", out.policy_loss)?;
    d.set_item("kl_loss", out.kl_loss)?;
    d.set_item("clip_fraction", out.clip_fraction)?;
    d.set_item("approx_kl", out.approx_kl)?;
    d.set_item("log_prob_grads", out.log_prob_grads)?;
    Ok(d)
}

#[pyfunction]
fn py_sft_masked_ce_loss(token_log_probs: Vec<f32>, loss_mask: Vec<bool>) -> PyResult<(f64, Vec<f32>)> {
    sft_masked_ce_loss(&token_log_probs, &loss_mask).map_err(to_py_err)
}

#[pyfunction]
#[pyo3(signature = (policy_logp, ref_logp, desirable, beta=0.1, desirable_weight=1.0, undesirable_weight=1.0))]
fn py_kto_loss(
    policy_logp: Vec<f32>,
    ref_logp: Vec<f32>,
    desirable: Vec<bool>,
    beta: f64,
    desirable_weight: f64,
    undesirable_weight: f64,
) -> PyResult<(f64, Vec<f32>)> {
    kto_loss(
        &policy_logp,
        &ref_logp,
        &desirable,
        beta,
        desirable_weight,
        undesirable_weight,
    )
    .map_err(to_py_err)
}

#[pyfunction]
#[pyo3(signature = (chosen_avg_logp, rejected_avg_logp, lam=0.1))]
fn py_orpo_loss<'py>(
    py: Python<'py>,
    chosen_avg_logp: Vec<f32>,
    rejected_avg_logp: Vec<f32>,
    lam: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let out = orpo_loss(&chosen_avg_logp, &rejected_avg_logp, lam).map_err(to_py_err)?;
    let d = PyDict::new(py);
    d.set_item("loss", out.loss)?;
    d.set_item("margin_mean", out.margin_mean)?;
    d.set_item("accuracy", out.accuracy)?;
    d.set_item("chosen_grads", out.chosen_grads)?;
    d.set_item("rejected_grads", out.rejected_grads)?;
    Ok(d)
}

#[pyfunction]
#[pyo3(signature = (chosen_scores, rejected_scores, margin=0.0))]
fn py_bradley_terry_reward_loss<'py>(
    py: Python<'py>,
    chosen_scores: Vec<f32>,
    rejected_scores: Vec<f32>,
    margin: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let out = bradley_terry_reward_loss(&chosen_scores, &rejected_scores, margin).map_err(to_py_err)?;
    let d = PyDict::new(py);
    d.set_item("loss", out.loss)?;
    d.set_item("margin_mean", out.margin_mean)?;
    d.set_item("accuracy", out.accuracy)?;
    d.set_item("chosen_grads", out.chosen_grads)?;
    d.set_item("rejected_grads", out.rejected_grads)?;
    Ok(d)
}

#[pyfunction]
#[pyo3(signature = (student_log_probs, teacher_log_probs, rl_advantage, rl_weight=1.0, opd_weight=1.0))]
fn py_opd_hybrid_advantage(
    student_log_probs: Vec<f32>,
    teacher_log_probs: Vec<f32>,
    rl_advantage: f32,
    rl_weight: f64,
    opd_weight: f64,
) -> PyResult<Vec<f32>> {
    opd_hybrid_advantage(
        &student_log_probs,
        &teacher_log_probs,
        rl_advantage,
        rl_weight,
        opd_weight,
    )
    .map_err(to_py_err)
}

#[pyfunction]
#[pyo3(signature = (fake_score_pred, target, weight=1.0))]
fn py_fake_score_denoising_loss(
    fake_score_pred: Vec<f32>,
    target: Vec<f32>,
    weight: f64,
) -> PyResult<f64> {
    fake_score_denoising_loss(&fake_score_pred, &target, weight).map_err(to_py_err)
}

#[pyfunction]
#[pyo3(signature = (model_pred_w, target_w, ref_pred_w, model_pred_l, target_l, ref_pred_l, beta=1000.0))]
fn py_diffusion_dpo_loss(
    model_pred_w: Vec<f32>,
    target_w: Vec<f32>,
    ref_pred_w: Vec<f32>,
    model_pred_l: Vec<f32>,
    target_l: Vec<f32>,
    ref_pred_l: Vec<f32>,
    beta: f64,
) -> PyResult<(f64, f64, Vec<f32>, Vec<f32>)> {
    diffusion_dpo_loss(
        &model_pred_w,
        &target_w,
        &ref_pred_w,
        &model_pred_l,
        &target_l,
        &ref_pred_l,
        beta,
    )
    .map_err(to_py_err)
}

#[pyfunction]
#[pyo3(signature = (reward_score, reward_scale, model_pred, anchor_pred=None, anchor_weight=0.0))]
fn py_refl_direct_reward_loss(
    reward_score: f32,
    reward_scale: f64,
    model_pred: Vec<f32>,
    anchor_pred: Option<Vec<f32>>,
    anchor_weight: f64,
) -> PyResult<(f64, Vec<f32>)> {
    refl_direct_reward_loss(
        reward_score,
        reward_scale,
        &model_pred,
        anchor_pred.as_deref(),
        anchor_weight,
    )
    .map_err(to_py_err)
}

#[pyfunction]
#[pyo3(signature = (q_pred, q_target, is_weights=None))]
fn py_sac_critic_loss(
    q_pred: Vec<f32>,
    q_target: Vec<f32>,
    is_weights: Option<Vec<f32>>,
) -> PyResult<(f64, Vec<f32>)> {
    sac_critic_loss(&q_pred, &q_target, is_weights.as_deref()).map_err(to_py_err)
}

#[pyfunction]
fn py_sac_actor_loss(log_probs: Vec<f32>, min_q_values: Vec<f32>, alpha: f64) -> PyResult<f64> {
    sac_actor_loss(&log_probs, &min_q_values, alpha).map_err(to_py_err)
}

#[pyfunction]
fn py_td3_actor_loss(q1_values: Vec<f32>) -> PyResult<f64> {
    td3_actor_loss(&q1_values).map_err(to_py_err)
}

#[pyfunction]
#[pyo3(signature = (q_taken, targets, delta=1.0, is_weights=None))]
fn py_double_dqn_huber_loss(
    q_taken: Vec<f32>,
    targets: Vec<f32>,
    delta: f64,
    is_weights: Option<Vec<f32>>,
) -> PyResult<(f64, Vec<f32>)> {
    double_dqn_huber_loss(&q_taken, &targets, delta, is_weights.as_deref()).map_err(to_py_err)
}

#[pyfunction]
#[pyo3(signature = (q_all_actions, q_dataset, cql_alpha=1.0))]
fn py_cql_conservative_penalty(
    q_all_actions: Vec<Vec<f32>>,
    q_dataset: Vec<f32>,
    cql_alpha: f64,
) -> PyResult<f64> {
    cql_conservative_penalty(&q_all_actions, &q_dataset, cql_alpha).map_err(to_py_err)
}

#[pyfunction]
#[pyo3(signature = (q_values, v_values, tau=0.7))]
fn py_iql_expectile_loss(q_values: Vec<f32>, v_values: Vec<f32>, tau: f64) -> PyResult<f64> {
    iql_expectile_loss(&q_values, &v_values, tau).map_err(to_py_err)
}

fn replay_batch_to_dict<'py>(
    py: Python<'py>,
    batch: synop_framework::rl::ReplayBatch,
) -> PyResult<Bound<'py, PyDict>> {
    let obs: Vec<Vec<f32>> = batch.transitions.iter().map(|t| t.obs.clone()).collect();
    let next_obs: Vec<Vec<f32>> = batch.transitions.iter().map(|t| t.next_obs.clone()).collect();
    let rewards: Vec<f32> = batch.transitions.iter().map(|t| t.reward).collect();
    let dones: Vec<bool> = batch.transitions.iter().map(|t| t.done()).collect();
    let actions: Vec<Vec<f32>> = batch
        .transitions
        .iter()
        .map(|t| match &t.action {
            Action::Discrete(a) => vec![*a as f32],
            Action::Continuous(v) => v.clone(),
            Action::Tokens(ids) => ids.iter().map(|&x| x as f32).collect(),
        })
        .collect();
    let d = PyDict::new(py);
    d.set_item("indices", batch.indices)?;
    d.set_item("weights", batch.weights)?;
    d.set_item("obs", obs)?;
    d.set_item("actions", actions)?;
    d.set_item("rewards", rewards)?;
    d.set_item("next_obs", next_obs)?;
    d.set_item("dones", dones)?;
    Ok(d)
}

fn parse_replay_action(action: &Bound<'_, PyAny>) -> PyResult<Action> {
    if !action.is_instance_of::<pyo3::types::PyBool>() {
        if let Ok(idx) = action.extract::<usize>() {
            return Ok(Action::Discrete(idx));
        }
    }
    let vals: Vec<f32> = action.extract()?;
    Ok(Action::Continuous(vals))
}

#[pyclass(name = "UniformReplayBuffer")]
pub struct PyUniformReplayBuffer {
    pub(crate) inner: Arc<Mutex<UniformReplayBuffer>>,
}

#[pymethods]
impl PyUniformReplayBuffer {
    #[new]
    #[pyo3(signature = (capacity, seed=42))]
    fn new(capacity: usize, seed: u64) -> PyResult<Self> {
        let inner = UniformReplayBuffer::new(capacity, seed).map_err(to_py_err)?;
        Ok(Self {
            inner: Arc::new(Mutex::new(inner)),
        })
    }

    #[getter]
    fn capacity(&self) -> PyResult<usize> {
        let guard = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("UniformReplayBuffer lock poisoned"))?;
        Ok(guard.capacity())
    }

    fn __len__(&self) -> PyResult<usize> {
        let guard = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("UniformReplayBuffer lock poisoned"))?;
        Ok(guard.len())
    }

    #[pyo3(signature = (obs, action, reward, next_obs, terminated=false, truncated=false, log_prob=0.0, value=0.0))]
    #[allow(clippy::too_many_arguments)]
    fn push(
        &mut self,
        obs: Vec<f32>,
        action: &Bound<'_, PyAny>,
        reward: f32,
        next_obs: Vec<f32>,
        terminated: bool,
        truncated: bool,
        log_prob: f32,
        value: f32,
    ) -> PyResult<()> {
        let act = parse_replay_action(action)?;
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("UniformReplayBuffer lock poisoned"))?;
        guard.push(EnvTransition {
            obs,
            action: act,
            reward,
            next_obs,
            terminated,
            truncated,
            log_prob,
            value,
        });
        Ok(())
    }

    fn sample<'py>(&mut self, py: Python<'py>, batch_size: usize) -> PyResult<Bound<'py, PyDict>> {
        let batch = {
            let mut guard = self
                .inner
                .lock()
                .map_err(|_| PyRuntimeError::new_err("UniformReplayBuffer lock poisoned"))?;
            guard.sample(batch_size).map_err(to_py_err)?
        };
        replay_batch_to_dict(py, batch)
    }
}

#[pyclass(name = "PrioritizedReplayBuffer")]
pub struct PyPrioritizedReplayBuffer {
    pub(crate) inner: Arc<Mutex<PrioritizedReplayBuffer>>,
}

#[pymethods]
impl PyPrioritizedReplayBuffer {
    #[new]
    #[pyo3(signature = (capacity, alpha=0.6, beta=0.4, seed=42))]
    fn new(capacity: usize, alpha: f64, beta: f64, seed: u64) -> PyResult<Self> {
        let inner = PrioritizedReplayBuffer::new(capacity, alpha, beta, seed).map_err(to_py_err)?;
        Ok(Self {
            inner: Arc::new(Mutex::new(inner)),
        })
    }

    #[getter]
    fn capacity(&self) -> PyResult<usize> {
        let guard = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("PrioritizedReplayBuffer lock poisoned"))?;
        Ok(guard.capacity())
    }

    fn __len__(&self) -> PyResult<usize> {
        let guard = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("PrioritizedReplayBuffer lock poisoned"))?;
        Ok(guard.len())
    }

    fn set_beta(&mut self, beta: f64) -> PyResult<()> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("PrioritizedReplayBuffer lock poisoned"))?;
        guard.set_beta(beta);
        Ok(())
    }

    #[pyo3(signature = (obs, action, reward, next_obs, terminated=false, truncated=false, log_prob=0.0, value=0.0))]
    #[allow(clippy::too_many_arguments)]
    fn push(
        &mut self,
        obs: Vec<f32>,
        action: &Bound<'_, PyAny>,
        reward: f32,
        next_obs: Vec<f32>,
        terminated: bool,
        truncated: bool,
        log_prob: f32,
        value: f32,
    ) -> PyResult<()> {
        let act = parse_replay_action(action)?;
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("PrioritizedReplayBuffer lock poisoned"))?;
        guard.push(EnvTransition {
            obs,
            action: act,
            reward,
            next_obs,
            terminated,
            truncated,
            log_prob,
            value,
        });
        Ok(())
    }

    fn sample<'py>(&mut self, py: Python<'py>, batch_size: usize) -> PyResult<Bound<'py, PyDict>> {
        let batch = {
            let mut guard = self
                .inner
                .lock()
                .map_err(|_| PyRuntimeError::new_err("PrioritizedReplayBuffer lock poisoned"))?;
            guard.sample(batch_size).map_err(to_py_err)?
        };
        replay_batch_to_dict(py, batch)
    }

    fn update_priorities(&mut self, indices: Vec<usize>, td_errors: Vec<f32>) -> PyResult<()> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("PrioritizedReplayBuffer lock poisoned"))?;
        guard
            .update_priorities(&indices, &td_errors)
            .map_err(to_py_err)
    }
}

#[pyfunction]
#[pyo3(signature = (rewards, dones, gamma=0.99))]
fn py_monte_carlo_returns(rewards: Vec<f32>, dones: Vec<bool>, gamma: f64) -> PyResult<Vec<f32>> {
    monte_carlo_returns(&rewards, &dones, gamma).map_err(to_py_err)
}

#[pyfunction]
#[pyo3(signature = (rewards, dones, bootstrap_values, gamma=0.99, n_step=3))]
fn py_n_step_td_targets(
    rewards: Vec<f32>,
    dones: Vec<bool>,
    bootstrap_values: Vec<f32>,
    gamma: f64,
    n_step: usize,
) -> PyResult<Vec<f32>> {
    n_step_td_targets(&rewards, &dones, &bootstrap_values, gamma, n_step).map_err(to_py_err)
}

#[pyfunction]
#[pyo3(signature = (log_pi, log_ref, kl_kind="k3"))]
fn py_kl_divergence(log_pi: f64, log_ref: f64, kl_kind: &str) -> PyResult<f64> {
    Ok(kl_divergence(log_pi, log_ref, parse_kl_kind(kl_kind)?))
}

#[pyfunction]
#[pyo3(signature = (new_step_log_probs, old_step_log_probs, advantage, ref_step_log_probs=None, step_weights=None, clip_low=0.2, clip_high=0.2, kl_beta=0.04, kl_kind="k3"))]
#[allow(clippy::too_many_arguments)]
fn py_ddpo_flow_grpo_loss<'py>(
    py: Python<'py>,
    new_step_log_probs: Vec<f32>,
    old_step_log_probs: Vec<f32>,
    advantage: f32,
    ref_step_log_probs: Option<Vec<f32>>,
    step_weights: Option<Vec<f32>>,
    clip_low: f64,
    clip_high: f64,
    kl_beta: f64,
    kl_kind: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let kl = parse_kl_kind(kl_kind)?;
    let out = ddpo_flow_grpo_loss(
        &new_step_log_probs,
        &old_step_log_probs,
        ref_step_log_probs.as_deref(),
        step_weights.as_deref(),
        advantage,
        clip_low,
        clip_high,
        kl_beta,
        kl,
    )
    .map_err(to_py_err)?;
    let d = PyDict::new(py);
    d.set_item("total_loss", out.total_loss)?;
    d.set_item("policy_loss", out.policy_loss)?;
    d.set_item("kl_loss", out.kl_loss)?;
    d.set_item("clip_fraction", out.clip_fraction)?;
    d.set_item("log_prob_grads", out.log_prob_grads)?;
    Ok(d)
}

#[pyfunction]
fn py_sac_alpha_loss(log_alpha: f64, log_probs: Vec<f32>, target_entropy: f64) -> PyResult<(f64, f64)> {
    sac_alpha_loss(log_alpha, &log_probs, target_entropy).map_err(to_py_err)
}

#[pyfunction]
fn py_dmd2_gan_critic_loss(real_logits: Vec<f32>, fake_logits: Vec<f32>) -> PyResult<f64> {
    dmd2_gan_critic_loss(&real_logits, &fake_logits).map_err(to_py_err)
}

#[pyfunction]
fn py_dmd2_gan_generator_loss(fake_logits: Vec<f32>) -> PyResult<f64> {
    dmd2_gan_generator_loss(&fake_logits).map_err(to_py_err)
}

#[pyfunction]
#[pyo3(signature = (x_fake, x_anchor, weight=1.0))]
fn py_dmd_regression_anchor_loss(
    x_fake: Vec<f32>,
    x_anchor: Vec<f32>,
    weight: f64,
) -> PyResult<(f64, Vec<f32>)> {
    dmd_regression_anchor_loss(&x_fake, &x_anchor, weight).map_err(to_py_err)
}

#[pyfunction]
#[pyo3(signature = (spans, min_frames_per_tok=1.0, max_frames_per_tok=10.0))]
fn py_audio_text_alignment_loss(
    spans: Vec<(usize, usize, usize, usize)>,
    min_frames_per_tok: f64,
    max_frames_per_tok: f64,
) -> f64 {
    let rust_spans: Vec<AlignmentSpan> = spans
        .into_iter()
        .map(|(text_start, text_end, audio_frame_start, audio_frame_end)| AlignmentSpan {
            text_start,
            text_end,
            audio_frame_start,
            audio_frame_end,
        })
        .collect();
    audio_text_alignment_loss(&rust_spans, min_frames_per_tok, max_frames_per_tok)
}

#[pyfunction]
#[pyo3(signature = (post_log_probs, prior_log_probs, free_bits=1.0))]
fn py_world_dynamics_kl_loss(
    post_log_probs: Vec<f32>,
    prior_log_probs: Vec<f32>,
    free_bits: f64,
) -> PyResult<f64> {
    world_dynamics_kl_loss(&post_log_probs, &prior_log_probs, free_bits).map_err(to_py_err)
}

fn parse_proper_scoring_rule(rule: &str) -> PyResult<ProperScoringRule> {
    match rule.trim().to_ascii_lowercase().as_str() {
        "log" | "log_score" | "nll" | "ce" => Ok(ProperScoringRule::LogScore),
        "brier" | "brier_score" => Ok(ProperScoringRule::BrierScore),
        "spherical" | "spherical_score" => Ok(ProperScoringRule::SphericalScore),
        "hybrid" | "calibrated_hybrid" => Ok(ProperScoringRule::CalibratedHybrid {
            log_weight: 0.5,
            brier_weight: 0.5,
            spherical_weight: 0.0,
            margin_weight: 0.25,
            margin: 1.0,
        }),
        other => Err(PyValueError::new_err(format!(
            "unknown proper scoring rule '{other}' (expected 'log', 'brier', 'spherical', or 'hybrid')"
        ))),
    }
}

fn parse_loss_mask(mask: Option<&Bound<'_, PyAny>>) -> PyResult<Option<Vec<u8>>> {
    let Some(obj) = mask else {
        return Ok(None);
    };
    if obj.is_none() {
        return Ok(None);
    }
    let iter = obj.try_iter()?;
    let mut out = Vec::new();
    for item in iter {
        let elem = item?;
        if elem.is_instance_of::<pyo3::types::PyBool>() {
            let b: bool = elem.extract()?;
            out.push(u8::from(b));
        } else if let Ok(v) = elem.extract::<i64>() {
            out.push(if v != 0 { 1 } else { 0 });
        } else if let Ok(v) = elem.extract::<f64>() {
            if !v.is_finite() {
                return Err(PyValueError::new_err(
                    "loss mask elements must be finite numbers or booleans",
                ));
            }
            out.push(if v != 0.0 { 1 } else { 0 });
        } else {
            return Err(PyValueError::new_err(
                "loss mask elements must be bool, int, or float",
            ));
        }
    }
    Ok(Some(out))
}

fn policy_loss_to_dict<'py>(
    py: Python<'py>,
    out: PolicyLossOutput,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("total_loss", out.total_loss)?;
    d.set_item("policy_loss", out.policy_loss)?;
    d.set_item("kl_loss", out.kl_loss)?;
    d.set_item("entropy_bonus", out.entropy_bonus)?;
    d.set_item("clip_fraction", out.clip_fraction)?;
    d.set_item("approx_kl", out.approx_kl)?;
    d.set_item("log_prob_grads", out.log_prob_grads)?;
    Ok(d)
}

#[pyfunction]
#[pyo3(signature = (candidate_logits, target_class, rule="hybrid", kl_coef=0.0, temperature=1.0, ref_logits=None))]
fn py_calibrated_decision_loss<'py>(
    py: Python<'py>,
    candidate_logits: Vec<f64>,
    target_class: usize,
    rule: &str,
    kl_coef: f64,
    temperature: f64,
    ref_logits: Option<Vec<f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let scoring_rule = parse_proper_scoring_rule(rule)?;
    let objective = CalibratedDecisionObjective::new(scoring_rule)
        .with_temperature(temperature)
        .with_kl_coef(kl_coef);
    let out = calibrated_decision_loss(
        &candidate_logits,
        ref_logits.as_deref(),
        DecisionTarget::Hard(target_class),
        &objective,
    )
    .map_err(to_py_err)?;
    let d = PyDict::new(py);
    d.set_item("total_loss", out.total_loss)?;
    d.set_item("scoring_loss", out.scoring_loss)?;
    d.set_item("nll", out.nll)?;
    d.set_item("brier", out.brier)?;
    d.set_item("spherical", out.spherical)?;
    d.set_item("margin_loss", out.margin_loss)?;
    d.set_item("kl_anchor", out.kl_anchor)?;
    d.set_item("probs", out.probs)?;
    d.set_item("d_logits", out.d_logits)?;
    d.set_item("predicted_class", out.predicted_class)?;
    d.set_item("confidence", out.confidence)?;
    d.set_item("is_correct", out.is_correct)?;
    Ok(d)
}

#[pyfunction]
#[pyo3(signature = (probs, target_class, rule="brier"))]
fn py_rlcd_reward(probs: Vec<f64>, target_class: usize, rule: &str) -> PyResult<f64> {
    let scoring_rule = parse_proper_scoring_rule(rule)?;
    Ok(rlcd_reward_from_outcome(&probs, target_class, scoring_rule))
}

#[pyfunction]
#[pyo3(signature = (new_logp, old_logp, advantages, mask, clip_eps=0.2, entropy_coef=0.0, ref_logp=None, kl_coef=0.0, kl_kind="k3"))]
#[allow(clippy::too_many_arguments)]
fn py_ppo_clip_loss_masked<'py>(
    py: Python<'py>,
    new_logp: Vec<f32>,
    old_logp: Vec<f32>,
    advantages: Vec<f32>,
    mask: Option<&Bound<'_, PyAny>>,
    clip_eps: f64,
    entropy_coef: f64,
    ref_logp: Option<Vec<f32>>,
    kl_coef: f64,
    kl_kind: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let mask_u8 = parse_loss_mask(mask)?;
    let kl = parse_kl_kind(kl_kind)?;
    let out = ppo_clip_loss_masked(
        &new_logp,
        &old_logp,
        &advantages,
        mask_u8.as_deref(),
        clip_eps,
        clip_eps,
        entropy_coef,
        ref_logp.as_deref(),
        kl_coef,
        kl,
    )
    .map_err(to_py_err)?;
    policy_loss_to_dict(py, out)
}

#[pyfunction]
#[pyo3(signature = (new_logp, old_logp, advantages, mask, clip_eps_low=0.2, clip_eps_high=0.2, ref_logp=None, kl_coef=0.0, kl_kind="k3"))]
#[allow(clippy::too_many_arguments)]
fn py_cispo_loss_masked<'py>(
    py: Python<'py>,
    new_logp: Vec<f32>,
    old_logp: Vec<f32>,
    advantages: Vec<f32>,
    mask: Option<&Bound<'_, PyAny>>,
    clip_eps_low: f64,
    clip_eps_high: f64,
    ref_logp: Option<Vec<f32>>,
    kl_coef: f64,
    kl_kind: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let mask_u8 = parse_loss_mask(mask)?;
    let kl = parse_kl_kind(kl_kind)?;
    let out = cispo_loss_masked(
        &new_logp,
        &old_logp,
        &advantages,
        mask_u8.as_deref(),
        clip_eps_low,
        clip_eps_high,
        ref_logp.as_deref(),
        kl_coef,
        kl,
    )
    .map_err(to_py_err)?;
    policy_loss_to_dict(py, out)
}

#[pyfunction]
#[pyo3(signature = (new_logp, old_logp, advantages, mask, seq_lens=None, clip_eps=0.2, ref_logp=None, kl_coef=0.0, kl_kind="k3"))]
#[allow(clippy::too_many_arguments)]
fn py_gspo_loss_masked<'py>(
    py: Python<'py>,
    new_logp: Vec<f32>,
    old_logp: Vec<f32>,
    advantages: Vec<f32>,
    mask: Option<&Bound<'_, PyAny>>,
    seq_lens: Option<Vec<usize>>,
    clip_eps: f64,
    ref_logp: Option<Vec<f32>>,
    kl_coef: f64,
    kl_kind: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let mask_u8 = parse_loss_mask(mask)?;
    let kl = parse_kl_kind(kl_kind)?;
    let n = new_logp.len();

    let lens = match seq_lens {
        None => {
            let out = gspo_loss_masked(
                &new_logp,
                &old_logp,
                &advantages,
                mask_u8.as_deref(),
                clip_eps,
                clip_eps,
                ref_logp.as_deref(),
                kl_coef,
                kl,
            )
            .map_err(to_py_err)?;
            return policy_loss_to_dict(py, out);
        }
        Some(v) => v,
    };

    if lens.is_empty() {
        return Err(PyValueError::new_err("seq_lens must be non-empty"));
    }
    if lens.iter().any(|&l| l == 0) {
        return Err(PyValueError::new_err("seq_lens entries must be > 0"));
    }
    let total_len: usize = lens.iter().sum();
    if total_len != n {
        return Err(PyValueError::new_err(format!(
            "sum(seq_lens)={total_len} does not match new_logp length {n}"
        )));
    }
    if old_logp.len() != n || advantages.len() != n {
        return Err(PyValueError::new_err(format!(
            "old_logp ({}) and advantages ({}) must match new_logp length ({n})",
            old_logp.len(),
            advantages.len()
        )));
    }
    if let Some(ref m) = mask_u8 {
        if m.len() != n {
            return Err(PyValueError::new_err(format!(
                "mask length {} does not match new_logp length {n}",
                m.len()
            )));
        }
    }
    if let Some(ref r) = ref_logp {
        if r.len() != n {
            return Err(PyValueError::new_err(format!(
                "ref_logp length {} does not match new_logp length {n}",
                r.len()
            )));
        }
    }

    if lens.len() == 1 {
        let out = gspo_loss_masked(
            &new_logp,
            &old_logp,
            &advantages,
            mask_u8.as_deref(),
            clip_eps,
            clip_eps,
            ref_logp.as_deref(),
            kl_coef,
            kl,
        )
        .map_err(to_py_err)?;
        return policy_loss_to_dict(py, out);
    }

    let mut total_loss_sum = 0.0_f64;
    let mut policy_loss_sum = 0.0_f64;
    let mut kl_loss_sum = 0.0_f64;
    let mut entropy_bonus_sum = 0.0_f64;
    let mut clip_fraction_sum = 0.0_f64;
    let mut approx_kl_sum = 0.0_f64;
    let mut active_seqs = 0usize;
    let mut combined_grads = vec![0.0_f32; n];

    let mut offset = 0usize;
    for len in lens {
        let end = offset + len;
        let sub_mask = mask_u8.as_deref().map(|m| &m[offset..end]);
        let sub_ref = ref_logp.as_deref().map(|r| &r[offset..end]);
        let seq_active = match sub_mask {
            Some(m) => m.iter().filter(|&&v| v != 0).count(),
            None => len,
        };
        let out = gspo_loss_masked(
            &new_logp[offset..end],
            &old_logp[offset..end],
            &advantages[offset..end],
            sub_mask,
            clip_eps,
            clip_eps,
            sub_ref,
            kl_coef,
            kl,
        )
        .map_err(to_py_err)?;
        if seq_active > 0 {
            active_seqs += 1;
            total_loss_sum += out.total_loss;
            policy_loss_sum += out.policy_loss;
            kl_loss_sum += out.kl_loss;
            entropy_bonus_sum += out.entropy_bonus;
            clip_fraction_sum += out.clip_fraction;
            approx_kl_sum += out.approx_kl;
            combined_grads[offset..end].copy_from_slice(&out.log_prob_grads);
        }
        offset = end;
    }

    let merged = if active_seqs == 0 {
        PolicyLossOutput {
            total_loss: 0.0,
            policy_loss: 0.0,
            kl_loss: 0.0,
            entropy_bonus: 0.0,
            clip_fraction: 0.0,
            approx_kl: 0.0,
            log_prob_grads: combined_grads,
        }
    } else {
        let inv_s = 1.0 / (active_seqs as f64);
        let inv_s_f32 = inv_s as f32;
        for g in &mut combined_grads {
            *g *= inv_s_f32;
        }
        PolicyLossOutput {
            total_loss: total_loss_sum * inv_s,
            policy_loss: policy_loss_sum * inv_s,
            kl_loss: kl_loss_sum * inv_s,
            entropy_bonus: entropy_bonus_sum * inv_s,
            clip_fraction: clip_fraction_sum * inv_s,
            approx_kl: approx_kl_sum * inv_s,
            log_prob_grads: combined_grads,
        }
    };
    policy_loss_to_dict(py, merged)
}

/// Registers pure RL bindings (`synop._core.rl`).
pub fn register_rl_module(py: Python<'_>, parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let m = PyModule::new(py, "rl")?;
    m.add_class::<PyUniformReplayBuffer>()?;
    m.add_class::<PyPrioritizedReplayBuffer>()?;

    m.add_function(wrap_pyfunction!(grpo_advantages, &m)?)?;
    m.add_function(wrap_pyfunction!(rloo_advantages, &m)?)?;
    m.add_function(wrap_pyfunction!(gae_advantages, &m)?)?;
    m.add_function(wrap_pyfunction!(py_monte_carlo_returns, &m)?)?;
    m.add_function(wrap_pyfunction!(py_n_step_td_targets, &m)?)?;
    m.add_function(wrap_pyfunction!(py_kl_divergence, &m)?)?;
    m.add_function(wrap_pyfunction!(py_ppo_clip_loss, &m)?)?;
    m.add_function(wrap_pyfunction!(py_grpo_loss, &m)?)?;
    m.add_function(wrap_pyfunction!(py_ddpo_flow_grpo_loss, &m)?)?;
    m.add_function(wrap_pyfunction!(py_rvq_multi_codebook_grpo_loss, &m)?)?;
    m.add_function(wrap_pyfunction!(py_sac_critic_loss, &m)?)?;
    m.add_function(wrap_pyfunction!(py_sac_actor_loss, &m)?)?;
    m.add_function(wrap_pyfunction!(py_sac_alpha_loss, &m)?)?;
    m.add_function(wrap_pyfunction!(py_td3_actor_loss, &m)?)?;
    m.add_function(wrap_pyfunction!(py_double_dqn_huber_loss, &m)?)?;
    m.add_function(wrap_pyfunction!(py_cql_conservative_penalty, &m)?)?;
    m.add_function(wrap_pyfunction!(py_iql_expectile_loss, &m)?)?;
    m.add_function(wrap_pyfunction!(py_dreamer_lambda_returns, &m)?)?;
    m.add_function(wrap_pyfunction!(py_world_dynamics_kl_loss, &m)?)?;
    m.add_function(wrap_pyfunction!(py_calibrated_decision_loss, &m)?)?;
    m.add_function(wrap_pyfunction!(py_rlcd_reward, &m)?)?;
    m.add_function(wrap_pyfunction!(py_ppo_clip_loss_masked, &m)?)?;
    m.add_function(wrap_pyfunction!(py_cispo_loss_masked, &m)?)?;
    m.add_function(wrap_pyfunction!(py_gspo_loss_masked, &m)?)?;

    for (alias, py_fn) in [
        ("monte_carlo_returns", "py_monte_carlo_returns"),
        ("n_step_td_targets", "py_n_step_td_targets"),
        ("kl_divergence", "py_kl_divergence"),
        ("ppo_clip_loss", "py_ppo_clip_loss"),
        ("grpo_loss", "py_grpo_loss"),
        ("ddpo_flow_grpo_loss", "py_ddpo_flow_grpo_loss"),
        ("rvq_multi_codebook_grpo_loss", "py_rvq_multi_codebook_grpo_loss"),
        ("sac_critic_loss", "py_sac_critic_loss"),
        ("sac_actor_loss", "py_sac_actor_loss"),
        ("sac_alpha_loss", "py_sac_alpha_loss"),
        ("td3_actor_loss", "py_td3_actor_loss"),
        ("double_dqn_huber_loss", "py_double_dqn_huber_loss"),
        ("cql_conservative_penalty", "py_cql_conservative_penalty"),
        ("iql_expectile_loss", "py_iql_expectile_loss"),
        ("dreamer_lambda_returns", "py_dreamer_lambda_returns"),
        ("world_dynamics_kl_loss", "py_world_dynamics_kl_loss"),
        ("calibrated_decision_loss", "py_calibrated_decision_loss"),
        ("rlcd_reward", "py_rlcd_reward"),
        ("ppo_clip_loss_masked", "py_ppo_clip_loss_masked"),
        ("cispo_loss_masked", "py_cispo_loss_masked"),
        ("gspo_loss_masked", "py_gspo_loss_masked"),
    ] {
        m.add(alias, m.getattr(py_fn)?)?;
    }
    super::rl_trainers::register_pure_rl_trainers(&m)?;
    parent.add_submodule(&m)?;
    Ok(())
}

/// Registers supervised fine-tuning bindings (`synop._core.supervised`).
pub fn register_supervised_module(py: Python<'_>, parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let m = PyModule::new(py, "supervised")?;
    m.add_function(wrap_pyfunction!(py_sft_masked_ce_loss, &m)?)?;
    m.add("sft_masked_ce_loss", m.getattr("py_sft_masked_ce_loss")?)?;
    super::rl_trainers::register_supervised_trainers(&m)?;
    parent.add_submodule(&m)?;
    Ok(())
}

/// Registers offline preference alignment & reward-modeling bindings (`synop._core.alignment`).
pub fn register_alignment_module(py: Python<'_>, parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let m = PyModule::new(py, "alignment")?;
    m.add_function(wrap_pyfunction!(py_dpo_loss, &m)?)?;
    m.add_function(wrap_pyfunction!(py_kto_loss, &m)?)?;
    m.add_function(wrap_pyfunction!(py_orpo_loss, &m)?)?;
    m.add_function(wrap_pyfunction!(py_bradley_terry_reward_loss, &m)?)?;
    m.add_function(wrap_pyfunction!(py_diffusion_dpo_loss, &m)?)?;
    for (alias, py_fn) in [
        ("dpo_loss", "py_dpo_loss"),
        ("kto_loss", "py_kto_loss"),
        ("orpo_loss", "py_orpo_loss"),
        ("bradley_terry_reward_loss", "py_bradley_terry_reward_loss"),
        ("diffusion_dpo_loss", "py_diffusion_dpo_loss"),
    ] {
        m.add(alias, m.getattr(py_fn)?)?;
    }
    super::rl_trainers::register_alignment_trainers(&m)?;
    parent.add_submodule(&m)?;
    Ok(())
}

fn parse_depth_distillation_mode(mode: &str) -> PyResult<DepthDistillationMode> {
    match mode.trim().to_ascii_lowercase().as_str() {
        "ladder" => Ok(DepthDistillationMode::Ladder),
        "top_teacher" | "top-teacher" | "topteacher" => Ok(DepthDistillationMode::TopTeacher),
        other => Err(PyValueError::new_err(format!(
            "unknown depth distillation mode '{other}' (expected 'ladder' or 'top_teacher')"
        ))),
    }
}

fn parse_depth_divergence(
    divergence: &str,
    jsd_beta: f64,
    skew_alpha: f64,
) -> PyResult<OpdDivergenceKind> {
    match divergence.trim().to_ascii_lowercase().as_str() {
        "forward_kl" | "forward-kl" | "fkl" => Ok(OpdDivergenceKind::ForwardKl),
        "reverse_kl" | "reverse-kl" | "rkl" => Ok(OpdDivergenceKind::ReverseKl),
        "jsd" | "generalized_jsd" | "generalized-jsd" => {
            Ok(OpdDivergenceKind::GeneralizedJsd { beta: jsd_beta })
        }
        "skew_kl" | "skew-kl" => Ok(OpdDivergenceKind::SkewKl { alpha: skew_alpha }),
        other => Err(PyValueError::new_err(format!(
            "unknown depth distillation divergence '{other}' (expected 'forward_kl', 'reverse_kl', 'jsd', or 'skew_kl')"
        ))),
    }
}

#[pyfunction]
#[pyo3(signature = (max_loops, mode="ladder"))]
fn py_depth_ladder_schedule(max_loops: usize, mode: &str) -> PyResult<Vec<(usize, usize)>> {
    let parsed_mode = parse_depth_distillation_mode(mode)?;
    depth_ladder_schedule(max_loops, parsed_mode).map_err(to_py_err)
}

#[pyfunction]
#[pyo3(signature = (
    student_logits,
    teacher_logits,
    student_depth=1,
    teacher_depth=2,
    max_loops=4,
    temperature=1.0,
    mode="ladder",
    divergence="forward_kl",
    kl_weight=1.0,
    ce_weight=0.0,
    anchor_kl_weight=0.05,
    anchor_logits=None,
    target_token=None,
    jsd_beta=0.5,
    skew_alpha=0.1,
))]
#[allow(clippy::too_many_arguments)]
fn py_depth_distillation_step<'py>(
    py: Python<'py>,
    student_logits: Vec<f64>,
    teacher_logits: Vec<f64>,
    student_depth: usize,
    teacher_depth: usize,
    max_loops: usize,
    temperature: f64,
    mode: &str,
    divergence: &str,
    kl_weight: f64,
    ce_weight: f64,
    anchor_kl_weight: f64,
    anchor_logits: Option<Vec<f64>>,
    target_token: Option<usize>,
    jsd_beta: f64,
    skew_alpha: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let parsed_mode = parse_depth_distillation_mode(mode)?;
    let parsed_div = parse_depth_divergence(divergence, jsd_beta, skew_alpha)?;
    let cfg = DepthDistillationConfig {
        max_loops,
        temperature,
        mode: parsed_mode,
        divergence: parsed_div,
        kl_weight,
        ce_weight,
        anchor_kl_weight,
    };
    let out = depth_distillation_step(
        &student_logits,
        &teacher_logits,
        anchor_logits.as_deref(),
        target_token,
        student_depth,
        teacher_depth,
        &cfg,
    )
    .map_err(to_py_err)?;
    let d = PyDict::new(py);
    d.set_item("student_depth", out.student_depth)?;
    d.set_item("teacher_depth", out.teacher_depth)?;
    d.set_item("kl_loss", out.kl_loss)?;
    d.set_item("ce_loss", out.ce_loss)?;
    d.set_item("anchor_kl_loss", out.anchor_kl_loss)?;
    d.set_item("total_loss", out.total_loss)?;
    d.set_item("teacher_student_top1_match", out.teacher_student_top1_match)?;
    d.set_item("self_spec_accept_prob", out.self_spec_accept_prob)?;
    d.set_item("d_student_logits", out.d_student_logits)?;
    Ok(d)
}

/// Registers knowledge/diffusion/video/audio distillation bindings (`synop._core.distill`).
pub fn register_distill_module(py: Python<'_>, parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let m = PyModule::new(py, "distill")?;
    m.add_function(wrap_pyfunction!(py_opd_divergence_loss, &m)?)?;
    m.add_function(wrap_pyfunction!(py_opd_hybrid_advantage, &m)?)?;
    m.add_function(wrap_pyfunction!(py_dmd_score_matching_grad, &m)?)?;
    m.add_function(wrap_pyfunction!(py_fake_score_denoising_loss, &m)?)?;
    m.add_function(wrap_pyfunction!(py_dmd2_gan_critic_loss, &m)?)?;
    m.add_function(wrap_pyfunction!(py_dmd2_gan_generator_loss, &m)?)?;
    m.add_function(wrap_pyfunction!(py_dmd_regression_anchor_loss, &m)?)?;
    m.add_function(wrap_pyfunction!(py_scm_consistency_loss, &m)?)?;
    m.add_function(wrap_pyfunction!(py_refl_direct_reward_loss, &m)?)?;
    m.add_function(wrap_pyfunction!(py_video_temporal_consistency_loss, &m)?)?;
    m.add_function(wrap_pyfunction!(py_audio_text_alignment_loss, &m)?)?;
    m.add_function(wrap_pyfunction!(py_depth_ladder_schedule, &m)?)?;
    m.add_function(wrap_pyfunction!(py_depth_distillation_step, &m)?)?;
    for (alias, py_fn) in [
        ("opd_divergence_loss", "py_opd_divergence_loss"),
        ("opd_hybrid_advantage", "py_opd_hybrid_advantage"),
        ("dmd_score_matching_grad", "py_dmd_score_matching_grad"),
        ("fake_score_denoising_loss", "py_fake_score_denoising_loss"),
        ("dmd2_gan_critic_loss", "py_dmd2_gan_critic_loss"),
        ("dmd2_gan_generator_loss", "py_dmd2_gan_generator_loss"),
        ("dmd_regression_anchor_loss", "py_dmd_regression_anchor_loss"),
        ("scm_consistency_loss", "py_scm_consistency_loss"),
        ("refl_direct_reward_loss", "py_refl_direct_reward_loss"),
        ("video_temporal_consistency_loss", "py_video_temporal_consistency_loss"),
        ("audio_text_alignment_loss", "py_audio_text_alignment_loss"),
        ("depth_ladder_schedule", "py_depth_ladder_schedule"),
        ("depth_distillation_step", "py_depth_distillation_step"),
    ] {
        m.add(alias, m.getattr(py_fn)?)?;
    }
    super::rl_trainers::register_distill_trainers(&m)?;
    parent.add_submodule(&m)?;
    Ok(())
}
