//! Full 20 / 20 live callback-bridged RL trainer bindings (`synop_framework::rl`) for Node-API v9.
//!
//! Every `Native*Trainer` instantiates and steps the real Rust trainer struct from
//! `synop_framework::rl` using synchronous JavaScript/TypeScript callbacks executed on the
//! N-API main thread via a thread-ID-verified RAII `EnvScope` + `JsCallback` reference store:
//!
//! 1. **LLM / Text RL & Distillation (6)**:
//!    `NativeGrpoTrainer`, `NativePpoTrainer`, `NativeDpoTrainer`, `NativeSftTrainer`,
//!    `NativeOpdTrainer`, `NativeRewardTrainer`
//! 2. **Control & World-Model RL (4)**:
//!    `NativeEnvPpoTrainer`, `NativeSacTrainer`, `NativeDqnTrainer`, `NativeDreamerTrainer`
//! 3. **Diffusion / Flow RL (3)**:
//!    `NativeFlowGrpoTrainer`, `NativeDiffusionDpoTrainer`, `NativeReflTrainer`
//! 4. **Video-Native RL & Self-Forcing Distillation (2)**:
//!    `NativeVideoGrpoTrainer`, `NativeSelfForcingVideoTrainer`
//! 5. **Audio Language Model RL & OPD (3)**:
//!    `NativeAudioLmGrpoTrainer`, `NativeAudioLmDpoTrainer`, `NativeAudioLmOpdTrainer`
//! 6. **Distribution Matching & Consistency Distillation (2)**:
//!    `NativeDmdTrainer`, `NativeScmTrainer`

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, HashMap};
use std::ptr;
use std::sync::{Arc, Mutex};
use std::thread::ThreadId;

use napi::bindgen_prelude::*;
use napi::{Env, JsFunction, JsObject, JsUnknown, NapiRaw, ValueType};
use napi_derive::napi;

use synop_framework::rl::{
    Action, ActionSpace, ActorCriticAction, ActorCriticEval, AlignmentSpan, AudioLmDpoConfig,
    AudioLmDpoTrainer, AudioLmGrpoConfig, AudioLmGrpoTrainer, AudioLmOpdConfig, AudioLmOpdMode,
    AudioLmOpdTrainer, AudioLmRollout, CachedRefPolicy, ControlActorCritic, DenoisingTrajectory,
    DifferentiableReward, DiffusionDpoConfig, DiffusionDpoTrainer, DmdBatchItem, DmdConfig,
    DmdTrainer, DpoConfig, DpoLossKind, DpoTrainer, DqnAgentBackend, DqnConfig, DqnTrainer,
    DreamerConfig, DreamerTrainer, Env as RlEnv, EnvPpoConfig, EnvPpoTrainer, EnvStep,
    EnvTransition, FlowGrpoConfig, FlowGrpoTrainer, GeneratorBackend, GrpoAdvantageKind,
    GrpoConfig, GrpoTrainer, KlEstimator, KtoSample, NoOpWeightSync, ObservationSpace, OpdConfig,
    OpdDivergenceKind, OpdTrainer, PolicyBackend, PpoConfig, PpoTrainer, PreferenceAlgorithm,
    PreferencePair, PrioritizedReplayBuffer, ReferencePolicy, ReflConfig, ReflTrainer, ReplayBatch,
    ReplayBuffer, RewardConfig, RewardFn, RewardOutcome, RewardTrainer, RolloutBackend,
    RolloutPrompt, RolloutSample, SacActorSample, SacAgentBackend, SacConfig, SacTrainer,
    ScmBatchItem, ScmConfig, ScmTrainer, ScoreCriticBackend, SelfForcingConfig,
    SelfForcingVideoItem, SelfForcingVideoTrainer, SftConfig, SftSample, SftTrainer, SyncVecEnv,
    TeacherPolicy, TokenRollout, UniformReplayBuffer, VideoGrpoConfig, VideoGrpoTrainer,
    VideoTrajectory, WorldImaginationRollout, WorldModelBackend, WorldModelUpdateStats,
};
use synop_framework::{FrameworkError, FrameworkResult, StepSummary, TrainConfig};

use crate::rl::AlignmentSpanInput;

// ============================================================================
// 1. Thread-ID-Verified Synchronous N-API Callback Bridge
// ============================================================================

thread_local! {
    static ACTIVE_ENV: Cell<Option<napi::sys::napi_env>> = const { Cell::new(None) };
    static LAST_JS_ERROR: RefCell<Option<Error>> = const { RefCell::new(None) };
}

struct EnvScope {
    prev_env: Option<napi::sys::napi_env>,
    prev_err: Option<Error>,
}

impl EnvScope {
    fn enter(env: Env) -> Self {
        let prev_env = ACTIVE_ENV.with(|c| c.replace(Some(env.raw())));
        let prev_err = LAST_JS_ERROR.with(|c| c.borrow_mut().take());
        Self { prev_env, prev_err }
    }

    fn take_js_error(&self) -> Option<Error> {
        LAST_JS_ERROR.with(|c| c.borrow_mut().take())
    }
}

impl Drop for EnvScope {
    fn drop(&mut self) {
        ACTIVE_ENV.with(|c| c.set(self.prev_env));
        let prev = self.prev_err.take();
        LAST_JS_ERROR.with(|c| {
            *c.borrow_mut() = prev;
        });
    }
}

fn stash_napi_error(err: Error) -> FrameworkError {
    let msg = err.reason.clone();
    LAST_JS_ERROR.with(|slot| {
        let mut guard = slot.borrow_mut();
        if guard.is_none() {
            *guard = Some(err);
        }
    });
    FrameworkError::ExternalServiceError(msg)
}

fn run_trainer_op<T>(env: Env, f: impl FnOnce() -> FrameworkResult<T>) -> Result<T> {
    let scope = EnvScope::enter(env);
    let res = f();
    if let Some(js_err) = scope.take_js_error() {
        return Err(js_err);
    }
    res.map_err(|e| Error::new(Status::InvalidArg, e.to_string()))
}

struct JsCallback {
    raw_ref: Mutex<Option<napi::sys::napi_ref>>,
    owner_thread: ThreadId,
    raw_env: napi::sys::napi_env,
}

// SAFETY: Every dereference and deletion verifies `std::thread::current().id() == self.owner_thread`
// and reads the live `napi_env` bound to the JS thread via `EnvScope`.
unsafe impl Send for JsCallback {}
unsafe impl Sync for JsCallback {}

impl JsCallback {
    fn from_js_fn(env: Env, func: JsFunction) -> Result<Arc<Self>> {
        let mut raw_ref = ptr::null_mut();
        // SAFETY: `env` and `func` are valid N-API handles on the current JS thread.
        let st = unsafe { napi::sys::napi_create_reference(env.raw(), func.raw(), 1, &mut raw_ref) };
        if st != napi::sys::Status::napi_ok {
            return Err(Error::new(
                Status::from(st),
                "failed to create N-API reference for JS callback",
            ));
        }
        Ok(Arc::new(Self {
            raw_ref: Mutex::new(Some(raw_ref)),
            owner_thread: std::thread::current().id(),
            raw_env: env.raw(),
        }))
    }

    fn dispose(&self, env: Env) {
        if std::thread::current().id() != self.owner_thread {
            return;
        }
        if let Ok(mut guard) = self.raw_ref.lock() {
            if let Some(r) = guard.take() {
                // SAFETY: `env` is the active JS environment on the owner thread.
                unsafe {
                    let _ = napi::sys::napi_delete_reference(env.raw(), r);
                }
            }
        }
    }

    fn with_fn<R>(&self, f: impl FnOnce(napi::sys::napi_env, JsFunction) -> Result<R>) -> FrameworkResult<R> {
        if std::thread::current().id() != self.owner_thread {
            return Err(FrameworkError::ExternalServiceError(
                "JS callback invoked off JS main thread".to_owned(),
            ));
        }
        let raw_env = ACTIVE_ENV.with(|c| c.get()).ok_or_else(|| {
            FrameworkError::ExternalServiceError(
                "JS callback invoked outside active N-API EnvScope".to_owned(),
            )
        })?;
        let raw_ref = {
            let guard = self.raw_ref.lock().map_err(|_| {
                FrameworkError::ExternalServiceError("JS callback lock poisoned".to_owned())
            })?;
            (*guard).ok_or_else(|| {
                FrameworkError::ExternalServiceError(
                    "RL trainer callback has already been disposed".to_owned(),
                )
            })?
        };
        let mut raw_val = ptr::null_mut();
        // SAFETY: `raw_env` is active on the owner thread and `raw_ref` is live.
        let st = unsafe { napi::sys::napi_get_reference_value(raw_env, raw_ref, &mut raw_val) };
        if st != napi::sys::Status::napi_ok || raw_val.is_null() {
            return Err(FrameworkError::ExternalServiceError(
                "failed to resolve JS callback reference".to_owned(),
            ));
        }
        // SAFETY: `raw_val` came from a `JsFunction` reference in `raw_env`.
        let js_fn = unsafe { JsFunction::from_napi_value(raw_env, raw_val) }
            .map_err(stash_napi_error)?;
        f(raw_env, js_fn).map_err(stash_napi_error)
    }
}

impl Drop for JsCallback {
    fn drop(&mut self) {
        if std::thread::current().id() != self.owner_thread {
            return;
        }
        if let Ok(mut guard) = self.raw_ref.lock() {
            if let Some(r) = guard.take() {
                let raw_env = ACTIVE_ENV.with(|c| c.get()).unwrap_or(self.raw_env);
                if !raw_env.is_null() {
                    // SAFETY: GC finalizer executes on the JS thread while `raw_env` is valid.
                    unsafe {
                        let _ = napi::sys::napi_delete_reference(raw_env, r);
                    }
                }
            }
        }
    }
}

struct CallbackCollector {
    refs: Vec<Arc<JsCallback>>,
}

impl CallbackCollector {
    fn new() -> Self {
        Self { refs: Vec::new() }
    }

    fn require(&mut self, env: Env, obj: &JsObject, name: &str) -> Result<Arc<JsCallback>> {
        if !obj.has_named_property(name)? {
            return Err(Error::new(
                Status::InvalidArg,
                format!("missing required RL callback '{name}'"),
            ));
        }
        let val: JsUnknown = obj.get_named_property(name)?;
        if val.get_type()? != ValueType::Function {
            return Err(Error::new(
                Status::InvalidArg,
                format!("RL callback '{name}' must be a function"),
            ));
        }
        // SAFETY: Verified `ValueType::Function`.
        let func = unsafe { JsFunction::from_napi_value(env.raw(), val.raw()) }?;
        let cb = JsCallback::from_js_fn(env, func)?;
        self.refs.push(Arc::clone(&cb));
        Ok(cb)
    }

    fn optional(&mut self, env: Env, obj: &JsObject, name: &str) -> Result<Option<Arc<JsCallback>>> {
        if !obj.has_named_property(name)? {
            return Ok(None);
        }
        let val: JsUnknown = obj.get_named_property(name)?;
        match val.get_type()? {
            ValueType::Undefined | ValueType::Null => Ok(None),
            ValueType::Function => {
                // SAFETY: Verified `ValueType::Function`.
                let func = unsafe { JsFunction::from_napi_value(env.raw(), val.raw()) }?;
                let cb = JsCallback::from_js_fn(env, func)?;
                self.refs.push(Arc::clone(&cb));
                Ok(Some(cb))
            }
            _ => Err(Error::new(
                Status::InvalidArg,
                format!("optional RL callback '{name}' must be a function, null, or undefined"),
            )),
        }
    }

    fn finish(self) -> Vec<Arc<JsCallback>> {
        self.refs
    }
}

fn dispose_callbacks(callbacks: &[Arc<JsCallback>], env: Env) {
    for cb in callbacks {
        cb.dispose(env);
    }
}

// ============================================================================
// 2. JS Value Conversion Helpers
// ============================================================================

fn js_unknown_to_f32_vec(raw_env: napi::sys::napi_env, val: JsUnknown) -> Result<Vec<f32>> {
    if val.is_typedarray()? {
        // SAFETY: `val` is a TypedArray in `raw_env`.
        let arr = unsafe { Float32Array::from_napi_value(raw_env, val.raw()) }?;
        return Ok(arr.as_ref().to_vec());
    }
    if val.is_array()? {
        // SAFETY: `val` is a JS Array in `raw_env`.
        let v = unsafe { Vec::<f64>::from_napi_value(raw_env, val.raw()) }?;
        return Ok(v.into_iter().map(|x| x as f32).collect());
    }
    Err(Error::new(
        Status::InvalidArg,
        "expected Float32Array or number[] from RL callback",
    ))
}

fn js_unknown_to_step_update(
    raw_env: napi::sys::napi_env,
    val: JsUnknown,
    prev_gen: u64,
) -> Result<(f64, u64)> {
    match val.get_type()? {
        ValueType::Number => {
            // SAFETY: Verified `ValueType::Number`.
            let gn = unsafe { f64::from_napi_value(raw_env, val.raw()) }?;
            Ok((gn, prev_gen.saturating_add(1)))
        }
        ValueType::Object => {
            // SAFETY: Verified `ValueType::Object`.
            let obj = unsafe { JsObject::from_napi_value(raw_env, val.raw()) }?;
            let gn: f64 = obj.get_named_property("gradNorm")?;
            let next_gen = if obj.has_named_property("weightGeneration")? {
                let gv: JsUnknown = obj.get_named_property("weightGeneration")?;
                match gv.get_type()? {
                    ValueType::BigInt => {
                        // SAFETY: Verified `ValueType::BigInt`.
                        unsafe { BigInt::from_napi_value(raw_env, gv.raw()) }?.get_u64().1
                    }
                    ValueType::Number => {
                        // SAFETY: Verified `ValueType::Number`.
                        let n = unsafe { f64::from_napi_value(raw_env, gv.raw()) }?;
                        n.max(0.0) as u64
                    }
                    ValueType::Undefined | ValueType::Null => prev_gen.saturating_add(1),
                    _ => {
                        return Err(Error::new(
                            Status::InvalidArg,
                            "weightGeneration must be a bigint or number",
                        ))
                    }
                }
            } else {
                prev_gen.saturating_add(1)
            };
            Ok((gn, next_gen))
        }
        _ => Err(Error::new(
            Status::InvalidArg,
            "applyStep/update callback must return a number (gradNorm) or { gradNorm, weightGeneration? }",
        )),
    }
}

fn js_unknown_to_q_pair(raw_env: napi::sys::napi_env, val: JsUnknown) -> Result<(f32, f32)> {
    if val.is_array()? {
        // SAFETY: Verified JS Array.
        let v = unsafe { Vec::<f64>::from_napi_value(raw_env, val.raw()) }?;
        if v.len() != 2 {
            return Err(Error::new(
                Status::InvalidArg,
                format!("evalQPair must return [q1, q2] of length 2, got {}", v.len()),
            ));
        }
        return Ok((v[0] as f32, v[1] as f32));
    }
    if val.get_type()? == ValueType::Object {
        // SAFETY: Verified JS Object.
        let obj = unsafe { JsObject::from_napi_value(raw_env, val.raw()) }?;
        let q1: f64 = obj.get_named_property("q1")?;
        let q2: f64 = obj.get_named_property("q2")?;
        return Ok((q1 as f32, q2 as f32));
    }
    Err(Error::new(
        Status::InvalidArg,
        "evalQPair callback must return [q1, q2] or { q1, q2 }",
    ))
}

fn parse_kl_kind(kind: Option<&str>) -> Result<KlEstimator> {
    match kind.unwrap_or("k3").to_ascii_lowercase().as_str() {
        "k1" => Ok(KlEstimator::K1),
        "k2" => Ok(KlEstimator::K2),
        "k3" => Ok(KlEstimator::K3),
        other => Err(Error::new(
            Status::InvalidArg,
            format!("unknown klKind '{other}' (expected 'k1', 'k2', or 'k3')"),
        )),
    }
}

fn parse_adv_kind(kind: Option<&str>) -> Result<GrpoAdvantageKind> {
    match kind.unwrap_or("standard").to_ascii_lowercase().as_str() {
        "standard" | "grpo" | "standard_grpo" => Ok(GrpoAdvantageKind::StandardGrpo),
        "dr_grpo" | "drgrpo" => Ok(GrpoAdvantageKind::DrGrpo),
        "rloo" => Ok(GrpoAdvantageKind::Rloo),
        other => Err(Error::new(
            Status::InvalidArg,
            format!("unknown advantageKind '{other}' (expected 'standard', 'dr_grpo', or 'rloo')"),
        )),
    }
}

fn parse_dpo_kind(
    kind: Option<&str>,
    label_smoothing: Option<f64>,
    simpo_gamma: Option<f64>,
) -> Result<DpoLossKind> {
    match kind.unwrap_or("sigmoid").to_ascii_lowercase().as_str() {
        "sigmoid" | "dpo" => Ok(DpoLossKind::Sigmoid),
        "ipo" => Ok(DpoLossKind::Ipo),
        "cdpo" => Ok(DpoLossKind::Cdpo {
            label_smoothing: label_smoothing.unwrap_or(0.0),
        }),
        "simpo" => Ok(DpoLossKind::SimPo {
            gamma: simpo_gamma.unwrap_or(0.5),
        }),
        other => Err(Error::new(
            Status::InvalidArg,
            format!("unknown dpo lossKind '{other}' (expected 'sigmoid', 'ipo', 'cdpo', or 'simpo')"),
        )),
    }
}

fn parse_opd_kind(
    kind: Option<&str>,
    jsd_beta: Option<f64>,
    skew_alpha: Option<f64>,
) -> Result<OpdDivergenceKind> {
    match kind.unwrap_or("reverse_kl").to_ascii_lowercase().as_str() {
        "reverse_kl" => Ok(OpdDivergenceKind::ReverseKl),
        "forward_kl" => Ok(OpdDivergenceKind::ForwardKl),
        "jsd" | "generalized_jsd" => Ok(OpdDivergenceKind::GeneralizedJsd {
            beta: jsd_beta.unwrap_or(0.5),
        }),
        "skew_kl" => Ok(OpdDivergenceKind::SkewKl {
            alpha: skew_alpha.unwrap_or(0.1),
        }),
        other => Err(Error::new(
            Status::InvalidArg,
            format!("unknown opd divergence '{other}' (expected 'reverse_kl', 'forward_kl', 'jsd', or 'skew_kl')"),
        )),
    }
}

fn make_train_config(
    learning_rate: Option<f64>,
    max_grad_norm: Option<f64>,
    seed: Option<BigInt>,
    weight_sync_every: Option<u32>,
) -> TrainConfig {
    let mut tc = TrainConfig::default();
    if let Some(lr) = learning_rate {
        tc.learning_rate = lr;
    }
    tc.max_grad_norm = match max_grad_norm {
        Some(v) if v > 0.0 => Some(v),
        Some(_) => None,
        None => Some(1.0),
    };
    if let Some(s) = seed {
        tc.seed = s.get_u64().1;
    }
    tc.weight_sync_every = weight_sync_every.filter(|&w| w > 0).map(|w| w as usize);
    tc
}

fn to_step_summary_obj(s: StepSummary) -> RlStepSummaryObj {
    let mut metrics = HashMap::with_capacity(s.metrics.scalars.len());
    for (k, v) in s.metrics.scalars {
        metrics.insert(k, v);
    }
    RlStepSummaryObj {
        step: s.step as u32,
        loss: s.loss,
        grad_norm: s.grad_norm,
        weight_generation: BigInt::from(s.weight_generation),
        metrics,
    }
}

fn to_latent_shape(raw: Option<&[u32]>, fallback_len: usize) -> [usize; 5] {
    if let Some(s) = raw {
        if s.len() == 5 {
            return [
                s[0].max(1) as usize,
                s[1].max(1) as usize,
                s[2].max(1) as usize,
                s[3].max(1) as usize,
                s[4].max(1) as usize,
            ];
        }
    }
    [1, 1, 1, 1, fallback_len.max(1)]
}

fn action_to_f32_vec(action: &Action, is_discrete: bool, action_dim: usize) -> Vec<f32> {
    if is_discrete {
        match action {
            Action::Discrete(idx) => vec![*idx as f32],
            Action::Continuous(v) => vec![v.first().copied().unwrap_or(0.0)],
            Action::Tokens(t) => vec![t.first().copied().unwrap_or(0) as f32],
        }
    } else {
        match action {
            Action::Continuous(v) => v.clone(),
            Action::Discrete(idx) => {
                let mut out = vec![0.0f32; action_dim.max(1)];
                out[0] = *idx as f32;
                out
            }
            Action::Tokens(t) => t.iter().map(|&x| x as f32).collect(),
        }
    }
}

// ============================================================================
// 3. N-API Object Types (Inputs, Views, Summaries, Configs)
// ============================================================================

#[napi(object)]
pub struct RlStepSummaryObj {
    pub step: u32,
    pub loss: f64,
    pub grad_norm: f64,
    pub weight_generation: BigInt,
    pub metrics: HashMap<String, f64>,
}

#[napi(object)]
pub struct RolloutPromptObj {
    pub prompt_id: BigInt,
    pub token_ids: Option<Vec<u32>>,
    pub conditioning: Option<Float32Array>,
    pub text: Option<String>,
    pub ground_truth: Option<String>,
}

impl RolloutPromptObj {
    fn into_rust(self) -> RolloutPrompt {
        RolloutPrompt {
            prompt_id: self.prompt_id.get_u64().1,
            text: self.text,
            token_ids: self.token_ids.unwrap_or_default(),
            conditioning: self
                .conditioning
                .map(|a| a.as_ref().to_vec())
                .unwrap_or_default(),
            ground_truth: self.ground_truth,
            metadata: BTreeMap::new(),
        }
    }
}

fn prompt_to_obj(p: &RolloutPrompt) -> RolloutPromptObj {
    RolloutPromptObj {
        prompt_id: BigInt::from(p.prompt_id),
        token_ids: Some(p.token_ids.clone()),
        conditioning: Some(Float32Array::new(p.conditioning.clone())),
        text: p.text.clone(),
        ground_truth: p.ground_truth.clone(),
    }
}

#[napi(object)]
pub struct TokenRolloutObj {
    pub prompt_ids: Vec<u32>,
    pub response_ids: Vec<u32>,
    pub old_log_probs: Float32Array,
    pub ref_log_probs: Option<Float32Array>,
    pub values: Option<Float32Array>,
    pub finish_reason: Option<String>,
}

impl TokenRolloutObj {
    fn into_rust(self) -> TokenRollout {
        TokenRollout {
            prompt_ids: self.prompt_ids,
            response_ids: self.response_ids,
            old_log_probs: self.old_log_probs.as_ref().to_vec(),
            ref_log_probs: self.ref_log_probs.map(|a| a.as_ref().to_vec()),
            values: self.values.map(|a| a.as_ref().to_vec()),
            finish_reason: self.finish_reason.unwrap_or_else(|| "stop".to_owned()),
        }
    }
}

#[napi(object)]
pub struct TokenSampleViewObj {
    pub sample_id: BigInt,
    pub group_id: BigInt,
    pub prompt_ids: Vec<u32>,
    pub response_ids: Vec<u32>,
    pub old_log_probs: Float32Array,
    pub ref_log_probs: Option<Float32Array>,
    pub values: Option<Float32Array>,
}

#[napi(object)]
pub struct TokenPreferencePairObj {
    pub prompt_id: BigInt,
    pub chosen: TokenRolloutObj,
    pub rejected: TokenRolloutObj,
}

#[napi(object)]
pub struct TokenKtoSampleObj {
    pub prompt_id: BigInt,
    pub sample: TokenRolloutObj,
    pub desirable: bool,
}

#[napi(object)]
pub struct SftSampleObj {
    pub input_ids: Vec<u32>,
    pub target_ids: Vec<u32>,
    pub loss_mask: Vec<bool>,
}

#[napi(object)]
pub struct DenoisingTrajectoryObj {
    pub latent_shape: Option<Vec<u32>>,
    pub timesteps: Float32Array,
    pub step_log_probs: Float32Array,
    pub step_ref_log_probs: Option<Float32Array>,
    pub step_weights: Option<Float32Array>,
    pub pred_velocity_or_eps: Option<Float32Array>,
    pub ref_velocity_or_eps: Option<Float32Array>,
    pub target_velocity_or_eps: Option<Float32Array>,
    pub final_sample: Float32Array,
    pub prompt_embedding: Option<Float32Array>,
}

impl DenoisingTrajectoryObj {
    fn into_rust(self) -> DenoisingTrajectory {
        let final_sample = self.final_sample.as_ref().to_vec();
        let latent_shape = to_latent_shape(self.latent_shape.as_deref(), final_sample.len());
        DenoisingTrajectory {
            latent_shape,
            timesteps: self.timesteps.as_ref().to_vec(),
            step_log_probs: self.step_log_probs.as_ref().to_vec(),
            step_ref_log_probs: self.step_ref_log_probs.map(|a| a.as_ref().to_vec()),
            step_weights: self.step_weights.map(|a| a.as_ref().to_vec()),
            pred_velocity_or_eps: self
                .pred_velocity_or_eps
                .map(|a| a.as_ref().to_vec())
                .unwrap_or_default(),
            ref_velocity_or_eps: self.ref_velocity_or_eps.map(|a| a.as_ref().to_vec()),
            target_velocity_or_eps: self
                .target_velocity_or_eps
                .map(|a| a.as_ref().to_vec())
                .unwrap_or_default(),
            final_sample,
            prompt_embedding: self
                .prompt_embedding
                .map(|a| a.as_ref().to_vec())
                .unwrap_or_default(),
        }
    }
}

#[napi(object)]
pub struct DenoisingSampleViewObj {
    pub sample_id: BigInt,
    pub group_id: BigInt,
    pub latent_shape: Vec<u32>,
    pub timesteps: Float32Array,
    pub step_log_probs: Float32Array,
    pub pred_velocity_or_eps: Float32Array,
    pub target_velocity_or_eps: Float32Array,
    pub final_sample: Float32Array,
    pub prompt_embedding: Float32Array,
}

#[napi(object)]
pub struct DenoisingPreferencePairObj {
    pub prompt_id: BigInt,
    pub chosen: DenoisingTrajectoryObj,
    pub rejected: DenoisingTrajectoryObj,
}

#[napi(object)]
pub struct VideoTrajectoryObj {
    pub latent_shape: Option<Vec<u32>>,
    pub per_frame_timesteps: Option<Float32Array>,
    pub chunk_boundaries: Option<Vec<u32>>,
    pub chunk_log_probs: Float32Array,
    pub chunk_ref_log_probs: Option<Float32Array>,
    pub frame_latents: Vec<Float32Array>,
    pub motion_magnitudes: Option<Float32Array>,
    pub conditioning: Option<Float32Array>,
    pub fps: Option<f64>,
}

impl VideoTrajectoryObj {
    fn into_rust(self) -> VideoTrajectory {
        let frames: Vec<Vec<f32>> = self
            .frame_latents
            .into_iter()
            .map(|a| a.as_ref().to_vec())
            .collect();
        let n_frames = frames.len().max(1);
        let d_frame = frames.first().map_or(1, Vec::len).max(1);
        let latent_shape = match self.latent_shape.as_deref() {
            Some(s) if s.len() == 5 => to_latent_shape(Some(s), d_frame),
            _ => [1, n_frames, 1, 1, d_frame],
        };
        let chunk_log_probs = self.chunk_log_probs.as_ref().to_vec();
        let per_frame_timesteps = self
            .per_frame_timesteps
            .map(|a| a.as_ref().to_vec())
            .unwrap_or_else(|| vec![0.5f32; n_frames]);
        let chunk_boundaries = self
            .chunk_boundaries
            .map(|b| b.into_iter().map(|x| x as usize).collect())
            .unwrap_or_else(|| {
                let n_chunks = chunk_log_probs.len().max(1);
                (0..=n_chunks).collect()
            });
        VideoTrajectory {
            latent_shape,
            per_frame_timesteps,
            chunk_boundaries,
            chunk_log_probs,
            chunk_ref_log_probs: self.chunk_ref_log_probs.map(|a| a.as_ref().to_vec()),
            frame_latents: frames,
            motion_magnitudes: self
                .motion_magnitudes
                .map(|a| a.as_ref().to_vec())
                .unwrap_or_default(),
            conditioning: self
                .conditioning
                .map(|a| a.as_ref().to_vec())
                .unwrap_or_default(),
            fps: self.fps.unwrap_or(24.0) as f32,
        }
    }
}

#[napi(object)]
pub struct VideoSampleViewObj {
    pub sample_id: BigInt,
    pub group_id: BigInt,
    pub latent_shape: Vec<u32>,
    pub chunk_log_probs: Float32Array,
    pub frame_latents: Vec<Float32Array>,
    pub conditioning: Float32Array,
    pub fps: f64,
}

#[napi(object)]
pub struct AudioLmRolloutObj {
    pub text_ids: Vec<u32>,
    pub text_old_log_probs: Float32Array,
    pub text_ref_log_probs: Option<Float32Array>,
    pub codebook_tokens: Vec<Vec<u32>>,
    pub codebook_old_log_probs: Vec<Float32Array>,
    pub codebook_ref_log_probs: Option<Vec<Float32Array>>,
    pub alignment_spans: Option<Vec<AlignmentSpanInput>>,
    pub sample_rate_hz: Option<u32>,
    pub frame_rate_hz: Option<f64>,
    pub transcript: Option<String>,
    pub speaker_embedding: Option<Float32Array>,
}

impl AudioLmRolloutObj {
    fn into_rust(self) -> AudioLmRollout {
        AudioLmRollout {
            text_ids: self.text_ids,
            text_old_log_probs: self.text_old_log_probs.as_ref().to_vec(),
            text_ref_log_probs: self.text_ref_log_probs.map(|a| a.as_ref().to_vec()),
            codebook_tokens: self.codebook_tokens,
            codebook_old_log_probs: self
                .codebook_old_log_probs
                .into_iter()
                .map(|a| a.as_ref().to_vec())
                .collect(),
            codebook_ref_log_probs: self
                .codebook_ref_log_probs
                .map(|v| v.into_iter().map(|a| a.as_ref().to_vec()).collect()),
            alignment_spans: self
                .alignment_spans
                .unwrap_or_default()
                .into_iter()
                .map(|s| AlignmentSpan {
                    text_start: s.text_start as usize,
                    text_end: s.text_end as usize,
                    audio_frame_start: s.audio_frame_start as usize,
                    audio_frame_end: s.audio_frame_end as usize,
                })
                .collect(),
            sample_rate_hz: self.sample_rate_hz.unwrap_or(24_000),
            frame_rate_hz: self.frame_rate_hz.unwrap_or(25.0) as f32,
            transcript: self.transcript,
            speaker_embedding: self
                .speaker_embedding
                .map(|a| a.as_ref().to_vec())
                .unwrap_or_default(),
        }
    }
}

#[napi(object)]
pub struct AudioLmSampleViewObj {
    pub sample_id: BigInt,
    pub group_id: BigInt,
    pub text_ids: Vec<u32>,
    pub text_old_log_probs: Float32Array,
    pub codebook_tokens: Vec<Vec<u32>>,
    pub codebook_old_log_probs: Vec<Float32Array>,
    pub sample_rate_hz: u32,
    pub frame_rate_hz: f64,
}

#[napi(object)]
pub struct AudioLmPreferencePairObj {
    pub prompt_id: BigInt,
    pub chosen: AudioLmRolloutObj,
    pub rejected: AudioLmRolloutObj,
}

#[napi(object)]
pub struct SelfForcingVideoItemObj {
    pub chunk_noises: Vec<Float32Array>,
    pub chunk_diff_noises: Vec<Float32Array>,
    pub chunk_timesteps: Float32Array,
    pub prompt_conditioning: Float32Array,
}

#[napi(object)]
pub struct DmdBatchItemObj {
    pub noise: Float32Array,
    pub conditioning: Float32Array,
    pub diffusion_noise: Float32Array,
    pub timestep: f64,
    pub real_sample: Option<Float32Array>,
    pub ode_anchor: Option<Float32Array>,
}

#[napi(object)]
pub struct ScmBatchItemObj {
    pub clean_sample: Float32Array,
    pub noise: Float32Array,
    pub conditioning: Float32Array,
    pub t_high: f64,
    pub t_low: f64,
}

// --- Callback Payload Objects (Control, World, Generator, ScoreCritic) ---

#[napi(object)]
pub struct ControlUpdateBatchObj {
    pub obs: Vec<Float32Array>,
    pub actions: Vec<Float32Array>,
    pub log_prob_grads: Float32Array,
    pub returns: Float32Array,
    pub vf_coef: f64,
    pub learning_rate: f64,
    pub max_grad_norm: Option<f64>,
}

#[napi(object)]
pub struct SacCriticUpdateBatchObj {
    pub obs: Vec<Float32Array>,
    pub actions: Vec<Float32Array>,
    pub targets: Float32Array,
    pub is_weights: Float32Array,
    pub learning_rate: f64,
}

#[napi(object)]
pub struct DqnUpdateBatchObj {
    pub obs: Vec<Float32Array>,
    pub actions: Vec<u32>,
    pub targets: Float32Array,
    pub is_weights: Float32Array,
    pub huber_delta: f64,
    pub learning_rate: f64,
}

#[napi(object)]
pub struct DreamerWorldUpdateBatchObj {
    pub obs: Vec<Float32Array>,
    pub actions: Vec<Float32Array>,
    pub rewards: Float32Array,
    pub next_obs: Vec<Float32Array>,
    pub terminated: Vec<bool>,
    pub learning_rate: f64,
}

#[napi(object)]
pub struct WorldModelUpdateStatsObj {
    pub dynamics_kl: f64,
    pub recon_loss: f64,
    pub reward_loss: f64,
    pub continue_loss: f64,
    pub grad_norm: f64,
}

#[napi(object)]
pub struct WorldImaginationRolloutObj {
    pub latent_states: Vec<Float32Array>,
    pub actions: Vec<Float32Array>,
    pub predicted_rewards: Float32Array,
    pub predicted_continues: Float32Array,
    pub values: Float32Array,
    pub log_probs: Float32Array,
}

#[napi(object)]
pub struct DreamerAcUpdateBatchObj {
    pub imaginations: Vec<WorldImaginationRolloutObj>,
    pub lambda_returns: Vec<Float32Array>,
    pub advantages: Vec<Float32Array>,
    pub learning_rate: f64,
}

#[napi(object)]
pub struct GeneratorStepBatchObj {
    pub noise_batch: Vec<Float32Array>,
    pub conditioning_batch: Vec<Float32Array>,
    pub timesteps: Float32Array,
    pub output_grads: Vec<Float32Array>,
    pub learning_rate: f64,
    pub max_grad_norm: Option<f64>,
}

#[napi(object)]
pub struct ScoreCriticUpdateBatchObj {
    pub noisy_batch: Vec<Float32Array>,
    pub conditioning_batch: Vec<Float32Array>,
    pub timesteps: Float32Array,
    pub targets: Vec<Float32Array>,
    pub learning_rate: f64,
}

#[napi(object)]
pub struct GanCriticUpdateBatchObj {
    pub real_noisy: Vec<Float32Array>,
    pub fake_noisy: Vec<Float32Array>,
    pub conditioning: Vec<Float32Array>,
    pub timesteps: Float32Array,
    pub learning_rate: f64,
}

// --- Trainer Config Objects ---

#[napi(object)]
#[derive(Default)]
pub struct GrpoTrainerConfigObj {
    pub learning_rate: Option<f64>,
    pub max_grad_norm: Option<f64>,
    pub seed: Option<BigInt>,
    pub weight_sync_every: Option<u32>,
    pub group_size: Option<u32>,
    pub ppo_epochs: Option<u32>,
    pub clip_low: Option<f64>,
    pub clip_high: Option<f64>,
    pub kl_beta: Option<f64>,
    pub kl_kind: Option<String>,
    pub advantage_kind: Option<String>,
    pub use_cached_ref: Option<bool>,
}

#[napi(object)]
#[derive(Default)]
pub struct PpoTrainerConfigObj {
    pub learning_rate: Option<f64>,
    pub max_grad_norm: Option<f64>,
    pub seed: Option<BigInt>,
    pub weight_sync_every: Option<u32>,
    pub ppo_epochs: Option<u32>,
    pub gamma: Option<f64>,
    pub gae_lambda: Option<f64>,
    pub clip_range: Option<f64>,
    pub vf_coef: Option<f64>,
    pub entropy_coef: Option<f64>,
    pub kl_coef: Option<f64>,
    pub kl_kind: Option<String>,
    pub use_cached_ref: Option<bool>,
}

#[napi(object)]
#[derive(Default)]
pub struct DpoTrainerConfigObj {
    pub learning_rate: Option<f64>,
    pub max_grad_norm: Option<f64>,
    pub seed: Option<BigInt>,
    pub beta: Option<f64>,
    pub algorithm: Option<String>,
    pub label_smoothing: Option<f64>,
    pub simpo_gamma: Option<f64>,
    pub orpo_lambda: Option<f64>,
    pub kto_desirable_weight: Option<f64>,
    pub kto_undesirable_weight: Option<f64>,
    pub length_normalize: Option<bool>,
    pub use_cached_ref: Option<bool>,
}

#[napi(object)]
#[derive(Default)]
pub struct SftTrainerConfigObj {
    pub learning_rate: Option<f64>,
    pub max_grad_norm: Option<f64>,
    pub seed: Option<BigInt>,
    pub completion_only: Option<bool>,
}

#[napi(object)]
#[derive(Default)]
pub struct OpdTrainerConfigObj {
    pub learning_rate: Option<f64>,
    pub max_grad_norm: Option<f64>,
    pub seed: Option<BigInt>,
    pub weight_sync_every: Option<u32>,
    pub group_size: Option<u32>,
    pub divergence: Option<String>,
    pub jsd_beta: Option<f64>,
    pub skew_alpha: Option<f64>,
    pub distill_weight: Option<f64>,
    pub rl_weight: Option<f64>,
    pub clip_range: Option<f64>,
}

#[napi(object)]
#[derive(Default)]
pub struct RewardTrainerConfigObj {
    pub learning_rate: Option<f64>,
    pub max_grad_norm: Option<f64>,
    pub seed: Option<BigInt>,
    pub margin: Option<f64>,
}

#[napi(object)]
#[derive(Default)]
pub struct EnvPpoTrainerConfigObj {
    pub obs_dim: Option<u32>,
    pub action_dim: Option<u32>,
    pub is_discrete: Option<bool>,
    pub num_envs: Option<u32>,
    pub rollout_steps: Option<u32>,
    pub ppo_epochs: Option<u32>,
    pub gamma: Option<f64>,
    pub gae_lambda: Option<f64>,
    pub clip_range: Option<f64>,
    pub vf_coef: Option<f64>,
    pub entropy_coef: Option<f64>,
    pub learning_rate: Option<f64>,
    pub max_grad_norm: Option<f64>,
    pub seed: Option<BigInt>,
}

#[napi(object)]
#[derive(Default)]
pub struct SacTrainerConfigObj {
    pub obs_dim: Option<u32>,
    pub action_dim: Option<u32>,
    pub learning_rate: Option<f64>,
    pub max_grad_norm: Option<f64>,
    pub seed: Option<BigInt>,
    pub gamma: Option<f64>,
    pub tau: Option<f64>,
    pub batch_size: Option<u32>,
    pub learning_starts: Option<u32>,
    pub initial_alpha: Option<f64>,
    pub auto_alpha: Option<bool>,
    pub target_entropy: Option<f64>,
    pub alpha_lr: Option<f64>,
    pub replay_capacity: Option<u32>,
    pub use_prioritized_replay: Option<bool>,
    pub per_alpha: Option<f64>,
    pub per_beta: Option<f64>,
}

#[napi(object)]
#[derive(Default)]
pub struct DqnTrainerConfigObj {
    pub obs_dim: Option<u32>,
    pub num_actions: Option<u32>,
    pub learning_rate: Option<f64>,
    pub max_grad_norm: Option<f64>,
    pub seed: Option<BigInt>,
    pub gamma: Option<f64>,
    pub batch_size: Option<u32>,
    pub learning_starts: Option<u32>,
    pub target_update_every: Option<u32>,
    pub target_tau: Option<f64>,
    pub huber_delta: Option<f64>,
    pub eps_start: Option<f64>,
    pub eps_end: Option<f64>,
    pub eps_decay_steps: Option<u32>,
    pub replay_capacity: Option<u32>,
    pub use_prioritized_replay: Option<bool>,
    pub per_alpha: Option<f64>,
    pub per_beta: Option<f64>,
}

#[napi(object)]
#[derive(Default)]
pub struct DreamerTrainerConfigObj {
    pub obs_dim: Option<u32>,
    pub action_dim: Option<u32>,
    pub learning_rate: Option<f64>,
    pub max_grad_norm: Option<f64>,
    pub seed: Option<BigInt>,
    pub world_model_lr: Option<f64>,
    pub batch_size: Option<u32>,
    pub learning_starts: Option<u32>,
    pub imagination_horizon: Option<u32>,
    pub gamma: Option<f64>,
    pub gae_lambda: Option<f64>,
    pub replay_capacity: Option<u32>,
    pub use_prioritized_replay: Option<bool>,
    pub per_alpha: Option<f64>,
    pub per_beta: Option<f64>,
}

#[napi(object)]
#[derive(Default)]
pub struct FlowGrpoTrainerConfigObj {
    pub learning_rate: Option<f64>,
    pub max_grad_norm: Option<f64>,
    pub seed: Option<BigInt>,
    pub weight_sync_every: Option<u32>,
    pub group_size: Option<u32>,
    pub ppo_epochs: Option<u32>,
    pub clip_low: Option<f64>,
    pub clip_high: Option<f64>,
    pub kl_beta: Option<f64>,
    pub kl_kind: Option<String>,
    pub advantage_kind: Option<String>,
    pub video_early_step_boost: Option<f64>,
    pub use_cached_ref: Option<bool>,
}

#[napi(object)]
#[derive(Default)]
pub struct DiffusionDpoTrainerConfigObj {
    pub learning_rate: Option<f64>,
    pub max_grad_norm: Option<f64>,
    pub seed: Option<BigInt>,
    pub beta: Option<f64>,
}

#[napi(object)]
#[derive(Default)]
pub struct ReflTrainerConfigObj {
    pub learning_rate: Option<f64>,
    pub max_grad_norm: Option<f64>,
    pub seed: Option<BigInt>,
    pub reward_scale: Option<f64>,
    pub anchor_weight: Option<f64>,
    pub trunc_backprop_steps: Option<u32>,
}

#[napi(object)]
#[derive(Default)]
pub struct VideoGrpoTrainerConfigObj {
    pub learning_rate: Option<f64>,
    pub max_grad_norm: Option<f64>,
    pub seed: Option<BigInt>,
    pub weight_sync_every: Option<u32>,
    pub group_size: Option<u32>,
    pub ppo_epochs: Option<u32>,
    pub clip_low: Option<f64>,
    pub clip_high: Option<f64>,
    pub kl_beta: Option<f64>,
    pub kl_kind: Option<String>,
    pub advantage_kind: Option<String>,
    pub temporal_smoothness_penalty: Option<f64>,
    pub flicker_penalty: Option<f64>,
    pub early_chunk_weight: Option<f64>,
    pub use_cached_ref: Option<bool>,
}

#[napi(object)]
#[derive(Default)]
pub struct SelfForcingTrainerConfigObj {
    pub learning_rate: Option<f64>,
    pub max_grad_norm: Option<f64>,
    pub seed: Option<BigInt>,
    pub weight_sync_every: Option<u32>,
    pub fake_score_lr: Option<f64>,
    pub fake_score_steps_per_gen_step: Option<u32>,
    pub normalize_dmd_grad: Option<bool>,
    pub boundary_continuity_weight: Option<f64>,
    pub grad_horizon_chunks: Option<u32>,
}

#[napi(object)]
#[derive(Default)]
pub struct AudioLmGrpoTrainerConfigObj {
    pub learning_rate: Option<f64>,
    pub max_grad_norm: Option<f64>,
    pub seed: Option<BigInt>,
    pub weight_sync_every: Option<u32>,
    pub group_size: Option<u32>,
    pub ppo_epochs: Option<u32>,
    pub clip_low: Option<f64>,
    pub clip_high: Option<f64>,
    pub kl_beta: Option<f64>,
    pub kl_kind: Option<String>,
    pub advantage_kind: Option<String>,
    pub text_weight: Option<f64>,
    pub codebook_weights: Option<Vec<f64>>,
    pub alignment_penalty_weight: Option<f64>,
    pub min_frames_per_tok: Option<f64>,
    pub max_frames_per_tok: Option<f64>,
    pub use_cached_ref: Option<bool>,
}

#[napi(object)]
#[derive(Default)]
pub struct AudioLmDpoTrainerConfigObj {
    pub learning_rate: Option<f64>,
    pub max_grad_norm: Option<f64>,
    pub seed: Option<BigInt>,
    pub beta: Option<f64>,
    pub loss_kind: Option<String>,
    pub label_smoothing: Option<f64>,
    pub simpo_gamma: Option<f64>,
    pub text_weight: Option<f64>,
    pub codebook_weights: Option<Vec<f64>>,
    pub length_normalize: Option<bool>,
    pub use_cached_ref: Option<bool>,
}

#[napi(object)]
#[derive(Default)]
pub struct AudioLmOpdTrainerConfigObj {
    pub learning_rate: Option<f64>,
    pub max_grad_norm: Option<f64>,
    pub seed: Option<BigInt>,
    pub weight_sync_every: Option<u32>,
    pub group_size: Option<u32>,
    pub mode: Option<String>,
    pub divergence: Option<String>,
    pub jsd_beta: Option<f64>,
    pub skew_alpha: Option<f64>,
    pub text_weight: Option<f64>,
    pub codebook_weights: Option<Vec<f64>>,
    pub acoustic_anchor_weight: Option<f64>,
}

#[napi(object)]
#[derive(Default)]
pub struct DmdTrainerConfigObj {
    pub learning_rate: Option<f64>,
    pub max_grad_norm: Option<f64>,
    pub seed: Option<BigInt>,
    pub weight_sync_every: Option<u32>,
    pub fake_score_lr: Option<f64>,
    pub fake_score_steps_per_gen_step: Option<u32>,
    pub normalize_dmd_grad: Option<bool>,
    pub gan_weight: Option<f64>,
    pub regression_anchor_weight: Option<f64>,
}

#[napi(object)]
#[derive(Default)]
pub struct ScmTrainerConfigObj {
    pub learning_rate: Option<f64>,
    pub max_grad_norm: Option<f64>,
    pub seed: Option<BigInt>,
    pub huber_c: Option<f64>,
    pub tangent_warmup_steps: Option<u32>,
}

// ============================================================================
// 4. Domain Sample View Conversion Helpers
// ============================================================================

#[derive(Debug, Clone, Copy)]
enum SampleDomain {
    Token,
    Denoising,
    Video,
    AudioLm,
}

fn sample_to_token_view(s: &RolloutSample) -> FrameworkResult<TokenSampleViewObj> {
    let t = s.as_tokens().ok_or_else(|| {
        FrameworkError::InvalidConfig("expected SamplePayload::Tokens".to_owned())
    })?;
    Ok(TokenSampleViewObj {
        sample_id: BigInt::from(s.sample_id),
        group_id: BigInt::from(s.group_id),
        prompt_ids: t.prompt_ids.clone(),
        response_ids: t.response_ids.clone(),
        old_log_probs: Float32Array::new(t.old_log_probs.clone()),
        ref_log_probs: t
            .ref_log_probs
            .as_ref()
            .map(|v| Float32Array::new(v.clone())),
        values: t.values.as_ref().map(|v| Float32Array::new(v.clone())),
    })
}

fn sample_to_denoising_view(s: &RolloutSample) -> FrameworkResult<DenoisingSampleViewObj> {
    let d = s.as_denoising().ok_or_else(|| {
        FrameworkError::InvalidConfig("expected SamplePayload::Denoising".to_owned())
    })?;
    Ok(denoising_to_view(s.sample_id, s.group_id, d))
}

fn denoising_to_view(sample_id: u64, group_id: u64, d: &DenoisingTrajectory) -> DenoisingSampleViewObj {
    DenoisingSampleViewObj {
        sample_id: BigInt::from(sample_id),
        group_id: BigInt::from(group_id),
        latent_shape: d.latent_shape.iter().map(|&x| x as u32).collect(),
        timesteps: Float32Array::new(d.timesteps.clone()),
        step_log_probs: Float32Array::new(d.step_log_probs.clone()),
        pred_velocity_or_eps: Float32Array::new(d.pred_velocity_or_eps.clone()),
        target_velocity_or_eps: Float32Array::new(d.target_velocity_or_eps.clone()),
        final_sample: Float32Array::new(d.final_sample.clone()),
        prompt_embedding: Float32Array::new(d.prompt_embedding.clone()),
    }
}

fn sample_to_video_view(s: &RolloutSample) -> FrameworkResult<VideoSampleViewObj> {
    let v = s.as_video().ok_or_else(|| {
        FrameworkError::InvalidConfig("expected SamplePayload::Video".to_owned())
    })?;
    Ok(VideoSampleViewObj {
        sample_id: BigInt::from(s.sample_id),
        group_id: BigInt::from(s.group_id),
        latent_shape: v.latent_shape.iter().map(|&x| x as u32).collect(),
        chunk_log_probs: Float32Array::new(v.chunk_log_probs.clone()),
        frame_latents: v
            .frame_latents
            .iter()
            .map(|f| Float32Array::new(f.clone()))
            .collect(),
        conditioning: Float32Array::new(v.conditioning.clone()),
        fps: v.fps as f64,
    })
}

fn sample_to_audio_view(s: &RolloutSample) -> FrameworkResult<AudioLmSampleViewObj> {
    let a = s.as_audio_lm().ok_or_else(|| {
        FrameworkError::InvalidConfig("expected SamplePayload::AudioLm".to_owned())
    })?;
    Ok(AudioLmSampleViewObj {
        sample_id: BigInt::from(s.sample_id),
        group_id: BigInt::from(s.group_id),
        text_ids: a.text_ids.clone(),
        text_old_log_probs: Float32Array::new(a.text_old_log_probs.clone()),
        codebook_tokens: a.codebook_tokens.clone(),
        codebook_old_log_probs: a
            .codebook_old_log_probs
            .iter()
            .map(|c| Float32Array::new(c.clone()))
            .collect(),
        sample_rate_hz: a.sample_rate_hz,
        frame_rate_hz: a.frame_rate_hz as f64,
    })
}

fn call_sample_vec_cb(
    cb: &JsCallback,
    domain: SampleDomain,
    sample: &RolloutSample,
) -> FrameworkResult<Vec<f32>> {
    match domain {
        SampleDomain::Token => {
            let view = sample_to_token_view(sample)?;
            cb.with_fn(|raw_env, f| {
                let ret: JsUnknown = f.call1(view)?;
                js_unknown_to_f32_vec(raw_env, ret)
            })
        }
        SampleDomain::Denoising => {
            let view = sample_to_denoising_view(sample)?;
            cb.with_fn(|raw_env, f| {
                let ret: JsUnknown = f.call1(view)?;
                js_unknown_to_f32_vec(raw_env, ret)
            })
        }
        SampleDomain::Video => {
            let view = sample_to_video_view(sample)?;
            cb.with_fn(|raw_env, f| {
                let ret: JsUnknown = f.call1(view)?;
                js_unknown_to_f32_vec(raw_env, ret)
            })
        }
        SampleDomain::AudioLm => {
            let view = sample_to_audio_view(sample)?;
            cb.with_fn(|raw_env, f| {
                let ret: JsUnknown = f.call1(view)?;
                js_unknown_to_f32_vec(raw_env, ret)
            })
        }
    }
}

fn call_sample_score_cb(
    cb: &JsCallback,
    domain: SampleDomain,
    sample: &RolloutSample,
) -> FrameworkResult<f32> {
    match domain {
        SampleDomain::Token => {
            let view = sample_to_token_view(sample)?;
            cb.with_fn(|_, f| {
                let score: f64 = f.call1(view)?;
                Ok(score as f32)
            })
        }
        SampleDomain::Denoising => {
            let view = sample_to_denoising_view(sample)?;
            cb.with_fn(|_, f| {
                let score: f64 = f.call1(view)?;
                Ok(score as f32)
            })
        }
        SampleDomain::Video => {
            let view = sample_to_video_view(sample)?;
            cb.with_fn(|_, f| {
                let score: f64 = f.call1(view)?;
                Ok(score as f32)
            })
        }
        SampleDomain::AudioLm => {
            let view = sample_to_audio_view(sample)?;
            cb.with_fn(|_, f| {
                let score: f64 = f.call1(view)?;
                Ok(score as f32)
            })
        }
    }
}

// ============================================================================
// 5. Real Rust SPI Adapters Backed by Synchronous JS Callbacks
// ============================================================================

struct JsPolicyBackend {
    domain: SampleDomain,
    compute_log_probs_cb: Option<Arc<JsCallback>>,
    compute_values_cb: Option<Arc<JsCallback>>,
    apply_step_cb: Arc<JsCallback>,
    weight_gen: u64,
}

impl PolicyBackend for JsPolicyBackend {
    fn compute_log_probs(&self, samples: &[RolloutSample]) -> FrameworkResult<Vec<Vec<f32>>> {
        let cb = self.compute_log_probs_cb.as_ref().ok_or_else(|| {
            FrameworkError::PolicyError("computeLogProbs callback was not provided".to_owned())
        })?;
        let mut out = Vec::with_capacity(samples.len());
        for s in samples {
            out.push(call_sample_vec_cb(cb, self.domain, s)?);
        }
        Ok(out)
    }

    fn compute_values(&self, samples: &[RolloutSample]) -> FrameworkResult<Vec<Vec<f32>>> {
        let Some(cb) = &self.compute_values_cb else {
            return Ok(samples.iter().map(|_| Vec::new()).collect());
        };
        let mut out = Vec::with_capacity(samples.len());
        for s in samples {
            out.push(call_sample_vec_cb(cb, self.domain, s)?);
        }
        Ok(out)
    }

    fn apply_step(
        &mut self,
        samples: &[RolloutSample],
        sample_grad_signals: &[Vec<f32>],
        learning_rate: f64,
        max_grad_norm: Option<f64>,
    ) -> FrameworkResult<f64> {
        let grads: Vec<Float32Array> = sample_grad_signals
            .iter()
            .map(|g| Float32Array::new(g.clone()))
            .collect();
        let prev_gen = self.weight_gen;
        let (gn, next_gen) = match self.domain {
            SampleDomain::Token => {
                let views: Vec<TokenSampleViewObj> = samples
                    .iter()
                    .map(sample_to_token_view)
                    .collect::<FrameworkResult<_>>()?;
                self.apply_step_cb.with_fn(|raw_env, f| {
                    let ret: JsUnknown = f.call4(views, grads, learning_rate, max_grad_norm)?;
                    js_unknown_to_step_update(raw_env, ret, prev_gen)
                })?
            }
            SampleDomain::Denoising => {
                let views: Vec<DenoisingSampleViewObj> = samples
                    .iter()
                    .map(sample_to_denoising_view)
                    .collect::<FrameworkResult<_>>()?;
                self.apply_step_cb.with_fn(|raw_env, f| {
                    let ret: JsUnknown = f.call4(views, grads, learning_rate, max_grad_norm)?;
                    js_unknown_to_step_update(raw_env, ret, prev_gen)
                })?
            }
            SampleDomain::Video => {
                let views: Vec<VideoSampleViewObj> = samples
                    .iter()
                    .map(sample_to_video_view)
                    .collect::<FrameworkResult<_>>()?;
                self.apply_step_cb.with_fn(|raw_env, f| {
                    let ret: JsUnknown = f.call4(views, grads, learning_rate, max_grad_norm)?;
                    js_unknown_to_step_update(raw_env, ret, prev_gen)
                })?
            }
            SampleDomain::AudioLm => {
                let views: Vec<AudioLmSampleViewObj> = samples
                    .iter()
                    .map(sample_to_audio_view)
                    .collect::<FrameworkResult<_>>()?;
                self.apply_step_cb.with_fn(|raw_env, f| {
                    let ret: JsUnknown = f.call4(views, grads, learning_rate, max_grad_norm)?;
                    js_unknown_to_step_update(raw_env, ret, prev_gen)
                })?
            }
        };
        self.weight_gen = next_gen;
        Ok(gn)
    }

    fn weight_generation(&self) -> u64 {
        self.weight_gen
    }

    fn snapshot_params(&self) -> FrameworkResult<BTreeMap<String, Vec<f32>>> {
        Ok(BTreeMap::new())
    }
}

struct JsReferencePolicy {
    domain: SampleDomain,
    cb: Arc<JsCallback>,
}

impl ReferencePolicy for JsReferencePolicy {
    fn ref_log_probs(&self, samples: &[RolloutSample]) -> FrameworkResult<Vec<Vec<f32>>> {
        let mut out = Vec::with_capacity(samples.len());
        for s in samples {
            out.push(call_sample_vec_cb(&self.cb, self.domain, s)?);
        }
        Ok(out)
    }
}

struct JsTeacherPolicy {
    domain: SampleDomain,
    cb: Arc<JsCallback>,
}

impl TeacherPolicy for JsTeacherPolicy {
    fn teacher_log_probs(&self, samples: &[RolloutSample]) -> FrameworkResult<Vec<Vec<f32>>> {
        let mut out = Vec::with_capacity(samples.len());
        for s in samples {
            out.push(call_sample_vec_cb(&self.cb, self.domain, s)?);
        }
        Ok(out)
    }
}

struct JsRewardFn {
    domain: SampleDomain,
    cb: Arc<JsCallback>,
}

impl RewardFn for JsRewardFn {
    fn name(&self) -> &str {
        "js_reward"
    }

    fn score(&self, samples: &[RolloutSample]) -> FrameworkResult<Vec<RewardOutcome>> {
        let mut out = Vec::with_capacity(samples.len());
        for s in samples {
            let score = call_sample_score_cb(&self.cb, self.domain, s)?;
            out.push(RewardOutcome::scalar(score));
        }
        Ok(out)
    }
}

struct JsRolloutBackend {
    domain: SampleDomain,
    cb: Arc<JsCallback>,
}

impl RolloutBackend for JsRolloutBackend {
    fn generate(
        &self,
        prompts: &[RolloutPrompt],
        group_size: usize,
    ) -> FrameworkResult<Vec<RolloutSample>> {
        let mut out = Vec::with_capacity(prompts.len() * group_size);
        let mut next_id = 0u64;
        for prompt in prompts {
            for member_idx in 0..group_size {
                let p_obj = prompt_to_obj(prompt);
                let sample = match self.domain {
                    SampleDomain::Token => {
                        let tok: TokenRolloutObj = self.cb.with_fn(|_, f| {
                            f.call2(p_obj, member_idx as u32)
                        })?;
                        RolloutSample::tokens(next_id, prompt.prompt_id, tok.into_rust())
                    }
                    SampleDomain::Denoising => {
                        let traj: DenoisingTrajectoryObj = self.cb.with_fn(|_, f| {
                            f.call2(p_obj, member_idx as u32)
                        })?;
                        RolloutSample::denoising(next_id, prompt.prompt_id, traj.into_rust())
                    }
                    SampleDomain::Video => {
                        let vid: VideoTrajectoryObj = self.cb.with_fn(|_, f| {
                            f.call2(p_obj, member_idx as u32)
                        })?;
                        RolloutSample::video(next_id, prompt.prompt_id, vid.into_rust())
                    }
                    SampleDomain::AudioLm => {
                        let aud: AudioLmRolloutObj = self.cb.with_fn(|_, f| {
                            f.call2(p_obj, member_idx as u32)
                        })?;
                        RolloutSample::audio_lm(next_id, prompt.prompt_id, aud.into_rust())
                    }
                };
                next_id += 1;
                out.push(sample);
            }
        }
        Ok(out)
    }
}

// --- Replay Buffer Enum (Uniform / Prioritized) ---

enum JsReplayBuffer {
    Uniform(UniformReplayBuffer),
    Prioritized(PrioritizedReplayBuffer),
}

impl JsReplayBuffer {
    fn from_params(
        capacity: Option<u32>,
        use_per: Option<bool>,
        per_alpha: Option<f64>,
        per_beta: Option<f64>,
        seed: u64,
    ) -> Result<Self> {
        let cap = capacity.unwrap_or(1024).max(1) as usize;
        if use_per.unwrap_or(false) {
            let per = PrioritizedReplayBuffer::new(
                cap,
                per_alpha.unwrap_or(0.6),
                per_beta.unwrap_or(0.4),
                seed,
            )
            .map_err(|e| Error::new(Status::InvalidArg, e.to_string()))?;
            Ok(Self::Prioritized(per))
        } else {
            let uni = UniformReplayBuffer::new(cap, seed)
                .map_err(|e| Error::new(Status::InvalidArg, e.to_string()))?;
            Ok(Self::Uniform(uni))
        }
    }
}

impl ReplayBuffer for JsReplayBuffer {
    fn capacity(&self) -> usize {
        match self {
            Self::Uniform(b) => b.capacity(),
            Self::Prioritized(b) => b.capacity(),
        }
    }
    fn len(&self) -> usize {
        match self {
            Self::Uniform(b) => b.len(),
            Self::Prioritized(b) => b.len(),
        }
    }
    fn push(&mut self, transition: EnvTransition) {
        match self {
            Self::Uniform(b) => b.push(transition),
            Self::Prioritized(b) => b.push(transition),
        }
    }
    fn sample(&mut self, batch_size: usize) -> FrameworkResult<ReplayBatch> {
        match self {
            Self::Uniform(b) => b.sample(batch_size),
            Self::Prioritized(b) => b.sample(batch_size),
        }
    }
    fn update_priorities(&mut self, indices: &[usize], td_errors: &[f32]) -> FrameworkResult<()> {
        match self {
            Self::Uniform(b) => b.update_priorities(indices, td_errors),
            Self::Prioritized(b) => b.update_priorities(indices, td_errors),
        }
    }
}

// --- Environment Adapters ---

fn parse_env_step_result(raw_env: napi::sys::napi_env, val: JsUnknown) -> Result<EnvStep> {
    if val.get_type()? != ValueType::Object {
        return Err(Error::new(
            Status::InvalidArg,
            "envStep callback must return { obs, reward, terminated, truncated? }",
        ));
    }
    // SAFETY: Verified JS Object.
    let obj = unsafe { JsObject::from_napi_value(raw_env, val.raw()) }?;
    let obs_val: JsUnknown = obj.get_named_property("obs")?;
    let obs = js_unknown_to_f32_vec(raw_env, obs_val)?;
    let reward: f64 = obj.get_named_property("reward")?;
    let terminated: bool = obj.get_named_property("terminated")?;
    let truncated = if obj.has_named_property("truncated")? {
        let tv: JsUnknown = obj.get_named_property("truncated")?;
        if matches!(tv.get_type()?, ValueType::Undefined | ValueType::Null) {
            false
        } else {
            // SAFETY: Present non-null property.
            unsafe { bool::from_napi_value(raw_env, tv.raw()) }?
        }
    } else {
        false
    };
    Ok(EnvStep {
        obs,
        reward: reward as f32,
        terminated,
        truncated,
        info: Default::default(),
    })
}

struct JsIndexedEnv {
    env_idx: u32,
    obs_dim: usize,
    action_dim: usize,
    is_discrete: bool,
    reset_cb: Arc<JsCallback>,
    step_cb: Arc<JsCallback>,
}

impl RlEnv for JsIndexedEnv {
    fn observation_space(&self) -> ObservationSpace {
        ObservationSpace::Vector(self.obs_dim)
    }

    fn action_space(&self) -> ActionSpace {
        if self.is_discrete {
            ActionSpace::Discrete(self.action_dim)
        } else {
            ActionSpace::Box {
                low: vec![-1.0; self.action_dim],
                high: vec![1.0; self.action_dim],
            }
        }
    }

    fn reset(&mut self, seed: Option<u64>) -> FrameworkResult<Vec<f32>> {
        let idx = self.env_idx;
        let seed_arg = seed.map(BigInt::from);
        self.reset_cb.with_fn(|raw_env, f| {
            let ret: JsUnknown = f.call2(idx, seed_arg)?;
            js_unknown_to_f32_vec(raw_env, ret)
        })
    }

    fn step(&mut self, action: &Action) -> FrameworkResult<EnvStep> {
        let idx = self.env_idx;
        let act = Float32Array::new(action_to_f32_vec(action, self.is_discrete, self.action_dim));
        self.step_cb.with_fn(|raw_env, f| {
            let ret: JsUnknown = f.call2(idx, act)?;
            parse_env_step_result(raw_env, ret)
        })
    }
}

struct JsSingleContinuousEnv {
    obs_dim: usize,
    action_dim: usize,
    reset_cb: Arc<JsCallback>,
    step_cb: Arc<JsCallback>,
}

impl RlEnv for JsSingleContinuousEnv {
    fn observation_space(&self) -> ObservationSpace {
        ObservationSpace::Vector(self.obs_dim)
    }

    fn action_space(&self) -> ActionSpace {
        ActionSpace::Box {
            low: vec![-1.0; self.action_dim],
            high: vec![1.0; self.action_dim],
        }
    }

    fn reset(&mut self, seed: Option<u64>) -> FrameworkResult<Vec<f32>> {
        let seed_arg = seed.map(BigInt::from);
        self.reset_cb.with_fn(|raw_env, f| {
            let ret: JsUnknown = f.call1(seed_arg)?;
            js_unknown_to_f32_vec(raw_env, ret)
        })
    }

    fn step(&mut self, action: &Action) -> FrameworkResult<EnvStep> {
        let act = Float32Array::new(action_to_f32_vec(action, false, self.action_dim));
        self.step_cb.with_fn(|raw_env, f| {
            let ret: JsUnknown = f.call1(act)?;
            parse_env_step_result(raw_env, ret)
        })
    }
}

struct JsSingleDiscreteEnv {
    obs_dim: usize,
    num_actions: usize,
    reset_cb: Arc<JsCallback>,
    step_cb: Arc<JsCallback>,
}

impl RlEnv for JsSingleDiscreteEnv {
    fn observation_space(&self) -> ObservationSpace {
        ObservationSpace::Vector(self.obs_dim)
    }

    fn action_space(&self) -> ActionSpace {
        ActionSpace::Discrete(self.num_actions)
    }

    fn reset(&mut self, seed: Option<u64>) -> FrameworkResult<Vec<f32>> {
        let seed_arg = seed.map(BigInt::from);
        self.reset_cb.with_fn(|raw_env, f| {
            let ret: JsUnknown = f.call1(seed_arg)?;
            js_unknown_to_f32_vec(raw_env, ret)
        })
    }

    fn step(&mut self, action: &Action) -> FrameworkResult<EnvStep> {
        let idx = action.as_discrete().ok_or_else(|| {
            FrameworkError::InvalidConfig("JsSingleDiscreteEnv requires Action::Discrete".to_owned())
        })?;
        self.step_cb.with_fn(|raw_env, f| {
            let ret: JsUnknown = f.call1(idx as u32)?;
            parse_env_step_result(raw_env, ret)
        })
    }
}

// --- ControlActorCritic Adapter ---

struct JsControlActorCritic {
    action_dim: usize,
    is_discrete: bool,
    act_cb: Arc<JsCallback>,
    value_cb: Arc<JsCallback>,
    eval_cb: Arc<JsCallback>,
    update_cb: Arc<JsCallback>,
    weight_gen: u64,
}

impl ControlActorCritic for JsControlActorCritic {
    fn act(&mut self, obs: &[f32]) -> FrameworkResult<ActorCriticAction> {
        let obs_arr = Float32Array::new(obs.to_vec());
        let is_discrete = self.is_discrete;
        let action_dim = self.action_dim;
        self.act_cb.with_fn(|raw_env, f| {
            let ret: JsUnknown = f.call1(obs_arr)?;
            if ret.get_type()? != ValueType::Object {
                return Err(Error::new(
                    Status::InvalidArg,
                    "act callback must return { action, logProb, value }",
                ));
            }
            // SAFETY: Verified JS Object.
            let obj = unsafe { JsObject::from_napi_value(raw_env, ret.raw()) }?;
            let act_val: JsUnknown = obj.get_named_property("action")?;
            let action = if is_discrete {
                match act_val.get_type()? {
                    ValueType::Number => {
                        // SAFETY: Verified Number.
                        let idx = unsafe { f64::from_napi_value(raw_env, act_val.raw()) }?;
                        Action::Discrete((idx.max(0.0) as usize).min(action_dim.saturating_sub(1)))
                    }
                    _ => {
                        let v = js_unknown_to_f32_vec(raw_env, act_val)?;
                        let idx = (v.first().copied().unwrap_or(0.0).max(0.0) as usize)
                            .min(action_dim.saturating_sub(1));
                        Action::Discrete(idx)
                    }
                }
            } else {
                Action::Continuous(js_unknown_to_f32_vec(raw_env, act_val)?)
            };
            let log_prob: f64 = obj.get_named_property("logProb")?;
            let value: f64 = obj.get_named_property("value")?;
            Ok(ActorCriticAction {
                action,
                log_prob: log_prob as f32,
                value: value as f32,
            })
        })
    }

    fn value(&self, obs: &[f32]) -> FrameworkResult<f32> {
        let obs_arr = Float32Array::new(obs.to_vec());
        self.value_cb.with_fn(|_, f| {
            let v: f64 = f.call1(obs_arr)?;
            Ok(v as f32)
        })
    }

    fn evaluate(&self, obs: &[f32], action: &Action) -> FrameworkResult<ActorCriticEval> {
        let obs_arr = Float32Array::new(obs.to_vec());
        let act_arr = Float32Array::new(action_to_f32_vec(action, self.is_discrete, self.action_dim));
        self.eval_cb.with_fn(|raw_env, f| {
            let ret: JsUnknown = f.call2(obs_arr, act_arr)?;
            if ret.get_type()? != ValueType::Object {
                return Err(Error::new(
                    Status::InvalidArg,
                    "evaluate callback must return { logProb, value, entropy }",
                ));
            }
            // SAFETY: Verified JS Object.
            let obj = unsafe { JsObject::from_napi_value(raw_env, ret.raw()) }?;
            let lp: f64 = obj.get_named_property("logProb")?;
            let val: f64 = obj.get_named_property("value")?;
            let ent: f64 = obj.get_named_property("entropy")?;
            Ok(ActorCriticEval {
                log_prob: lp as f32,
                value: val as f32,
                entropy: ent as f32,
            })
        })
    }

    fn update(
        &mut self,
        transitions: &[EnvTransition],
        log_prob_grads: &[f32],
        returns: &[f32],
        vf_coef: f64,
        learning_rate: f64,
        max_grad_norm: Option<f64>,
    ) -> FrameworkResult<f64> {
        let obs: Vec<Float32Array> = transitions
            .iter()
            .map(|t| Float32Array::new(t.obs.clone()))
            .collect();
        let actions: Vec<Float32Array> = transitions
            .iter()
            .map(|t| {
                Float32Array::new(action_to_f32_vec(
                    &t.action,
                    self.is_discrete,
                    self.action_dim,
                ))
            })
            .collect();
        let batch = ControlUpdateBatchObj {
            obs,
            actions,
            log_prob_grads: Float32Array::new(log_prob_grads.to_vec()),
            returns: Float32Array::new(returns.to_vec()),
            vf_coef,
            learning_rate,
            max_grad_norm,
        };
        let prev_gen = self.weight_gen;
        let (gn, next_gen) = self.update_cb.with_fn(|raw_env, f| {
            let ret: JsUnknown = f.call1(batch)?;
            js_unknown_to_step_update(raw_env, ret, prev_gen)
        })?;
        self.weight_gen = next_gen;
        Ok(gn)
    }

    fn weight_generation(&self) -> u64 {
        self.weight_gen
    }
}

// --- SacAgentBackend Adapter ---

struct JsSacAgentBackend {
    sample_cb: Arc<JsCallback>,
    eval_q_cb: Arc<JsCallback>,
    eval_target_q_cb: Arc<JsCallback>,
    update_critics_cb: Arc<JsCallback>,
    update_actor_cb: Arc<JsCallback>,
    soft_update_cb: Arc<JsCallback>,
    weight_gen: u64,
}

impl SacAgentBackend for JsSacAgentBackend {
    fn sample_action(&mut self, obs: &[f32], deterministic: bool) -> FrameworkResult<SacActorSample> {
        let obs_arr = Float32Array::new(obs.to_vec());
        self.sample_cb.with_fn(|raw_env, f| {
            let ret: JsUnknown = f.call2(obs_arr, deterministic)?;
            if ret.get_type()? != ValueType::Object {
                return Err(Error::new(
                    Status::InvalidArg,
                    "sampleAction callback must return { action, logProb }",
                ));
            }
            // SAFETY: Verified JS Object.
            let obj = unsafe { JsObject::from_napi_value(raw_env, ret.raw()) }?;
            let act_val: JsUnknown = obj.get_named_property("action")?;
            let action = js_unknown_to_f32_vec(raw_env, act_val)?;
            let lp: f64 = obj.get_named_property("logProb")?;
            Ok(SacActorSample {
                action,
                log_prob: lp as f32,
            })
        })
    }

    fn eval_q_pair(&self, obs: &[f32], action: &[f32]) -> FrameworkResult<(f32, f32)> {
        let o = Float32Array::new(obs.to_vec());
        let a = Float32Array::new(action.to_vec());
        self.eval_q_cb.with_fn(|raw_env, f| {
            let ret: JsUnknown = f.call2(o, a)?;
            js_unknown_to_q_pair(raw_env, ret)
        })
    }

    fn eval_target_q_pair(&self, obs: &[f32], action: &[f32]) -> FrameworkResult<(f32, f32)> {
        let o = Float32Array::new(obs.to_vec());
        let a = Float32Array::new(action.to_vec());
        self.eval_target_q_cb.with_fn(|raw_env, f| {
            let ret: JsUnknown = f.call2(o, a)?;
            js_unknown_to_q_pair(raw_env, ret)
        })
    }

    fn update_critics(
        &mut self,
        transitions: &[EnvTransition],
        targets: &[f32],
        is_weights: &[f32],
        learning_rate: f64,
    ) -> FrameworkResult<f64> {
        let obs: Vec<Float32Array> = transitions
            .iter()
            .map(|t| Float32Array::new(t.obs.clone()))
            .collect();
        let mut actions = Vec::with_capacity(transitions.len());
        for tr in transitions {
            let a = tr.action.as_continuous().ok_or_else(|| {
                FrameworkError::InvalidConfig("SAC requires Continuous actions".to_owned())
            })?;
            actions.push(Float32Array::new(a.to_vec()));
        }
        let batch = SacCriticUpdateBatchObj {
            obs,
            actions,
            targets: Float32Array::new(targets.to_vec()),
            is_weights: Float32Array::new(is_weights.to_vec()),
            learning_rate,
        };
        let prev_gen = self.weight_gen;
        let (gn, next_gen) = self.update_critics_cb.with_fn(|raw_env, f| {
            let ret: JsUnknown = f.call1(batch)?;
            js_unknown_to_step_update(raw_env, ret, prev_gen)
        })?;
        self.weight_gen = next_gen;
        Ok(gn)
    }

    fn update_actor(
        &mut self,
        obs_batch: &[Vec<f32>],
        alpha: f64,
        learning_rate: f64,
    ) -> FrameworkResult<f64> {
        let obs: Vec<Float32Array> = obs_batch
            .iter()
            .map(|o| Float32Array::new(o.clone()))
            .collect();
        let prev_gen = self.weight_gen;
        let (gn, next_gen) = self.update_actor_cb.with_fn(|raw_env, f| {
            let ret: JsUnknown = f.call3(obs, alpha, learning_rate)?;
            js_unknown_to_step_update(raw_env, ret, prev_gen)
        })?;
        self.weight_gen = next_gen;
        Ok(gn)
    }

    fn soft_update_targets(&mut self, tau: f64) -> FrameworkResult<()> {
        self.soft_update_cb.with_fn(|_, f| {
            let _: JsUnknown = f.call1(tau)?;
            Ok(())
        })
    }

    fn weight_generation(&self) -> u64 {
        self.weight_gen
    }
}

// --- DqnAgentBackend Adapter ---

struct JsDqnAgentBackend {
    q_values_cb: Arc<JsCallback>,
    target_q_values_cb: Arc<JsCallback>,
    update_q_cb: Arc<JsCallback>,
    sync_target_cb: Arc<JsCallback>,
    weight_gen: u64,
}

impl DqnAgentBackend for JsDqnAgentBackend {
    fn q_values(&self, obs: &[f32]) -> FrameworkResult<Vec<f32>> {
        let o = Float32Array::new(obs.to_vec());
        self.q_values_cb.with_fn(|raw_env, f| {
            let ret: JsUnknown = f.call1(o)?;
            js_unknown_to_f32_vec(raw_env, ret)
        })
    }

    fn target_q_values(&self, obs: &[f32]) -> FrameworkResult<Vec<f32>> {
        let o = Float32Array::new(obs.to_vec());
        self.target_q_values_cb.with_fn(|raw_env, f| {
            let ret: JsUnknown = f.call1(o)?;
            js_unknown_to_f32_vec(raw_env, ret)
        })
    }

    fn update_q_network(
        &mut self,
        transitions: &[EnvTransition],
        targets: &[f32],
        is_weights: &[f32],
        huber_delta: f64,
        learning_rate: f64,
    ) -> FrameworkResult<f64> {
        let obs: Vec<Float32Array> = transitions
            .iter()
            .map(|t| Float32Array::new(t.obs.clone()))
            .collect();
        let mut actions = Vec::with_capacity(transitions.len());
        for tr in transitions {
            let a = tr.action.as_discrete().ok_or_else(|| {
                FrameworkError::InvalidConfig("DQN requires Discrete actions".to_owned())
            })?;
            actions.push(a as u32);
        }
        let batch = DqnUpdateBatchObj {
            obs,
            actions,
            targets: Float32Array::new(targets.to_vec()),
            is_weights: Float32Array::new(is_weights.to_vec()),
            huber_delta,
            learning_rate,
        };
        let prev_gen = self.weight_gen;
        let (gn, next_gen) = self.update_q_cb.with_fn(|raw_env, f| {
            let ret: JsUnknown = f.call1(batch)?;
            js_unknown_to_step_update(raw_env, ret, prev_gen)
        })?;
        self.weight_gen = next_gen;
        Ok(gn)
    }

    fn sync_target_network(&mut self, tau: f64) -> FrameworkResult<()> {
        self.sync_target_cb.with_fn(|_, f| {
            let _: JsUnknown = f.call1(tau)?;
            Ok(())
        })
    }

    fn weight_generation(&self) -> u64 {
        self.weight_gen
    }
}

// --- WorldModelBackend Adapter ---

struct JsWorldModelBackend {
    action_dim: usize,
    update_wm_cb: Arc<JsCallback>,
    imagine_cb: Arc<JsCallback>,
    update_ac_cb: Arc<JsCallback>,
    act_real_cb: Arc<JsCallback>,
    weight_gen: u64,
}

impl WorldModelBackend for JsWorldModelBackend {
    fn update_world_model(
        &mut self,
        transitions: &[EnvTransition],
        learning_rate: f64,
    ) -> FrameworkResult<WorldModelUpdateStats> {
        let batch = DreamerWorldUpdateBatchObj {
            obs: transitions
                .iter()
                .map(|t| Float32Array::new(t.obs.clone()))
                .collect(),
            actions: transitions
                .iter()
                .map(|t| Float32Array::new(action_to_f32_vec(&t.action, false, self.action_dim)))
                .collect(),
            rewards: Float32Array::new(transitions.iter().map(|t| t.reward).collect()),
            next_obs: transitions
                .iter()
                .map(|t| Float32Array::new(t.next_obs.clone()))
                .collect(),
            terminated: transitions.iter().map(|t| t.terminated).collect(),
            learning_rate,
        };
        let stats: WorldModelUpdateStatsObj = self.update_wm_cb.with_fn(|_, f| f.call1(batch))?;
        Ok(WorldModelUpdateStats {
            dynamics_kl: stats.dynamics_kl,
            recon_loss: stats.recon_loss,
            reward_loss: stats.reward_loss,
            continue_loss: stats.continue_loss,
            grad_norm: stats.grad_norm,
        })
    }

    fn imagine_rollouts(
        &mut self,
        start_obs: &[Vec<f32>],
        horizon: usize,
    ) -> FrameworkResult<Vec<WorldImaginationRollout>> {
        let obs_arrs: Vec<Float32Array> = start_obs
            .iter()
            .map(|o| Float32Array::new(o.clone()))
            .collect();
        let raw_rollouts: Vec<WorldImaginationRolloutObj> = self
            .imagine_cb
            .with_fn(|_, f| f.call2(obs_arrs, horizon as u32))?;
        Ok(raw_rollouts
            .into_iter()
            .map(|r| WorldImaginationRollout {
                latent_states: r
                    .latent_states
                    .into_iter()
                    .map(|a| a.as_ref().to_vec())
                    .collect(),
                actions: r
                    .actions
                    .into_iter()
                    .map(|a| Action::Continuous(a.as_ref().to_vec()))
                    .collect(),
                predicted_rewards: r.predicted_rewards.as_ref().to_vec(),
                predicted_continues: r.predicted_continues.as_ref().to_vec(),
                values: r.values.as_ref().to_vec(),
                log_probs: r.log_probs.as_ref().to_vec(),
            })
            .collect())
    }

    fn update_actor_critic_imagined(
        &mut self,
        imaginations: &[WorldImaginationRollout],
        lambda_returns: &[Vec<f32>],
        advantages: &[Vec<f32>],
        learning_rate: f64,
    ) -> FrameworkResult<(f64, f64, f64)> {
        let im_objs: Vec<WorldImaginationRolloutObj> = imaginations
            .iter()
            .map(|im| WorldImaginationRolloutObj {
                latent_states: im
                    .latent_states
                    .iter()
                    .map(|s| Float32Array::new(s.clone()))
                    .collect(),
                actions: im
                    .actions
                    .iter()
                    .map(|a| Float32Array::new(action_to_f32_vec(a, false, self.action_dim)))
                    .collect(),
                predicted_rewards: Float32Array::new(im.predicted_rewards.clone()),
                predicted_continues: Float32Array::new(im.predicted_continues.clone()),
                values: Float32Array::new(im.values.clone()),
                log_probs: Float32Array::new(im.log_probs.clone()),
            })
            .collect();
        let batch = DreamerAcUpdateBatchObj {
            imaginations: im_objs,
            lambda_returns: lambda_returns
                .iter()
                .map(|r| Float32Array::new(r.clone()))
                .collect(),
            advantages: advantages
                .iter()
                .map(|a| Float32Array::new(a.clone()))
                .collect(),
            learning_rate,
        };
        let prev_gen = self.weight_gen;
        let (a_loss, c_loss, gn, next_gen) = self.update_ac_cb.with_fn(|raw_env, f| {
            let ret: JsUnknown = f.call1(batch)?;
            if ret.get_type()? != ValueType::Object {
                return Err(Error::new(
                    Status::InvalidArg,
                    "updateActorCriticImagined must return { actorLoss, criticLoss, gradNorm, weightGeneration? }",
                ));
            }
            // SAFETY: Verified JS Object.
            let obj = unsafe { JsObject::from_napi_value(raw_env, ret.raw()) }?;
            let al: f64 = obj.get_named_property("actorLoss")?;
            let cl: f64 = obj.get_named_property("criticLoss")?;
            let gn: f64 = obj.get_named_property("gradNorm")?;
            let next_gen = if obj.has_named_property("weightGeneration")? {
                let gv: JsUnknown = obj.get_named_property("weightGeneration")?;
                match gv.get_type()? {
                    ValueType::BigInt => {
                        // SAFETY: Verified BigInt.
                        unsafe { BigInt::from_napi_value(raw_env, gv.raw()) }?.get_u64().1
                    }
                    ValueType::Number => {
                        // SAFETY: Verified Number.
                        let n = unsafe { f64::from_napi_value(raw_env, gv.raw()) }?;
                        n.max(0.0) as u64
                    }
                    _ => prev_gen.saturating_add(1),
                }
            } else {
                prev_gen.saturating_add(1)
            };
            Ok((al, cl, gn, next_gen))
        })?;
        self.weight_gen = next_gen;
        Ok((a_loss, c_loss, gn))
    }

    fn act_real(&mut self, obs: &[f32]) -> FrameworkResult<(Action, f32, f32)> {
        let obs_arr = Float32Array::new(obs.to_vec());
        self.act_real_cb.with_fn(|raw_env, f| {
            let ret: JsUnknown = f.call1(obs_arr)?;
            if ret.get_type()? != ValueType::Object {
                return Err(Error::new(
                    Status::InvalidArg,
                    "actReal callback must return { action, logProb, value }",
                ));
            }
            // SAFETY: Verified JS Object.
            let obj = unsafe { JsObject::from_napi_value(raw_env, ret.raw()) }?;
            let act_val: JsUnknown = obj.get_named_property("action")?;
            let act_vec = js_unknown_to_f32_vec(raw_env, act_val)?;
            let lp: f64 = obj.get_named_property("logProb")?;
            let val: f64 = obj.get_named_property("value")?;
            Ok((Action::Continuous(act_vec), lp as f32, val as f32))
        })
    }

    fn weight_generation(&self) -> u64 {
        self.weight_gen
    }
}

// --- DifferentiableReward Adapter (ReflTrainer) ---

struct JsDifferentiableReward {
    cb: Arc<JsCallback>,
}

impl DifferentiableReward for JsDifferentiableReward {
    fn score_and_grad(
        &self,
        traj: &DenoisingTrajectory,
        pred: &[f32],
    ) -> FrameworkResult<(f32, Vec<f32>)> {
        let view = denoising_to_view(0, 0, traj);
        let pred_arr = Float32Array::new(pred.to_vec());
        self.cb.with_fn(|raw_env, f| {
            let ret: JsUnknown = f.call2(view, pred_arr)?;
            if ret.get_type()? != ValueType::Object {
                return Err(Error::new(
                    Status::InvalidArg,
                    "scoreAndGrad callback must return { reward, grad }",
                ));
            }
            // SAFETY: Verified JS Object.
            let obj = unsafe { JsObject::from_napi_value(raw_env, ret.raw()) }?;
            let reward: f64 = obj.get_named_property("reward")?;
            let grad_val: JsUnknown = obj.get_named_property("grad")?;
            let grad = js_unknown_to_f32_vec(raw_env, grad_val)?;
            Ok((reward as f32, grad))
        })
    }
}

// --- GeneratorBackend & ScoreCriticBackend Adapters (DMD / Self-Forcing / sCM) ---

struct JsGeneratorBackend {
    generate_cb: Arc<JsCallback>,
    apply_step_cb: Arc<JsCallback>,
    weight_gen: u64,
}

impl GeneratorBackend for JsGeneratorBackend {
    fn generate(
        &self,
        noise: &[f32],
        conditioning: &[f32],
        timestep: f32,
    ) -> FrameworkResult<Vec<f32>> {
        let z = Float32Array::new(noise.to_vec());
        let c = Float32Array::new(conditioning.to_vec());
        self.generate_cb.with_fn(|raw_env, f| {
            let ret: JsUnknown = f.call3(z, c, timestep as f64)?;
            js_unknown_to_f32_vec(raw_env, ret)
        })
    }

    fn apply_generator_step(
        &mut self,
        noise_batch: &[Vec<f32>],
        conditioning_batch: &[Vec<f32>],
        timesteps: &[f32],
        output_grads: &[Vec<f32>],
        learning_rate: f64,
        max_grad_norm: Option<f64>,
    ) -> FrameworkResult<f64> {
        let batch = GeneratorStepBatchObj {
            noise_batch: noise_batch
                .iter()
                .map(|v| Float32Array::new(v.clone()))
                .collect(),
            conditioning_batch: conditioning_batch
                .iter()
                .map(|v| Float32Array::new(v.clone()))
                .collect(),
            timesteps: Float32Array::new(timesteps.to_vec()),
            output_grads: output_grads
                .iter()
                .map(|v| Float32Array::new(v.clone()))
                .collect(),
            learning_rate,
            max_grad_norm,
        };
        let prev_gen = self.weight_gen;
        let (gn, next_gen) = self.apply_step_cb.with_fn(|raw_env, f| {
            let ret: JsUnknown = f.call1(batch)?;
            js_unknown_to_step_update(raw_env, ret, prev_gen)
        })?;
        self.weight_gen = next_gen;
        Ok(gn)
    }

    fn weight_generation(&self) -> u64 {
        self.weight_gen
    }
}

struct JsScoreCriticBackend {
    real_score_cb: Arc<JsCallback>,
    fake_score_cb: Arc<JsCallback>,
    update_fake_cb: Arc<JsCallback>,
    gan_logit_cb: Option<Arc<JsCallback>>,
    update_gan_cb: Option<Arc<JsCallback>>,
}

impl ScoreCriticBackend for JsScoreCriticBackend {
    fn predict_real_score(
        &self,
        noisy_x: &[f32],
        conditioning: &[f32],
        timestep: f32,
    ) -> FrameworkResult<Vec<f32>> {
        let x = Float32Array::new(noisy_x.to_vec());
        let c = Float32Array::new(conditioning.to_vec());
        self.real_score_cb.with_fn(|raw_env, f| {
            let ret: JsUnknown = f.call3(x, c, timestep as f64)?;
            js_unknown_to_f32_vec(raw_env, ret)
        })
    }

    fn predict_fake_score(
        &self,
        noisy_x: &[f32],
        conditioning: &[f32],
        timestep: f32,
    ) -> FrameworkResult<Vec<f32>> {
        let x = Float32Array::new(noisy_x.to_vec());
        let c = Float32Array::new(conditioning.to_vec());
        self.fake_score_cb.with_fn(|raw_env, f| {
            let ret: JsUnknown = f.call3(x, c, timestep as f64)?;
            js_unknown_to_f32_vec(raw_env, ret)
        })
    }

    fn update_fake_score(
        &mut self,
        noisy_batch: &[Vec<f32>],
        conditioning_batch: &[Vec<f32>],
        timesteps: &[f32],
        targets: &[Vec<f32>],
        learning_rate: f64,
    ) -> FrameworkResult<f64> {
        let batch = ScoreCriticUpdateBatchObj {
            noisy_batch: noisy_batch
                .iter()
                .map(|v| Float32Array::new(v.clone()))
                .collect(),
            conditioning_batch: conditioning_batch
                .iter()
                .map(|v| Float32Array::new(v.clone()))
                .collect(),
            timesteps: Float32Array::new(timesteps.to_vec()),
            targets: targets
                .iter()
                .map(|v| Float32Array::new(v.clone()))
                .collect(),
            learning_rate,
        };
        self.update_fake_cb.with_fn(|_, f| f.call1(batch))
    }

    fn gan_logit(
        &self,
        noisy_x: &[f32],
        conditioning: &[f32],
        timestep: f32,
    ) -> FrameworkResult<Option<f32>> {
        let Some(cb) = &self.gan_logit_cb else {
            return Ok(None);
        };
        let x = Float32Array::new(noisy_x.to_vec());
        let c = Float32Array::new(conditioning.to_vec());
        cb.with_fn(|raw_env, f| {
            let ret: JsUnknown = f.call3(x, c, timestep as f64)?;
            match ret.get_type()? {
                ValueType::Null | ValueType::Undefined => Ok(None),
                ValueType::Number => {
                    // SAFETY: Verified Number.
                    let v = unsafe { f64::from_napi_value(raw_env, ret.raw()) }?;
                    Ok(Some(v as f32))
                }
                _ => Err(Error::new(
                    Status::InvalidArg,
                    "ganLogit callback must return number | null | undefined",
                )),
            }
        })
    }

    fn update_gan_critic(
        &mut self,
        real_noisy: &[Vec<f32>],
        fake_noisy: &[Vec<f32>],
        conditioning: &[Vec<f32>],
        timesteps: &[f32],
        learning_rate: f64,
    ) -> FrameworkResult<f64> {
        let Some(cb) = &self.update_gan_cb else {
            return Ok(0.0);
        };
        let batch = GanCriticUpdateBatchObj {
            real_noisy: real_noisy
                .iter()
                .map(|v| Float32Array::new(v.clone()))
                .collect(),
            fake_noisy: fake_noisy
                .iter()
                .map(|v| Float32Array::new(v.clone()))
                .collect(),
            conditioning: conditioning
                .iter()
                .map(|v| Float32Array::new(v.clone()))
                .collect(),
            timesteps: Float32Array::new(timesteps.to_vec()),
            learning_rate,
        };
        cb.with_fn(|_, f| f.call1(batch))
    }
}

// ============================================================================
// 6. All 20 Real Live Callback-Bridged N-API Trainers
// ============================================================================

// --- 1. NativeGrpoTrainer ---

#[napi]
pub struct NativeGrpoTrainer {
    inner: Option<GrpoTrainer<JsPolicyBackend>>,
    callbacks: Vec<Arc<JsCallback>>,
    step_count: u32,
}

#[napi]
impl NativeGrpoTrainer {
    #[napi(constructor)]
    pub fn new(
        env: Env,
        callbacks: JsObject,
        config: Option<GrpoTrainerConfigObj>,
    ) -> Result<Self> {
        let cfg = config.unwrap_or_default();
        let mut reg = CallbackCollector::new();
        let gen_cb = reg.require(env, &callbacks, "generate")?;
        let score_cb = reg.require(env, &callbacks, "score")?;
        let lp_cb = reg.require(env, &callbacks, "computeLogProbs")?;
        let step_cb = reg.require(env, &callbacks, "applyStep")?;
        let ref_cb = reg.optional(env, &callbacks, "refLogProbs")?;

        let train = make_train_config(
            cfg.learning_rate,
            cfg.max_grad_norm,
            cfg.seed,
            cfg.weight_sync_every,
        );
        let has_sync = train.weight_sync_every.is_some();
        let rust_cfg = GrpoConfig {
            train,
            group_size: cfg.group_size.unwrap_or(4) as usize,
            ppo_epochs: cfg.ppo_epochs.unwrap_or(1) as usize,
            clip_low: cfg.clip_low.unwrap_or(0.2),
            clip_high: cfg.clip_high.unwrap_or(0.2),
            kl_beta: cfg.kl_beta.unwrap_or(0.04),
            kl_estimator: parse_kl_kind(cfg.kl_kind.as_deref())?,
            advantage_kind: parse_adv_kind(cfg.advantage_kind.as_deref())?,
        };
        let policy = JsPolicyBackend {
            domain: SampleDomain::Token,
            compute_log_probs_cb: Some(lp_cb),
            compute_values_cb: None,
            apply_step_cb: step_cb,
            weight_gen: 0,
        };
        let rollout = Arc::new(JsRolloutBackend {
            domain: SampleDomain::Token,
            cb: gen_cb,
        });
        let reward_fn = Arc::new(JsRewardFn {
            domain: SampleDomain::Token,
            cb: score_cb,
        });
        let mut trainer = run_trainer_op(env, || GrpoTrainer::new(rust_cfg, policy, rollout, reward_fn))?;
        if let Some(rcb) = ref_cb {
            trainer = trainer.with_ref_policy(Arc::new(JsReferencePolicy {
                domain: SampleDomain::Token,
                cb: rcb,
            }));
        } else if cfg.use_cached_ref.unwrap_or(false) {
            trainer = trainer.with_ref_policy(Arc::new(CachedRefPolicy));
        }
        if has_sync {
            trainer = trainer.with_weight_sync(Arc::new(NoOpWeightSync));
        }
        Ok(Self {
            inner: Some(trainer),
            callbacks: reg.finish(),
            step_count: 0,
        })
    }

    #[napi]
    pub fn step(&mut self, env: Env, prompts: Vec<RolloutPromptObj>) -> Result<RlStepSummaryObj> {
        let trainer = self
            .inner
            .as_mut()
            .ok_or_else(|| Error::from_reason("GrpoTrainer has already been disposed"))?;
        let rust_prompts: Vec<RolloutPrompt> = prompts.into_iter().map(RolloutPromptObj::into_rust).collect();
        let summary = run_trainer_op(env, || trainer.train_step(&rust_prompts))?;
        self.step_count = summary.step as u32;
        Ok(to_step_summary_obj(summary))
    }

    #[napi(getter)]
    pub fn step_count(&self) -> u32 {
        self.step_count
    }

    #[napi(getter)]
    pub fn is_disposed(&self) -> bool {
        self.inner.is_none()
    }

    #[napi]
    pub fn dispose(&mut self, env: Env) {
        self.inner = None;
        dispose_callbacks(&self.callbacks, env);
    }
}

// --- 2. NativePpoTrainer ---

#[napi]
pub struct NativePpoTrainer {
    inner: Option<PpoTrainer<JsPolicyBackend>>,
    callbacks: Vec<Arc<JsCallback>>,
    step_count: u32,
}

#[napi]
impl NativePpoTrainer {
    #[napi(constructor)]
    pub fn new(
        env: Env,
        callbacks: JsObject,
        config: Option<PpoTrainerConfigObj>,
    ) -> Result<Self> {
        let cfg = config.unwrap_or_default();
        let mut reg = CallbackCollector::new();
        let gen_cb = reg.require(env, &callbacks, "generate")?;
        let score_cb = reg.require(env, &callbacks, "score")?;
        let lp_cb = reg.require(env, &callbacks, "computeLogProbs")?;
        let val_cb = reg.optional(env, &callbacks, "computeValues")?;
        let step_cb = reg.require(env, &callbacks, "applyStep")?;
        let ref_cb = reg.optional(env, &callbacks, "refLogProbs")?;

        let train = make_train_config(
            cfg.learning_rate,
            cfg.max_grad_norm,
            cfg.seed,
            cfg.weight_sync_every,
        );
        let has_sync = train.weight_sync_every.is_some();
        let rust_cfg = PpoConfig {
            train,
            ppo_epochs: cfg.ppo_epochs.unwrap_or(2) as usize,
            gamma: cfg.gamma.unwrap_or(1.0),
            gae_lambda: cfg.gae_lambda.unwrap_or(0.95),
            clip_range: cfg.clip_range.unwrap_or(0.2),
            vf_coef: cfg.vf_coef.unwrap_or(0.5),
            entropy_coef: cfg.entropy_coef.unwrap_or(0.01),
            kl_coef: cfg.kl_coef.unwrap_or(0.05),
            kl_estimator: parse_kl_kind(cfg.kl_kind.as_deref())?,
        };
        let policy = JsPolicyBackend {
            domain: SampleDomain::Token,
            compute_log_probs_cb: Some(lp_cb),
            compute_values_cb: val_cb,
            apply_step_cb: step_cb,
            weight_gen: 0,
        };
        let rollout = Arc::new(JsRolloutBackend {
            domain: SampleDomain::Token,
            cb: gen_cb,
        });
        let reward_fn = Arc::new(JsRewardFn {
            domain: SampleDomain::Token,
            cb: score_cb,
        });
        let mut trainer = run_trainer_op(env, || PpoTrainer::new(rust_cfg, policy, rollout, reward_fn))?;
        if let Some(rcb) = ref_cb {
            trainer = trainer.with_ref_policy(Arc::new(JsReferencePolicy {
                domain: SampleDomain::Token,
                cb: rcb,
            }));
        } else if cfg.use_cached_ref.unwrap_or(false) {
            trainer = trainer.with_ref_policy(Arc::new(CachedRefPolicy));
        }
        if has_sync {
            trainer = trainer.with_weight_sync(Arc::new(NoOpWeightSync));
        }
        Ok(Self {
            inner: Some(trainer),
            callbacks: reg.finish(),
            step_count: 0,
        })
    }

    #[napi]
    pub fn step(&mut self, env: Env, prompts: Vec<RolloutPromptObj>) -> Result<RlStepSummaryObj> {
        let trainer = self
            .inner
            .as_mut()
            .ok_or_else(|| Error::from_reason("PpoTrainer has already been disposed"))?;
        let rust_prompts: Vec<RolloutPrompt> = prompts.into_iter().map(RolloutPromptObj::into_rust).collect();
        let summary = run_trainer_op(env, || trainer.train_step(&rust_prompts))?;
        self.step_count = summary.step as u32;
        Ok(to_step_summary_obj(summary))
    }

    #[napi(getter)]
    pub fn step_count(&self) -> u32 {
        self.step_count
    }

    #[napi(getter)]
    pub fn is_disposed(&self) -> bool {
        self.inner.is_none()
    }

    #[napi]
    pub fn dispose(&mut self, env: Env) {
        self.inner = None;
        dispose_callbacks(&self.callbacks, env);
    }
}

// --- 3. NativeDpoTrainer ---

#[napi]
pub struct NativeDpoTrainer {
    inner: Option<DpoTrainer<JsPolicyBackend>>,
    callbacks: Vec<Arc<JsCallback>>,
    step_count: u32,
}

#[napi]
impl NativeDpoTrainer {
    #[napi(constructor)]
    pub fn new(
        env: Env,
        callbacks: JsObject,
        config: Option<DpoTrainerConfigObj>,
    ) -> Result<Self> {
        let cfg = config.unwrap_or_default();
        let mut reg = CallbackCollector::new();
        let lp_cb = reg.require(env, &callbacks, "computeLogProbs")?;
        let step_cb = reg.require(env, &callbacks, "applyStep")?;
        let ref_cb = reg.optional(env, &callbacks, "refLogProbs")?;

        let algorithm = match cfg
            .algorithm
            .as_deref()
            .unwrap_or("sigmoid")
            .to_ascii_lowercase()
            .as_str()
        {
            "sigmoid" | "dpo" => PreferenceAlgorithm::Dpo(DpoLossKind::Sigmoid),
            "ipo" => PreferenceAlgorithm::Dpo(DpoLossKind::Ipo),
            "cdpo" => PreferenceAlgorithm::Dpo(DpoLossKind::Cdpo {
                label_smoothing: cfg.label_smoothing.unwrap_or(0.0),
            }),
            "simpo" => PreferenceAlgorithm::Dpo(DpoLossKind::SimPo {
                gamma: cfg.simpo_gamma.unwrap_or(0.5),
            }),
            "orpo" => PreferenceAlgorithm::Orpo {
                lambda: cfg.orpo_lambda.unwrap_or(0.1),
            },
            "kto" => PreferenceAlgorithm::Kto {
                desirable_weight: cfg.kto_desirable_weight.unwrap_or(1.0),
                undesirable_weight: cfg.kto_undesirable_weight.unwrap_or(1.0),
            },
            other => {
                return Err(Error::new(
                    Status::InvalidArg,
                    format!("unknown DPO algorithm '{other}'"),
                ))
            }
        };

        let rust_cfg = DpoConfig {
            train: make_train_config(cfg.learning_rate, cfg.max_grad_norm, cfg.seed, None),
            beta: cfg.beta.unwrap_or(0.1),
            algorithm,
            length_normalize: cfg.length_normalize.unwrap_or(false),
        };
        let policy = JsPolicyBackend {
            domain: SampleDomain::Token,
            compute_log_probs_cb: Some(lp_cb),
            compute_values_cb: None,
            apply_step_cb: step_cb,
            weight_gen: 0,
        };
        let ref_policy: Option<Arc<dyn ReferencePolicy>> = if let Some(rcb) = ref_cb {
            Some(Arc::new(JsReferencePolicy {
                domain: SampleDomain::Token,
                cb: rcb,
            }))
        } else if cfg.use_cached_ref.unwrap_or(false) {
            Some(Arc::new(CachedRefPolicy))
        } else {
            None
        };
        let trainer = run_trainer_op(env, || DpoTrainer::new(rust_cfg, policy, ref_policy))?;
        Ok(Self {
            inner: Some(trainer),
            callbacks: reg.finish(),
            step_count: 0,
        })
    }

    #[napi]
    pub fn step(
        &mut self,
        env: Env,
        pairs: Vec<TokenPreferencePairObj>,
    ) -> Result<RlStepSummaryObj> {
        let trainer = self
            .inner
            .as_mut()
            .ok_or_else(|| Error::from_reason("DpoTrainer has already been disposed"))?;
        let rust_pairs: Vec<PreferencePair<TokenRollout>> = pairs
            .into_iter()
            .map(|p| PreferencePair {
                prompt_id: p.prompt_id.get_u64().1,
                chosen: p.chosen.into_rust(),
                rejected: p.rejected.into_rust(),
            })
            .collect();
        let summary = run_trainer_op(env, || trainer.train_step(&rust_pairs))?;
        self.step_count = summary.step as u32;
        Ok(to_step_summary_obj(summary))
    }

    #[napi]
    pub fn step_kto(
        &mut self,
        env: Env,
        batch: Vec<TokenKtoSampleObj>,
    ) -> Result<RlStepSummaryObj> {
        let trainer = self
            .inner
            .as_mut()
            .ok_or_else(|| Error::from_reason("DpoTrainer has already been disposed"))?;
        let rust_batch: Vec<KtoSample<TokenRollout>> = batch
            .into_iter()
            .map(|s| KtoSample {
                prompt_id: s.prompt_id.get_u64().1,
                sample: s.sample.into_rust(),
                desirable: s.desirable,
            })
            .collect();
        let summary = run_trainer_op(env, || trainer.train_kto_step(&rust_batch))?;
        self.step_count = summary.step as u32;
        Ok(to_step_summary_obj(summary))
    }

    #[napi(getter)]
    pub fn step_count(&self) -> u32 {
        self.step_count
    }

    #[napi(getter)]
    pub fn is_disposed(&self) -> bool {
        self.inner.is_none()
    }

    #[napi]
    pub fn dispose(&mut self, env: Env) {
        self.inner = None;
        dispose_callbacks(&self.callbacks, env);
    }
}

// --- 4. NativeSftTrainer ---

#[napi]
pub struct NativeSftTrainer {
    inner: Option<SftTrainer<JsPolicyBackend>>,
    callbacks: Vec<Arc<JsCallback>>,
    step_count: u32,
}

#[napi]
impl NativeSftTrainer {
    #[napi(constructor)]
    pub fn new(
        env: Env,
        callbacks: JsObject,
        config: Option<SftTrainerConfigObj>,
    ) -> Result<Self> {
        let cfg = config.unwrap_or_default();
        let mut reg = CallbackCollector::new();
        let lp_cb = reg.require(env, &callbacks, "computeLogProbs")?;
        let step_cb = reg.require(env, &callbacks, "applyStep")?;

        let rust_cfg = SftConfig {
            train: make_train_config(cfg.learning_rate, cfg.max_grad_norm, cfg.seed, None),
            completion_only: cfg.completion_only.unwrap_or(true),
        };
        let policy = JsPolicyBackend {
            domain: SampleDomain::Token,
            compute_log_probs_cb: Some(lp_cb),
            compute_values_cb: None,
            apply_step_cb: step_cb,
            weight_gen: 0,
        };
        let trainer = run_trainer_op(env, || SftTrainer::new(rust_cfg, policy))?;
        Ok(Self {
            inner: Some(trainer),
            callbacks: reg.finish(),
            step_count: 0,
        })
    }

    #[napi]
    pub fn step(&mut self, env: Env, batch: Vec<SftSampleObj>) -> Result<RlStepSummaryObj> {
        let trainer = self
            .inner
            .as_mut()
            .ok_or_else(|| Error::from_reason("SftTrainer has already been disposed"))?;
        let rust_batch: Vec<SftSample> = batch
            .into_iter()
            .map(|s| SftSample {
                input_ids: s.input_ids,
                target_ids: s.target_ids,
                loss_mask: s.loss_mask,
            })
            .collect();
        let summary = run_trainer_op(env, || trainer.train_step(&rust_batch))?;
        self.step_count = summary.step as u32;
        Ok(to_step_summary_obj(summary))
    }

    #[napi(getter)]
    pub fn step_count(&self) -> u32 {
        self.step_count
    }

    #[napi(getter)]
    pub fn is_disposed(&self) -> bool {
        self.inner.is_none()
    }

    #[napi]
    pub fn dispose(&mut self, env: Env) {
        self.inner = None;
        dispose_callbacks(&self.callbacks, env);
    }
}

// --- 5. NativeOpdTrainer ---

#[napi]
pub struct NativeOpdTrainer {
    inner: Option<OpdTrainer<JsPolicyBackend>>,
    callbacks: Vec<Arc<JsCallback>>,
    step_count: u32,
}

#[napi]
impl NativeOpdTrainer {
    #[napi(constructor)]
    pub fn new(
        env: Env,
        callbacks: JsObject,
        config: Option<OpdTrainerConfigObj>,
    ) -> Result<Self> {
        let cfg = config.unwrap_or_default();
        let mut reg = CallbackCollector::new();
        let gen_cb = reg.require(env, &callbacks, "generate")?;
        let lp_cb = reg.require(env, &callbacks, "computeLogProbs")?;
        let teacher_cb = reg.require(env, &callbacks, "teacherLogProbs")?;
        let step_cb = reg.require(env, &callbacks, "applyStep")?;
        let score_cb = reg.optional(env, &callbacks, "score")?;

        let train = make_train_config(
            cfg.learning_rate,
            cfg.max_grad_norm,
            cfg.seed,
            cfg.weight_sync_every,
        );
        let has_sync = train.weight_sync_every.is_some();
        let rust_cfg = OpdConfig {
            train,
            group_size: cfg.group_size.unwrap_or(2) as usize,
            divergence: parse_opd_kind(cfg.divergence.as_deref(), cfg.jsd_beta, cfg.skew_alpha)?,
            distill_weight: cfg.distill_weight.unwrap_or(1.0),
            rl_weight: cfg.rl_weight.unwrap_or(0.0),
            clip_range: cfg.clip_range.unwrap_or(0.2),
        };
        let student = JsPolicyBackend {
            domain: SampleDomain::Token,
            compute_log_probs_cb: Some(lp_cb),
            compute_values_cb: None,
            apply_step_cb: step_cb,
            weight_gen: 0,
        };
        let rollout = Arc::new(JsRolloutBackend {
            domain: SampleDomain::Token,
            cb: gen_cb,
        });
        let teacher = Arc::new(JsTeacherPolicy {
            domain: SampleDomain::Token,
            cb: teacher_cb,
        });
        let mut trainer = run_trainer_op(env, || OpdTrainer::new(rust_cfg, student, rollout, teacher))?;
        if let Some(scb) = score_cb {
            trainer = trainer.with_reward_fn(Arc::new(JsRewardFn {
                domain: SampleDomain::Token,
                cb: scb,
            }));
        }
        if has_sync {
            trainer = trainer.with_weight_sync(Arc::new(NoOpWeightSync));
        }
        Ok(Self {
            inner: Some(trainer),
            callbacks: reg.finish(),
            step_count: 0,
        })
    }

    #[napi]
    pub fn step(&mut self, env: Env, prompts: Vec<RolloutPromptObj>) -> Result<RlStepSummaryObj> {
        let trainer = self
            .inner
            .as_mut()
            .ok_or_else(|| Error::from_reason("OpdTrainer has already been disposed"))?;
        let rust_prompts: Vec<RolloutPrompt> = prompts.into_iter().map(RolloutPromptObj::into_rust).collect();
        let summary = run_trainer_op(env, || trainer.train_step(&rust_prompts))?;
        self.step_count = summary.step as u32;
        Ok(to_step_summary_obj(summary))
    }

    #[napi(getter)]
    pub fn step_count(&self) -> u32 {
        self.step_count
    }

    #[napi(getter)]
    pub fn is_disposed(&self) -> bool {
        self.inner.is_none()
    }

    #[napi]
    pub fn dispose(&mut self, env: Env) {
        self.inner = None;
        dispose_callbacks(&self.callbacks, env);
    }
}

// --- 6. NativeRewardTrainer ---

#[napi]
pub struct NativeRewardTrainer {
    inner: Option<RewardTrainer<JsPolicyBackend>>,
    callbacks: Vec<Arc<JsCallback>>,
    step_count: u32,
}

#[napi]
impl NativeRewardTrainer {
    #[napi(constructor)]
    pub fn new(
        env: Env,
        callbacks: JsObject,
        config: Option<RewardTrainerConfigObj>,
    ) -> Result<Self> {
        let cfg = config.unwrap_or_default();
        let mut reg = CallbackCollector::new();
        let lp_cb = reg.optional(env, &callbacks, "computeLogProbs")?;
        let val_cb = reg.optional(env, &callbacks, "computeValues")?;
        if lp_cb.is_none() && val_cb.is_none() {
            return Err(Error::new(
                Status::InvalidArg,
                "RewardTrainer requires at least one of 'computeValues' or 'computeLogProbs'",
            ));
        }
        let step_cb = reg.require(env, &callbacks, "applyStep")?;

        let rust_cfg = RewardConfig {
            train: make_train_config(cfg.learning_rate, cfg.max_grad_norm, cfg.seed, None),
            margin: cfg.margin.unwrap_or(0.0),
        };
        let model = JsPolicyBackend {
            domain: SampleDomain::Token,
            compute_log_probs_cb: lp_cb,
            compute_values_cb: val_cb,
            apply_step_cb: step_cb,
            weight_gen: 0,
        };
        let trainer = run_trainer_op(env, || RewardTrainer::new(rust_cfg, model))?;
        Ok(Self {
            inner: Some(trainer),
            callbacks: reg.finish(),
            step_count: 0,
        })
    }

    #[napi]
    pub fn step(
        &mut self,
        env: Env,
        pairs: Vec<TokenPreferencePairObj>,
    ) -> Result<RlStepSummaryObj> {
        let trainer = self
            .inner
            .as_mut()
            .ok_or_else(|| Error::from_reason("RewardTrainer has already been disposed"))?;
        let rust_pairs: Vec<PreferencePair<TokenRollout>> = pairs
            .into_iter()
            .map(|p| PreferencePair {
                prompt_id: p.prompt_id.get_u64().1,
                chosen: p.chosen.into_rust(),
                rejected: p.rejected.into_rust(),
            })
            .collect();
        let summary = run_trainer_op(env, || trainer.train_step(&rust_pairs))?;
        self.step_count = summary.step as u32;
        Ok(to_step_summary_obj(summary))
    }

    #[napi(getter)]
    pub fn step_count(&self) -> u32 {
        self.step_count
    }

    #[napi(getter)]
    pub fn is_disposed(&self) -> bool {
        self.inner.is_none()
    }

    #[napi]
    pub fn dispose(&mut self, env: Env) {
        self.inner = None;
        dispose_callbacks(&self.callbacks, env);
    }
}

// --- 7. NativeEnvPpoTrainer ---

#[napi]
pub struct NativeEnvPpoTrainer {
    inner: Option<EnvPpoTrainer<JsControlActorCritic, SyncVecEnv>>,
    callbacks: Vec<Arc<JsCallback>>,
    step_count: u32,
}

#[napi]
impl NativeEnvPpoTrainer {
    #[napi(constructor)]
    pub fn new(
        env: Env,
        callbacks: JsObject,
        config: Option<EnvPpoTrainerConfigObj>,
    ) -> Result<Self> {
        let cfg = config.unwrap_or_default();
        let mut reg = CallbackCollector::new();
        let env_reset_cb = reg.require(env, &callbacks, "envReset")?;
        let env_step_cb = reg.require(env, &callbacks, "envStep")?;
        let act_cb = reg.require(env, &callbacks, "act")?;
        let value_cb = reg.require(env, &callbacks, "value")?;
        let eval_cb = reg.require(env, &callbacks, "evaluate")?;
        let update_cb = reg.require(env, &callbacks, "update")?;

        let obs_dim = cfg.obs_dim.unwrap_or(4).max(1) as usize;
        let action_dim = cfg.action_dim.unwrap_or(2).max(1) as usize;
        let is_discrete = cfg.is_discrete.unwrap_or(false);
        let num_envs = cfg.num_envs.unwrap_or(2).max(1);

        let mut envs: Vec<Box<dyn RlEnv>> = Vec::with_capacity(num_envs as usize);
        for i in 0..num_envs {
            envs.push(Box::new(JsIndexedEnv {
                env_idx: i,
                obs_dim,
                action_dim,
                is_discrete,
                reset_cb: Arc::clone(&env_reset_cb),
                step_cb: Arc::clone(&env_step_cb),
            }));
        }
        let vec_env = SyncVecEnv::new(envs).map_err(|e| Error::new(Status::InvalidArg, e.to_string()))?;

        let rust_cfg = EnvPpoConfig {
            train: make_train_config(cfg.learning_rate, cfg.max_grad_norm, cfg.seed, None),
            rollout_steps: cfg.rollout_steps.unwrap_or(8) as usize,
            ppo_epochs: cfg.ppo_epochs.unwrap_or(2) as usize,
            gamma: cfg.gamma.unwrap_or(0.99),
            gae_lambda: cfg.gae_lambda.unwrap_or(0.95),
            clip_range: cfg.clip_range.unwrap_or(0.2),
            vf_coef: cfg.vf_coef.unwrap_or(0.5),
            entropy_coef: cfg.entropy_coef.unwrap_or(0.01),
        };
        let agent = JsControlActorCritic {
            action_dim,
            is_discrete,
            act_cb,
            value_cb,
            eval_cb,
            update_cb,
            weight_gen: 0,
        };
        let trainer = run_trainer_op(env, || EnvPpoTrainer::new(rust_cfg, agent, vec_env))?;
        Ok(Self {
            inner: Some(trainer),
            callbacks: reg.finish(),
            step_count: 0,
        })
    }

    #[napi]
    pub fn step(&mut self, env: Env) -> Result<RlStepSummaryObj> {
        let trainer = self
            .inner
            .as_mut()
            .ok_or_else(|| Error::from_reason("EnvPpoTrainer has already been disposed"))?;
        let summary = run_trainer_op(env, || trainer.train_step())?;
        self.step_count = summary.step as u32;
        Ok(to_step_summary_obj(summary))
    }

    #[napi(getter)]
    pub fn env_steps_total(&self) -> Result<u32> {
        let trainer = self
            .inner
            .as_ref()
            .ok_or_else(|| Error::from_reason("EnvPpoTrainer has already been disposed"))?;
        Ok(trainer.env_steps_total() as u32)
    }

    #[napi(getter)]
    pub fn step_count(&self) -> u32 {
        self.step_count
    }

    #[napi(getter)]
    pub fn is_disposed(&self) -> bool {
        self.inner.is_none()
    }

    #[napi]
    pub fn dispose(&mut self, env: Env) {
        self.inner = None;
        dispose_callbacks(&self.callbacks, env);
    }
}

// --- 8. NativeSacTrainer ---

#[napi]
pub struct NativeSacTrainer {
    inner: Option<SacTrainer<JsSacAgentBackend, JsSingleContinuousEnv, JsReplayBuffer>>,
    callbacks: Vec<Arc<JsCallback>>,
    step_count: u32,
}

#[napi]
impl NativeSacTrainer {
    #[napi(constructor)]
    pub fn new(
        env: Env,
        callbacks: JsObject,
        config: Option<SacTrainerConfigObj>,
    ) -> Result<Self> {
        let cfg = config.unwrap_or_default();
        let mut reg = CallbackCollector::new();
        let env_reset_cb = reg.require(env, &callbacks, "envReset")?;
        let env_step_cb = reg.require(env, &callbacks, "envStep")?;
        let sample_cb = reg.require(env, &callbacks, "sampleAction")?;
        let eval_q_cb = reg.require(env, &callbacks, "evalQPair")?;
        let eval_target_q_cb = reg.require(env, &callbacks, "evalTargetQPair")?;
        let update_critics_cb = reg.require(env, &callbacks, "updateCritics")?;
        let update_actor_cb = reg.require(env, &callbacks, "updateActor")?;
        let soft_update_cb = reg.require(env, &callbacks, "softUpdateTargets")?;

        let obs_dim = cfg.obs_dim.unwrap_or(4).max(1) as usize;
        let action_dim = cfg.action_dim.unwrap_or(2).max(1) as usize;
        let train = make_train_config(cfg.learning_rate, cfg.max_grad_norm, cfg.seed, None);
        let replay = JsReplayBuffer::from_params(
            cfg.replay_capacity,
            cfg.use_prioritized_replay,
            cfg.per_alpha,
            cfg.per_beta,
            train.seed,
        )?;
        let rust_cfg = SacConfig {
            train,
            gamma: cfg.gamma.unwrap_or(0.99),
            tau: cfg.tau.unwrap_or(0.005),
            batch_size: cfg.batch_size.unwrap_or(8) as usize,
            learning_starts: cfg.learning_starts.unwrap_or(8) as usize,
            initial_alpha: cfg.initial_alpha.unwrap_or(0.2),
            auto_alpha: cfg.auto_alpha.unwrap_or(true),
            target_entropy: cfg.target_entropy.unwrap_or(-(action_dim as f64)),
            alpha_lr: cfg.alpha_lr.unwrap_or(3e-4),
        };
        let agent = JsSacAgentBackend {
            sample_cb,
            eval_q_cb,
            eval_target_q_cb,
            update_critics_cb,
            update_actor_cb,
            soft_update_cb,
            weight_gen: 0,
        };
        let rl_env = JsSingleContinuousEnv {
            obs_dim,
            action_dim,
            reset_cb: env_reset_cb,
            step_cb: env_step_cb,
        };
        let trainer = run_trainer_op(env, || SacTrainer::new(rust_cfg, agent, rl_env, replay))?;
        Ok(Self {
            inner: Some(trainer),
            callbacks: reg.finish(),
            step_count: 0,
        })
    }

    #[napi]
    pub fn step(&mut self, env: Env, collect_steps: Option<u32>) -> Result<RlStepSummaryObj> {
        let trainer = self
            .inner
            .as_mut()
            .ok_or_else(|| Error::from_reason("SacTrainer has already been disposed"))?;
        let cs = collect_steps.unwrap_or(1) as usize;
        let summary = run_trainer_op(env, || trainer.train_step(cs))?;
        self.step_count = summary.step as u32;
        Ok(to_step_summary_obj(summary))
    }

    #[napi(getter)]
    pub fn alpha(&self) -> Result<f64> {
        Ok(self
            .inner
            .as_ref()
            .ok_or_else(|| Error::from_reason("SacTrainer has already been disposed"))?
            .alpha())
    }

    #[napi(getter)]
    pub fn replay_len(&self) -> Result<u32> {
        Ok(self
            .inner
            .as_ref()
            .ok_or_else(|| Error::from_reason("SacTrainer has already been disposed"))?
            .replay_len() as u32)
    }

    #[napi(getter)]
    pub fn step_count(&self) -> u32 {
        self.step_count
    }

    #[napi(getter)]
    pub fn is_disposed(&self) -> bool {
        self.inner.is_none()
    }

    #[napi]
    pub fn dispose(&mut self, env: Env) {
        self.inner = None;
        dispose_callbacks(&self.callbacks, env);
    }
}

// --- 9. NativeDqnTrainer ---

#[napi]
pub struct NativeDqnTrainer {
    inner: Option<DqnTrainer<JsDqnAgentBackend, JsSingleDiscreteEnv, JsReplayBuffer>>,
    callbacks: Vec<Arc<JsCallback>>,
    step_count: u32,
}

#[napi]
impl NativeDqnTrainer {
    #[napi(constructor)]
    pub fn new(
        env: Env,
        callbacks: JsObject,
        config: Option<DqnTrainerConfigObj>,
    ) -> Result<Self> {
        let cfg = config.unwrap_or_default();
        let mut reg = CallbackCollector::new();
        let env_reset_cb = reg.require(env, &callbacks, "envReset")?;
        let env_step_cb = reg.require(env, &callbacks, "envStep")?;
        let q_values_cb = reg.require(env, &callbacks, "qValues")?;
        let target_q_values_cb = reg.require(env, &callbacks, "targetQValues")?;
        let update_q_cb = reg.require(env, &callbacks, "updateQNetwork")?;
        let sync_target_cb = reg.require(env, &callbacks, "syncTargetNetwork")?;

        let obs_dim = cfg.obs_dim.unwrap_or(4).max(1) as usize;
        let num_actions = cfg.num_actions.unwrap_or(3).max(1) as usize;
        let train = make_train_config(cfg.learning_rate, cfg.max_grad_norm, cfg.seed, None);
        let replay = JsReplayBuffer::from_params(
            cfg.replay_capacity,
            cfg.use_prioritized_replay,
            cfg.per_alpha,
            cfg.per_beta,
            train.seed,
        )?;
        let rust_cfg = DqnConfig {
            train,
            gamma: cfg.gamma.unwrap_or(0.99),
            batch_size: cfg.batch_size.unwrap_or(8) as usize,
            learning_starts: cfg.learning_starts.unwrap_or(8) as usize,
            target_update_every: cfg.target_update_every.unwrap_or(2) as usize,
            target_tau: cfg.target_tau.unwrap_or(1.0),
            huber_delta: cfg.huber_delta.unwrap_or(1.0),
            eps_start: cfg.eps_start.unwrap_or(1.0),
            eps_end: cfg.eps_end.unwrap_or(0.05),
            eps_decay_steps: cfg.eps_decay_steps.unwrap_or(100) as usize,
        };
        let agent = JsDqnAgentBackend {
            q_values_cb,
            target_q_values_cb,
            update_q_cb,
            sync_target_cb,
            weight_gen: 0,
        };
        let rl_env = JsSingleDiscreteEnv {
            obs_dim,
            num_actions,
            reset_cb: env_reset_cb,
            step_cb: env_step_cb,
        };
        let trainer = run_trainer_op(env, || DqnTrainer::new(rust_cfg, agent, rl_env, replay))?;
        Ok(Self {
            inner: Some(trainer),
            callbacks: reg.finish(),
            step_count: 0,
        })
    }

    #[napi]
    pub fn step(&mut self, env: Env, collect_steps: Option<u32>) -> Result<RlStepSummaryObj> {
        let trainer = self
            .inner
            .as_mut()
            .ok_or_else(|| Error::from_reason("DqnTrainer has already been disposed"))?;
        let cs = collect_steps.unwrap_or(1) as usize;
        let summary = run_trainer_op(env, || trainer.train_step(cs))?;
        self.step_count = summary.step as u32;
        Ok(to_step_summary_obj(summary))
    }

    #[napi(getter)]
    pub fn epsilon(&self) -> Result<f64> {
        Ok(self
            .inner
            .as_ref()
            .ok_or_else(|| Error::from_reason("DqnTrainer has already been disposed"))?
            .epsilon())
    }

    #[napi(getter)]
    pub fn step_count(&self) -> u32 {
        self.step_count
    }

    #[napi(getter)]
    pub fn is_disposed(&self) -> bool {
        self.inner.is_none()
    }

    #[napi]
    pub fn dispose(&mut self, env: Env) {
        self.inner = None;
        dispose_callbacks(&self.callbacks, env);
    }
}

// --- 10. NativeDreamerTrainer ---

#[napi]
pub struct NativeDreamerTrainer {
    inner: Option<DreamerTrainer<JsWorldModelBackend, JsSingleContinuousEnv, JsReplayBuffer>>,
    callbacks: Vec<Arc<JsCallback>>,
    step_count: u32,
}

#[napi]
impl NativeDreamerTrainer {
    #[napi(constructor)]
    pub fn new(
        env: Env,
        callbacks: JsObject,
        config: Option<DreamerTrainerConfigObj>,
    ) -> Result<Self> {
        let cfg = config.unwrap_or_default();
        let mut reg = CallbackCollector::new();
        let env_reset_cb = reg.require(env, &callbacks, "envReset")?;
        let env_step_cb = reg.require(env, &callbacks, "envStep")?;
        let act_real_cb = reg.require(env, &callbacks, "actReal")?;
        let update_wm_cb = reg.require(env, &callbacks, "updateWorldModel")?;
        let imagine_cb = reg.require(env, &callbacks, "imagineRollouts")?;
        let update_ac_cb = reg.require(env, &callbacks, "updateActorCriticImagined")?;

        let obs_dim = cfg.obs_dim.unwrap_or(4).max(1) as usize;
        let action_dim = cfg.action_dim.unwrap_or(2).max(1) as usize;
        let train = make_train_config(cfg.learning_rate, cfg.max_grad_norm, cfg.seed, None);
        let replay = JsReplayBuffer::from_params(
            cfg.replay_capacity,
            cfg.use_prioritized_replay,
            cfg.per_alpha,
            cfg.per_beta,
            train.seed,
        )?;
        let rust_cfg = DreamerConfig {
            train,
            world_model_lr: cfg.world_model_lr.unwrap_or(3e-4),
            batch_size: cfg.batch_size.unwrap_or(4) as usize,
            learning_starts: cfg.learning_starts.unwrap_or(4) as usize,
            imagination_horizon: cfg.imagination_horizon.unwrap_or(4) as usize,
            gamma: cfg.gamma.unwrap_or(0.99),
            lambda: cfg.gae_lambda.unwrap_or(0.95),
        };
        let world = JsWorldModelBackend {
            action_dim,
            update_wm_cb,
            imagine_cb,
            update_ac_cb,
            act_real_cb,
            weight_gen: 0,
        };
        let rl_env = JsSingleContinuousEnv {
            obs_dim,
            action_dim,
            reset_cb: env_reset_cb,
            step_cb: env_step_cb,
        };
        let trainer = run_trainer_op(env, || DreamerTrainer::new(rust_cfg, world, rl_env, replay))?;
        Ok(Self {
            inner: Some(trainer),
            callbacks: reg.finish(),
            step_count: 0,
        })
    }

    #[napi]
    pub fn step(&mut self, env: Env, collect_steps: Option<u32>) -> Result<RlStepSummaryObj> {
        let trainer = self
            .inner
            .as_mut()
            .ok_or_else(|| Error::from_reason("DreamerTrainer has already been disposed"))?;
        let cs = collect_steps.unwrap_or(1) as usize;
        let summary = run_trainer_op(env, || trainer.train_step(cs))?;
        self.step_count = summary.step as u32;
        Ok(to_step_summary_obj(summary))
    }

    #[napi(getter)]
    pub fn step_count(&self) -> u32 {
        self.step_count
    }

    #[napi(getter)]
    pub fn is_disposed(&self) -> bool {
        self.inner.is_none()
    }

    #[napi]
    pub fn dispose(&mut self, env: Env) {
        self.inner = None;
        dispose_callbacks(&self.callbacks, env);
    }
}

// --- 11. NativeFlowGrpoTrainer ---

#[napi]
pub struct NativeFlowGrpoTrainer {
    inner: Option<FlowGrpoTrainer<JsPolicyBackend>>,
    callbacks: Vec<Arc<JsCallback>>,
    step_count: u32,
}

#[napi]
impl NativeFlowGrpoTrainer {
    #[napi(constructor)]
    pub fn new(
        env: Env,
        callbacks: JsObject,
        config: Option<FlowGrpoTrainerConfigObj>,
    ) -> Result<Self> {
        let cfg = config.unwrap_or_default();
        let mut reg = CallbackCollector::new();
        let gen_cb = reg.require(env, &callbacks, "generate")?;
        let score_cb = reg.require(env, &callbacks, "score")?;
        let lp_cb = reg.require(env, &callbacks, "computeLogProbs")?;
        let step_cb = reg.require(env, &callbacks, "applyStep")?;
        let ref_cb = reg.optional(env, &callbacks, "refLogProbs")?;

        let train = make_train_config(
            cfg.learning_rate,
            cfg.max_grad_norm,
            cfg.seed,
            cfg.weight_sync_every,
        );
        let has_sync = train.weight_sync_every.is_some();
        let rust_cfg = FlowGrpoConfig {
            train,
            group_size: cfg.group_size.unwrap_or(4) as usize,
            ppo_epochs: cfg.ppo_epochs.unwrap_or(1) as usize,
            clip_low: cfg.clip_low.unwrap_or(0.1),
            clip_high: cfg.clip_high.unwrap_or(0.1),
            kl_beta: cfg.kl_beta.unwrap_or(0.02),
            kl_estimator: parse_kl_kind(cfg.kl_kind.as_deref())?,
            advantage_kind: parse_adv_kind(cfg.advantage_kind.as_deref())?,
            video_early_step_boost: cfg.video_early_step_boost.unwrap_or(1.0) as f32,
        };
        let policy = JsPolicyBackend {
            domain: SampleDomain::Denoising,
            compute_log_probs_cb: Some(lp_cb),
            compute_values_cb: None,
            apply_step_cb: step_cb,
            weight_gen: 0,
        };
        let rollout = Arc::new(JsRolloutBackend {
            domain: SampleDomain::Denoising,
            cb: gen_cb,
        });
        let reward_fn = Arc::new(JsRewardFn {
            domain: SampleDomain::Denoising,
            cb: score_cb,
        });
        let mut trainer = run_trainer_op(env, || {
            FlowGrpoTrainer::new(rust_cfg, policy, rollout, reward_fn)
        })?;
        if let Some(rcb) = ref_cb {
            trainer = trainer.with_ref_policy(Arc::new(JsReferencePolicy {
                domain: SampleDomain::Denoising,
                cb: rcb,
            }));
        } else if cfg.use_cached_ref.unwrap_or(false) {
            trainer = trainer.with_ref_policy(Arc::new(CachedRefPolicy));
        }
        if has_sync {
            trainer = trainer.with_weight_sync(Arc::new(NoOpWeightSync));
        }
        Ok(Self {
            inner: Some(trainer),
            callbacks: reg.finish(),
            step_count: 0,
        })
    }

    #[napi]
    pub fn step(&mut self, env: Env, prompts: Vec<RolloutPromptObj>) -> Result<RlStepSummaryObj> {
        let trainer = self
            .inner
            .as_mut()
            .ok_or_else(|| Error::from_reason("FlowGrpoTrainer has already been disposed"))?;
        let rust_prompts: Vec<RolloutPrompt> = prompts.into_iter().map(RolloutPromptObj::into_rust).collect();
        let summary = run_trainer_op(env, || trainer.train_step(&rust_prompts))?;
        self.step_count = summary.step as u32;
        Ok(to_step_summary_obj(summary))
    }

    #[napi(getter)]
    pub fn step_count(&self) -> u32 {
        self.step_count
    }

    #[napi(getter)]
    pub fn is_disposed(&self) -> bool {
        self.inner.is_none()
    }

    #[napi]
    pub fn dispose(&mut self, env: Env) {
        self.inner = None;
        dispose_callbacks(&self.callbacks, env);
    }
}

// --- 12. NativeDiffusionDpoTrainer ---

#[napi]
pub struct NativeDiffusionDpoTrainer {
    inner: Option<DiffusionDpoTrainer<JsPolicyBackend>>,
    callbacks: Vec<Arc<JsCallback>>,
    step_count: u32,
}

#[napi]
impl NativeDiffusionDpoTrainer {
    #[napi(constructor)]
    pub fn new(
        env: Env,
        callbacks: JsObject,
        config: Option<DiffusionDpoTrainerConfigObj>,
    ) -> Result<Self> {
        let cfg = config.unwrap_or_default();
        let mut reg = CallbackCollector::new();
        let lp_cb = reg.require(env, &callbacks, "computeLogProbs")?;
        let step_cb = reg.require(env, &callbacks, "applyStep")?;

        let rust_cfg = DiffusionDpoConfig {
            train: make_train_config(cfg.learning_rate, cfg.max_grad_norm, cfg.seed, None),
            beta: cfg.beta.unwrap_or(100.0),
        };
        let policy = JsPolicyBackend {
            domain: SampleDomain::Denoising,
            compute_log_probs_cb: Some(lp_cb),
            compute_values_cb: None,
            apply_step_cb: step_cb,
            weight_gen: 0,
        };
        let trainer = run_trainer_op(env, || DiffusionDpoTrainer::new(rust_cfg, policy))?;
        Ok(Self {
            inner: Some(trainer),
            callbacks: reg.finish(),
            step_count: 0,
        })
    }

    #[napi]
    pub fn step(
        &mut self,
        env: Env,
        pairs: Vec<DenoisingPreferencePairObj>,
    ) -> Result<RlStepSummaryObj> {
        let trainer = self
            .inner
            .as_mut()
            .ok_or_else(|| Error::from_reason("DiffusionDpoTrainer has already been disposed"))?;
        let rust_pairs: Vec<PreferencePair<DenoisingTrajectory>> = pairs
            .into_iter()
            .map(|p| PreferencePair {
                prompt_id: p.prompt_id.get_u64().1,
                chosen: p.chosen.into_rust(),
                rejected: p.rejected.into_rust(),
            })
            .collect();
        let summary = run_trainer_op(env, || trainer.train_step(&rust_pairs))?;
        self.step_count = summary.step as u32;
        Ok(to_step_summary_obj(summary))
    }

    #[napi(getter)]
    pub fn step_count(&self) -> u32 {
        self.step_count
    }

    #[napi(getter)]
    pub fn is_disposed(&self) -> bool {
        self.inner.is_none()
    }

    #[napi]
    pub fn dispose(&mut self, env: Env) {
        self.inner = None;
        dispose_callbacks(&self.callbacks, env);
    }
}

// --- 13. NativeReflTrainer ---

#[napi]
pub struct NativeReflTrainer {
    inner: Option<ReflTrainer<JsPolicyBackend>>,
    callbacks: Vec<Arc<JsCallback>>,
    step_count: u32,
}

#[napi]
impl NativeReflTrainer {
    #[napi(constructor)]
    pub fn new(
        env: Env,
        callbacks: JsObject,
        config: Option<ReflTrainerConfigObj>,
    ) -> Result<Self> {
        let cfg = config.unwrap_or_default();
        let mut reg = CallbackCollector::new();
        let lp_cb = reg.require(env, &callbacks, "computeLogProbs")?;
        let diff_rew_cb = reg.require(env, &callbacks, "scoreAndGrad")?;
        let step_cb = reg.require(env, &callbacks, "applyStep")?;

        let rust_cfg = ReflConfig {
            train: make_train_config(cfg.learning_rate, cfg.max_grad_norm, cfg.seed, None),
            reward_scale: cfg.reward_scale.unwrap_or(1.0),
            anchor_weight: cfg.anchor_weight.unwrap_or(0.1),
            trunc_backprop_steps: cfg.trunc_backprop_steps.unwrap_or(1) as usize,
        };
        let policy = JsPolicyBackend {
            domain: SampleDomain::Denoising,
            compute_log_probs_cb: Some(lp_cb),
            compute_values_cb: None,
            apply_step_cb: step_cb,
            weight_gen: 0,
        };
        let diff_reward = Arc::new(JsDifferentiableReward { cb: diff_rew_cb });
        let trainer = run_trainer_op(env, || ReflTrainer::new(rust_cfg, policy, diff_reward))?;
        Ok(Self {
            inner: Some(trainer),
            callbacks: reg.finish(),
            step_count: 0,
        })
    }

    #[napi]
    pub fn step(
        &mut self,
        env: Env,
        trajectories: Vec<DenoisingTrajectoryObj>,
    ) -> Result<RlStepSummaryObj> {
        let trainer = self
            .inner
            .as_mut()
            .ok_or_else(|| Error::from_reason("ReflTrainer has already been disposed"))?;
        let rust_trajs: Vec<DenoisingTrajectory> = trajectories
            .into_iter()
            .map(DenoisingTrajectoryObj::into_rust)
            .collect();
        let summary = run_trainer_op(env, || trainer.train_step(&rust_trajs))?;
        self.step_count = summary.step as u32;
        Ok(to_step_summary_obj(summary))
    }

    #[napi(getter)]
    pub fn step_count(&self) -> u32 {
        self.step_count
    }

    #[napi(getter)]
    pub fn is_disposed(&self) -> bool {
        self.inner.is_none()
    }

    #[napi]
    pub fn dispose(&mut self, env: Env) {
        self.inner = None;
        dispose_callbacks(&self.callbacks, env);
    }
}

// --- 14. NativeVideoGrpoTrainer ---

#[napi]
pub struct NativeVideoGrpoTrainer {
    inner: Option<VideoGrpoTrainer<JsPolicyBackend>>,
    callbacks: Vec<Arc<JsCallback>>,
    step_count: u32,
}

#[napi]
impl NativeVideoGrpoTrainer {
    #[napi(constructor)]
    pub fn new(
        env: Env,
        callbacks: JsObject,
        config: Option<VideoGrpoTrainerConfigObj>,
    ) -> Result<Self> {
        let cfg = config.unwrap_or_default();
        let mut reg = CallbackCollector::new();
        let gen_cb = reg.require(env, &callbacks, "generate")?;
        let score_cb = reg.require(env, &callbacks, "score")?;
        let lp_cb = reg.require(env, &callbacks, "computeLogProbs")?;
        let step_cb = reg.require(env, &callbacks, "applyStep")?;
        let ref_cb = reg.optional(env, &callbacks, "refLogProbs")?;

        let train = make_train_config(
            cfg.learning_rate,
            cfg.max_grad_norm,
            cfg.seed,
            cfg.weight_sync_every,
        );
        let has_sync = train.weight_sync_every.is_some();
        let rust_cfg = VideoGrpoConfig {
            train,
            group_size: cfg.group_size.unwrap_or(4) as usize,
            ppo_epochs: cfg.ppo_epochs.unwrap_or(1) as usize,
            clip_low: cfg.clip_low.unwrap_or(0.1),
            clip_high: cfg.clip_high.unwrap_or(0.1),
            kl_beta: cfg.kl_beta.unwrap_or(0.02),
            kl_estimator: parse_kl_kind(cfg.kl_kind.as_deref())?,
            advantage_kind: parse_adv_kind(cfg.advantage_kind.as_deref())?,
            temporal_smoothness_penalty: cfg.temporal_smoothness_penalty.unwrap_or(0.1),
            flicker_penalty: cfg.flicker_penalty.unwrap_or(0.2),
            early_chunk_weight: cfg.early_chunk_weight.unwrap_or(1.25) as f32,
        };
        let policy = JsPolicyBackend {
            domain: SampleDomain::Video,
            compute_log_probs_cb: Some(lp_cb),
            compute_values_cb: None,
            apply_step_cb: step_cb,
            weight_gen: 0,
        };
        let rollout = Arc::new(JsRolloutBackend {
            domain: SampleDomain::Video,
            cb: gen_cb,
        });
        let reward_fn = Arc::new(JsRewardFn {
            domain: SampleDomain::Video,
            cb: score_cb,
        });
        let mut trainer = run_trainer_op(env, || {
            VideoGrpoTrainer::new(rust_cfg, policy, rollout, reward_fn)
        })?;
        if let Some(rcb) = ref_cb {
            trainer = trainer.with_ref_policy(Arc::new(JsReferencePolicy {
                domain: SampleDomain::Video,
                cb: rcb,
            }));
        } else if cfg.use_cached_ref.unwrap_or(false) {
            trainer = trainer.with_ref_policy(Arc::new(CachedRefPolicy));
        }
        if has_sync {
            trainer = trainer.with_weight_sync(Arc::new(NoOpWeightSync));
        }
        Ok(Self {
            inner: Some(trainer),
            callbacks: reg.finish(),
            step_count: 0,
        })
    }

    #[napi]
    pub fn step(&mut self, env: Env, prompts: Vec<RolloutPromptObj>) -> Result<RlStepSummaryObj> {
        let trainer = self
            .inner
            .as_mut()
            .ok_or_else(|| Error::from_reason("VideoGrpoTrainer has already been disposed"))?;
        let rust_prompts: Vec<RolloutPrompt> = prompts.into_iter().map(RolloutPromptObj::into_rust).collect();
        let summary = run_trainer_op(env, || trainer.train_step(&rust_prompts))?;
        self.step_count = summary.step as u32;
        Ok(to_step_summary_obj(summary))
    }

    #[napi(getter)]
    pub fn step_count(&self) -> u32 {
        self.step_count
    }

    #[napi(getter)]
    pub fn is_disposed(&self) -> bool {
        self.inner.is_none()
    }

    #[napi]
    pub fn dispose(&mut self, env: Env) {
        self.inner = None;
        dispose_callbacks(&self.callbacks, env);
    }
}

// --- 15. NativeSelfForcingVideoTrainer ---

#[napi]
pub struct NativeSelfForcingVideoTrainer {
    inner: Option<SelfForcingVideoTrainer<JsGeneratorBackend, JsScoreCriticBackend>>,
    callbacks: Vec<Arc<JsCallback>>,
    step_count: u32,
}

#[napi]
impl NativeSelfForcingVideoTrainer {
    #[napi(constructor)]
    pub fn new(
        env: Env,
        callbacks: JsObject,
        config: Option<SelfForcingTrainerConfigObj>,
    ) -> Result<Self> {
        let cfg = config.unwrap_or_default();
        let mut reg = CallbackCollector::new();
        let generate_cb = reg.require(env, &callbacks, "generate")?;
        let apply_step_cb = reg.require(env, &callbacks, "applyGeneratorStep")?;
        let real_score_cb = reg.require(env, &callbacks, "predictRealScore")?;
        let fake_score_cb = reg.require(env, &callbacks, "predictFakeScore")?;
        let update_fake_cb = reg.require(env, &callbacks, "updateFakeScore")?;

        let train = make_train_config(
            cfg.learning_rate,
            cfg.max_grad_norm,
            cfg.seed,
            cfg.weight_sync_every,
        );
        let has_sync = train.weight_sync_every.is_some();
        let rust_cfg = SelfForcingConfig {
            train,
            fake_score_lr: cfg.fake_score_lr.unwrap_or(1e-4),
            fake_score_steps_per_gen_step: cfg.fake_score_steps_per_gen_step.unwrap_or(2) as usize,
            normalize_dmd_grad: cfg.normalize_dmd_grad.unwrap_or(true),
            boundary_continuity_weight: cfg.boundary_continuity_weight.unwrap_or(0.1),
            grad_horizon_chunks: cfg
                .grad_horizon_chunks
                .filter(|&h| h > 0)
                .map(|h| h as usize),
        };
        let generator = JsGeneratorBackend {
            generate_cb,
            apply_step_cb,
            weight_gen: 0,
        };
        let critic = JsScoreCriticBackend {
            real_score_cb,
            fake_score_cb,
            update_fake_cb,
            gan_logit_cb: None,
            update_gan_cb: None,
        };
        let mut trainer = run_trainer_op(env, || {
            SelfForcingVideoTrainer::new(rust_cfg, generator, critic)
        })?;
        if has_sync {
            trainer = trainer.with_weight_sync(Arc::new(NoOpWeightSync));
        }
        Ok(Self {
            inner: Some(trainer),
            callbacks: reg.finish(),
            step_count: 0,
        })
    }

    #[napi]
    pub fn step(
        &mut self,
        env: Env,
        batch: Vec<SelfForcingVideoItemObj>,
    ) -> Result<RlStepSummaryObj> {
        let trainer = self
            .inner
            .as_mut()
            .ok_or_else(|| Error::from_reason("SelfForcingVideoTrainer has already been disposed"))?;
        let rust_batch: Vec<SelfForcingVideoItem> = batch
            .into_iter()
            .map(|it| SelfForcingVideoItem {
                chunk_noises: it
                    .chunk_noises
                    .into_iter()
                    .map(|a| a.as_ref().to_vec())
                    .collect(),
                chunk_diff_noises: it
                    .chunk_diff_noises
                    .into_iter()
                    .map(|a| a.as_ref().to_vec())
                    .collect(),
                chunk_timesteps: it.chunk_timesteps.as_ref().to_vec(),
                prompt_conditioning: it.prompt_conditioning.as_ref().to_vec(),
            })
            .collect();
        let summary = run_trainer_op(env, || trainer.train_step(&rust_batch))?;
        self.step_count = summary.step as u32;
        Ok(to_step_summary_obj(summary))
    }

    #[napi(getter)]
    pub fn step_count(&self) -> u32 {
        self.step_count
    }

    #[napi(getter)]
    pub fn is_disposed(&self) -> bool {
        self.inner.is_none()
    }

    #[napi]
    pub fn dispose(&mut self, env: Env) {
        self.inner = None;
        dispose_callbacks(&self.callbacks, env);
    }
}

// --- 16. NativeAudioLmGrpoTrainer ---

#[napi]
pub struct NativeAudioLmGrpoTrainer {
    inner: Option<AudioLmGrpoTrainer<JsPolicyBackend>>,
    callbacks: Vec<Arc<JsCallback>>,
    step_count: u32,
}

#[napi]
impl NativeAudioLmGrpoTrainer {
    #[napi(constructor)]
    pub fn new(
        env: Env,
        callbacks: JsObject,
        config: Option<AudioLmGrpoTrainerConfigObj>,
    ) -> Result<Self> {
        let cfg = config.unwrap_or_default();
        let mut reg = CallbackCollector::new();
        let gen_cb = reg.require(env, &callbacks, "generate")?;
        let score_cb = reg.require(env, &callbacks, "score")?;
        let lp_cb = reg.require(env, &callbacks, "computeLogProbs")?;
        let step_cb = reg.require(env, &callbacks, "applyStep")?;
        let ref_cb = reg.optional(env, &callbacks, "refLogProbs")?;

        let train = make_train_config(
            cfg.learning_rate,
            cfg.max_grad_norm,
            cfg.seed,
            cfg.weight_sync_every,
        );
        let has_sync = train.weight_sync_every.is_some();
        let rust_cfg = AudioLmGrpoConfig {
            train,
            group_size: cfg.group_size.unwrap_or(4) as usize,
            ppo_epochs: cfg.ppo_epochs.unwrap_or(1) as usize,
            clip_low: cfg.clip_low.unwrap_or(0.2),
            clip_high: cfg.clip_high.unwrap_or(0.2),
            kl_beta: cfg.kl_beta.unwrap_or(0.04),
            kl_estimator: parse_kl_kind(cfg.kl_kind.as_deref())?,
            advantage_kind: parse_adv_kind(cfg.advantage_kind.as_deref())?,
            text_weight: cfg.text_weight.unwrap_or(1.0),
            codebook_weights: cfg
                .codebook_weights
                .unwrap_or_else(|| vec![1.0, 0.5, 0.25, 0.25]),
            alignment_penalty_weight: cfg.alignment_penalty_weight.unwrap_or(0.05),
            min_frames_per_tok: cfg.min_frames_per_tok.unwrap_or(1.0),
            max_frames_per_tok: cfg.max_frames_per_tok.unwrap_or(8.0),
        };
        let policy = JsPolicyBackend {
            domain: SampleDomain::AudioLm,
            compute_log_probs_cb: Some(lp_cb),
            compute_values_cb: None,
            apply_step_cb: step_cb,
            weight_gen: 0,
        };
        let rollout = Arc::new(JsRolloutBackend {
            domain: SampleDomain::AudioLm,
            cb: gen_cb,
        });
        let reward_fn = Arc::new(JsRewardFn {
            domain: SampleDomain::AudioLm,
            cb: score_cb,
        });
        let mut trainer = run_trainer_op(env, || {
            AudioLmGrpoTrainer::new(rust_cfg, policy, rollout, reward_fn)
        })?;
        if let Some(rcb) = ref_cb {
            trainer = trainer.with_ref_policy(Arc::new(JsReferencePolicy {
                domain: SampleDomain::AudioLm,
                cb: rcb,
            }));
        } else if cfg.use_cached_ref.unwrap_or(false) {
            trainer = trainer.with_ref_policy(Arc::new(CachedRefPolicy));
        }
        if has_sync {
            trainer = trainer.with_weight_sync(Arc::new(NoOpWeightSync));
        }
        Ok(Self {
            inner: Some(trainer),
            callbacks: reg.finish(),
            step_count: 0,
        })
    }

    #[napi]
    pub fn step(&mut self, env: Env, prompts: Vec<RolloutPromptObj>) -> Result<RlStepSummaryObj> {
        let trainer = self
            .inner
            .as_mut()
            .ok_or_else(|| Error::from_reason("AudioLmGrpoTrainer has already been disposed"))?;
        let rust_prompts: Vec<RolloutPrompt> = prompts.into_iter().map(RolloutPromptObj::into_rust).collect();
        let summary = run_trainer_op(env, || trainer.train_step(&rust_prompts))?;
        self.step_count = summary.step as u32;
        Ok(to_step_summary_obj(summary))
    }

    #[napi(getter)]
    pub fn step_count(&self) -> u32 {
        self.step_count
    }

    #[napi(getter)]
    pub fn is_disposed(&self) -> bool {
        self.inner.is_none()
    }

    #[napi]
    pub fn dispose(&mut self, env: Env) {
        self.inner = None;
        dispose_callbacks(&self.callbacks, env);
    }
}

// --- 17. NativeAudioLmDpoTrainer ---

#[napi]
pub struct NativeAudioLmDpoTrainer {
    inner: Option<AudioLmDpoTrainer<JsPolicyBackend>>,
    callbacks: Vec<Arc<JsCallback>>,
    step_count: u32,
}

#[napi]
impl NativeAudioLmDpoTrainer {
    #[napi(constructor)]
    pub fn new(
        env: Env,
        callbacks: JsObject,
        config: Option<AudioLmDpoTrainerConfigObj>,
    ) -> Result<Self> {
        let cfg = config.unwrap_or_default();
        let mut reg = CallbackCollector::new();
        let lp_cb = reg.require(env, &callbacks, "computeLogProbs")?;
        let step_cb = reg.require(env, &callbacks, "applyStep")?;
        let ref_cb = reg.optional(env, &callbacks, "refLogProbs")?;

        let rust_cfg = AudioLmDpoConfig {
            train: make_train_config(cfg.learning_rate, cfg.max_grad_norm, cfg.seed, None),
            beta: cfg.beta.unwrap_or(0.1),
            loss_kind: parse_dpo_kind(cfg.loss_kind.as_deref(), cfg.label_smoothing, cfg.simpo_gamma)?,
            text_weight: cfg.text_weight.unwrap_or(1.0),
            codebook_weights: cfg
                .codebook_weights
                .unwrap_or_else(|| vec![1.0, 0.5, 0.25, 0.25]),
            length_normalize: cfg.length_normalize.unwrap_or(true),
        };
        let policy = JsPolicyBackend {
            domain: SampleDomain::AudioLm,
            compute_log_probs_cb: Some(lp_cb),
            compute_values_cb: None,
            apply_step_cb: step_cb,
            weight_gen: 0,
        };
        let ref_policy: Option<Arc<dyn ReferencePolicy>> = if let Some(rcb) = ref_cb {
            Some(Arc::new(JsReferencePolicy {
                domain: SampleDomain::AudioLm,
                cb: rcb,
            }))
        } else if cfg.use_cached_ref.unwrap_or(false) {
            Some(Arc::new(CachedRefPolicy))
        } else {
            None
        };
        let trainer = run_trainer_op(env, || AudioLmDpoTrainer::new(rust_cfg, policy, ref_policy))?;
        Ok(Self {
            inner: Some(trainer),
            callbacks: reg.finish(),
            step_count: 0,
        })
    }

    #[napi]
    pub fn step(
        &mut self,
        env: Env,
        pairs: Vec<AudioLmPreferencePairObj>,
    ) -> Result<RlStepSummaryObj> {
        let trainer = self
            .inner
            .as_mut()
            .ok_or_else(|| Error::from_reason("AudioLmDpoTrainer has already been disposed"))?;
        let rust_pairs: Vec<PreferencePair<AudioLmRollout>> = pairs
            .into_iter()
            .map(|p| PreferencePair {
                prompt_id: p.prompt_id.get_u64().1,
                chosen: p.chosen.into_rust(),
                rejected: p.rejected.into_rust(),
            })
            .collect();
        let summary = run_trainer_op(env, || trainer.train_step(&rust_pairs))?;
        self.step_count = summary.step as u32;
        Ok(to_step_summary_obj(summary))
    }

    #[napi(getter)]
    pub fn step_count(&self) -> u32 {
        self.step_count
    }

    #[napi(getter)]
    pub fn is_disposed(&self) -> bool {
        self.inner.is_none()
    }

    #[napi]
    pub fn dispose(&mut self, env: Env) {
        self.inner = None;
        dispose_callbacks(&self.callbacks, env);
    }
}

// --- 18. NativeAudioLmOpdTrainer ---

#[napi]
pub struct NativeAudioLmOpdTrainer {
    inner: Option<AudioLmOpdTrainer<JsPolicyBackend>>,
    callbacks: Vec<Arc<JsCallback>>,
    step_count: u32,
}

#[napi]
impl NativeAudioLmOpdTrainer {
    #[napi(constructor)]
    pub fn new(
        env: Env,
        callbacks: JsObject,
        config: Option<AudioLmOpdTrainerConfigObj>,
    ) -> Result<Self> {
        let cfg = config.unwrap_or_default();
        let mut reg = CallbackCollector::new();
        let gen_cb = reg.require(env, &callbacks, "generate")?;
        let lp_cb = reg.require(env, &callbacks, "computeLogProbs")?;
        let teacher_cb = reg.require(env, &callbacks, "teacherLogProbs")?;
        let step_cb = reg.require(env, &callbacks, "applyStep")?;
        let acoustic_ref_cb = reg.optional(env, &callbacks, "acousticRefLogProbs")?;

        let mode = match cfg
            .mode
            .as_deref()
            .unwrap_or("speech_to_speech")
            .to_ascii_lowercase()
            .as_str()
        {
            "speech_to_speech" | "s2s" => AudioLmOpdMode::SpeechToSpeech,
            "text_to_audio" | "text_teacher_to_audio_student" | "t2a" => {
                AudioLmOpdMode::TextTeacherToAudioStudent
            }
            other => {
                return Err(Error::new(
                    Status::InvalidArg,
                    format!(
                        "unknown AudioLmOpd mode '{other}' (expected 'speech_to_speech' or 'text_to_audio')"
                    ),
                ))
            }
        };

        let train = make_train_config(
            cfg.learning_rate,
            cfg.max_grad_norm,
            cfg.seed,
            cfg.weight_sync_every,
        );
        let has_sync = train.weight_sync_every.is_some();
        let rust_cfg = AudioLmOpdConfig {
            train,
            group_size: cfg.group_size.unwrap_or(2) as usize,
            mode,
            divergence: parse_opd_kind(cfg.divergence.as_deref(), cfg.jsd_beta, cfg.skew_alpha)?,
            text_weight: cfg.text_weight.unwrap_or(1.0),
            codebook_weights: cfg
                .codebook_weights
                .unwrap_or_else(|| vec![1.0, 0.5, 0.25, 0.25]),
            acoustic_anchor_weight: cfg.acoustic_anchor_weight.unwrap_or(0.2),
        };
        let student = JsPolicyBackend {
            domain: SampleDomain::AudioLm,
            compute_log_probs_cb: Some(lp_cb),
            compute_values_cb: None,
            apply_step_cb: step_cb,
            weight_gen: 0,
        };
        let rollout = Arc::new(JsRolloutBackend {
            domain: SampleDomain::AudioLm,
            cb: gen_cb,
        });
        let teacher = Arc::new(JsTeacherPolicy {
            domain: SampleDomain::AudioLm,
            cb: teacher_cb,
        });
        let mut trainer = run_trainer_op(env, || {
            AudioLmOpdTrainer::new(rust_cfg, student, rollout, teacher)
        })?;
        if let Some(rcb) = acoustic_ref_cb {
            trainer = trainer.with_acoustic_ref(Arc::new(JsReferencePolicy {
                domain: SampleDomain::AudioLm,
                cb: rcb,
            }));
        }
        if has_sync {
            trainer = trainer.with_weight_sync(Arc::new(NoOpWeightSync));
        }
        Ok(Self {
            inner: Some(trainer),
            callbacks: reg.finish(),
            step_count: 0,
        })
    }

    #[napi]
    pub fn step(&mut self, env: Env, prompts: Vec<RolloutPromptObj>) -> Result<RlStepSummaryObj> {
        let trainer = self
            .inner
            .as_mut()
            .ok_or_else(|| Error::from_reason("AudioLmOpdTrainer has already been disposed"))?;
        let rust_prompts: Vec<RolloutPrompt> = prompts.into_iter().map(RolloutPromptObj::into_rust).collect();
        let summary = run_trainer_op(env, || trainer.train_step(&rust_prompts))?;
        self.step_count = summary.step as u32;
        Ok(to_step_summary_obj(summary))
    }

    #[napi(getter)]
    pub fn step_count(&self) -> u32 {
        self.step_count
    }

    #[napi(getter)]
    pub fn is_disposed(&self) -> bool {
        self.inner.is_none()
    }

    #[napi]
    pub fn dispose(&mut self, env: Env) {
        self.inner = None;
        dispose_callbacks(&self.callbacks, env);
    }
}

// --- 19. NativeDmdTrainer ---

#[napi]
pub struct NativeDmdTrainer {
    inner: Option<DmdTrainer<JsGeneratorBackend, JsScoreCriticBackend>>,
    callbacks: Vec<Arc<JsCallback>>,
    step_count: u32,
}

#[napi]
impl NativeDmdTrainer {
    #[napi(constructor)]
    pub fn new(
        env: Env,
        callbacks: JsObject,
        config: Option<DmdTrainerConfigObj>,
    ) -> Result<Self> {
        let cfg = config.unwrap_or_default();
        let mut reg = CallbackCollector::new();
        let generate_cb = reg.require(env, &callbacks, "generate")?;
        let apply_step_cb = reg.require(env, &callbacks, "applyGeneratorStep")?;
        let real_score_cb = reg.require(env, &callbacks, "predictRealScore")?;
        let fake_score_cb = reg.require(env, &callbacks, "predictFakeScore")?;
        let update_fake_cb = reg.require(env, &callbacks, "updateFakeScore")?;
        let gan_logit_cb = reg.optional(env, &callbacks, "ganLogit")?;
        let update_gan_cb = reg.optional(env, &callbacks, "updateGanCritic")?;

        let train = make_train_config(
            cfg.learning_rate,
            cfg.max_grad_norm,
            cfg.seed,
            cfg.weight_sync_every,
        );
        let has_sync = train.weight_sync_every.is_some();
        let rust_cfg = DmdConfig {
            train,
            fake_score_lr: cfg.fake_score_lr.unwrap_or(1e-4),
            fake_score_steps_per_gen_step: cfg.fake_score_steps_per_gen_step.unwrap_or(2) as usize,
            normalize_dmd_grad: cfg.normalize_dmd_grad.unwrap_or(true),
            gan_weight: cfg.gan_weight.unwrap_or(0.0),
            regression_anchor_weight: cfg.regression_anchor_weight.unwrap_or(0.0),
        };
        let generator = JsGeneratorBackend {
            generate_cb,
            apply_step_cb,
            weight_gen: 0,
        };
        let critic = JsScoreCriticBackend {
            real_score_cb,
            fake_score_cb,
            update_fake_cb,
            gan_logit_cb,
            update_gan_cb,
        };
        let mut trainer = run_trainer_op(env, || DmdTrainer::new(rust_cfg, generator, critic))?;
        if has_sync {
            trainer = trainer.with_weight_sync(Arc::new(NoOpWeightSync));
        }
        Ok(Self {
            inner: Some(trainer),
            callbacks: reg.finish(),
            step_count: 0,
        })
    }

    #[napi]
    pub fn step(&mut self, env: Env, batch: Vec<DmdBatchItemObj>) -> Result<RlStepSummaryObj> {
        let trainer = self
            .inner
            .as_mut()
            .ok_or_else(|| Error::from_reason("DmdTrainer has already been disposed"))?;
        let rust_batch: Vec<DmdBatchItem> = batch
            .into_iter()
            .map(|it| DmdBatchItem {
                noise: it.noise.as_ref().to_vec(),
                conditioning: it.conditioning.as_ref().to_vec(),
                diffusion_noise: it.diffusion_noise.as_ref().to_vec(),
                timestep: it.timestep as f32,
                real_sample: it.real_sample.map(|a| a.as_ref().to_vec()),
                ode_anchor: it.ode_anchor.map(|a| a.as_ref().to_vec()),
            })
            .collect();
        let summary = run_trainer_op(env, || trainer.train_step(&rust_batch))?;
        self.step_count = summary.step as u32;
        Ok(to_step_summary_obj(summary))
    }

    #[napi(getter)]
    pub fn step_count(&self) -> u32 {
        self.step_count
    }

    #[napi(getter)]
    pub fn is_disposed(&self) -> bool {
        self.inner.is_none()
    }

    #[napi]
    pub fn dispose(&mut self, env: Env) {
        self.inner = None;
        dispose_callbacks(&self.callbacks, env);
    }
}

// --- 20. NativeScmTrainer ---

#[napi]
pub struct NativeScmTrainer {
    inner: Option<ScmTrainer<JsGeneratorBackend>>,
    callbacks: Vec<Arc<JsCallback>>,
    step_count: u32,
}

#[napi]
impl NativeScmTrainer {
    #[napi(constructor)]
    pub fn new(
        env: Env,
        callbacks: JsObject,
        config: Option<ScmTrainerConfigObj>,
    ) -> Result<Self> {
        let cfg = config.unwrap_or_default();
        let mut reg = CallbackCollector::new();
        let generate_cb = reg.require(env, &callbacks, "generate")?;
        let apply_step_cb = reg.require(env, &callbacks, "applyGeneratorStep")?;

        let rust_cfg = ScmConfig {
            train: make_train_config(cfg.learning_rate, cfg.max_grad_norm, cfg.seed, None),
            huber_c: cfg.huber_c.unwrap_or(0.05),
            tangent_warmup_steps: cfg.tangent_warmup_steps.unwrap_or(10) as usize,
        };
        let generator = JsGeneratorBackend {
            generate_cb,
            apply_step_cb,
            weight_gen: 0,
        };
        let trainer = run_trainer_op(env, || ScmTrainer::new(rust_cfg, generator))?;
        Ok(Self {
            inner: Some(trainer),
            callbacks: reg.finish(),
            step_count: 0,
        })
    }

    #[napi]
    pub fn step(&mut self, env: Env, batch: Vec<ScmBatchItemObj>) -> Result<RlStepSummaryObj> {
        let trainer = self
            .inner
            .as_mut()
            .ok_or_else(|| Error::from_reason("ScmTrainer has already been disposed"))?;
        let rust_batch: Vec<ScmBatchItem> = batch
            .into_iter()
            .map(|it| ScmBatchItem {
                clean_sample: it.clean_sample.as_ref().to_vec(),
                noise: it.noise.as_ref().to_vec(),
                conditioning: it.conditioning.as_ref().to_vec(),
                t_high: it.t_high as f32,
                t_low: it.t_low as f32,
            })
            .collect();
        let summary = run_trainer_op(env, || trainer.train_step(&rust_batch))?;
        self.step_count = summary.step as u32;
        Ok(to_step_summary_obj(summary))
    }

    #[napi(getter)]
    pub fn step_count(&self) -> u32 {
        self.step_count
    }

    #[napi(getter)]
    pub fn is_disposed(&self) -> bool {
        self.inner.is_none()
    }

    #[napi]
    pub fn dispose(&mut self, env: Env) {
        self.inner = None;
        dispose_callbacks(&self.callbacks, env);
    }
}
