use std::ptr;
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::thread::ThreadId;

use napi::{Env, JsFunction, JsObject, JsUnknown, NapiRaw, ValueType};
use napi::bindgen_prelude::*;

use synop_framework::{FrameworkError, FrameworkResult, StepSummary, TrainConfig};
use synop_framework::rl::{Action, GrpoAdvantageKind, KlEstimator};
use synop_framework::alignment::DpoLossKind;
use synop_framework::distill::OpdDivergenceKind;

use super::dto::RlStepSummaryObj;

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

pub(super) fn run_trainer_op<T>(env: Env, f: impl FnOnce() -> FrameworkResult<T>) -> Result<T> {
    let scope = EnvScope::enter(env);
    let res = f();
    if let Some(js_err) = scope.take_js_error() {
        return Err(js_err);
    }
    res.map_err(|e| Error::new(Status::InvalidArg, e.to_string()))
}

pub(super) struct JsCallback {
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

    pub(super) fn with_fn<R>(&self, f: impl FnOnce(napi::sys::napi_env, JsFunction) -> Result<R>) -> FrameworkResult<R> {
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

pub(super) struct CallbackCollector {
    refs: Vec<Arc<JsCallback>>,
}

impl CallbackCollector {
    pub(super) fn new() -> Self {
        Self { refs: Vec::new() }
    }

    pub(super) fn require(&mut self, env: Env, obj: &JsObject, name: &str) -> Result<Arc<JsCallback>> {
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

    pub(super) fn optional(&mut self, env: Env, obj: &JsObject, name: &str) -> Result<Option<Arc<JsCallback>>> {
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

    pub(super) fn finish(self) -> Vec<Arc<JsCallback>> {
        self.refs
    }
}

pub(super) fn dispose_callbacks(callbacks: &[Arc<JsCallback>], env: Env) {
    for cb in callbacks {
        cb.dispose(env);
    }
}

// ============================================================================
// 2. JS Value Conversion Helpers
// ============================================================================

pub(super) fn js_unknown_to_f32_vec(raw_env: napi::sys::napi_env, val: JsUnknown) -> Result<Vec<f32>> {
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

pub(super) fn js_unknown_to_step_update(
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

pub(super) fn js_unknown_to_q_pair(raw_env: napi::sys::napi_env, val: JsUnknown) -> Result<(f32, f32)> {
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

pub(super) fn parse_kl_kind(kind: Option<&str>) -> Result<KlEstimator> {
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

pub(super) fn parse_adv_kind(kind: Option<&str>) -> Result<GrpoAdvantageKind> {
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

pub(super) fn parse_dpo_kind(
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

pub(super) fn parse_opd_kind(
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

pub(super) fn make_train_config(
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

pub(super) fn to_step_summary_obj(s: StepSummary) -> RlStepSummaryObj {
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

pub(super) fn to_latent_shape(raw: Option<&[u32]>, fallback_len: usize) -> [usize; 5] {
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

pub(super) fn action_to_f32_vec(action: &Action, is_discrete: bool, action_dim: usize) -> Vec<f32> {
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
