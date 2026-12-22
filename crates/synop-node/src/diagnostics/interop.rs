use std::cell::RefCell;
use napi::bindgen_prelude::*;
use napi::{Env, JsFunction, JsObject, JsTypedArray, JsUnknown, NapiRaw, TypedArrayType, ValueType};
use synop_inspect::{FiniteDiffMethod, InspectError, InspectResult, SeverityLevel};

// ============================================================================
// Error & JS Value Conversion Helpers
// ============================================================================

pub(super) fn inspect_err(e: InspectError) -> Error {
    match e {
        InspectError::InvalidArgument(_)
        | InspectError::InvalidArgumentDetail(_)
        | InspectError::EmptyObservation(_) => Error::new(Status::InvalidArg, e.to_string()),
        _ => Error::new(Status::GenericFailure, e.to_string()),
    }
}

fn stash_cb_error(err_slot: &RefCell<Option<Error>>, err: Error) -> InspectError {
    let msg = err.reason.clone();
    let mut slot = err_slot.borrow_mut();
    if slot.is_none() {
        *slot = Some(err);
    }
    InspectError::InvalidArgumentDetail(msg)
}

pub(super) fn finish_with_cb_error<T>(res: InspectResult<T>, err_slot: &RefCell<Option<Error>>) -> Result<T> {
    if let Some(js_err) = err_slot.borrow_mut().take() {
        return Err(js_err);
    }
    res.map_err(inspect_err)
}

fn slice_f64_to_js_unknown(env: Env, xs: &[f64]) -> Result<JsUnknown> {
    // SAFETY: `env` is the active N-API environment on the JS thread.
    let raw = unsafe { ToNapiValue::to_napi_value(env.raw(), xs.to_vec()) }?;
    // SAFETY: `raw` was freshly created in `env`.
    unsafe { JsUnknown::from_napi_value(env.raw(), raw) }
}

fn js_unknown_to_f64_vec(env: Env, val: JsUnknown, label: &str) -> Result<Vec<f64>> {
    // SAFETY: `val` is a valid N-API value handle in the active `env`.
    let raw = unsafe { val.raw() };
    if val.is_typedarray()? {
        // SAFETY: Verified `val` is a TypedArray in `env`.
        let ta = unsafe { JsTypedArray::from_napi_value(env.raw(), raw) }?;
        let ta_val = ta.into_value()?;
        return match ta_val.typedarray_type {
            TypedArrayType::Float64 => {
                // SAFETY: Verified `TypedArrayType::Float64`.
                let arr = unsafe { Float64Array::from_napi_value(env.raw(), raw) }?;
                Ok(arr.as_ref().to_vec())
            }
            TypedArrayType::Float32 => {
                // SAFETY: Verified `TypedArrayType::Float32`.
                let arr = unsafe { Float32Array::from_napi_value(env.raw(), raw) }?;
                Ok(arr.as_ref().iter().map(|&v| v as f64).collect())
            }
            other => Err(Error::new(
                Status::InvalidArg,
                format!("{label}: expected Float64Array, Float32Array, or number[], got {other:?}"),
            )),
        };
    }
    if val.is_array()? {
        // SAFETY: Verified `val` is a JS Array in `env`.
        return unsafe { Vec::<f64>::from_napi_value(env.raw(), raw) };
    }
    Err(Error::new(
        Status::InvalidArg,
        format!("{label}: expected Float64Array, Float32Array, or number[]"),
    ))
}

pub(super) fn js_unknown_to_f32_vec(env: Env, val: JsUnknown, label: &str) -> Result<Vec<f32>> {
    // SAFETY: `val` is a valid N-API value handle in the active `env`.
    let raw = unsafe { val.raw() };
    if val.is_typedarray()? {
        // SAFETY: Verified `val` is a TypedArray in `env`.
        let ta = unsafe { JsTypedArray::from_napi_value(env.raw(), raw) }?;
        let ta_val = ta.into_value()?;
        return match ta_val.typedarray_type {
            TypedArrayType::Float32 => {
                // SAFETY: Verified `TypedArrayType::Float32`.
                let arr = unsafe { Float32Array::from_napi_value(env.raw(), raw) }?;
                Ok(arr.as_ref().to_vec())
            }
            TypedArrayType::Float64 => {
                // SAFETY: Verified `TypedArrayType::Float64`.
                let arr = unsafe { Float64Array::from_napi_value(env.raw(), raw) }?;
                Ok(arr.as_ref().iter().map(|&v| v as f32).collect())
            }
            other => Err(Error::new(
                Status::InvalidArg,
                format!("{label}: expected Float32Array, Float64Array, or number[], got {other:?}"),
            )),
        };
    }
    if val.is_array()? {
        // SAFETY: Verified `val` is a JS Array in `env`.
        let v = unsafe { Vec::<f64>::from_napi_value(env.raw(), raw) }?;
        return Ok(v.into_iter().map(|x| x as f32).collect());
    }
    Err(Error::new(
        Status::InvalidArg,
        format!("{label}: expected Float32Array, Float64Array, or number[]"),
    ))
}

pub(super) fn opt_js_unknown_to_f32_vec(
    env: Env,
    val: Option<JsUnknown>,
    label: &str,
) -> Result<Option<Vec<f32>>> {
    match val {
        None => Ok(None),
        Some(v) => match v.get_type()? {
            ValueType::Null | ValueType::Undefined => Ok(None),
            _ => js_unknown_to_f32_vec(env, v, label).map(Some),
        },
    }
}

pub(super) fn call_js_vec_fn(
    env: Env,
    func: &JsFunction,
    input: &[f64],
    label: &str,
    err_slot: &RefCell<Option<Error>>,
) -> InspectResult<Vec<f64>> {
    let arg = slice_f64_to_js_unknown(env, input).map_err(|e| stash_cb_error(err_slot, e))?;
    let ret: JsUnknown = func
        .call(None, &[arg])
        .map_err(|e| stash_cb_error(err_slot, e))?;
    js_unknown_to_f64_vec(env, ret, label).map_err(|e| stash_cb_error(err_slot, e))
}

pub(super) fn call_js_scalar_fn(
    env: Env,
    func: &JsFunction,
    input: &[f64],
    label: &str,
    err_slot: &RefCell<Option<Error>>,
) -> InspectResult<f64> {
    let arg = slice_f64_to_js_unknown(env, input).map_err(|e| stash_cb_error(err_slot, e))?;
    let ret: JsUnknown = func
        .call(None, &[arg])
        .map_err(|e| stash_cb_error(err_slot, e))?;
    let ty = ret.get_type().map_err(|e| stash_cb_error(err_slot, e))?;
    if ty != ValueType::Number {
        return Err(stash_cb_error(
            err_slot,
            Error::new(Status::InvalidArg, format!("{label}: callback must return a number")),
        ));
    }
    // SAFETY: Verified `ValueType::Number`.
    unsafe { f64::from_napi_value(env.raw(), ret.raw()) }.map_err(|e| stash_cb_error(err_slot, e))
}

pub(super) fn call_js_nullary_vec_fn(
    env: Env,
    func: &JsFunction,
    label: &str,
    err_slot: &RefCell<Option<Error>>,
) -> InspectResult<Vec<f64>> {
    let ret: JsUnknown = func
        .call_without_args(None)
        .map_err(|e| stash_cb_error(err_slot, e))?;
    js_unknown_to_f64_vec(env, ret, label).map_err(|e| stash_cb_error(err_slot, e))
}

pub(super) fn parse_seed(seed: Option<Either<BigInt, f64>>, default_seed: u64) -> Result<u64> {
    match seed {
        None => Ok(default_seed),
        Some(Either::A(bi)) => Ok(bi.get_u64().1),
        Some(Either::B(n)) => {
            if !n.is_finite() || n < 0.0 {
                return Err(Error::new(
                    Status::InvalidArg,
                    "seed must be a non-negative finite integer or bigint",
                ));
            }
            Ok(n as u64)
        }
    }
}

pub(super) fn parse_step(step: i64) -> Result<u64> {
    if step < 0 {
        return Err(Error::new(Status::InvalidArg, "step must be >= 0"));
    }
    Ok(step as u64)
}

pub(super) fn parse_finite_diff_method(method: &str) -> Result<FiniteDiffMethod> {
    match method.to_ascii_lowercase().as_str() {
        "forward1st" | "forward_1st" | "forward" => Ok(FiniteDiffMethod::Forward1st),
        "central2nd" | "central_2nd" | "central" => Ok(FiniteDiffMethod::Central2nd),
        "richardson4th" | "richardson_4th" | "richardson" => Ok(FiniteDiffMethod::Richardson4th),
        other => Err(Error::new(
            Status::InvalidArg,
            format!(
                "unknown finite-difference method '{other}'; expected 'forward1st', 'central2nd', or 'richardson4th'"
            ),
        )),
    }
}

pub(super) fn severity_to_string(sev: SeverityLevel) -> String {
    match sev {
        SeverityLevel::Info => "INFO".to_owned(),
        SeverityLevel::Warn => "WARN".to_owned(),
        SeverityLevel::Critical => "CRITICAL".to_owned(),
    }
}

pub(super) fn require_js_fn(env: Env, obj: &JsObject, prop: &str, ctx: &str) -> Result<JsFunction> {
    if !obj.has_named_property(prop)? {
        return Err(Error::new(
            Status::InvalidArg,
            format!("{ctx}: missing required function property '{prop}'"),
        ));
    }
    let val: JsUnknown = obj.get_named_property(prop)?;
    if val.get_type()? != ValueType::Function {
        return Err(Error::new(
            Status::InvalidArg,
            format!("{ctx}: property '{prop}' must be a function"),
        ));
    }
    // SAFETY: Verified `ValueType::Function`.
    unsafe { JsFunction::from_napi_value(env.raw(), val.raw()) }
}

pub(super) fn get_opt_u32_prop(obj: &JsObject, prop: &str) -> Result<Option<u32>> {
    if !obj.has_named_property(prop)? {
        return Ok(None);
    }
    let val: JsUnknown = obj.get_named_property(prop)?;
    match val.get_type()? {
        ValueType::Null | ValueType::Undefined => Ok(None),
        ValueType::Number => obj.get_named_property::<u32>(prop).map(Some),
        _ => Err(Error::new(
            Status::InvalidArg,
            format!("property '{prop}' must be a number"),
        )),
    }
}
