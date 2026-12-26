//! Layer 1 (`synop-compute`) FP8 scaled linear, fused decode micro-ops, GGUF block-quantized
//! linear (`Q4_0`/`Q8_0`/`Q4_K`/`Q6_K`), and canonical Group-INT4 pack/linear Node-API v9 bindings.

use napi::bindgen_prelude::*;
use napi_derive::napi;

use synop_compute::{
    fp8_scaled_linear, fused_residual_rmsnorm, fused_silu_mul, pack_gguf_q4_0, pack_gguf_q4_k,
    pack_gguf_q6_k, pack_gguf_q8_0, pack_group_int4_weights, pack_group_int4_weights_symmetric,
    quantize_weight_to_fp8_e4m3, quantize_weight_to_fp8_e5m2, quantized_linear_gguf,
    quantized_linear_group_int4,
};
use synop_dtype::QuantScheme;

use crate::{compute_err, cpu_ctx, NativeTensor};

fn parse_gguf_scheme(scheme: &str) -> Result<QuantScheme> {
    match scheme.to_ascii_lowercase().as_str() {
        "q4_0" | "gguf_q4_0" | "ggufq4_0" => Ok(QuantScheme::GgufQ4_0),
        "q8_0" | "gguf_q8_0" | "ggufq8_0" => Ok(QuantScheme::GgufQ8_0),
        "q4_k" | "gguf_q4_k" | "ggufq4_k" => Ok(QuantScheme::GgufQ4_K),
        "q6_k" | "gguf_q6_k" | "ggufq6_k" => Ok(QuantScheme::GgufQ6_K),
        other => Err(Error::new(
            Status::InvalidArg,
            format!("unknown GGUF scheme '{other}' (expected 'q4_0', 'q8_0', 'q4_k', or 'q6_k')"),
        )),
    }
}

/// Quantizes a 2D `[out_features, in_features]` weight matrix to `F8E4M3FN` with per-tensor `[1]`
/// or per-output-channel `[out_features]` `F32` scales. Returns `{ wFp8, scale }`.
#[napi(js_name = "computeQuantizeFp8E4m3")]
pub fn compute_quantize_fp8_e4m3(
    env: Env,
    w: &NativeTensor,
    per_channel: Option<bool>,
) -> Result<Object> {
    let ctx = cpu_ctx()?;
    let (w_fp8, scale) = quantize_weight_to_fp8_e4m3(
        &ctx,
        w.tensor_ref()?,
        per_channel.unwrap_or(false),
    )
    .map_err(compute_err)?;
    let mut obj = env.create_object()?;
    obj.set("wFp8", NativeTensor::from_inner(w_fp8))?;
    obj.set("scale", NativeTensor::from_inner(scale))?;
    Ok(obj)
}

/// Quantizes a 2D `[out_features, in_features]` weight matrix to `F8E5M2` with per-tensor `[1]`
/// or per-output-channel `[out_features]` `F32` scales. Returns `{ wFp8, scale }`.
#[napi(js_name = "computeQuantizeFp8E5m2")]
pub fn compute_quantize_fp8_e5m2(
    env: Env,
    w: &NativeTensor,
    per_channel: Option<bool>,
) -> Result<Object> {
    let ctx = cpu_ctx()?;
    let (w_fp8, scale) = quantize_weight_to_fp8_e5m2(
        &ctx,
        w.tensor_ref()?,
        per_channel.unwrap_or(false),
    )
    .map_err(compute_err)?;
    let mut obj = env.create_object()?;
    obj.set("wFp8", NativeTensor::from_inner(w_fp8))?;
    obj.set("scale", NativeTensor::from_inner(scale))?;
    Ok(obj)
}

/// FP8 (`E4M3FN` or `E5M2`) scaled linear: `y = x @ (w_scale * dequant_fp8(w_fp8))^T (+ bias)`.
#[napi(js_name = "computeFp8ScaledLinear")]
pub fn compute_fp8_scaled_linear(
    x: &NativeTensor,
    w_fp8: &NativeTensor,
    w_scale: &NativeTensor,
    is_e5m2: Option<bool>,
    bias: Option<&NativeTensor>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let b_ref = match bias {
        Some(b) => Some(b.tensor_ref()?),
        None => None,
    };
    let out = fp8_scaled_linear(
        &ctx,
        x.tensor_ref()?,
        w_fp8.tensor_ref()?,
        w_scale.tensor_ref()?,
        is_e5m2.unwrap_or(false),
        b_ref,
    )
    .map_err(compute_err)?;
    Ok(NativeTensor::from_inner(out))
}

/// Fused Residual Add + RMSNorm: returns `{ residual: residual + delta, normed: rmsnorm(...) }`.
#[napi(js_name = "computeFusedResidualRmsnorm")]
pub fn compute_fused_residual_rmsnorm(
    env: Env,
    residual: &NativeTensor,
    delta: &NativeTensor,
    weight: &NativeTensor,
    eps: Option<f64>,
) -> Result<Object> {
    let ctx = cpu_ctx()?;
    let (new_residual, normed) = fused_residual_rmsnorm(
        &ctx,
        residual.tensor_ref()?,
        delta.tensor_ref()?,
        weight.tensor_ref()?,
        eps.unwrap_or(1e-6) as f32,
    )
    .map_err(compute_err)?;
    let mut obj = env.create_object()?;
    obj.set("residual", NativeTensor::from_inner(new_residual))?;
    obj.set("normed", NativeTensor::from_inner(normed))?;
    Ok(obj)
}

/// Fused elementwise `silu(gate) * up`.
#[napi(js_name = "computeFusedSiluMul")]
pub fn compute_fused_silu_mul(gate: &NativeTensor, up: &NativeTensor) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let out = fused_silu_mul(&ctx, gate.tensor_ref()?, up.tensor_ref()?).map_err(compute_err)?;
    Ok(NativeTensor::from_inner(out))
}

/// Packs 2D `[out_features, in_features]` weights into GGUF `Q4_0` wire blocks (`18B / 32e`).
#[napi(js_name = "computeGgufPackQ40")]
pub fn compute_gguf_pack_q4_0(w: &NativeTensor) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let out = pack_gguf_q4_0(&ctx, w.tensor_ref()?).map_err(compute_err)?;
    Ok(NativeTensor::from_inner(out))
}

/// Packs 2D `[out_features, in_features]` weights into GGUF `Q8_0` wire blocks (`34B / 32e`).
#[napi(js_name = "computeGgufPackQ80")]
pub fn compute_gguf_pack_q8_0(w: &NativeTensor) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let out = pack_gguf_q8_0(&ctx, w.tensor_ref()?).map_err(compute_err)?;
    Ok(NativeTensor::from_inner(out))
}

/// Packs 2D `[out_features, in_features]` weights into GGUF `Q4_K` super-blocks (`144B / 256e`).
#[napi(js_name = "computeGgufPackQ4K")]
pub fn compute_gguf_pack_q4_k(w: &NativeTensor) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let out = pack_gguf_q4_k(&ctx, w.tensor_ref()?).map_err(compute_err)?;
    Ok(NativeTensor::from_inner(out))
}

/// Packs 2D `[out_features, in_features]` weights into GGUF `Q6_K` super-blocks (`210B / 256e`).
#[napi(js_name = "computeGgufPackQ6K")]
pub fn compute_gguf_pack_q6_k(w: &NativeTensor) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let out = pack_gguf_q6_k(&ctx, w.tensor_ref()?).map_err(compute_err)?;
    Ok(NativeTensor::from_inner(out))
}

/// Unified GGUF weight-only block quantized linear (`q4_0` | `q8_0` | `q4_k` | `q6_k`).
#[napi(js_name = "computeGgufLinear")]
pub fn compute_gguf_linear(
    x: &NativeTensor,
    raw_blocks: &NativeTensor,
    out_features: u32,
    in_features: u32,
    scheme: String,
    bias: Option<&NativeTensor>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let quant_scheme = parse_gguf_scheme(&scheme)?;
    let b_ref = match bias {
        Some(b) => Some(b.tensor_ref()?),
        None => None,
    };
    let out = quantized_linear_gguf(
        &ctx,
        x.tensor_ref()?,
        raw_blocks.tensor_ref()?,
        out_features as usize,
        in_features as usize,
        quant_scheme,
        b_ref,
    )
    .map_err(compute_err)?;
    Ok(NativeTensor::from_inner(out))
}

/// Packs 2D `[out_features, in_features]` weights into canonical N-major Group-INT4 tensors.
/// Returns `{ qweight, scales, qzeros }` (`qzeros` is `null` when `symmetric` is `true`).
#[napi(js_name = "computeGroupInt4Pack")]
pub fn compute_group_int4_pack(
    env: Env,
    w: &NativeTensor,
    group_size: u32,
    symmetric: Option<bool>,
) -> Result<Object> {
    let ctx = cpu_ctx()?;
    let mut obj = env.create_object()?;
    if symmetric.unwrap_or(false) {
        let (qweight, scales) =
            pack_group_int4_weights_symmetric(&ctx, w.tensor_ref()?, group_size as usize)
                .map_err(compute_err)?;
        obj.set("qweight", NativeTensor::from_inner(qweight))?;
        obj.set("scales", NativeTensor::from_inner(scales))?;
        obj.set("qzeros", Null)?;
    } else {
        let (qweight, scales, qzeros) =
            pack_group_int4_weights(&ctx, w.tensor_ref()?, group_size as usize)
                .map_err(compute_err)?;
        obj.set("qweight", NativeTensor::from_inner(qweight))?;
        obj.set("scales", NativeTensor::from_inner(scales))?;
        obj.set("qzeros", NativeTensor::from_inner(qzeros))?;
    }
    Ok(obj)
}

/// Fused Group-INT4 dequant-linear (`y = x @ W_int4^T (+ bias)`).
#[napi(js_name = "computeGroupInt4Linear")]
pub fn compute_group_int4_linear(
    x: &NativeTensor,
    qweight: &NativeTensor,
    scales: &NativeTensor,
    group_size: u32,
    qzeros: Option<&NativeTensor>,
    bias: Option<&NativeTensor>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let qz_ref = match qzeros {
        Some(q) => Some(q.tensor_ref()?),
        None => None,
    };
    let b_ref = match bias {
        Some(b) => Some(b.tensor_ref()?),
        None => None,
    };
    let out = quantized_linear_group_int4(
        &ctx,
        x.tensor_ref()?,
        qweight.tensor_ref()?,
        scales.tensor_ref()?,
        qz_ref,
        group_size as usize,
        b_ref,
    )
    .map_err(compute_err)?;
    Ok(NativeTensor::from_inner(out))
}
