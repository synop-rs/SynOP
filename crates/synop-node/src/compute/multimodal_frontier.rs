//! Layer 1 (`synop-compute::multimodal_frontier_ops`) Node-API v9 bindings:
//! - Radial spatiotemporal sparse attention (`computeRadialSpatiotemporalAttn`)
//! - SVG2 semantic k-means block-sparse attention (`computeSvg2SemanticBlockSparseAttn`)
//! - SageAttention channel-smoothed INT8 quantized attention (`computeSageSmoothQuantAttn`)
//! - Token-and-Duration Transducer forward NLL & greedy decode
//!   (`computeTdtTransducerForwardLoss`, `computeTdtGreedyDecode`)
//! - FAST orthonormal DCT-II / IDCT-III quantized action codec
//!   (`computeFastDctActionEncode`, `computeFastDctActionDecode`)

use napi::bindgen_prelude::*;
use napi_derive::napi;

use synop_compute::{
    fast_dct_action_decode, fast_dct_action_encode, radial_spatiotemporal_attn,
    sage_smooth_quant_attn, svg2_semantic_block_sparse_attn, tdt_greedy_decode,
    tdt_transducer_forward_loss,
};

use crate::{compute_err, cpu_ctx, NativeTensor};

fn parse_positive_f32(val: f64, op_name: &str, arg_name: &str) -> Result<f32> {
    if !val.is_finite() || val <= 0.0 {
        return Err(Error::new(
            Status::InvalidArg,
            format!("{op_name} requires finite {arg_name} > 0, got {val}"),
        ));
    }
    let val_f32 = val as f32;
    if !val_f32.is_finite() || val_f32 <= 0.0 {
        return Err(Error::new(
            Status::InvalidArg,
            format!("{op_name} {arg_name} underflows or overflows f32: {val}"),
        ));
    }
    Ok(val_f32)
}

/// Output of single-utterance Token-and-Duration Transducer greedy decoding.
#[napi(object)]
pub struct TdtGreedyDecodeResult {
    pub tokens: Vec<u32>,
    pub frame_timestamps: Vec<u32>,
    pub frames_skipped: u32,
}

/// Hierarchical `O(N log N)` radial spatiotemporal sparse attention for 3D `(T, S)` sequences.
///
/// Returns `{ out: NativeTensor, activeDensity: number }`.
#[napi(js_name = "computeRadialSpatiotemporalAttn")]
#[allow(clippy::too_many_arguments)]
pub fn compute_radial_spatiotemporal_attn(
    env: Env,
    q: &NativeTensor,
    k: &NativeTensor,
    v: &NativeTensor,
    frames: u32,
    spatial_tokens: u32,
    base_band_width: u32,
    causal_temporal: Option<bool>,
) -> Result<Object> {
    let ctx = cpu_ctx()?;
    let (out, density) = radial_spatiotemporal_attn(
        &ctx,
        q.tensor_ref()?,
        k.tensor_ref()?,
        v.tensor_ref()?,
        frames as usize,
        spatial_tokens as usize,
        base_band_width as usize,
        causal_temporal.unwrap_or(false),
    )
    .map_err(compute_err)?;
    let mut obj = env.create_object()?;
    obj.set("out", NativeTensor::from_inner(out))?;
    obj.set("activeDensity", density as f64)?;
    Ok(obj)
}

/// Deterministic semantic k-means permutation + centroid-routed block-sparse attention (SVG2).
///
/// Returns `{ out: NativeTensor, activeDensity: number }`.
#[napi(js_name = "computeSvg2SemanticBlockSparseAttn")]
#[allow(clippy::too_many_arguments)]
pub fn compute_svg2_semantic_block_sparse_attn(
    env: Env,
    q: &NativeTensor,
    k: &NativeTensor,
    v: &NativeTensor,
    num_clusters: u32,
    top_k_clusters: u32,
    kmeans_iters: Option<u32>,
    causal: Option<bool>,
) -> Result<Object> {
    let ctx = cpu_ctx()?;
    let (out, density) = svg2_semantic_block_sparse_attn(
        &ctx,
        q.tensor_ref()?,
        k.tensor_ref()?,
        v.tensor_ref()?,
        num_clusters as usize,
        top_k_clusters as usize,
        kmeans_iters.unwrap_or(4) as usize,
        causal.unwrap_or(false),
    )
    .map_err(compute_err)?;
    let mut obj = env.create_object()?;
    obj.set("out", NativeTensor::from_inner(out))?;
    obj.set("activeDensity", density as f64)?;
    Ok(obj)
}

/// Channel-wise key outlier smoothing + per-block symmetric INT8 quantized attention (SageAttention).
#[napi(js_name = "computeSageSmoothQuantAttn")]
pub fn compute_sage_smooth_quant_attn(
    q: &NativeTensor,
    k: &NativeTensor,
    v: &NativeTensor,
    block_size: Option<u32>,
    causal: Option<bool>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let out = sage_smooth_quant_attn(
        &ctx,
        q.tensor_ref()?,
        k.tensor_ref()?,
        v.tensor_ref()?,
        block_size.unwrap_or(64) as usize,
        causal.unwrap_or(false),
    )
    .map_err(compute_err)?;
    Ok(NativeTensor::from_inner(out))
}

/// Exact log-space Token-and-Duration Transducer (TDT) forward negative log-likelihood loss.
#[napi(js_name = "computeTdtTransducerForwardLoss")]
#[allow(clippy::too_many_arguments)]
pub fn compute_tdt_transducer_forward_loss(
    token_logits: &NativeTensor,
    duration_logits: &NativeTensor,
    targets: Vec<Vec<u32>>,
    input_lengths: Vec<u32>,
    durations: Vec<u32>,
    blank_id: Option<u32>,
) -> Result<f64> {
    let ctx = cpu_ctx()?;
    let input_lengths_usize: Vec<usize> = input_lengths.into_iter().map(|v| v as usize).collect();
    let durations_usize: Vec<usize> = durations.into_iter().map(|v| v as usize).collect();
    let loss = tdt_transducer_forward_loss(
        &ctx,
        token_logits.tensor_ref()?,
        duration_logits.tensor_ref()?,
        &targets,
        &input_lengths_usize,
        &durations_usize,
        blank_id.unwrap_or(0),
    )
    .map_err(compute_err)?;
    Ok(loss as f64)
}

/// Single-utterance Token-and-Duration Transducer greedy decoding with multi-frame skipping.
#[napi(js_name = "computeTdtGreedyDecode")]
pub fn compute_tdt_greedy_decode(
    token_logits: &NativeTensor,
    duration_logits: &NativeTensor,
    durations: Vec<u32>,
    blank_id: Option<u32>,
    max_symbols_per_step: Option<u32>,
) -> Result<TdtGreedyDecodeResult> {
    let ctx = cpu_ctx()?;
    let durations_usize: Vec<usize> = durations.into_iter().map(|v| v as usize).collect();
    let (tokens, timestamps, skipped) = tdt_greedy_decode(
        &ctx,
        token_logits.tensor_ref()?,
        duration_logits.tensor_ref()?,
        &durations_usize,
        blank_id.unwrap_or(0),
        max_symbols_per_step.unwrap_or(10) as usize,
    )
    .map_err(compute_err)?;
    Ok(TdtGreedyDecodeResult {
        tokens,
        frame_timestamps: timestamps.into_iter().map(|t| t as u32).collect(),
        frames_skipped: skipped as u32,
    })
}

/// Orthonormal Type-II DCT action-chunk encoder along horizon axis `H` of `[B, H, A]`.
///
/// Returns `{ tokens: NativeTensor (int32), coeffs: NativeTensor (float32) }`.
#[napi(js_name = "computeFastDctActionEncode")]
pub fn compute_fast_dct_action_encode(
    env: Env,
    actions: &NativeTensor,
    scale: Option<f64>,
) -> Result<Object> {
    let ctx = cpu_ctx()?;
    let scale_f32 = parse_positive_f32(scale.unwrap_or(10.0), "fastDctActionEncode", "scale")?;
    let (tokens_i32, coeffs_f32) =
        fast_dct_action_encode(&ctx, actions.tensor_ref()?, scale_f32).map_err(compute_err)?;
    let mut obj = env.create_object()?;
    obj.set("tokens", NativeTensor::from_inner(tokens_i32))?;
    obj.set("coeffs", NativeTensor::from_inner(coeffs_f32))?;
    Ok(obj)
}

/// Dequantization + orthonormal Type-III IDCT action-chunk decoder along horizon axis `H`.
#[napi(js_name = "computeFastDctActionDecode")]
pub fn compute_fast_dct_action_decode(
    tokens: &NativeTensor,
    scale: Option<f64>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let scale_f32 = parse_positive_f32(scale.unwrap_or(10.0), "fastDctActionDecode", "scale")?;
    let out = fast_dct_action_decode(&ctx, tokens.tensor_ref()?, scale_f32).map_err(compute_err)?;
    Ok(NativeTensor::from_inner(out))
}
