use napi::bindgen_prelude::*;
use napi_derive::napi;

use synop_compute::{
    BinaryBroadcastOp, Generator, GeneratorArg, add_gumbel_noise_f64, batchnorm2d_bwd, bias_bwd,
    binary_broadcast_bwd, conv1d_bwd, conv2d_bwd, embedding_bwd, geglu_bwd, groupnorm_bwd,
    index_select_bwd, layernorm_bwd, log_softmax_bwd, logsumexp_dim_bwd, max_min_dim_bwd,
    multinomial_rows, prelu_bwd, rand_like, rand_uniform_philox, randint_vec, randn_like,
    randn_philox, rope_bwd, sample_categorical_probs_f64, sample_gumbel_max_logits,
    sample_logit_normal_timesteps, sample_lossless_residual_f64, sdpa_bwd, slice_dim_bwd,
    ssm_scan_bwd, sum_mean_dim_bwd, unary_math_bwd, var_dim_bwd, where_select_bwd,
};
use synop_dtype::{PhiloxKey, PhiloxRng, RngDomain};

use crate::{NativeTensor, compute_err, cpu_ctx};

use super::helpers::{parse_unary, parse_usize2, resolve_dim};
use super::result_types_and_nn::{NativeConvBwdResult, SampleGumbelMaxResult};

// ============================================================================
// RNG & Sampling Ops
// ============================================================================

#[napi]
pub fn compute_multinomial_rows(
    probs_2d: Float32Array,
    rows: u32,
    cols: u32,
    num_samples: u32,
    replacement: Option<bool>,
    seed: Option<BigInt>,
) -> Result<Vec<Vec<u32>>> {
    let mut gen = Generator::manual_seed(seed.map_or(42, |b| b.get_u64().1));
    multinomial_rows(
        probs_2d.as_ref(),
        rows as usize,
        cols as usize,
        num_samples as usize,
        replacement.unwrap_or(true),
        &mut gen,
    )
    .map_err(compute_err)
}

#[napi]
pub fn compute_add_gumbel_noise(
    logits: Float32Array,
    temperature: Option<f64>,
    seed: Option<BigInt>,
    nonce: Option<BigInt>,
) -> Float64Array {
    let key = PhiloxKey::from_u64(
        seed.map_or(42, |b| b.get_u64().1),
        nonce.map_or(0, |b| b.get_u64().1),
    );
    Float64Array::new(add_gumbel_noise_f64(
        logits.as_ref(),
        temperature.unwrap_or(1.0) as f32,
        key,
    ))
}

#[napi]
pub fn compute_rand_uniform_philox(
    shape: Vec<i64>,
    low: Option<f64>,
    high: Option<f64>,
    seed: Option<BigInt>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let key = PhiloxKey::from_seed_domain(
        seed.map_or(42, |b| b.get_u64().1),
        RngDomain::WEIGHT_INIT,
    );
    Ok(NativeTensor::from_inner(
        rand_uniform_philox(
            &ctx,
            &shape,
            key,
            low.unwrap_or(0.0) as f32,
            high.unwrap_or(1.0) as f32,
        )
        .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_randn_philox(
    shape: Vec<i64>,
    mean: Option<f64>,
    std: Option<f64>,
    seed: Option<BigInt>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let key = PhiloxKey::from_seed_domain(
        seed.map_or(42, |b| b.get_u64().1),
        RngDomain::WEIGHT_INIT,
    );
    Ok(NativeTensor::from_inner(
        randn_philox(
            &ctx,
            &shape,
            key,
            mean.unwrap_or(0.0) as f32,
            std.unwrap_or(1.0) as f32,
        )
        .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_rand_like(
    template: &NativeTensor,
    seed: Option<BigInt>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let mut g = Generator::manual_seed(seed.map_or(42, |b| b.get_u64().1));
    Ok(NativeTensor::from_inner(
        rand_like(&ctx, template.tensor_ref()?, GeneratorArg::Single(&mut g))
            .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_randn_like(
    template: &NativeTensor,
    seed: Option<BigInt>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let mut g = Generator::manual_seed(seed.map_or(42, |b| b.get_u64().1));
    Ok(NativeTensor::from_inner(
        randn_like(&ctx, template.tensor_ref()?, GeneratorArg::Single(&mut g))
            .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_randint_vec(
    low: i64,
    high: i64,
    count: u32,
    seed: Option<BigInt>,
) -> Result<Vec<i64>> {
    let mut g = Generator::manual_seed(seed.map_or(42, |b| b.get_u64().1));
    randint_vec(low, high, count as usize, &mut g).map_err(compute_err)
}

#[napi]
pub fn compute_sample_categorical_probs_f64(
    probs: Float64Array,
    seed: Option<BigInt>,
) -> Option<u32> {
    let mut rng = PhiloxRng::from_seed(
        seed.map_or(42, |b| b.get_u64().1),
        RngDomain::TOKEN_SAMPLE,
    );
    sample_categorical_probs_f64(probs.as_ref(), &mut rng).map(|i| i as u32)
}

#[napi]
pub fn compute_sample_gumbel_max_logits(
    logits: Float32Array,
    temperature: Option<f64>,
    forbidden_token: Option<u32>,
    seed: Option<BigInt>,
) -> Result<SampleGumbelMaxResult> {
    let key = PhiloxKey::from_seed_domain(
        seed.map_or(42, |b| b.get_u64().1),
        RngDomain::TOKEN_SAMPLE,
    );
    let (token, score) = sample_gumbel_max_logits(
        logits.as_ref(),
        temperature.unwrap_or(1.0) as f32,
        forbidden_token,
        key,
    )
    .map_err(compute_err)?;
    Ok(SampleGumbelMaxResult {
        token,
        score: score as f64,
    })
}

#[napi]
pub fn compute_sample_lossless_residual_f64(
    target_probs: Float32Array,
    rejected_tok: u32,
    rejected_q: f64,
    draft_dist: Option<Float32Array>,
    seed: Option<BigInt>,
) -> u32 {
    let mut rng = PhiloxRng::from_seed(
        seed.map_or(42, |b| b.get_u64().1),
        RngDomain::SPEC_VERIFY,
    );
    let draft_slice = draft_dist.as_ref().map(AsRef::as_ref);
    sample_lossless_residual_f64(
        target_probs.as_ref(),
        draft_slice,
        rejected_tok as usize,
        rejected_q as f32,
        &mut rng,
    )
}

#[napi]
pub fn compute_sample_logit_normal_timesteps(
    count: u32,
    mean: Option<f64>,
    std: Option<f64>,
    seed: Option<BigInt>,
    step_idx: Option<BigInt>,
) -> Float32Array {
    Float32Array::new(sample_logit_normal_timesteps(
        count as usize,
        mean.unwrap_or(0.0) as f32,
        std.unwrap_or(1.0) as f32,
        seed.map_or(42, |b| b.get_u64().1),
        step_idx.map_or(0, |b| b.get_u64().1),
    ))
}

// ============================================================================
// Standalone Backward Kernels
// ============================================================================

#[napi]
pub fn compute_unary_math_bwd(
    dy: &NativeTensor,
    x: &NativeTensor,
    op: String,
    p1: Option<f64>,
    p2: Option<f64>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let uop = parse_unary(&op, p1.unwrap_or(0.0) as f32, p2.unwrap_or(1.0) as f32)?;
    Ok(NativeTensor::from_inner(
        unary_math_bwd(&ctx, dy.tensor_ref()?, x.tensor_ref()?, uop).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_binary_broadcast_bwd(
    dy: &NativeTensor,
    a: &NativeTensor,
    b: &NativeTensor,
    op: String,
) -> Result<Vec<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let bo = match op.to_ascii_lowercase().as_str() {
        "add" => BinaryBroadcastOp::Add,
        "sub" => BinaryBroadcastOp::Sub,
        "mul" => BinaryBroadcastOp::Mul,
        "div" => BinaryBroadcastOp::Div,
        other => {
            return Err(Error::new(
                Status::InvalidArg,
                format!("unknown binary_broadcast_bwd op '{other}'"),
            ));
        }
    };
    let (da, db) = binary_broadcast_bwd(&ctx, dy.tensor_ref()?, a.tensor_ref()?, b.tensor_ref()?, bo)
        .map_err(compute_err)?;
    Ok(vec![
        NativeTensor::from_inner(da),
        NativeTensor::from_inner(db),
    ])
}

#[napi]
pub fn compute_log_softmax_bwd(dy: &NativeTensor, y: &NativeTensor) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        log_softmax_bwd(&ctx, dy.tensor_ref()?, y.tensor_ref()?).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_logsumexp_dim_bwd(
    dy: &NativeTensor,
    x: &NativeTensor,
    lse: &NativeTensor,
    dim: i32,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let xr = x.tensor_ref()?;
    let d = resolve_dim(xr.rank(), dim)?;
    Ok(NativeTensor::from_inner(
        logsumexp_dim_bwd(&ctx, dy.tensor_ref()?, xr, lse.tensor_ref()?, d).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_layernorm_bwd(
    dy: &NativeTensor,
    x: &NativeTensor,
    gamma: &NativeTensor,
    mean: &NativeTensor,
    rstd: &NativeTensor,
) -> Result<Vec<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let (dx, dg, db) = layernorm_bwd(
        &ctx,
        dy.tensor_ref()?,
        x.tensor_ref()?,
        gamma.tensor_ref()?,
        mean.tensor_ref()?,
        rstd.tensor_ref()?,
    )
    .map_err(compute_err)?;
    Ok(vec![
        NativeTensor::from_inner(dx),
        NativeTensor::from_inner(dg),
        NativeTensor::from_inner(db),
    ])
}

#[napi]
pub fn compute_groupnorm_bwd(
    dy: &NativeTensor,
    x: &NativeTensor,
    gamma: &NativeTensor,
    mean: &NativeTensor,
    rstd: &NativeTensor,
    num_groups: u32,
) -> Result<Vec<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let (dx, dg, db) = groupnorm_bwd(
        &ctx,
        dy.tensor_ref()?,
        x.tensor_ref()?,
        gamma.tensor_ref()?,
        mean.tensor_ref()?,
        rstd.tensor_ref()?,
        num_groups as usize,
    )
    .map_err(compute_err)?;
    Ok(vec![
        NativeTensor::from_inner(dx),
        NativeTensor::from_inner(dg),
        NativeTensor::from_inner(db),
    ])
}

#[napi]
pub fn compute_batchnorm2d_bwd(
    dy: &NativeTensor,
    x: &NativeTensor,
    gamma: &NativeTensor,
    save_mean: &NativeTensor,
    save_rstd: &NativeTensor,
) -> Result<Vec<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let (dx, dg, db) = batchnorm2d_bwd(
        &ctx,
        dy.tensor_ref()?,
        x.tensor_ref()?,
        gamma.tensor_ref()?,
        save_mean.tensor_ref()?,
        save_rstd.tensor_ref()?,
    )
    .map_err(compute_err)?;
    Ok(vec![
        NativeTensor::from_inner(dx),
        NativeTensor::from_inner(dg),
        NativeTensor::from_inner(db),
    ])
}

#[napi]
pub fn compute_geglu_bwd(
    dy: &NativeTensor,
    gate: &NativeTensor,
    up: &NativeTensor,
) -> Result<Vec<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let (dg, du) =
        geglu_bwd(&ctx, dy.tensor_ref()?, gate.tensor_ref()?, up.tensor_ref()?)
            .map_err(compute_err)?;
    Ok(vec![
        NativeTensor::from_inner(dg),
        NativeTensor::from_inner(du),
    ])
}

#[napi]
pub fn compute_prelu_bwd(
    dy: &NativeTensor,
    x: &NativeTensor,
    weight: &NativeTensor,
) -> Result<Vec<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let (dx, dw) =
        prelu_bwd(&ctx, dy.tensor_ref()?, x.tensor_ref()?, weight.tensor_ref()?)
            .map_err(compute_err)?;
    Ok(vec![
        NativeTensor::from_inner(dx),
        NativeTensor::from_inner(dw),
    ])
}

#[napi]
pub fn compute_bias_bwd(dy: &NativeTensor, axis: i32) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let dyr = dy.tensor_ref()?;
    let d = resolve_dim(dyr.rank(), axis)?;
    Ok(NativeTensor::from_inner(
        bias_bwd(&ctx, dyr, d).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_rope_bwd(
    dy: &NativeTensor,
    theta: Option<f64>,
    pos_offset: Option<u32>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        rope_bwd(
            &ctx,
            dy.tensor_ref()?,
            theta.unwrap_or(10000.0) as f32,
            pos_offset.unwrap_or(0) as usize,
        )
        .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_sum_mean_dim_bwd(
    dy: &NativeTensor,
    in_dims: Vec<i64>,
    dim: i32,
    is_mean: Option<bool>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let d = resolve_dim(in_dims.len(), dim)?;
    Ok(NativeTensor::from_inner(
        sum_mean_dim_bwd(&ctx, dy.tensor_ref()?, &in_dims, d, is_mean.unwrap_or(false))
            .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_var_dim_bwd(
    dy: &NativeTensor,
    x: &NativeTensor,
    dim: i32,
    unbiased: Option<bool>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let xr = x.tensor_ref()?;
    let d = resolve_dim(xr.rank(), dim)?;
    Ok(NativeTensor::from_inner(
        var_dim_bwd(&ctx, dy.tensor_ref()?, xr, d, unbiased.unwrap_or(true)).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_max_min_dim_bwd(
    dy: &NativeTensor,
    indices: &NativeTensor,
    in_dims: Vec<i64>,
    dim: i32,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let d = resolve_dim(in_dims.len(), dim)?;
    Ok(NativeTensor::from_inner(
        max_min_dim_bwd(&ctx, dy.tensor_ref()?, indices.tensor_ref()?, &in_dims, d)
            .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_slice_dim_bwd(
    dy: &NativeTensor,
    in_dims: Vec<i64>,
    dim: i32,
    start: u32,
    end: u32,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let d = resolve_dim(in_dims.len(), dim)?;
    Ok(NativeTensor::from_inner(
        slice_dim_bwd(
            &ctx,
            dy.tensor_ref()?,
            &in_dims,
            d,
            start as usize,
            end as usize,
        )
        .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_index_select_bwd(
    dy: &NativeTensor,
    indices: &NativeTensor,
    in_dims: Vec<i64>,
    dim: i32,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let d = resolve_dim(in_dims.len(), dim)?;
    Ok(NativeTensor::from_inner(
        index_select_bwd(&ctx, dy.tensor_ref()?, indices.tensor_ref()?, &in_dims, d)
            .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_where_select_bwd(
    dy: &NativeTensor,
    mask: &NativeTensor,
) -> Result<Vec<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let (dx, dy_in) =
        where_select_bwd(&ctx, dy.tensor_ref()?, mask.tensor_ref()?).map_err(compute_err)?;
    Ok(vec![
        NativeTensor::from_inner(dx),
        NativeTensor::from_inner(dy_in),
    ])
}

#[napi]
pub fn compute_ssm_scan_bwd(
    dy: &NativeTensor,
    x: &NativeTensor,
    a: &NativeTensor,
    b_in: &NativeTensor,
    c_out: &NativeTensor,
    h_states: &NativeTensor,
) -> Result<Vec<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let (dx, da, db, dc) = ssm_scan_bwd(
        &ctx,
        dy.tensor_ref()?,
        x.tensor_ref()?,
        a.tensor_ref()?,
        b_in.tensor_ref()?,
        c_out.tensor_ref()?,
        h_states.tensor_ref()?,
    )
    .map_err(compute_err)?;
    Ok(vec![
        NativeTensor::from_inner(dx),
        NativeTensor::from_inner(da),
        NativeTensor::from_inner(db),
        NativeTensor::from_inner(dc),
    ])
}

#[napi]
#[allow(clippy::too_many_arguments)]
pub fn compute_sdpa_bwd(
    do_t: &NativeTensor,
    q: &NativeTensor,
    k: &NativeTensor,
    v: &NativeTensor,
    o: &NativeTensor,
    lse: &NativeTensor,
    is_causal: Option<bool>,
) -> Result<Vec<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let (dq, dk, dv) = sdpa_bwd(
        &ctx,
        do_t.tensor_ref()?,
        q.tensor_ref()?,
        k.tensor_ref()?,
        v.tensor_ref()?,
        o.tensor_ref()?,
        lse.tensor_ref()?,
        is_causal.unwrap_or(false),
    )
    .map_err(compute_err)?;
    Ok(vec![
        NativeTensor::from_inner(dq),
        NativeTensor::from_inner(dk),
        NativeTensor::from_inner(dv),
    ])
}

#[napi]
pub fn compute_embedding_bwd(
    dout: &NativeTensor,
    ids: &NativeTensor,
    vocab: u32,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        embedding_bwd(&ctx, dout.tensor_ref()?, ids.tensor_ref()?, vocab as usize)
            .map_err(compute_err)?,
    ))
}

#[napi]
#[allow(clippy::too_many_arguments)]
pub fn compute_conv1d_bwd(
    dy: &NativeTensor,
    x: &NativeTensor,
    w: &NativeTensor,
    has_bias: Option<bool>,
    stride: Option<u32>,
    padding: Option<u32>,
    dilation: Option<u32>,
    groups: Option<u32>,
) -> Result<NativeConvBwdResult> {
    let ctx = cpu_ctx()?;
    let (dx, dw, db) = conv1d_bwd(
        &ctx,
        dy.tensor_ref()?,
        x.tensor_ref()?,
        w.tensor_ref()?,
        has_bias.unwrap_or(false),
        stride.unwrap_or(1) as usize,
        padding.unwrap_or(0) as usize,
        dilation.unwrap_or(1) as usize,
        groups.unwrap_or(1) as usize,
    )
    .map_err(compute_err)?;
    Ok(NativeConvBwdResult { dx, dw, db })
}

#[napi]
#[allow(clippy::too_many_arguments)]
pub fn compute_conv2d_bwd(
    dy: &NativeTensor,
    x: &NativeTensor,
    w: &NativeTensor,
    has_bias: Option<bool>,
    stride: Option<Vec<u32>>,
    padding: Option<Vec<u32>>,
    dilation: Option<Vec<u32>>,
    groups: Option<u32>,
) -> Result<NativeConvBwdResult> {
    let ctx = cpu_ctx()?;
    let s = stride.unwrap_or_else(|| vec![1, 1]);
    let p = padding.unwrap_or_else(|| vec![0, 0]);
    let d = dilation.unwrap_or_else(|| vec![1, 1]);
    let (dx, dw, db) = conv2d_bwd(
        &ctx,
        dy.tensor_ref()?,
        x.tensor_ref()?,
        w.tensor_ref()?,
        has_bias.unwrap_or(false),
        parse_usize2(&s, "stride")?,
        parse_usize2(&p, "padding")?,
        parse_usize2(&d, "dilation")?,
        groups.unwrap_or(1) as usize,
    )
    .map_err(compute_err)?;
    Ok(NativeConvBwdResult { dx, dw, db })
}
