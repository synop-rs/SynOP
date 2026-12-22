use napi::bindgen_prelude::*;
use napi_derive::napi;

use synop_compute::{
    AelifParams, FlashAttnCallDesc, QuantizedTensorQ4_0, SpikeResetMode, activation_bwd,
    adamw_step, adaptive_avg_pool2d, aelif_step, avg_pool2d, conv1d, conv2d,
    cross_entropy_fwd_bwd, flash_attn_dispatch, huber_loss_fwd_bwd, kl_div_fwd_bwd, lif_step_ex,
    lion_fused_step, max_pool2d, mse_loss_fwd_bwd, parallel_associative_scan, parallel_for_ctx,
    parallel_for_range, quantized_linear_q4_0, rand_rademacher_philox, rmsnorm_bwd, rope,
    sgd_fused_step, shared_cpu_bridge_ctx, softmax_bwd, ssm_scan, swiglu_bwd,
};
use synop_dtype::{PhiloxKey, RngDomain};

use crate::{NativeTensor, compute_err, cpu_ctx};

use super::helpers::parse_activation;

#[napi]
pub struct NativeFlashAttnDispatchResult {
    output: synop_compute::DenseTensor,
    lse: synop_compute::DenseTensor,
    selected_version: String,
    provider_name: String,
}

#[napi]
impl NativeFlashAttnDispatchResult {
    #[napi]
    pub fn output(&self) -> NativeTensor {
        NativeTensor::from_inner(self.output.clone())
    }
    #[napi]
    pub fn lse(&self) -> NativeTensor {
        NativeTensor::from_inner(self.lse.clone())
    }
    #[napi(getter)]
    pub fn selected_version(&self) -> String {
        self.selected_version.clone()
    }
    #[napi(getter)]
    pub fn provider_name(&self) -> String {
        self.provider_name.clone()
    }
}

#[napi]
#[allow(clippy::too_many_arguments)]
pub fn compute_flash_attn_dispatch(
    q: &NativeTensor,
    k: &NativeTensor,
    v: &NativeTensor,
    scale: f64,
    is_causal: Option<bool>,
    sliding_window: Option<u32>,
    logit_softcap: Option<f64>,
) -> Result<NativeFlashAttnDispatchResult> {
    let ctx = cpu_ctx()?;
    let desc = FlashAttnCallDesc {
        q: q.tensor_ref()?,
        k: k.tensor_ref()?,
        v: v.tensor_ref()?,
        is_causal: is_causal.unwrap_or(false),
        scale: scale as f32,
        sliding_window: sliding_window.map(|w| w as usize),
        logit_softcap: logit_softcap.map(|s| s as f32),
        requested_version: None,
    };
    let (o, lse, rec) = flash_attn_dispatch(&ctx, &desc).map_err(compute_err)?;
    Ok(NativeFlashAttnDispatchResult {
        output: o,
        lse,
        selected_version: format!("{:?}", rec.version),
        provider_name: rec.backend_name.to_string(),
    })
}

#[napi]
pub fn compute_rope(
    x: &NativeTensor,
    pos_offset: Option<u32>,
    theta: Option<f64>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        rope(
            &ctx,
            x.tensor_ref()?,
            theta.unwrap_or(10000.0) as f32,
            pos_offset.unwrap_or(0) as usize,
        )
        .map_err(compute_err)?,
    ))
}

#[napi]
#[allow(clippy::too_many_arguments)]
pub fn compute_conv1d(
    x: &NativeTensor,
    w: &NativeTensor,
    bias: Option<&NativeTensor>,
    stride: Option<u32>,
    padding: Option<u32>,
    dilation: Option<u32>,
    groups: Option<u32>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let b_ref = match bias {
        Some(b) => Some(b.tensor_ref()?),
        None => None,
    };
    Ok(NativeTensor::from_inner(
        conv1d(
            &ctx,
            x.tensor_ref()?,
            w.tensor_ref()?,
            b_ref,
            stride.unwrap_or(1) as usize,
            padding.unwrap_or(0) as usize,
            dilation.unwrap_or(1) as usize,
            groups.unwrap_or(1) as usize,
        )
        .map_err(compute_err)?,
    ))
}

#[napi]
#[allow(clippy::too_many_arguments)]
pub fn compute_conv2d(
    x: &NativeTensor,
    w: &NativeTensor,
    bias: Option<&NativeTensor>,
    stride: Option<Vec<u32>>,
    padding: Option<Vec<u32>>,
    dilation: Option<Vec<u32>>,
    groups: Option<u32>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let b_ref = match bias {
        Some(b) => Some(b.tensor_ref()?),
        None => None,
    };
    let s = stride.unwrap_or_else(|| vec![1, 1]);
    let p = padding.unwrap_or_else(|| vec![0, 0]);
    let d = dilation.unwrap_or_else(|| vec![1, 1]);
    if s.len() != 2 || p.len() != 2 || d.len() != 2 {
        return Err(Error::from_reason("stride/padding/dilation must be length-2 arrays"));
    }
    Ok(NativeTensor::from_inner(
        conv2d(
            &ctx,
            x.tensor_ref()?,
            w.tensor_ref()?,
            b_ref,
            [s[0] as usize, s[1] as usize],
            [p[0] as usize, p[1] as usize],
            [d[0] as usize, d[1] as usize],
            groups.unwrap_or(1) as usize,
        )
        .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_max_pool2d(
    x: &NativeTensor,
    kernel: Vec<u32>,
    stride: Option<Vec<u32>>,
    padding: Option<Vec<u32>>,
) -> Result<Vec<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let st = stride.unwrap_or_else(|| kernel.clone());
    let pd = padding.unwrap_or_else(|| vec![0, 0]);
    if kernel.len() != 2 || st.len() != 2 || pd.len() != 2 {
        return Err(Error::from_reason("kernel/stride/padding must be length-2 arrays"));
    }
    let (y, argmax) = max_pool2d(
        &ctx,
        x.tensor_ref()?,
        [kernel[0] as usize, kernel[1] as usize],
        [st[0] as usize, st[1] as usize],
        [pd[0] as usize, pd[1] as usize],
    )
    .map_err(compute_err)?;
    Ok(vec![
        NativeTensor::from_inner(y),
        NativeTensor::from_inner(argmax),
    ])
}

#[napi]
pub fn compute_avg_pool2d(
    x: &NativeTensor,
    kernel: Vec<u32>,
    stride: Option<Vec<u32>>,
    padding: Option<Vec<u32>>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let st = stride.unwrap_or_else(|| kernel.clone());
    let pd = padding.unwrap_or_else(|| vec![0, 0]);
    if kernel.len() != 2 || st.len() != 2 || pd.len() != 2 {
        return Err(Error::from_reason("kernel/stride/padding must be length-2 arrays"));
    }
    Ok(NativeTensor::from_inner(
        avg_pool2d(
            &ctx,
            x.tensor_ref()?,
            [kernel[0] as usize, kernel[1] as usize],
            [st[0] as usize, st[1] as usize],
            [pd[0] as usize, pd[1] as usize],
        )
        .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_adaptive_avg_pool2d(
    x: &NativeTensor,
    out_h: u32,
    out_w: u32,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        adaptive_avg_pool2d(&ctx, x.tensor_ref()?, [out_h as usize, out_w as usize])
            .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_ssm_scan(
    x: &NativeTensor,
    a: &NativeTensor,
    b_in: &NativeTensor,
    c_out: &NativeTensor,
) -> Result<Vec<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let (y, h) = ssm_scan(
        &ctx,
        x.tensor_ref()?,
        a.tensor_ref()?,
        b_in.tensor_ref()?,
        c_out.tensor_ref()?,
    )
    .map_err(compute_err)?;
    Ok(vec![
        NativeTensor::from_inner(y),
        NativeTensor::from_inner(h),
    ])
}

#[napi]
pub fn compute_parallel_associative_scan(
    a: &NativeTensor,
    b: &NativeTensor,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        parallel_associative_scan(&ctx, a.tensor_ref()?, b.tensor_ref()?).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_lif_step_ex(
    x: &NativeTensor,
    v_prev: &NativeTensor,
    beta_per_neuron: Float32Array,
    threshold_per_neuron: Float32Array,
    reset_mode: Option<String>,
) -> Result<Vec<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let rm = match reset_mode.as_deref().unwrap_or("soft").to_ascii_lowercase().as_str() {
        "soft" | "subtract" | "subtract_soft" => SpikeResetMode::SubtractSoft,
        "hard" | "zero" | "zero_hard" => SpikeResetMode::ZeroHard,
        other => return Err(Error::from_reason(format!("unknown SpikeResetMode '{other}'"))),
    };
    let (s, vn, vp) = lif_step_ex(
        &ctx,
        x.tensor_ref()?,
        v_prev.tensor_ref()?,
        beta_per_neuron.as_ref(),
        threshold_per_neuron.as_ref(),
        rm,
    )
    .map_err(compute_err)?;
    Ok(vec![
        NativeTensor::from_inner(s),
        NativeTensor::from_inner(vn),
        NativeTensor::from_inner(vp),
    ])
}

#[napi]
pub fn compute_aelif_step(
    current: &NativeTensor,
    v_prev: &NativeTensor,
    w_prev: &NativeTensor,
    preset: Option<String>,
) -> Result<Vec<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let p = match preset.as_deref().unwrap_or("adapting").to_ascii_lowercase().as_str() {
        "adapting" | "rs" => AelifParams::adapting(),
        "bursting" => AelifParams::bursting(),
        "tonic" => AelifParams::tonic(),
        other => return Err(Error::from_reason(format!("unknown AELIF preset '{other}'"))),
    };
    let (s, vn, wn, vp) =
        aelif_step(&ctx, current.tensor_ref()?, v_prev.tensor_ref()?, w_prev.tensor_ref()?, p)
            .map_err(compute_err)?;
    Ok(vec![
        NativeTensor::from_inner(s),
        NativeTensor::from_inner(vn),
        NativeTensor::from_inner(wn),
        NativeTensor::from_inner(vp),
    ])
}

#[napi]
pub fn compute_quantized_linear_q4_0(
    x: &NativeTensor,
    weight_f32: Float32Array,
    out_features: u32,
    in_features: u32,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let qw = QuantizedTensorQ4_0::quantize_from_f32(
        &ctx,
        out_features as usize,
        in_features as usize,
        weight_f32.as_ref(),
    )
    .map_err(compute_err)?;
    Ok(NativeTensor::from_inner(
        quantized_linear_q4_0(&ctx, x.tensor_ref()?, &qw).map_err(compute_err)?,
    ))
}

#[napi]
pub struct NativeLossGradResult {
    pub(super) loss: f64,
    pub(super) grad: synop_compute::DenseTensor,
}

#[napi]
impl NativeLossGradResult {
    #[napi(getter)]
    pub fn loss(&self) -> f64 {
        self.loss
    }
    #[napi]
    pub fn grad(&self) -> NativeTensor {
        NativeTensor::from_inner(self.grad.clone())
    }
}

#[napi]
pub fn compute_cross_entropy_fwd_bwd(
    logits: &NativeTensor,
    targets: Vec<i32>,
) -> Result<NativeLossGradResult> {
    let ctx = cpu_ctx()?;
    let t_ids =
        synop_compute::i32_tensor_from_slice(&ctx, &[targets.len() as i64], &targets)
            .map_err(compute_err)?;
    let (loss, grad) =
        cross_entropy_fwd_bwd(&ctx, logits.tensor_ref()?, &t_ids).map_err(compute_err)?;
    Ok(NativeLossGradResult {
        loss: loss as f64,
        grad,
    })
}

#[napi]
pub fn compute_mse_loss_fwd_bwd(
    pred: &NativeTensor,
    target: &NativeTensor,
) -> Result<NativeLossGradResult> {
    let ctx = cpu_ctx()?;
    let (loss, grad) =
        mse_loss_fwd_bwd(&ctx, pred.tensor_ref()?, target.tensor_ref()?).map_err(compute_err)?;
    Ok(NativeLossGradResult {
        loss: loss as f64,
        grad,
    })
}

#[napi]
pub fn compute_huber_loss_fwd_bwd(
    pred: &NativeTensor,
    target: &NativeTensor,
    delta: Option<f64>,
) -> Result<NativeLossGradResult> {
    let ctx = cpu_ctx()?;
    let (loss, grad) = huber_loss_fwd_bwd(
        &ctx,
        pred.tensor_ref()?,
        target.tensor_ref()?,
        delta.unwrap_or(1.0) as f32,
    )
    .map_err(compute_err)?;
    Ok(NativeLossGradResult {
        loss: loss as f64,
        grad,
    })
}

#[napi]
pub fn compute_kl_div_fwd_bwd(
    log_probs: &NativeTensor,
    target_probs: &NativeTensor,
) -> Result<NativeLossGradResult> {
    let ctx = cpu_ctx()?;
    let (loss, grad) =
        kl_div_fwd_bwd(&ctx, log_probs.tensor_ref()?, target_probs.tensor_ref()?)
            .map_err(compute_err)?;
    Ok(NativeLossGradResult {
        loss: loss as f64,
        grad,
    })
}

#[napi]
pub fn compute_activation_bwd(
    dy: &NativeTensor,
    x: &NativeTensor,
    kind: String,
    alpha: Option<f64>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let op = parse_activation(&kind, alpha.unwrap_or(0.01) as f32)?;
    Ok(NativeTensor::from_inner(
        activation_bwd(&ctx, dy.tensor_ref()?, x.tensor_ref()?, op).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_softmax_bwd(dy: &NativeTensor, y: &NativeTensor) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        softmax_bwd(&ctx, dy.tensor_ref()?, y.tensor_ref()?).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_rmsnorm_bwd(
    dy: &NativeTensor,
    x: &NativeTensor,
    w: &NativeTensor,
    rstd: &NativeTensor,
) -> Result<Vec<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let (dx, dw) =
        rmsnorm_bwd(&ctx, dy.tensor_ref()?, x.tensor_ref()?, w.tensor_ref()?, rstd.tensor_ref()?)
            .map_err(compute_err)?;
    Ok(vec![
        NativeTensor::from_inner(dx),
        NativeTensor::from_inner(dw),
    ])
}

#[napi]
pub fn compute_swiglu_bwd(
    dy: &NativeTensor,
    gate: &NativeTensor,
    up: &NativeTensor,
) -> Result<Vec<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let (dg, du) =
        swiglu_bwd(&ctx, dy.tensor_ref()?, gate.tensor_ref()?, up.tensor_ref()?)
            .map_err(compute_err)?;
    Ok(vec![
        NativeTensor::from_inner(dg),
        NativeTensor::from_inner(du),
    ])
}

#[napi]
#[allow(clippy::too_many_arguments)]
pub fn compute_adamw_step(
    param: &mut NativeTensor,
    grad: &NativeTensor,
    m: &mut NativeTensor,
    v: &mut NativeTensor,
    lr: f64,
    beta1: Option<f64>,
    beta2: Option<f64>,
    eps: Option<f64>,
    weight_decay: Option<f64>,
    step: Option<u32>,
) -> Result<()> {
    let ctx = cpu_ctx()?;
    adamw_step(
        &ctx,
        param.tensor_mut()?,
        grad.tensor_ref()?,
        m.tensor_mut()?,
        v.tensor_mut()?,
        lr as f32,
        beta1.unwrap_or(0.9) as f32,
        beta2.unwrap_or(0.999) as f32,
        eps.unwrap_or(1e-8) as f32,
        weight_decay.unwrap_or(0.01) as f32,
        step.unwrap_or(1),
    )
    .map_err(compute_err)
}

#[napi]
#[allow(clippy::too_many_arguments)]
pub fn compute_sgd_fused_step(
    param: &mut NativeTensor,
    grad: &NativeTensor,
    velocity: &mut NativeTensor,
    lr: f64,
    momentum: Option<f64>,
    dampening: Option<f64>,
    weight_decay: Option<f64>,
    nesterov: Option<bool>,
    step: Option<u32>,
) -> Result<()> {
    let ctx = cpu_ctx()?;
    sgd_fused_step(
        &ctx,
        param.tensor_mut()?,
        grad.tensor_ref()?,
        velocity.tensor_mut()?,
        lr as f32,
        momentum.unwrap_or(0.0) as f32,
        dampening.unwrap_or(0.0) as f32,
        weight_decay.unwrap_or(0.0) as f32,
        nesterov.unwrap_or(false),
        step.unwrap_or(1),
    )
    .map_err(compute_err)
}

#[napi]
#[allow(clippy::too_many_arguments)]
pub fn compute_lion_fused_step(
    param: &mut NativeTensor,
    grad: &NativeTensor,
    m: &mut NativeTensor,
    lr: f64,
    beta1: Option<f64>,
    beta2: Option<f64>,
    weight_decay: Option<f64>,
) -> Result<()> {
    let ctx = cpu_ctx()?;
    lion_fused_step(
        &ctx,
        param.tensor_mut()?,
        grad.tensor_ref()?,
        m.tensor_mut()?,
        lr as f32,
        beta1.unwrap_or(0.9) as f32,
        beta2.unwrap_or(0.99) as f32,
        weight_decay.unwrap_or(0.0) as f32,
    )
    .map_err(compute_err)
}

#[napi]
pub fn compute_rand_rademacher(shape: Vec<i64>, seed: Option<BigInt>) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let key = PhiloxKey::from_seed_domain(seed.map_or(42, |b| b.get_u64().1), RngDomain::SKETCH_LINALG);
    Ok(NativeTensor::from_inner(
        rand_rademacher_philox(&ctx, &shape, key).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_parallel_sum_squares(values: Float32Array, min_chunk: Option<u32>) -> Result<f64> {
    let ctx = shared_cpu_bridge_ctx().map_err(compute_err)?;
    let slice = values.as_ref();
    let chunk = min_chunk.unwrap_or(64).max(1) as usize;
    let p1 = std::sync::Mutex::new(0.0f64);
    parallel_for_range(slice.len(), chunk, |s, e| {
        let loc: f64 = slice[s..e].iter().map(|&v| (v as f64) * (v as f64)).sum();
        *p1.lock().unwrap() += loc;
    });
    let p2 = std::sync::Mutex::new(0.0f64);
    parallel_for_ctx(&ctx, slice.len(), chunk, |s, e| {
        let loc: f64 = slice[s..e].iter().map(|&v| (v as f64) * (v as f64)).sum();
        *p2.lock().unwrap() += loc;
    });
    let v1 = *p1.lock().unwrap();
    let v2 = *p2.lock().unwrap();
    Ok(0.5 * (v1 + v2))
}
