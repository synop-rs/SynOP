use napi::bindgen_prelude::*;
use napi_derive::napi;

use synop_compute::{
    C64, LogSemiringMode, VoxelRulebook, WindowKind, ball_query_gpu, bce_with_logits_fwd_bwd,
    bitpacked_spike_matmul, cosine_embedding_loss_fwd_bwd, cross_entropy_ex_fwd_bwd,
    ctc_loss_fwd_bwd, e3_cg_tp, eligibility_trace_update, fft_1d, fft_2d, gcn_aggregate,
    l1_loss_fwd_bwd, log_semiring_dp_scan, make_window, margin_ranking_loss_fwd_bwd,
    nerf_volume_render_bwd_tensor, nll_loss_fwd_bwd, pack_spikes_bitpacked1, scatter_sum_gpu,
    smooth_l1_loss_fwd_bwd, sparse_conv3d_rulebook, sparse_conv3d_rulebook_bwd, spectral_conv1d,
    spectral_conv2d_fwd, spherical_harmonics_l012, triplet_margin_loss_fwd_bwd,
    ttt_linear_inner_step, unpack_spikes_bitpacked1,
};

use crate::{NativeTensor, compute_err, cpu_ctx};

use super::attention_fused::NativeLossGradResult;
use super::helpers::{parse_coords4, parse_loss_reduction, parse_usize3};
use super::result_types_and_nn::{
    EligibilityTraceUpdateResult, FftComplexResult, LogSemiringDpScanResult,
    NativeBitpackedSpikeMatmulResult, NativeConvBwdResult, NativePairLossGradResult,
    NativeTripletLossGradResult,
};

// ============================================================================
// Spectral, Equivariant, Graph, SNN, TTT, Sparse 3D, NeRF & Specialized Ops
// ============================================================================

#[napi]
pub fn compute_fft_1d(
    real: Float64Array,
    imag: Float64Array,
    inverse: Option<bool>,
) -> Result<FftComplexResult> {
    let r = real.as_ref();
    let im = imag.as_ref();
    if r.len() != im.len() {
        return Err(Error::new(
            Status::InvalidArg,
            "real and imag length mismatch",
        ));
    }
    let inp: Vec<C64> = r.iter().zip(im.iter()).map(|(&re, &i)| C64::new(re, i)).collect();
    let out = fft_1d(&inp, inverse.unwrap_or(false));
    Ok(FftComplexResult {
        real: Float64Array::new(out.iter().map(|c| c.re).collect()),
        imag: Float64Array::new(out.iter().map(|c| c.im).collect()),
    })
}

#[napi]
pub fn compute_fft_2d(
    real: Float64Array,
    imag: Float64Array,
    rows: u32,
    cols: u32,
    inverse: Option<bool>,
) -> Result<FftComplexResult> {
    let r = real.as_ref();
    let im = imag.as_ref();
    let expected = (rows as usize) * (cols as usize);
    if r.len() != im.len() || r.len() != expected {
        return Err(Error::new(Status::InvalidArg, "fft_2d shape mismatch"));
    }
    let inp: Vec<C64> = r.iter().zip(im.iter()).map(|(&re, &i)| C64::new(re, i)).collect();
    let out = fft_2d(&inp, rows as usize, cols as usize, inverse.unwrap_or(false))
        .map_err(compute_err)?;
    Ok(FftComplexResult {
        real: Float64Array::new(out.iter().map(|c| c.re).collect()),
        imag: Float64Array::new(out.iter().map(|c| c.im).collect()),
    })
}

#[napi]
pub fn compute_make_window(kind: String, win_length: u32) -> Result<Float64Array> {
    let wk = match kind.to_ascii_lowercase().as_str() {
        "hann" => WindowKind::Hann,
        "hamming" => WindowKind::Hamming,
        "blackman" => WindowKind::Blackman,
        "rectangular" | "rect" => WindowKind::Rectangular,
        other => {
            return Err(Error::new(
                Status::InvalidArg,
                format!("unknown WindowKind '{other}'"),
            ));
        }
    };
    Ok(Float64Array::new(make_window(wk, win_length as usize)))
}

#[napi]
pub fn compute_spectral_conv1d(
    x: &NativeTensor,
    w_real: &NativeTensor,
    w_imag: &NativeTensor,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        spectral_conv1d(&ctx, x.tensor_ref()?, w_real.tensor_ref()?, w_imag.tensor_ref()?)
            .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_spectral_conv2d(
    x: &NativeTensor,
    w_re: &NativeTensor,
    w_im: &NativeTensor,
    modes_h: u32,
    modes_w: u32,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        spectral_conv2d_fwd(
            &ctx,
            x.tensor_ref()?,
            w_re.tensor_ref()?,
            w_im.tensor_ref()?,
            modes_h as usize,
            modes_w as usize,
        )
        .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_spherical_harmonics_l012(coords: &NativeTensor) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        spherical_harmonics_l012(&ctx, coords.tensor_ref()?).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_e3_cg_tp(
    x: &NativeTensor,
    y_sh: &NativeTensor,
    w: &NativeTensor,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        e3_cg_tp(&ctx, x.tensor_ref()?, y_sh.tensor_ref()?, w.tensor_ref()?)
            .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_gcn_aggregate(
    x: &NativeTensor,
    edge_src: &NativeTensor,
    edge_dst: &NativeTensor,
    edge_weight: &NativeTensor,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        gcn_aggregate(
            &ctx,
            x.tensor_ref()?,
            edge_src.tensor_ref()?,
            edge_dst.tensor_ref()?,
            edge_weight.tensor_ref()?,
        )
        .map_err(compute_err)?,
    ))
}

#[napi]
#[allow(clippy::too_many_arguments)]
pub fn compute_ttt_linear_inner_step(
    xk: &NativeTensor,
    xv: &NativeTensor,
    xq: &NativeTensor,
    w_fast: &NativeTensor,
    b_fast: &NativeTensor,
    eta: Float32Array,
    eps: Option<f64>,
) -> Result<Vec<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let (out, wn, bn) = ttt_linear_inner_step(
        &ctx,
        xk.tensor_ref()?,
        xv.tensor_ref()?,
        xq.tensor_ref()?,
        w_fast.tensor_ref()?,
        b_fast.tensor_ref()?,
        eta.as_ref(),
        eps.unwrap_or(1e-5) as f32,
    )
    .map_err(compute_err)?;
    Ok(vec![
        NativeTensor::from_inner(out),
        NativeTensor::from_inner(wn),
        NativeTensor::from_inner(bn),
    ])
}

#[napi]
pub fn compute_log_semiring_dp_scan(
    emissions: Float32Array,
    transitions: Float32Array,
    init_scores: Float32Array,
    t_len: u32,
    num_states: u32,
    mode: Option<String>,
) -> Result<LogSemiringDpScanResult> {
    let m = match mode.as_deref().unwrap_or("logsumexp").to_ascii_lowercase().as_str() {
        "logsumexp" | "forward" => LogSemiringMode::LogSumExp,
        "maxplus" | "viterbi" => LogSemiringMode::MaxPlus,
        other => {
            return Err(Error::new(
                Status::InvalidArg,
                format!("unknown LogSemiringMode '{other}'"),
            ));
        }
    };
    let (scores, backptrs) = log_semiring_dp_scan(
        emissions.as_ref(),
        transitions.as_ref(),
        init_scores.as_ref(),
        t_len as usize,
        num_states as usize,
        m,
    )
    .map_err(compute_err)?;
    Ok(LogSemiringDpScanResult {
        scores: Float32Array::new(scores),
        backpointers: backptrs.into_iter().map(|i| i as u32).collect(),
    })
}

#[napi]
pub fn compute_pack_spikes_bitpacked1(
    spikes: Float32Array,
    rows: u32,
    cols: u32,
) -> Result<Vec<BigInt>> {
    let words = pack_spikes_bitpacked1(spikes.as_ref(), rows as usize, cols as usize)
        .map_err(compute_err)?;
    Ok(words.into_iter().map(BigInt::from).collect())
}

#[napi]
pub fn compute_unpack_spikes_bitpacked1(
    packed: Vec<BigInt>,
    rows: u32,
    cols: u32,
) -> Result<Float32Array> {
    let words: Vec<u64> = packed.into_iter().map(|b| b.get_u64().1).collect();
    let out = unpack_spikes_bitpacked1(&words, rows as usize, cols as usize).map_err(compute_err)?;
    Ok(Float32Array::new(out))
}

#[napi]
pub fn compute_bitpacked_spike_matmul(
    packed_spikes: Vec<BigInt>,
    m: u32,
    k: u32,
    weight: &NativeTensor,
) -> Result<NativeBitpackedSpikeMatmulResult> {
    let ctx = cpu_ctx()?;
    let words: Vec<u64> = packed_spikes.into_iter().map(|b| b.get_u64().1).collect();
    let (output, active) =
        bitpacked_spike_matmul(&ctx, &words, m as usize, k as usize, weight.tensor_ref()?)
            .map_err(compute_err)?;
    Ok(NativeBitpackedSpikeMatmulResult {
        output,
        active_spikes: active as u32,
    })
}

#[napi]
#[allow(clippy::too_many_arguments)]
pub fn compute_eligibility_trace_update(
    e_pre: Float32Array,
    elig: Float32Array,
    dw_accum: Float32Array,
    x_pre: Float32Array,
    pseudo_deriv_post: Float32Array,
    learning_signal_post: Float32Array,
    decay_pre: f64,
    decay_elig: f64,
) -> Result<EligibilityTraceUpdateResult> {
    let mut e_pre_v = e_pre.as_ref().to_vec();
    let mut elig_v = elig.as_ref().to_vec();
    let mut dw_v = dw_accum.as_ref().to_vec();
    eligibility_trace_update(
        &mut e_pre_v,
        &mut elig_v,
        &mut dw_v,
        x_pre.as_ref(),
        pseudo_deriv_post.as_ref(),
        learning_signal_post.as_ref(),
        decay_pre as f32,
        decay_elig as f32,
    )
    .map_err(compute_err)?;
    Ok(EligibilityTraceUpdateResult {
        e_pre: Float32Array::new(e_pre_v),
        elig: Float32Array::new(elig_v),
        dw_accum: Float32Array::new(dw_v),
    })
}

#[napi]
pub fn compute_sparse_conv3d_rulebook(
    coords: Vec<Vec<i32>>,
    feats: &NativeTensor,
    weight: &NativeTensor,
    kernel_size: Option<Vec<u32>>,
    bias: Option<&NativeTensor>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let c4 = parse_coords4(coords)?;
    let ks = kernel_size.unwrap_or_else(|| vec![3, 3, 3]);
    let rb = VoxelRulebook::build(&ctx, &c4, parse_usize3(&ks, "kernel_size")?)
        .map_err(compute_err)?;
    let b_ref = match bias {
        Some(b) => Some(b.tensor_ref()?),
        None => None,
    };
    Ok(NativeTensor::from_inner(
        sparse_conv3d_rulebook(&ctx, feats.tensor_ref()?, weight.tensor_ref()?, b_ref, &rb)
            .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_sparse_conv3d_rulebook_bwd(
    coords: Vec<Vec<i32>>,
    dy: &NativeTensor,
    feats: &NativeTensor,
    weight: &NativeTensor,
    kernel_size: Option<Vec<u32>>,
    has_bias: Option<bool>,
) -> Result<NativeConvBwdResult> {
    let ctx = cpu_ctx()?;
    let c4 = parse_coords4(coords)?;
    let ks = kernel_size.unwrap_or_else(|| vec![3, 3, 3]);
    let rb = VoxelRulebook::build(&ctx, &c4, parse_usize3(&ks, "kernel_size")?)
        .map_err(compute_err)?;
    let (dx, dw, db) = sparse_conv3d_rulebook_bwd(
        &ctx,
        dy.tensor_ref()?,
        feats.tensor_ref()?,
        weight.tensor_ref()?,
        has_bias.unwrap_or(false),
        &rb,
    )
    .map_err(compute_err)?;
    Ok(NativeConvBwdResult { dx, dw, db })
}

#[napi]
#[allow(clippy::too_many_arguments)]
pub fn compute_nerf_volume_render_bwd_tensor(
    d_rgb: &NativeTensor,
    sigmas: &NativeTensor,
    rgbs: &NativeTensor,
    deltas: &NativeTensor,
    n_rays: u32,
    n_samples: u32,
    bg_rgb: Option<Vec<f64>>,
) -> Result<Vec<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let bg = match bg_rgb {
        Some(v) => {
            if v.len() != 3 {
                return Err(Error::new(
                    Status::InvalidArg,
                    "bg_rgb must be a length-3 array",
                ));
            }
            [v[0] as f32, v[1] as f32, v[2] as f32]
        }
        None => [0.0f32, 0.0, 0.0],
    };
    let (dsig, drgb) = nerf_volume_render_bwd_tensor(
        &ctx,
        d_rgb.tensor_ref()?,
        sigmas.tensor_ref()?,
        rgbs.tensor_ref()?,
        deltas.tensor_ref()?,
        n_rays as usize,
        n_samples as usize,
        bg,
    )
    .map_err(compute_err)?;
    Ok(vec![
        NativeTensor::from_inner(dsig),
        NativeTensor::from_inner(drgb),
    ])
}

#[napi]
#[allow(clippy::too_many_arguments)]
pub fn compute_ball_query_gpu(
    points: &NativeTensor,
    queries: &NativeTensor,
    b: u32,
    n: u32,
    m: u32,
    d: u32,
    radius: f64,
    max_samples: u32,
) -> Result<Option<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let out = ball_query_gpu(
        &ctx,
        points.tensor_ref()?,
        queries.tensor_ref()?,
        b as usize,
        n as usize,
        m as usize,
        d as usize,
        radius as f32,
        max_samples as usize,
    )
    .map_err(compute_err)?;
    Ok(out.map(NativeTensor::from_inner))
}

#[napi]
pub fn compute_scatter_sum_gpu(
    src: &NativeTensor,
    index: Vec<i32>,
    num_nodes: u32,
) -> Result<Option<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let out = scatter_sum_gpu(&ctx, src.tensor_ref()?, &index, num_nodes as usize)
        .map_err(compute_err)?;
    Ok(out.map(NativeTensor::from_inner))
}

// ============================================================================
// Loss Functions (Forward + Backward)
// ============================================================================

#[napi]
pub fn compute_ctc_loss_fwd_bwd(
    logits: &NativeTensor,
    targets: Vec<Vec<u32>>,
    blank: Option<u32>,
) -> Result<NativeLossGradResult> {
    let ctx = cpu_ctx()?;
    let (loss, grad) = ctc_loss_fwd_bwd(&ctx, logits.tensor_ref()?, &targets, blank.unwrap_or(0))
        .map_err(compute_err)?;
    Ok(NativeLossGradResult {
        loss: loss as f64,
        grad,
    })
}

#[napi]
pub fn compute_triplet_margin_loss_fwd_bwd(
    anchor: &NativeTensor,
    positive: &NativeTensor,
    negative: &NativeTensor,
    margin: Option<f64>,
    eps: Option<f64>,
) -> Result<NativeTripletLossGradResult> {
    let ctx = cpu_ctx()?;
    let (loss, grad_anchor, grad_positive, grad_negative) = triplet_margin_loss_fwd_bwd(
        &ctx,
        anchor.tensor_ref()?,
        positive.tensor_ref()?,
        negative.tensor_ref()?,
        margin.unwrap_or(1.0) as f32,
        eps.unwrap_or(1e-6) as f32,
    )
    .map_err(compute_err)?;
    Ok(NativeTripletLossGradResult {
        loss: loss as f64,
        grad_anchor,
        grad_positive,
        grad_negative,
    })
}

#[napi]
pub fn compute_l1_loss_fwd_bwd(
    pred: &NativeTensor,
    target: &NativeTensor,
) -> Result<NativeLossGradResult> {
    let ctx = cpu_ctx()?;
    let (loss, grad) =
        l1_loss_fwd_bwd(&ctx, pred.tensor_ref()?, target.tensor_ref()?).map_err(compute_err)?;
    Ok(NativeLossGradResult {
        loss: loss as f64,
        grad,
    })
}

#[napi]
pub fn compute_bce_with_logits_fwd_bwd(
    logits: &NativeTensor,
    targets: &NativeTensor,
) -> Result<NativeLossGradResult> {
    let ctx = cpu_ctx()?;
    let (loss, grad) =
        bce_with_logits_fwd_bwd(&ctx, logits.tensor_ref()?, targets.tensor_ref()?)
            .map_err(compute_err)?;
    Ok(NativeLossGradResult {
        loss: loss as f64,
        grad,
    })
}

#[napi]
pub fn compute_nll_loss_fwd_bwd(
    log_probs: &NativeTensor,
    targets: &NativeTensor,
    ignore_index: Option<u32>,
    reduction: Option<String>,
) -> Result<NativeLossGradResult> {
    let ctx = cpu_ctx()?;
    let red = parse_loss_reduction(reduction.as_deref().unwrap_or("mean"))?;
    let (loss, grad) =
        nll_loss_fwd_bwd(&ctx, log_probs.tensor_ref()?, targets.tensor_ref()?, ignore_index, red)
            .map_err(compute_err)?;
    Ok(NativeLossGradResult {
        loss: loss as f64,
        grad,
    })
}

#[napi]
pub fn compute_cross_entropy_ex_fwd_bwd(
    logits: &NativeTensor,
    targets: &NativeTensor,
    ignore_index: Option<u32>,
    label_smoothing: Option<f64>,
    reduction: Option<String>,
) -> Result<NativeLossGradResult> {
    let ctx = cpu_ctx()?;
    let red = parse_loss_reduction(reduction.as_deref().unwrap_or("mean"))?;
    let (loss, grad) = cross_entropy_ex_fwd_bwd(
        &ctx,
        logits.tensor_ref()?,
        targets.tensor_ref()?,
        ignore_index,
        label_smoothing.unwrap_or(0.0) as f32,
        red,
    )
    .map_err(compute_err)?;
    Ok(NativeLossGradResult {
        loss: loss as f64,
        grad,
    })
}

#[napi]
pub fn compute_smooth_l1_loss_fwd_bwd(
    pred: &NativeTensor,
    target: &NativeTensor,
    beta: Option<f64>,
    reduction: Option<String>,
) -> Result<NativeLossGradResult> {
    let ctx = cpu_ctx()?;
    let red = parse_loss_reduction(reduction.as_deref().unwrap_or("mean"))?;
    let (loss, grad) = smooth_l1_loss_fwd_bwd(
        &ctx,
        pred.tensor_ref()?,
        target.tensor_ref()?,
        beta.unwrap_or(1.0) as f32,
        red,
    )
    .map_err(compute_err)?;
    Ok(NativeLossGradResult {
        loss: loss as f64,
        grad,
    })
}

#[napi]
pub fn compute_cosine_embedding_loss_fwd_bwd(
    x1: &NativeTensor,
    x2: &NativeTensor,
    y_sign: &NativeTensor,
    margin: Option<f64>,
    eps: Option<f64>,
) -> Result<NativePairLossGradResult> {
    let ctx = cpu_ctx()?;
    let (loss, grad1, grad2) = cosine_embedding_loss_fwd_bwd(
        &ctx,
        x1.tensor_ref()?,
        x2.tensor_ref()?,
        y_sign.tensor_ref()?,
        margin.unwrap_or(0.0) as f32,
        eps.unwrap_or(1e-8) as f32,
    )
    .map_err(compute_err)?;
    Ok(NativePairLossGradResult {
        loss: loss as f64,
        grad1,
        grad2,
    })
}

#[napi]
pub fn compute_margin_ranking_loss_fwd_bwd(
    x1: &NativeTensor,
    x2: &NativeTensor,
    y_sign: &NativeTensor,
    margin: Option<f64>,
) -> Result<NativePairLossGradResult> {
    let ctx = cpu_ctx()?;
    let (loss, grad1, grad2) = margin_ranking_loss_fwd_bwd(
        &ctx,
        x1.tensor_ref()?,
        x2.tensor_ref()?,
        y_sign.tensor_ref()?,
        margin.unwrap_or(0.0) as f32,
    )
    .map_err(compute_err)?;
    Ok(NativePairLossGradResult {
        loss: loss as f64,
        grad1,
        grad2,
    })
}
