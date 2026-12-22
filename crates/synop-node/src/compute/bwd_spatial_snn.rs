use napi::bindgen_prelude::*;
use napi_derive::napi;

use synop_compute::{
    adaptive_avg_pool2d_bwd, aelif_step_bwd, avg_pool2d_bwd, conv3d_bwd, conv_transpose2d_bwd,
    deform_conv2d_bwd, e3_cg_tp_bwd, gcn_aggregate_bwd, interpolate_2d_bwd, lif_step_bwd,
    lif_step_ex_bwd, max_pool2d_bwd, pad_2d_bwd, parallel_associative_scan_bwd,
    spectral_conv1d_bwd, spectral_conv2d_bwd,
};

use crate::{NativeTensor, compute_err, cpu_ctx};

use super::helpers::{
    parse_aelif_preset, parse_interpolate_mode, parse_pad_mode, parse_reset_mode,
    parse_surrogate_grad, parse_usize2, parse_usize3, parse_usize4,
};
use super::result_types_and_nn::{NativeConvBwdResult, NativeLifStepExBwdResult};

#[napi]
pub fn compute_conv3d_bwd(
    dy: &NativeTensor,
    x: &NativeTensor,
    w: &NativeTensor,
    has_bias: Option<bool>,
    stride: Option<Vec<u32>>,
    padding: Option<Vec<u32>>,
) -> Result<NativeConvBwdResult> {
    let ctx = cpu_ctx()?;
    let s = stride.unwrap_or_else(|| vec![1, 1, 1]);
    let p = padding.unwrap_or_else(|| vec![0, 0, 0]);
    let (dx, dw, db) = conv3d_bwd(
        &ctx,
        dy.tensor_ref()?,
        x.tensor_ref()?,
        w.tensor_ref()?,
        has_bias.unwrap_or(false),
        parse_usize3(&s, "stride")?,
        parse_usize3(&p, "padding")?,
    )
    .map_err(compute_err)?;
    Ok(NativeConvBwdResult { dx, dw, db })
}

#[napi]
pub fn compute_conv_transpose2d_bwd(
    dy: &NativeTensor,
    x: &NativeTensor,
    w: &NativeTensor,
    has_bias: Option<bool>,
    stride: Option<Vec<u32>>,
    padding: Option<Vec<u32>>,
) -> Result<NativeConvBwdResult> {
    let ctx = cpu_ctx()?;
    let s = stride.unwrap_or_else(|| vec![1, 1]);
    let p = padding.unwrap_or_else(|| vec![0, 0]);
    let (dx, dw, db) = conv_transpose2d_bwd(
        &ctx,
        dy.tensor_ref()?,
        x.tensor_ref()?,
        w.tensor_ref()?,
        has_bias.unwrap_or(false),
        parse_usize2(&s, "stride")?,
        parse_usize2(&p, "padding")?,
    )
    .map_err(compute_err)?;
    Ok(NativeConvBwdResult { dx, dw, db })
}

#[napi]
#[allow(clippy::too_many_arguments)]
pub fn compute_deform_conv2d_bwd(
    dy: &NativeTensor,
    x: &NativeTensor,
    w: &NativeTensor,
    offset: &NativeTensor,
    mask: &NativeTensor,
    stride: Option<Vec<u32>>,
    padding: Option<Vec<u32>>,
) -> Result<Vec<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let s = stride.unwrap_or_else(|| vec![1, 1]);
    let p = padding.unwrap_or_else(|| vec![0, 0]);
    let (dx, dw, doff, dmask) = deform_conv2d_bwd(
        &ctx,
        dy.tensor_ref()?,
        x.tensor_ref()?,
        w.tensor_ref()?,
        offset.tensor_ref()?,
        mask.tensor_ref()?,
        parse_usize2(&s, "stride")?,
        parse_usize2(&p, "padding")?,
    )
    .map_err(compute_err)?;
    Ok(vec![
        NativeTensor::from_inner(dx),
        NativeTensor::from_inner(dw),
        NativeTensor::from_inner(doff),
        NativeTensor::from_inner(dmask),
    ])
}

#[napi]
pub fn compute_max_pool2d_bwd(
    dy: &NativeTensor,
    argmax: &NativeTensor,
    in_dims: Vec<i64>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        max_pool2d_bwd(&ctx, dy.tensor_ref()?, argmax.tensor_ref()?, &in_dims)
            .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_avg_pool2d_bwd(
    dy: &NativeTensor,
    kernel: Vec<u32>,
    stride: Vec<u32>,
    padding: Vec<u32>,
    in_dims: Vec<i64>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        avg_pool2d_bwd(
            &ctx,
            dy.tensor_ref()?,
            parse_usize2(&kernel, "kernel")?,
            parse_usize2(&stride, "stride")?,
            parse_usize2(&padding, "padding")?,
            &in_dims,
        )
        .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_adaptive_avg_pool2d_bwd(
    dy: &NativeTensor,
    in_dims: Vec<i64>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        adaptive_avg_pool2d_bwd(&ctx, dy.tensor_ref()?, &in_dims).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_interpolate_2d_bwd(
    dy: &NativeTensor,
    in_dims: Vec<i64>,
    mode: Option<String>,
    align_corners: Option<bool>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let im = parse_interpolate_mode(mode.as_deref().unwrap_or("bilinear"))?;
    Ok(NativeTensor::from_inner(
        interpolate_2d_bwd(&ctx, dy.tensor_ref()?, &in_dims, im, align_corners.unwrap_or(false))
            .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_pad_2d_bwd(
    dy: &NativeTensor,
    in_dims: Vec<i64>,
    pad: Vec<u32>,
    mode: Option<String>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let pd = parse_usize4(&pad, "pad")?;
    let pm = parse_pad_mode(mode.as_deref().unwrap_or("constant"))?;
    Ok(NativeTensor::from_inner(
        pad_2d_bwd(&ctx, dy.tensor_ref()?, &in_dims, pd, pm).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_spectral_conv1d_bwd(
    dy: &NativeTensor,
    x: &NativeTensor,
    w_real: &NativeTensor,
    w_imag: &NativeTensor,
) -> Result<Vec<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let (dx, dwr, dwi) = spectral_conv1d_bwd(
        &ctx,
        dy.tensor_ref()?,
        x.tensor_ref()?,
        w_real.tensor_ref()?,
        w_imag.tensor_ref()?,
    )
    .map_err(compute_err)?;
    Ok(vec![
        NativeTensor::from_inner(dx),
        NativeTensor::from_inner(dwr),
        NativeTensor::from_inner(dwi),
    ])
}

#[napi]
pub fn compute_spectral_conv2d_bwd(
    dy: &NativeTensor,
    x: &NativeTensor,
    w_re: &NativeTensor,
    w_im: &NativeTensor,
    modes_h: u32,
    modes_w: u32,
) -> Result<Vec<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let (dx, dwr, dwi) = spectral_conv2d_bwd(
        &ctx,
        dy.tensor_ref()?,
        x.tensor_ref()?,
        w_re.tensor_ref()?,
        w_im.tensor_ref()?,
        modes_h as usize,
        modes_w as usize,
    )
    .map_err(compute_err)?;
    Ok(vec![
        NativeTensor::from_inner(dx),
        NativeTensor::from_inner(dwr),
        NativeTensor::from_inner(dwi),
    ])
}

#[napi]
pub fn compute_e3_cg_tp_bwd(
    dy: &NativeTensor,
    x: &NativeTensor,
    y_sh: &NativeTensor,
    w: &NativeTensor,
) -> Result<Vec<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let (dx, dysh, dw) = e3_cg_tp_bwd(
        &ctx,
        dy.tensor_ref()?,
        x.tensor_ref()?,
        y_sh.tensor_ref()?,
        w.tensor_ref()?,
    )
    .map_err(compute_err)?;
    Ok(vec![
        NativeTensor::from_inner(dx),
        NativeTensor::from_inner(dysh),
        NativeTensor::from_inner(dw),
    ])
}

#[napi]
pub fn compute_gcn_aggregate_bwd(
    dout: &NativeTensor,
    edge_src: &NativeTensor,
    edge_dst: &NativeTensor,
    edge_weight: &NativeTensor,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        gcn_aggregate_bwd(
            &ctx,
            dout.tensor_ref()?,
            edge_src.tensor_ref()?,
            edge_dst.tensor_ref()?,
            edge_weight.tensor_ref()?,
        )
        .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_lif_step_bwd(
    dspikes: &NativeTensor,
    dv_next: &NativeTensor,
    v_pre: &NativeTensor,
    beta: Option<f64>,
    threshold: Option<f64>,
    surrogate_alpha: Option<f64>,
) -> Result<Vec<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let (dx, dvp) = lif_step_bwd(
        &ctx,
        dspikes.tensor_ref()?,
        dv_next.tensor_ref()?,
        v_pre.tensor_ref()?,
        beta.unwrap_or(0.9) as f32,
        threshold.unwrap_or(1.0) as f32,
        surrogate_alpha.unwrap_or(4.0) as f32,
    )
    .map_err(compute_err)?;
    Ok(vec![
        NativeTensor::from_inner(dx),
        NativeTensor::from_inner(dvp),
    ])
}

#[napi]
#[allow(clippy::too_many_arguments)]
pub fn compute_lif_step_ex_bwd(
    ds: &NativeTensor,
    dv_next: &NativeTensor,
    v_prev: &NativeTensor,
    v_pre: &NativeTensor,
    beta_per_neuron: Float32Array,
    threshold_per_neuron: Float32Array,
    surrogate: Option<String>,
    surrogate_alpha: Option<f64>,
    reset_mode: Option<String>,
) -> Result<NativeLifStepExBwdResult> {
    let ctx = cpu_ctx()?;
    let sg = parse_surrogate_grad(surrogate.as_deref().unwrap_or("fast_sigmoid"))?;
    let rm = parse_reset_mode(reset_mode.as_deref().unwrap_or("soft"))?;
    let (dx, dv_prev, dbeta) = lif_step_ex_bwd(
        &ctx,
        ds.tensor_ref()?,
        dv_next.tensor_ref()?,
        v_prev.tensor_ref()?,
        v_pre.tensor_ref()?,
        beta_per_neuron.as_ref(),
        threshold_per_neuron.as_ref(),
        sg,
        surrogate_alpha.unwrap_or(4.0) as f32,
        rm,
    )
    .map_err(compute_err)?;
    Ok(NativeLifStepExBwdResult { dx, dv_prev, dbeta })
}

#[napi]
#[allow(clippy::too_many_arguments)]
pub fn compute_aelif_step_bwd(
    d_spikes: &NativeTensor,
    d_v_next: &NativeTensor,
    d_w_next: &NativeTensor,
    v_prev: &NativeTensor,
    v_pre: &NativeTensor,
    preset: Option<String>,
    surrogate: Option<String>,
    surrogate_alpha: Option<f64>,
) -> Result<Vec<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let params = parse_aelif_preset(preset.as_deref().unwrap_or("adapting"))?;
    let sg = parse_surrogate_grad(surrogate.as_deref().unwrap_or("fast_sigmoid"))?;
    let (di, dvp, dwp) = aelif_step_bwd(
        &ctx,
        d_spikes.tensor_ref()?,
        d_v_next.tensor_ref()?,
        d_w_next.tensor_ref()?,
        v_prev.tensor_ref()?,
        v_pre.tensor_ref()?,
        params,
        sg,
        surrogate_alpha.unwrap_or(4.0) as f32,
    )
    .map_err(compute_err)?;
    Ok(vec![
        NativeTensor::from_inner(di),
        NativeTensor::from_inner(dvp),
        NativeTensor::from_inner(dwp),
    ])
}

#[napi]
pub fn compute_parallel_associative_scan_bwd(
    a: &NativeTensor,
    h: &NativeTensor,
    dh: &NativeTensor,
) -> Result<Vec<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let (da, db) =
        parallel_associative_scan_bwd(&ctx, a.tensor_ref()?, h.tensor_ref()?, dh.tensor_ref()?)
            .map_err(compute_err)?;
    Ok(vec![
        NativeTensor::from_inner(da),
        NativeTensor::from_inner(db),
    ])
}
