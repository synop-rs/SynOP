use napi::bindgen_prelude::*;
use napi_derive::napi;

use synop_compute::{
    BackendRegistry, FlashAttnBackendRegistry, add_bias, batchnorm2d, binary_broadcast,
    cast_bf16_to_f32, cast_f32_to_bf16, cmp_broadcast, conv3d, conv_transpose2d,
    copy_back_inplace, deform_conv2d, dropout, embedding, gather_dim, grouped_dropout,
    i32_tensor_from_slice, index_select, interpolate_2d, l2_norm_sq_f32, lif_step, matmul_ex,
    matmul_typed, max_min_dim, pad_2d, prelu, quant_matmul, scale_inplace_f32, scatter_add_dim,
    transpose_12, unbroadcast_grad, unscale_and_check_finite, zero_f32,
};

use crate::{NativeTensor, compute_err, cpu_ctx};

use super::attention_fused::compute_rand_rademacher;
use super::core_ops::{
    ComputeDispatchInfo, compute_resolve_dispatch, compute_resolve_flash_attn_version,
};
use super::helpers::{
    parse_binary_broadcast, parse_cmp_op, parse_interpolate_mode, parse_pad_mode, parse_usize2,
    parse_usize3, parse_usize4, resolve_dim,
};

// ============================================================================
// Multi-tensor / Structured Result Types
// ============================================================================

#[napi]
pub struct NativePairLossGradResult {
    pub(super) loss: f64,
    pub(super) grad1: synop_compute::DenseTensor,
    pub(super) grad2: synop_compute::DenseTensor,
}

#[napi]
impl NativePairLossGradResult {
    #[napi(getter)]
    pub fn loss(&self) -> f64 {
        self.loss
    }

    #[napi]
    pub fn grad1(&self) -> NativeTensor {
        NativeTensor::from_inner(self.grad1.clone())
    }

    #[napi]
    pub fn grad2(&self) -> NativeTensor {
        NativeTensor::from_inner(self.grad2.clone())
    }
}

#[napi]
pub struct NativeTripletLossGradResult {
    pub(super) loss: f64,
    pub(super) grad_anchor: synop_compute::DenseTensor,
    pub(super) grad_positive: synop_compute::DenseTensor,
    pub(super) grad_negative: synop_compute::DenseTensor,
}

#[napi]
impl NativeTripletLossGradResult {
    #[napi(getter)]
    pub fn loss(&self) -> f64 {
        self.loss
    }

    #[napi]
    pub fn grad_anchor(&self) -> NativeTensor {
        NativeTensor::from_inner(self.grad_anchor.clone())
    }

    #[napi]
    pub fn grad_positive(&self) -> NativeTensor {
        NativeTensor::from_inner(self.grad_positive.clone())
    }

    #[napi]
    pub fn grad_negative(&self) -> NativeTensor {
        NativeTensor::from_inner(self.grad_negative.clone())
    }
}

#[napi]
pub struct NativeBitpackedSpikeMatmulResult {
    pub(super) output: synop_compute::DenseTensor,
    pub(super) active_spikes: u32,
}

#[napi]
impl NativeBitpackedSpikeMatmulResult {
    #[napi]
    pub fn output(&self) -> NativeTensor {
        NativeTensor::from_inner(self.output.clone())
    }

    #[napi(getter)]
    pub fn active_spikes(&self) -> u32 {
        self.active_spikes
    }
}

#[napi]
pub struct NativeConvBwdResult {
    pub(super) dx: synop_compute::DenseTensor,
    pub(super) dw: synop_compute::DenseTensor,
    pub(super) db: Option<synop_compute::DenseTensor>,
}

#[napi]
impl NativeConvBwdResult {
    #[napi]
    pub fn dx(&self) -> NativeTensor {
        NativeTensor::from_inner(self.dx.clone())
    }

    #[napi]
    pub fn dw(&self) -> NativeTensor {
        NativeTensor::from_inner(self.dw.clone())
    }

    #[napi]
    pub fn db(&self) -> Option<NativeTensor> {
        self.db.clone().map(NativeTensor::from_inner)
    }
}

#[napi]
pub struct NativeLifStepExBwdResult {
    pub(super) dx: synop_compute::DenseTensor,
    pub(super) dv_prev: synop_compute::DenseTensor,
    pub(super) dbeta: Vec<f32>,
}

#[napi]
impl NativeLifStepExBwdResult {
    #[napi]
    pub fn dx(&self) -> NativeTensor {
        NativeTensor::from_inner(self.dx.clone())
    }

    #[napi]
    pub fn dv_prev(&self) -> NativeTensor {
        NativeTensor::from_inner(self.dv_prev.clone())
    }

    #[napi]
    pub fn dbeta(&self) -> Float32Array {
        Float32Array::new(self.dbeta.clone())
    }
}

#[napi(object)]
pub struct FftComplexResult {
    pub real: Float64Array,
    pub imag: Float64Array,
}

#[napi(object)]
pub struct LogSemiringDpScanResult {
    pub scores: Float32Array,
    pub backpointers: Vec<u32>,
}

#[napi(object)]
pub struct SampleGumbelMaxResult {
    pub token: u32,
    pub score: f64,
}

#[napi(object)]
pub struct Msa2WindowKlLossResult {
    pub kl_loss: f64,
    pub mean_shared_lse: f64,
}

#[napi(object)]
pub struct EligibilityTraceUpdateResult {
    pub e_pre: Float32Array,
    pub elig: Float32Array,
    pub dw_accum: Float32Array,
}

// ============================================================================
// Dispatch & Naming Parity Helpers
// ============================================================================

#[napi]
pub fn compute_resolve_flash_attention_version(major: u32, minor: u32) -> Result<String> {
    compute_resolve_flash_attn_version(major, minor)
}

#[napi]
pub fn compute_resolve_compute_dispatch() -> Result<ComputeDispatchInfo> {
    let _ = (BackendRegistry::global(), FlashAttnBackendRegistry::global());
    compute_resolve_dispatch()
}

#[napi]
pub fn compute_rand_rademacher_philox(
    shape: Vec<i64>,
    seed: Option<BigInt>,
) -> Result<NativeTensor> {
    compute_rand_rademacher(shape, seed)
}

// ============================================================================
// Convolution, Normalization, Activation & Core Forward Ops
// ============================================================================

#[napi]
pub fn compute_conv3d(
    x: &NativeTensor,
    w: &NativeTensor,
    bias: Option<&NativeTensor>,
    stride: Option<Vec<u32>>,
    padding: Option<Vec<u32>>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let b_ref = match bias {
        Some(b) => Some(b.tensor_ref()?),
        None => None,
    };
    let s = stride.unwrap_or_else(|| vec![1, 1, 1]);
    let p = padding.unwrap_or_else(|| vec![0, 0, 0]);
    Ok(NativeTensor::from_inner(
        conv3d(
            &ctx,
            x.tensor_ref()?,
            w.tensor_ref()?,
            b_ref,
            parse_usize3(&s, "stride")?,
            parse_usize3(&p, "padding")?,
        )
        .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_conv_transpose2d(
    x: &NativeTensor,
    w: &NativeTensor,
    bias: Option<&NativeTensor>,
    stride: Option<Vec<u32>>,
    padding: Option<Vec<u32>>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let b_ref = match bias {
        Some(b) => Some(b.tensor_ref()?),
        None => None,
    };
    let s = stride.unwrap_or_else(|| vec![1, 1]);
    let p = padding.unwrap_or_else(|| vec![0, 0]);
    Ok(NativeTensor::from_inner(
        conv_transpose2d(
            &ctx,
            x.tensor_ref()?,
            w.tensor_ref()?,
            b_ref,
            parse_usize2(&s, "stride")?,
            parse_usize2(&p, "padding")?,
        )
        .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_deform_conv2d(
    x: &NativeTensor,
    w: &NativeTensor,
    offset: &NativeTensor,
    mask: &NativeTensor,
    stride: Option<Vec<u32>>,
    padding: Option<Vec<u32>>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let s = stride.unwrap_or_else(|| vec![1, 1]);
    let p = padding.unwrap_or_else(|| vec![0, 0]);
    Ok(NativeTensor::from_inner(
        deform_conv2d(
            &ctx,
            x.tensor_ref()?,
            w.tensor_ref()?,
            offset.tensor_ref()?,
            mask.tensor_ref()?,
            parse_usize2(&s, "stride")?,
            parse_usize2(&p, "padding")?,
        )
        .map_err(compute_err)?,
    ))
}

#[napi]
#[allow(clippy::too_many_arguments)]
pub fn compute_batchnorm2d(
    x: &NativeTensor,
    gamma: &NativeTensor,
    beta: &NativeTensor,
    running_mean: &NativeTensor,
    running_var: &NativeTensor,
    is_train: Option<bool>,
    momentum: Option<f64>,
    eps: Option<f64>,
) -> Result<Vec<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let (y, _, _, nrm, nrv) = batchnorm2d(
        &ctx,
        x.tensor_ref()?,
        gamma.tensor_ref()?,
        beta.tensor_ref()?,
        running_mean.tensor_ref()?,
        running_var.tensor_ref()?,
        is_train.unwrap_or(false),
        momentum.unwrap_or(0.1) as f32,
        eps.unwrap_or(1e-5) as f32,
    )
    .map_err(compute_err)?;
    Ok(vec![
        NativeTensor::from_inner(y),
        NativeTensor::from_inner(nrm),
        NativeTensor::from_inner(nrv),
    ])
}

#[napi]
pub fn compute_prelu(x: &NativeTensor, weight: &NativeTensor) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        prelu(&ctx, x.tensor_ref()?, weight.tensor_ref()?).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_embedding(table: &NativeTensor, ids: &NativeTensor) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        embedding(&ctx, table.tensor_ref()?, ids.tensor_ref()?).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_add_bias(x: &NativeTensor, bias: &NativeTensor, axis: i32) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let xr = x.tensor_ref()?;
    let d = resolve_dim(xr.rank(), axis)?;
    Ok(NativeTensor::from_inner(
        add_bias(&ctx, xr, bias.tensor_ref()?, d).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_dropout(
    x: &NativeTensor,
    p: Option<f64>,
    seed: Option<BigInt>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        dropout(
            &ctx,
            x.tensor_ref()?,
            p.unwrap_or(0.1) as f32,
            seed.map_or(42, |b| b.get_u64().1),
        )
        .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_lif_step(
    x: &NativeTensor,
    v_prev: &NativeTensor,
    beta: Option<f64>,
    threshold: Option<f64>,
) -> Result<Vec<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let (s, vn, vp) = lif_step(
        &ctx,
        x.tensor_ref()?,
        v_prev.tensor_ref()?,
        beta.unwrap_or(0.9) as f32,
        threshold.unwrap_or(1.0) as f32,
    )
    .map_err(compute_err)?;
    Ok(vec![
        NativeTensor::from_inner(s),
        NativeTensor::from_inner(vn),
        NativeTensor::from_inner(vp),
    ])
}

// ============================================================================
// Tensor Core, Broadcast, Comparison, Indexing, Vision Ext & Utility Ops
// ============================================================================

#[napi]
pub fn compute_binary_broadcast(
    a: &NativeTensor,
    b: &NativeTensor,
    op: String,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let bop = parse_binary_broadcast(&op)?;
    Ok(NativeTensor::from_inner(
        binary_broadcast(&ctx, a.tensor_ref()?, b.tensor_ref()?, bop).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_cmp_broadcast(
    a: &NativeTensor,
    b: &NativeTensor,
    op: String,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let cop = parse_cmp_op(&op)?;
    Ok(NativeTensor::from_inner(
        cmp_broadcast(&ctx, a.tensor_ref()?, b.tensor_ref()?, cop).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_index_select(
    x: &NativeTensor,
    dim: i32,
    indices: &NativeTensor,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let xr = x.tensor_ref()?;
    let d = resolve_dim(xr.rank(), dim)?;
    Ok(NativeTensor::from_inner(
        index_select(&ctx, xr, d, indices.tensor_ref()?).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_gather_dim(
    x: &NativeTensor,
    dim: i32,
    indices: &NativeTensor,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let xr = x.tensor_ref()?;
    let d = resolve_dim(xr.rank(), dim)?;
    Ok(NativeTensor::from_inner(
        gather_dim(&ctx, xr, d, indices.tensor_ref()?).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_scatter_add_dim(
    out_dims: Vec<i64>,
    dim: i32,
    indices: &NativeTensor,
    src: &NativeTensor,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let d = resolve_dim(out_dims.len(), dim)?;
    Ok(NativeTensor::from_inner(
        scatter_add_dim(&ctx, &out_dims, d, indices.tensor_ref()?, src.tensor_ref()?)
            .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_max_min_dim(
    x: &NativeTensor,
    dim: i32,
    is_max: Option<bool>,
    keepdim: Option<bool>,
) -> Result<Vec<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let xr = x.tensor_ref()?;
    let d = resolve_dim(xr.rank(), dim)?;
    let (vals, idx) = max_min_dim(
        &ctx,
        xr,
        d,
        is_max.unwrap_or(true),
        keepdim.unwrap_or(false),
    )
    .map_err(compute_err)?;
    Ok(vec![
        NativeTensor::from_inner(vals),
        NativeTensor::from_inner(idx),
    ])
}

#[napi]
pub fn compute_transpose_12(x: &NativeTensor) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        transpose_12(&ctx, x.tensor_ref()?).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_interpolate_2d(
    x: &NativeTensor,
    out_hw: Vec<u32>,
    mode: Option<String>,
    align_corners: Option<bool>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let hw = parse_usize2(&out_hw, "out_hw")?;
    let m = parse_interpolate_mode(mode.as_deref().unwrap_or("bilinear"))?;
    Ok(NativeTensor::from_inner(
        interpolate_2d(&ctx, x.tensor_ref()?, hw, m, align_corners.unwrap_or(false))
            .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_pad_2d(
    x: &NativeTensor,
    pad: Vec<u32>,
    mode: Option<String>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let pd = parse_usize4(&pad, "pad")?;
    let pm = parse_pad_mode(mode.as_deref().unwrap_or("zero"))?;
    Ok(NativeTensor::from_inner(
        pad_2d(&ctx, x.tensor_ref()?, pd, pm).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_grouped_dropout(
    x: &NativeTensor,
    group_size: u32,
    p: Option<f64>,
    seed: Option<BigInt>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        grouped_dropout(
            &ctx,
            x.tensor_ref()?,
            group_size as usize,
            p.unwrap_or(0.1) as f32,
            seed.map_or(42, |b| b.get_u64().1),
        )
        .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_cast_f32_to_bf16(x: &NativeTensor) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        cast_f32_to_bf16(&ctx, x.tensor_ref()?).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_cast_bf16_to_f32(x: &NativeTensor) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        cast_bf16_to_f32(&ctx, x.tensor_ref()?).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_matmul_ex(
    a: &NativeTensor,
    b: &NativeTensor,
    transpose_a: Option<bool>,
    transpose_b: Option<bool>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        matmul_ex(
            &ctx,
            a.tensor_ref()?,
            b.tensor_ref()?,
            transpose_a.unwrap_or(false),
            transpose_b.unwrap_or(false),
        )
        .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_matmul_typed(
    a: &NativeTensor,
    b: &NativeTensor,
    transpose_b: Option<bool>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        matmul_typed(&ctx, a.tensor_ref()?, b.tensor_ref()?, transpose_b.unwrap_or(false))
            .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_quant_matmul(x: &NativeTensor, w_quant: &NativeTensor) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        quant_matmul(&ctx, x.tensor_ref()?, w_quant.tensor_ref()?).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_l2_norm_sq_f32(x: &NativeTensor) -> Result<f64> {
    let ctx = cpu_ctx()?;
    l2_norm_sq_f32(&ctx, x.tensor_ref()?).map_err(compute_err)
}

#[napi]
pub fn compute_zero_f32(dst: &mut NativeTensor) -> Result<()> {
    let ctx = cpu_ctx()?;
    zero_f32(&ctx, dst.tensor_mut()?).map_err(compute_err)
}

#[napi]
pub fn compute_scale_inplace_f32(dst: &mut NativeTensor, scale: f64) -> Result<()> {
    let ctx = cpu_ctx()?;
    scale_inplace_f32(&ctx, dst.tensor_mut()?, scale as f32).map_err(compute_err)
}

#[napi]
pub fn compute_unscale_and_check_finite(grad: &mut NativeTensor, inv_scale: f64) -> Result<bool> {
    let ctx = cpu_ctx()?;
    unscale_and_check_finite(&ctx, grad.tensor_mut()?, inv_scale as f32).map_err(compute_err)
}

#[napi]
pub fn compute_unbroadcast_grad(
    grad: &NativeTensor,
    target_dims: Vec<i64>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        unbroadcast_grad(&ctx, grad.tensor_ref()?, &target_dims).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_copy_back_inplace(src: &NativeTensor, dst: &mut NativeTensor) -> Result<()> {
    let ctx = cpu_ctx()?;
    copy_back_inplace(&ctx, src.tensor_ref()?, &ctx, dst.tensor_mut()?).map_err(compute_err)
}

#[napi]
pub fn compute_i32_tensor_from_slice(shape: Vec<i64>, data: Vec<i32>) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        i32_tensor_from_slice(&ctx, &shape, &data).map_err(compute_err)?,
    ))
}
