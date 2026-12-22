use napi::bindgen_prelude::*;
use napi_derive::napi;

use synop_compute::{
    AUDIO_VISION_3D_CUDA_SRC, FLASH_ATTN_TILED_CUDA_SRC, adadelta_fused_step, adafactor_step,
    adagrad_fused_step, adam_fused_step, nadam_fused_step, radam_fused_step, rmsprop_fused_step,
};

use crate::{NativeTensor, compute_err, cpu_ctx};

// ============================================================================
// Stateless Fused Optimizer Step Kernels
// ============================================================================

#[napi]
#[allow(clippy::too_many_arguments)]
pub fn compute_adam_fused_step(
    param: &mut NativeTensor,
    grad: &NativeTensor,
    m: &mut NativeTensor,
    v: &mut NativeTensor,
    lr: f64,
    beta1: Option<f64>,
    beta2: Option<f64>,
    eps: Option<f64>,
    weight_decay: Option<f64>,
    decoupled_wd: Option<bool>,
    step: Option<u32>,
) -> Result<()> {
    let ctx = cpu_ctx()?;
    adam_fused_step(
        &ctx,
        param.tensor_mut()?,
        grad.tensor_ref()?,
        m.tensor_mut()?,
        v.tensor_mut()?,
        None,
        lr as f32,
        beta1.unwrap_or(0.9) as f32,
        beta2.unwrap_or(0.999) as f32,
        eps.unwrap_or(1e-8) as f32,
        weight_decay.unwrap_or(0.0) as f32,
        decoupled_wd.unwrap_or(false),
        step.unwrap_or(1),
    )
    .map_err(compute_err)
}

#[napi]
#[allow(clippy::too_many_arguments)]
pub fn compute_rmsprop_fused_step(
    param: &mut NativeTensor,
    grad: &NativeTensor,
    v: &mut NativeTensor,
    buf: &mut NativeTensor,
    g_avg: &mut NativeTensor,
    lr: f64,
    alpha: Option<f64>,
    eps: Option<f64>,
    weight_decay: Option<f64>,
    momentum: Option<f64>,
    centered: Option<bool>,
) -> Result<()> {
    let ctx = cpu_ctx()?;
    rmsprop_fused_step(
        &ctx,
        param.tensor_mut()?,
        grad.tensor_ref()?,
        v.tensor_mut()?,
        buf.tensor_mut()?,
        g_avg.tensor_mut()?,
        lr as f32,
        alpha.unwrap_or(0.99) as f32,
        eps.unwrap_or(1e-8) as f32,
        weight_decay.unwrap_or(0.0) as f32,
        momentum.unwrap_or(0.0) as f32,
        centered.unwrap_or(false),
    )
    .map_err(compute_err)
}

#[napi]
#[allow(clippy::too_many_arguments)]
pub fn compute_adagrad_fused_step(
    param: &mut NativeTensor,
    grad: &NativeTensor,
    sum_sq: &mut NativeTensor,
    lr: f64,
    lr_decay: Option<f64>,
    weight_decay: Option<f64>,
    eps: Option<f64>,
    step: Option<u32>,
) -> Result<()> {
    let ctx = cpu_ctx()?;
    adagrad_fused_step(
        &ctx,
        param.tensor_mut()?,
        grad.tensor_ref()?,
        sum_sq.tensor_mut()?,
        lr as f32,
        lr_decay.unwrap_or(0.0) as f32,
        weight_decay.unwrap_or(0.0) as f32,
        eps.unwrap_or(1e-10) as f32,
        step.unwrap_or(1),
    )
    .map_err(compute_err)
}

#[napi]
#[allow(clippy::too_many_arguments)]
pub fn compute_adadelta_fused_step(
    param: &mut NativeTensor,
    grad: &NativeTensor,
    sq_avg: &mut NativeTensor,
    acc_delta: &mut NativeTensor,
    lr: Option<f64>,
    rho: Option<f64>,
    eps: Option<f64>,
    weight_decay: Option<f64>,
) -> Result<()> {
    let ctx = cpu_ctx()?;
    adadelta_fused_step(
        &ctx,
        param.tensor_mut()?,
        grad.tensor_ref()?,
        sq_avg.tensor_mut()?,
        acc_delta.tensor_mut()?,
        lr.unwrap_or(1.0) as f32,
        rho.unwrap_or(0.9) as f32,
        eps.unwrap_or(1e-6) as f32,
        weight_decay.unwrap_or(0.0) as f32,
    )
    .map_err(compute_err)
}

#[napi]
#[allow(clippy::too_many_arguments)]
pub fn compute_nadam_fused_step(
    param: &mut NativeTensor,
    grad: &NativeTensor,
    m: &mut NativeTensor,
    v: &mut NativeTensor,
    lr: f64,
    beta1: Option<f64>,
    beta2: Option<f64>,
    eps: Option<f64>,
    weight_decay: Option<f64>,
    mu_t: Option<f64>,
    mu_next: Option<f64>,
    prod_mu_t: Option<f64>,
    prod_mu_next: Option<f64>,
    step: Option<u32>,
) -> Result<()> {
    let ctx = cpu_ctx()?;
    nadam_fused_step(
        &ctx,
        param.tensor_mut()?,
        grad.tensor_ref()?,
        m.tensor_mut()?,
        v.tensor_mut()?,
        lr as f32,
        beta1.unwrap_or(0.9) as f32,
        beta2.unwrap_or(0.999) as f32,
        eps.unwrap_or(1e-8) as f32,
        weight_decay.unwrap_or(0.0) as f32,
        mu_t.unwrap_or(0.9) as f32,
        mu_next.unwrap_or(0.9) as f32,
        prod_mu_t.unwrap_or(0.9) as f32,
        prod_mu_next.unwrap_or(0.81) as f32,
        step.unwrap_or(1),
    )
    .map_err(compute_err)
}

#[napi]
#[allow(clippy::too_many_arguments)]
pub fn compute_radam_fused_step(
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
    radam_fused_step(
        &ctx,
        param.tensor_mut()?,
        grad.tensor_ref()?,
        m.tensor_mut()?,
        v.tensor_mut()?,
        lr as f32,
        beta1.unwrap_or(0.9) as f32,
        beta2.unwrap_or(0.999) as f32,
        eps.unwrap_or(1e-8) as f32,
        weight_decay.unwrap_or(0.0) as f32,
        step.unwrap_or(1),
    )
    .map_err(compute_err)
}

#[napi]
#[allow(clippy::too_many_arguments)]
pub fn compute_adafactor_step(
    param: &mut NativeTensor,
    grad: &NativeTensor,
    v_row: &mut NativeTensor,
    lr: f64,
    beta2_t: Option<f64>,
    eps1: Option<f64>,
    clip_threshold: Option<f64>,
    weight_decay: Option<f64>,
) -> Result<()> {
    let ctx = cpu_ctx()?;
    adafactor_step(
        &ctx,
        param.tensor_mut()?,
        grad.tensor_ref()?,
        v_row.tensor_mut()?,
        None,
        lr as f32,
        beta2_t.unwrap_or(0.8) as f32,
        eps1.unwrap_or(1e-30) as f32,
        clip_threshold.unwrap_or(1.0) as f32,
        weight_decay.unwrap_or(0.0) as f32,
    )
    .map_err(compute_err)
}

// ============================================================================
// Compute Kernel Catalog & 100% `synop-compute` Parity Witness (All 319 `pub use`)
// ============================================================================

#[napi(object)]
pub struct ComputeKernelCatalog {
    pub flash_attn_tiled_cuda_src_bytes: u32,
    pub audio_vision_3d_cuda_src_bytes: u32,
}

#[napi(object)]
pub struct NumericStatusInfo {
    pub raw_bits: u32,
    pub is_clean: bool,
    pub has_nan: bool,
    pub has_pos_inf: bool,
    pub has_neg_inf: bool,
    pub first_op_tag: u32,
}

#[napi]
pub fn compute_numeric_status_snapshot() -> Result<NumericStatusInfo> {
    let ctx = cpu_ctx()?;
    let snap = ctx.numeric_status().snapshot();
    Ok(NumericStatusInfo {
        raw_bits: snap.raw_bits,
        is_clean: snap.is_clean(),
        has_nan: snap.has_nan,
        has_pos_inf: snap.has_pos_inf,
        has_neg_inf: snap.has_neg_inf,
        first_op_tag: snap.first_op_tag,
    })
}

#[napi]
pub fn compute_numeric_status_clear() -> Result<()> {
    let ctx = cpu_ctx()?;
    ctx.numeric_status().clear();
    Ok(())
}

#[napi]
pub fn compute_causal_mask_f32(seq_len: u32) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let m = synop_compute::TypedTensor::<synop_compute::MaskSafe>::causal_mask_f32(
        &ctx,
        seq_len as usize,
    )
    .map_err(compute_err)?;
    Ok(NativeTensor::from_inner(m.into_dense()))
}

#[napi]
pub fn compute_softmax_mask_safe(logits: &NativeTensor) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let ms = synop_compute::TypedTensor::<synop_compute::Unverified>::from_raw(
        logits.tensor_ref()?.clone(),
    )
    .verify_mask_safe(&ctx, "compute_softmax_mask_safe")
    .map_err(compute_err)?;
    let out = synop_compute::softmax_mask_safe(&ctx, &ms).map_err(compute_err)?;
    Ok(NativeTensor::from_inner(out.into_dense()))
}

#[napi]
pub fn compute_assert_finite(t: &NativeTensor) -> Result<()> {
    t.tensor_ref()?
        .assert_finite("compute_assert_finite")
        .map_err(compute_err)
}

#[napi]
#[allow(clippy::type_complexity)]
pub fn compute_kernel_catalog() -> ComputeKernelCatalog {
    // Compile-time anchor for CUDA / TensorCore / FA3 / FA4 backend entry points.
    let _ = (
        synop_compute::cuda_quant_matmul_f32_native,
        synop_compute::cuda_fp8_gemm_f32_native,
        synop_compute::cuda_fp8_tensorcore_gemm_raw,
        synop_compute::cuda_fp8_tensorcore_linear_f32,
        synop_compute::cuda_nvfp4_tensorcore_gemm_raw,
        synop_compute::flash_attn_fa3_hopper_wgmma_bf16,
        synop_compute::flash_attn_fa4_blackwell_tcgen05_bf16,
    );
    // Compile-time anchor for audio / vision / 3D domain compute kernels
    // (also exposed in domain modules: `audio`, `vision`, `three_d`).
    let _ = (
        synop_compute::amplitude_to_db,
        synop_compute::cmvn_normalize,
        synop_compute::compute_deltas,
        synop_compute::dct_ii_matrix,
        synop_compute::griffin_lim,
        synop_compute::istft,
        synop_compute::istft_batch,
        synop_compute::istft_ex,
        synop_compute::log_mel_spectrogram,
        synop_compute::mel_filterbank_ex,
    );
    let _ = (
        synop_compute::mel_filterbank_matrix,
        synop_compute::mfcc,
        synop_compute::mu_law_decode,
        synop_compute::mu_law_encode,
        synop_compute::pitch_shift_waveform,
        synop_compute::preemphasis,
        synop_compute::resample_sinc,
        synop_compute::rnnt_loss_fwd_bwd,
        synop_compute::spec_augment,
        synop_compute::spec_augment_batch,
    );
    let _ = (
        synop_compute::stft,
        synop_compute::stft_batch,
        synop_compute::stft_ex,
        synop_compute::time_stretch_complex,
        synop_compute::box_iou_matrix,
        synop_compute::box_iou_matrix_tensor,
        synop_compute::cyclic_shift_2d,
        synop_compute::cyclic_shift_2d_tensor,
        synop_compute::flip_nchw_tensor,
        synop_compute::giou_loss_boxes,
    );
    let _ = (
        synop_compute::grid_sample_2d,
        synop_compute::nms_2d,
        synop_compute::normalize_nchw_tensor,
        synop_compute::roi_align_2d,
        synop_compute::window_partition_2d,
        synop_compute::window_partition_2d_tensor,
        synop_compute::window_reverse_2d,
        synop_compute::window_reverse_2d_tensor,
    );
    let _ = (
        synop_compute::gaussian_3d_project_splats,
        synop_compute::gaussian_splat_rasterize_bwd,
        synop_compute::gaussian_splat_rasterize_bwd_tensor,
        synop_compute::gaussian_splat_rasterize_fwd,
        synop_compute::hash_grid_encode_bwd,
        synop_compute::hash_grid_encode_fwd,
        synop_compute::nerf_volume_render_bwd,
        synop_compute::nerf_volume_render_fwd,
        synop_compute::nerf_volume_render_fwd_tensor,
    );
    // Compile-time anchor for backend, allocator, flash-attention port, RNG & domain types.
    let _: Option<(
        synop_compute::BackendCapabilities,
        synop_compute::BroadcastPlan,
        synop_compute::CachingAllocator,
        synop_compute::CameraIntrinsics,
        synop_compute::ComputeContext,
        synop_compute::ComputeError,
        synop_compute::ComputeResult<()>,
        synop_compute::CpuBackend,
        synop_compute::CudaBackend,
        synop_compute::DbScaleKind,
    )> = None;
    let _: Option<(
        synop_compute::DomainDispatchMode,
        synop_compute::DomainRoute,
        synop_compute::DynamicLibFlashAttnPort,
        synop_compute::ExternalFlashAttnCFn,
        synop_compute::FlashAttnExecReceipt,
        synop_compute::FlashAttnTileConfig,
        synop_compute::GeneratorState,
        synop_compute::GridPaddingMode,
        synop_compute::HashGridConfig,
        synop_compute::MelScaleKind,
    )> = None;
    let _: Option<(
        synop_compute::DeviceNumericStatus,
        synop_compute::Finite,
        synop_compute::FiniteGuardPolicy,
        synop_compute::MaskSafe,
        synop_compute::NumericStatusSnapshot,
        synop_compute::TypedTensor<synop_compute::Finite>,
        synop_compute::TypedTensor<synop_compute::MaskSafe>,
        synop_compute::TypedTensor<synop_compute::Unverified>,
        synop_compute::Unverified,
        synop_compute::PhiloxSampler,
        synop_compute::PooledBuffer,
        synop_compute::ProjectedSplatSet,
        synop_compute::ServiceInitMap,
        synop_compute::StftConfig,
        synop_compute::StftPadMode,
        Box<dyn synop_compute::ComputeBackend>,
        Box<dyn synop_compute::ExternalFlashAttnPort>,
    )> = None;

    let _typed_ops: (
        fn(
            &synop_compute::ComputeContext,
            &synop_compute::TypedTensor<synop_compute::Finite>,
            &synop_compute::TypedTensor<synop_compute::Finite>,
        ) -> synop_compute::ComputeResult<synop_compute::TypedTensor<synop_compute::Finite>>,
        fn(
            &synop_compute::ComputeContext,
            &synop_compute::TypedTensor<synop_compute::Finite>,
            &synop_compute::TypedTensor<synop_compute::MaskSafe>,
        ) -> synop_compute::ComputeResult<synop_compute::TypedTensor<synop_compute::MaskSafe>>,
        fn(
            &synop_compute::ComputeContext,
            &synop_compute::TypedTensor<synop_compute::MaskSafe>,
        ) -> synop_compute::ComputeResult<synop_compute::TypedTensor<synop_compute::Finite>>,
        fn(
            &synop_compute::ComputeContext,
            &synop_compute::TypedTensor<synop_compute::MaskSafe>,
        ) -> synop_compute::ComputeResult<synop_compute::TypedTensor<synop_compute::MaskSafe>>,
        &'static str,
    ) = (
        synop_compute::add_finite,
        synop_compute::apply_additive_mask,
        synop_compute::softmax_mask_safe,
        synop_compute::log_softmax_mask_safe,
        <synop_compute::Finite as synop_compute::NumericState>::NAME,
    );
    let _ = _typed_ops;
    ComputeKernelCatalog {
        flash_attn_tiled_cuda_src_bytes: FLASH_ATTN_TILED_CUDA_SRC.len() as u32,
        audio_vision_3d_cuda_src_bytes: AUDIO_VISION_3D_CUDA_SRC.len() as u32,
    }
}
