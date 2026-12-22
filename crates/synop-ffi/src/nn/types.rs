use core::ffi::{CStr, c_char};
use core::ptr::NonNull;
use synop_compute::{AelifParams, DenseTensor, SpikeResetMode, SurrogateGradKind};
use synop_nn::{
    DiffusionStepOptions, FlowChurnConfig, LinearAttentionVariant, LlamaConfig, PredictionType,
    VarianceType,
};
use synop_tensor::ScatterReduceOp;
use crate::SynopTensorHandle;
use crate::firewall::{
    FfiResult, SYNOP_ERR_INVALID_ARG, SYNOP_ERR_NULL_POINTER, map_compute_err,
    require_slice_mut,
};

// ============================================================================
// Internal FFI Helpers
// ============================================================================

#[inline]
pub(super) fn require_cstr<'a>(ptr: *const c_char, name: &str) -> FfiResult<&'a str> {
    let nn = NonNull::new(ptr as *mut c_char)
        .ok_or_else(|| (SYNOP_ERR_NULL_POINTER, format!("null C string pointer: {name}")))?;
    // SAFETY: `nn` was verified non-null above; caller guarantees a valid NUL-terminated C string.
    let cstr = unsafe { CStr::from_ptr(nn.as_ptr()) };
    cstr.to_str()
        .map_err(|e| (SYNOP_ERR_INVALID_ARG, format!("invalid UTF-8 in {name}: {e}")))
}

#[inline]
pub(super) fn write_cstr_buf(
    s: &str,
    out_buf: *mut c_char,
    buf_cap: usize,
    out_len: *mut usize,
) -> FfiResult<()> {
    let bytes = s.as_bytes();
    if let Some(olen) = NonNull::new(out_len) {
        // SAFETY: `olen` is non-null and writable per C API contract.
        unsafe {
            *olen.as_ptr() = bytes.len();
        }
    }
    let dst = require_slice_mut(out_buf as *mut u8, buf_cap, "out_buf")?;
    if buf_cap < bytes.len() + 1 {
        return Err((
            SYNOP_ERR_INVALID_ARG,
            format!("out_buf too small: need {}, got {buf_cap}", bytes.len() + 1),
        ));
    }
    dst[..bytes.len()].copy_from_slice(bytes);
    dst[bytes.len()] = 0;
    Ok(())
}

#[inline]
pub(super) fn write_slice_out<T: Copy>(
    src: &[T],
    out_buf: *mut T,
    cap: usize,
    out_len: *mut usize,
    name: &str,
) -> FfiResult<()> {
    if let Some(olen) = NonNull::new(out_len) {
        // SAFETY: `olen` is non-null and writable per C API contract.
        unsafe {
            *olen.as_ptr() = src.len();
        }
    }
    if src.is_empty() {
        return Ok(());
    }
    let dst = require_slice_mut(out_buf, cap, name)?;
    if cap < src.len() {
        return Err((
            SYNOP_ERR_INVALID_ARG,
            format!("{name} capacity {cap} < required {}", src.len()),
        ));
    }
    dst[..src.len()].copy_from_slice(src);
    Ok(())
}

#[inline]
pub(super) fn optional_tensor<'a>(ptr: *const SynopTensorHandle) -> Option<&'a DenseTensor> {
    NonNull::new(ptr as *mut SynopTensorHandle).map(|nn| {
        // SAFETY: `nn` is non-null and points to a live `SynopTensorHandle` for this call.
        unsafe { nn.as_ref().as_dense() }
    })
}

#[inline]
pub(super) fn write_optional_tensor(slot: *mut *mut SynopTensorHandle, tensor: DenseTensor) {
    if let Some(nn) = NonNull::new(slot) {
        // SAFETY: `nn` is non-null and writable per C API contract.
        unsafe {
            *nn.as_ptr() = SynopTensorHandle::into_raw(tensor);
        }
    }
}

#[inline]
pub(super) fn decode_surrogate(tag: u32) -> FfiResult<SurrogateGradKind> {
    match tag {
        0 => Ok(SurrogateGradKind::FastSigmoid),
        1 => Ok(SurrogateGradKind::Atan),
        2 => Ok(SurrogateGradKind::SuperSpike),
        3 => Ok(SurrogateGradKind::Triangular),
        _ => Err((SYNOP_ERR_INVALID_ARG, format!("unknown surrogate tag {tag}"))),
    }
}

#[inline]
pub(super) fn decode_reset_mode(tag: u32) -> FfiResult<SpikeResetMode> {
    match tag {
        0 => Ok(SpikeResetMode::ZeroHard),
        1 => Ok(SpikeResetMode::SubtractSoft),
        _ => Err((SYNOP_ERR_INVALID_ARG, format!("unknown reset_mode tag {tag}"))),
    }
}

#[inline]
pub(super) fn decode_aelif_preset(tag: u32) -> FfiResult<AelifParams> {
    match tag {
        0 => Ok(AelifParams::adapting()),
        1 => Ok(AelifParams::bursting()),
        2 => Ok(AelifParams::tonic()),
        _ => Err((SYNOP_ERR_INVALID_ARG, format!("unknown AELIF preset tag {tag}"))),
    }
}

#[inline]
pub(super) fn decode_scatter_reduce(tag: u32) -> FfiResult<ScatterReduceOp> {
    match tag {
        0 => Ok(ScatterReduceOp::Sum),
        1 => Ok(ScatterReduceOp::Mean),
        2 => Ok(ScatterReduceOp::Max),
        _ => Err((SYNOP_ERR_INVALID_ARG, format!("unknown scatter reduce tag {tag}"))),
    }
}

#[inline]
pub(super) fn parse_linear_attn_variant(name: &str) -> FfiResult<LinearAttentionVariant> {
    match name.to_ascii_lowercase().as_str() {
        "standard" | "standard_linear" => Ok(LinearAttentionVariant::StandardLinear),
        "retnet" => Ok(LinearAttentionVariant::RetNet),
        "gla" => Ok(LinearAttentionVariant::Gla),
        "mamba2_ssd" | "ssd" => Ok(LinearAttentionVariant::Mamba2Ssd),
        "deltanet" => Ok(LinearAttentionVariant::DeltaNet),
        "gdn" => Ok(LinearAttentionVariant::Gdn),
        "gdn2" => Ok(LinearAttentionVariant::Gdn2),
        "kda" => Ok(LinearAttentionVariant::Kda),
        other => Err((
            SYNOP_ERR_INVALID_ARG,
            format!("unknown linear attention variant '{other}'"),
        )),
    }
}

// ============================================================================
// Fixed-Layout C99 POD Structs
// ============================================================================

/// C99 POD Llama configuration (`32` bytes, `align(4)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopNnLlamaConfig {
    pub vocab_size: u32,
    pub d_model: u32,
    pub n_layers: u32,
    pub n_heads: u32,
    pub n_kv_heads: u32,
    pub d_ff: u32,
    pub rope_theta: f32,
    pub rms_eps: f32,
}
const _: () = assert!(core::mem::size_of::<SynopNnLlamaConfig>() == 32);

impl SynopNnLlamaConfig {
    pub(super) fn to_rust(self) -> FfiResult<LlamaConfig> {
        let cfg = LlamaConfig {
            vocab_size: self.vocab_size as usize,
            d_model: self.d_model as usize,
            n_layers: self.n_layers as usize,
            n_heads: self.n_heads as usize,
            n_kv_heads: if self.n_kv_heads == 0 {
                self.n_heads as usize
            } else {
                self.n_kv_heads as usize
            },
            d_ff: if self.d_ff == 0 {
                (self.d_model as usize).saturating_mul(4)
            } else {
                self.d_ff as usize
            },
            rope_theta: if self.rope_theta == 0.0 {
                10000.0
            } else {
                self.rope_theta
            },
            rms_eps: if self.rms_eps == 0.0 {
                1e-5
            } else {
                self.rms_eps
            },
        };
        cfg.validate().map_err(map_compute_err)?;
        Ok(cfg)
    }
}

/// C99 POD scalar outputs of `RaonHelmertRadialProjector::project_detailed` (`16` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopNnRaonProjectionMetrics {
    pub rho: f64,
    pub gamma: f64,
}
const _: () = assert!(core::mem::size_of::<SynopNnRaonProjectionMetrics>() == 16);

/// C99 POD MoE routing telemetry summary (`32` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopNnMoeTelemetry {
    pub total_balance_loss: f64,
    pub load_cv: f64,
    pub num_tokens: u32,
    pub top_k: u32,
    pub total_routed_assignments: u32,
    pub dropped_assignments: u32,
}
const _: () = assert!(core::mem::size_of::<SynopNnMoeTelemetry>() == 32);

/// C99 POD masked discrete diffusion ELBO loss result (`16` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopNnMaskedDiffusionElbo {
    pub loss: f64,
    pub masked_count: u32,
    pub _pad0: u32,
}
const _: () = assert!(core::mem::size_of::<SynopNnMaskedDiffusionElbo>() == 16);

/// C99 POD bit-packed spiking linear event density stats (`16` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopNnBitPackedStats {
    pub density: f64,
    pub active_events: u32,
    pub _pad0: u32,
}
const _: () = assert!(core::mem::size_of::<SynopNnBitPackedStats>() == 16);

/// C99 POD reverse diffusion / flow step options (`32` bytes, `align(4)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopNnDiffusionStepConfig {
    pub prediction_type: u32,
    pub variance_type: u32,
    pub num_inference_steps: u32,
    pub clip_sample: f32,
    pub dynamic_thresholding_ratio: f32,
    pub has_clip_sample: u8,
    pub has_dynamic_thresholding: u8,
    pub _pad0: [u8; 2],
    pub flow_s_churn: f32,
    pub flow_s_noise: f32,
}
const _: () = assert!(core::mem::size_of::<SynopNnDiffusionStepConfig>() == 32);

impl SynopNnDiffusionStepConfig {
    pub(super) fn to_rust(self) -> FfiResult<DiffusionStepOptions> {
        let prediction_type = match self.prediction_type {
            0 => PredictionType::Epsilon,
            1 => PredictionType::Sample,
            2 => PredictionType::VPrediction,
            other => {
                return Err((
                    SYNOP_ERR_INVALID_ARG,
                    format!("unknown PredictionType tag {other}"),
                ))
            }
        };
        let variance_type = match self.variance_type {
            0 => VarianceType::FixedSmall,
            1 => VarianceType::FixedLarge,
            other => {
                return Err((
                    SYNOP_ERR_INVALID_ARG,
                    format!("unknown VarianceType tag {other}"),
                ))
            }
        };
        Ok(DiffusionStepOptions {
            prediction_type,
            variance_type,
            clip_sample: if self.has_clip_sample != 0 {
                Some(self.clip_sample)
            } else {
                None
            },
            dynamic_thresholding_ratio: if self.has_dynamic_thresholding != 0 {
                Some(self.dynamic_thresholding_ratio)
            } else {
                None
            },
            flow_churn: FlowChurnConfig {
                s_churn: self.flow_s_churn,
                s_tmin: 0.0,
                s_tmax: f32::INFINITY,
                s_noise: if self.flow_s_noise == 0.0 {
                    1.0
                } else {
                    self.flow_s_noise
                },
            },
            num_inference_steps: self.num_inference_steps.max(1) as usize,
        })
    }
}

/// C99 POD catalog of `synop-nn`'s 188 `pub use` symbols & live type sizes (`64` bytes, `align(4)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopNnCatalog {
    pub pub_use_symbol_count: u32,
    pub linear_bytes: u32,
    pub llama_config_bytes: u32,
    pub llama_model_bytes: u32,
    pub kv_cache_bytes: u32,
    pub universal_attn_bytes: u32,
    pub linear_attn_bytes: u32,
    pub universal_moe_bytes: u32,
    pub sparse_attn_bytes: u32,
    pub engram_block_bytes: u32,
    pub hnet_block_bytes: u32,
    pub noise_flow_scheduler_bytes: u32,
    pub discrete_diffusion_bytes: u32,
    pub spikformer_block_bytes: u32,
    pub graph_batch_bytes: u32,
    pub action_dynamics_bytes: u32,
}
const _: () = assert!(core::mem::size_of::<SynopNnCatalog>() == 64);

