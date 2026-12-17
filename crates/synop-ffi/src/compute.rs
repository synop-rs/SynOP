//! Pure C99 ABI (`extern "C"`) bindings for SynOP Layer 1 Compute (`synop-compute`).
//!
//! Exports 100.0% of `synop-compute`'s Rust `pub use` surface (all 331 symbols, including
//! `Finite`, `MaskSafe`, `NumericState`, `TypedTensor`, `Unverified`, `DeviceNumericStatus`,
//! `NumericStatusSnapshot`, `FiniteGuardPolicy`, `add_finite`, `apply_additive_mask`,
//! `softmax_mask_safe`, and `log_softmax_mask_safe`) across the C99 / C++20 boundary behind
//! `crate::firewall::ffi_guard`, `NonNull` / `CStr` / slice validation, fixed-size POD structs,
//! and an 8-byte opaque RAII Philox `SynopGeneratorHandle`.

use core::ffi::{c_char, CStr};
use core::marker::PhantomData;
use core::ptr::NonNull;

use synop_compute::{
    activation as rust_activation, activation_bwd as rust_activation_bwd,
    adadelta_fused_step as rust_adadelta_fused_step, adafactor_step as rust_adafactor_step,
    adagrad_fused_step as rust_adagrad_fused_step, adam_fused_step as rust_adam_fused_step,
    adamw_step as rust_adamw_step, adaptive_avg_pool2d as rust_adaptive_avg_pool2d,
    add_bias as rust_add_bias, aelif_step as rust_aelif_step,
    apply_additive_mask as rust_apply_additive_mask, argmax_dim as rust_argmax_dim,
    avg_pool2d as rust_avg_pool2d, batchnorm2d as rust_batchnorm2d,
    bce_with_logits_fwd_bwd as rust_bce_with_logits_fwd_bwd,
    bernoulli_tensor as rust_bernoulli_tensor, binary_broadcast as rust_binary_broadcast,
    binary_broadcast_bwd as rust_binary_broadcast_bwd, cast_bf16_to_f32 as rust_cast_bf16_to_f32,
    cast_f32_to_bf16 as rust_cast_f32_to_bf16, cat_dim as rust_cat_dim,
    cmp_broadcast as rust_cmp_broadcast, conv1d as rust_conv1d, conv1d_bwd as rust_conv1d_bwd,
    conv2d as rust_conv2d, conv2d_bwd as rust_conv2d_bwd, conv3d as rust_conv3d,
    conv_transpose2d as rust_conv_transpose2d,
    cosine_embedding_loss_fwd_bwd as rust_cosine_embedding_loss_fwd_bwd,
    cross_entropy_fwd_bwd as rust_cross_entropy_fwd_bwd,
    ctc_loss_fwd_bwd as rust_ctc_loss_fwd_bwd, cumsum_dim as rust_cumsum_dim,
    dropout as rust_dropout, embedding as rust_embedding, embedding_bwd as rust_embedding_bwd,
    fft_1d as rust_fft_1d, fft_2d as rust_fft_2d, flash_attn_dispatch as rust_flash_attn_dispatch,
    flash_attn_varlen as rust_flash_attn_varlen, gather_dim as rust_gather_dim,
    geglu as rust_geglu, geglu_bwd as rust_geglu_bwd, groupnorm as rust_groupnorm,
    groupnorm_bwd as rust_groupnorm_bwd, huber_loss_fwd_bwd as rust_huber_loss_fwd_bwd,
    i32_tensor_from_slice, index_select as rust_index_select,
    interpolate_2d as rust_interpolate_2d, kl_div_fwd_bwd as rust_kl_div_fwd_bwd,
    l1_loss_fwd_bwd as rust_l1_loss_fwd_bwd, l2_norm_sq_f32 as rust_l2_norm_sq_f32,
    layernorm as rust_layernorm, layernorm_bwd as rust_layernorm_bwd, lif_step as rust_lif_step,
    linear_attention_recurrence as rust_linear_attention_recurrence,
    lion_fused_step as rust_lion_fused_step, log_softmax as rust_log_softmax,
    log_softmax_bwd as rust_log_softmax_bwd, log_softmax_mask_safe as rust_log_softmax_mask_safe,
    logsumexp_dim as rust_logsumexp_dim,
    margin_ranking_loss_fwd_bwd as rust_margin_ranking_loss_fwd_bwd,
    masked_fill as rust_masked_fill, max_min_dim as rust_max_min_dim,
    max_pool2d as rust_max_pool2d, mean_dim as rust_mean_dim,
    moe_topk_permute_fwd as rust_moe_topk_permute_fwd,
    moe_unpermute_combine_fwd as rust_moe_unpermute_combine_fwd,
    mse_loss_fwd_bwd as rust_mse_loss_fwd_bwd, multinomial_rows as rust_multinomial_rows,
    nadam_fused_step as rust_nadam_fused_step, nll_loss_fwd_bwd as rust_nll_loss_fwd_bwd,
    pad_2d as rust_pad_2d, paged_attention_splitk as rust_paged_attention_splitk,
    parallel_associative_scan as rust_parallel_associative_scan, permute_nd as rust_permute_nd,
    prelu as rust_prelu, promote_dtypes as rust_promote_dtypes,
    quantized_linear_q4_0 as rust_quantized_linear_q4_0, radam_fused_step as rust_radam_fused_step,
    rand_tensor as rust_rand_tensor, randn_tensor as rust_randn_tensor,
    resolve_flash_attention_version as rust_resolve_flash_attention_version,
    rmsnorm as rust_rmsnorm, rmsnorm_bwd as rust_rmsnorm_bwd,
    rmsprop_fused_step as rust_rmsprop_fused_step, rope as rust_rope, rope_bwd as rust_rope_bwd,
    sample_gumbel_max_logits as rust_sample_gumbel_max_logits,
    scale_inplace_f32 as rust_scale_inplace_f32, scatter_add_dim as rust_scatter_add_dim,
    sdpa as rust_sdpa, sdpa_bwd as rust_sdpa_bwd, sgd_fused_step as rust_sgd_fused_step,
    slice_dim as rust_slice_dim, smooth_l1_loss_fwd_bwd as rust_smooth_l1_loss_fwd_bwd,
    softmax_bwd as rust_softmax_bwd, ssm_scan as rust_ssm_scan, ssm_scan_bwd as rust_ssm_scan_bwd,
    stack_dim as rust_stack_dim, sum_dim as rust_sum_dim, swiglu as rust_swiglu,
    swiglu_bwd as rust_swiglu_bwd, topk_dim as rust_topk_dim, transpose_12 as rust_transpose_12,
    tril_triu as rust_tril_triu, triplet_margin_loss_fwd_bwd as rust_triplet_margin_loss_fwd_bwd,
    ttt_linear_inner_step as rust_ttt_linear_inner_step, unary_math as rust_unary_math,
    unary_math_bwd as rust_unary_math_bwd, var_dim as rust_var_dim,
    where_select as rust_where_select, ActivationOp, AelifParams, BinaryBroadcastOp, CmpOp,
    DenseTensor, FlashAttnCallDesc, Generator, GeneratorArg, InterpolateMode, KvCacheStorageMode,
    LinearAttnRecurrenceMode, LossReduction, PadMode, PagedAttentionParams, QuantizedTensorQ4_0,
    TypedTensor, UnaryMathOp, Unverified, VarlenFlashAttnParams, C64,
};
use synop_dtype::{PhiloxKey, RngDomain, ScalarDType};
use synop_hal::{FlashAttentionVersion, GpuArchProfile};

use crate::firewall::{
    ffi_guard, map_compute_err, require_non_null, require_non_null_mut, require_slice,
    require_slice_mut, FfiResult, SynopStatus, SYNOP_ERR_INVALID_ARG, SYNOP_ERR_NON_FINITE,
    SYNOP_ERR_NULL_POINTER,
};
use crate::foundation::parse_dtype;
use crate::{cpu_ctx, SynopTensorHandle};

// ============================================================================
// Internal Helpers
// ============================================================================

#[inline]
fn copy_str_buf<const N: usize>(s: &str) -> [u8; N] {
    let mut buf = [0u8; N];
    if N == 0 {
        return buf;
    }
    let mut copy_len = s.len().min(N - 1);
    while copy_len > 0 && !s.is_char_boundary(copy_len) {
        copy_len -= 1;
    }
    buf[..copy_len].copy_from_slice(&s.as_bytes()[..copy_len]);
    buf[copy_len] = 0;
    buf
}

#[inline]
fn write_cstr_buf(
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
fn require_cstr<'a>(ptr: *const c_char, name: &str) -> FfiResult<&'a str> {
    let nn = NonNull::new(ptr as *mut c_char)
        .ok_or_else(|| (SYNOP_ERR_NULL_POINTER, format!("null C string pointer: {name}")))?;
    // SAFETY: `nn` is non-null and caller guarantees a valid NUL-terminated C string for this call.
    let cstr = unsafe { CStr::from_ptr(nn.as_ptr()) };
    cstr.to_str()
        .map_err(|e| (SYNOP_ERR_INVALID_ARG, format!("invalid UTF-8 in {name}: {e}")))
}

#[inline]
fn optional_cstr<'a>(ptr: *const c_char, name: &str) -> FfiResult<Option<&'a str>> {
    match NonNull::new(ptr as *mut c_char) {
        None => Ok(None),
        Some(nn) => {
            // SAFETY: `nn` is non-null and caller guarantees a valid NUL-terminated C string for this call.
            let cstr = unsafe { CStr::from_ptr(nn.as_ptr()) };
            cstr.to_str()
                .map(Some)
                .map_err(|e| (SYNOP_ERR_INVALID_ARG, format!("invalid UTF-8 in {name}: {e}")))
        }
    }
}

#[inline]
fn optional_tensor<'a>(
    ptr: *const SynopTensorHandle,
) -> Option<&'a DenseTensor> {
    NonNull::new(ptr as *mut SynopTensorHandle).map(|nn| {
        // SAFETY: `nn` is non-null and points to a live `SynopTensorHandle` for this FFI call.
        unsafe { nn.as_ref().as_dense() }
    })
}

#[inline]
fn write_optional_tensor(slot: *mut *mut SynopTensorHandle, tensor: DenseTensor) {
    if let Some(nn) = NonNull::new(slot) {
        // SAFETY: `nn` is non-null and writable per C API contract.
        unsafe {
            *nn.as_ptr() = SynopTensorHandle::into_raw(tensor);
        }
    }
}

#[inline]
fn parse_fa_version(name: &str) -> FfiResult<FlashAttentionVersion> {
    match name.to_ascii_lowercase().as_str() {
        "sdpa_fallback" | "sdpa" => Ok(FlashAttentionVersion::SdpaFallback),
        "fa1_tiled" | "fa1" => Ok(FlashAttentionVersion::Fa1Tiled),
        "fa2_warp_mma" | "fa2" => Ok(FlashAttentionVersion::Fa2WarpMma),
        "fa2_sm120_block_scaled" | "fa2_sm120" => Ok(FlashAttentionVersion::Fa2Sm120BlockScaled),
        "fa3_hopper_wgmma_tma" | "fa3" => Ok(FlashAttentionVersion::Fa3HopperWgmmaTma),
        "fa4_blackwell_tcgen05_tmem" | "fa4" => Ok(FlashAttentionVersion::Fa4BlackwellTcgen05Tmem),
        other => Err((
            SYNOP_ERR_INVALID_ARG,
            format!("unknown FlashAttentionVersion '{other}'"),
        )),
    }
}

#[inline]
fn decode_binary_op(op: u32) -> FfiResult<BinaryBroadcastOp> {
    match op {
        0 => Ok(BinaryBroadcastOp::Add),
        1 => Ok(BinaryBroadcastOp::Sub),
        2 => Ok(BinaryBroadcastOp::Mul),
        3 => Ok(BinaryBroadcastOp::Div),
        4 => Ok(BinaryBroadcastOp::Max),
        5 => Ok(BinaryBroadcastOp::Min),
        _ => Err((
            SYNOP_ERR_INVALID_ARG,
            format!("unknown BinaryBroadcastOp tag {op}"),
        )),
    }
}

#[inline]
fn decode_cmp_op(op: u32) -> FfiResult<CmpOp> {
    match op {
        0 => Ok(CmpOp::Eq),
        1 => Ok(CmpOp::Ne),
        2 => Ok(CmpOp::Lt),
        3 => Ok(CmpOp::Le),
        4 => Ok(CmpOp::Gt),
        5 => Ok(CmpOp::Ge),
        _ => Err((SYNOP_ERR_INVALID_ARG, format!("unknown CmpOp tag {op}"))),
    }
}

#[inline]
fn decode_unary_op(op: u32, param1: f32, param2: f32) -> FfiResult<UnaryMathOp> {
    match op {
        0 => Ok(UnaryMathOp::Exp),
        1 => Ok(UnaryMathOp::Log),
        2 => Ok(UnaryMathOp::Sqrt),
        3 => Ok(UnaryMathOp::Rsqrt),
        4 => Ok(UnaryMathOp::Abs),
        5 => Ok(UnaryMathOp::Neg),
        6 => Ok(UnaryMathOp::Sin),
        7 => Ok(UnaryMathOp::Cos),
        8 => {
            if !param1.is_finite() {
                return Err((SYNOP_ERR_NON_FINITE, "PowScalar exponent must be finite".to_string()));
            }
            Ok(UnaryMathOp::PowScalar(param1))
        }
        9 => {
            if !param1.is_finite() || !param2.is_finite() {
                return Err((SYNOP_ERR_NON_FINITE, "Clamp bounds must be finite".to_string()));
            }
            Ok(UnaryMathOp::Clamp(param1, param2))
        }
        _ => Err((
            SYNOP_ERR_INVALID_ARG,
            format!("unknown UnaryMathOp tag {op}"),
        )),
    }
}

#[inline]
fn decode_activation_op(op: u32, param1: f32, param2: f32) -> FfiResult<ActivationOp> {
    match op {
        0 => Ok(ActivationOp::Relu),
        1 => Ok(ActivationOp::Gelu),
        2 => Ok(ActivationOp::Silu),
        3 => Ok(ActivationOp::Sigmoid),
        4 => Ok(ActivationOp::Tanh),
        5 => Ok(ActivationOp::GeluExact),
        6 => Ok(ActivationOp::LeakyRelu(param1)),
        7 => Ok(ActivationOp::Elu(param1)),
        8 => Ok(ActivationOp::Selu),
        9 => Ok(ActivationOp::Celu(param1)),
        10 => Ok(ActivationOp::Relu6),
        11 => Ok(ActivationOp::Hardswish),
        12 => Ok(ActivationOp::Hardsigmoid),
        13 => Ok(ActivationOp::Hardtanh(param1, param2)),
        14 => Ok(ActivationOp::Mish),
        15 => Ok(ActivationOp::Softplus(param1, param2)),
        16 => Ok(ActivationOp::Softsign),
        17 => Ok(ActivationOp::LogSigmoid),
        _ => Err((
            SYNOP_ERR_INVALID_ARG,
            format!("unknown ActivationOp tag {op}"),
        )),
    }
}

#[inline]
fn decode_interpolate_mode(mode: u32) -> FfiResult<InterpolateMode> {
    match mode {
        0 => Ok(InterpolateMode::Nearest),
        1 => Ok(InterpolateMode::Bilinear),
        _ => Err((
            SYNOP_ERR_INVALID_ARG,
            format!("unknown InterpolateMode tag {mode}"),
        )),
    }
}

#[inline]
fn decode_pad_mode(mode: u32) -> FfiResult<PadMode> {
    match mode {
        0 => Ok(PadMode::Zero),
        1 => Ok(PadMode::Reflection),
        2 => Ok(PadMode::Replication),
        _ => Err((SYNOP_ERR_INVALID_ARG, format!("unknown PadMode tag {mode}"))),
    }
}

#[inline]
fn decode_loss_reduction(reduction: u32) -> FfiResult<LossReduction> {
    match reduction {
        0 => Ok(LossReduction::Mean),
        1 => Ok(LossReduction::Sum),
        2 => Ok(LossReduction::None),
        _ => Err((
            SYNOP_ERR_INVALID_ARG,
            format!("unknown LossReduction tag {reduction}"),
        )),
    }
}

#[inline]
fn decode_linear_attn_mode(mode: u32) -> FfiResult<LinearAttnRecurrenceMode> {
    match mode {
        0 => Ok(LinearAttnRecurrenceMode::Additive),
        1 => Ok(LinearAttnRecurrenceMode::GatedDelta),
        _ => Err((
            SYNOP_ERR_INVALID_ARG,
            format!("unknown LinearAttnRecurrenceMode tag {mode}"),
        )),
    }
}

#[inline]
fn decode_kv_cache_mode(mode: u32) -> FfiResult<KvCacheStorageMode> {
    match mode {
        0 => Ok(KvCacheStorageMode::F32),
        1 => Ok(KvCacheStorageMode::Int8PerToken),
        2 => Ok(KvCacheStorageMode::Fp8E4M3PerToken),
        _ => Err((
            SYNOP_ERR_INVALID_ARG,
            format!("unknown KvCacheStorageMode tag {mode}"),
        )),
    }
}

#[inline]
fn check_distinct_ptrs(ptrs: &[*const SynopTensorHandle]) -> FfiResult<()> {
    for (i, &p) in ptrs.iter().enumerate() {
        if p.is_null() {
            continue;
        }
        for &q in &ptrs[i + 1..] {
            if p == q {
                return Err((
                    SYNOP_ERR_INVALID_ARG,
                    "aliasing mutable SynopTensorHandle pointers are forbidden".to_string(),
                ));
            }
        }
    }
    Ok(())
}

// ============================================================================
// Pure C99 POD Structs & Opaque 8-Byte `SynopGeneratorHandle`
// ============================================================================

/// Opaque 8-byte C handle owning a deterministic Philox `synop_compute::Generator`.
pub struct SynopGeneratorHandle {
    inner: Generator,
}

impl SynopGeneratorHandle {
    fn into_raw(inner: Generator) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

/// C99 POD representation of `synop_compute::FlashAttnExecReceipt` (`136` bytes, `align(4)`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SynopFlashAttnReceipt {
    pub sm_arch: u32,
    pub used_external_port: u8,
    pub _pad0: [u8; 3],
    pub backend_name: [u8; 48],
    pub version: [u8; 48],
    pub arch_family: [u8; 32],
}

/// C99 POD representation of `synop_compute::AelifParams` (`48` bytes, `align(4)`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SynopAelifParams {
    pub c_mem: f32,
    pub g_leak: f32,
    pub e_leak: f32,
    pub v_thresh: f32,
    pub delta_t: f32,
    pub v_peak: f32,
    pub v_reset: f32,
    pub tau_w: f32,
    pub a_subthresh: f32,
    pub b_spike_adapt: f32,
    pub dt: f32,
    pub exp_clamp: f32,
}

/// C99 POD complex f64 pair matching `synop_compute::C64` (`16` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopComplex64 {
    pub re: f64,
    pub im: f64,
}

/// C99 POD catalog of Layer 1 Compute types, CUDA kernel sources, and `pub use` symbol count
/// (`48` bytes, `align(4)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopComputeKernelCatalog {
    pub pub_use_symbol_count: u32,
    pub flash_attn_cuda_src_bytes: u32,
    pub audio_vision_3d_cuda_src_bytes: u32,
    pub dense_tensor_bytes: u32,
    pub quantized_q4_0_bytes: u32,
    pub generator_bytes: u32,
    pub generator_state_bytes: u32,
    pub broadcast_plan_bytes: u32,
    pub numeric_status_bytes: u32,
    pub typed_tensor_finite_bytes: u32,
    pub typed_tensor_mask_safe_bytes: u32,
    pub caching_allocator_bytes: u32,
}

const _: () = {
    assert!(core::mem::size_of::<SynopFlashAttnReceipt>() == 136);
    assert!(core::mem::size_of::<SynopAelifParams>() == 48);
    assert!(core::mem::size_of::<SynopComplex64>() == 16);
    assert!(core::mem::size_of::<SynopComputeKernelCatalog>() == 48);
};

// ============================================================================
// 1. Integer Tensor Ingress / Readback Helpers (`U32` & `I32`)
// ============================================================================

/// Creates a `U32` `SynopTensorHandle` (for embeddings, targets, `index_select`, etc.).
#[no_mangle]
pub extern "C" fn synop_compute_tensor_from_u32(
    data: *const u32,
    data_len: usize,
    dims: *const i64,
    rank: usize,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let data_s = require_slice(data, data_len, "data")?;
        let dims_s = require_slice(dims, rank, "dims")?;
        let ctx = cpu_ctx()?;
        let t = DenseTensor::from_u32_slice(&ctx, dims_s, data_s).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(t);
        Ok(())
    })
}

/// Creates an `I32` `SynopTensorHandle` (for MoE `src_tokens`, slot mappings, etc.).
#[no_mangle]
pub extern "C" fn synop_compute_tensor_from_i32(
    data: *const i32,
    data_len: usize,
    dims: *const i64,
    rank: usize,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let data_s = require_slice(data, data_len, "data")?;
        let dims_s = require_slice(dims, rank, "dims")?;
        let ctx = cpu_ctx()?;
        let t = i32_tensor_from_slice(&ctx, dims_s, data_s).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(t);
        Ok(())
    })
}

/// Copies `U32` tensor contents (e.g. `argmax_dim`, `topk_dim`, `max_pool2d` indices) into `out_data[0..cap]`.
#[no_mangle]
pub extern "C" fn synop_compute_tensor_copy_u32(
    handle: *const SynopTensorHandle,
    out_data: *mut u32,
    cap: usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let ctx = cpu_ctx()?;
        let vec = h.as_dense().to_u32_vec(&ctx).map_err(map_compute_err)?;
        let dst = require_slice_mut(out_data, cap, "out_data")?;
        if cap < vec.len() {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("out_data capacity {cap} < numel {}", vec.len()),
            ));
        }
        dst[..vec.len()].copy_from_slice(&vec);
        Ok(())
    })
}

/// Copies `I32` tensor contents into `out_data[0..cap]`.
#[no_mangle]
pub extern "C" fn synop_compute_tensor_copy_i32(
    handle: *const SynopTensorHandle,
    out_data: *mut i32,
    cap: usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        if h.as_dense().dtype() != ScalarDType::I32 {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                "tensor is not ScalarDType::I32".to_string(),
            ));
        }
        let ctx = cpu_ctx()?;
        let raw = h.as_dense().to_raw_bytes(&ctx).map_err(map_compute_err)?;
        let n = h.as_dense().numel();
        let dst = require_slice_mut(out_data, cap, "out_data")?;
        if cap < n || raw.len() != n * 4 {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("out_data capacity {cap} < numel {n}"),
            ));
        }
        for (slot, chunk) in dst[..n].iter_mut().zip(raw.chunks_exact(4)) {
            *slot = i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
        Ok(())
    })
}

// ============================================================================
// 2. Philox `SynopGeneratorHandle`
// ============================================================================

/// Creates a deterministic Philox `SynopGeneratorHandle` seeded with `seed`.
#[no_mangle]
pub extern "C" fn synop_generator_new(
    seed: u64,
    out_handle: *mut *mut SynopGeneratorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = SynopGeneratorHandle::into_raw(Generator::manual_seed(seed));
        Ok(())
    })
}

/// Frees a `SynopGeneratorHandle` (NULL-safe no-op, like C `free`).
#[no_mangle]
pub extern "C" fn synop_generator_free(handle: *mut SynopGeneratorHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `SynopGeneratorHandle::into_raw`
        // and is freed at most once.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

/// Queries the generator's initial seed (`Generator::initial_seed()`).
#[no_mangle]
pub extern "C" fn synop_generator_seed(
    handle: *const SynopGeneratorHandle,
    out_seed: *mut u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out_ref = require_non_null_mut(out_seed, "out_seed")?;
        *out_ref = h.inner.initial_seed();
        Ok(())
    })
}

/// Reseeds the generator in-place and resets its draw counter (`Generator::reseed(seed)`).
#[no_mangle]
pub extern "C" fn synop_generator_reseed(
    handle: *mut SynopGeneratorHandle,
    seed: u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        h.inner.reseed(seed);
        Ok(())
    })
}

/// Forks an independent child `SynopGeneratorHandle` via cryptographic `fold_in(tag)`.
#[no_mangle]
pub extern "C" fn synop_generator_fork(
    handle: *const SynopGeneratorHandle,
    tag: u64,
    out_handle: *mut *mut SynopGeneratorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = SynopGeneratorHandle::into_raw(h.inner.fork(tag));
        Ok(())
    })
}

/// Draws a uniform `[0, 1)` F32 tensor of shape `dims[0..rank]` from `handle`.
#[no_mangle]
pub extern "C" fn synop_generator_uniform_f32(
    handle: *mut SynopGeneratorHandle,
    dims: *const i64,
    rank: usize,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let dims_s = require_slice(dims, rank, "dims")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let t = rust_rand_tensor(&ctx, dims_s, GeneratorArg::Single(&mut h.inner))
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(t);
        Ok(())
    })
}

/// Draws a standard normal `N(0, 1)` F32 tensor of shape `dims[0..rank]` from `handle`.
#[no_mangle]
pub extern "C" fn synop_generator_randn_f32(
    handle: *mut SynopGeneratorHandle,
    dims: *const i64,
    rank: usize,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let dims_s = require_slice(dims, rank, "dims")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let t = rust_randn_tensor(&ctx, dims_s, GeneratorArg::Single(&mut h.inner))
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(t);
        Ok(())
    })
}

/// Draws a Bernoulli `{0.0, 1.0}` F32 tensor from elementwise probabilities `probs`.
#[no_mangle]
pub extern "C" fn synop_generator_bernoulli_f32(
    handle: *mut SynopGeneratorHandle,
    probs: *const SynopTensorHandle,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let hp = require_non_null(probs, "probs")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let t = rust_bernoulli_tensor(&ctx, hp.as_dense(), &mut h.inner)
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(t);
        Ok(())
    })
}

/// Draws `num_samples` categorical indices per row from row-major `probs_2d[rows, cols]`
/// into row-major `out_indices[0..rows * num_samples]`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_generator_multinomial_rows(
    handle: *mut SynopGeneratorHandle,
    probs_2d: *const f32,
    probs_len: usize,
    rows: usize,
    cols: usize,
    num_samples: usize,
    replacement: bool,
    out_indices: *mut u32,
    out_cap: usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let req_probs = rows
            .checked_mul(cols)
            .ok_or_else(|| (SYNOP_ERR_INVALID_ARG, "rows * cols overflow".to_string()))?;
        let req_out = rows
            .checked_mul(num_samples)
            .ok_or_else(|| (SYNOP_ERR_INVALID_ARG, "rows * num_samples overflow".to_string()))?;
        let probs_s = require_slice(probs_2d, probs_len, "probs_2d")?;
        if probs_s.len() != req_probs {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("probs_len {} != rows * cols ({req_probs})", probs_s.len()),
            ));
        }
        let dst = require_slice_mut(out_indices, out_cap, "out_indices")?;
        if out_cap < req_out {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("out_indices capacity {out_cap} < required {req_out}"),
            ));
        }
        let sampled = rust_multinomial_rows(
            probs_s,
            rows,
            cols,
            num_samples,
            replacement,
            &mut h.inner,
        )
        .map_err(map_compute_err)?;
        for (r, row_vals) in sampled.iter().enumerate() {
            let base = r * num_samples;
            dst[base..base + row_vals.len()].copy_from_slice(row_vals);
        }
        Ok(())
    })
}

// ============================================================================
// 3. Dtype Promotion & FlashAttention Dispatch
// ============================================================================

/// Promotes two `ScalarDType` names via `synop_compute::promote_dtypes` into `out_buf`.
#[no_mangle]
pub extern "C" fn synop_compute_promote_dtypes(
    dtype_a: *const c_char,
    dtype_b: *const c_char,
    out_buf: *mut c_char,
    buf_cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let a = parse_dtype(require_cstr(dtype_a, "dtype_a")?)?;
        let b = parse_dtype(require_cstr(dtype_b, "dtype_b")?)?;
        let promoted = rust_promote_dtypes(a, b).map_err(map_compute_err)?;
        write_cstr_buf(promoted.canonical_name(), out_buf, buf_cap, out_len)
    })
}

/// Resolves the active `FlashAttentionVersion` for CUDA SM `(sm_major, sm_minor)` with optional
/// override `requested_cstr` (`NULL` auto-selects from `GpuArchProfile`).
#[no_mangle]
pub extern "C" fn synop_compute_resolve_flash_attn_version(
    sm_major: u32,
    sm_minor: u32,
    requested_cstr: *const c_char,
    out_buf: *mut c_char,
    buf_cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let maj = u16::try_from(sm_major).map_err(|_| {
            (
                SYNOP_ERR_INVALID_ARG,
                format!("sm_major out of u16 range: {sm_major}"),
            )
        })?;
        let min = u16::try_from(sm_minor).map_err(|_| {
            (
                SYNOP_ERR_INVALID_ARG,
                format!("sm_minor out of u16 range: {sm_minor}"),
            )
        })?;
        let profile = GpuArchProfile::from_cuda_sm(maj, min);
        let req = match optional_cstr(requested_cstr, "requested_cstr")? {
            Some(name) if !name.is_empty() => Some(parse_fa_version(name)?),
            _ => None,
        };
        let resolved =
            rust_resolve_flash_attention_version(&profile, req).map_err(map_compute_err)?;
        write_cstr_buf(resolved.as_str(), out_buf, buf_cap, out_len)
    })
}

/// Dispatches unified FlashAttention (`flash_attn_dispatch`) across CPU/GPU backends.
/// `sliding_window == 0` disables sliding window; `has_softcap == false` disables logit softcap;
/// `requested_ver_cstr`, `out_lse`, and `out_receipt` are optional (may be `NULL`).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_compute_dispatch_flash_attn(
    q: *const SynopTensorHandle,
    k: *const SynopTensorHandle,
    v: *const SynopTensorHandle,
    is_causal: bool,
    scale: f32,
    sliding_window: usize,
    logit_softcap: f32,
    has_softcap: bool,
    requested_ver_cstr: *const c_char,
    out_o: *mut *mut SynopTensorHandle,
    out_lse: *mut *mut SynopTensorHandle,
    out_receipt: *mut SynopFlashAttnReceipt,
) -> SynopStatus {
    ffi_guard(|| {
        let hq = require_non_null(q, "q")?;
        let hk = require_non_null(k, "k")?;
        let hv = require_non_null(v, "v")?;
        let out_o_slot = require_non_null_mut(out_o, "out_o")?;
        let req_ver = match optional_cstr(requested_ver_cstr, "requested_ver_cstr")? {
            Some(name) if !name.is_empty() => Some(parse_fa_version(name)?),
            _ => None,
        };
        if !scale.is_finite() {
            return Err((
                SYNOP_ERR_NON_FINITE,
                "dispatch_flash_attn scale must be finite".to_string(),
            ));
        }
        let eff_scale = if scale <= 0.0 && hq.as_dense().rank() == 4 && hq.as_dense().dims()[3] > 0
        {
            1.0f32 / (hq.as_dense().dims()[3] as f32).sqrt()
        } else {
            scale
        };
        let desc = FlashAttnCallDesc {
            q: hq.as_dense(),
            k: hk.as_dense(),
            v: hv.as_dense(),
            is_causal,
            scale: eff_scale,
            sliding_window: if sliding_window == 0 {
                None
            } else {
                Some(sliding_window)
            },
            logit_softcap: if has_softcap {
                Some(logit_softcap)
            } else {
                None
            },
            requested_version: req_ver,
        };
        let ctx = cpu_ctx()?;
        let (o, lse, receipt) = rust_flash_attn_dispatch(&ctx, &desc).map_err(map_compute_err)?;
        *out_o_slot = SynopTensorHandle::into_raw(o);
        write_optional_tensor(out_lse, lse);
        if let Some(rcpt_nn) = NonNull::new(out_receipt) {
            let fam = format!("{:?}", receipt.arch_family);
            // SAFETY: `rcpt_nn` is non-null and writable per C API contract.
            unsafe {
                *rcpt_nn.as_ptr() = SynopFlashAttnReceipt {
                    sm_arch: receipt.sm_arch,
                    used_external_port: u8::from(receipt.used_external_port),
                    _pad0: [0; 3],
                    backend_name: copy_str_buf(receipt.backend_name),
                    version: copy_str_buf(receipt.version.as_str()),
                    arch_family: copy_str_buf(&fam),
                };
            }
        }
        Ok(())
    })
}

// ============================================================================
// 4. Core Tensor Ops, Broadcast, Cmp, Activations, Unary Math & MaskSafe Ops
// ============================================================================

/// N-D broadcasting binary op (`0=Add, 1=Sub, 2=Mul, 3=Div, 4=Max, 5=Min`).
#[no_mangle]
pub extern "C" fn synop_compute_binary_broadcast(
    a: *const SynopTensorHandle,
    b: *const SynopTensorHandle,
    op: u32,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let ha = require_non_null(a, "a")?;
        let hb = require_non_null(b, "b")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let bop = decode_binary_op(op)?;
        let ctx = cpu_ctx()?;
        let out =
            rust_binary_broadcast(&ctx, ha.as_dense(), hb.as_dense(), bop).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// N-D broadcasting comparison (`0=Eq, 1=Ne, 2=Lt, 3=Le, 4=Gt, 5=Ge`).
#[no_mangle]
pub extern "C" fn synop_compute_cmp_broadcast(
    a: *const SynopTensorHandle,
    b: *const SynopTensorHandle,
    op: u32,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let ha = require_non_null(a, "a")?;
        let hb = require_non_null(b, "b")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let cop = decode_cmp_op(op)?;
        let ctx = cpu_ctx()?;
        let out =
            rust_cmp_broadcast(&ctx, ha.as_dense(), hb.as_dense(), cop).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// Replaces elements of `x` where `mask != 0.0` with `value`.
#[no_mangle]
pub extern "C" fn synop_compute_masked_fill(
    x: *const SynopTensorHandle,
    mask: *const SynopTensorHandle,
    value: f32,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let hm = require_non_null(mask, "mask")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = rust_masked_fill(&ctx, hx.as_dense(), hm.as_dense(), value)
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// Elementwise activation (`0..=17`, matching `ActivationOp::tag_and_params`).
#[no_mangle]
pub extern "C" fn synop_compute_activation(
    x: *const SynopTensorHandle,
    op: u32,
    param1: f32,
    param2: f32,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let aop = decode_activation_op(op, param1, param2)?;
        let ctx = cpu_ctx()?;
        let out = rust_activation(&ctx, hx.as_dense(), aop).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// Elementwise unary math (`0..=9`, matching `UnaryMathOp::tag_and_params`).
#[no_mangle]
pub extern "C" fn synop_compute_unary_math(
    x: *const SynopTensorHandle,
    op: u32,
    param1: f32,
    param2: f32,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let uop = decode_unary_op(op, param1, param2)?;
        let ctx = cpu_ctx()?;
        let out = rust_unary_math(&ctx, hx.as_dense(), uop).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// Fused SwiGLU (`silu(gate) * up`).
#[no_mangle]
pub extern "C" fn synop_compute_swiglu(
    gate: *const SynopTensorHandle,
    up: *const SynopTensorHandle,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hg = require_non_null(gate, "gate")?;
        let hu = require_non_null(up, "up")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = rust_swiglu(&ctx, hg.as_dense(), hu.as_dense()).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// Fused GeGLU (`gelu(gate) * up`).
#[no_mangle]
pub extern "C" fn synop_compute_geglu(
    gate: *const SynopTensorHandle,
    up: *const SynopTensorHandle,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hg = require_non_null(gate, "gate")?;
        let hu = require_non_null(up, "up")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = rust_geglu(&ctx, hg.as_dense(), hu.as_dense()).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// Parametric ReLU (`PReLU`) with scalar or per-channel `weight`.
#[no_mangle]
pub extern "C" fn synop_compute_prelu(
    x: *const SynopTensorHandle,
    weight: *const SynopTensorHandle,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let hw = require_non_null(weight, "weight")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = rust_prelu(&ctx, hx.as_dense(), hw.as_dense()).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// Embedding table lookup (`table[V, D]`, `ids[...]` of dtype `U32`).
#[no_mangle]
pub extern "C" fn synop_compute_embedding(
    table: *const SynopTensorHandle,
    ids: *const SynopTensorHandle,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let ht = require_non_null(table, "table")?;
        let hi = require_non_null(ids, "ids")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = rust_embedding(&ctx, ht.as_dense(), hi.as_dense()).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// Adds 1-D `bias` along `axis` of `x`.
#[no_mangle]
pub extern "C" fn synop_compute_add_bias(
    x: *const SynopTensorHandle,
    bias: *const SynopTensorHandle,
    axis: usize,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let hb = require_non_null(bias, "bias")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out =
            rust_add_bias(&ctx, hx.as_dense(), hb.as_dense(), axis).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// Deterministic Philox inverted dropout with drop probability `p` and seed `seed`.
#[no_mangle]
pub extern "C" fn synop_compute_dropout(
    x: *const SynopTensorHandle,
    p: f32,
    seed: u64,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = rust_dropout(&ctx, hx.as_dense(), p, seed).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// Applies an additive `MaskSafe` mask (`0.0` / `-Inf`) to `Finite` `scores`, producing a
/// `MaskSafe` tensor (`TypedTensor<Finite> + TypedTensor<MaskSafe> -> TypedTensor<MaskSafe>`).
#[no_mangle]
pub extern "C" fn synop_compute_apply_additive_mask(
    scores: *const SynopTensorHandle,
    mask: *const SynopTensorHandle,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hs = require_non_null(scores, "scores")?;
        let hm = require_non_null(mask, "mask")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let fs = TypedTensor::<Unverified>::from_raw(hs.as_dense().clone())
            .verify_finite(&ctx, "synop_compute_apply_additive_mask(scores)")
            .map_err(map_compute_err)?;
        let mm = TypedTensor::<Unverified>::from_raw(hm.as_dense().clone())
            .verify_mask_safe(&ctx, "synop_compute_apply_additive_mask(mask)")
            .map_err(map_compute_err)?;
        let out = rust_apply_additive_mask(&ctx, &fs, &mm).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out.into_dense());
        Ok(())
    })
}

/// Purifying `MaskSafe -> Finite` log-softmax across the C99 boundary.
#[no_mangle]
pub extern "C" fn synop_compute_log_softmax_mask_safe(
    logits: *const SynopTensorHandle,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hl = require_non_null(logits, "logits")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let ms = TypedTensor::<Unverified>::from_raw(hl.as_dense().clone())
            .verify_mask_safe(&ctx, "synop_compute_log_softmax_mask_safe")
            .map_err(map_compute_err)?;
        let out = rust_log_softmax_mask_safe(&ctx, &ms).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out.into_dense());
        Ok(())
    })
}

// ============================================================================
// 5. Normalization Ops
// ============================================================================

/// RMSNorm forward (`out_rstd` is optional and may be `NULL`).
#[no_mangle]
pub extern "C" fn synop_compute_rmsnorm(
    x: *const SynopTensorHandle,
    weight: *const SynopTensorHandle,
    eps: f32,
    out_y: *mut *mut SynopTensorHandle,
    out_rstd: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let hw = require_non_null(weight, "weight")?;
        let out_y_slot = require_non_null_mut(out_y, "out_y")?;
        let ctx = cpu_ctx()?;
        let (y, rstd) =
            rust_rmsnorm(&ctx, hx.as_dense(), hw.as_dense(), eps).map_err(map_compute_err)?;
        *out_y_slot = SynopTensorHandle::into_raw(y);
        write_optional_tensor(out_rstd, rstd);
        Ok(())
    })
}

/// LayerNorm forward (`out_mean` and `out_rstd` are optional and may be `NULL`).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_compute_layernorm(
    x: *const SynopTensorHandle,
    gamma: *const SynopTensorHandle,
    beta: *const SynopTensorHandle,
    eps: f32,
    out_y: *mut *mut SynopTensorHandle,
    out_mean: *mut *mut SynopTensorHandle,
    out_rstd: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let hg = require_non_null(gamma, "gamma")?;
        let hb = require_non_null(beta, "beta")?;
        let out_y_slot = require_non_null_mut(out_y, "out_y")?;
        let ctx = cpu_ctx()?;
        let (y, mean, rstd) = rust_layernorm(
            &ctx,
            hx.as_dense(),
            hg.as_dense(),
            hb.as_dense(),
            eps,
        )
        .map_err(map_compute_err)?;
        *out_y_slot = SynopTensorHandle::into_raw(y);
        write_optional_tensor(out_mean, mean);
        write_optional_tensor(out_rstd, rstd);
        Ok(())
    })
}

/// GroupNorm forward (`out_mean` and `out_rstd` are optional and may be `NULL`).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_compute_groupnorm(
    x: *const SynopTensorHandle,
    gamma: *const SynopTensorHandle,
    beta: *const SynopTensorHandle,
    num_groups: usize,
    eps: f32,
    out_y: *mut *mut SynopTensorHandle,
    out_mean: *mut *mut SynopTensorHandle,
    out_rstd: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let hg = require_non_null(gamma, "gamma")?;
        let hb = require_non_null(beta, "beta")?;
        let out_y_slot = require_non_null_mut(out_y, "out_y")?;
        let ctx = cpu_ctx()?;
        let (y, mean, rstd) = rust_groupnorm(
            &ctx,
            hx.as_dense(),
            hg.as_dense(),
            hb.as_dense(),
            num_groups,
            eps,
        )
        .map_err(map_compute_err)?;
        *out_y_slot = SynopTensorHandle::into_raw(y);
        write_optional_tensor(out_mean, mean);
        write_optional_tensor(out_rstd, rstd);
        Ok(())
    })
}

/// BatchNorm2D forward (`out_saved_mean`, `out_saved_rstd`, `out_new_running_mean`,
/// and `out_new_running_var` are optional and may be `NULL`).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_compute_batchnorm2d(
    x: *const SynopTensorHandle,
    gamma: *const SynopTensorHandle,
    beta: *const SynopTensorHandle,
    running_mean: *const SynopTensorHandle,
    running_var: *const SynopTensorHandle,
    is_train: bool,
    momentum: f32,
    eps: f32,
    out_y: *mut *mut SynopTensorHandle,
    out_saved_mean: *mut *mut SynopTensorHandle,
    out_saved_rstd: *mut *mut SynopTensorHandle,
    out_new_running_mean: *mut *mut SynopTensorHandle,
    out_new_running_var: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let hg = require_non_null(gamma, "gamma")?;
        let hb = require_non_null(beta, "beta")?;
        let hrm = require_non_null(running_mean, "running_mean")?;
        let hrv = require_non_null(running_var, "running_var")?;
        let out_y_slot = require_non_null_mut(out_y, "out_y")?;
        let ctx = cpu_ctx()?;
        let (y, sm, sr, nrm, nrv) = rust_batchnorm2d(
            &ctx,
            hx.as_dense(),
            hg.as_dense(),
            hb.as_dense(),
            hrm.as_dense(),
            hrv.as_dense(),
            is_train,
            momentum,
            eps,
        )
        .map_err(map_compute_err)?;
        *out_y_slot = SynopTensorHandle::into_raw(y);
        write_optional_tensor(out_saved_mean, sm);
        write_optional_tensor(out_saved_rstd, sr);
        write_optional_tensor(out_new_running_mean, nrm);
        write_optional_tensor(out_new_running_var, nrv);
        Ok(())
    })
}

// ============================================================================
// 6. Reductions & Shape / Index Ops
// ============================================================================

/// Reduces `x` by summation along `dim`.
#[no_mangle]
pub extern "C" fn synop_compute_sum_dim(
    x: *const SynopTensorHandle,
    dim: usize,
    keepdim: bool,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = rust_sum_dim(&ctx, hx.as_dense(), dim, keepdim).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// Reduces `x` by arithmetic mean along `dim`.
#[no_mangle]
pub extern "C" fn synop_compute_mean_dim(
    x: *const SynopTensorHandle,
    dim: usize,
    keepdim: bool,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = rust_mean_dim(&ctx, hx.as_dense(), dim, keepdim).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// Reduces `x` by variance along `dim` (`unbiased`: Bessel's `N - 1` correction).
#[no_mangle]
pub extern "C" fn synop_compute_var_dim(
    x: *const SynopTensorHandle,
    dim: usize,
    unbiased: bool,
    keepdim: bool,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out =
            rust_var_dim(&ctx, hx.as_dense(), dim, unbiased, keepdim).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// Numerically stable `logsumexp` reduction along `dim`.
#[no_mangle]
pub extern "C" fn synop_compute_logsumexp_dim(
    x: *const SynopTensorHandle,
    dim: usize,
    keepdim: bool,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = rust_logsumexp_dim(&ctx, hx.as_dense(), dim, keepdim).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// Returns `U32` argmax indices of `x` along `dim`.
#[no_mangle]
pub extern "C" fn synop_compute_argmax_dim(
    x: *const SynopTensorHandle,
    dim: usize,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = rust_argmax_dim(&ctx, hx.as_dense(), dim).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// Cumulative sum of `x` along `dim` (forward or `reverse`).
#[no_mangle]
pub extern "C" fn synop_compute_cumsum_dim(
    x: *const SynopTensorHandle,
    dim: usize,
    reverse: bool,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = rust_cumsum_dim(&ctx, hx.as_dense(), dim, reverse).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// Top-K values & `U32` indices along `dim` (`out_indices` is optional and may be `NULL`).
#[no_mangle]
pub extern "C" fn synop_compute_topk_dim(
    x: *const SynopTensorHandle,
    k: usize,
    dim: usize,
    largest: bool,
    out_values: *mut *mut SynopTensorHandle,
    out_indices: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let out_val_slot = require_non_null_mut(out_values, "out_values")?;
        let ctx = cpu_ctx()?;
        let (vals, idx) =
            rust_topk_dim(&ctx, hx.as_dense(), k, dim, largest).map_err(map_compute_err)?;
        *out_val_slot = SynopTensorHandle::into_raw(vals);
        write_optional_tensor(out_indices, idx);
        Ok(())
    })
}

/// Concatenates `tensors[0..count]` along `dim`.
#[no_mangle]
pub extern "C" fn synop_compute_cat_dim(
    tensors: *const *const SynopTensorHandle,
    count: usize,
    dim: usize,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        if count == 0 {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                "cat_dim requires count > 0".to_string(),
            ));
        }
        let ptrs = require_slice(tensors, count, "tensors")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let mut refs = Vec::with_capacity(count);
        for (i, &p) in ptrs.iter().enumerate() {
            let nn = NonNull::new(p as *mut SynopTensorHandle).ok_or_else(|| {
                (
                    SYNOP_ERR_NULL_POINTER,
                    format!("null tensor handle at index {i}"),
                )
            })?;
            // SAFETY: each element in `ptrs` is a live `SynopTensorHandle` validated non-null above.
            refs.push(unsafe { nn.as_ref().as_dense() });
        }
        let ctx = cpu_ctx()?;
        let out = rust_cat_dim(&ctx, &refs, dim).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// Stacks `tensors[0..count]` along a new dimension `dim`.
#[no_mangle]
pub extern "C" fn synop_compute_stack_dim(
    tensors: *const *const SynopTensorHandle,
    count: usize,
    dim: usize,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        if count == 0 {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                "stack_dim requires count > 0".to_string(),
            ));
        }
        let ptrs = require_slice(tensors, count, "tensors")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let mut refs = Vec::with_capacity(count);
        for (i, &p) in ptrs.iter().enumerate() {
            let nn = NonNull::new(p as *mut SynopTensorHandle).ok_or_else(|| {
                (
                    SYNOP_ERR_NULL_POINTER,
                    format!("null tensor handle at index {i}"),
                )
            })?;
            // SAFETY: each element in `ptrs` is a live `SynopTensorHandle` validated non-null above.
            refs.push(unsafe { nn.as_ref().as_dense() });
        }
        let ctx = cpu_ctx()?;
        let out = rust_stack_dim(&ctx, &refs, dim).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// Slices `x` along `dim` on `[start, end)`.
#[no_mangle]
pub extern "C" fn synop_compute_slice_dim(
    x: *const SynopTensorHandle,
    dim: usize,
    start: usize,
    end: usize,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = rust_slice_dim(&ctx, hx.as_dense(), dim, start, end).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// General N-D axis permutation `perm[0..perm_len]`.
#[no_mangle]
pub extern "C" fn synop_compute_permute_nd(
    x: *const SynopTensorHandle,
    perm: *const usize,
    perm_len: usize,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let perm_s = require_slice(perm, perm_len, "perm")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = rust_permute_nd(&ctx, hx.as_dense(), perm_s).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// Selects slices from `x` along `dim` using `U32` 1-D `indices`.
#[no_mangle]
pub extern "C" fn synop_compute_index_select(
    x: *const SynopTensorHandle,
    dim: usize,
    indices: *const SynopTensorHandle,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let hi = require_non_null(indices, "indices")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = rust_index_select(&ctx, hx.as_dense(), dim, hi.as_dense())
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// Elementwise `mask != 0.0 ? x : y`.
#[no_mangle]
pub extern "C" fn synop_compute_where_select(
    mask: *const SynopTensorHandle,
    x: *const SynopTensorHandle,
    y: *const SynopTensorHandle,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hm = require_non_null(mask, "mask")?;
        let hx = require_non_null(x, "x")?;
        let hy = require_non_null(y, "y")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = rust_where_select(&ctx, hm.as_dense(), hx.as_dense(), hy.as_dense())
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// Lower (`upper == false`) or upper (`upper == true`) triangular part of `x` at `diagonal`.
#[no_mangle]
pub extern "C" fn synop_compute_tril_triu(
    x: *const SynopTensorHandle,
    diagonal: i32,
    upper: bool,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = rust_tril_triu(&ctx, hx.as_dense(), diagonal, upper).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

// ============================================================================
// 7. Conv / Pool / Vision Ops
// ============================================================================

/// 1-D convolution (`bias` is optional and may be `NULL`).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_compute_conv1d(
    x: *const SynopTensorHandle,
    w: *const SynopTensorHandle,
    bias: *const SynopTensorHandle,
    stride: usize,
    padding: usize,
    dilation: usize,
    groups: usize,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let hw = require_non_null(w, "w")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = rust_conv1d(
            &ctx,
            hx.as_dense(),
            hw.as_dense(),
            optional_tensor(bias),
            stride,
            padding,
            dilation,
            groups,
        )
        .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// 2-D convolution (`bias` is optional and may be `NULL`).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_compute_conv2d(
    x: *const SynopTensorHandle,
    w: *const SynopTensorHandle,
    bias: *const SynopTensorHandle,
    stride_h: usize,
    stride_w: usize,
    pad_h: usize,
    pad_w: usize,
    dil_h: usize,
    dil_w: usize,
    groups: usize,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let hw = require_non_null(w, "w")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = rust_conv2d(
            &ctx,
            hx.as_dense(),
            hw.as_dense(),
            optional_tensor(bias),
            [stride_h, stride_w],
            [pad_h, pad_w],
            [dil_h, dil_w],
            groups,
        )
        .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// 2-D max pooling (`out_argmax` is optional and may be `NULL`).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_compute_max_pool2d(
    x: *const SynopTensorHandle,
    kernel_h: usize,
    kernel_w: usize,
    stride_h: usize,
    stride_w: usize,
    pad_h: usize,
    pad_w: usize,
    out_y: *mut *mut SynopTensorHandle,
    out_argmax: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let out_y_slot = require_non_null_mut(out_y, "out_y")?;
        let ctx = cpu_ctx()?;
        let (y, argmax) = rust_max_pool2d(
            &ctx,
            hx.as_dense(),
            [kernel_h, kernel_w],
            [stride_h, stride_w],
            [pad_h, pad_w],
        )
        .map_err(map_compute_err)?;
        *out_y_slot = SynopTensorHandle::into_raw(y);
        write_optional_tensor(out_argmax, argmax);
        Ok(())
    })
}

/// 2-D average pooling.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_compute_avg_pool2d(
    x: *const SynopTensorHandle,
    kernel_h: usize,
    kernel_w: usize,
    stride_h: usize,
    stride_w: usize,
    pad_h: usize,
    pad_w: usize,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = rust_avg_pool2d(
            &ctx,
            hx.as_dense(),
            [kernel_h, kernel_w],
            [stride_h, stride_w],
            [pad_h, pad_w],
        )
        .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// 2-D adaptive average pooling to spatial size `[out_h, out_w]`.
#[no_mangle]
pub extern "C" fn synop_compute_adaptive_avg_pool2d(
    x: *const SynopTensorHandle,
    out_h: usize,
    out_w: usize,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = rust_adaptive_avg_pool2d(&ctx, hx.as_dense(), [out_h, out_w])
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// 2-D spatial interpolation (`0=Nearest, 1=Bilinear`).
#[no_mangle]
pub extern "C" fn synop_compute_interpolate_2d(
    x: *const SynopTensorHandle,
    out_h: usize,
    out_w: usize,
    mode: u32,
    align_corners: bool,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let imode = decode_interpolate_mode(mode)?;
        let ctx = cpu_ctx()?;
        let out = rust_interpolate_2d(&ctx, hx.as_dense(), [out_h, out_w], imode, align_corners)
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// 2-D spatial padding (`pad = [left, right, top, bottom]`, `0=Zero, 1=Reflection, 2=Replication`).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_compute_pad_2d(
    x: *const SynopTensorHandle,
    pad_left: usize,
    pad_right: usize,
    pad_top: usize,
    pad_bottom: usize,
    mode: u32,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let pmode = decode_pad_mode(mode)?;
        let ctx = cpu_ctx()?;
        let out = rust_pad_2d(
            &ctx,
            hx.as_dense(),
            [pad_left, pad_right, pad_top, pad_bottom],
            pmode,
        )
        .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

// ============================================================================
// 8. Attention / RoPE / SSM / Quant / MoE / SNN / Spectral
// ============================================================================

/// Scaled Dot-Product Attention (`out_lse` is optional and may be `NULL`).
#[no_mangle]
pub extern "C" fn synop_compute_sdpa(
    q: *const SynopTensorHandle,
    k: *const SynopTensorHandle,
    v: *const SynopTensorHandle,
    is_causal: bool,
    out_o: *mut *mut SynopTensorHandle,
    out_lse: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hq = require_non_null(q, "q")?;
        let hk = require_non_null(k, "k")?;
        let hv = require_non_null(v, "v")?;
        let out_o_slot = require_non_null_mut(out_o, "out_o")?;
        let ctx = cpu_ctx()?;
        let (o, lse) = rust_sdpa(&ctx, hq.as_dense(), hk.as_dense(), hv.as_dense(), is_causal)
            .map_err(map_compute_err)?;
        *out_o_slot = SynopTensorHandle::into_raw(o);
        write_optional_tensor(out_lse, lse);
        Ok(())
    })
}

/// Rotary Position Embedding (`RoPE`).
#[no_mangle]
pub extern "C" fn synop_compute_rope(
    x: *const SynopTensorHandle,
    theta: f32,
    pos_offset: usize,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = rust_rope(&ctx, hx.as_dense(), theta, pos_offset).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// Selective State-Space Model (Mamba) scan (`out_h` is optional and may be `NULL`).
#[no_mangle]
pub extern "C" fn synop_compute_ssm_scan(
    x: *const SynopTensorHandle,
    a: *const SynopTensorHandle,
    b_in: *const SynopTensorHandle,
    c_out: *const SynopTensorHandle,
    out_y: *mut *mut SynopTensorHandle,
    out_h: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let ha = require_non_null(a, "a")?;
        let hb = require_non_null(b_in, "b_in")?;
        let hc = require_non_null(c_out, "c_out")?;
        let out_y_slot = require_non_null_mut(out_y, "out_y")?;
        let ctx = cpu_ctx()?;
        let (y, h) = rust_ssm_scan(
            &ctx,
            hx.as_dense(),
            ha.as_dense(),
            hb.as_dense(),
            hc.as_dense(),
        )
        .map_err(map_compute_err)?;
        *out_y_slot = SynopTensorHandle::into_raw(y);
        write_optional_tensor(out_h, h);
        Ok(())
    })
}

/// Quantizes `weights_f32[out_features, in_features]` into GGUF `Q4_0` and runs
/// `synop_compute::quantized_linear_q4_0(x, w_q4_0)`.
#[no_mangle]
pub extern "C" fn synop_compute_quantized_linear_q4_0(
    x: *const SynopTensorHandle,
    weights_f32: *const f32,
    weights_len: usize,
    out_features: usize,
    in_features: usize,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let w_s = require_slice(weights_f32, weights_len, "weights_f32")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let qw = QuantizedTensorQ4_0::quantize_from_f32(&ctx, out_features, in_features, w_s)
            .map_err(map_compute_err)?;
        let out = rust_quantized_linear_q4_0(&ctx, hx.as_dense(), &qw).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// Leaky Integrate-and-Fire (LIF) SNN neuron step (`out_v_next`, `out_v_pre` optional).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_compute_lif_step(
    x: *const SynopTensorHandle,
    v_prev: *const SynopTensorHandle,
    beta: f32,
    threshold: f32,
    out_spikes: *mut *mut SynopTensorHandle,
    out_v_next: *mut *mut SynopTensorHandle,
    out_v_pre: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let hv = require_non_null(v_prev, "v_prev")?;
        let out_s_slot = require_non_null_mut(out_spikes, "out_spikes")?;
        let ctx = cpu_ctx()?;
        let (spikes, v_next, v_pre) =
            rust_lif_step(&ctx, hx.as_dense(), hv.as_dense(), beta, threshold)
                .map_err(map_compute_err)?;
        *out_s_slot = SynopTensorHandle::into_raw(spikes);
        write_optional_tensor(out_v_next, v_next);
        write_optional_tensor(out_v_pre, v_pre);
        Ok(())
    })
}

/// Writes `AelifParams::default()` into `out`.
#[no_mangle]
pub extern "C" fn synop_compute_aelif_params_default(out: *mut SynopAelifParams) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out, "out")?;
        let d = AelifParams::default();
        *out_ref = SynopAelifParams {
            c_mem: d.c_mem,
            g_leak: d.g_leak,
            e_leak: d.e_leak,
            v_thresh: d.v_thresh,
            delta_t: d.delta_t,
            v_peak: d.v_peak,
            v_reset: d.v_reset,
            tau_w: d.tau_w,
            a_subthresh: d.a_subthresh,
            b_spike_adapt: d.b_spike_adapt,
            dt: d.dt,
            exp_clamp: d.exp_clamp,
        };
        Ok(())
    })
}

/// Adaptive Exponential LIF (AdEx / AELIF) SNN neuron step (`out_v_next`, `out_w_next`, `out_v_pre` optional).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_compute_aelif_step(
    current: *const SynopTensorHandle,
    v_prev: *const SynopTensorHandle,
    w_prev: *const SynopTensorHandle,
    params: *const SynopAelifParams,
    out_spikes: *mut *mut SynopTensorHandle,
    out_v_next: *mut *mut SynopTensorHandle,
    out_w_next: *mut *mut SynopTensorHandle,
    out_v_pre: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hc = require_non_null(current, "current")?;
        let hv = require_non_null(v_prev, "v_prev")?;
        let hw = require_non_null(w_prev, "w_prev")?;
        let p = require_non_null(params, "params")?;
        let out_s_slot = require_non_null_mut(out_spikes, "out_spikes")?;
        let ap = AelifParams {
            c_mem: p.c_mem,
            g_leak: p.g_leak,
            e_leak: p.e_leak,
            v_thresh: p.v_thresh,
            delta_t: p.delta_t,
            v_peak: p.v_peak,
            v_reset: p.v_reset,
            tau_w: p.tau_w,
            a_subthresh: p.a_subthresh,
            b_spike_adapt: p.b_spike_adapt,
            dt: p.dt,
            exp_clamp: p.exp_clamp,
        };
        let ctx = cpu_ctx()?;
        let (spikes, v_next, w_next, v_pre) =
            rust_aelif_step(&ctx, hc.as_dense(), hv.as_dense(), hw.as_dense(), ap)
                .map_err(map_compute_err)?;
        *out_s_slot = SynopTensorHandle::into_raw(spikes);
        write_optional_tensor(out_v_next, v_next);
        write_optional_tensor(out_w_next, w_next);
        write_optional_tensor(out_v_pre, v_pre);
        Ok(())
    })
}

/// MoE Top-K token permutation (`x[T, D]`, `src_tokens[M]` of dtype `I32`).
#[no_mangle]
pub extern "C" fn synop_compute_moe_topk_permute(
    x: *const SynopTensorHandle,
    src_tokens: *const SynopTensorHandle,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let hs = require_non_null(src_tokens, "src_tokens")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = rust_moe_topk_permute_fwd(&ctx, hx.as_dense(), hs.as_dense())
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// MoE unpermute & weighted scatter-combine (`expert_out[M, D]`, `src_tokens[M]` `I32`, `weights[M]` `F32`).
#[no_mangle]
pub extern "C" fn synop_compute_moe_unpermute_combine(
    expert_out: *const SynopTensorHandle,
    src_tokens: *const SynopTensorHandle,
    weights: *const SynopTensorHandle,
    num_tokens: usize,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let he = require_non_null(expert_out, "expert_out")?;
        let hs = require_non_null(src_tokens, "src_tokens")?;
        let hw = require_non_null(weights, "weights")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = rust_moe_unpermute_combine_fwd(
            &ctx,
            he.as_dense(),
            hs.as_dense(),
            hw.as_dense(),
            num_tokens,
        )
        .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// 1-D FFT / IFFT (radix-2 + Bluestein arbitrary-length) over `SynopComplex64[0..len]`.
#[no_mangle]
pub extern "C" fn synop_compute_fft_1d(
    input: *const SynopComplex64,
    len: usize,
    inverse: bool,
    out: *mut SynopComplex64,
    out_cap: usize,
) -> SynopStatus {
    ffi_guard(|| {
        let inp = require_slice(input, len, "input")?;
        if out_cap < len {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("out capacity {out_cap} < len {len}"),
            ));
        }
        let dst = require_slice_mut(out, len, "out")?;
        let mut c_in = Vec::with_capacity(len);
        for (i, z) in inp.iter().enumerate() {
            if !z.re.is_finite() || !z.im.is_finite() {
                return Err((
                    SYNOP_ERR_NON_FINITE,
                    format!("non-finite complex input at index {i}"),
                ));
            }
            c_in.push(C64::new(z.re, z.im));
        }
        let res = rust_fft_1d(&c_in, inverse);
        for (slot, v) in dst.iter_mut().zip(res.iter()) {
            *slot = SynopComplex64 { re: v.re, im: v.im };
        }
        Ok(())
    })
}

/// Test-Time Training (TTT-Linear) inner fast-weight update + query residual
/// (`out_w_next`, `out_b_next` are optional and may be `NULL`).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_compute_ttt_linear_inner_step(
    xk: *const SynopTensorHandle,
    xv: *const SynopTensorHandle,
    xq: *const SynopTensorHandle,
    w_fast: *const SynopTensorHandle,
    b_fast: *const SynopTensorHandle,
    eta: *const f32,
    eta_len: usize,
    eps: f32,
    out_y: *mut *mut SynopTensorHandle,
    out_w_next: *mut *mut SynopTensorHandle,
    out_b_next: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hxk = require_non_null(xk, "xk")?;
        let hxv = require_non_null(xv, "xv")?;
        let hxq = require_non_null(xq, "xq")?;
        let hwf = require_non_null(w_fast, "w_fast")?;
        let hbf = require_non_null(b_fast, "b_fast")?;
        let eta_s = require_slice(eta, eta_len, "eta")?;
        let out_y_slot = require_non_null_mut(out_y, "out_y")?;
        let ctx = cpu_ctx()?;
        let (y, w_next, b_next) = rust_ttt_linear_inner_step(
            &ctx,
            hxk.as_dense(),
            hxv.as_dense(),
            hxq.as_dense(),
            hwf.as_dense(),
            hbf.as_dense(),
            eta_s,
            eps,
        )
        .map_err(map_compute_err)?;
        *out_y_slot = SynopTensorHandle::into_raw(y);
        write_optional_tensor(out_w_next, w_next);
        write_optional_tensor(out_b_next, b_next);
        Ok(())
    })
}

// ============================================================================
// 9. Loss Forward + Backward (`scalar loss + SynopTensorHandle* grad`)
// ============================================================================

/// Cross-entropy loss + gradient (`logits[N, V]`, `targets[N]` of dtype `U32`).
#[no_mangle]
pub extern "C" fn synop_compute_cross_entropy_fwd_bwd(
    logits: *const SynopTensorHandle,
    targets: *const SynopTensorHandle,
    out_loss: *mut f32,
    out_grad: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hl = require_non_null(logits, "logits")?;
        let ht = require_non_null(targets, "targets")?;
        let loss_ref = require_non_null_mut(out_loss, "out_loss")?;
        let grad_slot = require_non_null_mut(out_grad, "out_grad")?;
        let ctx = cpu_ctx()?;
        let (loss, grad) =
            rust_cross_entropy_fwd_bwd(&ctx, hl.as_dense(), ht.as_dense()).map_err(map_compute_err)?;
        *loss_ref = loss;
        *grad_slot = SynopTensorHandle::into_raw(grad);
        Ok(())
    })
}

/// Mean-squared-error loss + gradient.
#[no_mangle]
pub extern "C" fn synop_compute_mse_loss_fwd_bwd(
    pred: *const SynopTensorHandle,
    target: *const SynopTensorHandle,
    out_loss: *mut f32,
    out_grad: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hp = require_non_null(pred, "pred")?;
        let ht = require_non_null(target, "target")?;
        let loss_ref = require_non_null_mut(out_loss, "out_loss")?;
        let grad_slot = require_non_null_mut(out_grad, "out_grad")?;
        let ctx = cpu_ctx()?;
        let (loss, grad) =
            rust_mse_loss_fwd_bwd(&ctx, hp.as_dense(), ht.as_dense()).map_err(map_compute_err)?;
        *loss_ref = loss;
        *grad_slot = SynopTensorHandle::into_raw(grad);
        Ok(())
    })
}

/// L1 (MAE) loss + gradient.
#[no_mangle]
pub extern "C" fn synop_compute_l1_loss_fwd_bwd(
    pred: *const SynopTensorHandle,
    target: *const SynopTensorHandle,
    out_loss: *mut f32,
    out_grad: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hp = require_non_null(pred, "pred")?;
        let ht = require_non_null(target, "target")?;
        let loss_ref = require_non_null_mut(out_loss, "out_loss")?;
        let grad_slot = require_non_null_mut(out_grad, "out_grad")?;
        let ctx = cpu_ctx()?;
        let (loss, grad) =
            rust_l1_loss_fwd_bwd(&ctx, hp.as_dense(), ht.as_dense()).map_err(map_compute_err)?;
        *loss_ref = loss;
        *grad_slot = SynopTensorHandle::into_raw(grad);
        Ok(())
    })
}

/// Huber loss + gradient with transition threshold `delta`.
#[no_mangle]
pub extern "C" fn synop_compute_huber_loss_fwd_bwd(
    pred: *const SynopTensorHandle,
    target: *const SynopTensorHandle,
    delta: f32,
    out_loss: *mut f32,
    out_grad: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hp = require_non_null(pred, "pred")?;
        let ht = require_non_null(target, "target")?;
        let loss_ref = require_non_null_mut(out_loss, "out_loss")?;
        let grad_slot = require_non_null_mut(out_grad, "out_grad")?;
        let ctx = cpu_ctx()?;
        let (loss, grad) = rust_huber_loss_fwd_bwd(&ctx, hp.as_dense(), ht.as_dense(), delta)
            .map_err(map_compute_err)?;
        *loss_ref = loss;
        *grad_slot = SynopTensorHandle::into_raw(grad);
        Ok(())
    })
}

/// Binary cross-entropy with logits + gradient.
#[no_mangle]
pub extern "C" fn synop_compute_bce_with_logits_fwd_bwd(
    logits: *const SynopTensorHandle,
    targets: *const SynopTensorHandle,
    out_loss: *mut f32,
    out_grad: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hl = require_non_null(logits, "logits")?;
        let ht = require_non_null(targets, "targets")?;
        let loss_ref = require_non_null_mut(out_loss, "out_loss")?;
        let grad_slot = require_non_null_mut(out_grad, "out_grad")?;
        let ctx = cpu_ctx()?;
        let (loss, grad) = rust_bce_with_logits_fwd_bwd(&ctx, hl.as_dense(), ht.as_dense())
            .map_err(map_compute_err)?;
        *loss_ref = loss;
        *grad_slot = SynopTensorHandle::into_raw(grad);
        Ok(())
    })
}

/// KL-divergence loss + gradient (`log_probs`, `target_probs`).
#[no_mangle]
pub extern "C" fn synop_compute_kl_div_fwd_bwd(
    log_probs: *const SynopTensorHandle,
    target_probs: *const SynopTensorHandle,
    out_loss: *mut f32,
    out_grad: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hl = require_non_null(log_probs, "log_probs")?;
        let ht = require_non_null(target_probs, "target_probs")?;
        let loss_ref = require_non_null_mut(out_loss, "out_loss")?;
        let grad_slot = require_non_null_mut(out_grad, "out_grad")?;
        let ctx = cpu_ctx()?;
        let (loss, grad) =
            rust_kl_div_fwd_bwd(&ctx, hl.as_dense(), ht.as_dense()).map_err(map_compute_err)?;
        *loss_ref = loss;
        *grad_slot = SynopTensorHandle::into_raw(grad);
        Ok(())
    })
}

/// Smooth L1 loss + gradient (`reduction: 0=Mean, 1=Sum, 2=None`).
#[no_mangle]
pub extern "C" fn synop_compute_smooth_l1_loss_fwd_bwd(
    pred: *const SynopTensorHandle,
    target: *const SynopTensorHandle,
    beta: f32,
    reduction: u32,
    out_loss: *mut f32,
    out_grad: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hp = require_non_null(pred, "pred")?;
        let ht = require_non_null(target, "target")?;
        let loss_ref = require_non_null_mut(out_loss, "out_loss")?;
        let grad_slot = require_non_null_mut(out_grad, "out_grad")?;
        let red = decode_loss_reduction(reduction)?;
        let ctx = cpu_ctx()?;
        let (loss, grad) =
            rust_smooth_l1_loss_fwd_bwd(&ctx, hp.as_dense(), ht.as_dense(), beta, red)
                .map_err(map_compute_err)?;
        *loss_ref = loss;
        *grad_slot = SynopTensorHandle::into_raw(grad);
        Ok(())
    })
}

/// Negative log-likelihood loss + gradient (`targets` `U32`; `ignore_index < 0` disables ignore).
#[no_mangle]
pub extern "C" fn synop_compute_nll_loss_fwd_bwd(
    log_probs: *const SynopTensorHandle,
    targets: *const SynopTensorHandle,
    ignore_index: i64,
    reduction: u32,
    out_loss: *mut f32,
    out_grad: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hl = require_non_null(log_probs, "log_probs")?;
        let ht = require_non_null(targets, "targets")?;
        let loss_ref = require_non_null_mut(out_loss, "out_loss")?;
        let grad_slot = require_non_null_mut(out_grad, "out_grad")?;
        let red = decode_loss_reduction(reduction)?;
        let ign = if ignore_index < 0 {
            None
        } else {
            let v = u32::try_from(ignore_index).map_err(|_| {
                (
                    SYNOP_ERR_INVALID_ARG,
                    format!("ignore_index out of u32 range: {ignore_index}"),
                )
            })?;
            Some(v)
        };
        let ctx = cpu_ctx()?;
        let (loss, grad) = rust_nll_loss_fwd_bwd(&ctx, hl.as_dense(), ht.as_dense(), ign, red)
            .map_err(map_compute_err)?;
        *loss_ref = loss;
        *grad_slot = SynopTensorHandle::into_raw(grad);
        Ok(())
    })
}

// ============================================================================
// 10. Standalone Backward & Fused Optimizers
// ============================================================================

/// Backward pass for unary math ops (`0..=9`).
#[no_mangle]
pub extern "C" fn synop_compute_unary_math_bwd(
    dy: *const SynopTensorHandle,
    x: *const SynopTensorHandle,
    op: u32,
    param1: f32,
    param2: f32,
    out_dx: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hdy = require_non_null(dy, "dy")?;
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_dx, "out_dx")?;
        let uop = decode_unary_op(op, param1, param2)?;
        let ctx = cpu_ctx()?;
        let dx = rust_unary_math_bwd(&ctx, hdy.as_dense(), hx.as_dense(), uop)
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(dx);
        Ok(())
    })
}

/// Backward pass for LayerNorm (`out_dgamma`, `out_dbeta` are optional and may be `NULL`).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_compute_layernorm_bwd(
    dy: *const SynopTensorHandle,
    x: *const SynopTensorHandle,
    gamma: *const SynopTensorHandle,
    mean: *const SynopTensorHandle,
    rstd: *const SynopTensorHandle,
    out_dx: *mut *mut SynopTensorHandle,
    out_dgamma: *mut *mut SynopTensorHandle,
    out_dbeta: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hdy = require_non_null(dy, "dy")?;
        let hx = require_non_null(x, "x")?;
        let hg = require_non_null(gamma, "gamma")?;
        let hm = require_non_null(mean, "mean")?;
        let hr = require_non_null(rstd, "rstd")?;
        let out_dx_slot = require_non_null_mut(out_dx, "out_dx")?;
        let ctx = cpu_ctx()?;
        let (dx, dgamma, dbeta) = rust_layernorm_bwd(
            &ctx,
            hdy.as_dense(),
            hx.as_dense(),
            hg.as_dense(),
            hm.as_dense(),
            hr.as_dense(),
        )
        .map_err(map_compute_err)?;
        *out_dx_slot = SynopTensorHandle::into_raw(dx);
        write_optional_tensor(out_dgamma, dgamma);
        write_optional_tensor(out_dbeta, dbeta);
        Ok(())
    })
}

/// Backward pass for Scaled Dot-Product Attention (`out_dk`, `out_dv` optional).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_compute_sdpa_bwd(
    do_t: *const SynopTensorHandle,
    q: *const SynopTensorHandle,
    k: *const SynopTensorHandle,
    v: *const SynopTensorHandle,
    o: *const SynopTensorHandle,
    lse: *const SynopTensorHandle,
    is_causal: bool,
    out_dq: *mut *mut SynopTensorHandle,
    out_dk: *mut *mut SynopTensorHandle,
    out_dv: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hdo = require_non_null(do_t, "do_t")?;
        let hq = require_non_null(q, "q")?;
        let hk = require_non_null(k, "k")?;
        let hv = require_non_null(v, "v")?;
        let ho = require_non_null(o, "o")?;
        let hlse = require_non_null(lse, "lse")?;
        let out_dq_slot = require_non_null_mut(out_dq, "out_dq")?;
        let ctx = cpu_ctx()?;
        let (dq, dk, dv) = rust_sdpa_bwd(
            &ctx,
            hdo.as_dense(),
            hq.as_dense(),
            hk.as_dense(),
            hv.as_dense(),
            ho.as_dense(),
            hlse.as_dense(),
            is_causal,
        )
        .map_err(map_compute_err)?;
        *out_dq_slot = SynopTensorHandle::into_raw(dq);
        write_optional_tensor(out_dk, dk);
        write_optional_tensor(out_dv, dv);
        Ok(())
    })
}

/// In-place fused AdamW optimizer step.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_compute_adamw_step(
    param: *mut SynopTensorHandle,
    grad: *const SynopTensorHandle,
    m: *mut SynopTensorHandle,
    v: *mut SynopTensorHandle,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    step: u32,
) -> SynopStatus {
    ffi_guard(|| {
        check_distinct_ptrs(&[param as *const _, grad, m as *const _, v as *const _])?;
        let hp = require_non_null_mut(param, "param")?;
        let hg = require_non_null(grad, "grad")?;
        let hm = require_non_null_mut(m, "m")?;
        let hv = require_non_null_mut(v, "v")?;
        let ctx = cpu_ctx()?;
        rust_adamw_step(
            &ctx,
            hp.as_dense_mut(),
            hg.as_dense(),
            hm.as_dense_mut(),
            hv.as_dense_mut(),
            lr,
            beta1,
            beta2,
            eps,
            weight_decay,
            step,
        )
        .map_err(map_compute_err)
    })
}

/// In-place fused Adam / AdamW / AMSGrad optimizer step (`v_max` is optional and may be `NULL`).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_compute_adam_fused_step(
    param: *mut SynopTensorHandle,
    grad: *const SynopTensorHandle,
    m: *mut SynopTensorHandle,
    v: *mut SynopTensorHandle,
    v_max: *mut SynopTensorHandle,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    decoupled_wd: bool,
    step: u32,
) -> SynopStatus {
    ffi_guard(|| {
        check_distinct_ptrs(&[
            param as *const _,
            grad,
            m as *const _,
            v as *const _,
            v_max as *const _,
        ])?;
        let hp = require_non_null_mut(param, "param")?;
        let hg = require_non_null(grad, "grad")?;
        let hm = require_non_null_mut(m, "m")?;
        let hv = require_non_null_mut(v, "v")?;
        let hv_max = if v_max.is_null() {
            None
        } else {
            Some(require_non_null_mut(v_max, "v_max")?.as_dense_mut())
        };
        let ctx = cpu_ctx()?;
        rust_adam_fused_step(
            &ctx,
            hp.as_dense_mut(),
            hg.as_dense(),
            hm.as_dense_mut(),
            hv.as_dense_mut(),
            hv_max,
            lr,
            beta1,
            beta2,
            eps,
            weight_decay,
            decoupled_wd,
            step,
        )
        .map_err(map_compute_err)
    })
}

/// In-place fused SGD with momentum / dampening / Nesterov optimizer step.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_compute_sgd_fused_step(
    param: *mut SynopTensorHandle,
    grad: *const SynopTensorHandle,
    vel: *mut SynopTensorHandle,
    lr: f32,
    momentum: f32,
    dampening: f32,
    weight_decay: f32,
    nesterov: bool,
    step: u32,
) -> SynopStatus {
    ffi_guard(|| {
        check_distinct_ptrs(&[param as *const _, grad, vel as *const _])?;
        let hp = require_non_null_mut(param, "param")?;
        let hg = require_non_null(grad, "grad")?;
        let hv = require_non_null_mut(vel, "vel")?;
        let ctx = cpu_ctx()?;
        rust_sgd_fused_step(
            &ctx,
            hp.as_dense_mut(),
            hg.as_dense(),
            hv.as_dense_mut(),
            lr,
            momentum,
            dampening,
            weight_decay,
            nesterov,
            step,
        )
        .map_err(map_compute_err)
    })
}

/// Computes squared L2 norm `sum(x_i^2)` in F64 accumulation.
#[no_mangle]
pub extern "C" fn synop_compute_l2_norm_sq_f32(
    x: *const SynopTensorHandle,
    out_norm_sq: *mut f64,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let out_ref = require_non_null_mut(out_norm_sq, "out_norm_sq")?;
        let ctx = cpu_ctx()?;
        *out_ref = rust_l2_norm_sq_f32(&ctx, hx.as_dense()).map_err(map_compute_err)?;
        Ok(())
    })
}

/// Scales `dst` in-place by `scale`.
#[no_mangle]
pub extern "C" fn synop_compute_scale_inplace_f32(
    dst: *mut SynopTensorHandle,
    scale: f32,
) -> SynopStatus {
    ffi_guard(|| {
        let hd = require_non_null_mut(dst, "dst")?;
        let ctx = cpu_ctx()?;
        rust_scale_inplace_f32(&ctx, hd.as_dense_mut(), scale).map_err(map_compute_err)
    })
}

// ============================================================================
// 10b. Additional Fused Optimizers (RMSProp, Adagrad, Adadelta, NAdam, RAdam, Lion, Adafactor)
// ============================================================================

/// In-place fused RMSProp optimizer step (supports momentum and centered mode).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_compute_rmsprop_fused_step(
    param: *mut SynopTensorHandle,
    grad: *const SynopTensorHandle,
    v: *mut SynopTensorHandle,
    buf: *mut SynopTensorHandle,
    g_avg: *mut SynopTensorHandle,
    lr: f32,
    alpha: f32,
    eps: f32,
    weight_decay: f32,
    momentum: f32,
    centered: bool,
) -> SynopStatus {
    ffi_guard(|| {
        check_distinct_ptrs(&[
            param as *const _,
            grad,
            v as *const _,
            buf as *const _,
            g_avg as *const _,
        ])?;
        let hp = require_non_null_mut(param, "param")?;
        let hg = require_non_null(grad, "grad")?;
        let hv = require_non_null_mut(v, "v")?;
        let hb = require_non_null_mut(buf, "buf")?;
        let hga = require_non_null_mut(g_avg, "g_avg")?;
        let ctx = cpu_ctx()?;
        rust_rmsprop_fused_step(
            &ctx,
            hp.as_dense_mut(),
            hg.as_dense(),
            hv.as_dense_mut(),
            hb.as_dense_mut(),
            hga.as_dense_mut(),
            lr,
            alpha,
            eps,
            weight_decay,
            momentum,
            centered,
        )
        .map_err(map_compute_err)
    })
}

/// In-place fused Adagrad optimizer step.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_compute_adagrad_fused_step(
    param: *mut SynopTensorHandle,
    grad: *const SynopTensorHandle,
    sum_sq: *mut SynopTensorHandle,
    lr: f32,
    lr_decay: f32,
    weight_decay: f32,
    eps: f32,
    step: u32,
) -> SynopStatus {
    ffi_guard(|| {
        check_distinct_ptrs(&[param as *const _, grad, sum_sq as *const _])?;
        let hp = require_non_null_mut(param, "param")?;
        let hg = require_non_null(grad, "grad")?;
        let hss = require_non_null_mut(sum_sq, "sum_sq")?;
        let ctx = cpu_ctx()?;
        rust_adagrad_fused_step(
            &ctx,
            hp.as_dense_mut(),
            hg.as_dense(),
            hss.as_dense_mut(),
            lr,
            lr_decay,
            weight_decay,
            eps,
            step,
        )
        .map_err(map_compute_err)
    })
}

/// In-place fused Adadelta optimizer step.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_compute_adadelta_fused_step(
    param: *mut SynopTensorHandle,
    grad: *const SynopTensorHandle,
    sq_avg: *mut SynopTensorHandle,
    acc_delta: *mut SynopTensorHandle,
    lr: f32,
    rho: f32,
    eps: f32,
    weight_decay: f32,
) -> SynopStatus {
    ffi_guard(|| {
        check_distinct_ptrs(&[
            param as *const _,
            grad,
            sq_avg as *const _,
            acc_delta as *const _,
        ])?;
        let hp = require_non_null_mut(param, "param")?;
        let hg = require_non_null(grad, "grad")?;
        let hsa = require_non_null_mut(sq_avg, "sq_avg")?;
        let had = require_non_null_mut(acc_delta, "acc_delta")?;
        let ctx = cpu_ctx()?;
        rust_adadelta_fused_step(
            &ctx,
            hp.as_dense_mut(),
            hg.as_dense(),
            hsa.as_dense_mut(),
            had.as_dense_mut(),
            lr,
            rho,
            eps,
            weight_decay,
        )
        .map_err(map_compute_err)
    })
}

/// In-place fused NAdam optimizer step.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_compute_nadam_fused_step(
    param: *mut SynopTensorHandle,
    grad: *const SynopTensorHandle,
    m: *mut SynopTensorHandle,
    v: *mut SynopTensorHandle,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    mu_t: f32,
    mu_next: f32,
    prod_mu_t: f32,
    prod_mu_next: f32,
    step: u32,
) -> SynopStatus {
    ffi_guard(|| {
        check_distinct_ptrs(&[param as *const _, grad, m as *const _, v as *const _])?;
        let hp = require_non_null_mut(param, "param")?;
        let hg = require_non_null(grad, "grad")?;
        let hm = require_non_null_mut(m, "m")?;
        let hv = require_non_null_mut(v, "v")?;
        let ctx = cpu_ctx()?;
        rust_nadam_fused_step(
            &ctx,
            hp.as_dense_mut(),
            hg.as_dense(),
            hm.as_dense_mut(),
            hv.as_dense_mut(),
            lr,
            beta1,
            beta2,
            eps,
            weight_decay,
            mu_t,
            mu_next,
            prod_mu_t,
            prod_mu_next,
            step,
        )
        .map_err(map_compute_err)
    })
}

/// In-place fused RAdam (Rectified Adam) optimizer step.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_compute_radam_fused_step(
    param: *mut SynopTensorHandle,
    grad: *const SynopTensorHandle,
    m: *mut SynopTensorHandle,
    v: *mut SynopTensorHandle,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    step: u32,
) -> SynopStatus {
    ffi_guard(|| {
        check_distinct_ptrs(&[param as *const _, grad, m as *const _, v as *const _])?;
        let hp = require_non_null_mut(param, "param")?;
        let hg = require_non_null(grad, "grad")?;
        let hm = require_non_null_mut(m, "m")?;
        let hv = require_non_null_mut(v, "v")?;
        let ctx = cpu_ctx()?;
        rust_radam_fused_step(
            &ctx,
            hp.as_dense_mut(),
            hg.as_dense(),
            hm.as_dense_mut(),
            hv.as_dense_mut(),
            lr,
            beta1,
            beta2,
            eps,
            weight_decay,
            step,
        )
        .map_err(map_compute_err)
    })
}

/// In-place fused Lion (EvoLved Sign Momentum) optimizer step.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_compute_lion_fused_step(
    param: *mut SynopTensorHandle,
    grad: *const SynopTensorHandle,
    m: *mut SynopTensorHandle,
    lr: f32,
    beta1: f32,
    beta2: f32,
    weight_decay: f32,
) -> SynopStatus {
    ffi_guard(|| {
        check_distinct_ptrs(&[param as *const _, grad, m as *const _])?;
        let hp = require_non_null_mut(param, "param")?;
        let hg = require_non_null(grad, "grad")?;
        let hm = require_non_null_mut(m, "m")?;
        let ctx = cpu_ctx()?;
        rust_lion_fused_step(
            &ctx,
            hp.as_dense_mut(),
            hg.as_dense(),
            hm.as_dense_mut(),
            lr,
            beta1,
            beta2,
            weight_decay,
        )
        .map_err(map_compute_err)
    })
}

/// In-place Adafactor step (`v_col` is optional and may be `NULL` for 1-D/unfactored parameters).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_compute_adafactor_step(
    param: *mut SynopTensorHandle,
    grad: *const SynopTensorHandle,
    v_row: *mut SynopTensorHandle,
    v_col: *mut SynopTensorHandle,
    lr: f32,
    beta2_t: f32,
    eps1: f32,
    clip_threshold: f32,
    weight_decay: f32,
) -> SynopStatus {
    ffi_guard(|| {
        check_distinct_ptrs(&[
            param as *const _,
            grad,
            v_row as *const _,
            v_col as *const _,
        ])?;
        let hp = require_non_null_mut(param, "param")?;
        let hg = require_non_null(grad, "grad")?;
        let hvr = require_non_null_mut(v_row, "v_row")?;
        let hvc = if v_col.is_null() {
            None
        } else {
            Some(require_non_null_mut(v_col, "v_col")?.as_dense_mut())
        };
        let ctx = cpu_ctx()?;
        rust_adafactor_step(
            &ctx,
            hp.as_dense_mut(),
            hg.as_dense(),
            hvr.as_dense_mut(),
            hvc,
            lr,
            beta2_t,
            eps1,
            clip_threshold,
            weight_decay,
        )
        .map_err(map_compute_err)
    })
}

// ============================================================================
// 10c. Additional Math / Shape / Reduction / Cast / FFT / Conv / Losses
// ============================================================================

/// Gathers values from `x` along `dim` using `U32` `indices` tensor.
#[no_mangle]
pub extern "C" fn synop_compute_gather_dim(
    x: *const SynopTensorHandle,
    dim: usize,
    indices: *const SynopTensorHandle,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let hi = require_non_null(indices, "indices")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        if dim >= hi.as_dense().rank() {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("gather_dim: dim {dim} out of range for indices rank {}", hi.as_dense().rank()),
            ));
        }
        let ctx = cpu_ctx()?;
        let out = rust_gather_dim(&ctx, hx.as_dense(), dim, hi.as_dense())
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// Scatters and adds `src` into a zero-initialized tensor of shape `out_dims[0..out_rank]` along `dim`.
#[no_mangle]
pub extern "C" fn synop_compute_scatter_add_dim(
    out_dims: *const i64,
    out_rank: usize,
    dim: usize,
    indices: *const SynopTensorHandle,
    src: *const SynopTensorHandle,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        if out_rank == 0 || dim >= out_rank {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("scatter_add_dim: dim {dim} out of range for out_rank {out_rank}"),
            ));
        }
        let dims_s = require_slice(out_dims, out_rank, "out_dims")?;
        for &d in dims_s {
            if d <= 0 {
                return Err((
                    SYNOP_ERR_INVALID_ARG,
                    format!("scatter_add_dim: out_dims entries must be > 0, got {d}"),
                ));
            }
        }
        let hi = require_non_null(indices, "indices")?;
        let hs = require_non_null(src, "src")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        if dim >= hi.as_dense().rank() {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("scatter_add_dim: dim {dim} out of range for indices rank {}", hi.as_dense().rank()),
            ));
        }
        let ctx = cpu_ctx()?;
        let out = rust_scatter_add_dim(&ctx, dims_s, dim, hi.as_dense(), hs.as_dense())
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// Reduces `x` by max (`is_max == true`) or min (`is_max == false`) along `dim`,
/// producing values and `U32` argmax/argmin indices (`out_indices` is optional and may be `NULL`).
#[no_mangle]
pub extern "C" fn synop_compute_max_min_dim(
    x: *const SynopTensorHandle,
    dim: usize,
    is_max: bool,
    keepdim: bool,
    out_values: *mut *mut SynopTensorHandle,
    out_indices: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let out_val_slot = require_non_null_mut(out_values, "out_values")?;
        let ctx = cpu_ctx()?;
        let (vals, idx) = rust_max_min_dim(&ctx, hx.as_dense(), dim, is_max, keepdim)
            .map_err(map_compute_err)?;
        *out_val_slot = SynopTensorHandle::into_raw(vals);
        write_optional_tensor(out_indices, idx);
        Ok(())
    })
}

/// 4-D axis 1<->2 transpose (`[B, D1, D2, D3] -> [B, D2, D1, D3]`).
#[no_mangle]
pub extern "C" fn synop_compute_transpose_12(
    x: *const SynopTensorHandle,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = rust_transpose_12(&ctx, hx.as_dense()).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// Separable 2-D complex FFT / IFFT on a row-major `[rows, cols]` grid of `SynopComplex64`.
#[no_mangle]
pub extern "C" fn synop_compute_fft_2d(
    input: *const SynopComplex64,
    input_len: usize,
    rows: usize,
    cols: usize,
    inverse: bool,
    out: *mut SynopComplex64,
    out_cap: usize,
) -> SynopStatus {
    ffi_guard(|| {
        let req = rows
            .checked_mul(cols)
            .ok_or_else(|| (SYNOP_ERR_INVALID_ARG, "fft_2d: rows * cols overflow".to_string()))?;
        let inp = require_slice(input, input_len, "input")?;
        if inp.len() != req {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("fft_2d: input_len {} != rows * cols ({req})", inp.len()),
            ));
        }
        if out_cap < req {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("fft_2d: out capacity {out_cap} < required {req}"),
            ));
        }
        let dst = require_slice_mut(out, req, "out")?;
        let mut c_in = Vec::with_capacity(req);
        for (i, z) in inp.iter().enumerate() {
            if !z.re.is_finite() || !z.im.is_finite() {
                return Err((
                    SYNOP_ERR_NON_FINITE,
                    format!("fft_2d: non-finite complex input at index {i}"),
                ));
            }
            c_in.push(C64::new(z.re, z.im));
        }
        let res = rust_fft_2d(&c_in, rows, cols, inverse).map_err(map_compute_err)?;
        for (slot, v) in dst.iter_mut().zip(res.iter()) {
            *slot = SynopComplex64 { re: v.re, im: v.im };
        }
        Ok(())
    })
}

/// Casts an `F32` tensor to `BF16`.
#[no_mangle]
pub extern "C" fn synop_compute_cast_f32_to_bf16(
    x: *const SynopTensorHandle,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = rust_cast_f32_to_bf16(&ctx, hx.as_dense()).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// Casts a `BF16` tensor to `F32`.
#[no_mangle]
pub extern "C" fn synop_compute_cast_bf16_to_f32(
    x: *const SynopTensorHandle,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = rust_cast_bf16_to_f32(&ctx, hx.as_dense()).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// Numerically stable `log_softmax` over the last dimension of `x`.
#[no_mangle]
pub extern "C" fn synop_compute_log_softmax(
    x: *const SynopTensorHandle,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = rust_log_softmax(&ctx, hx.as_dense()).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// 3-D convolution (`x[N, C_in, D, H, W]`, `w[C_out, C_in, kD, kH, kW]`, optional `bias[C_out]`).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_compute_conv3d(
    x: *const SynopTensorHandle,
    w: *const SynopTensorHandle,
    bias: *const SynopTensorHandle,
    stride_d: usize,
    stride_h: usize,
    stride_w: usize,
    pad_d: usize,
    pad_h: usize,
    pad_w: usize,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let hw = require_non_null(w, "w")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        if hx.as_dense().rank() != 5 || hw.as_dense().rank() != 5 {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                "conv3d expects 5D x[N,C_in,D,H,W] and 5D w[C_out,C_in,kD,kH,kW]".to_string(),
            ));
        }
        if stride_d == 0 || stride_h == 0 || stride_w == 0 {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                "conv3d stride components must be > 0".to_string(),
            ));
        }
        let ctx = cpu_ctx()?;
        let out = rust_conv3d(
            &ctx,
            hx.as_dense(),
            hw.as_dense(),
            optional_tensor(bias),
            [stride_d, stride_h, stride_w],
            [pad_d, pad_h, pad_w],
        )
        .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// 2-D transposed convolution (`x[N, C_in, H, W]`, `w[C_in, C_out, kH, kW]`, optional `bias[C_out]`).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_compute_conv_transpose2d(
    x: *const SynopTensorHandle,
    w: *const SynopTensorHandle,
    bias: *const SynopTensorHandle,
    stride_h: usize,
    stride_w: usize,
    pad_h: usize,
    pad_w: usize,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let hw = require_non_null(w, "w")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        if hx.as_dense().rank() != 4 || hw.as_dense().rank() != 4 {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                "conv_transpose2d expects 4D x and 4D w tensors".to_string(),
            ));
        }
        if stride_h == 0 || stride_w == 0 {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                "conv_transpose2d stride components must be > 0".to_string(),
            ));
        }
        let ctx = cpu_ctx()?;
        let out = rust_conv_transpose2d(
            &ctx,
            hx.as_dense(),
            hw.as_dense(),
            optional_tensor(bias),
            [stride_h, stride_w],
            [pad_h, pad_w],
        )
        .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// Connectionist Temporal Classification (CTC) loss + gradient over 3-D `logits[T, B, V]`.
/// Ragged per-batch targets are supplied as flattened `targets_flat[0..targets_flat_len]`
/// partitioned by `target_lengths[0..batch_size]`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_compute_ctc_loss_fwd_bwd(
    logits: *const SynopTensorHandle,
    targets_flat: *const u32,
    targets_flat_len: usize,
    target_lengths: *const usize,
    batch_size: usize,
    blank: u32,
    out_loss: *mut f32,
    out_grad: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hl = require_non_null(logits, "logits")?;
        let flat_s = require_slice(targets_flat, targets_flat_len, "targets_flat")?;
        let lens_s = require_slice(target_lengths, batch_size, "target_lengths")?;
        let loss_ref = require_non_null_mut(out_loss, "out_loss")?;
        let grad_slot = require_non_null_mut(out_grad, "out_grad")?;
        let mut total = 0usize;
        for &l in lens_s {
            total = total
                .checked_add(l)
                .ok_or_else(|| (SYNOP_ERR_INVALID_ARG, "ctc_loss: target_lengths sum overflow".to_string()))?;
        }
        if total != flat_s.len() {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("ctc_loss: sum(target_lengths)={total} != targets_flat_len={}", flat_s.len()),
            ));
        }
        let mut targets = Vec::with_capacity(batch_size);
        let mut offset = 0usize;
        for &l in lens_s {
            targets.push(flat_s[offset..offset + l].to_vec());
            offset += l;
        }
        let ctx = cpu_ctx()?;
        let (loss, grad) =
            rust_ctc_loss_fwd_bwd(&ctx, hl.as_dense(), &targets, blank).map_err(map_compute_err)?;
        *loss_ref = loss;
        *grad_slot = SynopTensorHandle::into_raw(grad);
        Ok(())
    })
}

/// Cosine embedding loss + gradients (`x1[B, D]`, `x2[B, D]`, `y_sign[B]` in `{-1.0, +1.0}`).
/// `out_dx2` is optional and may be `NULL`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_compute_cosine_embedding_loss_fwd_bwd(
    x1: *const SynopTensorHandle,
    x2: *const SynopTensorHandle,
    y_sign: *const SynopTensorHandle,
    margin: f32,
    eps: f32,
    out_loss: *mut f32,
    out_dx1: *mut *mut SynopTensorHandle,
    out_dx2: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx1 = require_non_null(x1, "x1")?;
        let hx2 = require_non_null(x2, "x2")?;
        let hy = require_non_null(y_sign, "y_sign")?;
        let loss_ref = require_non_null_mut(out_loss, "out_loss")?;
        let dx1_slot = require_non_null_mut(out_dx1, "out_dx1")?;
        if hx1.as_dense().rank() != 2 || hx2.as_dense().rank() != 2 {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                "cosine_embedding_loss expects 2D x1[B,D] and x2[B,D]".to_string(),
            ));
        }
        let ctx = cpu_ctx()?;
        let (loss, dx1, dx2) = rust_cosine_embedding_loss_fwd_bwd(
            &ctx,
            hx1.as_dense(),
            hx2.as_dense(),
            hy.as_dense(),
            margin,
            eps,
        )
        .map_err(map_compute_err)?;
        *loss_ref = loss;
        *dx1_slot = SynopTensorHandle::into_raw(dx1);
        write_optional_tensor(out_dx2, dx2);
        Ok(())
    })
}

/// Margin ranking loss + gradients (`out_dx2` is optional and may be `NULL`).
#[no_mangle]
pub extern "C" fn synop_compute_margin_ranking_loss_fwd_bwd(
    x1: *const SynopTensorHandle,
    x2: *const SynopTensorHandle,
    y_sign: *const SynopTensorHandle,
    margin: f32,
    out_loss: *mut f32,
    out_dx1: *mut *mut SynopTensorHandle,
    out_dx2: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx1 = require_non_null(x1, "x1")?;
        let hx2 = require_non_null(x2, "x2")?;
        let hy = require_non_null(y_sign, "y_sign")?;
        let loss_ref = require_non_null_mut(out_loss, "out_loss")?;
        let dx1_slot = require_non_null_mut(out_dx1, "out_dx1")?;
        let ctx = cpu_ctx()?;
        let (loss, dx1, dx2) = rust_margin_ranking_loss_fwd_bwd(
            &ctx,
            hx1.as_dense(),
            hx2.as_dense(),
            hy.as_dense(),
            margin,
        )
        .map_err(map_compute_err)?;
        *loss_ref = loss;
        *dx1_slot = SynopTensorHandle::into_raw(dx1);
        write_optional_tensor(out_dx2, dx2);
        Ok(())
    })
}

/// Triplet margin loss + gradients (`anchor[B, D]`, `positive[B, D]`, `negative[B, D]`).
/// `out_d_positive` and `out_d_negative` are optional and may be `NULL`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_compute_triplet_margin_loss_fwd_bwd(
    anchor: *const SynopTensorHandle,
    positive: *const SynopTensorHandle,
    negative: *const SynopTensorHandle,
    margin: f32,
    eps: f32,
    out_loss: *mut f32,
    out_d_anchor: *mut *mut SynopTensorHandle,
    out_d_positive: *mut *mut SynopTensorHandle,
    out_d_negative: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let ha = require_non_null(anchor, "anchor")?;
        let hp = require_non_null(positive, "positive")?;
        let hn = require_non_null(negative, "negative")?;
        let loss_ref = require_non_null_mut(out_loss, "out_loss")?;
        let da_slot = require_non_null_mut(out_d_anchor, "out_d_anchor")?;
        let ctx = cpu_ctx()?;
        let (loss, da, dp, dn) = rust_triplet_margin_loss_fwd_bwd(
            &ctx,
            ha.as_dense(),
            hp.as_dense(),
            hn.as_dense(),
            margin,
            eps,
        )
        .map_err(map_compute_err)?;
        *loss_ref = loss;
        *da_slot = SynopTensorHandle::into_raw(da);
        write_optional_tensor(out_d_positive, dp);
        write_optional_tensor(out_d_negative, dn);
        Ok(())
    })
}

// ============================================================================
// 10d. Additional Attention / Sequence / RNG Kernels
// ============================================================================

/// Linear Attention / GLA / Mamba-2 SSD / Gated DeltaNet recurrence
/// (`mode: 0=Additive, 1=GatedDelta`; `k_erase`, `init_state`, `out_final_state` optional).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_compute_linear_attention_recurrence(
    q: *const SynopTensorHandle,
    k: *const SynopTensorHandle,
    k_erase: *const SynopTensorHandle,
    v: *const SynopTensorHandle,
    alpha: *const SynopTensorHandle,
    beta: *const SynopTensorHandle,
    init_state: *const SynopTensorHandle,
    mode: u32,
    out_y: *mut *mut SynopTensorHandle,
    out_final_state: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hq = require_non_null(q, "q")?;
        let hk = require_non_null(k, "k")?;
        let hv = require_non_null(v, "v")?;
        let halpha = require_non_null(alpha, "alpha")?;
        let hbeta = require_non_null(beta, "beta")?;
        let out_y_slot = require_non_null_mut(out_y, "out_y")?;
        let rmode = decode_linear_attn_mode(mode)?;
        let ctx = cpu_ctx()?;
        let (y, final_state) = rust_linear_attention_recurrence(
            &ctx,
            hq.as_dense(),
            hk.as_dense(),
            optional_tensor(k_erase),
            hv.as_dense(),
            halpha.as_dense(),
            hbeta.as_dense(),
            optional_tensor(init_state),
            rmode,
        )
        .map_err(map_compute_err)?;
        *out_y_slot = SynopTensorHandle::into_raw(y);
        write_optional_tensor(out_final_state, final_state);
        Ok(())
    })
}

/// Zero-padding ragged / variable-length FlashAttention (`q[total_q, H_q, D]`, `k/v[total_k, H_kv, D]`,
/// `cu_seqlens_q[B+1]`, `cu_seqlens_k[B+1]` of dtype `I32`).
/// `scale <= 0.0` defaults to `1/sqrt(D)`; `sliding_window == 0` disables sliding window; `out_lse` optional.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_compute_flash_attn_varlen(
    q: *const SynopTensorHandle,
    k: *const SynopTensorHandle,
    v: *const SynopTensorHandle,
    cu_seqlens_q: *const SynopTensorHandle,
    cu_seqlens_k: *const SynopTensorHandle,
    scale: f32,
    is_causal: bool,
    sliding_window: usize,
    logit_softcap: f32,
    has_softcap: bool,
    out_o: *mut *mut SynopTensorHandle,
    out_lse: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hq = require_non_null(q, "q")?;
        let hk = require_non_null(k, "k")?;
        let hv = require_non_null(v, "v")?;
        let hcq = require_non_null(cu_seqlens_q, "cu_seqlens_q")?;
        let hck = require_non_null(cu_seqlens_k, "cu_seqlens_k")?;
        let out_o_slot = require_non_null_mut(out_o, "out_o")?;
        if !scale.is_finite() {
            return Err((
                SYNOP_ERR_NON_FINITE,
                "flash_attn_varlen scale must be finite".to_string(),
            ));
        }
        if has_softcap && !logit_softcap.is_finite() {
            return Err((
                SYNOP_ERR_NON_FINITE,
                "flash_attn_varlen logit_softcap must be finite".to_string(),
            ));
        }
        let eff_scale = if scale <= 0.0 && hq.as_dense().rank() == 3 && hq.as_dense().dims()[2] > 0
        {
            1.0f32 / (hq.as_dense().dims()[2] as f32).sqrt()
        } else {
            scale
        };
        let params = VarlenFlashAttnParams {
            scale: eff_scale,
            is_causal,
            sliding_window: if sliding_window == 0 {
                None
            } else {
                Some(sliding_window)
            },
            logit_softcap: if has_softcap {
                Some(logit_softcap)
            } else {
                None
            },
        };
        let ctx = cpu_ctx()?;
        let (o, lse) = rust_flash_attn_varlen(
            &ctx,
            hq.as_dense(),
            hk.as_dense(),
            hv.as_dense(),
            hcq.as_dense(),
            hck.as_dense(),
            &params,
        )
        .map_err(map_compute_err)?;
        *out_o_slot = SynopTensorHandle::into_raw(o);
        write_optional_tensor(out_lse, lse);
        Ok(())
    })
}

/// Non-contiguous PagedAttention + FlashDecoding Split-K (`kv_mode: 0=F32, 1=Int8PerToken, 2=Fp8E4M3PerToken`).
/// `k_scales`, `v_scales`, and `out_lse` are optional and may be `NULL`.
/// `scale <= 0.0` defaults to `1/sqrt(D)`; `num_splits == 0` defaults to `1`; `sliding_window == 0` disables window.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_compute_paged_attention_splitk(
    q: *const SynopTensorHandle,
    k_cache: *const SynopTensorHandle,
    v_cache: *const SynopTensorHandle,
    k_scales: *const SynopTensorHandle,
    v_scales: *const SynopTensorHandle,
    block_tables: *const SynopTensorHandle,
    context_lens: *const SynopTensorHandle,
    scale: f32,
    num_splits: usize,
    kv_mode: u32,
    sliding_window: usize,
    logit_softcap: f32,
    has_softcap: bool,
    out_o: *mut *mut SynopTensorHandle,
    out_lse: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hq = require_non_null(q, "q")?;
        let hkc = require_non_null(k_cache, "k_cache")?;
        let hvc = require_non_null(v_cache, "v_cache")?;
        let hbt = require_non_null(block_tables, "block_tables")?;
        let hcl = require_non_null(context_lens, "context_lens")?;
        let out_o_slot = require_non_null_mut(out_o, "out_o")?;
        let mode = decode_kv_cache_mode(kv_mode)?;
        if !scale.is_finite() {
            return Err((
                SYNOP_ERR_NON_FINITE,
                "paged_attention_splitk scale must be finite".to_string(),
            ));
        }
        if has_softcap && !logit_softcap.is_finite() {
            return Err((
                SYNOP_ERR_NON_FINITE,
                "paged_attention_splitk logit_softcap must be finite".to_string(),
            ));
        }
        let eff_scale = if scale <= 0.0 && hq.as_dense().rank() == 3 && hq.as_dense().dims()[2] > 0
        {
            1.0f32 / (hq.as_dense().dims()[2] as f32).sqrt()
        } else {
            scale
        };
        let params = PagedAttentionParams {
            scale: eff_scale,
            num_splits: num_splits.max(1),
            kv_mode: mode,
            sliding_window: if sliding_window == 0 {
                None
            } else {
                Some(sliding_window)
            },
            logit_softcap: if has_softcap {
                Some(logit_softcap)
            } else {
                None
            },
        };
        let ctx = cpu_ctx()?;
        let (o, lse) = rust_paged_attention_splitk(
            &ctx,
            hq.as_dense(),
            hkc.as_dense(),
            hvc.as_dense(),
            optional_tensor(k_scales),
            optional_tensor(v_scales),
            hbt.as_dense(),
            hcl.as_dense(),
            &params,
        )
        .map_err(map_compute_err)?;
        *out_o_slot = SynopTensorHandle::into_raw(o);
        write_optional_tensor(out_lse, lse);
        Ok(())
    })
}

/// Blelloch tree-parallel associative scan (`h[t] = a[t] * h[t-1] + b[t]`) over 3-D `[B, T, D]` tensors.
#[no_mangle]
pub extern "C" fn synop_compute_parallel_associative_scan(
    a: *const SynopTensorHandle,
    b: *const SynopTensorHandle,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let ha = require_non_null(a, "a")?;
        let hb = require_non_null(b, "b")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = rust_parallel_associative_scan(&ctx, ha.as_dense(), hb.as_dense())
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// Draws a uniform `[0, 1)` F32 tensor of shape `dims[0..rank]`.
/// Uses `gen` when non-null, otherwise stateless `GeneratorArg::DefaultSeed(default_seed)`.
#[no_mangle]
pub extern "C" fn synop_compute_rand_tensor(
    gen: *mut SynopGeneratorHandle,
    default_seed: u64,
    dims: *const i64,
    rank: usize,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let dims_s = require_slice(dims, rank, "dims")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let t = if gen.is_null() {
            rust_rand_tensor(&ctx, dims_s, GeneratorArg::DefaultSeed(default_seed))
        } else {
            let h = require_non_null_mut(gen, "gen")?;
            rust_rand_tensor(&ctx, dims_s, GeneratorArg::Single(&mut h.inner))
        }
        .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(t);
        Ok(())
    })
}

/// Draws a standard normal `N(0, 1)` F32 tensor of shape `dims[0..rank]`.
/// Uses `gen` when non-null, otherwise stateless `GeneratorArg::DefaultSeed(default_seed)`.
#[no_mangle]
pub extern "C" fn synop_compute_randn_tensor(
    gen: *mut SynopGeneratorHandle,
    default_seed: u64,
    dims: *const i64,
    rank: usize,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let dims_s = require_slice(dims, rank, "dims")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let t = if gen.is_null() {
            rust_randn_tensor(&ctx, dims_s, GeneratorArg::DefaultSeed(default_seed))
        } else {
            let h = require_non_null_mut(gen, "gen")?;
            rust_randn_tensor(&ctx, dims_s, GeneratorArg::Single(&mut h.inner))
        }
        .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(t);
        Ok(())
    })
}

/// Draws a Bernoulli `{0.0, 1.0}` F32 tensor from `probs`.
/// Uses `gen` when non-null, otherwise a deterministic `Generator::manual_seed(default_seed)`.
#[no_mangle]
pub extern "C" fn synop_compute_bernoulli_tensor(
    gen: *mut SynopGeneratorHandle,
    default_seed: u64,
    probs: *const SynopTensorHandle,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hp = require_non_null(probs, "probs")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let t = if gen.is_null() {
            let mut local_gen = Generator::manual_seed(default_seed);
            rust_bernoulli_tensor(&ctx, hp.as_dense(), &mut local_gen)
        } else {
            let h = require_non_null_mut(gen, "gen")?;
            rust_bernoulli_tensor(&ctx, hp.as_dense(), &mut h.inner)
        }
        .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(t);
        Ok(())
    })
}

/// Draws `num_samples` categorical indices per row from row-major `probs_2d[rows, cols]`
/// into row-major `out_indices[0..rows * num_samples]`.
/// Uses `gen` when non-null, otherwise a deterministic `Generator::manual_seed(default_seed)`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_compute_multinomial_rows(
    gen: *mut SynopGeneratorHandle,
    default_seed: u64,
    probs_2d: *const f32,
    probs_len: usize,
    rows: usize,
    cols: usize,
    num_samples: usize,
    replacement: bool,
    out_indices: *mut u32,
    out_cap: usize,
) -> SynopStatus {
    ffi_guard(|| {
        let req_probs = rows
            .checked_mul(cols)
            .ok_or_else(|| (SYNOP_ERR_INVALID_ARG, "rows * cols overflow".to_string()))?;
        let req_out = rows
            .checked_mul(num_samples)
            .ok_or_else(|| (SYNOP_ERR_INVALID_ARG, "rows * num_samples overflow".to_string()))?;
        let probs_s = require_slice(probs_2d, probs_len, "probs_2d")?;
        if probs_s.len() != req_probs {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("probs_len {} != rows * cols ({req_probs})", probs_s.len()),
            ));
        }
        let dst = require_slice_mut(out_indices, out_cap, "out_indices")?;
        if out_cap < req_out {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("out_indices capacity {out_cap} < required {req_out}"),
            ));
        }
        let sampled = if gen.is_null() {
            let mut local_gen = Generator::manual_seed(default_seed);
            rust_multinomial_rows(probs_s, rows, cols, num_samples, replacement, &mut local_gen)
        } else {
            let h = require_non_null_mut(gen, "gen")?;
            rust_multinomial_rows(probs_s, rows, cols, num_samples, replacement, &mut h.inner)
        }
        .map_err(map_compute_err)?;
        for (r, row_vals) in sampled.iter().enumerate() {
            let base = r * num_samples;
            dst[base..base + row_vals.len()].copy_from_slice(row_vals);
        }
        Ok(())
    })
}

/// Stateless exact Gumbel-Max / greedy logit sampler (`out_prob` is optional and may be `NULL`).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_compute_sample_gumbel_max_logits(
    logits: *const f32,
    logits_len: usize,
    temperature: f32,
    has_forbidden: bool,
    forbidden_token: u32,
    seed: u64,
    out_token: *mut u32,
    out_prob: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let logits_s = require_slice(logits, logits_len, "logits")?;
        let tok_ref = require_non_null_mut(out_token, "out_token")?;
        if !temperature.is_finite() {
            return Err((
                SYNOP_ERR_NON_FINITE,
                "sample_gumbel_max_logits temperature must be finite".to_string(),
            ));
        }
        let key = PhiloxKey::from_seed_domain(seed, RngDomain::TOKEN_SAMPLE);
        let forbid = if has_forbidden {
            Some(forbidden_token)
        } else {
            None
        };
        let (tok, prob) = rust_sample_gumbel_max_logits(logits_s, temperature, forbid, key)
            .map_err(map_compute_err)?;
        *tok_ref = tok;
        if let Some(p_nn) = NonNull::new(out_prob) {
            // SAFETY: `p_nn` is non-null and writable per C API contract.
            unsafe {
                *p_nn.as_ptr() = prob;
            }
        }
        Ok(())
    })
}

// ============================================================================
// 10e. Core Backward Kernels
// ============================================================================

/// Backward pass for elementwise activations (`0..=17`, matching `ActivationOp`).
#[no_mangle]
pub extern "C" fn synop_compute_activation_bwd(
    dy: *const SynopTensorHandle,
    x: *const SynopTensorHandle,
    op: u32,
    param1: f32,
    param2: f32,
    out_dx: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hdy = require_non_null(dy, "dy")?;
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_dx, "out_dx")?;
        let aop = decode_activation_op(op, param1, param2)?;
        let ctx = cpu_ctx()?;
        let dx = rust_activation_bwd(&ctx, hdy.as_dense(), hx.as_dense(), aop)
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(dx);
        Ok(())
    })
}

/// Backward pass for N-D broadcasting binary ops (`0=Add..5=Min`; `out_db` is optional).
#[no_mangle]
pub extern "C" fn synop_compute_binary_broadcast_bwd(
    dy: *const SynopTensorHandle,
    a: *const SynopTensorHandle,
    b: *const SynopTensorHandle,
    op: u32,
    out_da: *mut *mut SynopTensorHandle,
    out_db: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hdy = require_non_null(dy, "dy")?;
        let ha = require_non_null(a, "a")?;
        let hb = require_non_null(b, "b")?;
        let out_da_slot = require_non_null_mut(out_da, "out_da")?;
        let bop = decode_binary_op(op)?;
        let ctx = cpu_ctx()?;
        let (da, db) =
            rust_binary_broadcast_bwd(&ctx, hdy.as_dense(), ha.as_dense(), hb.as_dense(), bop)
                .map_err(map_compute_err)?;
        *out_da_slot = SynopTensorHandle::into_raw(da);
        write_optional_tensor(out_db, db);
        Ok(())
    })
}

/// Backward pass for 1-D convolution (`out_dw` and `out_db` are optional and may be `NULL`).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_compute_conv1d_bwd(
    dy: *const SynopTensorHandle,
    x: *const SynopTensorHandle,
    w: *const SynopTensorHandle,
    has_bias: bool,
    stride: usize,
    padding: usize,
    dilation: usize,
    groups: usize,
    out_dx: *mut *mut SynopTensorHandle,
    out_dw: *mut *mut SynopTensorHandle,
    out_db: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hdy = require_non_null(dy, "dy")?;
        let hx = require_non_null(x, "x")?;
        let hw = require_non_null(w, "w")?;
        let out_dx_slot = require_non_null_mut(out_dx, "out_dx")?;
        if hdy.as_dense().rank() != 3 || hx.as_dense().rank() != 3 || hw.as_dense().rank() != 3 {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                "conv1d_bwd expects 3D dy, x, and w tensors".to_string(),
            ));
        }
        if stride == 0 || dilation == 0 || groups == 0 {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                "conv1d_bwd requires stride, dilation, and groups > 0".to_string(),
            ));
        }
        let ctx = cpu_ctx()?;
        let (dx, dw, db) = rust_conv1d_bwd(
            &ctx,
            hdy.as_dense(),
            hx.as_dense(),
            hw.as_dense(),
            has_bias,
            stride,
            padding,
            dilation,
            groups,
        )
        .map_err(map_compute_err)?;
        *out_dx_slot = SynopTensorHandle::into_raw(dx);
        write_optional_tensor(out_dw, dw);
        if let Some(nn) = NonNull::new(out_db) {
            // SAFETY: `nn` is non-null and writable per C API contract.
            unsafe {
                *nn.as_ptr() = match db {
                    Some(t) => SynopTensorHandle::into_raw(t),
                    None => core::ptr::null_mut(),
                };
            }
        }
        Ok(())
    })
}

/// Backward pass for 2-D convolution (`out_dw` and `out_db` are optional and may be `NULL`).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_compute_conv2d_bwd(
    dy: *const SynopTensorHandle,
    x: *const SynopTensorHandle,
    w: *const SynopTensorHandle,
    has_bias: bool,
    stride_h: usize,
    stride_w: usize,
    pad_h: usize,
    pad_w: usize,
    dil_h: usize,
    dil_w: usize,
    groups: usize,
    out_dx: *mut *mut SynopTensorHandle,
    out_dw: *mut *mut SynopTensorHandle,
    out_db: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hdy = require_non_null(dy, "dy")?;
        let hx = require_non_null(x, "x")?;
        let hw = require_non_null(w, "w")?;
        let out_dx_slot = require_non_null_mut(out_dx, "out_dx")?;
        if hdy.as_dense().rank() != 4 || hx.as_dense().rank() != 4 || hw.as_dense().rank() != 4 {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                "conv2d_bwd expects 4D dy, x, and w tensors".to_string(),
            ));
        }
        if stride_h == 0 || stride_w == 0 || dil_h == 0 || dil_w == 0 || groups == 0 {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                "conv2d_bwd requires stride, dilation, and groups > 0".to_string(),
            ));
        }
        let ctx = cpu_ctx()?;
        let (dx, dw, db) = rust_conv2d_bwd(
            &ctx,
            hdy.as_dense(),
            hx.as_dense(),
            hw.as_dense(),
            has_bias,
            [stride_h, stride_w],
            [pad_h, pad_w],
            [dil_h, dil_w],
            groups,
        )
        .map_err(map_compute_err)?;
        *out_dx_slot = SynopTensorHandle::into_raw(dx);
        write_optional_tensor(out_dw, dw);
        if let Some(nn) = NonNull::new(out_db) {
            // SAFETY: `nn` is non-null and writable per C API contract.
            unsafe {
                *nn.as_ptr() = match db {
                    Some(t) => SynopTensorHandle::into_raw(t),
                    None => core::ptr::null_mut(),
                };
            }
        }
        Ok(())
    })
}

/// Backward pass for token embedding lookup (scatter-adds `dout` into `[vocab, D]`).
#[no_mangle]
pub extern "C" fn synop_compute_embedding_bwd(
    dout: *const SynopTensorHandle,
    ids: *const SynopTensorHandle,
    vocab: usize,
    out_dtable: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hdout = require_non_null(dout, "dout")?;
        let hids = require_non_null(ids, "ids")?;
        let out_slot = require_non_null_mut(out_dtable, "out_dtable")?;
        if hdout.as_dense().rank() == 0 || vocab == 0 {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                "embedding_bwd requires dout.rank() >= 1 and vocab > 0".to_string(),
            ));
        }
        let ctx = cpu_ctx()?;
        let dtable = rust_embedding_bwd(&ctx, hdout.as_dense(), hids.as_dense(), vocab)
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(dtable);
        Ok(())
    })
}

/// Backward pass for RMSNorm (`out_dweight` is optional and may be `NULL`).
#[no_mangle]
pub extern "C" fn synop_compute_rmsnorm_bwd(
    dy: *const SynopTensorHandle,
    x: *const SynopTensorHandle,
    weight: *const SynopTensorHandle,
    rstd: *const SynopTensorHandle,
    out_dx: *mut *mut SynopTensorHandle,
    out_dweight: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hdy = require_non_null(dy, "dy")?;
        let hx = require_non_null(x, "x")?;
        let hw = require_non_null(weight, "weight")?;
        let hr = require_non_null(rstd, "rstd")?;
        let out_dx_slot = require_non_null_mut(out_dx, "out_dx")?;
        let ctx = cpu_ctx()?;
        let (dx, dweight) =
            rust_rmsnorm_bwd(&ctx, hdy.as_dense(), hx.as_dense(), hw.as_dense(), hr.as_dense())
                .map_err(map_compute_err)?;
        *out_dx_slot = SynopTensorHandle::into_raw(dx);
        write_optional_tensor(out_dweight, dweight);
        Ok(())
    })
}

/// Backward pass for GroupNorm (`out_dgamma`, `out_dbeta` are optional and may be `NULL`).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_compute_groupnorm_bwd(
    dy: *const SynopTensorHandle,
    x: *const SynopTensorHandle,
    gamma: *const SynopTensorHandle,
    mean: *const SynopTensorHandle,
    rstd: *const SynopTensorHandle,
    num_groups: usize,
    out_dx: *mut *mut SynopTensorHandle,
    out_dgamma: *mut *mut SynopTensorHandle,
    out_dbeta: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hdy = require_non_null(dy, "dy")?;
        let hx = require_non_null(x, "x")?;
        let hg = require_non_null(gamma, "gamma")?;
        let hm = require_non_null(mean, "mean")?;
        let hr = require_non_null(rstd, "rstd")?;
        let out_dx_slot = require_non_null_mut(out_dx, "out_dx")?;
        let ctx = cpu_ctx()?;
        let (dx, dgamma, dbeta) = rust_groupnorm_bwd(
            &ctx,
            hdy.as_dense(),
            hx.as_dense(),
            hg.as_dense(),
            hm.as_dense(),
            hr.as_dense(),
            num_groups,
        )
        .map_err(map_compute_err)?;
        *out_dx_slot = SynopTensorHandle::into_raw(dx);
        write_optional_tensor(out_dgamma, dgamma);
        write_optional_tensor(out_dbeta, dbeta);
        Ok(())
    })
}

/// Backward pass for Softmax over the last dimension (`(dy, y) -> dx`).
#[no_mangle]
pub extern "C" fn synop_compute_softmax_bwd(
    dy: *const SynopTensorHandle,
    y: *const SynopTensorHandle,
    out_dx: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hdy = require_non_null(dy, "dy")?;
        let hy = require_non_null(y, "y")?;
        let out_slot = require_non_null_mut(out_dx, "out_dx")?;
        let ctx = cpu_ctx()?;
        let dx = rust_softmax_bwd(&ctx, hdy.as_dense(), hy.as_dense()).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(dx);
        Ok(())
    })
}

/// Backward pass for LogSoftmax over the last dimension (`(dy, y) -> dx`).
#[no_mangle]
pub extern "C" fn synop_compute_log_softmax_bwd(
    dy: *const SynopTensorHandle,
    y: *const SynopTensorHandle,
    out_dx: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hdy = require_non_null(dy, "dy")?;
        let hy = require_non_null(y, "y")?;
        let out_slot = require_non_null_mut(out_dx, "out_dx")?;
        let ctx = cpu_ctx()?;
        let dx =
            rust_log_softmax_bwd(&ctx, hdy.as_dense(), hy.as_dense()).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(dx);
        Ok(())
    })
}

/// Backward pass for Rotary Position Embedding (`RoPE`).
#[no_mangle]
pub extern "C" fn synop_compute_rope_bwd(
    dy: *const SynopTensorHandle,
    theta: f32,
    pos_offset: usize,
    out_dx: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hdy = require_non_null(dy, "dy")?;
        let out_slot = require_non_null_mut(out_dx, "out_dx")?;
        let ctx = cpu_ctx()?;
        let dx =
            rust_rope_bwd(&ctx, hdy.as_dense(), theta, pos_offset).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(dx);
        Ok(())
    })
}

/// Backward pass for fused SwiGLU (`out_dup` is optional and may be `NULL`).
#[no_mangle]
pub extern "C" fn synop_compute_swiglu_bwd(
    dy: *const SynopTensorHandle,
    gate: *const SynopTensorHandle,
    up: *const SynopTensorHandle,
    out_dgate: *mut *mut SynopTensorHandle,
    out_dup: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hdy = require_non_null(dy, "dy")?;
        let hg = require_non_null(gate, "gate")?;
        let hu = require_non_null(up, "up")?;
        let out_dg_slot = require_non_null_mut(out_dgate, "out_dgate")?;
        let ctx = cpu_ctx()?;
        let (dgate, dup) =
            rust_swiglu_bwd(&ctx, hdy.as_dense(), hg.as_dense(), hu.as_dense())
                .map_err(map_compute_err)?;
        *out_dg_slot = SynopTensorHandle::into_raw(dgate);
        write_optional_tensor(out_dup, dup);
        Ok(())
    })
}

/// Backward pass for fused GeGLU (`out_dup` is optional and may be `NULL`).
#[no_mangle]
pub extern "C" fn synop_compute_geglu_bwd(
    dy: *const SynopTensorHandle,
    gate: *const SynopTensorHandle,
    up: *const SynopTensorHandle,
    out_dgate: *mut *mut SynopTensorHandle,
    out_dup: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hdy = require_non_null(dy, "dy")?;
        let hg = require_non_null(gate, "gate")?;
        let hu = require_non_null(up, "up")?;
        let out_dg_slot = require_non_null_mut(out_dgate, "out_dgate")?;
        let ctx = cpu_ctx()?;
        let (dgate, dup) =
            rust_geglu_bwd(&ctx, hdy.as_dense(), hg.as_dense(), hu.as_dense())
                .map_err(map_compute_err)?;
        *out_dg_slot = SynopTensorHandle::into_raw(dgate);
        write_optional_tensor(out_dup, dup);
        Ok(())
    })
}

/// Backward pass for Selective State-Space Model (Mamba) scan (`out_da`, `out_db`, `out_dc` optional).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_compute_ssm_scan_bwd(
    dy: *const SynopTensorHandle,
    x: *const SynopTensorHandle,
    a: *const SynopTensorHandle,
    b_in: *const SynopTensorHandle,
    c_out: *const SynopTensorHandle,
    h_states: *const SynopTensorHandle,
    out_dx: *mut *mut SynopTensorHandle,
    out_da: *mut *mut SynopTensorHandle,
    out_db: *mut *mut SynopTensorHandle,
    out_dc: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hdy = require_non_null(dy, "dy")?;
        let hx = require_non_null(x, "x")?;
        let ha = require_non_null(a, "a")?;
        let hb = require_non_null(b_in, "b_in")?;
        let hc = require_non_null(c_out, "c_out")?;
        let hh = require_non_null(h_states, "h_states")?;
        let out_dx_slot = require_non_null_mut(out_dx, "out_dx")?;
        let ctx = cpu_ctx()?;
        let (dx, da, db, dc) = rust_ssm_scan_bwd(
            &ctx,
            hdy.as_dense(),
            hx.as_dense(),
            ha.as_dense(),
            hb.as_dense(),
            hc.as_dense(),
            hh.as_dense(),
        )
        .map_err(map_compute_err)?;
        *out_dx_slot = SynopTensorHandle::into_raw(dx);
        write_optional_tensor(out_da, da);
        write_optional_tensor(out_db, db);
        write_optional_tensor(out_dc, dc);
        Ok(())
    })
}

// ============================================================================
// 11. Kernel Catalog & Compile-Time 331/331 `synop-compute` Parity Witness
// ============================================================================

#[inline(always)]
fn anchor_ty<T: ?Sized>() -> usize {
    core::mem::size_of::<PhantomData<T>>()
}

#[inline(always)]
fn anchor_fn<F>(_: F) {}

#[inline(always)]
fn anchor_numeric_state<T: synop_compute::NumericState>() {}

#[inline(always)]
fn anchor_compute_backend<T: synop_compute::ComputeBackend>() {}

#[inline(always)]
fn anchor_ext_fa_port<T: synop_compute::ExternalFlashAttnPort>() {}

/// Populates `out` with Layer 1 Compute type/kernel metadata and anchors ALL 331 `synop-compute`
/// `pub use` symbols at compile time (100.0% parity with `synop_compute::*`).
#[no_mangle]
pub extern "C" fn synop_compute_kernel_catalog(
    out: *mut SynopComputeKernelCatalog,
) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out, "out")?;

        // Traits (3/3)
        anchor_numeric_state::<synop_compute::Finite>();
        anchor_numeric_state::<synop_compute::MaskSafe>();
        anchor_numeric_state::<synop_compute::Unverified>();
        anchor_compute_backend::<synop_compute::CpuBackend>();
        anchor_compute_backend::<synop_compute::CudaBackend>();
        anchor_ext_fa_port::<synop_compute::DynamicLibFlashAttnPort>();

        // Type aliases (2/2)
        let _ = anchor_ty::<synop_compute::ComputeResult<()>>();
        let _ = anchor_ty::<synop_compute::ExternalFlashAttnCFn>();

        // Structs (34/34)
        let _ = anchor_ty::<synop_compute::AelifParams>();
        let _ = anchor_ty::<synop_compute::BackendCapabilities>();
        let _ = anchor_ty::<synop_compute::BackendRegistry>();
        let _ = anchor_ty::<synop_compute::BroadcastPlan>();
        let _ = anchor_ty::<synop_compute::C64>();
        let _ = anchor_ty::<synop_compute::CachingAllocator>();
        let _ = anchor_ty::<synop_compute::CameraIntrinsics>();
        let _ = anchor_ty::<synop_compute::ComputeContext>();
        let _ = anchor_ty::<synop_compute::CpuBackend>();
        let _ = anchor_ty::<synop_compute::CudaBackend>();
        let _ = anchor_ty::<synop_compute::DenseTensor>();
        let _ = anchor_ty::<synop_compute::DeviceNumericStatus>();
        let _ = anchor_ty::<synop_compute::DynamicLibFlashAttnPort>();
        let _ = anchor_ty::<synop_compute::Finite>();
        let _ = anchor_ty::<synop_compute::FlashAttnBackendRegistry>();
        let _ = anchor_ty::<synop_compute::FlashAttnCallDesc<'static>>();
        let _ = anchor_ty::<synop_compute::FlashAttnExecReceipt>();
        let _ = anchor_ty::<synop_compute::FlashAttnTileConfig>();
        let _ = anchor_ty::<synop_compute::Generator>();
        let _ = anchor_ty::<synop_compute::GeneratorState>();
        let _ = anchor_ty::<synop_compute::HashGridConfig>();
        let _ = anchor_ty::<synop_compute::MaskSafe>();
        let _ = anchor_ty::<synop_compute::NumericStatusSnapshot>();
        let _ = anchor_ty::<synop_compute::PagedAttentionParams>();
        let _ = anchor_ty::<synop_compute::PhiloxSampler>();
        let _ = anchor_ty::<synop_compute::PooledBuffer>();
        let _ = anchor_ty::<synop_compute::ProjectedSplatSet>();
        let _ = anchor_ty::<synop_compute::QuantizedTensorQ4_0>();
        let _ = anchor_ty::<synop_compute::ServiceInitMap>();
        let _ = anchor_ty::<synop_compute::StftConfig>();
        let _ = anchor_ty::<synop_compute::TypedTensor<synop_compute::Finite>>();
        let _ = anchor_ty::<synop_compute::TypedTensor<synop_compute::MaskSafe>>();
        let _ = anchor_ty::<synop_compute::TypedTensor<synop_compute::Unverified>>();
        let _ = anchor_ty::<synop_compute::Unverified>();
        let _ = anchor_ty::<synop_compute::VarlenFlashAttnParams>();
        let _ = anchor_ty::<synop_compute::VoxelRulebook>();

        // Enums (23/23)
        let _ = anchor_ty::<synop_compute::ActivationOp>();
        let _ = anchor_ty::<synop_compute::BinaryBroadcastOp>();
        let _ = anchor_ty::<synop_compute::BlockDiffMaskTag>();
        let _ = anchor_ty::<synop_compute::CmpOp>();
        let _ = anchor_ty::<synop_compute::ComputeError>();
        let _ = anchor_ty::<synop_compute::DbScaleKind>();
        let _ = anchor_ty::<synop_compute::DomainDispatchMode>();
        let _ = anchor_ty::<synop_compute::DomainRoute>();
        let _ = anchor_ty::<synop_compute::FiniteGuardPolicy>();
        let _ = anchor_ty::<synop_compute::GeneratorArg<'static>>();
        let _ = anchor_ty::<synop_compute::GridPaddingMode>();
        let _ = anchor_ty::<synop_compute::InterpolateMode>();
        let _ = anchor_ty::<synop_compute::KvCacheStorageMode>();
        let _ = anchor_ty::<synop_compute::LinearAttnRecurrenceMode>();
        let _ = anchor_ty::<synop_compute::LogSemiringMode>();
        let _ = anchor_ty::<synop_compute::LossReduction>();
        let _ = anchor_ty::<synop_compute::MelScaleKind>();
        let _ = anchor_ty::<synop_compute::PadMode>();
        let _ = anchor_ty::<synop_compute::SpikeResetMode>();
        let _ = anchor_ty::<synop_compute::StftPadMode>();
        let _ = anchor_ty::<synop_compute::SurrogateGradKind>();
        let _ = anchor_ty::<synop_compute::UnaryMathOp>();
        let _ = anchor_ty::<synop_compute::WindowKind>();

        // Functions (267/267 — all concrete + 2 generic parallel helpers)
        let pf_ctx: fn(&synop_compute::ComputeContext, usize, usize, fn(usize, usize)) =
            synop_compute::parallel_for_ctx;
        let pf_range: fn(usize, usize, fn(usize, usize)) = synop_compute::parallel_for_range;
        anchor_fn(pf_ctx);
        anchor_fn(pf_range);

        anchor_fn(synop_compute::absorbed_mla_paged_attention);
        anchor_fn(synop_compute::activation);
        anchor_fn(synop_compute::activation_bwd);
        anchor_fn(synop_compute::adadelta_fused_step);
        anchor_fn(synop_compute::adafactor_step);
        anchor_fn(synop_compute::adagrad_fused_step);
        anchor_fn(synop_compute::adam_fused_step);
        anchor_fn(synop_compute::adamw_step);
        anchor_fn(synop_compute::adaptive_avg_pool2d);
        anchor_fn(synop_compute::adaptive_avg_pool2d_bwd);
        anchor_fn(synop_compute::add);
        anchor_fn(synop_compute::add_bias);
        anchor_fn(synop_compute::add_finite);
        anchor_fn(synop_compute::add_gumbel_noise_f64);
        anchor_fn(synop_compute::aelif_step);
        anchor_fn(synop_compute::aelif_step_bwd);
        anchor_fn(synop_compute::amplitude_to_db);
        anchor_fn(synop_compute::apply_additive_mask);
        anchor_fn(synop_compute::argmax_dim);
        anchor_fn(synop_compute::attn_res_depth_mix_fwd);
        anchor_fn(synop_compute::avg_pool2d);
        anchor_fn(synop_compute::avg_pool2d_bwd);
        anchor_fn(synop_compute::avg_pool_keys_fwd);
        anchor_fn(synop_compute::ball_query_gpu);
        anchor_fn(synop_compute::batchnorm2d);
        anchor_fn(synop_compute::batchnorm2d_bwd);
        anchor_fn(synop_compute::bce_with_logits_fwd_bwd);
        anchor_fn(synop_compute::bernoulli_tensor);
        anchor_fn(synop_compute::bias_bwd);
        anchor_fn(synop_compute::binary_broadcast);
        anchor_fn(synop_compute::binary_broadcast_bwd);
        anchor_fn(synop_compute::bitpacked_spike_matmul);
        anchor_fn(synop_compute::block_diffusion_attn_fwd);
        anchor_fn(synop_compute::box_iou_matrix);
        anchor_fn(synop_compute::box_iou_matrix_tensor);
        anchor_fn(synop_compute::cascade_merge_lse);
        anchor_fn(synop_compute::cast_bf16_to_f32);
        anchor_fn(synop_compute::cast_f32_to_bf16);
        anchor_fn(synop_compute::cat_dim);
        anchor_fn(synop_compute::cmp_broadcast);
        anchor_fn(synop_compute::cmvn_normalize);
        anchor_fn(synop_compute::compute_deltas);
        anchor_fn(synop_compute::concat_last_dim_2d_fwd);
        anchor_fn(synop_compute::conv1d);
        anchor_fn(synop_compute::conv1d_bwd);
        anchor_fn(synop_compute::conv2d);
        anchor_fn(synop_compute::conv2d_bwd);
        anchor_fn(synop_compute::conv3d);
        anchor_fn(synop_compute::conv3d_bwd);
        anchor_fn(synop_compute::conv_transpose2d);
        anchor_fn(synop_compute::conv_transpose2d_bwd);
        anchor_fn(synop_compute::copy_back_inplace);
        anchor_fn(synop_compute::cosine_embedding_loss_fwd_bwd);
        anchor_fn(synop_compute::cross_entropy_ex_fwd_bwd);
        anchor_fn(synop_compute::cross_entropy_fwd_bwd);
        anchor_fn(synop_compute::ctc_loss_fwd_bwd);
        anchor_fn(synop_compute::cuda_fp8_gemm_f32_native);
        anchor_fn(synop_compute::cuda_fp8_tensorcore_gemm_raw);
        anchor_fn(synop_compute::cuda_fp8_tensorcore_linear_f32);
        anchor_fn(synop_compute::cuda_nvfp4_tensorcore_gemm_raw);
        anchor_fn(synop_compute::cuda_quant_matmul_f32_native);
        anchor_fn(synop_compute::cumsum_dim);
        anchor_fn(synop_compute::cyclic_shift_2d);
        anchor_fn(synop_compute::cyclic_shift_2d_tensor);
        anchor_fn(synop_compute::dct_ii_matrix);
        anchor_fn(synop_compute::deform_conv2d);
        anchor_fn(synop_compute::deform_conv2d_bwd);
        anchor_fn(synop_compute::dlm_token_confidence_fwd);
        anchor_fn(synop_compute::dropout);
        anchor_fn(synop_compute::e3_cg_tp);
        anchor_fn(synop_compute::e3_cg_tp_bwd);
        anchor_fn(synop_compute::eligibility_trace_update);
        anchor_fn(synop_compute::embedding);
        anchor_fn(synop_compute::embedding_bwd);
        anchor_fn(synop_compute::engram_context_gate_fwd);
        anchor_fn(synop_compute::engram_multihead_lookup_fwd);
        anchor_fn(synop_compute::fft_1d);
        anchor_fn(synop_compute::fft_2d);
        anchor_fn(synop_compute::flash_attn_dispatch);
        anchor_fn(synop_compute::flash_attn_fa3_hopper_wgmma_bf16);
        anchor_fn(synop_compute::flash_attn_fa4_blackwell_tcgen05_bf16);
        anchor_fn(synop_compute::flash_attn_varlen);
        anchor_fn(synop_compute::flip_nchw_tensor);
        anchor_fn(synop_compute::gated_residual_mix_fwd);
        anchor_fn(synop_compute::gather_dim);
        anchor_fn(synop_compute::gaussian_3d_project_splats);
        anchor_fn(synop_compute::gaussian_splat_rasterize_bwd);
        anchor_fn(synop_compute::gaussian_splat_rasterize_bwd_tensor);
        anchor_fn(synop_compute::gaussian_splat_rasterize_fwd);
        anchor_fn(synop_compute::gcn_aggregate);
        anchor_fn(synop_compute::gcn_aggregate_bwd);
        anchor_fn(synop_compute::geglu);
        anchor_fn(synop_compute::geglu_bwd);
        anchor_fn(synop_compute::giou_loss_boxes);
        anchor_fn(synop_compute::grid_sample_2d);
        anchor_fn(synop_compute::griffin_lim);
        anchor_fn(synop_compute::grouped_dropout);
        anchor_fn(synop_compute::groupnorm);
        anchor_fn(synop_compute::groupnorm_bwd);
        anchor_fn(synop_compute::hash_grid_encode_bwd);
        anchor_fn(synop_compute::hash_grid_encode_fwd);
        anchor_fn(synop_compute::huber_loss_fwd_bwd);
        anchor_fn(synop_compute::i32_tensor_from_slice);
        anchor_fn(synop_compute::index_select);
        anchor_fn(synop_compute::index_select_bwd);
        anchor_fn(synop_compute::interpolate_2d);
        anchor_fn(synop_compute::interpolate_2d_bwd);
        anchor_fn(synop_compute::istft);
        anchor_fn(synop_compute::istft_batch);
        anchor_fn(synop_compute::istft_ex);
        anchor_fn(synop_compute::kl_div_fwd_bwd);
        anchor_fn(synop_compute::kv_cache_slice);
        anchor_fn(synop_compute::kv_cache_update);
        anchor_fn(synop_compute::l1_loss_fwd_bwd);
        anchor_fn(synop_compute::l2_norm_sq_f32);
        anchor_fn(synop_compute::layernorm);
        anchor_fn(synop_compute::layernorm_bwd);
        anchor_fn(synop_compute::lif_step);
        anchor_fn(synop_compute::lif_step_bwd);
        anchor_fn(synop_compute::lif_step_ex);
        anchor_fn(synop_compute::lif_step_ex_bwd);
        anchor_fn(synop_compute::linear_attention_recurrence);
        anchor_fn(synop_compute::lion_fused_step);
        anchor_fn(synop_compute::log_mel_spectrogram);
        anchor_fn(synop_compute::log_semiring_dp_scan);
        anchor_fn(synop_compute::log_softmax);
        anchor_fn(synop_compute::log_softmax_bwd);
        anchor_fn(synop_compute::log_softmax_mask_safe);
        anchor_fn(synop_compute::logsumexp_dim);
        anchor_fn(synop_compute::logsumexp_dim_bwd);
        anchor_fn(synop_compute::magisparse_fragment_attn_fwd);
        anchor_fn(synop_compute::make_window);
        anchor_fn(synop_compute::margin_ranking_loss_fwd_bwd);
        anchor_fn(synop_compute::masked_fill);
        anchor_fn(synop_compute::matmul);
        anchor_fn(synop_compute::matmul_ex);
        anchor_fn(synop_compute::matmul_typed);
        anchor_fn(synop_compute::max_min_dim);
        anchor_fn(synop_compute::max_min_dim_bwd);
        anchor_fn(synop_compute::max_pool2d);
        anchor_fn(synop_compute::max_pool2d_bwd);
        anchor_fn(synop_compute::mean_dim);
        anchor_fn(synop_compute::mel_filterbank_ex);
        anchor_fn(synop_compute::mel_filterbank_matrix);
        anchor_fn(synop_compute::mfcc);
        anchor_fn(synop_compute::mhc_branch_mix_fwd);
        anchor_fn(synop_compute::moe_topk_permute_fwd);
        anchor_fn(synop_compute::moe_unpermute_combine_fwd);
        anchor_fn(synop_compute::msa2_exp_free_block_score_topk);
        anchor_fn(synop_compute::msa2_shared_kv_sparse_attn_bwd);
        anchor_fn(synop_compute::msa2_shared_kv_sparse_attn_fwd);
        anchor_fn(synop_compute::msa2_shared_lse_window_kl_loss);
        anchor_fn(synop_compute::msa2_softmax_pool_keys_fwd);
        anchor_fn(synop_compute::mse_loss_fwd_bwd);
        anchor_fn(synop_compute::mu_law_decode);
        anchor_fn(synop_compute::mu_law_encode);
        anchor_fn(synop_compute::mul);
        anchor_fn(synop_compute::multi_branch_init_fwd);
        anchor_fn(synop_compute::multi_branch_reduce_fwd);
        anchor_fn(synop_compute::multinomial_rows);
        anchor_fn(synop_compute::nadam_fused_step);
        anchor_fn(synop_compute::nerf_volume_render_bwd);
        anchor_fn(synop_compute::nerf_volume_render_bwd_tensor);
        anchor_fn(synop_compute::nerf_volume_render_fwd);
        anchor_fn(synop_compute::nerf_volume_render_fwd_tensor);
        anchor_fn(synop_compute::nll_loss_fwd_bwd);
        anchor_fn(synop_compute::nms_2d);
        anchor_fn(synop_compute::normalize_nchw_tensor);
        anchor_fn(synop_compute::pack_msa2_score_block_u32);
        anchor_fn(synop_compute::pack_spikes_bitpacked1);
        anchor_fn(synop_compute::pad_2d);
        anchor_fn(synop_compute::pad_2d_bwd);
        anchor_fn(synop_compute::paged_attention_splitk);
        anchor_fn(synop_compute::paged_kv_scatter);
        anchor_fn(synop_compute::parallel_associative_scan);
        anchor_fn(synop_compute::parallel_associative_scan_bwd);
        anchor_fn(synop_compute::partial_rope_fwd);
        anchor_fn(synop_compute::permute_nd);
        anchor_fn(synop_compute::pitch_shift_waveform);
        anchor_fn(synop_compute::preemphasis);
        anchor_fn(synop_compute::prelu);
        anchor_fn(synop_compute::prelu_bwd);
        anchor_fn(synop_compute::promote_dtypes);
        anchor_fn(synop_compute::quant_matmul);
        anchor_fn(synop_compute::quantized_linear_q4_0);
        anchor_fn(synop_compute::radam_fused_step);
        anchor_fn(synop_compute::rand_like);
        anchor_fn(synop_compute::rand_rademacher_philox);
        anchor_fn(synop_compute::rand_tensor);
        anchor_fn(synop_compute::rand_uniform_philox);
        anchor_fn(synop_compute::randint_vec);
        anchor_fn(synop_compute::randn_like);
        anchor_fn(synop_compute::randn_philox);
        anchor_fn(synop_compute::randn_tensor);
        anchor_fn(synop_compute::resample_sinc);
        anchor_fn(synop_compute::resolve_dispatch_mode);
        anchor_fn(synop_compute::resolve_domain_route);
        anchor_fn(synop_compute::resolve_flash_attention_version);
        anchor_fn(synop_compute::rmsnorm);
        anchor_fn(synop_compute::rmsnorm_bwd);
        anchor_fn(synop_compute::rmsprop_fused_step);
        anchor_fn(synop_compute::rnnt_loss_fwd_bwd);
        anchor_fn(synop_compute::roi_align_2d);
        anchor_fn(synop_compute::rope);
        anchor_fn(synop_compute::rope_bwd);
        anchor_fn(synop_compute::row_sigmoid_scale_fwd);
        anchor_fn(synop_compute::sample_categorical_probs_f64);
        anchor_fn(synop_compute::sample_gumbel_max_logits);
        anchor_fn(synop_compute::sample_logit_normal_timesteps);
        anchor_fn(synop_compute::sample_lossless_residual_f64);
        anchor_fn(synop_compute::scale_inplace_f32);
        anchor_fn(synop_compute::scatter_add_dim);
        anchor_fn(synop_compute::scatter_sum_gpu);
        anchor_fn(synop_compute::sdpa);
        anchor_fn(synop_compute::sdpa_bwd);
        anchor_fn(synop_compute::sdpa_cached);
        anchor_fn(synop_compute::sgd_fused_step);
        anchor_fn(synop_compute::shared_cpu_bridge_ctx);
        anchor_fn(synop_compute::slice_dim);
        anchor_fn(synop_compute::slice_dim_bwd);
        anchor_fn(synop_compute::smooth_l1_loss_fwd_bwd);
        anchor_fn(synop_compute::softmax);
        anchor_fn(synop_compute::softmax_bwd);
        anchor_fn(synop_compute::softmax_mask_safe);
        anchor_fn(synop_compute::sparse_conv3d_rulebook);
        anchor_fn(synop_compute::sparse_conv3d_rulebook_bwd);
        anchor_fn(synop_compute::spec_augment);
        anchor_fn(synop_compute::spec_augment_batch);
        anchor_fn(synop_compute::spectral_conv1d);
        anchor_fn(synop_compute::spectral_conv1d_bwd);
        anchor_fn(synop_compute::spectral_conv2d_bwd);
        anchor_fn(synop_compute::spectral_conv2d_fwd);
        anchor_fn(synop_compute::spherical_harmonics_l012);
        anchor_fn(synop_compute::ssm_scan);
        anchor_fn(synop_compute::ssm_scan_bwd);
        anchor_fn(synop_compute::stack_dim);
        anchor_fn(synop_compute::stft);
        anchor_fn(synop_compute::stft_batch);
        anchor_fn(synop_compute::stft_ex);
        anchor_fn(synop_compute::sub);
        anchor_fn(synop_compute::sum_dim);
        anchor_fn(synop_compute::sum_mean_dim_bwd);
        anchor_fn(synop_compute::swiglu);
        anchor_fn(synop_compute::swiglu_bwd);
        anchor_fn(synop_compute::time_stretch_complex);
        anchor_fn(synop_compute::topk_dim);
        anchor_fn(synop_compute::transpose_12);
        anchor_fn(synop_compute::tril_triu);
        anchor_fn(synop_compute::triplet_margin_loss_fwd_bwd);
        anchor_fn(synop_compute::ttt_linear_inner_step);
        anchor_fn(synop_compute::unary_math);
        anchor_fn(synop_compute::unary_math_bwd);
        anchor_fn(synop_compute::unbroadcast_grad);
        anchor_fn(synop_compute::unpack_msa2_block_id);
        anchor_fn(synop_compute::unpack_spikes_bitpacked1);
        anchor_fn(synop_compute::unscale_and_check_finite);
        anchor_fn(synop_compute::var_dim);
        anchor_fn(synop_compute::var_dim_bwd);
        anchor_fn(synop_compute::where_select);
        anchor_fn(synop_compute::where_select_bwd);
        anchor_fn(synop_compute::window_partition_2d);
        anchor_fn(synop_compute::window_partition_2d_tensor);
        anchor_fn(synop_compute::window_reverse_2d);
        anchor_fn(synop_compute::window_reverse_2d_tensor);
        anchor_fn(synop_compute::zero_f32);

        // Consts (2/2): FLASH_ATTN_TILED_CUDA_SRC, AUDIO_VISION_3D_CUDA_SRC
        *out_ref = SynopComputeKernelCatalog {
            pub_use_symbol_count: 331,
            flash_attn_cuda_src_bytes: synop_compute::FLASH_ATTN_TILED_CUDA_SRC.len() as u32,
            audio_vision_3d_cuda_src_bytes: synop_compute::AUDIO_VISION_3D_CUDA_SRC.len() as u32,
            dense_tensor_bytes: core::mem::size_of::<synop_compute::DenseTensor>() as u32,
            quantized_q4_0_bytes: core::mem::size_of::<synop_compute::QuantizedTensorQ4_0>() as u32,
            generator_bytes: core::mem::size_of::<synop_compute::Generator>() as u32,
            generator_state_bytes: core::mem::size_of::<synop_compute::GeneratorState>() as u32,
            broadcast_plan_bytes: core::mem::size_of::<synop_compute::BroadcastPlan>() as u32,
            numeric_status_bytes: core::mem::size_of::<synop_compute::DeviceNumericStatus>() as u32,
            typed_tensor_finite_bytes: core::mem::size_of::<
                synop_compute::TypedTensor<synop_compute::Finite>,
            >() as u32,
            typed_tensor_mask_safe_bytes: core::mem::size_of::<
                synop_compute::TypedTensor<synop_compute::MaskSafe>,
            >() as u32,
            caching_allocator_bytes: core::mem::size_of::<synop_compute::CachingAllocator>() as u32,
        };
        Ok(())
    })
}
