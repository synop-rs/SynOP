use core::ffi::{CStr, c_char};
use core::ptr::NonNull;
use synop_compute::{
    ActivationOp, BinaryBroadcastOp, CmpOp, DenseTensor, Generator, InterpolateMode,
    KvCacheStorageMode, LinearAttnRecurrenceMode, LossReduction, PadMode, UnaryMathOp,
};
use synop_hal::FlashAttentionVersion;
use crate::SynopTensorHandle;
use crate::firewall::{
    FfiResult, SYNOP_ERR_INVALID_ARG, SYNOP_ERR_NON_FINITE, SYNOP_ERR_NULL_POINTER,
    require_slice_mut,
};

// ============================================================================
// Internal Helpers
// ============================================================================

#[inline]
pub(super) fn copy_str_buf<const N: usize>(s: &str) -> [u8; N] {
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
pub(super) fn require_cstr<'a>(ptr: *const c_char, name: &str) -> FfiResult<&'a str> {
    let nn = NonNull::new(ptr as *mut c_char)
        .ok_or_else(|| (SYNOP_ERR_NULL_POINTER, format!("null C string pointer: {name}")))?;
    // SAFETY: `nn` is non-null and caller guarantees a valid NUL-terminated C string for this call.
    let cstr = unsafe { CStr::from_ptr(nn.as_ptr()) };
    cstr.to_str()
        .map_err(|e| (SYNOP_ERR_INVALID_ARG, format!("invalid UTF-8 in {name}: {e}")))
}

#[inline]
pub(super) fn optional_cstr<'a>(ptr: *const c_char, name: &str) -> FfiResult<Option<&'a str>> {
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
pub(super) fn optional_tensor<'a>(
    ptr: *const SynopTensorHandle,
) -> Option<&'a DenseTensor> {
    NonNull::new(ptr as *mut SynopTensorHandle).map(|nn| {
        // SAFETY: `nn` is non-null and points to a live `SynopTensorHandle` for this FFI call.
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
pub(super) fn parse_fa_version(name: &str) -> FfiResult<FlashAttentionVersion> {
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
pub(super) fn decode_binary_op(op: u32) -> FfiResult<BinaryBroadcastOp> {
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
pub(super) fn decode_cmp_op(op: u32) -> FfiResult<CmpOp> {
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
pub(super) fn decode_unary_op(op: u32, param1: f32, param2: f32) -> FfiResult<UnaryMathOp> {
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
pub(super) fn decode_activation_op(op: u32, param1: f32, param2: f32) -> FfiResult<ActivationOp> {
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
pub(super) fn decode_interpolate_mode(mode: u32) -> FfiResult<InterpolateMode> {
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
pub(super) fn decode_pad_mode(mode: u32) -> FfiResult<PadMode> {
    match mode {
        0 => Ok(PadMode::Zero),
        1 => Ok(PadMode::Reflection),
        2 => Ok(PadMode::Replication),
        _ => Err((SYNOP_ERR_INVALID_ARG, format!("unknown PadMode tag {mode}"))),
    }
}

#[inline]
pub(super) fn decode_loss_reduction(reduction: u32) -> FfiResult<LossReduction> {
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
pub(super) fn decode_linear_attn_mode(mode: u32) -> FfiResult<LinearAttnRecurrenceMode> {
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
pub(super) fn decode_kv_cache_mode(mode: u32) -> FfiResult<KvCacheStorageMode> {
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
pub(super) fn check_distinct_ptrs(ptrs: &[*const SynopTensorHandle]) -> FfiResult<()> {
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
    pub(super) inner: Generator,
}

impl SynopGeneratorHandle {
    pub(super) fn into_raw(inner: Generator) -> *mut Self {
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

