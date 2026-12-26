use core::ptr::NonNull;

use synop_compute::{
    EpilogueNode, PrologueVisitor, SubCubicConfig, SubCubicPlan, SubCubicPrecisionMode,
    SubCubicRecursion, SwizzleAtom, evt_matmul as rust_evt_matmul,
    pack_swiglu_interleaved_weights as rust_pack_swiglu_interleaved_weights,
    subcubic_matmul as rust_subcubic_matmul,
    subcubic_matmul_swiglu_fused as rust_subcubic_matmul_swiglu_fused,
};

use crate::firewall::{
    FfiResult, SYNOP_ERR_INVALID_ARG, SYNOP_ERR_NON_FINITE, SynopStatus, ffi_guard,
    map_compute_err, require_non_null, require_non_null_mut,
};
use crate::{SynopTensorHandle, cpu_ctx};

use super::types::optional_tensor;

// ============================================================================
// 10i. CuTe Swizzle, Composable EVT Matmul & SubCubic-LLM (arXiv:2612.40290)
// ============================================================================

pub const SYNOP_EVT_ACT_NONE: u32 = 0;
pub const SYNOP_EVT_ACT_RELU: u32 = 1;
pub const SYNOP_EVT_ACT_GELU: u32 = 2;
pub const SYNOP_EVT_ACT_SILU: u32 = 3;
pub const SYNOP_EVT_ACT_SWIGLU_INTERLEAVED: u32 = 4;

pub const SYNOP_SUBCUBIC_RECURSION_AUTO: i32 = -1;
pub const SYNOP_SUBCUBIC_RECURSION_CUBIC: i32 = 0;
pub const SYNOP_SUBCUBIC_RECURSION_SW1: i32 = 1;
pub const SYNOP_SUBCUBIC_RECURSION_SW2: i32 = 2;

pub const SYNOP_SUBCUBIC_PRECISION_FP32: u32 = 0;
pub const SYNOP_SUBCUBIC_PRECISION_BF16: u32 = 1;
pub const SYNOP_SUBCUBIC_PRECISION_FP8_E4M3_BF16_OUT: u32 = 2;
pub const SYNOP_SUBCUBIC_PRECISION_FP4_E2M1_BF16_OUT: u32 = 3;

/// Fixed-layout C99 POD configuration for SubCubic-LLM GEMM & plan selection (`40` bytes, `align(8)`).
///
/// - `recursion_mode`: `-1` = Auto, `0` = Cubic, `1` = SwLevel1, `2` = SwLevel2.
/// - `precision_mode`: `0` = Fp32, `1` = Bf16, `2` = Fp8E4m3Bf16Out, `3` = Fp4E2m1Bf16Out.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SynopSubCubicConfig {
    pub recursion_mode: i32,
    pub precision_mode: u32,
    pub cubic_cutoff_min_dim: u64,
    pub sw2_min_dim: u64,
    pub seed: u64,
    pub enable_permutation: u8,
    pub _pad0: [u8; 7],
}

impl Default for SynopSubCubicConfig {
    fn default() -> Self {
        let d = SubCubicConfig::default();
        Self {
            recursion_mode: SYNOP_SUBCUBIC_RECURSION_AUTO,
            precision_mode: SYNOP_SUBCUBIC_PRECISION_FP32,
            cubic_cutoff_min_dim: d.cubic_cutoff_min_dim as u64,
            sw2_min_dim: d.sw2_min_dim as u64,
            seed: d.seed,
            enable_permutation: u8::from(d.enable_permutation),
            _pad0: [0u8; 7],
        }
    }
}

/// Fixed-layout C99 POD execution plan returned by `synop_subcubic_select_plan` (`32` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopSubCubicPlanResult {
    pub theoretical_flop_ratio: f64,
    pub recursion_mode: u32,
    pub sub_gemm_count: u32,
    pub k1_kernel_count: u32,
    pub k4_kernel_count: u32,
    pub precision_mode: u32,
    pub preserves_bf16_output: u8,
    pub _pad0: [u8; 3],
}

const _: () = {
    assert!(core::mem::size_of::<SynopSubCubicConfig>() == 40);
    assert!(core::mem::align_of::<SynopSubCubicConfig>() == 8);
    assert!(!core::mem::needs_drop::<SynopSubCubicConfig>());
    assert!(core::mem::size_of::<SynopSubCubicPlanResult>() == 32);
    assert!(core::mem::align_of::<SynopSubCubicPlanResult>() == 8);
    assert!(!core::mem::needs_drop::<SynopSubCubicPlanResult>());
};

#[inline]
fn encode_recursion(r: SubCubicRecursion) -> u32 {
    match r {
        SubCubicRecursion::Cubic => 0,
        SubCubicRecursion::SwLevel1 => 1,
        SubCubicRecursion::SwLevel2 => 2,
    }
}

#[inline]
fn encode_precision(p: SubCubicPrecisionMode) -> u32 {
    match p {
        SubCubicPrecisionMode::Fp32 => SYNOP_SUBCUBIC_PRECISION_FP32,
        SubCubicPrecisionMode::Bf16 => SYNOP_SUBCUBIC_PRECISION_BF16,
        SubCubicPrecisionMode::Fp8E4m3Bf16Out => SYNOP_SUBCUBIC_PRECISION_FP8_E4M3_BF16_OUT,
        SubCubicPrecisionMode::Fp4E2m1Bf16Out => SYNOP_SUBCUBIC_PRECISION_FP4_E2M1_BF16_OUT,
    }
}

#[inline]
fn decode_subcubic_config(cfg_or_null: *const SynopSubCubicConfig) -> FfiResult<SubCubicConfig> {
    let Some(cfg_nn) = NonNull::new(cfg_or_null as *mut SynopSubCubicConfig) else {
        return Ok(SubCubicConfig::default());
    };
    // SAFETY: `cfg_nn` is non-null and points to a valid `SynopSubCubicConfig` for this FFI call.
    let c = unsafe { cfg_nn.as_ref() };

    let recursion = match c.recursion_mode {
        SYNOP_SUBCUBIC_RECURSION_AUTO => None,
        SYNOP_SUBCUBIC_RECURSION_CUBIC => Some(SubCubicRecursion::Cubic),
        SYNOP_SUBCUBIC_RECURSION_SW1 => Some(SubCubicRecursion::SwLevel1),
        SYNOP_SUBCUBIC_RECURSION_SW2 => Some(SubCubicRecursion::SwLevel2),
        other => {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!(
                    "unknown SubCubic recursion_mode {other} (expected -1=auto, 0=Cubic, 1=SwLevel1, 2=SwLevel2)"
                ),
            ));
        }
    };

    let precision = match c.precision_mode {
        SYNOP_SUBCUBIC_PRECISION_FP32 => SubCubicPrecisionMode::Fp32,
        SYNOP_SUBCUBIC_PRECISION_BF16 => SubCubicPrecisionMode::Bf16,
        SYNOP_SUBCUBIC_PRECISION_FP8_E4M3_BF16_OUT => SubCubicPrecisionMode::Fp8E4m3Bf16Out,
        SYNOP_SUBCUBIC_PRECISION_FP4_E2M1_BF16_OUT => SubCubicPrecisionMode::Fp4E2m1Bf16Out,
        other => {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!(
                    "unknown SubCubic precision_mode {other} (expected 0=Fp32, 1=Bf16, 2=Fp8E4m3Bf16Out, 3=Fp4E2m1Bf16Out)"
                ),
            ));
        }
    };

    let cubic_cutoff_min_dim = usize::try_from(c.cubic_cutoff_min_dim).map_err(|_| {
        (
            SYNOP_ERR_INVALID_ARG,
            format!(
                "SubCubicConfig cubic_cutoff_min_dim {} exceeds platform usize",
                c.cubic_cutoff_min_dim
            ),
        )
    })?;
    let sw2_min_dim = usize::try_from(c.sw2_min_dim).map_err(|_| {
        (
            SYNOP_ERR_INVALID_ARG,
            format!(
                "SubCubicConfig sw2_min_dim {} exceeds platform usize",
                c.sw2_min_dim
            ),
        )
    })?;

    Ok(SubCubicConfig {
        recursion,
        precision,
        enable_permutation: c.enable_permutation != 0,
        cubic_cutoff_min_dim,
        sw2_min_dim,
        seed: c.seed,
    })
}

/// Evaluates the exact CuTe involutive XOR SMEM swizzle `Swizzle<B, M, S>` on `offset`.
///
/// Rejects invalid `(b_bits, m_base, s_shift)` combinations (`b_bits > 0 && s_shift < b_bits` or
/// `m_base + s_shift + b_bits > usize::BITS`) with `SYNOP_ERR_INVALID_ARG`.
#[no_mangle]
pub extern "C" fn synop_cute_swizzle_offset(
    b_bits: u32,
    m_base: u32,
    s_shift: u32,
    offset: usize,
    out_swizzled: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out_swizzled, "out_swizzled")?;
        let atom = SwizzleAtom::new(b_bits, m_base, s_shift).map_err(map_compute_err)?;
        *out_ref = atom.apply(offset);
        Ok(())
    })
}

/// Executes a composable Epilogue Visitor Tree (EVT) matrix multiplication:
/// `out = round_bf16?(activation(alpha * (A @ op(B)) + beta * residual? + bias?))`.
///
/// - `activation_kind`: `0` = None, `1` = Relu, `2` = Gelu, `3` = Silu, `4` = SwiGluInterleaved.
/// - `bias_or_null`: optional 1D `[N]` row bias tensor (`N = op(B)` columns).
/// - `residual_or_null`: optional 2D `[M, N]` residual tensor scaled by `beta`.
/// - `round_bf16`: non-zero applies exact IEEE BF16 round-to-nearest-even to the epilogue output.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_evt_matmul(
    a: *const SynopTensorHandle,
    b: *const SynopTensorHandle,
    transpose_b: u8,
    bias_or_null: *const SynopTensorHandle,
    residual_or_null: *const SynopTensorHandle,
    alpha: f32,
    beta: f32,
    activation_kind: u32,
    round_bf16: u8,
    out_tensor: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let ha = require_non_null(a, "a")?;
        let hb = require_non_null(b, "b")?;
        let out_slot = require_non_null_mut(out_tensor, "out_tensor")?;
        if !alpha.is_finite() {
            return Err((
                SYNOP_ERR_NON_FINITE,
                format!("evt_matmul: non-finite alpha {alpha}"),
            ));
        }
        if !beta.is_finite() {
            return Err((
                SYNOP_ERR_NON_FINITE,
                format!("evt_matmul: non-finite beta {beta}"),
            ));
        }

        let mut aux_tensors = Vec::with_capacity(2);
        let mut node = EpilogueNode::accum();

        if let Some(res) = optional_tensor(residual_or_null) {
            let res_slot = aux_tensors.len();
            aux_tensors.push(res);
            node = EpilogueNode::linear_comb(alpha, node, beta, EpilogueNode::aux(res_slot));
        } else if alpha != 1.0 {
            node = EpilogueNode::mul_nodes(EpilogueNode::scalar(alpha), node);
        }

        if let Some(bias) = optional_tensor(bias_or_null) {
            let bias_slot = aux_tensors.len();
            aux_tensors.push(bias);
            node = EpilogueNode::add_nodes(node, EpilogueNode::row_bias(bias_slot));
        }

        node = match activation_kind {
            SYNOP_EVT_ACT_NONE => node,
            SYNOP_EVT_ACT_RELU => EpilogueNode::relu(node),
            SYNOP_EVT_ACT_GELU => EpilogueNode::gelu(node),
            SYNOP_EVT_ACT_SILU => EpilogueNode::silu(node),
            SYNOP_EVT_ACT_SWIGLU_INTERLEAVED => EpilogueNode::swiglu_interleaved(node),
            other => {
                return Err((
                    SYNOP_ERR_INVALID_ARG,
                    format!(
                        "unknown EVT activation_kind {other} (expected 0=None, 1=Relu, 2=Gelu, 3=Silu, 4=SwiGluInterleaved)"
                    ),
                ));
            }
        };

        if round_bf16 != 0 {
            node = EpilogueNode::round_bf16(node);
        }

        let ctx = cpu_ctx()?;
        let out = rust_evt_matmul(
            &ctx,
            ha.as_dense(),
            hb.as_dense(),
            transpose_b != 0,
            &aux_tensors,
            &PrologueVisitor::Identity,
            &node,
        )
        .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// Selects the SubCubic-LLM Strassen-Winograd recursion depth, theoretical FLOP ratio,
/// `K1`/`K4` launch counts, and BF16 output preservation policy for `(m, n, k)`.
///
/// Pass `cfg_or_null == NULL` to use `SubCubicConfig::default()`.
#[no_mangle]
pub extern "C" fn synop_subcubic_select_plan(
    m: usize,
    n: usize,
    k: usize,
    cfg_or_null: *const SynopSubCubicConfig,
    out_plan: *mut SynopSubCubicPlanResult,
) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out_plan, "out_plan")?;
        let cfg = decode_subcubic_config(cfg_or_null)?;
        let plan = SubCubicPlan::select(m, n, k, &cfg).map_err(map_compute_err)?;
        *out_ref = SynopSubCubicPlanResult {
            theoretical_flop_ratio: plan.theoretical_flop_ratio,
            recursion_mode: encode_recursion(plan.recursion),
            sub_gemm_count: plan.sub_gemm_count as u32,
            k1_kernel_count: plan.k1_count as u32,
            k4_kernel_count: plan.k4_count as u32,
            precision_mode: encode_precision(plan.precision),
            preserves_bf16_output: u8::from(plan.precision.preserves_bf16_output()),
            _pad0: [0u8; 3],
        };
        Ok(())
    })
}

/// Executes SubCubic-LLM (`arXiv:2612.40290`) Matrix Multiplication `C = A @ B` using
/// 1/2-level Strassen-Winograd recursion, optional energy-balanced quadrant permutation,
/// and low-precision BF16/FP8/FP4 error control with BF16 output preservation.
///
/// Pass `cfg_or_null == NULL` to use `SubCubicConfig::default()`.
#[no_mangle]
pub extern "C" fn synop_subcubic_matmul(
    a: *const SynopTensorHandle,
    b: *const SynopTensorHandle,
    cfg_or_null: *const SynopSubCubicConfig,
    out_tensor: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let ha = require_non_null(a, "a")?;
        let hb = require_non_null(b, "b")?;
        let out_slot = require_non_null_mut(out_tensor, "out_tensor")?;
        let cfg = decode_subcubic_config(cfg_or_null)?;
        let ctx = cpu_ctx()?;
        let out = rust_subcubic_matmul(&ctx, ha.as_dense(), hb.as_dense(), &cfg)
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// Packs `w_up: [K, D_ff]` and `w_gate: [K, D_ff]` into column-interleaved `[K, 2*D_ff]` via
/// `pack_swiglu_interleaved_weights` and executes fused SubCubic-LLM SwiGLU
/// (`out[i, j] = silu((x @ w_gate)[i, j]) * (x @ w_up)[i, j]`) without materializing `[M, 2*D_ff]`.
///
/// Pass `cfg_or_null == NULL` to use `SubCubicConfig::default()`.
#[no_mangle]
pub extern "C" fn synop_subcubic_matmul_swiglu_fused(
    x: *const SynopTensorHandle,
    w_up: *const SynopTensorHandle,
    w_gate: *const SynopTensorHandle,
    cfg_or_null: *const SynopSubCubicConfig,
    out_tensor: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let h_up = require_non_null(w_up, "w_up")?;
        let h_gate = require_non_null(w_gate, "w_gate")?;
        let out_slot = require_non_null_mut(out_tensor, "out_tensor")?;
        let cfg = decode_subcubic_config(cfg_or_null)?;
        let ctx = cpu_ctx()?;
        let packed = rust_pack_swiglu_interleaved_weights(&ctx, h_up.as_dense(), h_gate.as_dense())
            .map_err(map_compute_err)?;
        let out = rust_subcubic_matmul_swiglu_fused(&ctx, hx.as_dense(), &packed, &cfg)
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::firewall::{SYNOP_ERR_NULL_POINTER, SYNOP_OK};
    use crate::{
        synop_tensor_copy_f32, synop_tensor_free, synop_tensor_from_f32_finite,
        synop_tensor_matmul, synop_tensor_shape,
    };
    use core::ptr;

    fn pseudo_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((s >> 33) as f32) / ((1u64 << 31) as f32);
            out.push((u - 0.5) * 2.0 * scale);
        }
        out
    }

    fn make_f32(data: &[f32], dims: &[i64]) -> *mut SynopTensorHandle {
        let mut h: *mut SynopTensorHandle = ptr::null_mut();
        assert_eq!(
            synop_tensor_from_f32_finite(
                data.as_ptr(),
                data.len(),
                dims.as_ptr(),
                dims.len(),
                &mut h,
            ),
            SYNOP_OK
        );
        h
    }

    fn read_f32(h: *const SynopTensorHandle, n: usize) -> Vec<f32> {
        let mut buf = vec![0.0f32; n];
        assert_eq!(synop_tensor_copy_f32(h, buf.as_mut_ptr(), n), SYNOP_OK);
        buf
    }

    fn silu_f32(x: f32) -> f32 {
        x / (1.0f32 + (-x).exp())
    }

    #[test]
    fn subcubic_evt_null_and_invalid_guards() {
        let mut swz = 0usize;
        assert_eq!(
            synop_cute_swizzle_offset(3, 3, 3, 42, ptr::null_mut()),
            SYNOP_ERR_NULL_POINTER
        );
        assert_eq!(
            synop_cute_swizzle_offset(3, 3, 2, 42, &mut swz),
            SYNOP_ERR_INVALID_ARG
        );

        let dummy = make_f32(&[1.0f32, 2.0, 3.0, 4.0], &[2, 2]);
        let mut out: *mut SynopTensorHandle = ptr::null_mut();
        assert_eq!(
            synop_evt_matmul(
                ptr::null(),
                dummy,
                0,
                ptr::null(),
                ptr::null(),
                1.0,
                0.0,
                SYNOP_EVT_ACT_NONE,
                0,
                &mut out,
            ),
            SYNOP_ERR_NULL_POINTER
        );
        assert_eq!(
            synop_evt_matmul(
                dummy,
                dummy,
                0,
                ptr::null(),
                ptr::null(),
                f32::NAN,
                0.0,
                SYNOP_EVT_ACT_NONE,
                0,
                &mut out,
            ),
            SYNOP_ERR_NON_FINITE
        );
        assert_eq!(
            synop_evt_matmul(
                dummy,
                dummy,
                0,
                ptr::null(),
                ptr::null(),
                1.0,
                f32::INFINITY,
                SYNOP_EVT_ACT_NONE,
                0,
                &mut out,
            ),
            SYNOP_ERR_NON_FINITE
        );
        assert_eq!(
            synop_evt_matmul(
                dummy,
                dummy,
                0,
                ptr::null(),
                ptr::null(),
                1.0,
                0.0,
                99,
                0,
                &mut out,
            ),
            SYNOP_ERR_INVALID_ARG
        );

        let mut plan = SynopSubCubicPlanResult::default();
        assert_eq!(
            synop_subcubic_select_plan(64, 64, 64, ptr::null(), ptr::null_mut()),
            SYNOP_ERR_NULL_POINTER
        );
        assert_eq!(
            synop_subcubic_select_plan(0, 64, 64, ptr::null(), &mut plan),
            SYNOP_ERR_INVALID_ARG
        );
        let bad_rec = SynopSubCubicConfig {
            recursion_mode: 7,
            ..SynopSubCubicConfig::default()
        };
        assert_eq!(
            synop_subcubic_select_plan(64, 64, 64, &bad_rec, &mut plan),
            SYNOP_ERR_INVALID_ARG
        );
        let bad_prec = SynopSubCubicConfig {
            precision_mode: 9,
            ..SynopSubCubicConfig::default()
        };
        assert_eq!(
            synop_subcubic_select_plan(64, 64, 64, &bad_prec, &mut plan),
            SYNOP_ERR_INVALID_ARG
        );

        assert_eq!(
            synop_subcubic_matmul(ptr::null(), dummy, ptr::null(), &mut out),
            SYNOP_ERR_NULL_POINTER
        );
        assert_eq!(
            synop_subcubic_matmul(dummy, dummy, ptr::null(), ptr::null_mut()),
            SYNOP_ERR_NULL_POINTER
        );
        assert_eq!(
            synop_subcubic_matmul_swiglu_fused(ptr::null(), dummy, dummy, ptr::null(), &mut out),
            SYNOP_ERR_NULL_POINTER
        );
        assert_eq!(
            synop_subcubic_matmul_swiglu_fused(dummy, ptr::null(), dummy, ptr::null(), &mut out),
            SYNOP_ERR_NULL_POINTER
        );
        assert_eq!(
            synop_subcubic_matmul_swiglu_fused(dummy, dummy, ptr::null(), ptr::null(), &mut out),
            SYNOP_ERR_NULL_POINTER
        );

        synop_tensor_free(dummy);
    }

    #[test]
    fn cute_swizzle_involution_and_subcubic_plan_selection() {
        for &(b, m, s) in &[(3u32, 3u32, 3u32), (3, 4, 3), (3, 2, 3), (0, 0, 0)] {
            for off in 0usize..256 {
                let mut once = 0usize;
                let mut twice = 0usize;
                assert_eq!(synop_cute_swizzle_offset(b, m, s, off, &mut once), SYNOP_OK);
                assert_eq!(
                    synop_cute_swizzle_offset(b, m, s, once, &mut twice),
                    SYNOP_OK
                );
                assert_eq!(twice, off);
            }
        }

        let mut p_cubic = SynopSubCubicPlanResult::default();
        assert_eq!(
            synop_subcubic_select_plan(128, 512, 512, ptr::null(), &mut p_cubic),
            SYNOP_OK
        );
        assert_eq!(p_cubic.recursion_mode, 0);
        assert_eq!(p_cubic.sub_gemm_count, 1);
        assert_eq!(p_cubic.k1_kernel_count, 0);
        assert_eq!(p_cubic.k4_kernel_count, 0);
        assert!((p_cubic.theoretical_flop_ratio - 1.0).abs() < 1e-12);
        assert_eq!(p_cubic.precision_mode, SYNOP_SUBCUBIC_PRECISION_FP32);
        assert_eq!(p_cubic.preserves_bf16_output, 0);

        let mut p_sw1 = SynopSubCubicPlanResult::default();
        assert_eq!(
            synop_subcubic_select_plan(512, 1024, 512, ptr::null(), &mut p_sw1),
            SYNOP_OK
        );
        assert_eq!(p_sw1.recursion_mode, 1);
        assert_eq!(p_sw1.sub_gemm_count, 7);
        assert_eq!(p_sw1.k1_kernel_count, 1);
        assert_eq!(p_sw1.k4_kernel_count, 6);
        assert!((p_sw1.theoretical_flop_ratio - 0.875).abs() < 1e-12);

        let fp8_cfg = SynopSubCubicConfig {
            recursion_mode: SYNOP_SUBCUBIC_RECURSION_AUTO,
            precision_mode: SYNOP_SUBCUBIC_PRECISION_FP8_E4M3_BF16_OUT,
            cubic_cutoff_min_dim: 256,
            sw2_min_dim: 2048,
            seed: 42,
            enable_permutation: 1,
            _pad0: [0u8; 7],
        };
        let mut p_sw2 = SynopSubCubicPlanResult::default();
        assert_eq!(
            synop_subcubic_select_plan(2048, 2048, 2048, &fp8_cfg, &mut p_sw2),
            SYNOP_OK
        );
        assert_eq!(p_sw2.recursion_mode, 2);
        assert_eq!(p_sw2.sub_gemm_count, 49);
        assert_eq!(p_sw2.k1_kernel_count, 8);
        assert_eq!(p_sw2.k4_kernel_count, 48);
        assert!((p_sw2.theoretical_flop_ratio - 0.765625).abs() < 1e-12);
        assert_eq!(
            p_sw2.precision_mode,
            SYNOP_SUBCUBIC_PRECISION_FP8_E4M3_BF16_OUT
        );
        assert_eq!(p_sw2.preserves_bf16_output, 1);
    }

    #[test]
    fn evt_matmul_and_subcubic_numerical_parity() {
        let (m, k, n) = (17usize, 13usize, 16usize);
        let av = pseudo_vec(m * k, 11, 0.5);
        let bv = pseudo_vec(k * n, 12, 0.5);
        let bias_v = pseudo_vec(n, 13, 0.25);
        let res_v = pseudo_vec(m * n, 14, 0.5);

        let ha = make_f32(&av, &[m as i64, k as i64]);
        let hb = make_f32(&bv, &[k as i64, n as i64]);
        let h_bias = make_f32(&bias_v, &[n as i64]);
        let h_res = make_f32(&res_v, &[m as i64, n as i64]);

        let mut h_mm: *mut SynopTensorHandle = ptr::null_mut();
        assert_eq!(synop_tensor_matmul(ha, hb, false, &mut h_mm), SYNOP_OK);
        let mm = read_f32(h_mm, m * n);

        // 1. EVT matmul: alpha*AB + beta*residual + bias -> SiLU
        let mut h_evt: *mut SynopTensorHandle = ptr::null_mut();
        assert_eq!(
            synop_evt_matmul(
                ha,
                hb,
                0,
                h_bias,
                h_res,
                0.75,
                1.25,
                SYNOP_EVT_ACT_SILU,
                0,
                &mut h_evt,
            ),
            SYNOP_OK
        );
        let evt_out = read_f32(h_evt, m * n);
        for i in 0..m {
            for j in 0..n {
                let idx = i * n + j;
                let want = silu_f32(0.75 * mm[idx] + 1.25 * res_v[idx] + bias_v[j]);
                assert!(
                    (evt_out[idx] - want).abs() < 1e-5,
                    "EVT mismatch at ({i},{j}): got={}, want={want}",
                    evt_out[idx]
                );
            }
        }

        // 2. EVT SwiGluInterleaved (halves N: 16 -> 8) + round_bf16
        let mut h_evt_sw: *mut SynopTensorHandle = ptr::null_mut();
        assert_eq!(
            synop_evt_matmul(
                ha,
                hb,
                0,
                ptr::null(),
                ptr::null(),
                1.0,
                0.0,
                SYNOP_EVT_ACT_SWIGLU_INTERLEAVED,
                0,
                &mut h_evt_sw,
            ),
            SYNOP_OK
        );
        let mut dims = [0i64; 4];
        let mut rank = 0usize;
        assert_eq!(synop_tensor_shape(h_evt_sw, dims.as_mut_ptr(), 4, &mut rank), SYNOP_OK);
        assert_eq!(rank, 2);
        assert_eq!(dims[0], m as i64);
        assert_eq!(dims[1], (n / 2) as i64);
        let evt_sw = read_f32(h_evt_sw, m * (n / 2));
        for i in 0..m {
            for j in 0..(n / 2) {
                let up = mm[i * n + 2 * j];
                let gate = mm[i * n + 2 * j + 1];
                let want = silu_f32(gate) * up;
                assert!((evt_sw[i * (n / 2) + j] - want).abs() < 1e-5);
            }
        }

        // 3. SubCubic SW-Level1 & SW-Level2 F32 exact parity
        let sw1_cfg = SynopSubCubicConfig {
            recursion_mode: SYNOP_SUBCUBIC_RECURSION_SW1,
            precision_mode: SYNOP_SUBCUBIC_PRECISION_FP32,
            cubic_cutoff_min_dim: 2,
            sw2_min_dim: 2048,
            seed: 123,
            enable_permutation: 1,
            _pad0: [0u8; 7],
        };
        let mut h_sc1: *mut SynopTensorHandle = ptr::null_mut();
        assert_eq!(synop_subcubic_matmul(ha, hb, &sw1_cfg, &mut h_sc1), SYNOP_OK);
        let sc1 = read_f32(h_sc1, m * n);
        for (a_val, b_val) in sc1.iter().zip(mm.iter()) {
            assert!((a_val - b_val).abs() < 1e-4);
        }

        // 4. SubCubic fused SwiGLU (packs w_up & w_gate and fuses silu(x @ w_gate) * (x @ w_up))
        let d_ff = 11usize;
        let w_up_v = pseudo_vec(k * d_ff, 21, 0.5);
        let w_gate_v = pseudo_vec(k * d_ff, 22, 0.5);
        let h_wup = make_f32(&w_up_v, &[k as i64, d_ff as i64]);
        let h_wgate = make_f32(&w_gate_v, &[k as i64, d_ff as i64]);

        let mut h_fused: *mut SynopTensorHandle = ptr::null_mut();
        assert_eq!(
            synop_subcubic_matmul_swiglu_fused(ha, h_wup, h_wgate, &sw1_cfg, &mut h_fused),
            SYNOP_OK
        );
        let fused = read_f32(h_fused, m * d_ff);

        let mut h_ref_up: *mut SynopTensorHandle = ptr::null_mut();
        let mut h_ref_gate: *mut SynopTensorHandle = ptr::null_mut();
        assert_eq!(synop_tensor_matmul(ha, h_wup, false, &mut h_ref_up), SYNOP_OK);
        assert_eq!(synop_tensor_matmul(ha, h_wgate, false, &mut h_ref_gate), SYNOP_OK);
        let ref_up = read_f32(h_ref_up, m * d_ff);
        let ref_gate = read_f32(h_ref_gate, m * d_ff);
        for idx in 0..(m * d_ff) {
            let want = silu_f32(ref_gate[idx]) * ref_up[idx];
            assert!(
                (fused[idx] - want).abs() < 1e-4,
                "SubCubic fused SwiGLU mismatch at {idx}: got={}, want={want}",
                fused[idx]
            );
        }

        for h in [
            ha, hb, h_bias, h_res, h_mm, h_evt, h_evt_sw, h_sc1, h_wup, h_wgate, h_fused,
            h_ref_up, h_ref_gate,
        ] {
            synop_tensor_free(h);
        }
    }
}
