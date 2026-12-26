//! Layer 1 (`synop-compute::{cute, evt, subcubic}`) Node-API v9 bindings:
//! - CuTe involutive XOR SMEM swizzle (`computeCuteSwizzleOffset`)
//! - Composable Epilogue Visitor Tree fused GEMM (`computeEvtMatmul`)
//! - SubCubic-LLM (`arXiv:2612.40290`) plan selector (`computeSubcubicSelectPlan`),
//!   Strassen-Winograd GEMM (`computeSubcubicMatmul`), and column-interleaved fused SwiGLU GEMM
//!   (`computeSubcubicMatmulSwigluFused`)

use napi::bindgen_prelude::*;
use napi_derive::napi;

use synop_compute::{
    evt_matmul, pack_swiglu_interleaved_weights, subcubic_matmul, subcubic_matmul_swiglu_fused,
    DenseTensor, EpilogueNode, MainloopSchedule, PrologueVisitor, SubCubicConfig, SubCubicPlan,
    SubCubicPrecisionMode, SubCubicRecursion, SwizzleAtom,
};
use synop_hal::GpuArchProfile;

use crate::{compute_err, cpu_ctx, NativeTensor};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EvtActivationKind {
    None,
    Relu,
    Gelu,
    Silu,
    SwiGluInterleaved,
}

fn parse_finite_f32(val: f64, op_name: &str, arg_name: &str) -> Result<f32> {
    if !val.is_finite() {
        return Err(Error::new(
            Status::InvalidArg,
            format!("{op_name} requires finite {arg_name}, got {val}"),
        ));
    }
    let val_f32 = val as f32;
    if !val_f32.is_finite() {
        return Err(Error::new(
            Status::InvalidArg,
            format!("{op_name} {arg_name} overflows f32: {val}"),
        ));
    }
    Ok(val_f32)
}

fn parse_u32_arg(val: i64, op_name: &str, arg_name: &str) -> Result<u32> {
    if val < 0 || val > i64::from(u32::MAX) {
        return Err(Error::new(
            Status::InvalidArg,
            format!("{op_name} requires {arg_name} in [0, {}], got {val}", u32::MAX),
        ));
    }
    Ok(val as u32)
}

fn parse_u16_arg(val: i64, op_name: &str, arg_name: &str) -> Result<u16> {
    if val < 0 || val > i64::from(u16::MAX) {
        return Err(Error::new(
            Status::InvalidArg,
            format!("{op_name} requires {arg_name} in [0, {}], got {val}", u16::MAX),
        ));
    }
    Ok(val as u16)
}

fn parse_nonneg_usize(val: i64, op_name: &str, arg_name: &str) -> Result<usize> {
    if val < 0 {
        return Err(Error::new(
            Status::InvalidArg,
            format!("{op_name} requires {arg_name} >= 0, got {val}"),
        ));
    }
    usize::try_from(val).map_err(|_| {
        Error::new(
            Status::InvalidArg,
            format!("{op_name} {arg_name} exceeds platform usize range: {val}"),
        )
    })
}

fn parse_positive_usize(val: i64, op_name: &str, arg_name: &str) -> Result<usize> {
    if val <= 0 {
        return Err(Error::new(
            Status::InvalidArg,
            format!("{op_name} requires {arg_name} >= 1, got {val}"),
        ));
    }
    usize::try_from(val).map_err(|_| {
        Error::new(
            Status::InvalidArg,
            format!("{op_name} {arg_name} exceeds platform usize range: {val}"),
        )
    })
}

fn parse_evt_activation(name: &str) -> Result<EvtActivationKind> {
    match name.to_ascii_lowercase().as_str() {
        "none" => Ok(EvtActivationKind::None),
        "relu" => Ok(EvtActivationKind::Relu),
        "gelu" => Ok(EvtActivationKind::Gelu),
        "silu" => Ok(EvtActivationKind::Silu),
        "swiglu_interleaved" => Ok(EvtActivationKind::SwiGluInterleaved),
        other => Err(Error::new(
            Status::InvalidArg,
            format!(
                "evtMatmul: unknown activation '{other}' (expected 'none', 'relu', 'gelu', 'silu', or 'swiglu_interleaved')"
            ),
        )),
    }
}

fn parse_subcubic_recursion(name: &str) -> Result<Option<SubCubicRecursion>> {
    match name.trim().to_ascii_lowercase().as_str() {
        "" | "auto" | "none" => Ok(None),
        "cubic" | "0" | "level0" | "level_0" => Ok(Some(SubCubicRecursion::Cubic)),
        "sw_level1" | "sw_level_1" | "sw1" | "level1" | "level_1" | "1" => {
            Ok(Some(SubCubicRecursion::SwLevel1))
        }
        "sw_level2" | "sw_level_2" | "sw2" | "level2" | "level_2" | "2" => {
            Ok(Some(SubCubicRecursion::SwLevel2))
        }
        other => Err(Error::new(
            Status::InvalidArg,
            format!(
                "unknown SubCubic recursion '{other}' (expected 'auto', 'cubic', 'sw_level1', or 'sw_level2')"
            ),
        )),
    }
}

fn parse_subcubic_precision(name: &str) -> Result<SubCubicPrecisionMode> {
    match name.trim().to_ascii_lowercase().as_str() {
        "fp32" | "f32" | "float32" => Ok(SubCubicPrecisionMode::Fp32),
        "bf16" | "bfloat16" => Ok(SubCubicPrecisionMode::Bf16),
        "fp8_e4m3_bf16_out" | "fp8_e4m3" | "fp8_bf16" | "fp8" | "f8_e4m3fn" => {
            Ok(SubCubicPrecisionMode::Fp8E4m3Bf16Out)
        }
        "fp4_e2m1_bf16_out" | "fp4_e2m1" | "fp4_bf16" | "fp4" | "nvfp4" => {
            Ok(SubCubicPrecisionMode::Fp4E2m1Bf16Out)
        }
        other => Err(Error::new(
            Status::InvalidArg,
            format!(
                "unknown SubCubic precision '{other}' (expected 'fp32', 'bf16', 'fp8_e4m3_bf16_out', or 'fp4_e2m1_bf16_out')"
            ),
        )),
    }
}

fn recursion_name(r: SubCubicRecursion) -> &'static str {
    match r {
        SubCubicRecursion::Cubic => "cubic",
        SubCubicRecursion::SwLevel1 => "sw_level1",
        SubCubicRecursion::SwLevel2 => "sw_level2",
    }
}

fn precision_name(p: SubCubicPrecisionMode) -> &'static str {
    match p {
        SubCubicPrecisionMode::Fp32 => "fp32",
        SubCubicPrecisionMode::Bf16 => "bf16",
        SubCubicPrecisionMode::Fp8E4m3Bf16Out => "fp8_e4m3_bf16_out",
        SubCubicPrecisionMode::Fp4E2m1Bf16Out => "fp4_e2m1_bf16_out",
    }
}

fn mainloop_schedule_name(sched: MainloopSchedule) -> &'static str {
    match sched {
        MainloopSchedule::MultiStageCpAsync { .. } => "multi_stage_cp_async",
        MainloopSchedule::WarpSpecializedTmaWgmma { .. } => "warp_specialized_tma_wgmma",
        MainloopSchedule::Tcgen05Tmem { .. } => "tcgen05_tmem",
        MainloopSchedule::BlockScaledMma { .. } => "block_scaled_mma",
        MainloopSchedule::CpuTiled { .. } => "cpu_tiled",
    }
}

fn build_subcubic_config(
    op_name: &str,
    recursion: Option<String>,
    precision: Option<String>,
    enable_permutation: Option<bool>,
    cubic_cutoff_min_dim: Option<i64>,
    sw2_min_dim: Option<i64>,
    seed: Option<BigInt>,
) -> Result<SubCubicConfig> {
    let mut cfg = SubCubicConfig::default();
    if let Some(rec) = recursion {
        cfg.recursion = parse_subcubic_recursion(&rec)?;
    }
    if let Some(prec) = precision {
        cfg.precision = parse_subcubic_precision(&prec)?;
    }
    if let Some(perm) = enable_permutation {
        cfg.enable_permutation = perm;
    }
    if let Some(cutoff) = cubic_cutoff_min_dim {
        cfg.cubic_cutoff_min_dim = parse_nonneg_usize(cutoff, op_name, "cubicCutoffMinDim")?;
    }
    if let Some(sw2) = sw2_min_dim {
        cfg.sw2_min_dim = parse_nonneg_usize(sw2, op_name, "sw2MinDim")?;
    }
    if let Some(s) = seed {
        let (sign_bit, val, lossless) = s.get_u64();
        if sign_bit || !lossless {
            return Err(Error::new(
                Status::InvalidArg,
                format!("{op_name} requires seed to be an unsigned 64-bit integer"),
            ));
        }
        cfg.seed = val;
    }
    Ok(cfg)
}

/// Execution plan selected by SubCubic-LLM (`SubCubicPlan::select` / `select_for_profile`).
#[napi(object)]
pub struct SubCubicPlanInfo {
    pub m: i64,
    pub n: i64,
    pub k: i64,
    pub recursion: String,
    pub theoretical_flop_ratio: f64,
    pub sub_gemm_count: u32,
    pub k1_count: u32,
    pub k4_count: u32,
    pub mainloop_schedule: String,
    pub precision: String,
    pub preserves_bf16_output: bool,
    pub enable_permutation: bool,
}

/// Evaluates the exact CuTe involutive XOR SMEM swizzle `Swizzle<B, M, S>(offset)`.
#[napi(js_name = "computeCuteSwizzleOffset")]
pub fn compute_cute_swizzle_offset(
    b_bits: i64,
    m_base: i64,
    s_shift: i64,
    offset: i64,
) -> Result<i64> {
    let b = parse_u32_arg(b_bits, "cuteSwizzleOffset", "bBits")?;
    let m = parse_u32_arg(m_base, "cuteSwizzleOffset", "mBase")?;
    let s = parse_u32_arg(s_shift, "cuteSwizzleOffset", "sShift")?;
    let off = parse_nonneg_usize(offset, "cuteSwizzleOffset", "offset")?;

    let swizzle = SwizzleAtom::new(b, m, s).map_err(compute_err)?;
    let out = swizzle.apply(off);
    i64::try_from(out).map_err(|_| {
        Error::new(
            Status::InvalidArg,
            "cuteSwizzleOffset result exceeds signed 64-bit integer range",
        )
    })
}

/// Executes a fused CUTLASS 3.x Epilogue Visitor Tree GEMM:
/// `out = round_bf16?(activation(alpha * (A @ op(B)) + beta * residual? + bias?))`.
#[napi(js_name = "computeEvtMatmul")]
#[allow(clippy::too_many_arguments)]
pub fn compute_evt_matmul(
    a: &NativeTensor,
    b: &NativeTensor,
    transpose_b: Option<bool>,
    bias: Option<&NativeTensor>,
    residual: Option<&NativeTensor>,
    alpha: Option<f64>,
    beta: Option<f64>,
    activation: Option<String>,
    round_bf16: Option<bool>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let alpha_f32 = parse_finite_f32(alpha.unwrap_or(1.0), "evtMatmul", "alpha")?;
    let beta_default = if residual.is_some() { 1.0 } else { 0.0 };
    let beta_f32 = parse_finite_f32(beta.unwrap_or(beta_default), "evtMatmul", "beta")?;
    let act_kind = match activation.as_deref() {
        Some(name) => parse_evt_activation(name)?,
        None => EvtActivationKind::None,
    };

    let transpose = transpose_b.unwrap_or(false);
    let a_ref = a.tensor_ref()?;
    let b_ref = b.tensor_ref()?;
    let bias_ref = match bias {
        Some(t) => Some(t.tensor_ref()?),
        None => None,
    };
    let residual_ref = match residual {
        Some(t) => Some(t.tensor_ref()?),
        None => None,
    };

    let mut aux_tensors: Vec<&DenseTensor> = Vec::with_capacity(2);
    let alpha_is_one = alpha_f32.to_bits() == 1.0_f32.to_bits();
    let beta_is_one = beta_f32.to_bits() == 1.0_f32.to_bits();

    let mut node = match act_kind {
        EvtActivationKind::SwiGluInterleaved => {
            let raw_n = if b_ref.rank() == 2 {
                if transpose {
                    b_ref.dims()[0]
                } else {
                    b_ref.dims()[1]
                }
            } else {
                0
            };
            let out_n = raw_n / 2;
            let res_is_post =
                residual_ref.is_some_and(|r| r.rank() == 2 && out_n > 0 && r.dims()[1] == out_n);
            let bias_is_post =
                bias_ref.is_some_and(|bv| bv.rank() == 1 && out_n > 0 && bv.dims()[0] == out_n);

            let mut inner = if let Some(res) = residual_ref.filter(|_| !res_is_post) {
                let res_slot = aux_tensors.len();
                aux_tensors.push(res);
                if alpha_is_one && beta_is_one {
                    EpilogueNode::add_nodes(EpilogueNode::accum(), EpilogueNode::aux(res_slot))
                } else {
                    EpilogueNode::linear_comb(
                        alpha_f32,
                        EpilogueNode::accum(),
                        beta_f32,
                        EpilogueNode::aux(res_slot),
                    )
                }
            } else if !res_is_post && !alpha_is_one {
                EpilogueNode::mul_nodes(EpilogueNode::scalar(alpha_f32), EpilogueNode::accum())
            } else {
                EpilogueNode::accum()
            };

            if let Some(bias_t) = bias_ref.filter(|_| !bias_is_post) {
                let bias_slot = aux_tensors.len();
                aux_tensors.push(bias_t);
                inner = EpilogueNode::add_nodes(inner, EpilogueNode::row_bias(bias_slot));
            }

            let mut post = EpilogueNode::swiglu_interleaved(inner);

            if let Some(res) = residual_ref.filter(|_| res_is_post) {
                let res_slot = aux_tensors.len();
                aux_tensors.push(res);
                if alpha_is_one && beta_is_one {
                    post = EpilogueNode::add_nodes(post, EpilogueNode::aux(res_slot));
                } else {
                    post = EpilogueNode::linear_comb(
                        alpha_f32,
                        post,
                        beta_f32,
                        EpilogueNode::aux(res_slot),
                    );
                }
            }
            if let Some(bias_t) = bias_ref.filter(|_| bias_is_post) {
                let bias_slot = aux_tensors.len();
                aux_tensors.push(bias_t);
                post = EpilogueNode::add_nodes(post, EpilogueNode::row_bias(bias_slot));
            }
            post
        }
        EvtActivationKind::None
        | EvtActivationKind::Relu
        | EvtActivationKind::Gelu
        | EvtActivationKind::Silu => {
            let mut base = if let Some(res) = residual_ref {
                let res_slot = aux_tensors.len();
                aux_tensors.push(res);
                if alpha_is_one && beta_is_one {
                    EpilogueNode::add_nodes(EpilogueNode::accum(), EpilogueNode::aux(res_slot))
                } else {
                    EpilogueNode::linear_comb(
                        alpha_f32,
                        EpilogueNode::accum(),
                        beta_f32,
                        EpilogueNode::aux(res_slot),
                    )
                }
            } else if !alpha_is_one {
                EpilogueNode::mul_nodes(EpilogueNode::scalar(alpha_f32), EpilogueNode::accum())
            } else {
                EpilogueNode::accum()
            };

            if let Some(bias_t) = bias_ref {
                let bias_slot = aux_tensors.len();
                aux_tensors.push(bias_t);
                base = EpilogueNode::add_nodes(base, EpilogueNode::row_bias(bias_slot));
            }

            match act_kind {
                EvtActivationKind::None => base,
                EvtActivationKind::Relu => EpilogueNode::relu(base),
                EvtActivationKind::Gelu => EpilogueNode::gelu(base),
                EvtActivationKind::Silu => EpilogueNode::silu(base),
                EvtActivationKind::SwiGluInterleaved => base,
            }
        }
    };

    if round_bf16.unwrap_or(false) {
        node = EpilogueNode::round_bf16(node);
    }

    let out = evt_matmul(
        &ctx,
        a_ref,
        b_ref,
        transpose,
        &aux_tensors,
        &PrologueVisitor::Identity,
        &node,
    )
    .map_err(compute_err)?;
    Ok(NativeTensor::from_inner(out))
}

/// Selects the SubCubic-LLM Strassen-Winograd recursion plan, FLOP ratio, `K1`/`K4` launch
/// schedule, and CUTLASS collective mainloop schedule for `(m, n, k)`.
#[napi(js_name = "computeSubcubicSelectPlan")]
#[allow(clippy::too_many_arguments)]
pub fn compute_subcubic_select_plan(
    m: i64,
    n: i64,
    k: i64,
    recursion: Option<String>,
    precision: Option<String>,
    enable_permutation: Option<bool>,
    cubic_cutoff_min_dim: Option<i64>,
    sw2_min_dim: Option<i64>,
    seed: Option<BigInt>,
    cuda_sm_major: Option<i64>,
    cuda_sm_minor: Option<i64>,
) -> Result<SubCubicPlanInfo> {
    let m_usize = parse_positive_usize(m, "subcubicSelectPlan", "m")?;
    let n_usize = parse_positive_usize(n, "subcubicSelectPlan", "n")?;
    let k_usize = parse_positive_usize(k, "subcubicSelectPlan", "k")?;
    let cfg = build_subcubic_config(
        "subcubicSelectPlan",
        recursion,
        precision,
        enable_permutation,
        cubic_cutoff_min_dim,
        sw2_min_dim,
        seed,
    )?;

    let plan = match (cuda_sm_major, cuda_sm_minor) {
        (Some(maj), min_opt) => {
            let maj_u16 = parse_u16_arg(maj, "subcubicSelectPlan", "cudaSmMajor")?;
            let min_u16 = parse_u16_arg(min_opt.unwrap_or(0), "subcubicSelectPlan", "cudaSmMinor")?;
            SubCubicPlan::select_for_profile(
                m_usize,
                n_usize,
                k_usize,
                &cfg,
                GpuArchProfile::from_cuda_sm(maj_u16, min_u16),
            )
            .map_err(compute_err)?
        }
        (None, Some(_)) => {
            return Err(Error::new(
                Status::InvalidArg,
                "subcubicSelectPlan: cudaSmMinor requires cudaSmMajor to be specified",
            ));
        }
        (None, None) => SubCubicPlan::select(m_usize, n_usize, k_usize, &cfg).map_err(compute_err)?,
    };

    Ok(SubCubicPlanInfo {
        m: plan.m as i64,
        n: plan.n as i64,
        k: plan.k as i64,
        recursion: recursion_name(plan.recursion).to_string(),
        theoretical_flop_ratio: plan.theoretical_flop_ratio,
        sub_gemm_count: plan.sub_gemm_count as u32,
        k1_count: plan.k1_count as u32,
        k4_count: plan.k4_count as u32,
        mainloop_schedule: mainloop_schedule_name(plan.mainloop_schedule).to_string(),
        precision: precision_name(plan.precision).to_string(),
        preserves_bf16_output: plan.precision.preserves_bf16_output(),
        enable_permutation: plan.enable_permutation,
    })
}

/// Executes SubCubic-LLM (`arXiv:2612.40290`) matrix multiplication `C = A @ B` with Strassen-Winograd
/// 1/2-level recursion, optional energy-balanced quadrant permutation, and BF16/FP8/FP4 low-precision modes.
#[napi(js_name = "computeSubcubicMatmul")]
#[allow(clippy::too_many_arguments)]
pub fn compute_subcubic_matmul(
    a: &NativeTensor,
    b: &NativeTensor,
    recursion: Option<String>,
    precision: Option<String>,
    enable_permutation: Option<bool>,
    cubic_cutoff_min_dim: Option<i64>,
    sw2_min_dim: Option<i64>,
    seed: Option<BigInt>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let cfg = build_subcubic_config(
        "subcubicMatmul",
        recursion,
        precision,
        enable_permutation,
        cubic_cutoff_min_dim,
        sw2_min_dim,
        seed,
    )?;
    let out = subcubic_matmul(&ctx, a.tensor_ref()?, b.tensor_ref()?, &cfg).map_err(compute_err)?;
    Ok(NativeTensor::from_inner(out))
}

/// Packs `(wUp, wGate): [K, D_ff]` into column-interleaved `[K, 2*D_ff]` and executes fused
/// SubCubic-LLM SwiGLU `out[i, j] = silu((x @ wGate)[i, j]) * (x @ wUp)[i, j]`.
#[napi(js_name = "computeSubcubicMatmulSwigluFused")]
#[allow(clippy::too_many_arguments)]
pub fn compute_subcubic_matmul_swiglu_fused(
    x: &NativeTensor,
    w_up: &NativeTensor,
    w_gate: &NativeTensor,
    recursion: Option<String>,
    precision: Option<String>,
    enable_permutation: Option<bool>,
    cubic_cutoff_min_dim: Option<i64>,
    sw2_min_dim: Option<i64>,
    seed: Option<BigInt>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let cfg = build_subcubic_config(
        "subcubicMatmulSwigluFused",
        recursion,
        precision,
        enable_permutation,
        cubic_cutoff_min_dim,
        sw2_min_dim,
        seed,
    )?;
    let w_interleaved =
        pack_swiglu_interleaved_weights(&ctx, w_up.tensor_ref()?, w_gate.tensor_ref()?)
            .map_err(compute_err)?;
    let out = subcubic_matmul_swiglu_fused(&ctx, x.tensor_ref()?, &w_interleaved, &cfg)
        .map_err(compute_err)?;
    Ok(NativeTensor::from_inner(out))
}
