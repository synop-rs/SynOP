//! PyO3 bindings for native CUTLASS 3.x CuTe XOR SMEM swizzle, composable PVT/EVT GEMM,
//! and SubCubic-LLM (`arXiv:2612.40290`) Strassen-Winograd operators (`synop._core.compute`).

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict};

use synop_compute::{
    evt_matmul, pack_swiglu_interleaved_weights, subcubic_matmul, subcubic_matmul_swiglu_fused,
    ComputeError, DenseTensor, EpilogueNode, MainloopSchedule, PrologueVisitor, SubCubicConfig,
    SubCubicPlan, SubCubicPrecisionMode, SubCubicRecursion, SwizzleAtom,
};

use crate::python::{ctx_for_tensor, PyTensor};

const DEFAULT_SUBCUBIC_SEED: u64 = 0x5B0C_0B1C_CAFE_BABE;

fn cutlass_err(op: &str, e: ComputeError) -> PyErr {
    match e {
        ComputeError::InvalidArgument(_) => PyValueError::new_err(format!("{op}: {e:?}")),
        other => PyRuntimeError::new_err(format!("{op}: {other:?}")),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EvtActivationKind {
    None,
    Relu,
    Gelu,
    Silu,
    SwiGluInterleaved,
}

fn parse_evt_activation(name: &str) -> PyResult<EvtActivationKind> {
    match name.trim().to_ascii_lowercase().as_str() {
        "none" => Ok(EvtActivationKind::None),
        "relu" => Ok(EvtActivationKind::Relu),
        "gelu" => Ok(EvtActivationKind::Gelu),
        "silu" => Ok(EvtActivationKind::Silu),
        "swiglu_interleaved" => Ok(EvtActivationKind::SwiGluInterleaved),
        other => Err(PyValueError::new_err(format!(
            "evt_matmul: unknown activation '{other}' (expected 'none', 'relu', 'gelu', 'silu', or 'swiglu_interleaved')"
        ))),
    }
}

fn parse_subcubic_recursion(obj: Option<&Bound<'_, PyAny>>) -> PyResult<Option<SubCubicRecursion>> {
    let Some(val) = obj else {
        return Ok(None);
    };
    if val.is_none() {
        return Ok(None);
    }
    if val.is_instance_of::<PyBool>() {
        return Err(PyValueError::new_err(
            "recursion must be None, an int (0, 1, 2), or a str ('auto', 'cubic', 'sw1', 'sw2')",
        ));
    }
    if let Ok(level) = val.extract::<i64>() {
        return match level {
            0 => Ok(Some(SubCubicRecursion::Cubic)),
            1 => Ok(Some(SubCubicRecursion::SwLevel1)),
            2 => Ok(Some(SubCubicRecursion::SwLevel2)),
            other => Err(PyValueError::new_err(format!(
                "invalid subcubic recursion level {other} (expected 0, 1, or 2)"
            ))),
        };
    }
    if let Ok(s) = val.extract::<String>() {
        return match s.trim().to_ascii_lowercase().as_str() {
            "" | "auto" | "none" => Ok(None),
            "cubic" | "0" | "level0" | "level_0" => Ok(Some(SubCubicRecursion::Cubic)),
            "sw1" | "sw_level1" | "sw_level_1" | "level1" | "level_1" | "1" => {
                Ok(Some(SubCubicRecursion::SwLevel1))
            }
            "sw2" | "sw_level2" | "sw_level_2" | "level2" | "level_2" | "2" => {
                Ok(Some(SubCubicRecursion::SwLevel2))
            }
            other => Err(PyValueError::new_err(format!(
                "unknown subcubic recursion '{other}' (expected None/'auto', 'cubic'/0, 'sw1'/1, or 'sw2'/2)"
            ))),
        };
    }
    Err(PyValueError::new_err(
        "recursion must be None, an int (0, 1, 2), or a str ('auto', 'cubic', 'sw1', 'sw2')",
    ))
}

fn parse_subcubic_precision(name: &str) -> PyResult<SubCubicPrecisionMode> {
    match name.trim().to_ascii_lowercase().as_str() {
        "fp32" | "f32" | "float32" => Ok(SubCubicPrecisionMode::Fp32),
        "bf16" | "bfloat16" => Ok(SubCubicPrecisionMode::Bf16),
        "fp8" | "fp8_e4m3" | "fp8_bf16" | "fp8_e4m3_bf16_out" | "f8_e4m3fn" => {
            Ok(SubCubicPrecisionMode::Fp8E4m3Bf16Out)
        }
        "fp4" | "fp4_e2m1" | "fp4_bf16" | "fp4_e2m1_bf16_out" | "nvfp4" => {
            Ok(SubCubicPrecisionMode::Fp4E2m1Bf16Out)
        }
        other => Err(PyValueError::new_err(format!(
            "unknown subcubic precision '{other}' (expected 'fp32', 'bf16', 'fp8'/'fp8_e4m3_bf16_out', or 'fp4'/'fp4_e2m1_bf16_out')"
        ))),
    }
}

fn recursion_name(r: SubCubicRecursion) -> &'static str {
    match r {
        SubCubicRecursion::Cubic => "cubic",
        SubCubicRecursion::SwLevel1 => "sw1",
        SubCubicRecursion::SwLevel2 => "sw2",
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

fn mainloop_schedule_name(s: MainloopSchedule) -> &'static str {
    match s {
        MainloopSchedule::MultiStageCpAsync { .. } => "multi_stage_cp_async",
        MainloopSchedule::WarpSpecializedTmaWgmma { .. } => "warp_specialized_tma_wgmma",
        MainloopSchedule::Tcgen05Tmem { .. } => "tcgen05_tmem",
        MainloopSchedule::BlockScaledMma { .. } => "block_scaled_mma",
        MainloopSchedule::CpuTiled { .. } => "cpu_tiled",
    }
}

fn build_subcubic_config(
    recursion: Option<&Bound<'_, PyAny>>,
    precision: &str,
    enable_permutation: bool,
    cubic_cutoff_min_dim: usize,
    sw2_min_dim: usize,
    seed: u64,
) -> PyResult<SubCubicConfig> {
    Ok(SubCubicConfig {
        recursion: parse_subcubic_recursion(recursion)?,
        precision: parse_subcubic_precision(precision)?,
        enable_permutation,
        cubic_cutoff_min_dim,
        sw2_min_dim,
        seed,
    })
}

#[pyfunction(name = "cute_swizzle_offset")]
#[pyo3(signature = (b_bits, m_base, s_shift, offset))]
pub(super) fn py_cute_swizzle_offset(
    b_bits: u32,
    m_base: u32,
    s_shift: u32,
    offset: usize,
) -> PyResult<usize> {
    let atom = SwizzleAtom::new(b_bits, m_base, s_shift)
        .map_err(|e| cutlass_err("cute_swizzle_offset", e))?;
    Ok(atom.apply(offset))
}

#[pyfunction(name = "evt_matmul")]
#[pyo3(signature = (a, b, transpose_b=false, bias=None, residual=None, alpha=1.0, beta=1.0, activation="none", round_bf16=false))]
#[allow(clippy::too_many_arguments)]
pub(super) fn py_evt_matmul(
    a: &PyTensor,
    b: &PyTensor,
    transpose_b: bool,
    bias: Option<&PyTensor>,
    residual: Option<&PyTensor>,
    alpha: f32,
    beta: f32,
    activation: &str,
    round_bf16: bool,
) -> PyResult<PyTensor> {
    if !alpha.is_finite() || !beta.is_finite() {
        return Err(PyValueError::new_err(
            "evt_matmul: alpha and beta must be finite",
        ));
    }
    let act = parse_evt_activation(activation)?;
    let ctx = ctx_for_tensor(&a.inner)?;

    let mut aux_tensors: Vec<&DenseTensor> = Vec::with_capacity(2);
    let mut node = match act {
        EvtActivationKind::SwiGluInterleaved => {
            let raw_n = if b.inner.rank() == 2 {
                if transpose_b {
                    b.inner.dims()[0]
                } else {
                    b.inner.dims()[1]
                }
            } else {
                0
            };
            let out_n = raw_n / 2;

            let res_is_post = residual.is_some_and(|r| {
                r.inner.rank() == 2 && out_n > 0 && r.inner.dims()[1] == out_n
            });
            let bias_is_post = bias.is_some_and(|bv| {
                bv.inner.rank() == 1 && out_n > 0 && bv.inner.dims()[0] == out_n
            });

            let mut inner = if let Some(res) = residual.filter(|_| !res_is_post) {
                let slot = aux_tensors.len();
                aux_tensors.push(&res.inner);
                EpilogueNode::linear_comb(
                    alpha,
                    EpilogueNode::accum(),
                    beta,
                    EpilogueNode::aux(slot),
                )
            } else if !res_is_post && alpha != 1.0 {
                EpilogueNode::mul_nodes(EpilogueNode::scalar(alpha), EpilogueNode::accum())
            } else {
                EpilogueNode::accum()
            };

            if let Some(bv) = bias.filter(|_| !bias_is_post) {
                let slot = aux_tensors.len();
                aux_tensors.push(&bv.inner);
                inner = EpilogueNode::add_nodes(inner, EpilogueNode::row_bias(slot));
            }

            let mut post = EpilogueNode::swiglu_interleaved(inner);

            if let Some(res) = residual.filter(|_| res_is_post) {
                let slot = aux_tensors.len();
                aux_tensors.push(&res.inner);
                post = EpilogueNode::linear_comb(alpha, post, beta, EpilogueNode::aux(slot));
            }
            if let Some(bv) = bias.filter(|_| bias_is_post) {
                let slot = aux_tensors.len();
                aux_tensors.push(&bv.inner);
                post = EpilogueNode::add_nodes(post, EpilogueNode::row_bias(slot));
            }
            post
        }
        EvtActivationKind::None
        | EvtActivationKind::Relu
        | EvtActivationKind::Gelu
        | EvtActivationKind::Silu => {
            let mut base = if let Some(res) = residual {
                let slot = aux_tensors.len();
                aux_tensors.push(&res.inner);
                EpilogueNode::linear_comb(
                    alpha,
                    EpilogueNode::accum(),
                    beta,
                    EpilogueNode::aux(slot),
                )
            } else if alpha != 1.0 {
                EpilogueNode::mul_nodes(EpilogueNode::scalar(alpha), EpilogueNode::accum())
            } else {
                EpilogueNode::accum()
            };

            if let Some(bv) = bias {
                let slot = aux_tensors.len();
                aux_tensors.push(&bv.inner);
                base = EpilogueNode::add_nodes(base, EpilogueNode::row_bias(slot));
            }

            match act {
                EvtActivationKind::None => base,
                EvtActivationKind::Relu => EpilogueNode::relu(base),
                EvtActivationKind::Gelu => EpilogueNode::gelu(base),
                EvtActivationKind::Silu => EpilogueNode::silu(base),
                EvtActivationKind::SwiGluInterleaved => base,
            }
        }
    };

    if round_bf16 {
        node = EpilogueNode::round_bf16(node);
    }

    let out = evt_matmul(
        &ctx,
        &a.inner,
        &b.inner,
        transpose_b,
        &aux_tensors,
        &PrologueVisitor::Identity,
        &node,
    )
    .map_err(|e| cutlass_err("evt_matmul", e))?;
    Ok(PyTensor { inner: out })
}

#[pyfunction(name = "subcubic_select_plan")]
#[pyo3(signature = (m, n, k, recursion=None, precision="fp32", enable_permutation=true, cubic_cutoff_min_dim=2048, sw2_min_dim=8192))]
#[allow(clippy::too_many_arguments)]
pub(super) fn py_subcubic_select_plan<'py>(
    py: Python<'py>,
    m: usize,
    n: usize,
    k: usize,
    recursion: Option<&Bound<'_, PyAny>>,
    precision: &str,
    enable_permutation: bool,
    cubic_cutoff_min_dim: usize,
    sw2_min_dim: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let cfg = build_subcubic_config(
        recursion,
        precision,
        enable_permutation,
        cubic_cutoff_min_dim,
        sw2_min_dim,
        DEFAULT_SUBCUBIC_SEED,
    )?;
    let plan = SubCubicPlan::select(m, n, k, &cfg)
        .map_err(|e| cutlass_err("subcubic_select_plan", e))?;

    let d = PyDict::new(py);
    d.set_item("m", plan.m)?;
    d.set_item("n", plan.n)?;
    d.set_item("k", plan.k)?;
    d.set_item("recursion", recursion_name(plan.recursion))?;
    d.set_item("theoretical_flop_ratio", plan.theoretical_flop_ratio)?;
    d.set_item("sub_gemm_count", plan.sub_gemm_count)?;
    d.set_item("k1_count", plan.k1_count)?;
    d.set_item("k4_count", plan.k4_count)?;
    d.set_item("mainloop_schedule", mainloop_schedule_name(plan.mainloop_schedule))?;
    d.set_item("precision", precision_name(plan.precision))?;
    d.set_item("preserves_bf16_output", plan.precision.preserves_bf16_output())?;
    d.set_item("enable_permutation", plan.enable_permutation)?;
    Ok(d)
}

#[pyfunction(name = "subcubic_matmul")]
#[pyo3(signature = (a, b, recursion=None, precision="fp32", enable_permutation=true, cubic_cutoff_min_dim=2048, sw2_min_dim=8192, seed=0x5B0C_0B1C_CAFE_BABE))]
#[allow(clippy::too_many_arguments)]
pub(super) fn py_subcubic_matmul(
    a: &PyTensor,
    b: &PyTensor,
    recursion: Option<&Bound<'_, PyAny>>,
    precision: &str,
    enable_permutation: bool,
    cubic_cutoff_min_dim: usize,
    sw2_min_dim: usize,
    seed: u64,
) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&a.inner)?;
    let cfg = build_subcubic_config(
        recursion,
        precision,
        enable_permutation,
        cubic_cutoff_min_dim,
        sw2_min_dim,
        seed,
    )?;
    let out = subcubic_matmul(&ctx, &a.inner, &b.inner, &cfg)
        .map_err(|e| cutlass_err("subcubic_matmul", e))?;
    Ok(PyTensor { inner: out })
}

#[pyfunction(name = "subcubic_matmul_swiglu_fused")]
#[pyo3(signature = (x, w_up, w_gate, recursion=None, precision="fp32", enable_permutation=true, cubic_cutoff_min_dim=2048, sw2_min_dim=8192, seed=0x5B0C_0B1C_CAFE_BABE))]
#[allow(clippy::too_many_arguments)]
pub(super) fn py_subcubic_matmul_swiglu_fused(
    x: &PyTensor,
    w_up: &PyTensor,
    w_gate: &PyTensor,
    recursion: Option<&Bound<'_, PyAny>>,
    precision: &str,
    enable_permutation: bool,
    cubic_cutoff_min_dim: usize,
    sw2_min_dim: usize,
    seed: u64,
) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&x.inner)?;
    let cfg = build_subcubic_config(
        recursion,
        precision,
        enable_permutation,
        cubic_cutoff_min_dim,
        sw2_min_dim,
        seed,
    )?;
    let w_interleaved = pack_swiglu_interleaved_weights(&ctx, &w_up.inner, &w_gate.inner)
        .map_err(|e| cutlass_err("subcubic_matmul_swiglu_fused", e))?;
    let out = subcubic_matmul_swiglu_fused(&ctx, &x.inner, &w_interleaved, &cfg)
        .map_err(|e| cutlass_err("subcubic_matmul_swiglu_fused", e))?;
    Ok(PyTensor { inner: out })
}
