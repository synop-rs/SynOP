//! Composable Prologue/Epilogue Visitor Tree (PVT/EVT) + Lowering & Execution.
//!
//! Models CUTLASS 3.x EVT DAGs directly inside SynOP with zero external dependencies:
//! - [`PrologueVisitor`]: input-side register/tile visitors (`Identity`, `RowColPermute`,
//!   `ScaleAndBias`, `DequantFp8E4m3ToBf16`, `SubCubicInputSumPrep`).
//! - [`EpilogueNode`]: composable output-side visitor tree evaluated in registers/L1 per tile
//!   without intermediate HBM roundtrips (`AccumLoad`, `AuxLoad`, `RowBiasBroadcast`,
//!   `ScalarConst`, `Add`, `Sub`, `Mul`, `LinearComb`, `Relu`, `Gelu`, `Silu`,
//!   `SwiGluInterleaved`, `QuantizeFp8E4m3`, `RoundBf16`).
//! - [`EvtPlan`]: validates depth, aux tensor slots, and SwiGLU shape invariants; computes
//!   `eliminated_hbm_roundtrips()`; emits NVRTC-compilable CUDA device expressions via
//!   `emit_cuda_epilogue_expr()`.
//! - [`evt_matmul`]: dispatches fused PVT/EVT GEMM across CPU, CUDA, and Host-Bridged backends.

use synop_dtype::{
    bf16_bits_to_f32_fast, f32_to_bf16_rne_fast, f32_to_e4m3fn_rne_fast, F8E4M3FN, Fp8Codec,
    ScalarDType,
};

use crate::backend::{resolve_dispatch_mode, shared_cpu_bridge_ctx, DomainDispatchMode};
use crate::kernels::{subcubic_cpu, subcubic_cuda};
use crate::tensor::{ComputeContext, ComputeError, ComputeResult, DenseTensor};

/// Maximum permitted EVT visitor tree depth to prevent pathological/unbounded recursion.
pub const MAX_EVT_DEPTH: usize = 32;

/// Input-side Prologue Visitor (PVT) applied to matrix `A` prior to / fused with tiled GEMM.
#[derive(Debug, Clone, PartialEq)]
pub enum PrologueVisitor {
    Identity,
    RowColPermute {
        row_perm: Vec<usize>,
        col_perm: Vec<usize>,
    },
    ScaleAndBias {
        scale: f32,
        bias: Option<Vec<f32>>,
    },
    DequantFp8E4m3ToBf16 {
        scale: f32,
    },
    /// Linear combination over 2×2 quadrants `[Q00, Q01, Q10, Q11]` for SubCubic-LLM input sums.
    SubCubicInputSumPrep {
        linear_weights: [i8; 4],
    },
}

impl PrologueVisitor {
    /// Returns `true` for the no-op identity prologue.
    #[inline]
    pub const fn is_identity(&self) -> bool {
        matches!(self, Self::Identity)
    }

    /// Validates this prologue visitor against input matrix shape `[m, k]` and returns the
    /// logical output shape `(eff_m, eff_k)` fed into the GEMM mainloop.
    pub fn validate_and_output_shape(
        &self,
        m: usize,
        k: usize,
    ) -> ComputeResult<(usize, usize)> {
        if m == 0 || k == 0 {
            return Err(ComputeError::InvalidArgument(
                "PrologueVisitor requires non-empty 2D input [M, K]",
            ));
        }
        match self {
            Self::Identity => Ok((m, k)),
            Self::RowColPermute { row_perm, col_perm } => {
                if !row_perm.is_empty()
                    && (row_perm.len() != m || row_perm.iter().any(|&r| r >= m))
                {
                    return Err(ComputeError::InvalidArgument(
                        "PrologueVisitor::RowColPermute row_perm length or index out of bounds",
                    ));
                }
                if !col_perm.is_empty()
                    && (col_perm.len() != k || col_perm.iter().any(|&c| c >= k))
                {
                    return Err(ComputeError::InvalidArgument(
                        "PrologueVisitor::RowColPermute col_perm length or index out of bounds",
                    ));
                }
                Ok((m, k))
            }
            Self::ScaleAndBias { scale, bias } => {
                if !scale.is_finite() {
                    return Err(ComputeError::InvalidArgument(
                        "PrologueVisitor::ScaleAndBias requires finite scale",
                    ));
                }
                if let Some(b) = bias {
                    if (b.len() != k && b.len() != 1) || !b.iter().all(|v| v.is_finite()) {
                        return Err(ComputeError::InvalidArgument(
                            "PrologueVisitor::ScaleAndBias bias must be finite with len 1 or K",
                        ));
                    }
                }
                Ok((m, k))
            }
            Self::DequantFp8E4m3ToBf16 { scale } => {
                if !scale.is_finite() {
                    return Err(ComputeError::InvalidArgument(
                        "PrologueVisitor::DequantFp8E4m3ToBf16 requires finite scale",
                    ));
                }
                Ok((m, k))
            }
            Self::SubCubicInputSumPrep { .. } => Ok((m.div_ceil(2), k.div_ceil(2))),
        }
    }
}

/// Composable Epilogue Visitor Tree (EVT) evaluated per GEMM tile directly in registers/L1.
#[derive(Debug, Clone, PartialEq)]
pub enum EpilogueNode {
    AccumLoad,
    AuxLoad {
        slot: usize,
    },
    RowBiasBroadcast {
        slot: usize,
    },
    ScalarConst(f32),
    Add(Box<EpilogueNode>, Box<EpilogueNode>),
    Sub(Box<EpilogueNode>, Box<EpilogueNode>),
    Mul(Box<EpilogueNode>, Box<EpilogueNode>),
    LinearComb {
        alpha: f32,
        beta: f32,
        left: Box<EpilogueNode>,
        right: Box<EpilogueNode>,
    },
    Relu(Box<EpilogueNode>),
    Gelu(Box<EpilogueNode>),
    Silu(Box<EpilogueNode>),
    /// Consumes adjacent interleaved `(up, gate)` pairs `[M, 2*D_ff]` in registers and writes
    /// `[M, D_ff]` where `out[i, j] = silu(gate) * up` without materializing `[M, 2*D_ff]` in HBM.
    SwiGluInterleaved(Box<EpilogueNode>),
    /// Clamped symmetric FP8 E4M3FN quantization + dequantization emulation (`inv_scale > 0`).
    QuantizeFp8E4m3 {
        inv_scale: f32,
        inner: Box<EpilogueNode>,
    },
    /// Exact IEEE BF16 round-to-nearest-even.
    RoundBf16(Box<EpilogueNode>),
}

impl EpilogueNode {
    pub fn accum() -> Self {
        Self::AccumLoad
    }

    pub fn aux(slot: usize) -> Self {
        Self::AuxLoad { slot }
    }

    pub fn row_bias(slot: usize) -> Self {
        Self::RowBiasBroadcast { slot }
    }

    pub fn scalar(v: f32) -> Self {
        Self::ScalarConst(v)
    }

    pub fn add_nodes(lhs: Self, rhs: Self) -> Self {
        Self::Add(Box::new(lhs), Box::new(rhs))
    }

    pub fn sub_nodes(lhs: Self, rhs: Self) -> Self {
        Self::Sub(Box::new(lhs), Box::new(rhs))
    }

    pub fn mul_nodes(lhs: Self, rhs: Self) -> Self {
        Self::Mul(Box::new(lhs), Box::new(rhs))
    }

    pub fn linear_comb(alpha: f32, left: Self, beta: f32, right: Self) -> Self {
        Self::LinearComb {
            alpha,
            beta,
            left: Box::new(left),
            right: Box::new(right),
        }
    }

    pub fn relu(inner: Self) -> Self {
        Self::Relu(Box::new(inner))
    }

    pub fn gelu(inner: Self) -> Self {
        Self::Gelu(Box::new(inner))
    }

    pub fn silu(inner: Self) -> Self {
        Self::Silu(Box::new(inner))
    }

    pub fn swiglu_interleaved(inner: Self) -> Self {
        Self::SwiGluInterleaved(Box::new(inner))
    }

    pub fn quantize_fp8_e4m3(inv_scale: f32, inner: Self) -> Self {
        Self::QuantizeFp8E4m3 {
            inv_scale,
            inner: Box::new(inner),
        }
    }

    pub fn round_bf16(inner: Self) -> Self {
        Self::RoundBf16(Box::new(inner))
    }
}

/// Expected shape/role of an auxiliary tensor slot referenced by an [`EvtPlan`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AuxSlotKind {
    MatrixPre,
    MatrixPost,
    BiasPre,
    BiasPost,
}

/// Fast-path descriptor for dispatching common EVT DAGs directly to `synop_evt_tiled_gemm_f32`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct FastCudaEvtSpec {
    pub bias_slot: Option<usize>,
    pub residual_slot: Option<usize>,
    pub alpha: f32,
    pub beta: f32,
    pub act_kind: u64,
    pub swiglu_interleaved: bool,
    pub out_quant_mode: u64,
    pub inv_scale: f32,
}

/// Validated Prologue/Epilogue Visitor Tree execution & codegen plan.
#[derive(Debug, Clone, PartialEq)]
pub struct EvtPlan {
    prologue_a: PrologueVisitor,
    epilogue: EpilogueNode,
    depth: usize,
    has_swiglu_interleaved: bool,
    aux_slots: Vec<Option<AuxSlotKind>>,
}

impl EvtPlan {
    /// Validates an [`EpilogueNode`] DAG (with `PrologueVisitor::Identity`) and creates an [`EvtPlan`].
    pub fn new(epilogue: EpilogueNode) -> ComputeResult<Self> {
        Self::with_prologue(PrologueVisitor::Identity, epilogue)
    }

    /// Validates both a [`PrologueVisitor`] and an [`EpilogueNode`] DAG.
    pub fn with_prologue(
        prologue_a: PrologueVisitor,
        epilogue: EpilogueNode,
    ) -> ComputeResult<Self> {
        let mut max_depth = 0usize;
        let mut has_swiglu = false;
        let mut accum_outside_swiglu = false;
        let mut slots: Vec<Option<AuxSlotKind>> = Vec::new();

        fn record_slot(
            slots: &mut Vec<Option<AuxSlotKind>>,
            slot: usize,
            kind: AuxSlotKind,
        ) -> ComputeResult<()> {
            if slot >= 64 {
                return Err(ComputeError::InvalidArgument(
                    "EvtPlan aux slot index exceeds maximum supported slots (64)",
                ));
            }
            if slots.len() <= slot {
                slots.resize(slot + 1, None);
            }
            if let Some(prev) = slots[slot] {
                if prev != kind {
                    return Err(ComputeError::InvalidArgument(
                        "EvtPlan aux slot reused with conflicting rank or SwiGLU width",
                    ));
                }
            } else {
                slots[slot] = Some(kind);
            }
            Ok(())
        }

        #[allow(clippy::too_many_arguments)]
        fn walk(
            node: &EpilogueNode,
            depth: usize,
            inside_swiglu: bool,
            max_depth: &mut usize,
            has_swiglu: &mut bool,
            accum_outside_swiglu: &mut bool,
            slots: &mut Vec<Option<AuxSlotKind>>,
        ) -> ComputeResult<()> {
            if depth > MAX_EVT_DEPTH {
                return Err(ComputeError::InvalidArgument(
                    "EvtPlan epilogue tree depth exceeds MAX_EVT_DEPTH",
                ));
            }
            if depth > *max_depth {
                *max_depth = depth;
            }
            match node {
                EpilogueNode::AccumLoad => {
                    if !inside_swiglu {
                        *accum_outside_swiglu = true;
                    }
                    Ok(())
                }
                EpilogueNode::AuxLoad { slot } => {
                    let kind = if inside_swiglu {
                        AuxSlotKind::MatrixPre
                    } else {
                        AuxSlotKind::MatrixPost
                    };
                    record_slot(slots, *slot, kind)
                }
                EpilogueNode::RowBiasBroadcast { slot } => {
                    let kind = if inside_swiglu {
                        AuxSlotKind::BiasPre
                    } else {
                        AuxSlotKind::BiasPost
                    };
                    record_slot(slots, *slot, kind)
                }
                EpilogueNode::ScalarConst(v) => {
                    if !v.is_finite() {
                        return Err(ComputeError::InvalidArgument(
                            "EvtPlan ScalarConst must be finite",
                        ));
                    }
                    Ok(())
                }
                EpilogueNode::Add(l, r) | EpilogueNode::Sub(l, r) | EpilogueNode::Mul(l, r) => {
                    walk(l, depth + 1, inside_swiglu, max_depth, has_swiglu, accum_outside_swiglu, slots)?;
                    walk(r, depth + 1, inside_swiglu, max_depth, has_swiglu, accum_outside_swiglu, slots)
                }
                EpilogueNode::LinearComb {
                    alpha,
                    beta,
                    left,
                    right,
                } => {
                    if !alpha.is_finite() || !beta.is_finite() {
                        return Err(ComputeError::InvalidArgument(
                            "EvtPlan LinearComb alpha and beta must be finite",
                        ));
                    }
                    walk(left, depth + 1, inside_swiglu, max_depth, has_swiglu, accum_outside_swiglu, slots)?;
                    walk(right, depth + 1, inside_swiglu, max_depth, has_swiglu, accum_outside_swiglu, slots)
                }
                EpilogueNode::Relu(inner)
                | EpilogueNode::Gelu(inner)
                | EpilogueNode::Silu(inner)
                | EpilogueNode::RoundBf16(inner) => walk(
                    inner,
                    depth + 1,
                    inside_swiglu,
                    max_depth,
                    has_swiglu,
                    accum_outside_swiglu,
                    slots,
                ),
                EpilogueNode::SwiGluInterleaved(inner) => {
                    if inside_swiglu {
                        return Err(ComputeError::InvalidArgument(
                            "EvtPlan forbids nested SwiGluInterleaved nodes",
                        ));
                    }
                    *has_swiglu = true;
                    walk(
                        inner,
                        depth + 1,
                        true,
                        max_depth,
                        has_swiglu,
                        accum_outside_swiglu,
                        slots,
                    )
                }
                EpilogueNode::QuantizeFp8E4m3 { inv_scale, inner } => {
                    if !inv_scale.is_finite() || *inv_scale <= 0.0 {
                        return Err(ComputeError::InvalidArgument(
                            "EvtPlan QuantizeFp8E4m3 requires finite inv_scale > 0",
                        ));
                    }
                    walk(
                        inner,
                        depth + 1,
                        inside_swiglu,
                        max_depth,
                        has_swiglu,
                        accum_outside_swiglu,
                        slots,
                    )
                }
            }
        }

        walk(
            &epilogue,
            1,
            false,
            &mut max_depth,
            &mut has_swiglu,
            &mut accum_outside_swiglu,
            &mut slots,
        )?;

        if has_swiglu && accum_outside_swiglu {
            return Err(ComputeError::InvalidArgument(
                "EvtPlan cannot reference AccumLoad outside SwiGluInterleaved when SwiGluInterleaved halves N",
            ));
        }

        Ok(Self {
            prologue_a,
            epilogue,
            depth: max_depth,
            has_swiglu_interleaved: has_swiglu,
            aux_slots: slots,
        })
    }

    /// Reference to the validated prologue visitor.
    #[inline]
    pub fn prologue_a(&self) -> &PrologueVisitor {
        &self.prologue_a
    }

    /// Reference to the validated epilogue DAG root.
    #[inline]
    pub fn epilogue(&self) -> &EpilogueNode {
        &self.epilogue
    }

    /// Maximum depth of the epilogue tree (`>= 1`, `<= MAX_EVT_DEPTH`).
    #[inline]
    pub const fn depth(&self) -> usize {
        self.depth
    }

    /// Returns `true` if this epilogue fuses register-level `SwiGluInterleaved` (`N -> N / 2`).
    #[inline]
    pub const fn has_swiglu_interleaved(&self) -> bool {
        self.has_swiglu_interleaved
    }

    /// Minimum number of auxiliary tensors required by slot references in this plan.
    #[inline]
    pub fn required_aux_slots(&self) -> usize {
        self.aux_slots.len()
    }

    /// Reports the exact number of intermediate HBM write+read roundtrips eliminated by fusing
    /// this prologue + epilogue visitor DAG into the GEMM register/tile pipeline.
    pub fn eliminated_hbm_roundtrips(&self) -> usize {
        fn count_ops(node: &EpilogueNode) -> usize {
            match node {
                EpilogueNode::AccumLoad
                | EpilogueNode::AuxLoad { .. }
                | EpilogueNode::RowBiasBroadcast { .. }
                | EpilogueNode::ScalarConst(_) => 0,
                EpilogueNode::Add(l, r)
                | EpilogueNode::Sub(l, r)
                | EpilogueNode::Mul(l, r)
                | EpilogueNode::LinearComb {
                    left: l, right: r, ..
                } => 1 + count_ops(l) + count_ops(r),
                EpilogueNode::Relu(inner)
                | EpilogueNode::Gelu(inner)
                | EpilogueNode::Silu(inner)
                | EpilogueNode::SwiGluInterleaved(inner)
                | EpilogueNode::QuantizeFp8E4m3 { inner, .. }
                | EpilogueNode::RoundBf16(inner) => 1 + count_ops(inner),
            }
        }
        count_ops(&self.epilogue) + usize::from(!self.prologue_a.is_identity())
    }

    /// Validates auxiliary tensors against `(m, raw_n)` and returns the final output column width.
    pub(crate) fn validate_aux_tensors(
        &self,
        aux_tensors: &[&DenseTensor],
        m: usize,
        raw_n: usize,
    ) -> ComputeResult<usize> {
        if self.has_swiglu_interleaved && (raw_n < 2 || raw_n % 2 != 0) {
            return Err(ComputeError::InvalidArgument(
                "EvtPlan SwiGluInterleaved requires even GEMM output column width N >= 2",
            ));
        }
        let out_n = if self.has_swiglu_interleaved {
            raw_n / 2
        } else {
            raw_n
        };
        if aux_tensors.len() < self.aux_slots.len() {
            return Err(ComputeError::InvalidArgument(
                "evt_matmul aux_tensors slice shorter than highest referenced EVT slot",
            ));
        }
        for (slot, kind_opt) in self.aux_slots.iter().enumerate() {
            let Some(kind) = kind_opt else {
                continue;
            };
            let t = aux_tensors[slot];
            if !t.is_dense() || !matches!(t.dtype(), ScalarDType::F32 | ScalarDType::BF16) {
                return Err(ComputeError::InvalidArgument(
                    "evt_matmul aux tensor must be dense F32 or BF16",
                ));
            }
            match kind {
                AuxSlotKind::MatrixPre => {
                    if t.rank() != 2 || t.dims()[0] != m || t.dims()[1] != raw_n {
                        return Err(ComputeError::InvalidArgument(
                            "evt_matmul AuxLoad tensor shape mismatch with [M, N]",
                        ));
                    }
                }
                AuxSlotKind::MatrixPost => {
                    if t.rank() != 2 || t.dims()[0] != m || t.dims()[1] != out_n {
                        return Err(ComputeError::InvalidArgument(
                            "evt_matmul AuxLoad tensor shape mismatch with [M, out_N]",
                        ));
                    }
                }
                AuxSlotKind::BiasPre => {
                    if t.rank() != 1 || t.dims()[0] != raw_n {
                        return Err(ComputeError::InvalidArgument(
                            "evt_matmul RowBiasBroadcast tensor shape mismatch with [N]",
                        ));
                    }
                }
                AuxSlotKind::BiasPost => {
                    if t.rank() != 1 || t.dims()[0] != out_n {
                        return Err(ComputeError::InvalidArgument(
                            "evt_matmul RowBiasBroadcast tensor shape mismatch with [out_N]",
                        ));
                    }
                }
            }
        }
        Ok(out_n)
    }

    /// Emits a self-contained CUDA device helper expression for NVRTC epilogue fusion.
    ///
    /// References `accum` (or `accum_up` / `accum_gate` when `SwiGluInterleaved` is present),
    /// `aux_ptrs[slot]`, `row`, `col`, `raw_n`, and `out_n`, using standard CUDA math and
    /// `common_ptx.cuh` BF16/FP8 conversion intrinsics.
    pub fn emit_cuda_epilogue_expr(&self) -> ComputeResult<String> {
        fn fmt_f32(v: f32) -> String {
            format!("({v:.9e}f)")
        }

        fn emit_node(node: &EpilogueNode, accum_var: &str, col_var: &str, stride_var: &str) -> String {
            match node {
                EpilogueNode::AccumLoad => accum_var.to_string(),
                EpilogueNode::AuxLoad { slot } => {
                    format!("aux_ptrs[{slot}][(row) * ({stride_var}) + ({col_var})]")
                }
                EpilogueNode::RowBiasBroadcast { slot } => {
                    format!("aux_ptrs[{slot}][({col_var})]")
                }
                EpilogueNode::ScalarConst(v) => fmt_f32(*v),
                EpilogueNode::Add(l, r) => format!(
                    "({} + {})",
                    emit_node(l, accum_var, col_var, stride_var),
                    emit_node(r, accum_var, col_var, stride_var)
                ),
                EpilogueNode::Sub(l, r) => format!(
                    "({} - {})",
                    emit_node(l, accum_var, col_var, stride_var),
                    emit_node(r, accum_var, col_var, stride_var)
                ),
                EpilogueNode::Mul(l, r) => format!(
                    "({} * {})",
                    emit_node(l, accum_var, col_var, stride_var),
                    emit_node(r, accum_var, col_var, stride_var)
                ),
                EpilogueNode::LinearComb {
                    alpha,
                    beta,
                    left,
                    right,
                } => format!(
                    "(fmaf({}, {}, {} * {}))",
                    fmt_f32(*alpha),
                    emit_node(left, accum_var, col_var, stride_var),
                    fmt_f32(*beta),
                    emit_node(right, accum_var, col_var, stride_var)
                ),
                EpilogueNode::Relu(inner) => {
                    format!("fmaxf({}, 0.0f)", emit_node(inner, accum_var, col_var, stride_var))
                }
                EpilogueNode::Gelu(inner) => {
                    let x = emit_node(inner, accum_var, col_var, stride_var);
                    format!(
                        "([&](float _x){{ return 0.5f * _x * (1.0f + tanhf(0.7978845608f * (_x + 0.044715f * _x * _x * _x))); }}({x}))"
                    )
                }
                EpilogueNode::Silu(inner) => {
                    let x = emit_node(inner, accum_var, col_var, stride_var);
                    format!("([&](float _x){{ return _x / (1.0f + expf(-_x)); }}({x}))")
                }
                EpilogueNode::SwiGluInterleaved(inner) => {
                    let up_expr = emit_node(inner, "accum_up", "(2ULL * (col))", "raw_n");
                    let gate_expr = emit_node(inner, "accum_gate", "(2ULL * (col) + 1ULL)", "raw_n");
                    format!(
                        "([&](float _u, float _g){{ return (_g / (1.0f + expf(-_g))) * _u; }}({up_expr}, {gate_expr}))"
                    )
                }
                EpilogueNode::QuantizeFp8E4m3 { inv_scale, inner } => {
                    let x = emit_node(inner, accum_var, col_var, stride_var);
                    let sc = fmt_f32(*inv_scale);
                    format!(
                        "(synop_fp8_e4m3_to_f32(synop_f32_to_fp8_e4m3_rn(({x}) * {sc})) / {sc})"
                    )
                }
                EpilogueNode::RoundBf16(inner) => {
                    let x = emit_node(inner, accum_var, col_var, stride_var);
                    format!("synop_bf16_to_f32(synop_f32_to_bf16_rn({x}))")
                }
            }
        }

        let body = if self.has_swiglu_interleaved {
            emit_node(&self.epilogue, "accum_up", "col", "out_n")
        } else {
            emit_node(&self.epilogue, "accum", "col", "raw_n")
        };
        Ok(body)
    }

    /// Attempts to lower the epilogue into the precompiled `synop_evt_tiled_gemm_f32` fast path.
    pub(crate) fn try_extract_fast_cuda_spec(&self) -> Option<FastCudaEvtSpec> {
        let mut node = &self.epilogue;
        let mut out_quant_mode = 0u64;
        let mut inv_scale = 1.0f32;
        let mut act_kind = 0u64;
        let mut residual_slot: Option<usize> = None;
        let mut bias_slot: Option<usize> = None;
        let mut alpha = 1.0f32;
        let mut beta = 0.0f32;

        // 1. Optional outermost quantization / BF16 round
        match node {
            EpilogueNode::RoundBf16(inner) => {
                out_quant_mode = 1;
                node = inner;
            }
            EpilogueNode::QuantizeFp8E4m3 {
                inv_scale: isc,
                inner,
            } => {
                out_quant_mode = 2;
                inv_scale = *isc;
                node = inner;
            }
            _ => {}
        }

        // 2. Optional post-SwiGLU / post-add activation
        match node {
            EpilogueNode::Relu(inner) => {
                act_kind = 1;
                node = inner;
            }
            EpilogueNode::Gelu(inner) => {
                act_kind = 2;
                node = inner;
            }
            EpilogueNode::Silu(inner) => {
                act_kind = 3;
                node = inner;
            }
            _ => {}
        }

        // 3. Optional SwiGluInterleaved
        let swiglu_interleaved = if let EpilogueNode::SwiGluInterleaved(inner) = node {
            node = inner;
            true
        } else {
            false
        };

        // 4. Optional Add/LinearComb with Bias or Residual around AccumLoad
        let mut consumed = false;
        if let EpilogueNode::Add(l, r) = node {
            match (l.as_ref(), r.as_ref()) {
                (inner, EpilogueNode::RowBiasBroadcast { slot })
                | (EpilogueNode::RowBiasBroadcast { slot }, inner) => {
                    bias_slot = Some(*slot);
                    node = inner;
                    consumed = true;
                }
                (inner, EpilogueNode::AuxLoad { slot })
                | (EpilogueNode::AuxLoad { slot }, inner)
                    if !swiglu_interleaved =>
                {
                    residual_slot = Some(*slot);
                    beta = 1.0;
                    node = inner;
                    consumed = true;
                }
                _ => {}
            }
        }
        let _ = consumed;

        match node {
            EpilogueNode::AccumLoad => {}
            EpilogueNode::LinearComb {
                alpha: a,
                beta: b,
                left,
                right,
            } if !swiglu_interleaved && residual_slot.is_none() => match (left.as_ref(), right.as_ref())
            {
                (EpilogueNode::AccumLoad, EpilogueNode::AuxLoad { slot }) => {
                    alpha = *a;
                    beta = *b;
                    residual_slot = Some(*slot);
                }
                (EpilogueNode::AuxLoad { slot }, EpilogueNode::AccumLoad) => {
                    alpha = *b;
                    beta = *a;
                    residual_slot = Some(*slot);
                }
                _ => return None,
            },
            EpilogueNode::Add(l, r) if bias_slot.is_none() => match (l.as_ref(), r.as_ref()) {
                (EpilogueNode::AccumLoad, EpilogueNode::RowBiasBroadcast { slot })
                | (EpilogueNode::RowBiasBroadcast { slot }, EpilogueNode::AccumLoad) => {
                    bias_slot = Some(*slot);
                }
                (EpilogueNode::AccumLoad, EpilogueNode::AuxLoad { slot })
                | (EpilogueNode::AuxLoad { slot }, EpilogueNode::AccumLoad)
                    if !swiglu_interleaved && residual_slot.is_none() =>
                {
                    residual_slot = Some(*slot);
                    beta = 1.0;
                }
                _ => return None,
            },
            _ => return None,
        }

        Some(FastCudaEvtSpec {
            bias_slot,
            residual_slot,
            alpha,
            beta,
            act_kind,
            swiglu_interleaved,
            out_quant_mode,
            inv_scale,
        })
    }
}

/// Exact IEEE BF16 round-to-nearest-even (represented as `f32`).
#[inline]
pub(crate) fn round_bf16_f32(x: f32) -> f32 {
    bf16_bits_to_f32_fast(f32_to_bf16_rne_fast(x))
}

/// Exact clamped symmetric FP8 E4M3FN quantization + dequantization emulation.
#[inline]
pub(crate) fn quant_dequant_fp8_e4m3_f32(x: f32, inv_scale: f32) -> f32 {
    let q = f32_to_e4m3fn_rne_fast(x * inv_scale);
    F8E4M3FN::from_bits(q).decode_f32() / inv_scale
}

/// Exact OCP FP4 E2M1 (`{0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6}`) quantization + dequantization.
#[inline]
pub(crate) fn quant_dequant_fp4_e2m1_f32(x: f32, inv_scale: f32) -> f32 {
    let s = x * inv_scale;
    let ax = s.abs();
    let q = if ax < 0.25 {
        0.0f32
    } else if ax < 0.75 {
        0.5f32
    } else if ax < 1.25 {
        1.0f32
    } else if ax < 1.75 {
        1.5f32
    } else if ax < 2.5 {
        2.0f32
    } else if ax < 3.5 {
        3.0f32
    } else if ax < 5.0 {
        4.0f32
    } else {
        6.0f32
    };
    let signed = if s < 0.0 { -q } else { q };
    signed / inv_scale
}

#[inline]
pub(crate) fn silu_f32(x: f32) -> f32 {
    x / (1.0f32 + (-x).exp())
}

#[inline]
pub(crate) fn gelu_f32(x: f32) -> f32 {
    let inner = 0.797_884_6f32 * (x + 0.044_715f32 * x * x * x);
    0.5f32 * x * (1.0f32 + inner.tanh())
}

/// Executes a composable PVT/EVT Matrix Multiplication:
/// `out = epilogue(prologue_a(A) @ op(B), aux_tensors)`.
///
/// Evaluates the full `EpilogueNode` visitor DAG per output tile directly in L1/registers
/// without materializing intermediate `[M, N]` or `[M, 2*D_ff]` HBM tensors.
pub fn evt_matmul(
    ctx: &ComputeContext,
    a: &DenseTensor,
    b: &DenseTensor,
    transpose_b: bool,
    aux_tensors: &[&DenseTensor],
    prologue_a: &PrologueVisitor,
    epilogue: &EpilogueNode,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, a, b);
    let aux_owned: Vec<std::borrow::Cow<'_, DenseTensor>> = aux_tensors
        .iter()
        .map(|t| t.as_contiguous(ctx))
        .collect::<ComputeResult<Vec<_>>>()?;
    let aux_refs: Vec<&DenseTensor> = aux_owned.iter().map(|c| c.as_ref()).collect();

    if a.rank() != 2 || b.rank() != 2 {
        return Err(ComputeError::InvalidArgument(
            "evt_matmul requires 2D input tensors A and B",
        ));
    }
    let a_dtype_ok = match prologue_a {
        PrologueVisitor::DequantFp8E4m3ToBf16 { .. } => {
            a.is_dense()
                && matches!(
                    a.dtype(),
                    ScalarDType::F32 | ScalarDType::BF16 | ScalarDType::F8E4M3FN | ScalarDType::U8
                )
        }
        _ => a.is_dense() && matches!(a.dtype(), ScalarDType::F32 | ScalarDType::BF16),
    };
    if !a_dtype_ok
        || !b.is_dense()
        || !matches!(b.dtype(), ScalarDType::F32 | ScalarDType::BF16)
    {
        return Err(ComputeError::InvalidArgument(
            "evt_matmul supports dense F32/BF16 tensors (and F8E4M3FN A with DequantFp8E4m3ToBf16 prologue)",
        ));
    }

    let (raw_m, raw_k) = (a.dims()[0], a.dims()[1]);
    let (eff_m, eff_k) = prologue_a.validate_and_output_shape(raw_m, raw_k)?;
    let (bk, raw_n) = if transpose_b {
        (b.dims()[1], b.dims()[0])
    } else {
        (b.dims()[0], b.dims()[1])
    };
    if bk != eff_k || raw_n == 0 {
        return Err(ComputeError::InvalidArgument(
            "evt_matmul K dimension mismatch between prologue(A) and op(B)",
        ));
    }

    let plan = EvtPlan::with_prologue(prologue_a.clone(), epilogue.clone())?;
    let out_n = plan.validate_aux_tensors(&aux_refs, eff_m, raw_n)?;

    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => {
            let mut out =
                DenseTensor::allocate(ctx, &[eff_m as i64, out_n as i64], ScalarDType::F32)?;
            subcubic_cpu::cpu_evt_matmul(
                ctx,
                ctx.require_cpu_device()?,
                a,
                b,
                transpose_b,
                &aux_refs,
                &plan,
                &mut out,
            )?;
            Ok(out)
        }
        DomainDispatchMode::NativeCuda => {
            if prologue_a.is_identity()
                && a.dtype() == ScalarDType::F32
                && b.dtype() == ScalarDType::F32
                && aux_refs.iter().all(|t| t.dtype() == ScalarDType::F32)
            {
                if let Some(spec) = plan.try_extract_fast_cuda_spec() {
                    let mut out = DenseTensor::allocate(
                        ctx,
                        &[eff_m as i64, out_n as i64],
                        ScalarDType::F32,
                    )?;
                    subcubic_cuda::cuda_evt_tiled_gemm_f32(
                        ctx,
                        a,
                        b,
                        transpose_b,
                        &aux_refs,
                        spec,
                        &mut out,
                    )?;
                    return Ok(out);
                }
            }
            // General PVT/EVT fallback on CUDA: materialize via host bridge to guarantee exact
            // parity for arbitrary depth-32 visitor DAGs and all prologue variants.
            let cpu = shared_cpu_bridge_ctx()?;
            let ah = a.to_device(ctx, &cpu)?;
            let bh = b.to_device(ctx, &cpu)?;
            let aux_h: Vec<DenseTensor> = aux_refs
                .iter()
                .map(|t| t.to_device(ctx, &cpu))
                .collect::<ComputeResult<Vec<_>>>()?;
            let aux_h_refs: Vec<&DenseTensor> = aux_h.iter().collect();
            let oh = evt_matmul(
                &cpu,
                &ah,
                &bh,
                transpose_b,
                &aux_h_refs,
                prologue_a,
                epilogue,
            )?;
            oh.to_device(&cpu, ctx)
        }
        DomainDispatchMode::HostBridged => {
            let cpu = shared_cpu_bridge_ctx()?;
            let ah = a.to_device(ctx, &cpu)?;
            let bh = b.to_device(ctx, &cpu)?;
            let aux_h: Vec<DenseTensor> = aux_refs
                .iter()
                .map(|t| t.to_device(ctx, &cpu))
                .collect::<ComputeResult<Vec<_>>>()?;
            let aux_h_refs: Vec<&DenseTensor> = aux_h.iter().collect();
            let oh = evt_matmul(
                &cpu,
                &ah,
                &bh,
                transpose_b,
                &aux_h_refs,
                prologue_a,
                epilogue,
            )?;
            oh.to_device(&cpu, ctx)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::matmul;

    fn pseudo_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((s >> 33) as f32) / ((1u64 << 31) as f32);
            out.push((u - 0.5) * 2.0 * scale);
        }
        out
    }

    #[test]
    fn test_evt_multi_node_linear_comb_bias_silu_and_hbm_count() {
        let ctx = ComputeContext::cpu(4).unwrap();
        let (m, k, n) = (19usize, 23usize, 17usize);
        let a_v = pseudo_vec(m * k, 11, 0.5);
        let b_v = pseudo_vec(k * n, 12, 0.5);
        let res_v = pseudo_vec(m * n, 13, 0.5);
        let bias_v = pseudo_vec(n, 14, 0.25);

        let a = DenseTensor::from_f32_slice(&ctx, &[m as i64, k as i64], &a_v).unwrap();
        let b = DenseTensor::from_f32_slice(&ctx, &[k as i64, n as i64], &b_v).unwrap();
        let res = DenseTensor::from_f32_slice(&ctx, &[m as i64, n as i64], &res_v).unwrap();
        let bias = DenseTensor::from_f32_slice(&ctx, &[n as i64], &bias_v).unwrap();

        let alpha = 0.75f32;
        let beta = 1.25f32;
        let epi = EpilogueNode::silu(EpilogueNode::add_nodes(
            EpilogueNode::linear_comb(alpha, EpilogueNode::accum(), beta, EpilogueNode::aux(0)),
            EpilogueNode::row_bias(1),
        ));

        let plan = EvtPlan::new(epi.clone()).unwrap();
        assert_eq!(plan.eliminated_hbm_roundtrips(), 3);
        let cuda_expr = plan.emit_cuda_epilogue_expr().unwrap();
        assert!(cuda_expr.contains("fmaf"));
        assert!(cuda_expr.contains("expf"));
        assert!(cuda_expr.contains("aux_ptrs[0]"));
        assert!(cuda_expr.contains("aux_ptrs[1]"));

        let got = evt_matmul(
            &ctx,
            &a,
            &b,
            false,
            &[&res, &bias],
            &PrologueVisitor::Identity,
            &epi,
        )
        .unwrap()
        .to_f32_vec(&ctx)
        .unwrap();

        let mm = matmul(&ctx, &a, &b, false).unwrap().to_f32_vec(&ctx).unwrap();
        for i in 0..m {
            for j in 0..n {
                let idx = i * n + j;
                let want = silu_f32(alpha * mm[idx] + beta * res_v[idx] + bias_v[j]);
                assert!(
                    (got[idx] - want).abs() < 1e-5,
                    "EVT multi-node mismatch at ({i},{j}): got={}, want={want}",
                    got[idx]
                );
            }
        }
    }

    #[test]
    fn test_evt_swiglu_interleaved_round_bf16_and_quantize_fp8() {
        let ctx = ComputeContext::cpu(4).unwrap();
        let (m, k, d_ff) = (15usize, 18usize, 13usize);
        let a_v = pseudo_vec(m * k, 21, 0.5);
        let b_v = pseudo_vec(k * (2 * d_ff), 22, 0.5);
        let a = DenseTensor::from_f32_slice(&ctx, &[m as i64, k as i64], &a_v).unwrap();
        let b = DenseTensor::from_f32_slice(&ctx, &[k as i64, (2 * d_ff) as i64], &b_v).unwrap();

        // 1. Register-fused SwiGluInterleaved
        let swiglu_epi = EpilogueNode::swiglu_interleaved(EpilogueNode::accum());
        let swiglu_plan = EvtPlan::new(swiglu_epi.clone()).unwrap();
        assert_eq!(swiglu_plan.eliminated_hbm_roundtrips(), 1);
        assert!(swiglu_plan.has_swiglu_interleaved());

        let got_sw = evt_matmul(
            &ctx,
            &a,
            &b,
            false,
            &[],
            &PrologueVisitor::Identity,
            &swiglu_epi,
        )
        .unwrap();
        assert_eq!(got_sw.dims()[..2], [m, d_ff]);
        let got_sw_v = got_sw.to_f32_vec(&ctx).unwrap();

        let mm = matmul(&ctx, &a, &b, false).unwrap().to_f32_vec(&ctx).unwrap();
        for i in 0..m {
            for j in 0..d_ff {
                let up = mm[i * (2 * d_ff) + 2 * j];
                let gate = mm[i * (2 * d_ff) + 2 * j + 1];
                let want = silu_f32(gate) * up;
                assert!(
                    (got_sw_v[i * d_ff + j] - want).abs() < 1e-5,
                    "EVT SwiGluInterleaved mismatch at ({i},{j}): got={}, want={want}",
                    got_sw_v[i * d_ff + j]
                );
            }
        }

        // 2. RoundBf16 exact parity
        let bf16_epi = EpilogueNode::round_bf16(EpilogueNode::swiglu_interleaved(EpilogueNode::accum()));
        let bf16_plan = EvtPlan::new(bf16_epi.clone()).unwrap();
        assert_eq!(bf16_plan.eliminated_hbm_roundtrips(), 2);
        let got_bf16 = evt_matmul(
            &ctx,
            &a,
            &b,
            false,
            &[],
            &PrologueVisitor::Identity,
            &bf16_epi,
        )
        .unwrap()
        .to_f32_vec(&ctx)
        .unwrap();
        for (i, (&g, &sw)) in got_bf16.iter().zip(got_sw_v.iter()).enumerate() {
            let want = round_bf16_f32(sw);
            assert!(
                (g - want).abs() < 1e-6,
                "EVT RoundBf16 mismatch at {i}: got={g}, want={want}"
            );
        }

        // 3. QuantizeFp8E4m3 exact parity
        let inv_scale = 32.0f32;
        let fp8_epi = EpilogueNode::quantize_fp8_e4m3(inv_scale, EpilogueNode::accum());
        let fp8_plan = EvtPlan::new(fp8_epi.clone()).unwrap();
        assert_eq!(fp8_plan.eliminated_hbm_roundtrips(), 1);
        let got_fp8 = evt_matmul(
            &ctx,
            &a,
            &b,
            false,
            &[],
            &PrologueVisitor::Identity,
            &fp8_epi,
        )
        .unwrap()
        .to_f32_vec(&ctx)
        .unwrap();
        for (i, (&g, &raw)) in got_fp8.iter().zip(mm.iter()).enumerate() {
            let want = quant_dequant_fp8_e4m3_f32(raw, inv_scale);
            assert!(
                (g - want).abs() < 1e-5,
                "EVT QuantizeFp8E4m3 mismatch at {i}: got={g}, want={want}"
            );
        }
    }

    #[test]
    fn test_evt_prologues_and_validation_guards() {
        let ctx = ComputeContext::cpu(4).unwrap();
        // SubCubicInputSumPrep prologue: S2 = A00 - A10 ([1, 0, -1, 0])
        let a_v = pseudo_vec(8 * 6, 31, 1.0);
        let b_v = pseudo_vec(3 * 5, 32, 1.0);
        let a = DenseTensor::from_f32_slice(&ctx, &[8, 6], &a_v).unwrap();
        let b = DenseTensor::from_f32_slice(&ctx, &[3, 5], &b_v).unwrap();
        let prol = PrologueVisitor::SubCubicInputSumPrep {
            linear_weights: [1, 0, -1, 0],
        };
        let plan = EvtPlan::with_prologue(prol.clone(), EpilogueNode::accum()).unwrap();
        assert_eq!(plan.eliminated_hbm_roundtrips(), 1);

        let got = evt_matmul(&ctx, &a, &b, false, &[], &prol, &EpilogueNode::accum())
            .unwrap()
            .to_f32_vec(&ctx)
            .unwrap();

        let mut s2 = vec![0.0f32; 4 * 3];
        for r in 0..4 {
            for c in 0..3 {
                s2[r * 3 + c] = a_v[r * 6 + c] - a_v[(r + 4) * 6 + c];
            }
        }
        let s2_t = DenseTensor::from_f32_slice(&ctx, &[4, 3], &s2).unwrap();
        let want = matmul(&ctx, &s2_t, &b, false).unwrap().to_f32_vec(&ctx).unwrap();
        for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
            assert!((g - w).abs() < 1e-5, "SubCubicInputSumPrep mismatch at {i}: {g} vs {w}");
        }

        // Validation rejects nested SwiGluInterleaved and invalid inv_scale
        let bad_nested = EpilogueNode::swiglu_interleaved(EpilogueNode::swiglu_interleaved(
            EpilogueNode::accum(),
        ));
        assert!(EvtPlan::new(bad_nested).is_err());
        let bad_fp8 = EpilogueNode::quantize_fp8_e4m3(0.0, EpilogueNode::accum());
        assert!(EvtPlan::new(bad_fp8).is_err());
    }
}
