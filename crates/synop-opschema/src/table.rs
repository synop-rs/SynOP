//! Static `.rodata` 64B-aligned `CORE_OP_TABLE` & O(1) `CORE_OP_SLOTS` LUT (`7 KiB`, zero `.init_array`).
//!
//! Compile-time `const` invariants enforced during `build_core_op_slots()`:
//! 1. Every `OpCode` is unique and lies inside its declared `OpDomainTag`'s 256-op hex band.
//! 2. Every `OpFlags` has zero undefined bits.
//! 3. Every `FP32_COORD_REQUIRED` op's `FiveAxisNumericPolicy` strictly pins coordinate operands to FP32/FP64.

use synop_dtype::SurrogateKind;

use crate::descriptor::{
    CoreOpSlot, FeatureGateMask, OpColdMeta, OpDescriptor, OpDomainTag, OpFlags,
};
use crate::meta::{AdjointPolicy, ArgSpec, LayoutContract, MetaInferenceContext, ReturnSpec};
use crate::ops::{
    control, deformable, eltwise, event_driven, linalg, quant, ragged_embed, reduce, scan_sort,
    sparse_graph, spatial_index, spectral, temporal_scan, view,
};
use crate::policy::FiveAxisNumericPolicy;
use crate::OpSchemaError;

pub const CORE_SLOT_CAPACITY: usize = 0x0E00; // 14 core domains * 256 opcodes = 3,584 slots (7 KiB)

const EMPTY_ARGS: &[ArgSpec] = &[];
const EMPTY_RETS: &[ReturnSpec] = &[];

const fn cold(name: &'static str, qname: &'static str, doc: &'static str) -> OpColdMeta {
    OpColdMeta {
        name,
        qualified_name: qname,
        namespace: "core",
        doc,
        args: EMPTY_ARGS,
        returns: EMPTY_RETS,
        since_abi: 0x0001_0300,
        deprecated_abi: 0,
    }
}

macro_rules! def_op {
    (
        $ident:ident,
        code: $code:expr,
        domain: $domain:expr,
        in: $ain:expr,
        out: $aout:expr,
        flags: $flags:expr,
        gates: $gates:expr,
        layout: $layout:expr,
        adjoint: $adj:expr,
        infer: $infer:expr,
        policy: $pol:expr,
        name: $name:literal,
        qname: $qname:literal,
        doc: $doc:literal
    ) => {
        const $ident: OpDescriptor = {
            const COLD: OpColdMeta = cold($name, $qname, $doc);
            OpDescriptor {
                opcode: $code,
                domain: $domain,
                arity_in: $ain,
                arity_out: $aout,
                flags: $flags,
                feature_gates: $gates,
                layout: $layout,
                adjoint: $adj,
                infer_meta_fn: $infer,
                numeric_policy: $pol,
                cold: &COLD,
            }
        };
    };
}

// ---- Domain 1: ELTWISE (014) ----
def_op!(OP_UNARY, code: eltwise::opcodes::UNARY, domain: OpDomainTag::ELTWISE, in: 1, out: 1,
    flags: OpFlags::PURE.union(OpFlags::POINTWISE), gates: FeatureGateMask::OPS_CORE,
    layout: LayoutContract::AnyStrided, adjoint: AdjointPolicy::ElementwiseWirtinger,
    infer: eltwise::EltwiseMetaRule::infer_unary, policy: &FiveAxisNumericPolicy::STANDARD_MIXED,
    name: "unary", qname: "core::unary", doc: "Elementwise unary transformation.");
def_op!(OP_BINARY, code: eltwise::opcodes::BINARY, domain: OpDomainTag::ELTWISE, in: 2, out: 1,
    flags: OpFlags::PURE.union(OpFlags::POINTWISE), gates: FeatureGateMask::OPS_CORE,
    layout: LayoutContract::AnyStrided, adjoint: AdjointPolicy::ElementwiseWirtinger,
    infer: eltwise::EltwiseMetaRule::infer_binary, policy: &FiveAxisNumericPolicy::STANDARD_MIXED,
    name: "binary", qname: "core::binary", doc: "Broadcast elementwise binary operator.");
def_op!(OP_WHERE, code: eltwise::opcodes::TERNARY_WHERE, domain: OpDomainTag::ELTWISE, in: 3, out: 1,
    flags: OpFlags::PURE.union(OpFlags::POINTWISE), gates: FeatureGateMask::OPS_CORE,
    layout: LayoutContract::AnyStrided, adjoint: AdjointPolicy::ElementwiseWirtinger,
    infer: eltwise::EltwiseMetaRule::infer_where, policy: &FiveAxisNumericPolicy::STANDARD_MIXED,
    name: "where", qname: "core::where", doc: "Broadcast ternary select.");
def_op!(OP_COMPARE, code: eltwise::opcodes::COMPARE, domain: OpDomainTag::ELTWISE, in: 2, out: 1,
    flags: OpFlags::PURE.union(OpFlags::POINTWISE), gates: FeatureGateMask::OPS_CORE,
    layout: LayoutContract::AnyStrided, adjoint: AdjointPolicy::NonDifferentiable,
    infer: eltwise::EltwiseMetaRule::infer_compare, policy: &FiveAxisNumericPolicy::PRESERVE_EXACT,
    name: "compare", qname: "core::compare", doc: "Broadcast comparison yielding Bool.");
def_op!(OP_CAST, code: eltwise::opcodes::CAST, domain: OpDomainTag::ELTWISE, in: 1, out: 1,
    flags: OpFlags::PURE.union(OpFlags::POINTWISE), gates: FeatureGateMask::OPS_CORE,
    layout: LayoutContract::AnyStrided, adjoint: AdjointPolicy::LinearSelf,
    infer: eltwise::EltwiseMetaRule::infer_cast, policy: &FiveAxisNumericPolicy::PRESERVE_EXACT,
    name: "cast", qname: "core::cast", doc: "StorageFormat / ScalarDType cast.");
def_op!(OP_CLAMP, code: eltwise::opcodes::CLAMP, domain: OpDomainTag::ELTWISE, in: 1, out: 1,
    flags: OpFlags::PURE.union(OpFlags::POINTWISE), gates: FeatureGateMask::OPS_CORE,
    layout: LayoutContract::AnyStrided, adjoint: AdjointPolicy::ElementwiseWirtinger,
    infer: eltwise::EltwiseMetaRule::infer_unary, policy: &FiveAxisNumericPolicy::STANDARD_MIXED,
    name: "clamp", qname: "core::clamp", doc: "Elementwise min/max clamp.");
def_op!(OP_ACTIVATION, code: eltwise::opcodes::ACTIVATION, domain: OpDomainTag::ELTWISE, in: 1, out: 1,
    flags: OpFlags::PURE.union(OpFlags::POINTWISE), gates: FeatureGateMask::OPS_CORE,
    layout: LayoutContract::AnyStrided, adjoint: AdjointPolicy::ElementwiseWirtinger,
    infer: eltwise::EltwiseMetaRule::infer_unary, policy: &FiveAxisNumericPolicy::STANDARD_MIXED,
    name: "activation", qname: "core::activation", doc: "Fused nonlinear activation (ReLU/GELU/SiLU/SwiGLU).");
def_op!(OP_DROPOUT, code: eltwise::opcodes::DROPOUT_KEYED, domain: OpDomainTag::ELTWISE, in: 1, out: 2,
    flags: OpFlags::PURE.union(OpFlags::POINTWISE).union(OpFlags::PRNG_KEYED),
    gates: FeatureGateMask::OPS_CORE.union(FeatureGateMask::DTYPE_BITPACKED1),
    layout: LayoutContract::Contiguous, adjoint: AdjointPolicy::LinearSelf,
    infer: eltwise::EltwiseMetaRule::infer_dropout, policy: &FiveAxisNumericPolicy::STANDARD_MIXED,
    name: "dropout_keyed", qname: "core::dropout_keyed", doc: "Stateless Philox dropout emitting BitPacked1 mask.");

// ---- Domain 2: REDUCE (015) ----
def_op!(OP_REDUCE_SUM, code: reduce::opcodes::REDUCE_SUM, domain: OpDomainTag::REDUCE, in: 1, out: 1,
    flags: OpFlags::PURE.union(OpFlags::REDUCTION), gates: FeatureGateMask::OPS_CORE,
    layout: LayoutContract::Contiguous, adjoint: AdjointPolicy::LinearSelf,
    infer: reduce::ReduceMetaRule::infer_reduce, policy: &FiveAxisNumericPolicy::STRICT_FP32,
    name: "reduce_sum", qname: "core::reduce_sum", doc: "Multi-axis sum reduction.");
def_op!(OP_REDUCE_MEAN, code: reduce::opcodes::REDUCE_MEAN, domain: OpDomainTag::REDUCE, in: 1, out: 1,
    flags: OpFlags::PURE.union(OpFlags::REDUCTION), gates: FeatureGateMask::OPS_CORE,
    layout: LayoutContract::Contiguous, adjoint: AdjointPolicy::LinearSelf,
    infer: reduce::ReduceMetaRule::infer_reduce, policy: &FiveAxisNumericPolicy::STRICT_FP32,
    name: "reduce_mean", qname: "core::reduce_mean", doc: "Multi-axis mean reduction.");
def_op!(OP_REDUCE_MAX, code: reduce::opcodes::REDUCE_MAX, domain: OpDomainTag::REDUCE, in: 1, out: 1,
    flags: OpFlags::PURE.union(OpFlags::REDUCTION), gates: FeatureGateMask::OPS_CORE,
    layout: LayoutContract::Contiguous, adjoint: AdjointPolicy::AlgebraicVjp,
    infer: reduce::ReduceMetaRule::infer_reduce, policy: &FiveAxisNumericPolicy::PRESERVE_EXACT,
    name: "reduce_max", qname: "core::reduce_max", doc: "Multi-axis max reduction.");
def_op!(OP_ARGMAX, code: reduce::opcodes::ARGMAX, domain: OpDomainTag::REDUCE, in: 1, out: 1,
    flags: OpFlags::PURE.union(OpFlags::REDUCTION), gates: FeatureGateMask::OPS_CORE,
    layout: LayoutContract::Contiguous, adjoint: AdjointPolicy::NonDifferentiable,
    infer: reduce::ReduceMetaRule::infer_reduce, policy: &FiveAxisNumericPolicy::PRESERVE_EXACT,
    name: "argmax", qname: "core::argmax", doc: "Axis argmax yielding I64 indices.");
def_op!(OP_SOFTMAX, code: reduce::opcodes::SOFTMAX, domain: OpDomainTag::REDUCE, in: 1, out: 1,
    flags: OpFlags::PURE.union(OpFlags::REDUCTION).union(OpFlags::LAYOUT_CONTIGUOUS),
    gates: FeatureGateMask::OPS_CORE,
    layout: LayoutContract::Contiguous, adjoint: AdjointPolicy::AlgebraicVjp,
    infer: reduce::ReduceMetaRule::infer_softmax, policy: &FiveAxisNumericPolicy::STRICT_FP32,
    name: "softmax", qname: "core::softmax", doc: "Online numerically stable softmax.");
def_op!(OP_RMS_NORM, code: reduce::opcodes::RMS_NORM, domain: OpDomainTag::REDUCE, in: 2, out: 2,
    flags: OpFlags::PURE.union(OpFlags::REDUCTION).union(OpFlags::LAYOUT_CONTIGUOUS),
    gates: FeatureGateMask::OPS_CORE,
    layout: LayoutContract::Contiguous, adjoint: AdjointPolicy::AlgebraicVjp,
    infer: reduce::ReduceMetaRule::infer_norm, policy: &FiveAxisNumericPolicy::STRICT_FP32,
    name: "rms_norm", qname: "core::rms_norm", doc: "Root-mean-square normalization.");
def_op!(OP_LAYER_NORM, code: reduce::opcodes::LAYER_NORM, domain: OpDomainTag::REDUCE, in: 3, out: 2,
    flags: OpFlags::PURE.union(OpFlags::REDUCTION).union(OpFlags::LAYOUT_CONTIGUOUS),
    gates: FeatureGateMask::OPS_CORE,
    layout: LayoutContract::Contiguous, adjoint: AdjointPolicy::AlgebraicVjp,
    infer: reduce::ReduceMetaRule::infer_norm, policy: &FiveAxisNumericPolicy::STRICT_FP32,
    name: "layer_norm", qname: "core::layer_norm", doc: "Layer normalization with optional rstd.");

// ---- Domain 3: LINALG (016) ----
def_op!(OP_MATMUL, code: linalg::opcodes::MATMUL, domain: OpDomainTag::LINALG, in: 2, out: 1,
    flags: OpFlags::PURE.union(OpFlags::QUANT_FUSIBLE), gates: FeatureGateMask::OPS_LINALG,
    layout: LayoutContract::Contiguous, adjoint: AdjointPolicy::AlgebraicVjp,
    infer: linalg::LinalgMetaRule::infer_matmul, policy: &FiveAxisNumericPolicy::STANDARD_MIXED,
    name: "matmul", qname: "core::matmul", doc: "Batched dense matrix multiplication.");
def_op!(OP_CONV_ND, code: linalg::opcodes::CONV_ND, domain: OpDomainTag::LINALG, in: 2, out: 1,
    flags: OpFlags::PURE.union(OpFlags::CHANNEL_LAST_PREFERRED), gates: FeatureGateMask::OPS_LINALG,
    layout: LayoutContract::ChannelLast, adjoint: AdjointPolicy::AlgebraicVjp,
    infer: linalg::LinalgMetaRule::infer_conv_nd, policy: &FiveAxisNumericPolicy::STANDARD_MIXED,
    name: "conv_nd", qname: "core::conv_nd", doc: "1D/2D/3D grouped convolution.");
def_op!(OP_SDPA, code: linalg::opcodes::SDPA, domain: OpDomainTag::LINALG, in: 3, out: 2,
    flags: OpFlags::PURE.union(OpFlags::LAYOUT_CONTIGUOUS), gates: FeatureGateMask::OPS_SDPA,
    layout: LayoutContract::Contiguous, adjoint: AdjointPolicy::AlgebraicVjp,
    infer: linalg::LinalgMetaRule::infer_sdpa, policy: &FiveAxisNumericPolicy::STANDARD_MIXED,
    name: "sdpa", qname: "core::sdpa", doc: "Flash/Flex GQA scaled dot-product attention with ln LSE.");

// ---- Domain 4: QUANT (017) ----
def_op!(OP_QUANTIZE_BLOCK, code: quant::opcodes::QUANTIZE_BLOCK, domain: OpDomainTag::QUANT, in: 1, out: 1,
    flags: OpFlags::PURE.union(OpFlags::QUANT_FUSIBLE), gates: FeatureGateMask::DTYPE_QUANT_MXFP4,
    layout: LayoutContract::BlockAligned(32), adjoint: AdjointPolicy::Surrogate(SurrogateKind::SteIdentity),
    infer: quant::QuantOpMetaRule::infer_quantize_block, policy: &FiveAxisNumericPolicy::QUANT_MATMUL,
    name: "quantize_block", qname: "core::quantize_block", doc: "Block-wise quantize to MXFP4/FP8/GGUF.");
def_op!(OP_DEQUANTIZE, code: quant::opcodes::DEQUANTIZE, domain: OpDomainTag::QUANT, in: 1, out: 1,
    flags: OpFlags::PURE.union(OpFlags::QUANT_FUSIBLE), gates: FeatureGateMask::DTYPE_QUANT_MXFP4,
    layout: LayoutContract::Contiguous, adjoint: AdjointPolicy::LinearSelf,
    infer: quant::QuantOpMetaRule::infer_dequantize, policy: &FiveAxisNumericPolicy::QUANT_MATMUL,
    name: "dequantize", qname: "core::dequantize", doc: "Dequantize block-quantized tensor to dense float.");
def_op!(OP_SCALED_MATMUL, code: quant::opcodes::SCALED_MATMUL, domain: OpDomainTag::QUANT, in: 2, out: 1,
    flags: OpFlags::PURE.union(OpFlags::QUANT_FUSIBLE),
    gates: FeatureGateMask::OPS_LINALG.union(FeatureGateMask::DTYPE_FP8),
    layout: LayoutContract::Contiguous, adjoint: AdjointPolicy::AlgebraicVjp,
    infer: quant::QuantOpMetaRule::infer_scaled_matmul, policy: &FiveAxisNumericPolicy::QUANT_MATMUL,
    name: "scaled_matmul", qname: "core::scaled_matmul", doc: "FP8/MXFP4/GGUF scaled matmul (0x0201).");
def_op!(OP_GROUPED_MM, code: quant::opcodes::GROUPED_MM, domain: OpDomainTag::QUANT, in: 3, out: 1,
    flags: OpFlags::PURE.union(OpFlags::QUANT_FUSIBLE), gates: FeatureGateMask::OPS_LINALG,
    layout: LayoutContract::Contiguous, adjoint: AdjointPolicy::AlgebraicVjp,
    infer: quant::QuantOpMetaRule::infer_grouped_mm, policy: &FiveAxisNumericPolicy::QUANT_MATMUL,
    name: "grouped_mm", qname: "core::grouped_mm", doc: "MoE expert grouped matmul.");

// ---- Domain 5: CONTROL_COMM (018) ----
def_op!(OP_ALL_REDUCE, code: control::opcodes::ALL_REDUCE_START, domain: OpDomainTag::CONTROL_COMM, in: 1, out: 1,
    flags: OpFlags::LAYOUT_CONTIGUOUS, gates: FeatureGateMask::OPS_COMM,
    layout: LayoutContract::Contiguous, adjoint: AdjointPolicy::LinearSelf,
    infer: control::ControlCommMetaRule::infer_collective, policy: &FiveAxisNumericPolicy::PRESERVE_EXACT,
    name: "all_reduce_start", qname: "core::all_reduce_start", doc: "Async collective AllReduce start.");
def_op!(OP_ALL_GATHER, code: control::opcodes::ALL_GATHER_START, domain: OpDomainTag::CONTROL_COMM, in: 1, out: 1,
    flags: OpFlags::LAYOUT_CONTIGUOUS, gates: FeatureGateMask::OPS_COMM,
    layout: LayoutContract::Contiguous, adjoint: AdjointPolicy::LinearSelf,
    infer: control::ControlCommMetaRule::infer_collective, policy: &FiveAxisNumericPolicy::PRESERVE_EXACT,
    name: "all_gather_start", qname: "core::all_gather_start", doc: "Async collective AllGather start.");
def_op!(OP_REDUCE_SCATTER, code: control::opcodes::REDUCE_SCATTER_START, domain: OpDomainTag::CONTROL_COMM, in: 1, out: 1,
    flags: OpFlags::LAYOUT_CONTIGUOUS, gates: FeatureGateMask::OPS_COMM,
    layout: LayoutContract::Contiguous, adjoint: AdjointPolicy::LinearSelf,
    infer: control::ControlCommMetaRule::infer_collective, policy: &FiveAxisNumericPolicy::PRESERVE_EXACT,
    name: "reduce_scatter_start", qname: "core::reduce_scatter_start", doc: "Async collective ReduceScatter start.");

// ---- Domain 6: VIEW (019) ----
def_op!(OP_RESHAPE, code: view::opcodes::RESHAPE, domain: OpDomainTag::VIEW, in: 1, out: 1,
    flags: OpFlags::PURE.union(OpFlags::VIEW_META_ONLY), gates: FeatureGateMask::OPS_CORE,
    layout: LayoutContract::AnyStrided, adjoint: AdjointPolicy::LinearSelf,
    infer: view::ViewMetaRule::infer_reshape, policy: &FiveAxisNumericPolicy::PRESERVE_EXACT,
    name: "reshape", qname: "core::reshape", doc: "Zero-copy reshape with optional -1 inference.");
def_op!(OP_PERMUTE, code: view::opcodes::PERMUTE, domain: OpDomainTag::VIEW, in: 1, out: 1,
    flags: OpFlags::PURE.union(OpFlags::VIEW_META_ONLY), gates: FeatureGateMask::OPS_CORE,
    layout: LayoutContract::AnyStrided, adjoint: AdjointPolicy::LinearSelf,
    infer: view::ViewMetaRule::infer_permute, policy: &FiveAxisNumericPolicy::PRESERVE_EXACT,
    name: "permute", qname: "core::permute", doc: "Zero-copy axis permutation.");
def_op!(OP_SLICE, code: view::opcodes::SLICE, domain: OpDomainTag::VIEW, in: 1, out: 1,
    flags: OpFlags::PURE.union(OpFlags::VIEW_META_ONLY), gates: FeatureGateMask::OPS_CORE,
    layout: LayoutContract::AnyStrided, adjoint: AdjointPolicy::LinearSelf,
    infer: view::ViewMetaRule::infer_slice, policy: &FiveAxisNumericPolicy::PRESERVE_EXACT,
    name: "slice", qname: "core::slice", doc: "Zero-copy strided slice.");
def_op!(OP_NONZERO, code: view::opcodes::NONZERO, domain: OpDomainTag::VIEW, in: 1, out: 1,
    flags: OpFlags::PURE.union(OpFlags::DATA_DEP_SHAPE), gates: FeatureGateMask::OPS_CORE,
    layout: LayoutContract::Contiguous, adjoint: AdjointPolicy::NonDifferentiable,
    infer: view::ViewMetaRule::infer_nonzero, policy: &FiveAxisNumericPolicy::PRESERVE_EXACT,
    name: "nonzero", qname: "core::nonzero", doc: "Data-dependent nonzero indices emitting unbacked SymDim.");

// ---- Domain 7: SPARSE_GRAPH (020) ----
def_op!(OP_SPMM, code: sparse_graph::opcodes::SPMM, domain: OpDomainTag::SPARSE_GRAPH, in: 3, out: 1,
    flags: OpFlags::PURE.union(OpFlags::SPARSE_INVARIANT).union(OpFlags::IRREGULAR_GATHER),
    gates: FeatureGateMask::OPS_SPARSE_GRAPH,
    layout: LayoutContract::Contiguous, adjoint: AdjointPolicy::AlgebraicVjp,
    infer: sparse_graph::SparseGraphMetaRule::infer_spmm, policy: &FiveAxisNumericPolicy::STANDARD_MIXED,
    name: "spmm", qname: "core::spmm", doc: "Sparse-dense matrix multiplication / GNN aggregation.");
def_op!(OP_SDDMM, code: sparse_graph::opcodes::SDDMM, domain: OpDomainTag::SPARSE_GRAPH, in: 4, out: 1,
    flags: OpFlags::PURE.union(OpFlags::SPARSE_INVARIANT).union(OpFlags::IRREGULAR_GATHER),
    gates: FeatureGateMask::OPS_SPARSE_GRAPH,
    layout: LayoutContract::Contiguous, adjoint: AdjointPolicy::AlgebraicVjp,
    infer: sparse_graph::SparseGraphMetaRule::infer_sddmm, policy: &FiveAxisNumericPolicy::STANDARD_MIXED,
    name: "sddmm", qname: "core::sddmm", doc: "Sampled dense-dense matrix multiplication on graph edges.");

// ---- Domain 8: SPATIAL_INDEX (021) ----
def_op!(OP_KNN, code: spatial_index::opcodes::KNN, domain: OpDomainTag::SPATIAL_INDEX, in: 2, out: 2,
    flags: OpFlags::PURE.union(OpFlags::IRREGULAR_GATHER).union(OpFlags::FP32_COORD_REQUIRED),
    gates: FeatureGateMask::OPS_SPATIAL_INDEX,
    layout: LayoutContract::Contiguous, adjoint: AdjointPolicy::NonDifferentiable,
    infer: spatial_index::SpatialIndexMetaRule::infer_knn, policy: &FiveAxisNumericPolicy::SPATIAL_FP32_COORD,
    name: "knn", qname: "core::knn", doc: "K-nearest neighbors with FP32 coordinate guard.");

// ---- Domain 9: DEFORMABLE (022) ----
def_op!(OP_DEFORM_SAMPLE, code: deformable::opcodes::DEFORM_SAMPLE_AGGREGATE, domain: OpDomainTag::DEFORMABLE, in: 2, out: 1,
    flags: OpFlags::PURE.union(OpFlags::IRREGULAR_GATHER).union(OpFlags::FP32_COORD_REQUIRED).union(OpFlags::CHANNEL_LAST_PREFERRED),
    gates: FeatureGateMask::OPS_DEFORMABLE,
    layout: LayoutContract::ChannelLast, adjoint: AdjointPolicy::AlgebraicVjp,
    infer: deformable::DeformableMetaRule::infer_grid_sample, policy: &FiveAxisNumericPolicy::DEFORMABLE_FP32_COORD,
    name: "deform_sample_aggregate", qname: "core::deform_sample_aggregate", doc: "Deformable sampling with 0x0001_C001 flags.");
def_op!(OP_GRID_SAMPLE, code: deformable::opcodes::GRID_SAMPLE, domain: OpDomainTag::DEFORMABLE, in: 2, out: 1,
    flags: OpFlags::PURE.union(OpFlags::IRREGULAR_GATHER).union(OpFlags::FP32_COORD_REQUIRED).union(OpFlags::CHANNEL_LAST_PREFERRED),
    gates: FeatureGateMask::OPS_DEFORMABLE,
    layout: LayoutContract::ChannelLast, adjoint: AdjointPolicy::AlgebraicVjp,
    infer: deformable::DeformableMetaRule::infer_grid_sample, policy: &FiveAxisNumericPolicy::DEFORMABLE_FP32_COORD,
    name: "grid_sample", qname: "core::grid_sample", doc: "Bilinear/trilinear spatial grid sampling.");

// ---- Domain 10: EVENT_DRIVEN (023) ----
def_op!(OP_SPIKE_MATMUL, code: event_driven::opcodes::SPIKE_MATMUL, domain: OpDomainTag::EVENT_DRIVEN, in: 2, out: 1,
    flags: OpFlags::PURE.union(OpFlags::SPARSE_INVARIANT).union(OpFlags::ADD_ONLY_ACCUM),
    gates: FeatureGateMask::OPS_EVENT_DRIVEN.union(FeatureGateMask::DTYPE_BITPACKED1),
    layout: LayoutContract::Contiguous, adjoint: AdjointPolicy::Surrogate(SurrogateKind::ATan),
    infer: linalg::LinalgMetaRule::infer_matmul, policy: &FiveAxisNumericPolicy::QUANT_MATMUL,
    name: "spike_matmul", qname: "core::spike_matmul", doc: "Add-only event-driven spike matmul.");
def_op!(OP_HEAVISIDE, code: event_driven::opcodes::HEAVISIDE_SURROGATE, domain: OpDomainTag::EVENT_DRIVEN, in: 1, out: 1,
    flags: OpFlags::PURE.union(OpFlags::POINTWISE).union(OpFlags::SURROGATE_ADJOINT),
    gates: FeatureGateMask::OPS_EVENT_DRIVEN.union(FeatureGateMask::DTYPE_BITPACKED1),
    layout: LayoutContract::Contiguous, adjoint: AdjointPolicy::Surrogate(SurrogateKind::ATan),
    infer: event_driven::EventDrivenMetaRule::infer_heaviside, policy: &FiveAxisNumericPolicy::QUANT_MATMUL,
    name: "heaviside_surrogate", qname: "core::heaviside_surrogate", doc: "Heaviside spike emission with surrogate VJP.");
def_op!(OP_LIF_STEP, code: event_driven::opcodes::LIF_STEP, domain: OpDomainTag::EVENT_DRIVEN, in: 2, out: 2,
    flags: OpFlags::PURE.union(OpFlags::POINTWISE).union(OpFlags::SURROGATE_ADJOINT),
    gates: FeatureGateMask::OPS_EVENT_DRIVEN.union(FeatureGateMask::DTYPE_BITPACKED1),
    layout: LayoutContract::Contiguous, adjoint: AdjointPolicy::Surrogate(SurrogateKind::FastSigmoid),
    infer: event_driven::EventDrivenMetaRule::infer_lif_step, policy: &FiveAxisNumericPolicy::STANDARD_MIXED,
    name: "lif_step", qname: "core::lif_step", doc: "Leaky integrate-and-fire neuron step.");

// ---- Domain 11: SPECTRAL (024) ----
def_op!(OP_FFT_ND, code: spectral::opcodes::FFT_ND, domain: OpDomainTag::SPECTRAL, in: 1, out: 1,
    flags: OpFlags::PURE.union(OpFlags::LAYOUT_CONTIGUOUS),
    gates: FeatureGateMask::OPS_SPECTRAL.union(FeatureGateMask::DTYPE_COMPLEX),
    layout: LayoutContract::Contiguous, adjoint: AdjointPolicy::ElementwiseWirtinger,
    infer: spectral::SpectralMetaRule::infer_fft, policy: &FiveAxisNumericPolicy::SPECTRAL_COMPLEX,
    name: "fft_nd", qname: "core::fft_nd", doc: "N-D complex-to-complex FFT.");
def_op!(OP_RFFT_ND, code: spectral::opcodes::RFFT_ND, domain: OpDomainTag::SPECTRAL, in: 1, out: 1,
    flags: OpFlags::PURE.union(OpFlags::LAYOUT_CONTIGUOUS),
    gates: FeatureGateMask::OPS_SPECTRAL.union(FeatureGateMask::DTYPE_COMPLEX),
    layout: LayoutContract::Contiguous, adjoint: AdjointPolicy::ElementwiseWirtinger,
    infer: spectral::SpectralMetaRule::infer_fft, policy: &FiveAxisNumericPolicy::SPECTRAL_COMPLEX,
    name: "rfft_nd", qname: "core::rfft_nd", doc: "Real-to-complex half-spectrum FFT.");
def_op!(OP_IRFFT_ND, code: spectral::opcodes::IRFFT_ND, domain: OpDomainTag::SPECTRAL, in: 1, out: 1,
    flags: OpFlags::PURE.union(OpFlags::LAYOUT_CONTIGUOUS),
    gates: FeatureGateMask::OPS_SPECTRAL.union(FeatureGateMask::DTYPE_COMPLEX),
    layout: LayoutContract::Contiguous, adjoint: AdjointPolicy::ElementwiseWirtinger,
    infer: spectral::SpectralMetaRule::infer_fft, policy: &FiveAxisNumericPolicy::SPECTRAL_COMPLEX,
    name: "irfft_nd", qname: "core::irfft_nd", doc: "Inverse half-spectrum real FFT.");

// ---- Domain 12: TEMPORAL_SCAN (025) ----
def_op!(OP_SSD_CHUNK, code: temporal_scan::opcodes::SSD_CHUNK_SCAN, domain: OpDomainTag::TEMPORAL_SCAN, in: 5, out: 2,
    flags: OpFlags::PURE.union(OpFlags::LAYOUT_CONTIGUOUS), gates: FeatureGateMask::OPS_TEMPORAL_SCAN,
    layout: LayoutContract::Contiguous, adjoint: AdjointPolicy::AlgebraicVjp,
    infer: temporal_scan::TemporalScanMetaRule::infer_ssd_chunk, policy: &FiveAxisNumericPolicy::STRICT_FP32,
    name: "ssd_chunk_scan", qname: "core::ssd_chunk_scan", doc: "Mamba-2 state-space duality chunk scan.");

// ---- Domain 13: SCAN_SORT (026) ----
def_op!(OP_RADIX_SORT, code: scan_sort::opcodes::RADIX_SORT, domain: OpDomainTag::SCAN_SORT, in: 1, out: 2,
    flags: OpFlags::PURE.union(OpFlags::LAYOUT_CONTIGUOUS), gates: FeatureGateMask::OPS_SCAN_SORT,
    layout: LayoutContract::Contiguous, adjoint: AdjointPolicy::AlgebraicVjp,
    infer: scan_sort::ScanSortMetaRule::infer_sort, policy: &FiveAxisNumericPolicy::PRESERVE_EXACT,
    name: "radix_sort", qname: "core::radix_sort", doc: "Parallel stable radix sort.");
def_op!(OP_TOPK, code: scan_sort::opcodes::TOPK, domain: OpDomainTag::SCAN_SORT, in: 1, out: 2,
    flags: OpFlags::PURE.union(OpFlags::LAYOUT_CONTIGUOUS), gates: FeatureGateMask::OPS_SCAN_SORT,
    layout: LayoutContract::Contiguous, adjoint: AdjointPolicy::AlgebraicVjp,
    infer: scan_sort::ScanSortMetaRule::infer_topk, policy: &FiveAxisNumericPolicy::PRESERVE_EXACT,
    name: "topk", qname: "core::topk", doc: "Axis Top-K values and I64 indices.");
def_op!(OP_BOX_NMS, code: scan_sort::opcodes::BOX_NMS, domain: OpDomainTag::SCAN_SORT, in: 2, out: 1,
    flags: OpFlags::PURE.union(OpFlags::DATA_DEP_SHAPE), gates: FeatureGateMask::OPS_SCAN_SORT,
    layout: LayoutContract::Contiguous, adjoint: AdjointPolicy::NonDifferentiable,
    infer: scan_sort::ScanSortMetaRule::infer_box_nms, policy: &FiveAxisNumericPolicy::STRICT_FP32,
    name: "box_nms", qname: "core::box_nms", doc: "Non-maximum suppression yielding unbacked SymDim.");

// ---- Domain 14: RAGGED_EMBED (027) ----
def_op!(OP_EMBED_LOOKUP, code: ragged_embed::opcodes::EMBEDDING_LOOKUP, domain: OpDomainTag::RAGGED_EMBED, in: 2, out: 1,
    flags: OpFlags::PURE.union(OpFlags::IRREGULAR_GATHER), gates: FeatureGateMask::OPS_RAGGED_EMBED,
    layout: LayoutContract::Contiguous, adjoint: AdjointPolicy::AlgebraicVjp,
    infer: ragged_embed::RaggedEmbedMetaRule::infer_lookup, policy: &FiveAxisNumericPolicy::STANDARD_MIXED,
    name: "embedding_lookup", qname: "core::embedding_lookup", doc: "Dense embedding table gather.");
def_op!(OP_RAGGED_EMBED, code: ragged_embed::opcodes::RAGGED_EMBEDDING_BAG, domain: OpDomainTag::RAGGED_EMBED, in: 3, out: 1,
    flags: OpFlags::PURE.union(OpFlags::IRREGULAR_GATHER), gates: FeatureGateMask::OPS_RAGGED_EMBED,
    layout: LayoutContract::Contiguous, adjoint: AdjointPolicy::AlgebraicVjp,
    infer: ragged_embed::RaggedEmbedMetaRule::infer_ragged_bag, policy: &FiveAxisNumericPolicy::STANDARD_MIXED,
    name: "ragged_embedding_bag", qname: "core::ragged_embedding_bag", doc: "CSR-offset ragged embedding bag reduction.");
def_op!(OP_ENGRAM_LOOKUP, code: ragged_embed::opcodes::ENGRAM_MULTIHEAD_LOOKUP, domain: OpDomainTag::RAGGED_EMBED, in: 2, out: 1,
    flags: OpFlags::PURE.union(OpFlags::IRREGULAR_GATHER), gates: FeatureGateMask::OPS_RAGGED_EMBED,
    layout: LayoutContract::Contiguous, adjoint: AdjointPolicy::AlgebraicVjp,
    infer: ragged_embed::RaggedEmbedMetaRule::infer_engram_lookup, policy: &FiveAxisNumericPolicy::STANDARD_MIXED,
    name: "engram_multihead_lookup", qname: "core::engram_multihead_lookup", doc: "O(1) Multi-head N-gram conditional memory lookup.");

// ---- Frontier / DLM Core Extensions (within canonical 14 domains) ----
def_op!(OP_MSA2_SPARSE_ATTN, code: linalg::opcodes::MSA2_SPARSE_ATTN, domain: OpDomainTag::LINALG, in: 3, out: 2,
    flags: OpFlags::PURE.union(OpFlags::QUANT_FUSIBLE), gates: FeatureGateMask::OPS_LINALG,
    layout: LayoutContract::Contiguous, adjoint: AdjointPolicy::AlgebraicVjp,
    infer: linalg::LinalgMetaRule::infer_msa2_sparse_attn, policy: &FiveAxisNumericPolicy::STANDARD_MIXED,
    name: "msa2_sparse_attn", qname: "core::msa2_sparse_attn", doc: "Shared-KV rotary-free-value sparse attention.");
def_op!(OP_BLOCK_DIFFUSION_ATTN, code: linalg::opcodes::BLOCK_DIFFUSION_ATTN, domain: OpDomainTag::LINALG, in: 3, out: 2,
    flags: OpFlags::PURE.union(OpFlags::QUANT_FUSIBLE), gates: FeatureGateMask::OPS_LINALG,
    layout: LayoutContract::Contiguous, adjoint: AdjointPolicy::AlgebraicVjp,
    infer: linalg::LinalgMetaRule::infer_sdpa, policy: &FiveAxisNumericPolicy::STANDARD_MIXED,
    name: "block_diffusion_attn", qname: "core::block_diffusion_attn", doc: "Block-diffusion & hybrid prefix-causal/block-bidirectional attention (LLaDA/TiDAR/DiffusionGemma/DFlash).");
def_op!(OP_MHC_BRANCH_MIX, code: linalg::opcodes::MHC_BRANCH_MIX, domain: OpDomainTag::LINALG, in: 4, out: 1,
    flags: OpFlags::PURE, gates: FeatureGateMask::OPS_LINALG,
    layout: LayoutContract::Contiguous, adjoint: AdjointPolicy::AlgebraicVjp,
    infer: linalg::LinalgMetaRule::infer_mhc_branch_mix, policy: &FiveAxisNumericPolicy::STANDARD_MIXED,
    name: "mhc_branch_mix", qname: "core::mhc_branch_mix", doc: "Birkhoff/Helmert doubly-stochastic multi-branch residual mixing.");
def_op!(OP_MOE_TOPK_PERMUTE, code: view::opcodes::MOE_TOPK_PERMUTE, domain: OpDomainTag::VIEW, in: 2, out: 1,
    flags: OpFlags::PURE.union(OpFlags::IRREGULAR_GATHER), gates: FeatureGateMask::OPS_CORE,
    layout: LayoutContract::Contiguous, adjoint: AdjointPolicy::LinearSelf,
    infer: view::ViewMetaRule::infer_moe_permute, policy: &FiveAxisNumericPolicy::PRESERVE_EXACT,
    name: "moe_topk_permute", qname: "core::moe_topk_permute", doc: "Dropless MoE token permute to expert-contiguous buffer.");
def_op!(OP_MOE_UNPERMUTE_COMBINE, code: view::opcodes::MOE_UNPERMUTE_COMBINE, domain: OpDomainTag::VIEW, in: 3, out: 1,
    flags: OpFlags::PURE.union(OpFlags::IRREGULAR_GATHER), gates: FeatureGateMask::OPS_CORE,
    layout: LayoutContract::Contiguous, adjoint: AdjointPolicy::AlgebraicVjp,
    infer: view::ViewMetaRule::infer_moe_unpermute_combine, policy: &FiveAxisNumericPolicy::STANDARD_MIXED,
    name: "moe_unpermute_combine", qname: "core::moe_unpermute_combine", doc: "Weighted MoE token unpermute-combine.");
def_op!(OP_DLM_REMASK_STEP, code: scan_sort::opcodes::DLM_REMASK_STEP, domain: OpDomainTag::SCAN_SORT, in: 2, out: 2,
    flags: OpFlags::PURE.union(OpFlags::PRNG_KEYED), gates: FeatureGateMask::OPS_SCAN_SORT,
    layout: LayoutContract::Contiguous, adjoint: AdjointPolicy::NonDifferentiable,
    infer: scan_sort::ScanSortMetaRule::infer_dlm_remask_step, policy: &FiveAxisNumericPolicy::STRICT_FP32,
    name: "dlm_remask_step", qname: "core::dlm_remask_step", doc: "Discrete diffusion stateless Philox unmask/remask step.");

// ---- Extended Special-Domain Ops (AELIF, Audio/RNN-T, RoIAlign, 3DGS, Instant-NGP NeRF) ----
def_op!(OP_AELIF_STEP, code: event_driven::opcodes::AELIF_STEP, domain: OpDomainTag::EVENT_DRIVEN, in: 3, out: 4,
    flags: OpFlags::PURE.union(OpFlags::SURROGATE_ADJOINT), gates: FeatureGateMask::OPS_EVENT_DRIVEN,
    layout: LayoutContract::Contiguous, adjoint: AdjointPolicy::Surrogate(SurrogateKind::ATan),
    infer: event_driven::EventDrivenMetaRule::infer_aelif_step, policy: &FiveAxisNumericPolicy::STRICT_FP32,
    name: "aelif_step", qname: "core::aelif_step", doc: "Brette-Gerstner Adaptive Exponential LIF (AdEx) step with coupled (V, w) adaptation.");
def_op!(OP_STFT, code: spectral::opcodes::STFT, domain: OpDomainTag::SPECTRAL, in: 1, out: 1,
    flags: OpFlags::PURE.union(OpFlags::LAYOUT_CONTIGUOUS), gates: FeatureGateMask::OPS_SPECTRAL,
    layout: LayoutContract::Contiguous, adjoint: AdjointPolicy::ElementwiseWirtinger,
    infer: spectral::SpectralMetaRule::infer_audio_spectral, policy: &FiveAxisNumericPolicy::SPECTRAL_COMPLEX,
    name: "stft", qname: "core::stft", doc: "Short-Time Fourier Transform with Hann/Hamming/Blackman window.");
def_op!(OP_FNO_SPECTRAL_CONV, code: spectral::opcodes::FNO_SPECTRAL_CONV, domain: OpDomainTag::SPECTRAL, in: 2, out: 1,
    flags: OpFlags::PURE.union(OpFlags::LAYOUT_CONTIGUOUS), gates: FeatureGateMask::OPS_SPECTRAL,
    layout: LayoutContract::Contiguous, adjoint: AdjointPolicy::ElementwiseWirtinger,
    infer: spectral::SpectralMetaRule::infer_fno_spectral_conv, policy: &FiveAxisNumericPolicy::SPECTRAL_COMPLEX,
    name: "fno_spectral_conv", qname: "core::fno_spectral_conv", doc: "2D Fourier Neural Operator mode-truncated spectral convolution.");
def_op!(OP_MFCC_EXTRACT, code: spectral::opcodes::MFCC_EXTRACT, domain: OpDomainTag::SPECTRAL, in: 1, out: 1,
    flags: OpFlags::PURE.union(OpFlags::LAYOUT_CONTIGUOUS), gates: FeatureGateMask::OPS_SPECTRAL,
    layout: LayoutContract::Contiguous, adjoint: AdjointPolicy::NonDifferentiable,
    infer: spectral::SpectralMetaRule::infer_audio_spectral, policy: &FiveAxisNumericPolicy::STRICT_FP32,
    name: "mfcc_extract", qname: "core::mfcc_extract", doc: "torchaudio-parity Slaney/HTK Mel + dB + orthonormal DCT-II MFCC extraction.");
def_op!(OP_GRIFFIN_LIM, code: spectral::opcodes::GRIFFIN_LIM, domain: OpDomainTag::SPECTRAL, in: 1, out: 1,
    flags: OpFlags::PURE.union(OpFlags::PRNG_KEYED), gates: FeatureGateMask::OPS_SPECTRAL,
    layout: LayoutContract::Contiguous, adjoint: AdjointPolicy::NonDifferentiable,
    infer: spectral::SpectralMetaRule::infer_audio_spectral, policy: &FiveAxisNumericPolicy::STRICT_FP32,
    name: "griffin_lim", qname: "core::griffin_lim", doc: "Momentum Griffin-Lim iterative spectrogram phase reconstruction.");
def_op!(OP_RNNT_LOSS, code: temporal_scan::opcodes::RNNT_LOSS, domain: OpDomainTag::TEMPORAL_SCAN, in: 4, out: 2,
    flags: OpFlags::PURE.union(OpFlags::LAYOUT_CONTIGUOUS), gates: FeatureGateMask::OPS_TEMPORAL_SCAN,
    layout: LayoutContract::Contiguous, adjoint: AdjointPolicy::AlgebraicVjp,
    infer: temporal_scan::TemporalScanMetaRule::infer_rnnt_loss, policy: &FiveAxisNumericPolicy::STRICT_FP32,
    name: "rnnt_loss", qname: "core::rnnt_loss", doc: "Warp-RNNT 2D log-semiring forward-backward lattice loss & exact logit gradients.");
def_op!(OP_ROI_ALIGN_2D, code: deformable::opcodes::ROI_ALIGN_2D, domain: OpDomainTag::DEFORMABLE, in: 2, out: 1,
    flags: OpFlags::PURE.union(OpFlags::IRREGULAR_GATHER).union(OpFlags::FP32_COORD_REQUIRED),
    gates: FeatureGateMask::OPS_DEFORMABLE,
    layout: LayoutContract::Contiguous, adjoint: AdjointPolicy::AlgebraicVjp,
    infer: deformable::DeformableMetaRule::infer_roi_align_2d, policy: &FiveAxisNumericPolicy::DEFORMABLE_FP32_COORD,
    name: "roi_align_2d", qname: "core::roi_align_2d", doc: "torchvision.ops.roi_align bilinear sub-pixel RoI pooling with FP32 coordinate pin.");
def_op!(OP_GAUSSIAN_SPLAT_RASTERIZE, code: spatial_index::opcodes::GAUSSIAN_SPLAT_RASTERIZE, domain: OpDomainTag::SPATIAL_INDEX, in: 4, out: 2,
    flags: OpFlags::PURE.union(OpFlags::IRREGULAR_GATHER).union(OpFlags::FP32_COORD_REQUIRED),
    gates: FeatureGateMask::OPS_SPATIAL_INDEX,
    layout: LayoutContract::Contiguous, adjoint: AdjointPolicy::AlgebraicVjp,
    infer: spatial_index::SpatialIndexMetaRule::infer_gaussian_splat_rasterize, policy: &FiveAxisNumericPolicy::SPATIAL_FP32_COORD,
    name: "gaussian_splat_rasterize", qname: "core::gaussian_splat_rasterize", doc: "3D Gaussian Splatting front-to-back alpha-compositing rasterizer (FP32 coords).");
def_op!(OP_HASH_GRID_ENCODE, code: spatial_index::opcodes::HASH_GRID_ENCODE, domain: OpDomainTag::SPATIAL_INDEX, in: 2, out: 1,
    flags: OpFlags::PURE.union(OpFlags::IRREGULAR_GATHER).union(OpFlags::FP32_COORD_REQUIRED),
    gates: FeatureGateMask::OPS_SPATIAL_INDEX,
    layout: LayoutContract::Contiguous, adjoint: AdjointPolicy::AlgebraicVjp,
    infer: spatial_index::SpatialIndexMetaRule::infer_hash_grid_encode, policy: &FiveAxisNumericPolicy::SPATIAL_FP32_COORD,
    name: "hash_grid_encode", qname: "core::hash_grid_encode", doc: "Instant-NGP multi-resolution spatial prime XOR hash grid trilinear encoding.");
def_op!(OP_NERF_VOLUME_RENDER, code: spatial_index::opcodes::NERF_VOLUME_RENDER, domain: OpDomainTag::SPATIAL_INDEX, in: 4, out: 2,
    flags: OpFlags::PURE.union(OpFlags::FP32_COORD_REQUIRED),
    gates: FeatureGateMask::OPS_SPATIAL_INDEX,
    layout: LayoutContract::Contiguous, adjoint: AdjointPolicy::AlgebraicVjp,
    infer: spatial_index::SpatialIndexMetaRule::infer_nerf_volume_render, policy: &FiveAxisNumericPolicy::SPATIAL_FP32_COORD,
    name: "nerf_volume_render", qname: "core::nerf_volume_render", doc: "NeRF volumetric emission-absorption quadrature rendering.");

const ALL_CORE_OPS: [OpDescriptor; 63] = [
    OP_UNARY,
    OP_BINARY,
    OP_WHERE,
    OP_COMPARE,
    OP_CAST,
    OP_CLAMP,
    OP_ACTIVATION,
    OP_DROPOUT,
    OP_REDUCE_SUM,
    OP_REDUCE_MEAN,
    OP_REDUCE_MAX,
    OP_ARGMAX,
    OP_SOFTMAX,
    OP_RMS_NORM,
    OP_LAYER_NORM,
    OP_MATMUL,
    OP_CONV_ND,
    OP_SDPA,
    OP_MSA2_SPARSE_ATTN,
    OP_BLOCK_DIFFUSION_ATTN,
    OP_MHC_BRANCH_MIX,
    OP_QUANTIZE_BLOCK,
    OP_DEQUANTIZE,
    OP_SCALED_MATMUL,
    OP_GROUPED_MM,
    OP_ALL_REDUCE,
    OP_ALL_GATHER,
    OP_REDUCE_SCATTER,
    OP_RESHAPE,
    OP_PERMUTE,
    OP_SLICE,
    OP_NONZERO,
    OP_MOE_TOPK_PERMUTE,
    OP_MOE_UNPERMUTE_COMBINE,
    OP_SPMM,
    OP_SDDMM,
    OP_KNN,
    OP_DEFORM_SAMPLE,
    OP_GRID_SAMPLE,
    OP_SPIKE_MATMUL,
    OP_HEAVISIDE,
    OP_LIF_STEP,
    OP_FFT_ND,
    OP_RFFT_ND,
    OP_IRFFT_ND,
    OP_SSD_CHUNK,
    OP_RADIX_SORT,
    OP_TOPK,
    OP_BOX_NMS,
    OP_DLM_REMASK_STEP,
    OP_EMBED_LOOKUP,
    OP_RAGGED_EMBED,
    OP_ENGRAM_LOOKUP,
    OP_AELIF_STEP,
    OP_STFT,
    OP_FNO_SPECTRAL_CONV,
    OP_MFCC_EXTRACT,
    OP_GRIFFIN_LIM,
    OP_RNNT_LOSS,
    OP_ROI_ALIGN_2D,
    OP_GAUSSIAN_SPLAT_RASTERIZE,
    OP_HASH_GRID_ENCODE,
    OP_NERF_VOLUME_RENDER,
];

pub const TOTAL_DEFINED_CORE_OPS: u16 = ALL_CORE_OPS.len() as u16;
pub static CORE_OP_TABLE: &[OpDescriptor] = &ALL_CORE_OPS;

const fn build_core_op_slots() -> [CoreOpSlot; CORE_SLOT_CAPACITY] {
    let mut slots = [CoreOpSlot::PRUNED; CORE_SLOT_CAPACITY];
    let enabled = FeatureGateMask::current_build();
    let mut i = 0;
    while i < ALL_CORE_OPS.len() {
        let op = &ALL_CORE_OPS[i];
        assert!(op.opcode.is_core(), "core op has non-core OpCode");
        assert!(!op.flags.has_unknown_bits(), "core op has unknown OpFlags bits");
        op.numeric_policy.assert_valid_for_flags(op.flags);
        let expected_domain = op.opcode.core_domain();
        assert!(expected_domain.is_some(), "OpCode outside 14-domain band");
        let Some(dom) = expected_domain else {
            unreachable!()
        };
        assert!(dom.raw() == op.domain.raw(), "OpCode hex band disagrees with OpDomainTag");

        let idx = op.opcode.raw() as usize;
        assert!(idx < CORE_SLOT_CAPACITY, "OpCode exceeds CORE_SLOT_CAPACITY");
        assert!(!slots[idx].is_enabled(), "duplicate OpCode in CORE_OP_TABLE");

        if op.feature_gates.is_satisfied_by(enabled) {
            slots[idx] = CoreOpSlot(i as u16);
        }
        i += 1;
    }
    slots
}

static CORE_OP_SLOTS_ARRAY: [CoreOpSlot; CORE_SLOT_CAPACITY] = build_core_op_slots();
pub static CORE_OP_SLOTS: &[CoreOpSlot] = &CORE_OP_SLOTS_ARRAY;

/// Helper that looks up `ctx.opcode` in the pinned `.rodata` table and runs its `infer_meta_fn`.
pub fn infer_core_op_meta(ctx: &mut MetaInferenceContext<'_>) -> Result<(), OpSchemaError> {
    let table = crate::descriptor::CoreOpTableView::pin_core_op_table();
    let desc = table.get_by_opcode(ctx.opcode)?;
    desc.infer_meta(ctx)
}
