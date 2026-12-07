//! Module `020`: Sparse Linear Algebra, Graph Message Passing (SpMM/SDDMM), Implicit Sparse Conv,
//! and Equivariant Segmented Tensor Product (`IrrepLSpec`, `SegmentedTpAttrs`).

use crate::descriptor::{FeatureGateMask, OpCode, OpFlags, OpSchemaError};
use crate::meta::{
    AdjointPolicy, LayoutContract, MetaInferenceContext, OpMeta, TensorMetaSpec, TensorShapeSpec,
};
use crate::policy::FiveAxisNumericPolicy;

/// Domain 7 (`SPARSE_GRAPH`: `0x0600..=0x06FF`) canonical opcodes.
pub mod opcodes {
    use crate::descriptor::OpCode;
    pub const SPMM: OpCode = OpCode(0x0600);
    pub const SDDMM: OpCode = OpCode(0x0601);
    pub const IMPLICIT_SPARSE_CONV: OpCode = OpCode(0x0602);
    pub const SEGMENTED_TP: OpCode = OpCode(0x0603);
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum SparseGraphOpKind {
    SpMm = 0,
    Sddmm = 1,
    ImplicitSparseConv = 2,
    SegmentedTp = 3,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum SparseFormatKind {
    Csr = 0,
    Csc = 1,
    Coo = 2,
    Bsr = 3,
    SemiStructured24 = 4,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum GraphReduceOp {
    Sum = 0,
    Mean = 1,
    Max = 2,
    Min = 3,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum EdgeCombineFn {
    CopySrc = 0,
    MulEdge = 1,
    AddEdge = 2,
    Dot = 3,
}

/// Degree-distribution warp/block dispatch hint (`020` formal enum).
#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum DegreeDispatchHint {
    Auto = 0,
    RowBalanced = 1,
    MergePath = 2,
    WarpPerNode = 3,
    HybridPowerLaw = 4,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct SpMmAttrs {
    pub format: SparseFormatKind,
    pub reduce: GraphReduceOp,
    pub edge_fn: EdgeCombineFn,
    pub dispatch_hint: DegreeDispatchHint,
    pub block_r: u16,
    pub block_c: u16,
    pub num_nodes: u32,
    pub _pad: u32,
}
const _: () = assert!(core::mem::size_of::<SpMmAttrs>() == 16);

#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct SddmmAttrs {
    pub format: SparseFormatKind,
    pub edge_fn: EdgeCombineFn,
    pub _pad: [u8; 6],
}
const _: () = assert!(core::mem::size_of::<SddmmAttrs>() == 8);

#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct ImplicitSparseConvAttrs {
    pub spatial_dims: u8,
    pub subm_only: bool,
    pub _pad0: [u8; 2],
    pub kernel_size: [u16; 3],
    pub stride: [u16; 3],
}
const _: () = assert!(core::mem::size_of::<ImplicitSparseConvAttrs>() == 16);

#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct IrrepLSpec {
    pub l: u8,
    pub parity: i8,
    pub multiplicity: u16,
}
const _: () = assert!(core::mem::size_of::<IrrepLSpec>() == 4);

#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct SegmentedTpAttrs {
    pub lhs_irreps: [IrrepLSpec; 8],
    pub rhs_irreps: [IrrepLSpec; 8],
    pub out_irreps: [IrrepLSpec; 8],
    pub num_lhs: u8,
    pub num_rhs: u8,
    pub num_out: u8,
    pub normalized: bool,
    pub path_count: u32,
}
const _: () = assert!(core::mem::size_of::<SegmentedTpAttrs>() == 104);

pub struct SparseGraphMetaRule;

impl SparseGraphMetaRule {
    /// SpMM: `row_ptr[M+1]`, `col_idx[NNZ]`, `node_feat[N, F]` -> `out[M, F]`.
    pub fn infer_spmm(ctx: &mut MetaInferenceContext<'_>) -> Result<(), OpSchemaError> {
        let row_ptr = *ctx.input(0)?;
        let _col_idx = *ctx.input(1)?;
        let feat = *ctx.input(2)?;
        if row_ptr.shape.rank() != 1 || feat.shape.rank() != 2 {
            return Err(OpSchemaError::ShapeRankMismatch {
                expected: 2,
                actual: feat.shape.rank(),
            });
        }
        let m = ctx
            .resolver
            .sub(row_ptr.shape.dims[0], crate::handles::SymDim::ONE)?;
        let out_shape = TensorShapeSpec::from_slice(&[m, feat.shape.dims[1]])?;
        ctx.push_output(TensorMetaSpec::new(
            out_shape,
            feat.format,
            LayoutContract::Contiguous,
        ))
    }

    /// SDDMM: `row_idx[NNZ]`, `col_idx[NNZ]`, `lhs[M, D]`, `rhs[N, D]` -> `edge_out[NNZ]`.
    pub fn infer_sddmm(ctx: &mut MetaInferenceContext<'_>) -> Result<(), OpSchemaError> {
        let row_idx = *ctx.input(0)?;
        let col_idx = *ctx.input(1)?;
        let lhs = *ctx.input(2)?;
        let rhs = *ctx.input(3)?;
        let nnz = ctx
            .resolver
            .guard_equal(row_idx.shape.dims[0], col_idx.shape.dims[0])?;
        let _d = ctx
            .resolver
            .guard_equal(lhs.shape.dims[1], rhs.shape.dims[1])?;
        let out_shape = TensorShapeSpec::from_slice(&[nnz])?;
        ctx.push_output(TensorMetaSpec::new(
            out_shape,
            lhs.format,
            LayoutContract::Contiguous,
        ))
    }
}

impl OpMeta for SparseGraphMetaRule {
    type Precomputed = ();
    const OPCODE: OpCode = opcodes::SPMM;
    const FLAGS: OpFlags = OpFlags::PURE
        .union(OpFlags::SPARSE_INVARIANT)
        .union(OpFlags::IRREGULAR_GATHER);
    const LAYOUT: LayoutContract = LayoutContract::Contiguous;
    const ADJOINT: AdjointPolicy = AdjointPolicy::AlgebraicVjp;
    const NUMERIC_POLICY: &'static FiveAxisNumericPolicy = &FiveAxisNumericPolicy::STANDARD_MIXED;
    const FEATURE_GATES: FeatureGateMask = FeatureGateMask::OPS_SPARSE_GRAPH;

    fn infer_meta(ctx: &mut MetaInferenceContext<'_>) -> Result<(), OpSchemaError> {
        match ctx.opcode {
            opcodes::SDDMM => Self::infer_sddmm(ctx),
            _ => Self::infer_spmm(ctx),
        }
    }
}
