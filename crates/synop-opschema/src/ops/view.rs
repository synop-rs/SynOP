//! Module `019`: Zero-copy Views (`Reshape`, `Permute`, `Slice`, `Broadcast`), `Pad`,
//! and Data-Dependent Indexing (`NonZero`, `Gather`, `Scatter`).

use synop_dtype::ScalarDType;

use crate::descriptor::{FeatureGateMask, OpCode, OpFlags, OpSchemaError};
use crate::handles::SymDim;
use crate::meta::{
    AdjointPolicy, LayoutContract, MetaInferenceContext, OpMeta, TensorMetaSpec, TensorShapeSpec,
};
use crate::policy::FiveAxisNumericPolicy;

/// Domain 6 (`VIEW`: `0x0500..=0x05FF`) canonical opcodes.
pub mod opcodes {
    use crate::descriptor::OpCode;
    pub const RESHAPE: OpCode = OpCode(0x0500);
    pub const PERMUTE: OpCode = OpCode(0x0501);
    pub const SLICE: OpCode = OpCode(0x0502);
    pub const BROADCAST_TO: OpCode = OpCode(0x0503);
    pub const PAD: OpCode = OpCode(0x0504);
    pub const GATHER: OpCode = OpCode(0x0505);
    pub const SCATTER: OpCode = OpCode(0x0506);
    pub const NONZERO: OpCode = OpCode(0x0507);
    pub const MOE_TOPK_PERMUTE: OpCode = OpCode(0x0508);
    pub const MOE_UNPERMUTE_COMBINE: OpCode = OpCode(0x0509);
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum ViewOpKind {
    Reshape = 0,
    Permute = 1,
    Slice = 2,
    Expand = 3,
    Squeeze = 4,
    Unsqueeze = 5,
    AsStrided = 6,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum SliceFallbackPolicy {
    ZeroCopyView = 0,
    MaterializeOnNonContig = 1,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct SliceRangeSpec {
    pub start: i64,
    pub end: i64,
    pub step: i64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct SliceAttrs {
    pub axis: i8,
    pub range: SliceRangeSpec,
    pub fallback: SliceFallbackPolicy,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct PermuteAttrs {
    pub perm: [u8; 8],
    pub rank: u8,
    pub _pad: [u8; 7],
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum PadMode {
    Constant = 0,
    Reflect = 1,
    Replicate = 2,
    Circular = 3,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PadAttrs {
    pub mode: PadMode,
    pub pad_before: [u32; 4],
    pub pad_after: [u32; 4],
    pub value: f64,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum IndexOpKind {
    Gather = 0,
    IndexSelect = 1,
    ScatterAdd = 2,
    NonZero = 3,
    MaskedSelect = 4,
}

pub struct ViewMetaRule;

impl ViewMetaRule {
    /// Reshape supporting single `-1` inferred dimension with exact numel validation.
    pub fn infer_reshape(ctx: &mut MetaInferenceContext<'_>) -> Result<(), OpSchemaError> {
        let x = *ctx.input(0)?;
        let target = ctx.attr_int_list("shape")?;
        if target.len() > TensorShapeSpec::MAX_RANK as usize {
            return Err(OpSchemaError::RankExceeded {
                rank: target.len(),
                max_rank: TensorShapeSpec::MAX_RANK,
            });
        }
        let mut neg_idx: Option<usize> = None;
        let mut known_prod: u64 = 1;
        let mut out_dims = [SymDim::ZERO; 8];
        for (i, &v) in target.iter().enumerate() {
            if v == -1 {
                if neg_idx.is_some() {
                    return Err(OpSchemaError::InvalidAttributeValue { name: "shape" });
                }
                neg_idx = Some(i);
            } else if v < 0 {
                return Err(OpSchemaError::NegativeConcreteDim(v));
            } else {
                out_dims[i] = SymDim::concrete(v)?;
                known_prod = known_prod
                    .checked_mul(v as u64)
                    .ok_or(OpSchemaError::SymDimOverflow)?;
            }
        }
        if let Some(total) = x.shape.checked_concrete_numel() {
            if let Some(ni) = neg_idx {
                if known_prod == 0 || total % known_prod != 0 {
                    return Err(OpSchemaError::InvalidAttributeValue { name: "shape" });
                }
                out_dims[ni] = SymDim::concrete((total / known_prod) as i64)?;
            } else if total != known_prod {
                return Err(OpSchemaError::InvalidAttributeValue { name: "shape" });
            }
        } else if let Some(ni) = neg_idx {
            out_dims[ni] = ctx.resolver.fresh_unbacked(0, None);
        }
        let out_shape = TensorShapeSpec::from_slice(&out_dims[..target.len()])?;
        ctx.push_output(TensorMetaSpec::new(
            out_shape,
            x.format,
            LayoutContract::AnyStrided,
        ))
    }

    pub fn infer_permute(ctx: &mut MetaInferenceContext<'_>) -> Result<(), OpSchemaError> {
        let x = *ctx.input(0)?;
        let perm = ctx.attr_int_list("perm")?;
        let rank = x.shape.rank() as usize;
        if perm.len() != rank {
            return Err(OpSchemaError::ShapeRankMismatch {
                expected: x.shape.rank(),
                actual: perm.len() as u8,
            });
        }
        let mut seen = [false; 8];
        let mut out_dims = [SymDim::ZERO; 8];
        for (i, &p) in perm.iter().enumerate() {
            let ax = x.shape.normalize_axis(p as i32)?;
            if seen[ax] {
                return Err(OpSchemaError::InvalidAttributeValue { name: "perm" });
            }
            seen[ax] = true;
            out_dims[i] = x.shape.dims[ax];
        }
        let out_shape = TensorShapeSpec::from_slice(&out_dims[..rank])?;
        ctx.push_output(TensorMetaSpec::new(
            out_shape,
            x.format,
            LayoutContract::AnyStrided,
        ))
    }

    pub fn infer_slice(ctx: &mut MetaInferenceContext<'_>) -> Result<(), OpSchemaError> {
        let x = *ctx.input(0)?;
        let ax = x.shape.normalize_axis(ctx.attr_i64("axis")? as i32)?;
        let start = ctx.attr_i64("start")?;
        let end = ctx.attr_i64("end")?;
        let step = ctx.attr_i64_or("step", 1)?;
        if step <= 0 {
            return Err(OpSchemaError::InvalidAttributeValue { name: "step" });
        }
        let mut dims = x.shape.dims;
        if let Some(d) = dims[ax].as_concrete() {
            let s = if start < 0 { (d + start).max(0) } else { start.min(d) };
            let e = if end < 0 { (d + end).max(0) } else { end.min(d) };
            let len = if e <= s { 0 } else { (e - s + step - 1) / step };
            dims[ax] = SymDim::concrete(len)?;
        } else {
            dims[ax] = ctx.resolver.fresh_unbacked(0, None);
        }
        let out_shape = TensorShapeSpec::from_slice(&dims[..x.shape.rank() as usize])?;
        ctx.push_output(TensorMetaSpec::new(
            out_shape,
            x.format,
            LayoutContract::AnyStrided,
        ))
    }

    /// Data-dependent shape `NonZero(x) -> [u_k, rank(x)]` (`I64` indices, unbacked symbol `u_k`).
    pub fn infer_nonzero(ctx: &mut MetaInferenceContext<'_>) -> Result<(), OpSchemaError> {
        let x = *ctx.input(0)?;
        let max_nnz = x.shape.checked_concrete_numel().map(|v| v as i64);
        let u_k = ctx.resolver.fresh_unbacked(0, max_nnz);
        let out_shape = TensorShapeSpec::from_slice(&[u_k, SymDim::concrete(x.shape.rank() as i64)?])?;
        ctx.push_output(TensorMetaSpec::dense(
            out_shape,
            ScalarDType::I64,
            LayoutContract::Contiguous,
        ))
    }

    /// Dropless MoE token permute: `x[T, D]`, `packed_src_tokens[M]` -> `permuted[M, D]`.
    pub fn infer_moe_permute(ctx: &mut MetaInferenceContext<'_>) -> Result<(), OpSchemaError> {
        let x = *ctx.input(0)?;
        let idx = *ctx.input(1)?;
        if x.shape.rank() != 2 || idx.shape.rank() != 1 {
            return Err(OpSchemaError::ShapeRankMismatch {
                expected: 2,
                actual: x.shape.rank(),
            });
        }
        let out_shape = TensorShapeSpec::from_slice(&[idx.shape.dims[0], x.shape.dims[1]])?;
        ctx.push_output(TensorMetaSpec::new(
            out_shape,
            x.format,
            LayoutContract::Contiguous,
        ))
    }

    /// Weighted MoE token unpermute-combine: `expert_out[M, D]`, `packed_src_tokens[M]`, `weights[M]` -> `out[num_tokens, D]`.
    pub fn infer_moe_unpermute_combine(
        ctx: &mut MetaInferenceContext<'_>,
    ) -> Result<(), OpSchemaError> {
        let y = *ctx.input(0)?;
        let idx = *ctx.input(1)?;
        let w = *ctx.input(2)?;
        if y.shape.rank() != 2 || idx.shape.rank() != 1 || w.shape.rank() != 1 {
            return Err(OpSchemaError::ShapeRankMismatch {
                expected: 2,
                actual: y.shape.rank(),
            });
        }
        let _m = ctx.resolver.guard_equal(y.shape.dims[0], idx.shape.dims[0])?;
        let _m2 = ctx.resolver.guard_equal(idx.shape.dims[0], w.shape.dims[0])?;
        let n_tok = ctx.attr_i64("num_tokens")?;
        let out_shape = TensorShapeSpec::from_slice(&[SymDim::concrete(n_tok)?, y.shape.dims[1]])?;
        ctx.push_output(TensorMetaSpec::new(
            out_shape,
            y.format,
            LayoutContract::Contiguous,
        ))
    }
}

impl OpMeta for ViewMetaRule {
    type Precomputed = ();
    const OPCODE: OpCode = opcodes::RESHAPE;
    const FLAGS: OpFlags = OpFlags::PURE.union(OpFlags::VIEW_META_ONLY);
    const LAYOUT: LayoutContract = LayoutContract::AnyStrided;
    const ADJOINT: AdjointPolicy = AdjointPolicy::LinearSelf;
    const NUMERIC_POLICY: &'static FiveAxisNumericPolicy = &FiveAxisNumericPolicy::PRESERVE_EXACT;
    const FEATURE_GATES: FeatureGateMask = FeatureGateMask::OPS_CORE;

    fn infer_meta(ctx: &mut MetaInferenceContext<'_>) -> Result<(), OpSchemaError> {
        match ctx.opcode {
            opcodes::RESHAPE => Self::infer_reshape(ctx),
            opcodes::PERMUTE => Self::infer_permute(ctx),
            opcodes::SLICE => Self::infer_slice(ctx),
            opcodes::NONZERO => Self::infer_nonzero(ctx),
            opcodes::MOE_TOPK_PERMUTE => Self::infer_moe_permute(ctx),
            opcodes::MOE_UNPERMUTE_COMBINE => Self::infer_moe_unpermute_combine(ctx),
            _ => ctx.push_output(*ctx.input(0)?),
        }
    }
}
