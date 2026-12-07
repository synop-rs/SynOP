//! Module `015`: Multi-axis reductions, Softmax, RMSNorm/LayerNorm/GroupNorm/BatchNormPure & Welford.

use synop_dtype::{ScalarDType, StorageFormat};

use crate::descriptor::{FeatureGateMask, OpCode, OpFlags, OpSchemaError};
use crate::handles::SymDim;
use crate::meta::{
    AdjointPolicy, LayoutContract, MetaInferenceContext, OpMeta, TensorMetaSpec, TensorShapeSpec,
};
use crate::policy::FiveAxisNumericPolicy;

/// Domain 2 (`REDUCE`: `0x0100..=0x01FF`) canonical opcodes.
pub mod opcodes {
    use crate::descriptor::OpCode;
    pub const REDUCE_SUM: OpCode = OpCode(0x0100);
    pub const REDUCE_MEAN: OpCode = OpCode(0x0101);
    pub const REDUCE_MAX: OpCode = OpCode(0x0102);
    pub const REDUCE_MIN: OpCode = OpCode(0x0103);
    pub const ARGMAX: OpCode = OpCode(0x0104);
    pub const ARGMIN: OpCode = OpCode(0x0105);
    pub const SOFTMAX: OpCode = OpCode(0x0106);
    pub const LOG_SOFTMAX: OpCode = OpCode(0x0107);
    pub const RMS_NORM: OpCode = OpCode(0x0108);
    pub const LAYER_NORM: OpCode = OpCode(0x0109);
    pub const GROUP_NORM: OpCode = OpCode(0x010A);
    pub const BATCH_NORM_PURE: OpCode = OpCode(0x010B);
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum ReduceOpKind {
    Sum = 0,
    Mean = 1,
    Prod = 2,
    Max = 3,
    Min = 4,
    LogSumExp = 5,
    Any = 6,
    All = 7,
    ArgMax = 8,
    ArgMin = 9,
}

/// Inline up-to-8-axis reduction mask (`12B`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct ReduceAxes {
    pub axes: [i8; 8],
    pub count: u8,
    pub _pad: [u8; 3],
}
const _: () = assert!(core::mem::size_of::<ReduceAxes>() == 12);

impl ReduceAxes {
    pub const ALL: Self = Self {
        axes: [0; 8],
        count: 0,
        _pad: [0; 3],
    };
    pub fn from_slice(src: &[i8]) -> Result<Self, OpSchemaError> {
        if src.len() > 8 {
            return Err(OpSchemaError::RankExceeded {
                rank: src.len(),
                max_rank: 8,
            });
        }
        let mut axes = [0i8; 8];
        let mut i = 0;
        while i < src.len() {
            axes[i] = src[i];
            i += 1;
        }
        Ok(Self {
            axes,
            count: src.len() as u8,
            _pad: [0; 3],
        })
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct ReduceAttrs {
    pub axes: ReduceAxes,
    pub kind: ReduceOpKind,
    pub keepdim: bool,
    pub accum_dtype: ScalarDType,
    pub _pad: u8,
}
const _: () = assert!(core::mem::size_of::<ReduceAttrs>() == 16);

#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct SoftmaxAttrs {
    pub axis: i8,
    pub log_space: bool,
    pub accum_dtype: ScalarDType,
    pub _pad: u8,
}
const _: () = assert!(core::mem::size_of::<SoftmaxAttrs>() == 4);

#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum NormOpKind {
    RmsNorm = 0,
    LayerNorm = 1,
    GroupNorm = 2,
    BatchNormPure = 3,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NormAttrs {
    pub kind: NormOpKind,
    pub normalized_dims: u8,
    pub affine: bool,
    pub emit_rstd: bool,
    pub num_groups: u32,
    pub eps: f32,
    pub momentum: f32,
    pub accum_dtype: ScalarDType,
    pub _pad: [u8; 3],
}
const _: () = assert!(core::mem::size_of::<NormAttrs>() == 20);

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WelfordSpec {
    pub eps: f64,
    pub unbiased: bool,
    pub axis: i8,
    pub _pad: [u8; 6],
}
const _: () = assert!(core::mem::size_of::<WelfordSpec>() == 16);

pub struct ReduceMetaRule;

impl ReduceMetaRule {
    pub fn infer_reduce(ctx: &mut MetaInferenceContext<'_>) -> Result<(), OpSchemaError> {
        let x = *ctx.input(0)?;
        let keepdim = ctx.attr_bool_or("keepdim", false)?;
        let rank = x.shape.rank() as usize;

        let mut reduced = [false; 8];
        if let Ok(axes) = ctx.attr_int_list("axes") {
            if axes.is_empty() {
                for r in &mut reduced[..rank] {
                    *r = true;
                }
            } else {
                for &ax in axes {
                    let norm = x.shape.normalize_axis(ax as i32)?;
                    reduced[norm] = true;
                }
            }
        } else if let Ok(ax) = ctx.attr_i64("axis") {
            let norm = x.shape.normalize_axis(ax as i32)?;
            reduced[norm] = true;
        } else {
            for r in &mut reduced[..rank] {
                *r = true;
            }
        }

        let mut out_dims = [SymDim::ZERO; 8];
        let mut out_rank = 0usize;
        for i in 0..rank {
            if reduced[i] {
                if keepdim {
                    out_dims[out_rank] = SymDim::ONE;
                    out_rank += 1;
                }
            } else {
                out_dims[out_rank] = x.shape.dims[i];
                out_rank += 1;
            }
        }
        let out_shape = TensorShapeSpec::from_slice(&out_dims[..out_rank])?;
        let out_fmt = match ctx.opcode {
            opcodes::ARGMAX | opcodes::ARGMIN => StorageFormat::Dense(ScalarDType::I64),
            _ => x.format,
        };
        ctx.push_output(TensorMetaSpec::new(
            out_shape,
            out_fmt,
            LayoutContract::Contiguous,
        ))
    }

    pub fn infer_softmax(ctx: &mut MetaInferenceContext<'_>) -> Result<(), OpSchemaError> {
        let x = *ctx.input(0)?;
        let axis = ctx.attr_i64_or("axis", -1)? as i32;
        let _ = x.shape.normalize_axis(axis)?;
        ctx.push_output(TensorMetaSpec::new(
            x.shape,
            x.format,
            LayoutContract::Contiguous,
        ))
    }

    pub fn infer_norm(ctx: &mut MetaInferenceContext<'_>) -> Result<(), OpSchemaError> {
        let x = *ctx.input(0)?;
        let norm_dims = ctx.attr_i64_or("normalized_dims", 1)? as usize;
        let rank = x.shape.rank() as usize;
        if norm_dims == 0 || norm_dims > rank {
            return Err(OpSchemaError::InvalidAxis {
                axis: norm_dims as i32,
                rank: x.shape.rank(),
            });
        }
        // Optional weight parameter at input(1) must match trailing `norm_dims` shape.
        if let Some(w) = ctx.inputs.get(1) {
            if w.shape.rank() as usize != norm_dims {
                return Err(OpSchemaError::ShapeRankMismatch {
                    expected: norm_dims as u8,
                    actual: w.shape.rank(),
                });
            }
            for d in 0..norm_dims {
                let lhs = x.shape.dims[rank - norm_dims + d];
                let rhs = w.shape.dims[d];
                ctx.resolver
                    .guard_equal(lhs, rhs)
                    .map_err(|_| OpSchemaError::DimMismatch {
                        axis: (rank - norm_dims + d) as u8,
                        lhs,
                        rhs,
                    })?;
            }
        }
        ctx.push_output(TensorMetaSpec::new(
            x.shape,
            x.format,
            LayoutContract::Contiguous,
        ))?;
        let emit_rstd = ctx.attr_bool_or("emit_rstd", false)?;
        if emit_rstd {
            let stats_shape = TensorShapeSpec::from_slice(&x.shape.dims[..rank - norm_dims])?;
            ctx.push_output(TensorMetaSpec::dense(
                stats_shape,
                ScalarDType::F32,
                LayoutContract::Contiguous,
            ))?;
        }
        Ok(())
    }
}

impl OpMeta for ReduceMetaRule {
    type Precomputed = ();
    const OPCODE: OpCode = opcodes::REDUCE_SUM;
    const FLAGS: OpFlags = OpFlags::PURE.union(OpFlags::REDUCTION);
    const LAYOUT: LayoutContract = LayoutContract::Contiguous;
    const ADJOINT: AdjointPolicy = AdjointPolicy::AlgebraicVjp;
    const NUMERIC_POLICY: &'static FiveAxisNumericPolicy = &FiveAxisNumericPolicy::STRICT_FP32;
    const FEATURE_GATES: FeatureGateMask = FeatureGateMask::OPS_CORE;

    fn infer_meta(ctx: &mut MetaInferenceContext<'_>) -> Result<(), OpSchemaError> {
        match ctx.opcode {
            opcodes::SOFTMAX | opcodes::LOG_SOFTMAX => Self::infer_softmax(ctx),
            opcodes::RMS_NORM
            | opcodes::LAYER_NORM
            | opcodes::GROUP_NORM
            | opcodes::BATCH_NORM_PURE => Self::infer_norm(ctx),
            _ => Self::infer_reduce(ctx),
        }
    }
}
