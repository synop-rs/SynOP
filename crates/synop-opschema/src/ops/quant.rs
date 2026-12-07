//! Module `017`: Quantize/Dequantize, `ScalingType` (6-kind SSOT), `ScaledMatMul`, `GroupedMm` (MoE),
//! and Fake-Quant STE.

use synop_dtype::{QuantScheme, RoundingMode, ScalarDType};

use crate::descriptor::{FeatureGateMask, OpCode, OpFlags, OpSchemaError};
use crate::handles::SymDim;
use crate::meta::{
    AdjointPolicy, LayoutContract, MetaInferenceContext, OpMeta, TensorMetaSpec, TensorShapeSpec,
};
use crate::policy::FiveAxisNumericPolicy;

/// Domain 4 (`QUANT`: `0x0300..=0x03FF`) canonical opcodes.
pub mod opcodes {
    use crate::descriptor::OpCode;
    pub const QUANTIZE_BLOCK: OpCode = OpCode(0x0300);
    pub const DEQUANTIZE: OpCode = OpCode(0x0301);
    pub const SCALED_MATMUL: OpCode = OpCode(0x0302);
    pub const GROUPED_MM: OpCode = OpCode(0x0303);
    pub const FAKE_QUANT_STE: OpCode = OpCode(0x0304);
}

/// 6-kind quantization scaling granularity SSOT (re-exported by L2 `synop-tensor`).
#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum ScalingType {
    TensorWise = 0,
    RowWise = 1,
    BlockWise1x16 = 2,
    BlockWise1x32 = 3,
    BlockWise1x128 = 4,
    BlockWise128x128 = 5,
}
const _: () = assert!(core::mem::size_of::<ScalingType>() == 1);

impl ScalingType {
    pub const fn block_k(self) -> u32 {
        match self {
            Self::TensorWise | Self::RowWise => 1,
            Self::BlockWise1x16 => 16,
            Self::BlockWise1x32 => 32,
            Self::BlockWise1x128 | Self::BlockWise128x128 => 128,
        }
    }
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum EpilogueKind {
    None = 0,
    Bias = 1,
    BiasSilu = 2,
    BiasGelu = 3,
    ResidualAdd = 4,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct QuantizeBlockAttrs {
    pub scheme: QuantScheme,
    pub scaling: ScalingType,
    pub rounding: RoundingMode,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct DequantizeAttrs {
    pub dst_dtype: ScalarDType,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct ScaledMatMulAttrs {
    pub scaling_a: ScalingType,
    pub scaling_b: ScalingType,
    pub epilogue: EpilogueKind,
    pub out_dtype: ScalarDType,
    pub accum_dtype: ScalarDType,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct GroupedMmAttrs {
    pub num_experts: u32,
    pub transpose_b: bool,
    pub out_dtype: ScalarDType,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FakeQuantSteAttrs {
    pub bits: u8,
    pub symmetric: bool,
    pub scale: f32,
    pub zero_point: i32,
}

pub struct QuantOpMetaRule;

impl QuantOpMetaRule {
    pub fn infer_quantize_block(ctx: &mut MetaInferenceContext<'_>) -> Result<(), OpSchemaError> {
        let x = *ctx.input(0)?;
        let dst_fmt = ctx.attr_storage_format("dst_format")?;
        let block_k = ctx.attr_i64_or("block_k", 32)?;
        if block_k <= 0 {
            return Err(OpSchemaError::InvalidAttributeValue { name: "block_k" });
        }
        let r = x.shape.rank() as usize;
        if r == 0 {
            return Err(OpSchemaError::ShapeRankMismatch {
                expected: 1,
                actual: 0,
            });
        }
        if let Some(last) = x.shape.dims[r - 1].as_concrete() {
            if last % block_k != 0 {
                return Err(OpSchemaError::DimMismatch {
                    axis: (r - 1) as u8,
                    lhs: x.shape.dims[r - 1],
                    rhs: SymDim::concrete(block_k)?,
                });
            }
        }
        ctx.push_output(TensorMetaSpec::new(
            x.shape,
            dst_fmt,
            LayoutContract::BlockAligned(block_k as u32),
        ))
    }

    pub fn infer_dequantize(ctx: &mut MetaInferenceContext<'_>) -> Result<(), OpSchemaError> {
        let x = *ctx.input(0)?;
        let dst_dt = ctx.attr_dtype("dst_dtype").unwrap_or(ScalarDType::F32);
        ctx.push_output(TensorMetaSpec::dense(
            x.shape,
            dst_dt,
            LayoutContract::Contiguous,
        ))
    }

    pub fn infer_scaled_matmul(ctx: &mut MetaInferenceContext<'_>) -> Result<(), OpSchemaError> {
        crate::ops::linalg::LinalgMetaRule::infer_matmul(ctx)
    }

    /// MoE Grouped MatMul: `x[TotalTokens, K]`, `w[E, N, K]` (or `[E, K, N]`), `offsets[E] -> out[TotalTokens, N]`.
    pub fn infer_grouped_mm(ctx: &mut MetaInferenceContext<'_>) -> Result<(), OpSchemaError> {
        let x = *ctx.input(0)?;
        let w = *ctx.input(1)?;
        let offs = *ctx.input(2)?;
        if x.shape.rank() != 2 || w.shape.rank() != 3 || offs.shape.rank() != 1 {
            return Err(OpSchemaError::ShapeRankMismatch {
                expected: 3,
                actual: w.shape.rank(),
            });
        }
        let tb = ctx.attr_bool_or("transpose_b", true)?;
        let (n, kw) = if tb {
            (w.shape.dims[1], w.shape.dims[2])
        } else {
            (w.shape.dims[2], w.shape.dims[1])
        };
        ctx.resolver
            .guard_equal(x.shape.dims[1], kw)
            .map_err(|_| OpSchemaError::DimMismatch {
                axis: 1,
                lhs: x.shape.dims[1],
                rhs: kw,
            })?;
        ctx.resolver
            .guard_equal(w.shape.dims[0], offs.shape.dims[0])
            .map_err(|_| OpSchemaError::DimMismatch {
                axis: 0,
                lhs: w.shape.dims[0],
                rhs: offs.shape.dims[0],
            })?;
        let out_dt = ctx
            .attr_dtype("out_dtype")
            .unwrap_or_else(|_| x.as_dense_dtype().unwrap_or(ScalarDType::BF16));
        let out_shape = TensorShapeSpec::from_slice(&[x.shape.dims[0], n])?;
        ctx.push_output(TensorMetaSpec::dense(
            out_shape,
            out_dt,
            LayoutContract::Contiguous,
        ))
    }
}

impl OpMeta for QuantOpMetaRule {
    type Precomputed = ();
    const OPCODE: OpCode = opcodes::SCALED_MATMUL;
    const FLAGS: OpFlags = OpFlags::PURE.union(OpFlags::QUANT_FUSIBLE);
    const LAYOUT: LayoutContract = LayoutContract::Contiguous;
    const ADJOINT: AdjointPolicy = AdjointPolicy::AlgebraicVjp;
    const NUMERIC_POLICY: &'static FiveAxisNumericPolicy = &FiveAxisNumericPolicy::QUANT_MATMUL;
    const FEATURE_GATES: FeatureGateMask =
        FeatureGateMask::OPS_LINALG.union(FeatureGateMask::DTYPE_FP8);

    fn infer_meta(ctx: &mut MetaInferenceContext<'_>) -> Result<(), OpSchemaError> {
        match ctx.opcode {
            opcodes::QUANTIZE_BLOCK => Self::infer_quantize_block(ctx),
            opcodes::DEQUANTIZE => Self::infer_dequantize(ctx),
            opcodes::GROUPED_MM => Self::infer_grouped_mm(ctx),
            opcodes::FAKE_QUANT_STE => ctx.push_output(*ctx.input(0)?),
            _ => Self::infer_scaled_matmul(ctx),
        }
    }
}
