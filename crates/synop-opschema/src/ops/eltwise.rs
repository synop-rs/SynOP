//! Module `014`: Elementwise, Cast, Clamp, Activation & Keyed PRNG (`Dropout` -> `BitPacked1` mask).

use synop_dtype::{RoundingMode, ScalarDType, StorageFormat};

use crate::descriptor::{FeatureGateMask, OpCode, OpFlags, OpSchemaError};
use crate::meta::{
    AdjointPolicy, LayoutContract, MetaInferenceContext, OpMeta, TensorMetaSpec,
};
use crate::policy::FiveAxisNumericPolicy;

/// Domain 1 (`ELTWISE`: `0x0001..=0x00FF`) canonical opcodes.
pub mod opcodes {
    use crate::descriptor::OpCode;
    pub const UNARY: OpCode = OpCode(0x0001);
    pub const BINARY: OpCode = OpCode(0x0002);
    pub const TERNARY_WHERE: OpCode = OpCode(0x0003);
    pub const COMPARE: OpCode = OpCode(0x0004);
    pub const CAST: OpCode = OpCode(0x0005);
    pub const CLAMP: OpCode = OpCode(0x0006);
    pub const ACTIVATION: OpCode = OpCode(0x0007);
    pub const DROPOUT_KEYED: OpCode = OpCode(0x0008);
    pub const PRNG_UNIFORM: OpCode = OpCode(0x0009);
    pub const PRNG_NORMAL: OpCode = OpCode(0x000A);
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum UnaryOpKind {
    Neg = 0,
    Abs = 1,
    Exp = 2,
    Exp2 = 3,
    Log = 4,
    Log2 = 5,
    Sqrt = 6,
    Rsqrt = 7,
    Sin = 8,
    Cos = 9,
    Tanh = 10,
    Erf = 11,
    Sigmoid = 12,
    Reciprocal = 13,
    Floor = 14,
    Ceil = 15,
    Round = 16,
    Sign = 17,
    BitNot = 18,
    LogicalNot = 19,
    Conj = 20,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum BinaryOpKind {
    Add = 0,
    Sub = 1,
    Mul = 2,
    Div = 3,
    FloorDiv = 4,
    Rem = 5,
    Pow = 6,
    Max = 7,
    Min = 8,
    Atan2 = 9,
    BitAnd = 10,
    BitOr = 11,
    BitXor = 12,
    Shl = 13,
    Shr = 14,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum TernaryOpKind {
    Where = 0,
    Fma = 1,
    Lerp = 2,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum CompareOpKind {
    Eq = 0,
    Ne = 1,
    Lt = 2,
    Le = 3,
    Gt = 4,
    Ge = 5,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct CastAttrs {
    pub dst_format: StorageFormat,
    pub rounding: RoundingMode,
    pub saturate: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClampAttrs {
    pub min_val: Option<f64>,
    pub max_val: Option<f64>,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum ActivationKind {
    Relu = 0,
    GeluExact = 1,
    GeluTanh = 2,
    Silu = 3,
    SwiGlu = 4,
    GeGlu = 5,
    LeakyRelu = 6,
    Elu = 7,
    Softplus = 8,
    HardSwish = 9,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ActivationAttrs {
    pub kind: ActivationKind,
    pub alpha: f32,
    pub beta: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PrngOpAttrs {
    pub p_drop: f32,
    pub emit_bitpacked_mask: bool,
    pub philox_rounds: u8,
}

/// Standard PyTorch/NumPy-compatible dense scalar promotion for binary/ternary elementwise ops.
pub const fn promote_scalar_dtype(a: ScalarDType, b: ScalarDType) -> ScalarDType {
    if a as u8 == b as u8 {
        return a;
    }
    const fn rank(dt: ScalarDType) -> u8 {
        match dt {
            ScalarDType::Bool => 0,
            ScalarDType::U8 | ScalarDType::I8 | ScalarDType::QInt8 | ScalarDType::QUInt8 => 1,
            ScalarDType::U16 | ScalarDType::I16 => 2,
            ScalarDType::U32 | ScalarDType::I32 | ScalarDType::QInt32 => 3,
            ScalarDType::U64 | ScalarDType::I64 => 4,
            ScalarDType::U128 | ScalarDType::I128 => 5,
            ScalarDType::F8E4M3FN
            | ScalarDType::F8E5M2
            | ScalarDType::F8E4M3FNUZ
            | ScalarDType::F8E5M2FNUZ
            | ScalarDType::F8E8M0FNU
            | ScalarDType::F8E3M4
            | ScalarDType::F8E4M3B11FNUZ
            | ScalarDType::F8E4M3
            | ScalarDType::F8E5M3FNU => 6,
            ScalarDType::F16 | ScalarDType::BF16 => 7,
            ScalarDType::TF32 | ScalarDType::F32 => 8,
            ScalarDType::F64 => 9,
            ScalarDType::F128 => 10,
            ScalarDType::BC32 | ScalarDType::C32 => 11,
            ScalarDType::C64 => 12,
            ScalarDType::C128 => 13,
            ScalarDType::C256 => 14,
        }
    }
    // Mixed F16 + BF16 promotes to F32 to preserve both exponent range & mantissa precision.
    if (matches!(a, ScalarDType::F16) && matches!(b, ScalarDType::BF16))
        || (matches!(a, ScalarDType::BF16) && matches!(b, ScalarDType::F16))
    {
        return ScalarDType::F32;
    }
    if rank(a) >= rank(b) {
        a
    } else {
        b
    }
}

/// Elementwise meta inference rule (`Unary`, `Binary`, `Compare`, `Where`, `Cast`, `Dropout`).
pub struct EltwiseMetaRule;

impl EltwiseMetaRule {
    pub fn infer_unary(ctx: &mut MetaInferenceContext<'_>) -> Result<(), OpSchemaError> {
        let x = *ctx.input(0)?;
        ctx.push_output(x)
    }

    pub fn infer_binary(ctx: &mut MetaInferenceContext<'_>) -> Result<(), OpSchemaError> {
        let a = *ctx.input(0)?;
        let b = *ctx.input(1)?;
        let out_shape = a.shape.broadcast_with(&b.shape, ctx.resolver)?;
        let out_fmt = match (a.as_dense_dtype(), b.as_dense_dtype()) {
            (Some(da), Some(db)) => StorageFormat::Dense(promote_scalar_dtype(da, db)),
            _ => {
                return Err(OpSchemaError::UnsupportedDType {
                    opcode: ctx.opcode,
                    format: a.format,
                });
            }
        };
        let out_layout = if a.layout == b.layout {
            a.layout
        } else {
            LayoutContract::Contiguous
        };
        ctx.push_output(TensorMetaSpec::new(out_shape, out_fmt, out_layout))
    }

    pub fn infer_compare(ctx: &mut MetaInferenceContext<'_>) -> Result<(), OpSchemaError> {
        let a = *ctx.input(0)?;
        let b = *ctx.input(1)?;
        let out_shape = a.shape.broadcast_with(&b.shape, ctx.resolver)?;
        ctx.push_output(TensorMetaSpec::dense(
            out_shape,
            ScalarDType::Bool,
            LayoutContract::Contiguous,
        ))
    }

    pub fn infer_where(ctx: &mut MetaInferenceContext<'_>) -> Result<(), OpSchemaError> {
        let cond = *ctx.input(0)?;
        let x = *ctx.input(1)?;
        let y = *ctx.input(2)?;
        if cond.as_dense_dtype() != Some(ScalarDType::Bool) {
            return Err(OpSchemaError::UnsupportedDType {
                opcode: ctx.opcode,
                format: cond.format,
            });
        }
        let xy_shape = x.shape.broadcast_with(&y.shape, ctx.resolver)?;
        let out_shape = cond.shape.broadcast_with(&xy_shape, ctx.resolver)?;
        let out_fmt = match (x.as_dense_dtype(), y.as_dense_dtype()) {
            (Some(dx), Some(dy)) => StorageFormat::Dense(promote_scalar_dtype(dx, dy)),
            _ => x.format,
        };
        ctx.push_output(TensorMetaSpec::new(
            out_shape,
            out_fmt,
            LayoutContract::Contiguous,
        ))
    }

    pub fn infer_cast(ctx: &mut MetaInferenceContext<'_>) -> Result<(), OpSchemaError> {
        let x = *ctx.input(0)?;
        let dst_fmt = if let Ok(sf) = ctx.attr_storage_format("dst_format") {
            sf
        } else {
            StorageFormat::Dense(ctx.attr_dtype("dst_dtype")?)
        };
        ctx.push_output(TensorMetaSpec::new(x.shape, dst_fmt, x.layout))
    }

    pub fn infer_dropout(ctx: &mut MetaInferenceContext<'_>) -> Result<(), OpSchemaError> {
        let x = *ctx.input(0)?;
        let emit_mask = ctx.attr_bool_or("emit_bitpacked_mask", true)?;
        ctx.push_output(x)?;
        if emit_mask {
            ctx.push_output(TensorMetaSpec::new(
                x.shape,
                StorageFormat::BitPacked1,
                LayoutContract::Contiguous,
            ))?;
        }
        Ok(())
    }
}

impl OpMeta for EltwiseMetaRule {
    type Precomputed = ();
    const OPCODE: OpCode = opcodes::BINARY;
    const FLAGS: OpFlags = OpFlags::PURE.union(OpFlags::POINTWISE);
    const LAYOUT: LayoutContract = LayoutContract::AnyStrided;
    const ADJOINT: AdjointPolicy = AdjointPolicy::ElementwiseWirtinger;
    const NUMERIC_POLICY: &'static FiveAxisNumericPolicy = &FiveAxisNumericPolicy::STANDARD_MIXED;
    const FEATURE_GATES: FeatureGateMask = FeatureGateMask::OPS_CORE;

    fn infer_meta(ctx: &mut MetaInferenceContext<'_>) -> Result<(), OpSchemaError> {
        match ctx.opcode {
            opcodes::UNARY | opcodes::CLAMP | opcodes::ACTIVATION => Self::infer_unary(ctx),
            opcodes::BINARY => Self::infer_binary(ctx),
            opcodes::TERNARY_WHERE => Self::infer_where(ctx),
            opcodes::COMPARE => Self::infer_compare(ctx),
            opcodes::CAST => Self::infer_cast(ctx),
            opcodes::DROPOUT_KEYED => Self::infer_dropout(ctx),
            _ => Self::infer_unary(ctx),
        }
    }
}
