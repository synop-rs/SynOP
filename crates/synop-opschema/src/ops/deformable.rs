//! Module `022`: Deformable Sampling, Multi-Scale Deformable Attention & GridSample
//! with compile-time + runtime `FP32_COORD_REQUIRED` + `CHANNEL_LAST_PREFERRED` (`0x0001_C001`).

use crate::descriptor::{FeatureGateMask, OpCode, OpFlags, OpSchemaError};
use crate::meta::{
    AdjointPolicy, LayoutContract, MetaInferenceContext, OpMeta, TensorMetaSpec, TensorShapeSpec,
};
use crate::policy::FiveAxisNumericPolicy;

/// Domain 9 (`DEFORMABLE`: `0x0800..=0x08FF`) canonical opcodes.
pub mod opcodes {
    use crate::descriptor::OpCode;
    pub const DEFORM_SAMPLE_AGGREGATE: OpCode = OpCode(0x0800);
    pub const MS_DEFORM_ATTN: OpCode = OpCode(0x0801);
    pub const GRID_SAMPLE: OpCode = OpCode(0x0802);
    pub const ROI_ALIGN_2D: OpCode = OpCode(0x0803);
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum DeformableOpKind {
    DeformSampleAggregate = 0,
    MsDeformAttn = 1,
    GridSample = 2,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum DeformVersion {
    V2 = 2,
    V3 = 3,
    V4 = 4,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum InterpMode {
    Bilinear = 0,
    Nearest = 1,
    Bicubic = 2,
    Trilinear = 3,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum BorderPaddingMode {
    Zeros = 0,
    Border = 1,
    Reflection = 2,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct DeformSampleAttrs {
    pub version: DeformVersion,
    pub interp: InterpMode,
    pub padding: BorderPaddingMode,
    pub align_corners: bool,
    pub groups: u32,
    pub kernel_h: u16,
    pub kernel_w: u16,
    pub stride_h: u16,
    pub stride_w: u16,
    pub pad_h: u16,
    pub pad_w: u16,
    pub dilation_h: u16,
    pub dilation_w: u16,
}
const _: () = assert!(core::mem::size_of::<DeformSampleAttrs>() == 24);

#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct MsDeformAttnAttrs {
    pub num_levels: u16,
    pub num_heads: u16,
    pub num_points: u16,
    pub im2col_step: u16,
    pub interp: InterpMode,
    pub align_corners: bool,
    pub _pad: [u8; 2],
}
const _: () = assert!(core::mem::size_of::<MsDeformAttnAttrs>() == 12);

#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct GridSampleAttrs {
    pub interp: InterpMode,
    pub padding: BorderPaddingMode,
    pub align_corners: bool,
    pub spatial_dims: u8,
    pub _pad: [u8; 12],
}
const _: () = assert!(core::mem::size_of::<GridSampleAttrs>() == 16);

pub struct DeformableMetaRule;

impl DeformableMetaRule {
    /// GridSample / DeformSample: `feat[N, H_in, W_in, C]` (ChannelLast), `coords[N, H_out, W_out, 2]` (FP32/FP64 pinned!).
    pub fn infer_grid_sample(ctx: &mut MetaInferenceContext<'_>) -> Result<(), OpSchemaError> {
        let feat = *ctx.input(0)?;
        let coords = *ctx.input(1)?;
        if feat.shape.rank() != 4 || coords.shape.rank() != 4 {
            return Err(OpSchemaError::ShapeRankMismatch {
                expected: 4,
                actual: coords.shape.rank(),
            });
        }
        let coord_dt = coords
            .as_dense_dtype()
            .ok_or(OpSchemaError::UnsupportedDType {
                opcode: ctx.opcode,
                format: coords.format,
            })?;
        // Enforce FP32/FP64 sampling coordinates (`arg[1]`)!
        FiveAxisNumericPolicy::DEFORMABLE_FP32_COORD.validate_coord_dtype(
            ctx.opcode,
            1,
            coord_dt,
        )?;
        let n = ctx
            .resolver
            .guard_equal(feat.shape.dims[0], coords.shape.dims[0])?;
        let out_shape = TensorShapeSpec::from_slice(&[
            n,
            coords.shape.dims[1],
            coords.shape.dims[2],
            feat.shape.dims[3],
        ])?;
        ctx.push_output(TensorMetaSpec::new(
            out_shape,
            feat.format,
            LayoutContract::ChannelLast,
        ))
    }

    /// RoIAlign 2D: `(feat [N, C, H, W], rois [R, 5] FP32) -> [R, C, pooled_h, pooled_w]`.
    pub fn infer_roi_align_2d(ctx: &mut MetaInferenceContext<'_>) -> Result<(), OpSchemaError> {
        let feat = *ctx.input(0)?;
        let rois = *ctx.input(1)?;
        if feat.shape.rank() != 4 {
            return Err(OpSchemaError::ShapeRankMismatch {
                expected: 4,
                actual: feat.shape.rank(),
            });
        }
        if rois.shape.rank() != 2 {
            return Err(OpSchemaError::ShapeRankMismatch {
                expected: 2,
                actual: rois.shape.rank(),
            });
        }
        let coord_dt = rois.as_dense_dtype().ok_or(OpSchemaError::UnsupportedDType {
            opcode: ctx.opcode,
            format: rois.format,
        })?;
        FiveAxisNumericPolicy::DEFORMABLE_FP32_COORD.validate_coord_dtype(ctx.opcode, 1, coord_dt)?;
        let ph = crate::handles::SymDim::concrete(ctx.attr_i64_or("pooled_h", 7)?)?;
        let pw = crate::handles::SymDim::concrete(ctx.attr_i64_or("pooled_w", 7)?)?;
        let out_shape = TensorShapeSpec::from_slice(&[rois.shape.dims[0], feat.shape.dims[1], ph, pw])?;
        ctx.push_output(TensorMetaSpec::new(out_shape, feat.format, LayoutContract::Contiguous))
    }
}

impl OpMeta for DeformableMetaRule {
    type Precomputed = ();
    const OPCODE: OpCode = opcodes::DEFORM_SAMPLE_AGGREGATE;
    /// Exact hex parity `0x0001_C001 = PURE | IRREGULAR_GATHER | FP32_COORD_REQUIRED | CHANNEL_LAST_PREFERRED`.
    const FLAGS: OpFlags = OpFlags::PURE
        .union(OpFlags::IRREGULAR_GATHER)
        .union(OpFlags::FP32_COORD_REQUIRED)
        .union(OpFlags::CHANNEL_LAST_PREFERRED);
    const LAYOUT: LayoutContract = LayoutContract::ChannelLast;
    const ADJOINT: AdjointPolicy = AdjointPolicy::AlgebraicVjp;
    const NUMERIC_POLICY: &'static FiveAxisNumericPolicy =
        &FiveAxisNumericPolicy::DEFORMABLE_FP32_COORD;
    const FEATURE_GATES: FeatureGateMask = FeatureGateMask::OPS_DEFORMABLE;

    fn infer_meta(ctx: &mut MetaInferenceContext<'_>) -> Result<(), OpSchemaError> {
        Self::infer_grid_sample(ctx)
    }
}

const _: () = {
    assert!(DeformableMetaRule::FLAGS.raw() == 0x0001_C001);
    FiveAxisNumericPolicy::DEFORMABLE_FP32_COORD.assert_valid_for_flags(DeformableMetaRule::FLAGS);
};
