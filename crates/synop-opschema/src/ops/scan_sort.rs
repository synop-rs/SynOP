//! Module `026`: Parallel Prefix Scan, Radix Sort, TopK, Box NMS (`DATA_DEP_SHAPE`),
//! and Differentiable Tile Rasterization (3DGS).

use synop_dtype::ScalarDType;

use crate::descriptor::{FeatureGateMask, OpCode, OpFlags, OpSchemaError};
use crate::handles::SymDim;
use crate::meta::{
    AdjointPolicy, LayoutContract, MetaInferenceContext, OpMeta, TensorMetaSpec, TensorShapeSpec,
};
use crate::policy::FiveAxisNumericPolicy;

/// Domain 13 (`SCAN_SORT`: `0x0C00..=0x0CFF`) canonical opcodes.
pub mod opcodes {
    use crate::descriptor::OpCode;
    pub const RADIX_SORT: OpCode = OpCode(0x0C00);
    pub const PREFIX_SCAN: OpCode = OpCode(0x0C01);
    pub const TOPK: OpCode = OpCode(0x0C02);
    pub const BOX_NMS: OpCode = OpCode(0x0C03);
    pub const DIFF_TILE_RASTER: OpCode = OpCode(0x0C04);
    pub const DLM_REMASK_STEP: OpCode = OpCode(0x0C05);
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum ScanSortOpKind {
    RadixSort = 0,
    PrefixScan = 1,
    TopK = 2,
    BoxNms = 3,
    DiffTileRaster = 4,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum SortOrder {
    Ascending = 0,
    Descending = 1,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct RadixSortAttrs {
    pub axis: i8,
    pub order: SortOrder,
    pub stable: bool,
    pub return_indices: bool,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct PrefixScanAttrs {
    pub axis: i8,
    pub exclusive: bool,
    pub reverse: bool,
    pub _pad: u8,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct TopKAttrs {
    pub k: u32,
    pub axis: i8,
    pub largest: bool,
    pub sorted: bool,
    pub _pad: u8,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoxNmsAttrs {
    pub iou_threshold: f32,
    pub score_threshold: f32,
    pub max_output_boxes: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct DiffTileRasterAttrs {
    pub image_height: u32,
    pub image_width: u32,
    pub tile_size: u16,
    pub sh_degree: u8,
    pub antialias: bool,
}

pub struct ScanSortMetaRule;

impl ScanSortMetaRule {
    /// TopK: replaces `axis` with `k` and returns `(values, indices[I64])`.
    pub fn infer_topk(ctx: &mut MetaInferenceContext<'_>) -> Result<(), OpSchemaError> {
        let x = *ctx.input(0)?;
        let ax = x.shape.normalize_axis(ctx.attr_i64_or("axis", -1)? as i32)?;
        let k = ctx.attr_i64("k")?;
        if k <= 0 {
            return Err(OpSchemaError::InvalidAttributeValue { name: "k" });
        }
        ctx.resolver.guard_ge(x.shape.dims[ax], k)?;
        let mut dims = x.shape.dims;
        dims[ax] = SymDim::concrete(k)?;
        let out_shape = TensorShapeSpec::from_slice(&dims[..x.shape.rank() as usize])?;
        ctx.push_output(TensorMetaSpec::new(
            out_shape,
            x.format,
            LayoutContract::Contiguous,
        ))?;
        ctx.push_output(TensorMetaSpec::dense(
            out_shape,
            ScalarDType::I64,
            LayoutContract::Contiguous,
        ))
    }

    /// Box NMS (`DATA_DEP_SHAPE`): `boxes[N, 4]`, `scores[N]` -> `keep_indices[u_k]` (`I64`, unbacked `u_k <= N`).
    pub fn infer_box_nms(ctx: &mut MetaInferenceContext<'_>) -> Result<(), OpSchemaError> {
        let boxes = *ctx.input(0)?;
        let scores = *ctx.input(1)?;
        if boxes.shape.rank() != 2 || scores.shape.rank() != 1 {
            return Err(OpSchemaError::ShapeRankMismatch {
                expected: 2,
                actual: boxes.shape.rank(),
            });
        }
        let n = ctx
            .resolver
            .guard_equal(boxes.shape.dims[0], scores.shape.dims[0])?;
        ctx.resolver
            .guard_equal(boxes.shape.dims[1], SymDim::concrete(4)?)?;
        let u_k = ctx.resolver.fresh_unbacked(0, n.as_concrete());
        let out_shape = TensorShapeSpec::from_slice(&[u_k])?;
        ctx.push_output(TensorMetaSpec::dense(
            out_shape,
            ScalarDType::I64,
            LayoutContract::Contiguous,
        ))
    }

    pub fn infer_sort(ctx: &mut MetaInferenceContext<'_>) -> Result<(), OpSchemaError> {
        let x = *ctx.input(0)?;
        let _ = x.shape.normalize_axis(ctx.attr_i64_or("axis", -1)? as i32)?;
        ctx.push_output(TensorMetaSpec::new(
            x.shape,
            x.format,
            LayoutContract::Contiguous,
        ))?;
        if ctx.attr_bool_or("return_indices", true)? {
            ctx.push_output(TensorMetaSpec::dense(
                x.shape,
                ScalarDType::I64,
                LayoutContract::Contiguous,
            ))?;
        }
        Ok(())
    }

    /// Discrete Diffusion (LLaDA / TiDAR / DiffusionGemma) Unmask/Remask Step:
    /// `logits[B, S, V]`, `cur_tokens[B, S] (I32)` -> `(next_tokens[B, S] I32, confidences[B, S] F32)`.
    pub fn infer_dlm_remask_step(ctx: &mut MetaInferenceContext<'_>) -> Result<(), OpSchemaError> {
        let logits = *ctx.input(0)?;
        let cur_toks = *ctx.input(1)?;
        if logits.shape.rank() != 3 || cur_toks.shape.rank() != 2 {
            return Err(OpSchemaError::ShapeRankMismatch {
                expected: 3,
                actual: logits.shape.rank(),
            });
        }
        let b = ctx
            .resolver
            .guard_equal(logits.shape.dims[0], cur_toks.shape.dims[0])?;
        let s = ctx
            .resolver
            .guard_equal(logits.shape.dims[1], cur_toks.shape.dims[1])?;
        let bs = TensorShapeSpec::from_slice(&[b, s])?;
        ctx.push_output(TensorMetaSpec::dense(
            bs,
            ScalarDType::I32,
            LayoutContract::Contiguous,
        ))?;
        ctx.push_output(TensorMetaSpec::dense(
            bs,
            ScalarDType::F32,
            LayoutContract::Contiguous,
        ))
    }
}

impl OpMeta for ScanSortMetaRule {
    type Precomputed = ();
    const OPCODE: OpCode = opcodes::TOPK;
    const FLAGS: OpFlags = OpFlags::PURE.union(OpFlags::LAYOUT_CONTIGUOUS);
    const LAYOUT: LayoutContract = LayoutContract::Contiguous;
    const ADJOINT: AdjointPolicy = AdjointPolicy::AlgebraicVjp;
    const NUMERIC_POLICY: &'static FiveAxisNumericPolicy = &FiveAxisNumericPolicy::PRESERVE_EXACT;
    const FEATURE_GATES: FeatureGateMask = FeatureGateMask::OPS_SCAN_SORT;

    fn infer_meta(ctx: &mut MetaInferenceContext<'_>) -> Result<(), OpSchemaError> {
        match ctx.opcode {
            opcodes::TOPK => Self::infer_topk(ctx),
            opcodes::BOX_NMS => Self::infer_box_nms(ctx),
            opcodes::RADIX_SORT => Self::infer_sort(ctx),
            opcodes::DLM_REMASK_STEP => Self::infer_dlm_remask_step(ctx),
            _ => ctx.push_output(*ctx.input(0)?),
        }
    }
}
