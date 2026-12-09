//! Module `021`: 3D Spatial Indexing (`KNN`, `BallQuery`, `FPS`, `VoxelHash`) with
//! strict `FP32_COORD_REQUIRED` coordinate protection.

use synop_dtype::{PhiloxKey, ScalarDType};

use crate::descriptor::{FeatureGateMask, OpCode, OpFlags, OpSchemaError};
use crate::handles::SymDim;
use crate::meta::{
    AdjointPolicy, LayoutContract, MetaInferenceContext, OpMeta, TensorMetaSpec, TensorShapeSpec,
};
use crate::policy::FiveAxisNumericPolicy;

/// Domain 8 (`SPATIAL_INDEX`: `0x0700..=0x07FF`) canonical opcodes.
pub mod opcodes {
    use crate::descriptor::OpCode;
    pub const KNN: OpCode = OpCode(0x0700);
    pub const BALL_QUERY: OpCode = OpCode(0x0701);
    pub const FPS: OpCode = OpCode(0x0702);
    pub const VOXEL_HASH: OpCode = OpCode(0x0703);
    pub const GAUSSIAN_SPLAT_RASTERIZE: OpCode = OpCode(0x0704);
    pub const HASH_GRID_ENCODE: OpCode = OpCode(0x0705);
    pub const NERF_VOLUME_RENDER: OpCode = OpCode(0x0706);
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum SpatialIndexOpKind {
    Knn = 0,
    BallQuery = 1,
    Fps = 2,
    VoxelHash = 3,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum DistanceMetric {
    L2Squared = 0,
    L2 = 1,
    L1 = 2,
    Cosine = 3,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct KnnAttrs {
    pub k: u32,
    pub metric: DistanceMetric,
    pub sorted: bool,
    pub return_distances: bool,
    pub _pad: [u8; 5],
}
const _: () = assert!(core::mem::size_of::<KnnAttrs>() == 12);

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BallQueryAttrs {
    pub radius: f32,
    pub max_neighbors: u32,
    pub metric: DistanceMetric,
    pub deterministic_order: bool,
    pub _pad: [u8; 6],
}
const _: () = assert!(core::mem::size_of::<BallQueryAttrs>() == 16);

#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct FpsAttrs {
    pub num_samples: u32,
    pub random_start: bool,
    pub _pad: [u8; 3],
    pub prng_key: PhiloxKey,
}
const _: () = assert!(core::mem::size_of::<FpsAttrs>() == 24);

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VoxelHashAttrs {
    pub voxel_size: [f32; 3],
    pub origin: [f32; 3],
    pub max_voxels: u32,
    pub max_points_per_voxel: u32,
}
const _: () = assert!(core::mem::size_of::<VoxelHashAttrs>() == 32);

pub struct SpatialIndexMetaRule;

impl SpatialIndexMetaRule {
    /// Enforces `FP32_COORD_REQUIRED` on point-cloud coordinate operands (`arg[0]`, `arg[1]`).
    pub fn infer_knn(ctx: &mut MetaInferenceContext<'_>) -> Result<(), OpSchemaError> {
        let query = *ctx.input(0)?;
        let points = *ctx.input(1)?;
        if query.shape.rank() != 3 || points.shape.rank() != 3 {
            return Err(OpSchemaError::ShapeRankMismatch {
                expected: 3,
                actual: query.shape.rank(),
            });
        }
        let q_dt = query
            .as_dense_dtype()
            .ok_or(OpSchemaError::UnsupportedDType {
                opcode: ctx.opcode,
                format: query.format,
            })?;
        let p_dt = points
            .as_dense_dtype()
            .ok_or(OpSchemaError::UnsupportedDType {
                opcode: ctx.opcode,
                format: points.format,
            })?;
        FiveAxisNumericPolicy::SPATIAL_FP32_COORD.validate_coord_dtype(ctx.opcode, 0, q_dt)?;
        FiveAxisNumericPolicy::SPATIAL_FP32_COORD.validate_coord_dtype(ctx.opcode, 1, p_dt)?;

        let b = ctx
            .resolver
            .guard_equal(query.shape.dims[0], points.shape.dims[0])?;
        let _d = ctx
            .resolver
            .guard_equal(query.shape.dims[2], points.shape.dims[2])?;
        let k = SymDim::concrete(ctx.attr_i64_or("k", 16)?)?;
        let idx_shape = TensorShapeSpec::from_slice(&[b, query.shape.dims[1], k])?;
        ctx.push_output(TensorMetaSpec::dense(
            idx_shape,
            ScalarDType::I32,
            LayoutContract::Contiguous,
        ))?;
        if ctx.attr_bool_or("return_distances", true)? {
            ctx.push_output(TensorMetaSpec::dense(
                idx_shape,
                q_dt,
                LayoutContract::Contiguous,
            ))?;
        }
        Ok(())
    }

    /// 3D Gaussian Splatting rasterizer: enforces FP32 2D means & conics (`GATE-07`).
    pub fn infer_gaussian_splat_rasterize(ctx: &mut MetaInferenceContext<'_>) -> Result<(), OpSchemaError> {
        let means2d = *ctx.input(0)?;
        let dt = means2d.as_dense_dtype().ok_or(OpSchemaError::UnsupportedDType {
            opcode: ctx.opcode,
            format: means2d.format,
        })?;
        FiveAxisNumericPolicy::SPATIAL_FP32_COORD.validate_coord_dtype(ctx.opcode, 0, dt)?;
        let h = SymDim::concrete(ctx.attr_i64_or("height", 16)?)?;
        let w = SymDim::concrete(ctx.attr_i64_or("width", 16)?)?;
        let c3 = SymDim::concrete(3)?;
        ctx.push_output(TensorMetaSpec::dense(
            TensorShapeSpec::from_slice(&[h, w, c3])?,
            ScalarDType::F32,
            LayoutContract::Contiguous,
        ))?;
        ctx.push_output(TensorMetaSpec::dense(
            TensorShapeSpec::from_slice(&[h, w])?,
            ScalarDType::F32,
            LayoutContract::Contiguous,
        ))
    }

    /// Instant-NGP Multi-Resolution HashGrid encoding: enforces FP32 3D coordinates (`GATE-07`).
    pub fn infer_hash_grid_encode(ctx: &mut MetaInferenceContext<'_>) -> Result<(), OpSchemaError> {
        let coords = *ctx.input(0)?;
        if coords.shape.rank() != 2 {
            return Err(OpSchemaError::ShapeRankMismatch {
                expected: 2,
                actual: coords.shape.rank(),
            });
        }
        let dt = coords.as_dense_dtype().ok_or(OpSchemaError::UnsupportedDType {
            opcode: ctx.opcode,
            format: coords.format,
        })?;
        FiveAxisNumericPolicy::SPATIAL_FP32_COORD.validate_coord_dtype(ctx.opcode, 0, dt)?;
        let out_dim = SymDim::concrete(ctx.attr_i64_or("out_dim", 16)?)?;
        ctx.push_output(TensorMetaSpec::dense(
            TensorShapeSpec::from_slice(&[coords.shape.dims[0], out_dim])?,
            ScalarDType::F32,
            LayoutContract::Contiguous,
        ))
    }

    /// NeRF emission-absorption volumetric ray rendering: `(sigmas [R,S], rgbs [R,S,3]) -> (rgb [R,3], depth [R])`.
    pub fn infer_nerf_volume_render(ctx: &mut MetaInferenceContext<'_>) -> Result<(), OpSchemaError> {
        let sigmas = *ctx.input(0)?;
        if sigmas.shape.rank() != 2 {
            return Err(OpSchemaError::ShapeRankMismatch {
                expected: 2,
                actual: sigmas.shape.rank(),
            });
        }
        let dt = sigmas.as_dense_dtype().ok_or(OpSchemaError::UnsupportedDType {
            opcode: ctx.opcode,
            format: sigmas.format,
        })?;
        FiveAxisNumericPolicy::SPATIAL_FP32_COORD.validate_coord_dtype(ctx.opcode, 0, dt)?;
        let c3 = SymDim::concrete(3)?;
        ctx.push_output(TensorMetaSpec::dense(
            TensorShapeSpec::from_slice(&[sigmas.shape.dims[0], c3])?,
            ScalarDType::F32,
            LayoutContract::Contiguous,
        ))?;
        ctx.push_output(TensorMetaSpec::dense(
            TensorShapeSpec::from_slice(&[sigmas.shape.dims[0]])?,
            ScalarDType::F32,
            LayoutContract::Contiguous,
        ))
    }
}

impl OpMeta for SpatialIndexMetaRule {
    type Precomputed = ();
    const OPCODE: OpCode = opcodes::KNN;
    const FLAGS: OpFlags = OpFlags::PURE
        .union(OpFlags::IRREGULAR_GATHER)
        .union(OpFlags::FP32_COORD_REQUIRED);
    const LAYOUT: LayoutContract = LayoutContract::Contiguous;
    const ADJOINT: AdjointPolicy = AdjointPolicy::NonDifferentiable;
    const NUMERIC_POLICY: &'static FiveAxisNumericPolicy =
        &FiveAxisNumericPolicy::SPATIAL_FP32_COORD;
    const FEATURE_GATES: FeatureGateMask = FeatureGateMask::OPS_SPATIAL_INDEX;

    fn infer_meta(ctx: &mut MetaInferenceContext<'_>) -> Result<(), OpSchemaError> {
        Self::infer_knn(ctx)
    }
}

const _: () = {
    FiveAxisNumericPolicy::SPATIAL_FP32_COORD.assert_valid_for_flags(SpatialIndexMetaRule::FLAGS);
};
