//! Module `027`: Ragged Embedding / EmbeddingBag Lookup, Tiered Caching Hints, and Sharding Contracts.

use crate::descriptor::{FeatureGateMask, OpCode, OpFlags, OpSchemaError};
use crate::handles::SymDim;
use crate::meta::{
    AdjointPolicy, LayoutContract, MetaInferenceContext, OpMeta, TensorMetaSpec, TensorShapeSpec,
};
use crate::policy::FiveAxisNumericPolicy;

/// Domain 14 (`RAGGED_EMBED`: `0x0D00..=0x0DFF`) canonical opcodes.
pub mod opcodes {
    use crate::descriptor::OpCode;
    pub const EMBEDDING_LOOKUP: OpCode = OpCode(0x0D00);
    pub const RAGGED_EMBEDDING_BAG: OpCode = OpCode(0x0D01);
    pub const ENGRAM_MULTIHEAD_LOOKUP: OpCode = OpCode(0x0D02);
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum RaggedEmbedOpKind {
    EmbeddingLookup = 0,
    RaggedEmbeddingBag = 1,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum EmbeddingCombineMode {
    Sum = 0,
    Mean = 1,
    Max = 2,
    WeightedSum = 3,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum EmbeddingTierHint {
    HbmOnly = 0,
    UvmHostCache = 1,
    NvmeTiered = 2,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum EmbeddingShardStrategy {
    TableWise = 0,
    RowWise = 1,
    ColumnWise = 2,
    TableRowHybrid = 3,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct RaggedOffsetsContract {
    pub monotonic_non_decreasing: bool,
    pub starts_at_zero: bool,
    pub includes_sentinel_end: bool,
    pub _pad: u8,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct RaggedEmbeddingAttrs {
    pub combine: EmbeddingCombineMode,
    pub tier_hint: EmbeddingTierHint,
    pub shard_strategy: EmbeddingShardStrategy,
    pub offsets_contract: RaggedOffsetsContract,
    pub padding_idx: Option<i64>,
}

pub struct RaggedEmbedMetaRule;

impl RaggedEmbedMetaRule {
    /// Dense Embedding: `table[Vocab, D]`, `indices[*idx_shape]` -> `[*idx_shape, D]`.
    pub fn infer_lookup(ctx: &mut MetaInferenceContext<'_>) -> Result<(), OpSchemaError> {
        let table = *ctx.input(0)?;
        let indices = *ctx.input(1)?;
        if table.shape.rank() != 2 {
            return Err(OpSchemaError::ShapeRankMismatch {
                expected: 2,
                actual: table.shape.rank(),
            });
        }
        let ir = indices.shape.rank() as usize;
        if ir + 1 > TensorShapeSpec::MAX_RANK as usize {
            return Err(OpSchemaError::RankExceeded {
                rank: ir + 1,
                max_rank: TensorShapeSpec::MAX_RANK,
            });
        }
        let mut dims = [SymDim::ZERO; 8];
        for i in 0..ir {
            dims[i] = indices.shape.dims[i];
        }
        dims[ir] = table.shape.dims[1];
        let out_shape = TensorShapeSpec::from_slice(&dims[..ir + 1])?;
        ctx.push_output(TensorMetaSpec::new(
            out_shape,
            table.format,
            LayoutContract::Contiguous,
        ))
    }

    /// Ragged EmbeddingBag: `table[Vocab, D]`, `indices[TotalIdx]`, `offsets[B+1]` -> `[B, D]`.
    pub fn infer_ragged_bag(ctx: &mut MetaInferenceContext<'_>) -> Result<(), OpSchemaError> {
        let table = *ctx.input(0)?;
        let _indices = *ctx.input(1)?;
        let offsets = *ctx.input(2)?;
        if table.shape.rank() != 2 || offsets.shape.rank() != 1 {
            return Err(OpSchemaError::ShapeRankMismatch {
                expected: 2,
                actual: table.shape.rank(),
            });
        }
        let b = ctx.resolver.sub(offsets.shape.dims[0], SymDim::ONE)?;
        let out_shape = TensorShapeSpec::from_slice(&[b, table.shape.dims[1]])?;
        ctx.push_output(TensorMetaSpec::new(
            out_shape,
            table.format,
            LayoutContract::Contiguous,
        ))
    }
    /// Engram O(1) Multi-Head N-Gram Lookup: `table[TotalEntries, D_mem]`, `slot_indices[N_tok, K_heads]` -> `[N_tok, D_mem]`.
    pub fn infer_engram_lookup(ctx: &mut MetaInferenceContext<'_>) -> Result<(), OpSchemaError> {
        let table = *ctx.input(0)?;
        let slots = *ctx.input(1)?;
        if table.shape.rank() != 2 || slots.shape.rank() != 2 {
            return Err(OpSchemaError::ShapeRankMismatch {
                expected: 2,
                actual: slots.shape.rank(),
            });
        }
        let out_shape = TensorShapeSpec::from_slice(&[slots.shape.dims[0], table.shape.dims[1]])?;
        ctx.push_output(TensorMetaSpec::new(
            out_shape,
            table.format,
            LayoutContract::Contiguous,
        ))
    }
}

impl OpMeta for RaggedEmbedMetaRule {
    type Precomputed = ();
    const OPCODE: OpCode = opcodes::RAGGED_EMBEDDING_BAG;
    const FLAGS: OpFlags = OpFlags::PURE.union(OpFlags::IRREGULAR_GATHER);
    const LAYOUT: LayoutContract = LayoutContract::Contiguous;
    const ADJOINT: AdjointPolicy = AdjointPolicy::AlgebraicVjp;
    const NUMERIC_POLICY: &'static FiveAxisNumericPolicy = &FiveAxisNumericPolicy::STANDARD_MIXED;
    const FEATURE_GATES: FeatureGateMask = FeatureGateMask::OPS_RAGGED_EMBED;

    fn infer_meta(ctx: &mut MetaInferenceContext<'_>) -> Result<(), OpSchemaError> {
        match ctx.opcode {
            opcodes::EMBEDDING_LOOKUP => Self::infer_lookup(ctx),
            opcodes::ENGRAM_MULTIHEAD_LOOKUP => Self::infer_engram_lookup(ctx),
            _ => Self::infer_ragged_bag(ctx),
        }
    }
}
