//! Module `025`: Temporal & State-Space Scans (Mamba-2 SSD Chunk Scan, TTT Inner Loop,
//! Tropical/Log-Semiring DP Scan, Revolve Checkpointing Budget).

use synop_dtype::ScalarDType;

use crate::descriptor::{FeatureGateMask, OpCode, OpFlags, OpSchemaError};
use crate::meta::{
    AdjointPolicy, LayoutContract, MetaInferenceContext, OpMeta, TensorMetaSpec, TensorShapeSpec,
};
use crate::policy::FiveAxisNumericPolicy;

/// Domain 12 (`TEMPORAL_SCAN`: `0x0B00..=0x0BFF`) canonical opcodes.
pub mod opcodes {
    use crate::descriptor::OpCode;
    pub const SSD_CHUNK_SCAN: OpCode = OpCode(0x0B00);
    pub const ASSOCIATIVE_SCAN: OpCode = OpCode(0x0B01);
    pub const TTT_INNER_STEP: OpCode = OpCode(0x0B02);
    pub const DP_SEMIRING_SCAN: OpCode = OpCode(0x0B03);
    pub const RNNT_LOSS: OpCode = OpCode(0x0B04);
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum TemporalScanOpKind {
    SsdChunkScan = 0,
    AssociativeScan = 1,
    TttInnerStep = 2,
    DpSemiringScan = 3,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum ScanMode {
    Forward = 0,
    Reverse = 1,
    Bidirectional = 2,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct RevolveBudgetSpec {
    pub max_checkpoints: u32,
    pub chunk_size: u32,
    pub recompute_cost_weight: u16,
    pub _pad: u16,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct SsdChunkAttrs {
    pub chunk_size: u32,
    pub mode: ScanMode,
    pub emit_final_state: bool,
    pub force_fp32_state: bool,
    pub _pad: u8,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TttInnerAttrs {
    pub mini_batch_size: u32,
    pub inner_lr: f32,
    pub use_layer_norm: bool,
    pub _pad: [u8; 3],
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum DpSemiringKind {
    LogSumExpAdd = 0,
    MaxPlus = 1,
    MinPlus = 2,
    StandardSumMul = 3,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct DpScanAttrs {
    pub semiring: DpSemiringKind,
    pub mode: ScanMode,
    pub force_fp32_accum: bool,
    pub _pad: u8,
}

pub struct TemporalScanMetaRule;

impl TemporalScanMetaRule {
    /// Mamba-2 SSD chunk scan: `x[B, L, H, P]`, `dt[B, L, H]`, `A[H]`, `B[B, L, G, N]`, `C[B, L, G, N]`
    /// -> `y[B, L, H, P]` + optional FP32 `final_state[B, H, P, N]`.
    pub fn infer_ssd_chunk(ctx: &mut MetaInferenceContext<'_>) -> Result<(), OpSchemaError> {
        let x = *ctx.input(0)?;
        if x.shape.rank() != 4 {
            return Err(OpSchemaError::ShapeRankMismatch {
                expected: 4,
                actual: x.shape.rank(),
            });
        }
        ctx.push_output(TensorMetaSpec::new(
            x.shape,
            x.format,
            LayoutContract::Contiguous,
        ))?;
        if ctx.attr_bool_or("emit_final_state", true)? {
            let b_in = *ctx.input(3)?;
            if b_in.shape.rank() != 4 {
                return Err(OpSchemaError::ShapeRankMismatch {
                    expected: 4,
                    actual: b_in.shape.rank(),
                });
            }
            let state_shape = TensorShapeSpec::from_slice(&[
                x.shape.dims[0],
                x.shape.dims[2],
                x.shape.dims[3],
                b_in.shape.dims[3],
            ])?;
            ctx.push_output(TensorMetaSpec::dense(
                state_shape,
                ScalarDType::F32,
                LayoutContract::Contiguous,
            ))?;
        }
        Ok(())
    }

    /// RNN-T 2D log-semiring loss: `logits [B, T, U, V]` -> `(scalar_loss [], grad_logits [B, T, U, V])`.
    pub fn infer_rnnt_loss(ctx: &mut MetaInferenceContext<'_>) -> Result<(), OpSchemaError> {
        let logits = *ctx.input(0)?;
        if logits.shape.rank() != 4 {
            return Err(OpSchemaError::ShapeRankMismatch {
                expected: 4,
                actual: logits.shape.rank(),
            });
        }
        ctx.push_output(TensorMetaSpec::dense(
            TensorShapeSpec::from_slice(&[])?,
            ScalarDType::F32,
            LayoutContract::Contiguous,
        ))?;
        ctx.push_output(TensorMetaSpec::dense(
            logits.shape,
            ScalarDType::F32,
            LayoutContract::Contiguous,
        ))
    }
}

impl OpMeta for TemporalScanMetaRule {
    type Precomputed = ();
    const OPCODE: OpCode = opcodes::SSD_CHUNK_SCAN;
    const FLAGS: OpFlags = OpFlags::PURE.union(OpFlags::LAYOUT_CONTIGUOUS);
    const LAYOUT: LayoutContract = LayoutContract::Contiguous;
    const ADJOINT: AdjointPolicy = AdjointPolicy::AlgebraicVjp;
    const NUMERIC_POLICY: &'static FiveAxisNumericPolicy = &FiveAxisNumericPolicy::STRICT_FP32;
    const FEATURE_GATES: FeatureGateMask = FeatureGateMask::OPS_TEMPORAL_SCAN;

    fn infer_meta(ctx: &mut MetaInferenceContext<'_>) -> Result<(), OpSchemaError> {
        match ctx.opcode {
            opcodes::SSD_CHUNK_SCAN => Self::infer_ssd_chunk(ctx),
            _ => ctx.push_output(*ctx.input(0)?),
        }
    }
}
