//! Module `023`: Event-Driven / Spiking Neural Network Operators (`SpikeMatMul`, `HeavisideSurrogate`,
//! `LifStep`, `EligibilityTrace`) with `ADD_ONLY_ACCUM` + `SURROGATE_ADJOINT`.

use synop_dtype::{StorageFormat, SurrogateKind};

use crate::descriptor::{FeatureGateMask, OpCode, OpFlags, OpSchemaError};
use crate::meta::{
    AdjointPolicy, LayoutContract, MetaInferenceContext, OpMeta, TensorMetaSpec,
};
use crate::policy::FiveAxisNumericPolicy;

/// Domain 10 (`EVENT_DRIVEN`: `0x0900..=0x09FF`) canonical opcodes.
pub mod opcodes {
    use crate::descriptor::OpCode;
    pub const SPIKE_MATMUL: OpCode = OpCode(0x0900);
    pub const HEAVISIDE_SURROGATE: OpCode = OpCode(0x0901);
    pub const LIF_STEP: OpCode = OpCode(0x0902);
    pub const ELIGIBILITY_TRACE: OpCode = OpCode(0x0903);
    pub const AELIF_STEP: OpCode = OpCode(0x0904);
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum EventDrivenOpKind {
    SpikeMatMul = 0,
    HeavisideSurrogate = 1,
    LifStep = 2,
    EligibilityTrace = 3,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum SpikeResetMode {
    SubtractThreshold = 0,
    ZeroHardReset = 1,
    None = 2,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct SpikeMatMulAttrs {
    pub add_only_accum: bool,
    pub transpose_w: bool,
    pub bitpacked_spikes: bool,
    pub _pad: [u8; 5],
}
const _: () = assert!(core::mem::size_of::<SpikeMatMulAttrs>() == 8);

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HeavisideSurrogateAttrs {
    pub threshold: f32,
    pub surrogate: SurrogateKind,
    pub beta: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LifStepAttrs {
    pub decay_beta: f32,
    pub threshold: f32,
    pub reset_mode: SpikeResetMode,
    pub surrogate: SurrogateKind,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EligibilityTraceAttrs {
    pub tau_pre: f32,
    pub tau_post: f32,
    pub lr_mod: f32,
}

pub struct EventDrivenMetaRule;

impl EventDrivenMetaRule {
    /// HeavisideSurrogate: membrane potential `u[...]` -> `BitPacked1` spikes `[...]`.
    pub fn infer_heaviside(ctx: &mut MetaInferenceContext<'_>) -> Result<(), OpSchemaError> {
        let u = *ctx.input(0)?;
        ctx.push_output(TensorMetaSpec::new(
            u.shape,
            StorageFormat::BitPacked1,
            LayoutContract::Contiguous,
        ))
    }

    /// LIF step: `(input_current[...], v_mem[...]) -> (spikes BitPacked1[...], v_next[...])`.
    pub fn infer_lif_step(ctx: &mut MetaInferenceContext<'_>) -> Result<(), OpSchemaError> {
        let curr = *ctx.input(0)?;
        let v_mem = *ctx.input(1)?;
        let out_shape = curr.shape.broadcast_with(&v_mem.shape, ctx.resolver)?;
        ctx.push_output(TensorMetaSpec::new(
            out_shape,
            StorageFormat::BitPacked1,
            LayoutContract::Contiguous,
        ))?;
        ctx.push_output(TensorMetaSpec::new(
            out_shape,
            v_mem.format,
            LayoutContract::Contiguous,
        ))
    }

    /// AELIF (AdEx) step: `(current, v_prev, w_prev) -> (spikes, v_next, w_next, v_pre)`.
    pub fn infer_aelif_step(ctx: &mut MetaInferenceContext<'_>) -> Result<(), OpSchemaError> {
        let curr = *ctx.input(0)?;
        let v_mem = *ctx.input(1)?;
        let w_adapt = *ctx.input(2)?;
        let s1 = curr.shape.broadcast_with(&v_mem.shape, ctx.resolver)?;
        let out_shape = s1.broadcast_with(&w_adapt.shape, ctx.resolver)?;
        ctx.push_output(TensorMetaSpec::new(out_shape, v_mem.format, LayoutContract::Contiguous))?;
        ctx.push_output(TensorMetaSpec::new(out_shape, v_mem.format, LayoutContract::Contiguous))?;
        ctx.push_output(TensorMetaSpec::new(out_shape, w_adapt.format, LayoutContract::Contiguous))?;
        ctx.push_output(TensorMetaSpec::new(out_shape, v_mem.format, LayoutContract::Contiguous))
    }
}

impl OpMeta for EventDrivenMetaRule {
    type Precomputed = ();
    const OPCODE: OpCode = opcodes::HEAVISIDE_SURROGATE;
    /// Exact hex parity `0x0000_1003 = PURE | POINTWISE | SURROGATE_ADJOINT`.
    const FLAGS: OpFlags = OpFlags::PURE
        .union(OpFlags::POINTWISE)
        .union(OpFlags::SURROGATE_ADJOINT);
    const LAYOUT: LayoutContract = LayoutContract::Contiguous;
    const ADJOINT: AdjointPolicy = AdjointPolicy::Surrogate(SurrogateKind::ATan);
    const NUMERIC_POLICY: &'static FiveAxisNumericPolicy = &FiveAxisNumericPolicy::QUANT_MATMUL;
    const FEATURE_GATES: FeatureGateMask =
        FeatureGateMask::OPS_EVENT_DRIVEN.union(FeatureGateMask::DTYPE_BITPACKED1);

    fn infer_meta(ctx: &mut MetaInferenceContext<'_>) -> Result<(), OpSchemaError> {
        match ctx.opcode {
            opcodes::SPIKE_MATMUL => crate::ops::linalg::LinalgMetaRule::infer_matmul(ctx),
            opcodes::LIF_STEP => Self::infer_lif_step(ctx),
            _ => Self::infer_heaviside(ctx),
        }
    }
}

const _: () = {
    assert!(EventDrivenMetaRule::FLAGS.raw() == 0x0000_1003);
};
