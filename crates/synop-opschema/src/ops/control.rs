//! Module `018`: Structured Control Flow (`Cond`, `While`) & Linear-SSA Async Collectives
//! (`AllReduce`, `AllGather`, `ReduceScatter`, `AllToAll`, `Redistribute`).

use crate::descriptor::{FeatureGateMask, OpCode, OpFlags, OpSchemaError};
use crate::handles::{RegionId, ShardingSpecId, SymDim};
use crate::meta::{
    AdjointPolicy, LayoutContract, MetaInferenceContext, OpMeta, TensorMetaSpec, TensorShapeSpec,
};
use crate::policy::FiveAxisNumericPolicy;

/// Domain 5 (`CONTROL_COMM`: `0x0400..=0x04FF`) canonical opcodes.
pub mod opcodes {
    use crate::descriptor::OpCode;
    pub const COND: OpCode = OpCode(0x0400);
    pub const WHILE: OpCode = OpCode(0x0401);
    pub const ALL_REDUCE_START: OpCode = OpCode(0x0402);
    pub const ALL_GATHER_START: OpCode = OpCode(0x0403);
    pub const REDUCE_SCATTER_START: OpCode = OpCode(0x0404);
    pub const ALL_TO_ALL_START: OpCode = OpCode(0x0405);
    pub const COLLECTIVE_WAIT: OpCode = OpCode(0x0406);
    pub const REDISTRIBUTE: OpCode = OpCode(0x0407);
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum ControlOpKind {
    Cond = 0,
    While = 1,
    ScanRegion = 2,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct RegionSignature {
    pub region_id: RegionId,
    pub num_inputs: u16,
    pub num_outputs: u16,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct CondAttrs {
    pub true_region: RegionId,
    pub false_region: RegionId,
    pub num_outputs: u16,
    pub _pad: u16,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct WhileAttrs {
    pub cond_region: RegionId,
    pub body_region: RegionId,
    pub max_trips: u32,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum CollectiveOpKind {
    AllReduce = 0,
    AllGather = 1,
    ReduceScatter = 2,
    AllToAll = 3,
    Broadcast = 4,
    SendRecv = 5,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum ReduceCommOp {
    Sum = 0,
    Prod = 1,
    Min = 2,
    Max = 3,
    Avg = 4,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct CollectiveStartAttrs {
    pub kind: CollectiveOpKind,
    pub reduce_op: ReduceCommOp,
    pub axis: i8,
    pub _pad: u8,
    pub world_size: u32,
    pub group_id: u32,
}

/// Linear-SSA token consumption marker: every `CollectiveStart` handle must be waited exactly once.
#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct CollectiveWaitAttrs {
    pub token_slot: u32,
    pub release_comm_stream: bool,
    pub _pad: [u8; 3],
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct RedistributeAttrs {
    pub src_sharding: Option<ShardingSpecId>,
    pub dst_sharding: Option<ShardingSpecId>,
}

pub struct ControlCommMetaRule;

impl ControlCommMetaRule {
    pub fn infer_collective(ctx: &mut MetaInferenceContext<'_>) -> Result<(), OpSchemaError> {
        let x = *ctx.input(0)?;
        let world_size = ctx.attr_i64_or("world_size", 1)?;
        if world_size <= 0 {
            return Err(OpSchemaError::InvalidAttributeValue { name: "world_size" });
        }
        let ws_dim = SymDim::concrete(world_size)?;

        match ctx.opcode {
            opcodes::ALL_GATHER_START => {
                let ax = x.shape.normalize_axis(ctx.attr_i64_or("axis", 0)? as i32)?;
                let mut dims = x.shape.dims;
                dims[ax] = ctx.resolver.mul(dims[ax], ws_dim)?;
                let out_shape = TensorShapeSpec::from_slice(&dims[..x.shape.rank() as usize])?;
                ctx.push_output(TensorMetaSpec::new(
                    out_shape,
                    x.format,
                    LayoutContract::Contiguous,
                ))
            }
            opcodes::REDUCE_SCATTER_START => {
                let ax = x.shape.normalize_axis(ctx.attr_i64_or("axis", 0)? as i32)?;
                if let Some(d) = x.shape.dims[ax].as_concrete() {
                    if d % world_size != 0 {
                        return Err(OpSchemaError::DimMismatch {
                            axis: ax as u8,
                            lhs: x.shape.dims[ax],
                            rhs: ws_dim,
                        });
                    }
                }
                let mut dims = x.shape.dims;
                dims[ax] = ctx.resolver.floor_div(dims[ax], ws_dim)?;
                let out_shape = TensorShapeSpec::from_slice(&dims[..x.shape.rank() as usize])?;
                ctx.push_output(TensorMetaSpec::new(
                    out_shape,
                    x.format,
                    LayoutContract::Contiguous,
                ))
            }
            _ => ctx.push_output(x),
        }
    }
}

impl OpMeta for ControlCommMetaRule {
    type Precomputed = ();
    const OPCODE: OpCode = opcodes::ALL_REDUCE_START;
    const FLAGS: OpFlags = OpFlags::LAYOUT_CONTIGUOUS;
    const LAYOUT: LayoutContract = LayoutContract::Contiguous;
    const ADJOINT: AdjointPolicy = AdjointPolicy::LinearSelf;
    const NUMERIC_POLICY: &'static FiveAxisNumericPolicy = &FiveAxisNumericPolicy::PRESERVE_EXACT;
    const FEATURE_GATES: FeatureGateMask = FeatureGateMask::OPS_COMM;

    fn infer_meta(ctx: &mut MetaInferenceContext<'_>) -> Result<(), OpSchemaError> {
        Self::infer_collective(ctx)
    }
}
