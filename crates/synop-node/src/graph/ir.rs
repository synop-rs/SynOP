use napi::bindgen_prelude::*;
use napi_derive::napi;
use synop_compute::ActivationOp;
use synop_graph::{
    optimize_graph as rust_optimize_graph,
    GeneralFusionReport,
    GraphBuilder,
    IrGraph,
    IrNode,
    IrOp,
    MemoryPlan,
    MemoryPlanner,
    NodeId,
    PassReport,
    PointsToAliasDb,
    SlotSpec,
    StorageLoc,
    SynopModelContainer,
    ValueId,
    ValueMeta,
};
use crate::foundation::parse_dtype;
use crate::{cpu_ctx, NativeTensor};

pub(super) fn graph_err<E: std::fmt::Debug>(e: E) -> Error {
    Error::from_reason(format!("synop-graph error: {e:?}"))
}

fn parse_act(name: &str) -> Result<ActivationOp> {
    match name.to_ascii_lowercase().as_str() {
        "relu" => Ok(ActivationOp::Relu),
        "gelu" => Ok(ActivationOp::Gelu),
        "silu" | "swish" => Ok(ActivationOp::Silu),
        "sigmoid" => Ok(ActivationOp::Sigmoid),
        "tanh" => Ok(ActivationOp::Tanh),
        other => Err(Error::from_reason(format!("unknown activation '{other}'"))),
    }
}

pub(super) fn to_pass_report_info(rep: &PassReport) -> PassReportInfo {
    PassReportInfo {
        orig_live_ops: rep.orig_live_ops as u32,
        dce_removed: rep.dce_removed as u32,
        cse_deduped: rep.cse_deduped as u32,
        fused_add_rmsnorm: rep.fused_add_rmsnorm as u32,
        fused_bias_act: rep.fused_bias_act as u32,
        opt_live_ops: rep.opt_live_ops as u32,
    }
}

pub(super) fn to_general_fusion_report_info(rep: &GeneralFusionReport) -> GeneralFusionReportInfo {
    GeneralFusionReportInfo {
        regions_created: rep.regions_created as u32,
        nodes_absorbed: rep.nodes_absorbed as u32,
        elementwise_regions: rep.elementwise_regions as u32,
        rmsnorm_fused_regions: rep.rmsnorm_fused_regions as u32,
        fma_rewrites: rep.fma_rewrites as u32,
    }
}

// ============================================================================
// SSA ValueId, IR Inspection Objects, IrGraph & GraphBuilder
// ============================================================================

/// SSA Value handle inside a `GraphBuilder` (`synop_graph::ValueId`).
#[napi]
#[derive(Clone, Copy)]
pub struct NativeValueId {
    pub(super) inner: ValueId,
}

#[napi]
impl NativeValueId {
    #[napi(constructor)]
    pub fn new(id: u32) -> Self {
        Self { inner: ValueId(id) }
    }

    #[napi(getter)]
    pub fn id(&self) -> u32 {
        self.inner.0
    }

    #[napi]
    pub fn repr(&self) -> String {
        format!("ValueId({})", self.inner.0)
    }
}

#[napi(object)]
pub struct GraphNodeInfo {
    pub id: u32,
    pub op: String,
    pub outputs: Vec<u32>,
    pub alive: bool,
}

#[napi(object)]
pub struct GraphNodeDetailInfo {
    pub id: u32,
    pub op: String,
    pub outputs: Vec<u32>,
    pub alive: bool,
    pub checkpoint_group: Option<u32>,
    pub remat_epoch: u32,
}

#[napi(object)]
pub struct GraphValueInfo {
    pub value_id: u32,
    pub dims: Vec<i64>,
    pub dtype: String,
    pub numel: u32,
}

#[napi(object)]
pub struct GraphValueDetailInfo {
    pub value_id: u32,
    pub dims: Vec<i64>,
    pub dtype: String,
    pub numel: u32,
    pub producer: Option<u32>,
}

#[napi(object)]
pub struct SlotSpecInfo {
    pub slot: u32,
    pub numel: u32,
    pub dtype: String,
}

#[napi(object)]
pub struct MemoryPlanInfo {
    pub slot_count: u32,
    pub naive_intermediate_bytes: i64,
    pub planned_intermediate_bytes: i64,
    pub value_locations: Vec<String>,
}

#[napi(object)]
pub struct PassReportInfo {
    pub orig_live_ops: u32,
    pub dce_removed: u32,
    pub cse_deduped: u32,
    pub fused_add_rmsnorm: u32,
    pub fused_bias_act: u32,
    pub opt_live_ops: u32,
}

#[napi(object)]
pub struct GeneralFusionReportInfo {
    pub regions_created: u32,
    pub nodes_absorbed: u32,
    pub elementwise_regions: u32,
    pub rmsnorm_fused_regions: u32,
    pub fma_rewrites: u32,
}

#[napi(object)]
pub struct CompiledJitKernelDescriptor {
    pub fingerprint: BigInt,
    pub code_bytes: u32,
    pub mapped_bytes: u32,
    pub num_vregs: u32,
    pub spill_slots: u32,
    pub used_native_avx2: bool,
}

/// Static liveness slot-reuse memory plan handle (`synop_graph::MemoryPlan`).
#[napi]
#[derive(Clone)]
pub struct NativeMemoryPlan {
    pub(crate) inner: MemoryPlan,
}

#[napi]
impl NativeMemoryPlan {
    #[napi(factory)]
    pub fn from_graph(graph: &NativeIrGraph) -> Self {
        Self {
            inner: MemoryPlanner::plan(&graph.inner),
        }
    }

    #[napi(getter)]
    pub fn slot_count(&self) -> u32 {
        self.inner.slots.len() as u32
    }

    #[napi(getter)]
    pub fn naive_intermediate_bytes(&self) -> i64 {
        self.inner.naive_intermediate_bytes as i64
    }

    #[napi(getter)]
    pub fn planned_intermediate_bytes(&self) -> i64 {
        self.inner.planned_intermediate_bytes as i64
    }

    #[napi]
    pub fn inspect_slots(&self) -> Vec<SlotSpecInfo> {
        self.inner
            .slots
            .iter()
            .enumerate()
            .map(|(i, slot): (usize, &SlotSpec)| SlotSpecInfo {
                slot: i as u32,
                numel: slot.numel as u32,
                dtype: format!("{:?}", slot.dtype),
            })
            .collect()
    }

    #[napi]
    pub fn value_locations(&self) -> Vec<String> {
        self.inner
            .locations
            .iter()
            .map(|loc: &StorageLoc| format!("{loc:?}"))
            .collect()
    }

    #[napi]
    pub fn repr(&self) -> String {
        format!(
            "MemoryPlan(slots={}, naive_bytes={}, planned_bytes={})",
            self.inner.slots.len(),
            self.inner.naive_intermediate_bytes,
            self.inner.planned_intermediate_bytes
        )
    }
}

#[napi]
pub struct NativeIrGraph {
    pub(crate) inner: IrGraph,
}

#[napi]
impl NativeIrGraph {
    #[napi(getter)]
    pub fn num_nodes(&self) -> u32 {
        self.inner.nodes.len() as u32
    }

    #[napi(getter)]
    pub fn num_values(&self) -> u32 {
        self.inner.values.len() as u32
    }

    #[napi(getter)]
    pub fn live_compute_ops(&self) -> u32 {
        self.inner.live_compute_ops() as u32
    }

    #[napi]
    pub fn inspect_nodes(&self) -> Vec<GraphNodeInfo> {
        self.inner
            .nodes
            .iter()
            .map(|n: &IrNode| GraphNodeInfo {
                id: n.id.0,
                op: format!("{:?}", n.op),
                outputs: n.outputs.iter().map(|v| v.0).collect(),
                alive: n.alive,
            })
            .collect()
    }

    #[napi]
    pub fn inspect_nodes_detailed(&self) -> Vec<GraphNodeDetailInfo> {
        self.inner
            .nodes
            .iter()
            .map(|n: &IrNode| {
                let op: &IrOp = &n.op;
                GraphNodeDetailInfo {
                    id: n.id.0,
                    op: format!("{op:?}"),
                    outputs: n.outputs.iter().map(|v| v.0).collect(),
                    alive: n.alive,
                    checkpoint_group: n.checkpoint_group,
                    remat_epoch: n.remat_epoch,
                }
            })
            .collect()
    }

    #[napi]
    pub fn inspect_values(&self) -> Vec<GraphValueInfo> {
        self.inner
            .values
            .iter()
            .enumerate()
            .map(|(i, m): (usize, &ValueMeta)| GraphValueInfo {
                value_id: i as u32,
                dims: m.dims.clone(),
                dtype: format!("{:?}", m.dtype),
                numel: m.numel as u32,
            })
            .collect()
    }

    #[napi]
    pub fn inspect_values_detailed(&self) -> Vec<GraphValueDetailInfo> {
        self.inner
            .values
            .iter()
            .enumerate()
            .map(|(i, m): (usize, &ValueMeta)| GraphValueDetailInfo {
                value_id: i as u32,
                dims: m.dims.clone(),
                dtype: format!("{:?}", m.dtype),
                numel: m.numel as u32,
                producer: m.producer.map(|p: NodeId| p.0),
            })
            .collect()
    }

    #[napi]
    pub fn plan_memory(&self) -> MemoryPlanInfo {
        let mp: MemoryPlan = MemoryPlanner::plan(&self.inner);
        MemoryPlanInfo {
            slot_count: mp.slots.len() as u32,
            naive_intermediate_bytes: mp.naive_intermediate_bytes as i64,
            planned_intermediate_bytes: mp.planned_intermediate_bytes as i64,
            value_locations: mp.locations.iter().map(|l| format!("{l:?}")).collect(),
        }
    }

    #[napi]
    pub fn plan_memory_handle(&self) -> NativeMemoryPlan {
        NativeMemoryPlan {
            inner: MemoryPlanner::plan(&self.inner),
        }
    }

    #[napi]
    pub fn verify_alias_hazard_free(&self) -> Result<bool> {
        let mp = MemoryPlanner::plan(&self.inner);
        let db = PointsToAliasDb::analyze(&self.inner, &mp).map_err(graph_err)?;
        db.verify_hazard_free().map_err(graph_err)?;
        Ok(true)
    }

    #[napi]
    pub fn optimize(&self) -> PassReportInfo {
        let mut g = self.inner.clone();
        let rep = rust_optimize_graph(&mut g);
        to_pass_report_info(&rep)
    }

    #[napi]
    pub fn save_aot_bytes(&self) -> Result<Buffer> {
        let ctx = cpu_ctx()?;
        let bytes = SynopModelContainer::save_bytes(&self.inner, &ctx).map_err(graph_err)?;
        Ok(Buffer::from(bytes))
    }

    #[napi(factory)]
    pub fn load_aot_bytes(raw: Buffer) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let inner = SynopModelContainer::load_bytes(raw.as_ref(), &ctx).map_err(graph_err)?;
        Ok(Self { inner })
    }

    #[napi]
    pub fn repr(&self) -> String {
        format!(
            "IrGraph(nodes={}, values={}, live_ops={})",
            self.inner.nodes.len(),
            self.inner.values.len(),
            self.inner.live_compute_ops()
        )
    }
}

#[napi]
pub struct NativeGraphBuilder {
    inner: Option<GraphBuilder>,
}

impl Default for NativeGraphBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl NativeGraphBuilder {
    fn builder_mut(&mut self) -> Result<&mut GraphBuilder> {
        self.inner
            .as_mut()
            .ok_or_else(|| Error::from_reason("GraphBuilder already consumed by build()"))
    }
}

#[napi]
impl NativeGraphBuilder {
    #[napi(constructor)]
    pub fn new() -> Self {
        Self {
            inner: Some(GraphBuilder::new()),
        }
    }

    #[napi]
    pub fn input(&mut self, shape: Vec<i64>, dtype: Option<String>) -> Result<u32> {
        let dt = match dtype {
            Some(s) => parse_dtype(&s)?,
            None => synop_dtype::ScalarDType::F32,
        };
        Ok(self.builder_mut()?.input(&shape, dt).map_err(graph_err)?.0)
    }

    #[napi]
    pub fn param(&mut self, name: String, tensor: &NativeTensor) -> Result<u32> {
        Ok(self
            .builder_mut()?
            .param(name, tensor.tensor_ref()?.clone())
            .map_err(graph_err)?
            .0)
    }

    #[napi]
    pub fn add(&mut self, a: u32, b: u32) -> Result<u32> {
        Ok(self
            .builder_mut()?
            .add(ValueId(a), ValueId(b))
            .map_err(graph_err)?
            .0)
    }

    #[napi]
    pub fn sub(&mut self, a: u32, b: u32) -> Result<u32> {
        Ok(self
            .builder_mut()?
            .sub(ValueId(a), ValueId(b))
            .map_err(graph_err)?
            .0)
    }

    #[napi]
    pub fn mul(&mut self, a: u32, b: u32) -> Result<u32> {
        Ok(self
            .builder_mut()?
            .mul(ValueId(a), ValueId(b))
            .map_err(graph_err)?
            .0)
    }

    #[napi]
    pub fn scale(&mut self, x: u32, factor: f64) -> Result<u32> {
        Ok(self
            .builder_mut()?
            .scale(ValueId(x), factor as f32)
            .map_err(graph_err)?
            .0)
    }

    #[napi]
    pub fn matmul(&mut self, a: u32, b: u32, transpose_b: Option<bool>) -> Result<u32> {
        Ok(self
            .builder_mut()?
            .matmul(ValueId(a), ValueId(b), transpose_b.unwrap_or(false))
            .map_err(graph_err)?
            .0)
    }

    #[napi]
    pub fn activation(&mut self, x: u32, kind: Option<String>) -> Result<u32> {
        let op = parse_act(kind.as_deref().unwrap_or("silu"))?;
        Ok(self
            .builder_mut()?
            .activation(ValueId(x), op)
            .map_err(graph_err)?
            .0)
    }

    #[napi]
    pub fn rmsnorm(&mut self, x: u32, weight: u32, eps: Option<f64>) -> Result<u32> {
        Ok(self
            .builder_mut()?
            .rmsnorm(ValueId(x), ValueId(weight), eps.unwrap_or(1e-6) as f32)
            .map_err(graph_err)?
            .0)
    }

    #[napi]
    pub fn swiglu(&mut self, gate: u32, up: u32) -> Result<u32> {
        Ok(self
            .builder_mut()?
            .swiglu(ValueId(gate), ValueId(up))
            .map_err(graph_err)?
            .0)
    }

    #[napi]
    pub fn set_outputs(&mut self, outputs: Vec<u32>) -> Result<()> {
        let ids: Vec<ValueId> = outputs.into_iter().map(ValueId).collect();
        self.builder_mut()?.set_outputs(&ids);
        Ok(())
    }

    #[napi]
    pub fn build(&mut self) -> Result<NativeIrGraph> {
        let gb = self
            .inner
            .take()
            .ok_or_else(|| Error::from_reason("GraphBuilder already consumed"))?;
        Ok(NativeIrGraph {
            inner: gb.build().map_err(graph_err)?,
        })
    }
}
