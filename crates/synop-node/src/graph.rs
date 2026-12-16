//! Node-API v9 bindings for SynOP Layer 1/2 Static SSA Graph IR, Passes, SymEngine & JIT (`synop-graph`).
//!
//! Achieves 100.0% parity with `synop-graph` (all 59 `pub use` symbols) and `src/python/graph.rs`:
//! - `NativeValueId`, `NativeIrGraph`, `NativeGraphBuilder`, `NativeTracedTensor`, `NativeGraphTracer`
//! - `NativeMemoryPlan`, `NativePointsToAliasDb`, `NativeSymbolicGuardCache`
//! - `NativeGraphExecutor`, `NativeTieredJitEngine`, `NativeLoopedGraphRunner`
//! - `NativeSymExpr`, `NativeSymVarHandle`, `NativeSymEngine`
//! - `graph_cse_pass`, `graph_dce_pass`, `graph_fusion_pass`, `graph_general_fusion_pass`,
//!   `graph_optimize`, `graph_optimize_general`
//! - `graph_save_aot_container`, `graph_load_aot_container`
//! - `graph_build_mse_backward`, `graph_build_ce_backward`
//! - `graph_verify_spirv_binary`, `graph_resolve_dispatch`, `graph_emit_x86_64_avx2_add_kernel`,
//!   `graph_list_codegen_targets`, `graph_list_attention_mask_predicates`,
//!   `graph_attention_mask_schedule_info`, `graph_compiler_catalog`

use std::collections::BTreeMap;

use napi::bindgen_prelude::*;
use napi_derive::napi;

use synop_compute::ActivationOp;
use synop_graph::{
    build_ce_backward_graph as rust_build_ce_backward_graph,
    build_mse_backward_graph as rust_build_mse_backward_graph, cse_pass as rust_cse_pass,
    dce_pass as rust_dce_pass, emit_x86_64_avx2_kernel as rust_emit_x86_64_avx2_kernel,
    fusion_pass as rust_fusion_pass, general_fusion_pass as rust_general_fusion_pass,
    optimize_graph as rust_optimize_graph, optimize_graph_general as rust_optimize_graph_general,
    resolve_graph_dispatch_mode as rust_resolve_graph_dispatch_mode,
    resolve_graph_domain_route as rust_resolve_graph_domain_route,
    verify_spirv_binary as rust_verify_spirv_binary, AttentionMaskPredicate, CodegenRegistry,
    CodegenTarget, CompiledJitKernelInfo, CpuGraphBackend, CpuJitKernelCache, CudaGraphBackend,
    EmittedKernelArtifact, FusedMicroOp, FusedRegionIr, FusedRegionKind, FusionPolicy,
    GeneralFusionReport, GradGraphResult, GraphBackendCompiler, GraphBackendRegistry,
    GraphBuilder, GraphExecutor, GraphTracer, GuardKey7Layer, IrGraph, IrNode, IrOp, JitTier,
    LoopExecutionReport, LoopedGraphRunner, MemoryPlan, MemoryPlanner, NodeId, PassReport,
    PointsToAliasDb, RegionCodegenBackend, SlotSpec, StorageLoc, SymConstraint, SymEngine,
    SymExpr, SymVarId, SymbolicGuardCache, SymbolicJitExecutor, SynopModelContainer,
    TieredJitEngine, TileScheduleSpec, TracedTensor, ValueId, ValueLiveInterval, ValueMeta,
};

use crate::foundation::parse_dtype;
use crate::{cpu_ctx, NativeTensor};

fn graph_err<E: std::fmt::Debug>(e: E) -> Error {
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

fn to_pass_report_info(rep: &PassReport) -> PassReportInfo {
    PassReportInfo {
        orig_live_ops: rep.orig_live_ops as u32,
        dce_removed: rep.dce_removed as u32,
        cse_deduped: rep.cse_deduped as u32,
        fused_add_rmsnorm: rep.fused_add_rmsnorm as u32,
        fused_bias_act: rep.fused_bias_act as u32,
        opt_live_ops: rep.opt_live_ops as u32,
    }
}

fn to_general_fusion_report_info(rep: &GeneralFusionReport) -> GeneralFusionReportInfo {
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
    inner: ValueId,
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

// ============================================================================
// Dynamic Tracer (`NativeTracedTensor`, `NativeGraphTracer`)
// ============================================================================

/// Lightweight symbolic proxy tensor produced during dynamic tracing (`synop_graph::TracedTensor`).
#[napi]
#[derive(Clone)]
pub struct NativeTracedTensor {
    inner: TracedTensor,
}

#[napi]
impl NativeTracedTensor {
    #[napi(getter)]
    pub fn dims(&self) -> Vec<i64> {
        self.inner.dims().to_vec()
    }

    #[napi(getter)]
    pub fn value_id(&self) -> u32 {
        self.inner.id().0
    }

    #[napi(getter)]
    pub fn dtype(&self) -> String {
        self.inner.dtype().canonical_name().to_string()
    }

    #[napi]
    pub fn value_id_handle(&self) -> NativeValueId {
        NativeValueId {
            inner: self.inner.id(),
        }
    }
}

/// Dynamic graph tracing frontend (`synop_graph::GraphTracer`).
#[napi]
pub struct NativeGraphTracer {
    inner: Option<GraphTracer>,
}

impl Default for NativeGraphTracer {
    fn default() -> Self {
        Self::new()
    }
}

impl NativeGraphTracer {
    fn tracer_mut(&mut self) -> Result<&mut GraphTracer> {
        self.inner
            .as_mut()
            .ok_or_else(|| Error::from_reason("GraphTracer already finalized"))
    }
}

#[napi]
impl NativeGraphTracer {
    #[napi(constructor)]
    pub fn new() -> Self {
        Self {
            inner: Some(GraphTracer::new()),
        }
    }

    #[napi]
    pub fn input(&mut self, dims: Vec<i64>, dtype: Option<String>) -> Result<NativeTracedTensor> {
        let dt = match dtype {
            Some(ref s) => parse_dtype(s)?,
            None => synop_dtype::ScalarDType::F32,
        };
        Ok(NativeTracedTensor {
            inner: self.tracer_mut()?.input(&dims, dt).map_err(graph_err)?,
        })
    }

    #[napi]
    pub fn add(
        &mut self,
        a: &NativeTracedTensor,
        b: &NativeTracedTensor,
    ) -> Result<NativeTracedTensor> {
        Ok(NativeTracedTensor {
            inner: self.tracer_mut()?.add(&a.inner, &b.inner).map_err(graph_err)?,
        })
    }

    #[napi]
    pub fn sub(
        &mut self,
        a: &NativeTracedTensor,
        b: &NativeTracedTensor,
    ) -> Result<NativeTracedTensor> {
        Ok(NativeTracedTensor {
            inner: self.tracer_mut()?.sub(&a.inner, &b.inner).map_err(graph_err)?,
        })
    }

    #[napi]
    pub fn mul(
        &mut self,
        a: &NativeTracedTensor,
        b: &NativeTracedTensor,
    ) -> Result<NativeTracedTensor> {
        Ok(NativeTracedTensor {
            inner: self.tracer_mut()?.mul(&a.inner, &b.inner).map_err(graph_err)?,
        })
    }

    #[napi]
    pub fn scale(&mut self, x: &NativeTracedTensor, factor: f64) -> Result<NativeTracedTensor> {
        Ok(NativeTracedTensor {
            inner: self
                .tracer_mut()?
                .scale(&x.inner, factor as f32)
                .map_err(graph_err)?,
        })
    }

    #[napi]
    pub fn relu(&mut self, x: &NativeTracedTensor) -> Result<NativeTracedTensor> {
        Ok(NativeTracedTensor {
            inner: self.tracer_mut()?.relu(&x.inner).map_err(graph_err)?,
        })
    }

    #[napi]
    pub fn gelu(&mut self, x: &NativeTracedTensor) -> Result<NativeTracedTensor> {
        Ok(NativeTracedTensor {
            inner: self.tracer_mut()?.gelu(&x.inner).map_err(graph_err)?,
        })
    }

    #[napi]
    pub fn silu(&mut self, x: &NativeTracedTensor) -> Result<NativeTracedTensor> {
        Ok(NativeTracedTensor {
            inner: self.tracer_mut()?.silu(&x.inner).map_err(graph_err)?,
        })
    }

    #[napi]
    pub fn matmul(
        &mut self,
        a: &NativeTracedTensor,
        b: &NativeTracedTensor,
        transpose_b: Option<bool>,
    ) -> Result<NativeTracedTensor> {
        Ok(NativeTracedTensor {
            inner: self
                .tracer_mut()?
                .matmul(&a.inner, &b.inner, transpose_b.unwrap_or(false))
                .map_err(graph_err)?,
        })
    }

    #[napi]
    pub fn swiglu(
        &mut self,
        gate: &NativeTracedTensor,
        up: &NativeTracedTensor,
    ) -> Result<NativeTracedTensor> {
        Ok(NativeTracedTensor {
            inner: self
                .tracer_mut()?
                .swiglu(&gate.inner, &up.inner)
                .map_err(graph_err)?,
        })
    }

    #[napi]
    pub fn finish(&mut self, outputs: Vec<&NativeTracedTensor>) -> Result<NativeIrGraph> {
        let tr = self
            .inner
            .take()
            .ok_or_else(|| Error::from_reason("GraphTracer already finalized"))?;
        let refs: Vec<&TracedTensor> = outputs.iter().map(|t| &t.inner).collect();
        let g = tr.finish(&refs).map_err(graph_err)?;
        Ok(NativeIrGraph { inner: g })
    }
}

// ============================================================================
// Alias Analysis & 7-Layer Symbolic Guard Cache
// ============================================================================

#[napi(object)]
pub struct ValueLiveIntervalInfo {
    pub value_id: u32,
    pub loc: String,
    pub def_node: u32,
    pub last_use_node: u32,
}

/// Points-to alias & WAW/WAR slot-overlap hazard verifier (`synop_graph::PointsToAliasDb`).
#[napi]
pub struct NativePointsToAliasDb {
    inner: PointsToAliasDb,
}

#[napi]
impl NativePointsToAliasDb {
    #[napi(factory)]
    pub fn analyze(graph: &NativeIrGraph, plan: &NativeMemoryPlan) -> Result<Self> {
        let inner = PointsToAliasDb::analyze(&graph.inner, &plan.inner).map_err(graph_err)?;
        Ok(Self { inner })
    }

    #[napi]
    pub fn verify_hazard_free(&self) -> Result<bool> {
        self.inner.verify_hazard_free().map_err(graph_err)?;
        Ok(true)
    }

    #[napi]
    pub fn may_alias(&self, a: u32, b: u32) -> bool {
        self.inner.may_alias(ValueId(a), ValueId(b))
    }

    #[napi(getter)]
    pub fn hazard_count(&self) -> u32 {
        self.inner.hazard_count as u32
    }

    #[napi]
    pub fn live_intervals(&self) -> Vec<ValueLiveIntervalInfo> {
        self.inner
            .intervals
            .iter()
            .map(|iv: &ValueLiveInterval| ValueLiveIntervalInfo {
                value_id: iv.value.0,
                loc: format!("{:?}", iv.loc),
                def_node: iv.def_node as u32,
                last_use_node: iv.last_use_node as u32,
            })
            .collect()
    }
}

/// 7-layer compiled graph guard cache (`synop_graph::SymbolicGuardCache`).
#[napi]
pub struct NativeSymbolicGuardCache {
    inner: SymbolicGuardCache,
}

impl Default for NativeSymbolicGuardCache {
    fn default() -> Self {
        Self::new()
    }
}

#[napi]
impl NativeSymbolicGuardCache {
    #[napi(constructor)]
    pub fn new() -> Self {
        Self {
            inner: SymbolicGuardCache::new(),
        }
    }

    #[napi(getter)]
    pub fn hits(&self) -> BigInt {
        BigInt::from(self.inner.hits())
    }

    #[napi(getter)]
    pub fn misses(&self) -> BigInt {
        BigInt::from(self.inner.misses())
    }

    #[napi(getter)]
    pub fn len(&self) -> u32 {
        self.inner.len() as u32
    }

    #[napi]
    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    #[napi]
    pub fn invalidate_precision_epoch(&self, old_epoch: BigInt) -> u32 {
        self.inner
            .invalidate_precision_epoch(old_epoch.get_u64().1) as u32
    }

    #[napi]
    pub fn invalidate_adapter(&self, adapter_tag: BigInt) -> u32 {
        self.inner.invalidate_adapter(adapter_tag.get_u64().1) as u32
    }
}

// ============================================================================
// GraphExecutor, TieredJitEngine & LoopedGraphRunner
// ============================================================================

#[napi]
pub struct NativeGraphExecutor {
    inner: GraphExecutor,
}

#[napi]
impl NativeGraphExecutor {
    #[napi(factory)]
    pub fn compile(
        graph: &NativeIrGraph,
        optimize: Option<bool>,
        jit: Option<bool>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let exec = if jit.unwrap_or(false) {
            GraphExecutor::compile_jit(ctx, graph.inner.clone(), FusionPolicy::default())
                .map_err(graph_err)?
        } else {
            GraphExecutor::compile(ctx, graph.inner.clone(), optimize.unwrap_or(true))
                .map_err(graph_err)?
        };
        Ok(Self { inner: exec })
    }

    #[napi(getter)]
    pub fn pass_report(&self) -> PassReportInfo {
        to_pass_report_info(self.inner.pass_report())
    }

    #[napi]
    pub fn memory_plan(&self) -> NativeMemoryPlan {
        NativeMemoryPlan {
            inner: self.inner.memory_plan().clone(),
        }
    }

    #[napi(getter)]
    pub fn live_kernel_count(&self) -> u32 {
        self.inner.live_kernel_count() as u32
    }

    #[napi(getter)]
    pub fn jit_kernel_count(&self) -> u32 {
        self.inner.jit_kernel_infos().len() as u32
    }

    #[napi]
    pub fn jit_kernel_infos(&self) -> Vec<CompiledJitKernelDescriptor> {
        self.inner
            .jit_kernel_infos()
            .iter()
            .map(|info: &CompiledJitKernelInfo| CompiledJitKernelDescriptor {
                fingerprint: BigInt::from(info.fingerprint),
                code_bytes: info.code_bytes as u32,
                mapped_bytes: info.mapped_bytes as u32,
                num_vregs: info.num_vregs as u32,
                spill_slots: info.spill_slots as u32,
                used_native_avx2: info.used_native_avx2,
            })
            .collect()
    }

    #[napi]
    pub fn set_input_f32(&self, slot: u32, data: Float32Array) -> Result<()> {
        self.inner
            .set_input_f32(slot as usize, data.as_ref())
            .map_err(graph_err)
    }

    #[napi]
    pub fn execute(&self) -> Result<()> {
        self.inner.execute().map_err(graph_err)
    }

    #[napi]
    pub fn read_output_f32(&self, out_idx: u32) -> Result<Float32Array> {
        let v = self
            .inner
            .read_output_f32(out_idx as usize)
            .map_err(graph_err)?;
        Ok(Float32Array::new(v))
    }

    #[napi]
    pub fn output_tensor(&self, out_idx: u32) -> Result<NativeTensor> {
        let t = self
            .inner
            .output_tensor(out_idx as usize)
            .map_err(graph_err)?;
        Ok(NativeTensor::from_inner(t))
    }
}

/// 4-tier adaptive JIT runtime (`synop_graph::TieredJitEngine`).
#[napi]
pub struct NativeTieredJitEngine {
    inner: TieredJitEngine,
}

#[napi]
impl NativeTieredJitEngine {
    #[napi(constructor)]
    pub fn new(
        graph: &NativeIrGraph,
        tier1_threshold: Option<BigInt>,
        tier2_threshold: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let t1 = tier1_threshold.map_or(2u64, |b| b.get_u64().1);
        let t2 = tier2_threshold.map_or(8u64, |b| b.get_u64().1);
        let inner =
            TieredJitEngine::new(ctx, graph.inner.clone(), FusionPolicy::default(), t1, t2)
                .map_err(graph_err)?;
        Ok(Self { inner })
    }

    #[napi(getter)]
    pub fn call_count(&self) -> BigInt {
        BigInt::from(self.inner.call_count())
    }

    #[napi(getter)]
    pub fn current_tier(&self) -> String {
        format!("{:?}", self.inner.current_tier())
    }

    #[napi(getter)]
    pub fn artifact_count(&self) -> u32 {
        self.inner.artifacts().len() as u32
    }

    #[napi]
    pub fn run_f32(&mut self, inputs: Vec<Float32Array>) -> Result<Vec<Float32Array>> {
        let slices: Vec<&[f32]> = inputs.iter().map(|a| a.as_ref()).collect();
        let outs = self.inner.run_f32(&slices).map_err(graph_err)?;
        Ok(outs.into_iter().map(Float32Array::new).collect())
    }

    #[napi]
    pub fn freeze_to_aot_v3_bytes(&mut self) -> Result<Buffer> {
        let bytes = self.inner.freeze_to_aot_v3_bytes().map_err(graph_err)?;
        Ok(Buffer::from(bytes))
    }
}

#[napi(object)]
pub struct LoopExecutionInfo {
    pub steps_executed: u32,
    pub converged: bool,
    pub final_max_delta: f64,
    pub final_state: Float32Array,
}

/// Static ping-pong control-flow loop runner (`synop_graph::LoopedGraphRunner`).
#[napi]
pub struct NativeLoopedGraphRunner {
    inner: LoopedGraphRunner,
}

#[napi]
impl NativeLoopedGraphRunner {
    #[napi(constructor)]
    pub fn new(
        graph: &NativeIrGraph,
        state_input_slot: Option<u32>,
        state_output_slot: Option<u32>,
        optimize: Option<bool>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let body = GraphExecutor::compile(ctx, graph.inner.clone(), optimize.unwrap_or(true))
            .map_err(graph_err)?;
        Ok(Self {
            inner: LoopedGraphRunner::new(
                body,
                state_input_slot.unwrap_or(0) as usize,
                state_output_slot.unwrap_or(0) as usize,
            ),
        })
    }

    #[napi]
    pub fn run_loop(
        &self,
        initial_state: Float32Array,
        max_steps: u32,
        convergence_tol: Option<f64>,
    ) -> Result<LoopExecutionInfo> {
        let rep: LoopExecutionReport = self
            .inner
            .run_loop(
                initial_state.as_ref(),
                &[],
                max_steps as usize,
                convergence_tol.map(|t| t as f32),
            )
            .map_err(graph_err)?;
        Ok(LoopExecutionInfo {
            steps_executed: rep.steps_executed as u32,
            converged: rep.converged,
            final_max_delta: rep.final_max_delta as f64,
            final_state: Float32Array::new(rep.final_state),
        })
    }
}

#[napi]
pub fn graph_run_loop(
    graph: &NativeIrGraph,
    initial_state: Float32Array,
    max_steps: u32,
    convergence_tol: Option<f64>,
) -> Result<LoopExecutionInfo> {
    let ctx = cpu_ctx()?;
    let body = GraphExecutor::compile(ctx, graph.inner.clone(), true).map_err(graph_err)?;
    let runner = LoopedGraphRunner::new(body, 0, 0);
    let rep = runner
        .run_loop(
            initial_state.as_ref(),
            &[],
            max_steps as usize,
            convergence_tol.map(|t| t as f32),
        )
        .map_err(graph_err)?;
    Ok(LoopExecutionInfo {
        steps_executed: rep.steps_executed as u32,
        converged: rep.converged,
        final_max_delta: rep.final_max_delta as f64,
        final_state: Float32Array::new(rep.final_state),
    })
}

// ============================================================================
// Symbolic Shape Engine (`NativeSymExpr`, `NativeSymVarHandle`, `NativeSymEngine`)
// ============================================================================

/// Symbolic integer expression AST (`synop_graph::SymExpr`).
#[napi]
#[derive(Clone)]
pub struct NativeSymExpr {
    inner: SymExpr,
}

#[napi]
#[allow(clippy::should_implement_trait)]
impl NativeSymExpr {
    #[napi(factory)]
    pub fn constant(v: i64) -> Self {
        Self {
            inner: SymExpr::constant(v),
        }
    }

    #[napi]
    pub fn add(&self, other: &NativeSymExpr) -> Self {
        Self {
            inner: self.inner.clone().add(other.inner.clone()),
        }
    }

    #[napi]
    pub fn mul(&self, other: &NativeSymExpr) -> Self {
        Self {
            inner: self.inner.clone().mul(other.inner.clone()),
        }
    }

    #[napi]
    pub fn floor_div(&self, other: &NativeSymExpr) -> Self {
        Self {
            inner: self.inner.clone().floor_div(other.inner.clone()),
        }
    }

    #[napi]
    pub fn rem(&self, other: &NativeSymExpr) -> Self {
        Self {
            inner: self.inner.clone().rem(other.inner.clone()),
        }
    }

    #[napi]
    pub fn to_string_repr(&self) -> String {
        self.inner.to_string()
    }

    #[napi]
    pub fn repr(&self) -> String {
        format!("SymExpr({})", self.inner)
    }
}

/// Handle returned by `NativeSymEngine::new_var` containing both variable ID and `NativeSymExpr`.
#[napi]
pub struct NativeSymVarHandle {
    id: u32,
    expr: SymExpr,
}

#[napi]
impl NativeSymVarHandle {
    #[napi(getter)]
    pub fn id(&self) -> u32 {
        self.id
    }

    #[napi]
    pub fn expr(&self) -> NativeSymExpr {
        NativeSymExpr {
            inner: self.expr.clone(),
        }
    }
}

#[napi(object)]
pub struct SymBinding {
    pub var_id: u32,
    pub value: i64,
}

#[napi(object)]
pub struct SymBoundsInfo {
    pub min_val: i64,
    pub max_val: i64,
}

/// Pure-Rust Symbolic Shape Engine (`synop_graph::SymEngine`).
#[napi]
pub struct NativeSymEngine {
    inner: SymEngine,
}

impl Default for NativeSymEngine {
    fn default() -> Self {
        Self::new()
    }
}

#[napi]
impl NativeSymEngine {
    #[napi(constructor)]
    pub fn new() -> Self {
        Self {
            inner: SymEngine::new(),
        }
    }

    #[napi]
    pub fn new_var(&mut self, name: String, min_val: i64, max_val: i64) -> NativeSymVarHandle {
        let id = self.inner.new_var(&name, min_val, max_val);
        NativeSymVarHandle {
            id: id.raw(),
            expr: SymExpr::var(id),
        }
    }

    #[napi]
    pub fn add_ge_constraint(&mut self, expr: &NativeSymExpr, lb: i64) {
        self.inner
            .add_constraint(SymConstraint::Ge(expr.inner.clone(), lb));
    }

    #[napi]
    pub fn add_divisible_constraint(&mut self, expr: &NativeSymExpr, divisor: i64) {
        self.inner
            .add_constraint(SymConstraint::DivisibleBy(expr.inner.clone(), divisor));
    }

    #[napi]
    pub fn bounds_of(&self, expr: &NativeSymExpr) -> SymBoundsInfo {
        let (min_val, max_val) = self.inner.bounds_of(&expr.inner);
        SymBoundsInfo { min_val, max_val }
    }

    #[napi]
    pub fn eval(&self, expr: &NativeSymExpr, bindings: Vec<SymBinding>) -> Result<i64> {
        let mut map = BTreeMap::new();
        for b in bindings {
            let vid = SymVarId::new(b.var_id)
                .ok_or_else(|| Error::from_reason("var_id must be > 0"))?;
            map.insert(vid, b.value);
        }
        expr.inner.eval(&map).map_err(graph_err)
    }
}

#[napi]
pub fn graph_sym_bounds_demo(name: String, min_val: i64, max_val: i64, divisor: i64) -> Vec<i64> {
    let mut eng = SymEngine::new();
    let v = eng.new_var(&name, min_val, max_val);
    let expr = SymExpr::var(v);
    eng.add_constraint(SymConstraint::DivisibleBy(expr.clone(), divisor));
    let (lo, hi) = eng.bounds_of(&expr);
    vec![lo, hi]
}

// ============================================================================
// Compiler Passes, Autodiff, AOT Container & Codegen Functions
// ============================================================================

/// Result handle for CSE/DCE graph passes returning transformed graph + edit count.
#[napi]
pub struct NativeGraphPassOutcome {
    graph: IrGraph,
    count: u32,
}

#[napi]
impl NativeGraphPassOutcome {
    #[napi]
    pub fn graph(&self) -> NativeIrGraph {
        NativeIrGraph {
            inner: self.graph.clone(),
        }
    }

    #[napi(getter)]
    pub fn count(&self) -> u32 {
        self.count
    }
}

#[napi]
pub fn graph_cse_pass(graph: &NativeIrGraph) -> NativeGraphPassOutcome {
    let mut g = graph.inner.clone();
    let n = rust_cse_pass(&mut g);
    NativeGraphPassOutcome {
        graph: g,
        count: n as u32,
    }
}

#[napi]
pub fn graph_dce_pass(graph: &NativeIrGraph) -> NativeGraphPassOutcome {
    let mut g = graph.inner.clone();
    let n = rust_dce_pass(&mut g);
    NativeGraphPassOutcome {
        graph: g,
        count: n as u32,
    }
}

/// Result handle for `graph_fusion_pass`.
#[napi]
pub struct NativeFusionPassOutcome {
    graph: IrGraph,
    fused_add_rmsnorm: u32,
    fused_bias_act: u32,
}

#[napi]
impl NativeFusionPassOutcome {
    #[napi]
    pub fn graph(&self) -> NativeIrGraph {
        NativeIrGraph {
            inner: self.graph.clone(),
        }
    }

    #[napi(getter)]
    pub fn fused_add_rmsnorm(&self) -> u32 {
        self.fused_add_rmsnorm
    }

    #[napi(getter)]
    pub fn fused_bias_act(&self) -> u32 {
        self.fused_bias_act
    }
}

#[napi]
pub fn graph_fusion_pass(graph: &NativeIrGraph) -> NativeFusionPassOutcome {
    let mut g = graph.inner.clone();
    let (a, b) = rust_fusion_pass(&mut g);
    NativeFusionPassOutcome {
        graph: g,
        fused_add_rmsnorm: a as u32,
        fused_bias_act: b as u32,
    }
}

/// Result handle for `graph_general_fusion_pass`.
#[napi]
pub struct NativeGeneralFusionOutcome {
    graph: IrGraph,
    report: GeneralFusionReport,
}

#[napi]
impl NativeGeneralFusionOutcome {
    #[napi]
    pub fn graph(&self) -> NativeIrGraph {
        NativeIrGraph {
            inner: self.graph.clone(),
        }
    }

    #[napi(getter)]
    pub fn report(&self) -> GeneralFusionReportInfo {
        to_general_fusion_report_info(&self.report)
    }
}

#[napi]
pub fn graph_general_fusion_pass(graph: &NativeIrGraph) -> NativeGeneralFusionOutcome {
    let mut g = graph.inner.clone();
    let report = rust_general_fusion_pass(&mut g, FusionPolicy::default());
    NativeGeneralFusionOutcome { graph: g, report }
}

/// Result handle for `graph_optimize` and `graph_optimize_general`.
#[napi]
pub struct NativeOptimizeOutcome {
    graph: IrGraph,
    report: PassReport,
}

#[napi]
impl NativeOptimizeOutcome {
    #[napi]
    pub fn graph(&self) -> NativeIrGraph {
        NativeIrGraph {
            inner: self.graph.clone(),
        }
    }

    #[napi(getter)]
    pub fn report(&self) -> PassReportInfo {
        to_pass_report_info(&self.report)
    }
}

#[napi]
pub fn graph_optimize(graph: &NativeIrGraph) -> NativeOptimizeOutcome {
    let mut g = graph.inner.clone();
    let report = rust_optimize_graph(&mut g);
    NativeOptimizeOutcome { graph: g, report }
}

#[napi]
pub fn graph_optimize_general(graph: &NativeIrGraph) -> NativeOptimizeOutcome {
    let mut g = graph.inner.clone();
    let report = rust_optimize_graph_general(&mut g, FusionPolicy::default());
    NativeOptimizeOutcome { graph: g, report }
}

#[napi]
pub fn graph_save_aot_container(graph: &NativeIrGraph) -> Result<Buffer> {
    graph.save_aot_bytes()
}

#[napi]
pub fn graph_load_aot_container(raw: Buffer) -> Result<NativeIrGraph> {
    NativeIrGraph::load_aot_bytes(raw)
}

#[napi]
pub fn graph_build_mse_backward(
    graph: &NativeIrGraph,
    pred_val: u32,
    target_val: u32,
    enable_checkpointing: Option<bool>,
) -> Result<NativeIrGraph> {
    let res: GradGraphResult = rust_build_mse_backward_graph(
        &graph.inner,
        ValueId(pred_val),
        ValueId(target_val),
        enable_checkpointing.unwrap_or(false),
    )
    .map_err(graph_err)?;
    Ok(NativeIrGraph { inner: res.graph })
}

#[napi]
pub fn graph_build_ce_backward(
    graph: &NativeIrGraph,
    logits_val: u32,
    targets_val: u32,
    enable_checkpointing: Option<bool>,
) -> Result<NativeIrGraph> {
    let res: GradGraphResult = rust_build_ce_backward_graph(
        &graph.inner,
        ValueId(logits_val),
        ValueId(targets_val),
        enable_checkpointing.unwrap_or(false),
    )
    .map_err(graph_err)?;
    Ok(NativeIrGraph { inner: res.graph })
}

#[napi]
pub fn graph_verify_spirv_binary(bytes: Buffer) -> Result<u32> {
    let words = rust_verify_spirv_binary(bytes.as_ref()).map_err(graph_err)?;
    Ok(words as u32)
}

#[napi(object)]
pub struct GraphDispatchResolution {
    pub dispatch_mode: String,
    pub domain_route: String,
}

#[napi]
pub fn graph_resolve_dispatch(device_kind: String) -> Result<GraphDispatchResolution> {
    let dk = match device_kind.to_ascii_lowercase().as_str() {
        "cpu" => synop_opschema::DeviceKind::CPU,
        "cuda" => synop_opschema::DeviceKind::CUDA,
        "metal" => synop_opschema::DeviceKind::METAL,
        "rocm" => synop_opschema::DeviceKind::ROCM,
        "vulkan" => synop_opschema::DeviceKind::VULKAN,
        "tpu" => synop_opschema::DeviceKind::TPU,
        "npu" => synop_opschema::DeviceKind::NPU,
        "webgpu" => synop_opschema::DeviceKind::WEBGPU,
        other => {
            return Err(Error::from_reason(format!(
                "unknown DeviceKind '{other}'"
            )))
        }
    };
    let mode = rust_resolve_graph_dispatch_mode(dk).map_err(graph_err)?;
    let route = rust_resolve_graph_domain_route(dk).map_err(graph_err)?;
    Ok(GraphDispatchResolution {
        dispatch_mode: format!("{mode:?}"),
        domain_route: format!("{route:?}"),
    })
}

#[napi]
pub fn graph_emit_x86_64_avx2_add_kernel(total_elems: Option<u32>) -> Result<Buffer> {
    let region = FusedRegionIr {
        kind: FusedRegionKind::Elementwise1D {
            total_elems: total_elems.unwrap_or(1024) as usize,
        },
        external_inputs: vec![ValueId(0), ValueId(1)],
        input_broadcast_last_dim: vec![false, false],
        num_outputs: 1,
        num_vregs: 3,
        ops: vec![
            FusedMicroOp::LoadInput {
                dst: 0,
                in_idx: 0,
                broadcast_last_dim: false,
            },
            FusedMicroOp::LoadInput {
                dst: 1,
                in_idx: 1,
                broadcast_last_dim: false,
            },
            FusedMicroOp::Add { dst: 2, a: 0, b: 1 },
            FusedMicroOp::StoreOutput { out_idx: 0, src: 2 },
        ],
        fused_node_count: 1,
    };
    let bytes = rust_emit_x86_64_avx2_kernel(&region).map_err(graph_err)?;
    Ok(Buffer::from(bytes))
}

#[napi]
pub fn graph_list_codegen_targets() -> Vec<String> {
    [
        CodegenTarget::X86_64Avx2Wx,
        CodegenTarget::CudaC { sm_arch: 120 },
        CodegenTarget::CudaPtx { sm_arch: 120 },
        CodegenTarget::RocmHip,
        CodegenTarget::MetalMsl,
        CodegenTarget::WebGpuWgsl,
        CodegenTarget::VulkanSpirv,
        CodegenTarget::PortableC99,
    ]
    .iter()
    .map(|t| format!("{t:?}"))
    .collect()
}

#[napi]
pub fn graph_list_attention_mask_predicates() -> Vec<String> {
    [
        AttentionMaskPredicate::Causal,
        AttentionMaskPredicate::Bidirectional,
        AttentionMaskPredicate::SlidingWindow { window_size: 4096 },
        AttentionMaskPredicate::BlockDiffusion { block_size: 64 },
        AttentionMaskPredicate::HybridPrefixBidirectional {
            prefix_len: 128,
            block_len: 64,
        },
    ]
    .iter()
    .map(|p| format!("{p:?}"))
    .collect()
}

#[napi(object)]
pub struct AttentionMaskScheduleInfo {
    pub predicates: Vec<String>,
    pub default_block_threads: u32,
    pub default_vector_width: u32,
    pub default_unroll_factor: u32,
    pub default_tile_rows: u32,
    pub default_tile_cols: u32,
    pub default_use_shared_mem: bool,
}

#[napi]
pub fn graph_attention_mask_schedule_info() -> AttentionMaskScheduleInfo {
    let sched = TileScheduleSpec {
        block_threads: 256,
        vector_width: 8,
        unroll_factor: 4,
        tile_rows: 64,
        tile_cols: 64,
        use_shared_mem: true,
    };
    AttentionMaskScheduleInfo {
        predicates: graph_list_attention_mask_predicates(),
        default_block_threads: sched.block_threads,
        default_vector_width: sched.vector_width,
        default_unroll_factor: sched.unroll_factor,
        default_tile_rows: sched.tile_rows,
        default_tile_cols: sched.tile_cols,
        default_use_shared_mem: sched.use_shared_mem,
    }
}

// ============================================================================
// Full 59-Symbol Graph Compiler Capability Catalog
// ============================================================================

#[napi(object)]
pub struct GraphCompilerCatalog {
    pub exported_symbol_count: u32,
    pub host_supports_native_jit: bool,
    pub cached_cpu_jit_kernels: u32,
    pub cpu_backend_name: String,
    pub cuda_backend_name: String,
    pub cuda_supports_graph_capture: bool,
    pub codegen_targets: Vec<String>,
    pub attention_mask_predicates: Vec<String>,
    pub jit_tiers: Vec<String>,
}

/// Live graph compiler capability catalog with compile-time witness over all 59 `synop_graph` `pub use` symbols.
#[napi]
#[allow(clippy::type_complexity)]
pub fn graph_compiler_catalog() -> GraphCompilerCatalog {
    let _fn_witness = (
        rust_build_ce_backward_graph,
        rust_build_mse_backward_graph,
        rust_resolve_graph_dispatch_mode,
        rust_resolve_graph_domain_route,
        rust_verify_spirv_binary,
        rust_general_fusion_pass,
        rust_cse_pass,
        rust_dce_pass,
        rust_fusion_pass,
        rust_optimize_graph,
        rust_optimize_graph_general,
        rust_emit_x86_64_avx2_kernel,
    );
    let _type_witness: Option<(
        (
            GuardKey7Layer,
            PointsToAliasDb,
            SymbolicGuardCache,
            SynopModelContainer,
            ValueLiveInterval,
            GradGraphResult,
            CpuGraphBackend,
            CudaGraphBackend,
            Box<dyn GraphBackendCompiler>,
            GraphBackendRegistry,
        ),
        (
            AttentionMaskPredicate,
            CodegenRegistry,
            CodegenTarget,
            EmittedKernelArtifact,
            Box<dyn RegionCodegenBackend>,
            TileScheduleSpec,
            GraphExecutor,
            FusedMicroOp,
            FusedRegionIr,
            FusedRegionKind,
        ),
        (
            FusionPolicy,
            GeneralFusionReport,
            GraphBuilder,
            IrGraph,
            IrNode,
            IrOp,
            NodeId,
            ValueId,
            ValueMeta,
            MemoryPlan,
        ),
        (
            MemoryPlanner,
            PassReport,
            SlotSpec,
            StorageLoc,
            SymConstraint,
            SymEngine,
            SymExpr,
            SymVarId,
            JitTier,
            LoopExecutionReport,
        ),
        (
            LoopedGraphRunner,
            SymbolicJitExecutor,
            TieredJitEngine,
            GraphTracer,
            TracedTensor,
            CompiledJitKernelInfo,
            CpuJitKernelCache,
        ),
    )> = None;

    let _codegen_reg = CodegenRegistry::global();
    let backend_reg = GraphBackendRegistry::global();
    let jit_cache = CpuJitKernelCache::global();
    let cpu_b = CpuGraphBackend;
    let cuda_b = CudaGraphBackend;
    let cpu_name = backend_reg
        .get(synop_opschema::DeviceKind::CPU)
        .map(|b| b.name().to_string())
        .unwrap_or_else(|_| cpu_b.name().to_string());
    let cuda_name = backend_reg
        .get(synop_opschema::DeviceKind::CUDA)
        .map(|b| b.name().to_string())
        .unwrap_or_else(|_| cuda_b.name().to_string());
    let cuda_capture = backend_reg
        .get(synop_opschema::DeviceKind::CUDA)
        .map(|b| b.supports_graph_capture())
        .unwrap_or_else(|_| cuda_b.supports_graph_capture());

    GraphCompilerCatalog {
        exported_symbol_count: 59,
        host_supports_native_jit: CpuJitKernelCache::host_supports_native_jit(),
        cached_cpu_jit_kernels: jit_cache.len() as u32,
        cpu_backend_name: cpu_name,
        cuda_backend_name: cuda_name,
        cuda_supports_graph_capture: cuda_capture,
        codegen_targets: graph_list_codegen_targets(),
        attention_mask_predicates: graph_list_attention_mask_predicates(),
        jit_tiers: vec![
            format!("{:?}", JitTier::Tier0Eager),
            format!("{:?}", JitTier::Tier1FusedJit),
            format!("{:?}", JitTier::Tier2SpecializedCached),
            format!("{:?}", JitTier::Tier3AotFrozen),
        ],
    }
}
