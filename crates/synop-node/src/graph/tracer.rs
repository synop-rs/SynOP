use napi::bindgen_prelude::*;
use napi_derive::napi;
use synop_graph::{
    GraphTracer,
    PointsToAliasDb,
    SymbolicGuardCache,
    TracedTensor,
    ValueId,
    ValueLiveInterval,
};
use crate::foundation::parse_dtype;

use super::ir::{NativeIrGraph, NativeMemoryPlan, NativeValueId, graph_err};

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
