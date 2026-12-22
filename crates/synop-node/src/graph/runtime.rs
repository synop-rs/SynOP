use std::collections::BTreeMap;
use napi::bindgen_prelude::*;
use napi_derive::napi;
use synop_graph::{
    CompiledJitKernelInfo,
    FusionPolicy,
    GraphExecutor,
    LoopExecutionReport,
    LoopedGraphRunner,
    SymConstraint,
    SymEngine,
    SymExpr,
    SymVarId,
    TieredJitEngine,
};
use crate::{cpu_ctx, NativeTensor};

use super::ir::{
    CompiledJitKernelDescriptor,
    NativeIrGraph,
    NativeMemoryPlan,
    PassReportInfo,
    graph_err,
    to_pass_report_info,
};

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
