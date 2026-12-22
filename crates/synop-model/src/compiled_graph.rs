//! Layer 4 Compiled Model Graph Runner (`CompiledModelGraph`), bridging `synop-model`
//! directly to `synop-graph`'s adaptive `TieredJitEngine` (Tier 0 -> Tier 1 -> Tier 2).

use std::sync::Arc;

use synop_compute::{ComputeContext, ComputeResult};
use synop_graph::{FusionPolicy, IrGraph, JitTier, TieredJitEngine};

/// Compiled static-graph runner owned by a Layer 4 model runtime.
pub struct CompiledModelGraph {
    model_name: String,
    engine: TieredJitEngine,
}

impl CompiledModelGraph {
    /// Compiles `raw_graph` into an adaptive [`TieredJitEngine`] with default promotion thresholds
    /// (`tier1_threshold = 2`, `tier2_threshold = 4`).
    pub fn compile(
        model_name: impl Into<String>,
        ctx: Arc<ComputeContext>,
        raw_graph: IrGraph,
        policy: FusionPolicy,
    ) -> ComputeResult<Self> {
        Self::compile_with_thresholds(model_name, ctx, raw_graph, policy, 2, 4)
    }

    /// Compiles `raw_graph` with explicit Tier-1 (fused JIT) and Tier-2 (artifact-cached) thresholds.
    pub fn compile_with_thresholds(
        model_name: impl Into<String>,
        ctx: Arc<ComputeContext>,
        raw_graph: IrGraph,
        policy: FusionPolicy,
        tier1_threshold: u64,
        tier2_threshold: u64,
    ) -> ComputeResult<Self> {
        let engine =
            TieredJitEngine::new(ctx, raw_graph, policy, tier1_threshold, tier2_threshold)?;
        Ok(Self {
            model_name: model_name.into(),
            engine,
        })
    }

    pub fn model_name(&self) -> &str {
        &self.model_name
    }

    pub fn current_tier(&self) -> JitTier {
        self.engine.current_tier()
    }

    pub fn call_count(&self) -> u64 {
        self.engine.call_count()
    }

    pub fn emitted_artifact_count(&self) -> usize {
        self.engine.artifacts().len()
    }

    /// Executes one compiled forward pass and advances adaptive JIT tier promotion.
    pub fn run_f32(&mut self, inputs: &[&[f32]]) -> ComputeResult<Vec<Vec<f32>>> {
        self.engine.run_f32(inputs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use synop_compute::ActivationOp;
    use synop_dtype::ScalarDType;
    use synop_graph::GraphBuilder;

    #[test]
    fn compiled_model_graph_executes_and_promotes_tiers() {
        let ctx = ComputeContext::cpu(2).unwrap();
        let mut gb = GraphBuilder::new();
        let x = gb.input(&[4], ScalarDType::F32).unwrap();
        let y = gb.input(&[4], ScalarDType::F32).unwrap();
        let sum = gb.add(x, y).unwrap();
        let out = gb.activation(sum, ActivationOp::Relu).unwrap();
        gb.set_outputs(&[out]);
        let graph = gb.build().unwrap();

        let mut compiled =
            CompiledModelGraph::compile_with_thresholds("tiny_add_relu", ctx, graph, FusionPolicy::default(), 2, 3)
                .unwrap();
        assert_eq!(compiled.model_name(), "tiny_add_relu");
        assert_eq!(compiled.current_tier(), JitTier::Tier0Eager);

        let a = [-2.0f32, 1.0, -0.5, 3.0];
        let b = [1.0f32, 2.0, 1.5, -1.0];
        let r1 = compiled.run_f32(&[&a, &b]).unwrap();
        assert_eq!(r1[0], vec![0.0, 3.0, 1.0, 2.0]);
        assert_eq!(compiled.current_tier(), JitTier::Tier0Eager);

        let r2 = compiled.run_f32(&[&a, &b]).unwrap();
        assert_eq!(r2[0], vec![0.0, 3.0, 1.0, 2.0]);
        assert_eq!(compiled.current_tier(), JitTier::Tier1FusedJit);

        let r3 = compiled.run_f32(&[&a, &b]).unwrap();
        assert_eq!(r3[0], vec![0.0, 3.0, 1.0, 2.0]);
        assert_eq!(compiled.current_tier(), JitTier::Tier2SpecializedCached);
        assert_eq!(compiled.call_count(), 3);
    }
}
