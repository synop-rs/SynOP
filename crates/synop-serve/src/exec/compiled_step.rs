//! Layer 5 Compiled Serving Runner (`CompiledServingRunner`), integrating Layer 1 `synop-graph`
//! (`TieredJitEngine` via `synop_model::CompiledModelGraph`) and Layer 1.5 `synop-dist`
//! (`DTypeCompatibilityResolver`) directly into the serving execution layer.

use std::sync::Arc;

use synop_compute::{ComputeContext, ComputeResult, DenseTensor};
use synop_dist::{
    DTypeCompatibilityResolver, DTypeFallbackPolicy, DTypeResolutionReport, KvTransferPacket,
    PdDisaggregationCoordinator, RuntimeSystemProfile,
};
use synop_dtype::ScalarDType;
use synop_graph::{FusionPolicy, IrGraph, JitTier};
use synop_model::CompiledModelGraph;

/// Compiled inference serving step runner with hardware-aware DType resolution.
pub struct CompiledServingRunner {
    graph: CompiledModelGraph,
    dtype_report: DTypeResolutionReport,
}

impl CompiledServingRunner {
    /// Resolves `requested_dtype` against `profile` via `DTypeCompatibilityResolver` and
    /// compiles `raw_graph` into an adaptive [`CompiledModelGraph`].
    pub fn build(
        model_name: impl Into<String>,
        ctx: Arc<ComputeContext>,
        raw_graph: IrGraph,
        profile: &RuntimeSystemProfile,
        requested_dtype: ScalarDType,
        policy: DTypeFallbackPolicy,
    ) -> ComputeResult<Self> {
        let dtype_report =
            DTypeCompatibilityResolver::resolve_rank(profile, requested_dtype, policy)?;
        let graph = CompiledModelGraph::compile(model_name, ctx, raw_graph, FusionPolicy::default())?;
        Ok(Self {
            graph,
            dtype_report,
        })
    }

    pub fn dtype_report(&self) -> &DTypeResolutionReport {
        &self.dtype_report
    }

    pub fn current_tier(&self) -> JitTier {
        self.graph.current_tier()
    }

    pub fn call_count(&self) -> u64 {
        self.graph.call_count()
    }

    pub fn execute_f32(&mut self, inputs: &[&[f32]]) -> ComputeResult<Vec<Vec<f32>>> {
        self.graph.run_f32(inputs)
    }
}

/// Serving-layer Prefill–Decode disaggregation bridge wrapping `synop_dist::PdDisaggregationCoordinator`.
pub struct ServingPdCoordinator {
    inner: PdDisaggregationCoordinator,
}

impl ServingPdCoordinator {
    pub fn new(prefill_ranks: Vec<usize>, decode_ranks: Vec<usize>) -> ComputeResult<Self> {
        Ok(Self {
            inner: PdDisaggregationCoordinator::new(prefill_ranks, decode_ranks)?,
        })
    }

    pub fn transfer_kv_block(
        &self,
        ctxs: &[Arc<ComputeContext>],
        request_id: u64,
        src_prefill_rank: usize,
        dst_decode_rank: usize,
        k_src: &DenseTensor,
        v_src: &DenseTensor,
    ) -> ComputeResult<KvTransferPacket> {
        self.inner.transfer_kv_block(
            ctxs,
            request_id,
            src_prefill_rank,
            dst_decode_rank,
            k_src,
            v_src,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use synop_graph::GraphBuilder;

    #[test]
    fn compiled_serving_runner_resolves_dtype_and_executes_tiered_jit() {
        let ctx = ComputeContext::cpu(2).unwrap();
        let mut gb = GraphBuilder::new();
        let x = gb.input(&[4], ScalarDType::F32).unwrap();
        let y = gb.input(&[4], ScalarDType::F32).unwrap();
        let prod = gb.mul(x, y).unwrap();
        gb.set_outputs(&[prod]);
        let graph = gb.build().unwrap();

        let ampere = RuntimeSystemProfile::from_cuda(8, 0, (12, 4), (2, 24));
        let mut runner = CompiledServingRunner::build(
            "serve_mul_graph",
            ctx,
            graph,
            &ampere,
            ScalarDType::F8E4M3,
            DTypeFallbackPolicy::AutoFallback,
        )
        .unwrap();

        assert!(runner.dtype_report().was_fallback);
        assert_eq!(runner.dtype_report().resolved_compute, ScalarDType::BF16);

        let a = [2.0f32, -3.0, 4.0, 0.5];
        let b = [3.0f32, 2.0, -1.0, 8.0];
        let out1 = runner.execute_f32(&[&a, &b]).unwrap();
        assert_eq!(out1[0], vec![6.0, -6.0, -4.0, 4.0]);
        let out2 = runner.execute_f32(&[&a, &b]).unwrap();
        assert_eq!(out2[0], vec![6.0, -6.0, -4.0, 4.0]);
        assert_eq!(runner.current_tier(), JitTier::Tier1FusedJit);

        // Verify ServingPdCoordinator KV transfer across prefill rank 0 -> decode rank 1.
        let base = ComputeContext::cpu(1).unwrap();
        let ctxs = vec![Arc::clone(&base), Arc::clone(&base)];
        let pd = ServingPdCoordinator::new(vec![0], vec![1]).unwrap();
        let k = DenseTensor::from_f32_slice(&base, &[2, 2], &[1.0, 2.0, 3.0, 4.0]).unwrap();
        let v = DenseTensor::from_f32_slice(&base, &[2, 2], &[5.0, 6.0, 7.0, 8.0]).unwrap();
        let pkt = pd.transfer_kv_block(&ctxs, 42, 0, 1, &k, &v).unwrap();
        assert_eq!(pkt.bytes_transferred, 32);
        assert_eq!(pkt.k_block.to_f32_vec(&base).unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
        assert_eq!(pkt.v_block.to_f32_vec(&base).unwrap(), vec![5.0, 6.0, 7.0, 8.0]);
    }
}
