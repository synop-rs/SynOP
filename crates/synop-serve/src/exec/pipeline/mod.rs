//! Phase 4 Layer 5 Universal `ServingPipeline` SPI & 5 Built-in Production Pipelines:
//! - [`ServingPipeline`] (dyn-compatible `0 E0191`) + open [`PipelineRegistry`]
//! - [`AutoregressivePipeline`]: Causal LM / Multilingual / Enc-Dec / Linear Attention (KDA/GDN/GDN-2) / VLM
//!   with Layer 4 `TokenizerBackend`, Layer 5 `StatelessTokenSampler` (`Philox4x32`), multi-LoRA `AdapterId`,
//!   and O(1) recurrent state carryover (`state_out -> state_in`)!
//! - [`EncoderPipeline`]: BERT / XLM-R / mBERT / BGE / E5 bidirectional embedding & reranker
//!   (`MeanPool` / `ClsPool` / `LastTokenPool` + optional L2 unit normalization).
//! - [`DenoisingFlowPipeline`]: SD3 / Flux / Wan / DiT Rectified Flow & DDIM multi-step integration
//!   backed by Layer 3 `NoiseFlowScheduler` (`Philox4x32`) & Layer 4 `DenoisingTrajectorySlot`.
//! - [`WorldRolloutPipeline`]: Cosmos / Genie / DIAMOND / V-JEPA2-AC multi-step action-conditioned
//!   world rollout (`z_0 -> z_1 -> ... -> z_H`), reward collection, and Layer 4 `WorldLatentSlot`.
//! - [`RealtimeControlPipeline`]: Physical AI / VLA / Robotics 10–500 Hz closed-loop control with
//!   hard microsecond deadline SLA, action-chunk queueing, Layer 4 `ControlWindowSlot` &
//!   `ActionSafetyBounds` clamping + NaN emergency-stop fallback + `LockFreeHdrHistogram` jitter tracking!

use std::collections::BTreeMap;
use std::sync::Arc;
use synop_compute::{ComputeContext, DenseTensor};
use synop_model::{AdapterId, NetRole};
use synop_nn::TensorPacket;
use crate::core::sched::{ReqId, ServeError, ServeResult};

mod embodied;
mod generative;
mod language;

pub use embodied::{RealtimeControlPipeline, WorldRolloutPipeline};
pub use generative::{DenoisingFlowPipeline, DiscreteDiffusionMode, DiscreteDiffusionPipeline};
pub use language::{AutoregressivePipeline, EncoderPipeline, EncoderPoolingMode};

// ============================================================================
// Universal ServingPipeline SPI (0 E0191) & PipelineRegistry
// ============================================================================

/// Execution paradigm served by a [`ServingPipeline`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PipelineKind {
    Autoregressive,
    Encoder,
    DenoisingFlow,
    DiscreteDiffusion,
    WorldRollout,
    RealtimeControl,
    Custom(&'static str),
}

/// Universal serving request supporting text/multilingual tokens, multi-port tensors,
/// multi-tenant LoRA `AdapterId`, diffusion/world/control step counts, and hard real-time SLAs.
#[derive(Clone)]
pub struct ServingRequest {
    pub request_id: ReqId,
    pub adapter_id: Option<AdapterId>,
    pub prompt_text: Option<String>,
    pub prompt_tokens: Vec<u32>,
    pub inputs: BTreeMap<NetRole, TensorPacket>,
    pub seed: u64,
    pub max_steps: usize,
    /// Optional target control frequency (`10.0..=500.0` Hz) for `RealtimeControl`.
    pub control_hz: Option<f32>,
    /// Optional hard microsecond deadline SLA (`None` = derived from `control_hz` or unbounded).
    pub deadline_us: Option<u64>,
}

impl ServingRequest {
    pub fn new(request_id: ReqId) -> Self {
        Self {
            request_id,
            adapter_id: None,
            prompt_text: None,
            prompt_tokens: Vec::new(),
            inputs: BTreeMap::new(),
            seed: 42,
            max_steps: 4,
            control_hz: None,
            deadline_us: None,
        }
    }

    pub fn with_adapter(mut self, adapter_id: AdapterId) -> Self {
        self.adapter_id = Some(adapter_id);
        self
    }

    pub fn with_prompt_text(mut self, text: impl Into<String>) -> Self {
        self.prompt_text = Some(text.into());
        self
    }

    pub fn with_role_packet(mut self, role: NetRole, packet: TensorPacket) -> Self {
        self.inputs.insert(role, packet);
        self
    }

    pub fn with_max_steps(mut self, max_steps: usize) -> Self {
        self.max_steps = max_steps;
        self
    }

    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    pub fn with_control_hz(mut self, hz: f32) -> Self {
        self.control_hz = Some(hz);
        self
    }

    pub fn with_deadline_us(mut self, deadline_us: u64) -> Self {
        self.deadline_us = Some(deadline_us);
        self
    }
}

/// Universal serving response across all 5 paradigms + open custom pipelines.
pub struct ServingResponse {
    pub request_id: ReqId,
    pub pipeline_kind: PipelineKind,
    pub generated_tokens: Vec<u32>,
    pub decoded_text: Option<String>,
    pub outputs: BTreeMap<NetRole, TensorPacket>,
    pub trajectory: Vec<DenseTensor>,
    pub steps_executed: usize,
    pub latency_us: u64,
    pub deadline_met: bool,
    pub safety_clamped: bool,
    pub emergency_fallback: bool,
}

/// Dyn-compatible (`0 E0191`) Layer 5 Universal Serving Pipeline SPI.
pub trait ServingPipeline: Send + Sync {
    fn kind(&self) -> PipelineKind;
    fn name(&self) -> &'static str;
    fn execute(&self, ctx: &ComputeContext, req: &ServingRequest) -> ServeResult<ServingResponse>;
}

const _: Option<&dyn ServingPipeline> = None;

/// Open registry routing requests to built-in or user-registered [`ServingPipeline`]s by route name.
#[derive(Default)]
pub struct PipelineRegistry {
    by_route: BTreeMap<String, Arc<dyn ServingPipeline>>,
}

impl PipelineRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register(&mut self, route: impl Into<String>, pipeline: Arc<dyn ServingPipeline>) {
        self.by_route.insert(route.into(), pipeline);
    }

    pub fn get(&self, route: &str) -> Option<&Arc<dyn ServingPipeline>> {
        self.by_route.get(route)
    }

    pub fn route_count(&self) -> usize {
        self.by_route.len()
    }

    pub fn execute_route(
        &self,
        route: &str,
        ctx: &ComputeContext,
        req: &ServingRequest,
    ) -> ServeResult<ServingResponse> {
        let pipe = self.by_route.get(route).ok_or(ServeError::InvalidConfig {
            reason: "unknown ServingPipeline route in PipelineRegistry",
        })?;
        pipe.execute(ctx, req)
    }
}
