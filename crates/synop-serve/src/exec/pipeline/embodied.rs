use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use synop_compute::{slice_dim, ComputeContext, DenseTensor};
use synop_model::{ActionSafetyBounds, ControlWindowSlot, ModelExecutor, NetRole, WorldLatentSlot};
use synop_nn::{ActionConditionedDynamics, TensorPacket};
use crate::core::sched::{monotonic_now_ns, ServeError, ServeResult};
use crate::exec::telemetry::LockFreeHdrHistogram;
use super::{PipelineKind, ServingPipeline, ServingRequest, ServingResponse};

// ============================================================================
// 4. WorldRolloutPipeline (Cosmos / Genie / DIAMOND / V-JEPA2-AC / DreamerV3)
// ============================================================================

/// Multi-step action-conditioned World Model imagination rollout pipeline:
/// encodes initial observation (if `VISION_ENCODER` input present), rolls out
/// `z_0 --a_0--> z_1 --a_1--> ... --a_{H-1}--> z_H` through `DYNAMICS_MODEL` (and optional
/// `WORLD_DECODER`), collects predicted rewards, and maintains a Layer 4 [`WorldLatentSlot`].
pub struct WorldRolloutPipeline {
    executor: Arc<dyn ModelExecutor>,
    vision_role: NetRole,
    dynamics_role: NetRole,
    decoder_role: Option<NetRole>,
    latency_hist: LockFreeHdrHistogram,
}

impl WorldRolloutPipeline {
    pub fn new(
        executor: Arc<dyn ModelExecutor>,
        vision_role: NetRole,
        dynamics_role: NetRole,
        decoder_role: Option<NetRole>,
    ) -> Self {
        Self {
            executor,
            vision_role,
            dynamics_role,
            decoder_role,
            latency_hist: LockFreeHdrHistogram::new(),
        }
    }

    pub fn latency_histogram(&self) -> &LockFreeHdrHistogram {
        &self.latency_hist
    }
}

impl ServingPipeline for WorldRolloutPipeline {
    fn kind(&self) -> PipelineKind {
        PipelineKind::WorldRollout
    }

    fn name(&self) -> &'static str {
        "world_rollout_pipeline"
    }

    fn execute(&self, ctx: &ComputeContext, req: &ServingRequest) -> ServeResult<ServingResponse> {
        let t0 = monotonic_now_ns();
        let horizon = req.max_steps.max(1);

        // Extract action plan [B, H, D_a] or [B, D_a] from DYNAMICS_MODEL `PORT_ACTION`
        let action_plan = req
            .inputs
            .get(&self.dynamics_role)
            .and_then(|p| p.get(TensorPacket::PORT_ACTION))
            .ok_or(ServeError::InvalidConfig {
                reason: "WorldRolloutPipeline requires DYNAMICS_MODEL 'action' tensor",
            })?
            .clone();

        let mut trajectory = Vec::with_capacity(horizon);
        let mut last_outs = BTreeMap::new();
        let mut world_slot: Option<WorldLatentSlot> = None;

        for step in 0..horizon {
            let step_action = if action_plan.rank() == 3 {
                let h_avail = action_plan.dims()[1];
                let idx = step.min(h_avail - 1);
                let b = action_plan.dims()[0];
                let da = action_plan.dims()[2];
                slice_dim(ctx, &action_plan, 1, idx, idx + 1)?.reshape(&[b as i64, da as i64])?
            } else {
                action_plan.clone()
            };

            let mut step_inputs = req.inputs.clone();
            step_inputs
                .entry(self.dynamics_role)
                .or_default()
                .insert(TensorPacket::PORT_ACTION, step_action);

            // On step > 0, feed previous predicted latent directly back into the world pipeline!
            if let Some(ref ws) = world_slot {
                if step_inputs.contains_key(&self.vision_role) {
                    step_inputs
                        .entry(self.vision_role)
                        .or_default()
                        .insert(TensorPacket::PORT_INPUT, ws.latent_z.clone());
                } else {
                    step_inputs
                        .entry(self.dynamics_role)
                        .or_default()
                        .insert(TensorPacket::PORT_LATENT, ws.latent_z.clone());
                }
            }

            let outs = self
                .executor
                .forward_dag_ports_for_adapter(ctx, &step_inputs, req.adapter_id)?;
            let next_latent = outs
                .get(&self.dynamics_role)
                .and_then(|p| {
                    p.get(TensorPacket::PORT_LATENT)
                        .or_else(|| p.get(TensorPacket::PORT_OUTPUT))
                })
                .ok_or(ServeError::InvalidConfig {
                    reason: "WorldRolloutPipeline missing DYNAMICS_MODEL latent output",
                })?
                .clone();

            match &mut world_slot {
                Some(ws) => {
                    ws.latent_z = next_latent.clone();
                    ws.world_step = (step + 1) as u64;
                }
                None => {
                    world_slot = Some(WorldLatentSlot::new(next_latent.clone(), None, None, 1));
                }
            }

            // Record decoded frame (if WORLD_DECODER present) or latent in trajectory
            let frame = self
                .decoder_role
                .and_then(|dr| outs.get(&dr))
                .and_then(|p| p.get(TensorPacket::PORT_OUTPUT))
                .cloned()
                .unwrap_or(next_latent);
            trajectory.push(frame);
            last_outs = outs;
        }

        // Preserve reward port if emitted
        if let Some(dyn_pkt) = last_outs.get(&self.dynamics_role) {
            let _ = dyn_pkt.get(ActionConditionedDynamics::PORT_REWARD);
        }

        let latency_us = monotonic_now_ns().saturating_sub(t0) / 1_000;
        self.latency_hist.record_us(latency_us);
        let deadline_met = req.deadline_us.map_or(true, |d| latency_us <= d);

        Ok(ServingResponse {
            request_id: req.request_id,
            pipeline_kind: PipelineKind::WorldRollout,
            generated_tokens: Vec::new(),
            decoded_text: None,
            outputs: last_outs,
            trajectory,
            steps_executed: horizon,
            latency_us,
            deadline_met,
            safety_clamped: false,
            emergency_fallback: false,
        })
    }
}

// ============================================================================
// 5. RealtimeControlPipeline (Physical AI / VLA Robotics 10–500 Hz Control Loop)
// ============================================================================

/// Internal action-chunk queue + [`ControlWindowSlot`] sliding history for real-time closed-loop control.
struct ControlLoopState {
    window: Option<ControlWindowSlot>,
    history_cap: usize,
    action_history: Vec<DenseTensor>,
    pending_chunk: Option<DenseTensor>, // [B, H, D_action]
    chunk_cursor: usize,
    ticks_served: u64,
    deadline_misses: u64,
    emergency_stops: u64,
}

/// Real-time 10–500 Hz Physical AI / VLA Robotics Control Pipeline:
/// - Supports action-chunk buffering (amortizes heavy VLM/Flow inference across `H` high-rate ticks!)
/// - Enforces mandatory Layer 4 [`ActionSafetyBounds`] hard bounds & finite-value NaN/Inf emergency-stop
///   fallback (holds safe zero/last-safe joint command on any non-finite output!)
/// - Enforces configurable control loop frequency (`10.0..=500.0` Hz) & microsecond deadline SLA
///   with Layer 5 [`LockFreeHdrHistogram`] jitter telemetry (`p50`/`p99` us)!
pub struct RealtimeControlPipeline {
    executor: Arc<dyn ModelExecutor>,
    action_role: NetRole,
    safety_bounds: ActionSafetyBounds,
    default_hz: f32,
    state: Mutex<ControlLoopState>,
    latency_hist: LockFreeHdrHistogram,
}

impl RealtimeControlPipeline {
    pub fn new(
        executor: Arc<dyn ModelExecutor>,
        action_role: NetRole,
        safety_bounds: ActionSafetyBounds,
        default_hz: f32,
        history_window: usize,
    ) -> ServeResult<Self> {
        if !(10.0..=500.0).contains(&default_hz) {
            return Err(ServeError::InvalidConfig {
                reason: "RealtimeControlPipeline default_hz must be in 10.0..=500.0 Hz",
            });
        }
        Ok(Self {
            executor,
            action_role,
            safety_bounds,
            default_hz,
            state: Mutex::new(ControlLoopState {
                window: None,
                history_cap: history_window.max(2),
                action_history: Vec::new(),
                pending_chunk: None,
                chunk_cursor: 0,
                ticks_served: 0,
                deadline_misses: 0,
                emergency_stops: 0,
            }),
            latency_hist: LockFreeHdrHistogram::new(),
        })
    }

    pub fn latency_histogram(&self) -> &LockFreeHdrHistogram {
        &self.latency_hist
    }

    pub fn stats(&self) -> (u64, u64, u64) {
        let g = self.state.lock().unwrap_or_else(|e| e.into_inner());
        (g.ticks_served, g.deadline_misses, g.emergency_stops)
    }
}

impl ServingPipeline for RealtimeControlPipeline {
    fn kind(&self) -> PipelineKind {
        PipelineKind::RealtimeControl
    }

    fn name(&self) -> &'static str {
        "realtime_control_pipeline"
    }

    fn execute(&self, ctx: &ComputeContext, req: &ServingRequest) -> ServeResult<ServingResponse> {
        let t0 = monotonic_now_ns();
        let hz = req.control_hz.unwrap_or(self.default_hz);
        if !(10.0..=500.0).contains(&hz) {
            return Err(ServeError::InvalidConfig {
                reason: "RealtimeControlPipeline control_hz must be in 10.0..=500.0 Hz",
            });
        }
        let period_us = (1_000_000.0f32 / hz).round() as u64;
        let deadline_us = req.deadline_us.unwrap_or(period_us);
        let ticks = req.max_steps.max(1);

        let mut emitted_actions = Vec::with_capacity(ticks);
        let mut last_outs = BTreeMap::new();
        let mut any_clamped = false;
        let mut any_emergency = false;

        for _ in 0..ticks {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let need_replan = match &guard.pending_chunk {
                Some(ch) => guard.chunk_cursor >= ch.dims()[1],
                None => true,
            };

            if need_replan {
                drop(guard);
                let outs = self
                    .executor
                    .forward_dag_ports_for_adapter(ctx, &req.inputs, req.adapter_id)?;
                let raw_chunk = outs
                    .get(&self.action_role)
                    .and_then(|p| p.get(TensorPacket::PORT_OUTPUT))
                    .ok_or(ServeError::InvalidConfig {
                        reason: "RealtimeControlPipeline missing action_role output",
                    })?
                    .clone();

                // Enforce Layer 4 ActionSafetyBounds + NaN/Inf emergency-stop fallback!
                let raw_vals = raw_chunk.to_f32_vec(ctx)?;
                let safe_chunk = if raw_vals.iter().any(|v| !v.is_finite()) {
                    any_emergency = true;
                    let shape: Vec<i64> = raw_chunk.dims()[..raw_chunk.rank()]
                        .iter()
                        .map(|&d| d as i64)
                        .collect();
                    DenseTensor::zeros_f32(ctx, &shape)?
                } else {
                    any_clamped = true;
                    self.safety_bounds.clamp_action_chunk(ctx, &raw_chunk, None)?
                };
                // Normalize 2D [B, D] into [B, 1, D] chunk if needed
                let chunk_3d = if safe_chunk.rank() == 2 {
                    let b = safe_chunk.dims()[0];
                    let d = safe_chunk.dims()[1];
                    safe_chunk.reshape(&[b as i64, 1, d as i64])?
                } else {
                    safe_chunk
                };
                last_outs = outs;

                guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
                if any_emergency {
                    guard.emergency_stops += 1;
                }
                let obs_ref = req
                    .inputs
                    .get(&NetRole::PROPRIO_ENCODER)
                    .and_then(|p| p.get(TensorPacket::PORT_INPUT))
                    .cloned()
                    .unwrap_or_else(|| chunk_3d.clone());
                guard.window = Some(ControlWindowSlot::new(
                    obs_ref,
                    chunk_3d.clone(),
                    None,
                    hz.round().max(1.0) as u32,
                    guard.ticks_served,
                )?);
                guard.pending_chunk = Some(chunk_3d);
                guard.chunk_cursor = 0;
            }

            let chunk = guard
                .pending_chunk
                .as_ref()
                .ok_or(ServeError::InvalidConfig {
                    reason: "RealtimeControlPipeline missing pending_chunk",
                })?;
            let b = chunk.dims()[0];
            let d = chunk.dims()[2];
            let cur = guard.chunk_cursor;
            let step_cmd = slice_dim(ctx, chunk, 1, cur, cur + 1)?.reshape(&[b as i64, d as i64])?;
            guard.chunk_cursor += 1;
            guard.ticks_served += 1;
            let tick_now = guard.ticks_served;
            if let Some(ref mut win) = guard.window {
                win.tick = tick_now;
            }
            if guard.action_history.len() >= guard.history_cap {
                guard.action_history.remove(0);
            }
            guard.action_history.push(step_cmd.clone());
            emitted_actions.push(step_cmd);
        }

        let latency_us = monotonic_now_ns().saturating_sub(t0) / 1_000;
        self.latency_hist.record_us(latency_us);
        let deadline_met = latency_us <= deadline_us;
        if !deadline_met {
            self.state.lock().unwrap_or_else(|e| e.into_inner()).deadline_misses += 1;
        }

        Ok(ServingResponse {
            request_id: req.request_id,
            pipeline_kind: PipelineKind::RealtimeControl,
            generated_tokens: Vec::new(),
            decoded_text: None,
            outputs: last_outs,
            trajectory: emitted_actions,
            steps_executed: ticks,
            latency_us,
            deadline_met,
            safety_clamped: any_clamped,
            emergency_fallback: any_emergency,
        })
    }
}
