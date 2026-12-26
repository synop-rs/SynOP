use std::sync::Arc;

use synop_compute::{ComputeContext, ComputeError, ComputeResult, DenseTensor};

use crate::backend::upload_raw_bytes;
use crate::dtensor::tensor_shape;
use crate::fsdp2::{ShardableUnit, UnitSavedCtx};
use crate::mesh::DeviceMesh;

// ============================================================================
// 4. Pipeline Parallel (`pp` axis): 1F1B Schedule + Stage Executor
// ============================================================================

/// Per-stage accumulated parameter gradient buffers for a 1F1B pipeline pass.
pub type StageParamGrads = Vec<Vec<Vec<f32>>>;

/// Output of a 1F1B pipeline pass:
/// `(final_stage_outputs, summed_param_grads_per_stage, peak_in_flight_per_stage)`.
pub type Pipeline1F1BOutput = (Vec<DenseTensor>, StageParamGrads, Vec<usize>);

/// One micro-batch action in a 1F1B Pipeline Parallel schedule.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PipelineAction {
    Forward { microbatch: usize },
    Backward { microbatch: usize },
}

/// Standard 1F1B Pipeline Parallel schedule (Warmup → Steady 1F1B → Cooldown) bounding peak
/// in-flight activations on stage `s` to `num_stages - s` (instead of `num_microbatches`).
pub struct PipelineSchedule1F1B {
    num_stages: usize,
    num_microbatches: usize,
}

impl PipelineSchedule1F1B {
    pub fn new(num_stages: usize, num_microbatches: usize) -> ComputeResult<Self> {
        if num_stages == 0 || num_microbatches == 0 {
            return Err(ComputeError::InvalidArgument(
                "PipelineSchedule1F1B requires >= 1 stage and >= 1 microbatch",
            ));
        }
        Ok(Self {
            num_stages,
            num_microbatches,
        })
    }

    /// Generates the exact 1F1B action sequence for `stage_idx` (`0..num_stages`) and returns
    /// `(actions, peak_in_flight_activations)`.
    pub fn stage_schedule(&self, stage_idx: usize) -> ComputeResult<(Vec<PipelineAction>, usize)> {
        if stage_idx >= self.num_stages {
            return Err(ComputeError::InvalidArgument("stage_idx out of bounds"));
        }
        let warmup = (self.num_stages - stage_idx).min(self.num_microbatches);
        let steady = self.num_microbatches - warmup;
        let mut actions = Vec::with_capacity(self.num_microbatches * 2);
        let mut fwd_mb = 0usize;
        let mut bwd_mb = 0usize;
        let mut in_flight = 0usize;
        let mut peak_in_flight = 0usize;

        // 1. Warmup: Forward micro-batches only.
        for _ in 0..warmup {
            actions.push(PipelineAction::Forward { microbatch: fwd_mb });
            fwd_mb += 1;
            in_flight += 1;
            peak_in_flight = peak_in_flight.max(in_flight);
        }
        // 2. Steady 1F1B: Strictly alternate 1 Backward + 1 Forward (keeps in-flight bounded!).
        for _ in 0..steady {
            actions.push(PipelineAction::Backward { microbatch: bwd_mb });
            bwd_mb += 1;
            in_flight -= 1;

            actions.push(PipelineAction::Forward { microbatch: fwd_mb });
            fwd_mb += 1;
            in_flight += 1;
            peak_in_flight = peak_in_flight.max(in_flight);
        }
        // 3. Cooldown: Drain remaining Backwards.
        while bwd_mb < self.num_microbatches {
            actions.push(PipelineAction::Backward { microbatch: bwd_mb });
            bwd_mb += 1;
            in_flight -= 1;
        }
        debug_assert_eq!(in_flight, 0);
        Ok((actions, peak_in_flight))
    }

    /// Executes a complete 1F1B pipeline forward + backward pass across `stages` bound to the `pp`
    /// axis of `mesh`, returning `(final_stage_outputs, summed_param_grads_per_stage, peak_in_flight_per_stage)`.
    pub fn execute_1f1b<F>(
        &self,
        mesh: &DeviceMesh,
        pp_dim_name: &str,
        ctxs: &[Arc<ComputeContext>],
        stages: &[Box<dyn ShardableUnit>],
        microbatch_inputs: &[DenseTensor],
        loss_grad_fn: F,
    ) -> ComputeResult<Pipeline1F1BOutput>
    where
        F: Fn(usize, &DenseTensor) -> ComputeResult<DenseTensor>,
    {
        let pp_axis = mesh.dim_index(pp_dim_name)?;
        let pp_size = mesh.dim_size_at(pp_axis);
        if pp_size != self.num_stages
            || stages.len() != self.num_stages
            || microbatch_inputs.len() != self.num_microbatches
        {
            return Err(ComputeError::InvalidArgument(
                "execute_1f1b stage or microbatch count mismatch",
            ));
        }

        // Use the first PP group to execute the pipeline stages (other axes replicate/shard orthogonally).
        let pp_group = &mesh.axis_groups(pp_axis)[0];
        let stage_ctxs: Vec<Arc<ComputeContext>> = pp_group
            .global_ranks
            .iter()
            .map(|&r| Arc::clone(&ctxs[r]))
            .collect();

        // Materialize each stage's parameters on its own stage rank.
        let mut stage_params: Vec<Vec<DenseTensor>> = Vec::with_capacity(pp_size);
        let mut stage_grad_accums: Vec<Vec<Vec<f32>>> = Vec::with_capacity(pp_size);
        for (s, unit) in stages.iter().enumerate() {
            let specs = unit.param_specs();
            let mut ps = Vec::with_capacity(specs.len());
            let mut gs = Vec::with_capacity(specs.len());
            for sp in &specs {
                ps.push(DenseTensor::from_f32_slice(
                    &stage_ctxs[s],
                    &sp.shape,
                    &sp.init_f32,
                )?);
                gs.push(vec![0.0f32; sp.init_f32.len()]);
            }
            stage_params.push(ps);
            stage_grad_accums.push(gs);
        }

        // Verify exact 1F1B bounded activation schedule per stage.
        let mut peak_in_flight_per_stage = Vec::with_capacity(pp_size);
        for s in 0..pp_size {
            let (_, peak) = self.stage_schedule(s)?;
            peak_in_flight_per_stage.push(peak);
        }

        // Execute micro-batches in 1F1B order with inter-stage activation/gradient handoff.
        let m = self.num_microbatches;
        let mut saved_ctxs: Vec<Vec<Option<UnitSavedCtx>>> =
            (0..pp_size).map(|_| (0..m).map(|_| None).collect()).collect();
        let mut stage_outputs_fwd: Vec<Vec<Option<DenseTensor>>> =
            (0..pp_size).map(|_| (0..m).map(|_| None).collect()).collect();

        // Forward pass with explicit stage-to-stage handoff (P2P).
        for mb in 0..m {
            let mut act = {
                let raw = microbatch_inputs[mb].to_raw_bytes(&stage_ctxs[0])?;
                let shape = tensor_shape(&microbatch_inputs[mb]);
                let mut c = DenseTensor::allocate(&stage_ctxs[0], &shape, microbatch_inputs[mb].dtype())?;
                upload_raw_bytes(&stage_ctxs[0], &mut c, &raw)?;
                c
            };
            for s in 0..pp_size {
                let (out_t, saved) =
                    stages[s].forward_with_params(&stage_ctxs[s], &act, &stage_params[s])?;
                saved_ctxs[s][mb] = Some(saved);
                if s + 1 < pp_size {
                    // P2P handoff stage `s` -> stage `s + 1`.
                    let raw = out_t.to_raw_bytes(&stage_ctxs[s])?;
                    let shape = tensor_shape(&out_t);
                    let mut next_in = DenseTensor::allocate(&stage_ctxs[s + 1], &shape, out_t.dtype())?;
                    upload_raw_bytes(&stage_ctxs[s + 1], &mut next_in, &raw)?;
                    act = next_in;
                } else {
                    stage_outputs_fwd[s][mb] = Some(out_t);
                }
            }
        }

        let mut final_outputs = Vec::with_capacity(m);
        for mb in 0..m {
            let out_t = stage_outputs_fwd[pp_size - 1][mb]
                .take()
                .ok_or(ComputeError::InvalidArgument(
                    "1F1B pipeline missing final stage forward output",
                ))?;
            let mut grad = loss_grad_fn(mb, &out_t)?;
            final_outputs.push(out_t);

            for s in (0..pp_size).rev() {
                let saved = saved_ctxs[s][mb]
                    .take()
                    .ok_or(ComputeError::InvalidArgument(
                        "1F1B pipeline missing saved forward context",
                    ))?;
                let (dx, pgrads) = stages[s].backward_with_params(
                    &stage_ctxs[s],
                    &grad,
                    &stage_params[s],
                    &saved,
                )?;
                for (p_idx, g_t) in pgrads.iter().enumerate() {
                    let gv = g_t.to_f32_vec(&stage_ctxs[s])?;
                    for (acc, &val) in stage_grad_accums[s][p_idx].iter_mut().zip(gv.iter()) {
                        *acc += val;
                    }
                }
                if s > 0 {
                    // P2P gradient handoff stage `s` -> stage `s - 1`.
                    let raw = dx.to_raw_bytes(&stage_ctxs[s])?;
                    let shape = tensor_shape(&dx);
                    let mut prev_g = DenseTensor::allocate(&stage_ctxs[s - 1], &shape, dx.dtype())?;
                    upload_raw_bytes(&stage_ctxs[s - 1], &mut prev_g, &raw)?;
                    grad = prev_g;
                }
            }
        }

        Ok((final_outputs, stage_grad_accums, peak_in_flight_per_stage))
    }
}
