//! Layer 6 RLVR Weight-Sync Resharding Bridge (`RlWeightSyncResharder`), connecting
//! `synop-framework::rl` directly to `synop-dist::RolloutLearnerResharder` for zero-host-copy
//! Learner -> Rollout DTensor redistribution.

use std::sync::Arc;

use synop_compute::{ComputeContext, ComputeResult};
use synop_dist::{DTensor, Placement, RolloutLearnerResharder};

/// Transitions sharded RL learner parameter `DTensor`s into rollout-engine placements.
pub struct RlWeightSyncResharder;

impl RlWeightSyncResharder {
    pub fn reshard_for_rollout(
        ctxs: &[Arc<ComputeContext>],
        learner_param: &DTensor,
        rollout_placements: &[Placement],
    ) -> ComputeResult<DTensor> {
        RolloutLearnerResharder::reshard_learner_to_rollout(ctxs, learner_param, rollout_placements)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use synop_compute::DenseTensor;
    use synop_dist::{InProcessCollectiveBackend, distribute_tensor, init_device_mesh};

    #[test]
    fn rl_weight_sync_resharder_transitions_learner_shard_to_rollout_replicate() {
        let base = ComputeContext::cpu(1).unwrap();
        let ctxs = vec![Arc::clone(&base), Arc::clone(&base)];
        let mesh = init_device_mesh(&ctxs, &[2], &["tp"], InProcessCollectiveBackend::new(2))
            .unwrap();
        let full =
            DenseTensor::from_f32_slice(&base, &[4, 2], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
                .unwrap();
        let learner_dt = distribute_tensor(mesh, &ctxs, &full, &[Placement::Shard(0)]).unwrap();

        let rollout_dt =
            RlWeightSyncResharder::reshard_for_rollout(&ctxs, &learner_dt, &[Placement::Replicate])
                .unwrap();
        assert_eq!(
            rollout_dt.local_shards()[0].to_f32_vec(&base).unwrap(),
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
        );
        assert_eq!(
            rollout_dt.local_shards()[1].to_f32_vec(&base).unwrap(),
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
        );
    }
}
