//! Distributed Data Parallel (`DdpGroup`) over any [`CollectiveBackend`] (NCCL 2.x or InProcess).

use std::sync::Arc;

use synop_compute::{ComputeContext, ComputeError, ComputeResult, DenseTensor};

use crate::backend::{CollectiveBackend, ReduceOp};

/// Multi-GPU Distributed Data Parallel group coordinating weight broadcast & gradient averaging.
pub struct DdpGroup {
    ctxs: Vec<Arc<ComputeContext>>,
    backend: Arc<dyn CollectiveBackend>,
}

impl DdpGroup {
    pub fn new(
        ctxs: Vec<Arc<ComputeContext>>,
        backend: Arc<dyn CollectiveBackend>,
    ) -> ComputeResult<Self> {
        if ctxs.len() != backend.world_size() {
            return Err(ComputeError::InvalidArgument("DdpGroup ctx count != backend world_size"));
        }
        Ok(Self { ctxs, backend })
    }

    pub fn world_size(&self) -> usize {
        self.ctxs.len()
    }

    pub fn contexts(&self) -> &[Arc<ComputeContext>] {
        &self.ctxs
    }

    pub fn backend(&self) -> &Arc<dyn CollectiveBackend> {
        &self.backend
    }

    /// Broadcasts parameter `p` from `root` rank to all other replicas (`replicas[rank][param_idx]`).
    pub fn broadcast_parameters(
        &self,
        replicas: &mut [Vec<DenseTensor>],
        root: usize,
    ) -> ComputeResult<()> {
        let w = self.world_size();
        if replicas.len() != w {
            return Err(ComputeError::InvalidArgument("replicas.len() != world_size"));
        }
        let n_params = replicas[0].len();
        for p in 0..n_params {
            let mut per_rank: Vec<DenseTensor> = replicas
                .iter()
                .map(|rep| rep.get(p).cloned())
                .collect::<Option<Vec<_>>>()
                .ok_or(ComputeError::InvalidArgument("replica parameter count mismatch"))?;
            self.backend.broadcast(&self.ctxs, &mut per_rank, root)?;
        }
        Ok(())
    }

    /// Averages all parameter gradients across all ranks in-place via `AllReduce(ReduceOp::Avg)`.
    pub fn sync_gradients(&self, grad_replicas: &mut [Vec<DenseTensor>]) -> ComputeResult<()> {
        let w = self.world_size();
        if grad_replicas.len() != w {
            return Err(ComputeError::InvalidArgument("grad_replicas.len() != world_size"));
        }
        let n_params = grad_replicas[0].len();
        for p in 0..n_params {
            let mut per_rank: Vec<DenseTensor> = grad_replicas
                .iter()
                .map(|rep| rep.get(p).cloned())
                .collect::<Option<Vec<_>>>()
                .ok_or(ComputeError::InvalidArgument("grad replica parameter count mismatch"))?;
            self.backend
                .all_reduce(&self.ctxs, &mut per_rank, ReduceOp::Avg)?;
        }
        Ok(())
    }
}
