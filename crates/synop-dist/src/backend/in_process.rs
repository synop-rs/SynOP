use std::sync::Arc;

use synop_compute::{ComputeContext, ComputeError, ComputeResult, DenseTensor};
use synop_dtype::{read_dense_elem_c128, write_dense_elem_c128, ScalarDType};

use super::{upload_raw_bytes, CollectiveBackend, ReduceOp};

// ============================================================================
// 2. Universal Device-Agnostic Fallback (`InProcessCollectiveBackend`)
//    Works on CPU, single-GPU, AND any external OOT custom device across ALL 33 ScalarDTypes!
// ============================================================================

pub struct InProcessCollectiveBackend {
    world_size: usize,
}

impl InProcessCollectiveBackend {
    pub fn new(world_size: usize) -> Arc<Self> {
        Arc::new(Self { world_size })
    }

    fn reduce_pair(acc: f64, val: f64, op: ReduceOp) -> f64 {
        match op {
            ReduceOp::Sum | ReduceOp::Avg => acc + val,
            ReduceOp::Max => acc.max(val),
            ReduceOp::Min => acc.min(val),
            ReduceOp::Prod => acc * val,
        }
    }
}

impl CollectiveBackend for InProcessCollectiveBackend {
    fn name(&self) -> &'static str {
        "in-process-universal-collective"
    }

    fn world_size(&self) -> usize {
        self.world_size
    }

    fn all_reduce(
        &self,
        ctxs: &[Arc<ComputeContext>],
        tensors: &mut [DenseTensor],
        op: ReduceOp,
    ) -> ComputeResult<()> {
        let w = self.world_size;
        if ctxs.len() != w || tensors.len() != w {
            return Err(ComputeError::InvalidArgument(
                "in-process all_reduce rank count mismatch",
            ));
        }
        let n = tensors[0].numel();
        let dt = tensors[0].dtype();
        let bsz = dt.byte_size();
        let mut raws = Vec::with_capacity(w);
        for r in 0..w {
            raws.push(tensors[r].to_raw_bytes(&ctxs[r])?);
        }
        let mut out = vec![0u8; n * bsz];
        for i in 0..n {
            let (mut re, mut im) = read_dense_elem_c128(&raws[0], dt, i);
            for raw in raws.iter().skip(1) {
                let (vr, vi) = read_dense_elem_c128(raw, dt, i);
                re = Self::reduce_pair(re, vr, op);
                im = Self::reduce_pair(im, vi, op);
            }
            if op == ReduceOp::Avg {
                re /= w as f64;
                im /= w as f64;
            }
            write_dense_elem_c128(&mut out, dt, i, re, im);
        }
        for r in 0..w {
            upload_raw_bytes(&ctxs[r], &mut tensors[r], &out)?;
        }
        Ok(())
    }

    fn all_gather(
        &self,
        ctxs: &[Arc<ComputeContext>],
        shards: &[DenseTensor],
        out_full: &mut [DenseTensor],
    ) -> ComputeResult<()> {
        let w = self.world_size;
        if ctxs.len() != w || shards.len() != w || out_full.len() != w {
            return Err(ComputeError::InvalidArgument(
                "in-process all_gather rank count mismatch",
            ));
        }
        let mut full_bytes = Vec::new();
        for r in 0..w {
            full_bytes.extend_from_slice(&shards[r].to_raw_bytes(&ctxs[r])?);
        }
        for r in 0..w {
            upload_raw_bytes(&ctxs[r], &mut out_full[r], &full_bytes)?;
        }
        Ok(())
    }

    fn reduce_scatter(
        &self,
        ctxs: &[Arc<ComputeContext>],
        full_inputs: &[DenseTensor],
        out_shards: &mut [DenseTensor],
        op: ReduceOp,
    ) -> ComputeResult<()> {
        let w = self.world_size;
        if ctxs.len() != w || full_inputs.len() != w || out_shards.len() != w {
            return Err(ComputeError::InvalidArgument(
                "in-process reduce_scatter rank count mismatch",
            ));
        }
        let shard_n = out_shards[0].numel();
        let dt: ScalarDType = full_inputs[0].dtype();
        let bsz = dt.byte_size();
        let mut raws = Vec::with_capacity(w);
        for r in 0..w {
            raws.push(full_inputs[r].to_raw_bytes(&ctxs[r])?);
        }
        for r in 0..w {
            let mut shard_out = vec![0u8; shard_n * bsz];
            for i in 0..shard_n {
                let global_i = r * shard_n + i;
                let (mut re, mut im) = read_dense_elem_c128(&raws[0], dt, global_i);
                for raw in raws.iter().skip(1) {
                    let (vr, vi) = read_dense_elem_c128(raw, dt, global_i);
                    re = Self::reduce_pair(re, vr, op);
                    im = Self::reduce_pair(im, vi, op);
                }
                if op == ReduceOp::Avg {
                    re /= w as f64;
                    im /= w as f64;
                }
                write_dense_elem_c128(&mut shard_out, dt, i, re, im);
            }
            upload_raw_bytes(&ctxs[r], &mut out_shards[r], &shard_out)?;
        }
        Ok(())
    }

    fn broadcast(
        &self,
        ctxs: &[Arc<ComputeContext>],
        tensors: &mut [DenseTensor],
        root: usize,
    ) -> ComputeResult<()> {
        if ctxs.len() != self.world_size || tensors.len() != self.world_size || root >= self.world_size {
            return Err(ComputeError::InvalidArgument(
                "in-process broadcast rank count or root invalid",
            ));
        }
        let root_bytes = tensors[root].to_raw_bytes(&ctxs[root])?;
        for r in 0..self.world_size {
            if r != root {
                upload_raw_bytes(&ctxs[r], &mut tensors[r], &root_bytes)?;
            }
        }
        Ok(())
    }

    fn split_group(
        &self,
        subgroup_ranks: &[usize],
        _color: i32,
        _key_offset: i32,
    ) -> ComputeResult<Arc<dyn CollectiveBackend>> {
        if subgroup_ranks.is_empty() {
            return Err(ComputeError::InvalidArgument(
                "split_group requires >= 1 rank",
            ));
        }
        for &r in subgroup_ranks {
            if r >= self.world_size {
                return Err(ComputeError::InvalidArgument(
                    "split_group rank index out of bounds",
                ));
            }
        }
        Ok(Self::new(subgroup_ranks.len()))
    }

    fn all_to_all(
        &self,
        ctxs: &[Arc<ComputeContext>],
        send_bufs: &[DenseTensor],
        recv_bufs: &mut [DenseTensor],
    ) -> ComputeResult<()> {
        let w = self.world_size;
        if ctxs.len() != w || send_bufs.len() != w || recv_bufs.len() != w {
            return Err(ComputeError::InvalidArgument(
                "in-process all_to_all rank count mismatch",
            ));
        }
        let total = send_bufs[0].numel();
        if total % w != 0 {
            return Err(ComputeError::InvalidArgument(
                "all_to_all numel must be divisible by world_size",
            ));
        }
        let dt = send_bufs[0].dtype();
        let chunk_bytes = (total / w) * dt.byte_size();
        let mut send_raws = Vec::with_capacity(w);
        for r in 0..w {
            if send_bufs[r].numel() != total || recv_bufs[r].numel() != total {
                return Err(ComputeError::InvalidArgument(
                    "all_to_all tensor numel mismatch across ranks",
                ));
            }
            send_raws.push(send_bufs[r].to_raw_bytes(&ctxs[r])?);
        }
        for dst in 0..w {
            let mut out = Vec::with_capacity(total * dt.byte_size());
            let start = dst * chunk_bytes;
            for src_raw in send_raws.iter().take(w) {
                out.extend_from_slice(&src_raw[start..start + chunk_bytes]);
            }
            upload_raw_bytes(&ctxs[dst], &mut recv_bufs[dst], &out)?;
        }
        Ok(())
    }

    fn send_recv_ring(
        &self,
        ctxs: &[Arc<ComputeContext>],
        send_bufs: &[DenseTensor],
        recv_bufs: &mut [DenseTensor],
        shift: usize,
    ) -> ComputeResult<()> {
        let w = self.world_size;
        if ctxs.len() != w || send_bufs.len() != w || recv_bufs.len() != w {
            return Err(ComputeError::InvalidArgument(
                "in-process send_recv_ring rank count mismatch",
            ));
        }
        let step = shift % w;
        let mut send_raws = Vec::with_capacity(w);
        for r in 0..w {
            send_raws.push(send_bufs[r].to_raw_bytes(&ctxs[r])?);
        }
        for r in 0..w {
            let src = (r + w - step) % w;
            upload_raw_bytes(&ctxs[r], &mut recv_bufs[r], &send_raws[src])?;
        }
        Ok(())
    }
}
