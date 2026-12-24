//! Live multi-GPU NVIDIA NCCL 2.x ProcessGroup PyO3 bindings (`synop.dist.NcclProcessGroup`).
//!
//! Shares the exact `DEV_CTXS` CUDA `ComputeContext`s with `synop.Tensor.to("cuda:i")` so every
//! collective (`all_reduce`, `all_reduce_coalesced`, `broadcast`, `all_gather`, `reduce_scatter`)
//! executes zero-copy directly on GPU device pointers with dedicated async communication streams.

use std::sync::Arc;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use synop_compute::ComputeContext;
use synop_dist::{CollectiveBackend, CommStreamPool, NcclCollectiveBackend};
use synop_opschema::{DeviceHandle, DeviceId, DeviceKind};

use crate::python::{PyTensor, device_ctx};

use super::{dist_err, parse_reduce_op};

/// Live multi-GPU NCCL 2.x process group with dedicated async communication streams.
#[pyclass(name = "NcclProcessGroup")]
pub struct PyNcclProcessGroup {
    device_ids: Vec<u32>,
    ctxs: Vec<Arc<ComputeContext>>,
    comm_pool: CommStreamPool,
    backend: Arc<NcclCollectiveBackend>,
}

impl PyNcclProcessGroup {
    pub(super) fn resolve_cuda_contexts(
        device_ids: Option<Vec<u32>>,
    ) -> PyResult<(Vec<u32>, Vec<Arc<ComputeContext>>)> {
        let ids: Vec<u32> = match device_ids {
            Some(v) => {
                if v.is_empty() {
                    return Err(PyValueError::new_err("device_ids must not be empty"));
                }
                v
            }
            None => {
                let devs = ComputeContext::enumerate_available_devices().map_err(dist_err)?;
                let cuda_ids: Vec<u32> = devs
                    .into_iter()
                    .filter(|d| d.handle().kind == DeviceKind::CUDA)
                    .map(|d| d.handle().id.0)
                    .collect();
                if cuda_ids.is_empty() {
                    return Err(PyValueError::new_err(
                        "no CUDA devices available for NcclProcessGroup",
                    ));
                }
                cuda_ids
            }
        };
        let mut ctxs = Vec::with_capacity(ids.len());
        for &ord in &ids {
            let handle = DeviceHandle::new(DeviceKind::CUDA, DeviceId(ord));
            ctxs.push(device_ctx(handle)?);
        }
        Ok((ids, ctxs))
    }
}

#[pymethods]
impl PyNcclProcessGroup {
    #[new]
    #[pyo3(signature = (device_ids=None))]
    fn new(device_ids: Option<Vec<u32>>) -> PyResult<Self> {
        let (ids, ctxs) = Self::resolve_cuda_contexts(device_ids)?;
        let backend = NcclCollectiveBackend::from_cuda_contexts(&ctxs).map_err(dist_err)?;
        let comm_pool = CommStreamPool::new(&ctxs).map_err(dist_err)?;
        Ok(Self {
            device_ids: ids,
            ctxs,
            comm_pool,
            backend,
        })
    }

    #[getter]
    fn world_size(&self) -> usize {
        self.ctxs.len()
    }

    #[getter]
    fn device_ids(&self) -> Vec<u32> {
        self.device_ids.clone()
    }

    #[getter]
    fn nccl_version(&self) -> i32 {
        self.backend.nccl_version()
    }

    #[getter]
    fn backend_name(&self) -> &'static str {
        self.backend.name()
    }

    /// Synchronize all GPU compute & communication streams in this process group.
    fn synchronize(&self) -> PyResult<()> {
        for c in &self.ctxs {
            c.synchronize().map_err(dist_err)?;
        }
        Ok(())
    }

    /// Zero-copy in-place NCCL AllReduce across all GPUs (`tensors[rank]` on `cuda:{device_ids[rank]}`).
    #[pyo3(signature = (tensors, op="avg", async_op=false))]
    fn all_reduce(
        &self,
        tensors: Vec<PyRef<'_, PyTensor>>,
        op: &str,
        async_op: bool,
    ) -> PyResult<()> {
        let reduce_op = parse_reduce_op(op)?;
        let mut clones: Vec<_> = tensors.iter().map(|t| t.inner.clone()).collect();
        let handle = self
            .backend
            .all_reduce_async(
                &self.ctxs,
                self.comm_pool.reduce_scatter_streams(),
                &mut clones,
                reduce_op,
            )
            .map_err(dist_err)?;
        handle.wait_on_compute_streams(&self.ctxs).map_err(dist_err)?;
        if !async_op {
            handle.synchronize_host(&self.ctxs).map_err(dist_err)?;
        }
        Ok(())
    }

    /// Coalesced multi-tensor in-place NCCL AllReduce in a SINGLE `ncclGroupStart/End` launch.
    ///
    /// `param_tensors[p][rank]` is the GPU tensor for parameter `p` on rank `rank`.
    #[pyo3(signature = (param_tensors, op="avg", async_op=false))]
    fn all_reduce_coalesced(
        &self,
        param_tensors: Vec<Vec<PyRef<'_, PyTensor>>>,
        op: &str,
        async_op: bool,
    ) -> PyResult<()> {
        let reduce_op = parse_reduce_op(op)?;
        let groups: Vec<Vec<_>> = param_tensors
            .iter()
            .map(|g| g.iter().map(|t| t.inner.clone()).collect())
            .collect();
        let handle = self
            .backend
            .all_reduce_coalesced_async(
                &self.ctxs,
                self.comm_pool.reduce_scatter_streams(),
                &groups,
                reduce_op,
            )
            .map_err(dist_err)?;
        handle.wait_on_compute_streams(&self.ctxs).map_err(dist_err)?;
        if !async_op {
            handle.synchronize_host(&self.ctxs).map_err(dist_err)?;
        }
        Ok(())
    }

    /// Zero-copy in-place NCCL Broadcast from `root` GPU to all other GPUs in this group.
    #[pyo3(signature = (tensors, root=0))]
    fn broadcast(&self, tensors: Vec<PyRef<'_, PyTensor>>, root: usize) -> PyResult<()> {
        let mut clones: Vec<_> = tensors.iter().map(|t| t.inner.clone()).collect();
        self.backend
            .broadcast(&self.ctxs, &mut clones, root)
            .map_err(dist_err)
    }

    /// Zero-copy NCCL AllGather across all GPUs (`shards[r]` -> `out_full[r]`).
    #[pyo3(signature = (shards, out_full, async_op=false))]
    fn all_gather(
        &self,
        shards: Vec<PyRef<'_, PyTensor>>,
        out_full: Vec<PyRef<'_, PyTensor>>,
        async_op: bool,
    ) -> PyResult<()> {
        let shard_clones: Vec<_> = shards.iter().map(|t| t.inner.clone()).collect();
        let mut out_clones: Vec<_> = out_full.iter().map(|t| t.inner.clone()).collect();
        let handle = self
            .backend
            .all_gather_async(
                &self.ctxs,
                self.comm_pool.all_gather_streams(),
                &shard_clones,
                &mut out_clones,
            )
            .map_err(dist_err)?;
        handle.wait_on_compute_streams(&self.ctxs).map_err(dist_err)?;
        if !async_op {
            handle.synchronize_host(&self.ctxs).map_err(dist_err)?;
        }
        Ok(())
    }

    /// Zero-copy NCCL ReduceScatter across all GPUs (`full_inputs[r]` -> `out_shards[r]`).
    #[pyo3(signature = (full_inputs, out_shards, op="avg", async_op=false))]
    fn reduce_scatter(
        &self,
        full_inputs: Vec<PyRef<'_, PyTensor>>,
        out_shards: Vec<PyRef<'_, PyTensor>>,
        op: &str,
        async_op: bool,
    ) -> PyResult<()> {
        let reduce_op = parse_reduce_op(op)?;
        let full_clones: Vec<_> = full_inputs.iter().map(|t| t.inner.clone()).collect();
        let mut out_clones: Vec<_> = out_shards.iter().map(|t| t.inner.clone()).collect();
        let handle = self
            .backend
            .reduce_scatter_async(
                &self.ctxs,
                self.comm_pool.reduce_scatter_streams(),
                &full_clones,
                &mut out_clones,
                reduce_op,
            )
            .map_err(dist_err)?;
        handle.wait_on_compute_streams(&self.ctxs).map_err(dist_err)?;
        if !async_op {
            handle.synchronize_host(&self.ctxs).map_err(dist_err)?;
        }
        Ok(())
    }

    /// Zero-copy uniform NCCL All-to-All across all in-process GPUs (`send_bufs[r]` -> `recv_bufs[r]`).
    #[pyo3(signature = (send_bufs, recv_bufs))]
    fn all_to_all(
        &self,
        send_bufs: Vec<PyRef<'_, PyTensor>>,
        recv_bufs: Vec<PyRef<'_, PyTensor>>,
    ) -> PyResult<()> {
        let send_clones: Vec<_> = send_bufs.iter().map(|t| t.inner.clone()).collect();
        let mut recv_clones: Vec<_> = recv_bufs.iter().map(|t| t.inner.clone()).collect();
        self.backend
            .all_to_all(&self.ctxs, &send_clones, &mut recv_clones)
            .map_err(dist_err)
    }

    /// Zero-copy variable-length NCCL All-to-All (`all_to_all_v`) for imbalanced MoE EP.
    #[pyo3(signature = (send_bufs, recv_bufs, send_splits, recv_splits, async_op=false))]
    fn all_to_all_v(
        &self,
        send_bufs: Vec<PyRef<'_, PyTensor>>,
        recv_bufs: Vec<PyRef<'_, PyTensor>>,
        send_splits: Vec<Vec<usize>>,
        recv_splits: Vec<Vec<usize>>,
        async_op: bool,
    ) -> PyResult<()> {
        let send_clones: Vec<_> = send_bufs.iter().map(|t| t.inner.clone()).collect();
        let mut recv_clones: Vec<_> = recv_bufs.iter().map(|t| t.inner.clone()).collect();
        let handle = self
            .backend
            .all_to_all_v_async(
                &self.ctxs,
                self.comm_pool.all_gather_streams(),
                &send_clones,
                &mut recv_clones,
                &send_splits,
                &recv_splits,
            )
            .map_err(dist_err)?;
        handle.wait_on_compute_streams(&self.ctxs).map_err(dist_err)?;
        if !async_op {
            handle.synchronize_host(&self.ctxs).map_err(dist_err)?;
        }
        Ok(())
    }

    fn __repr__(&self) -> String {
        format!(
            "NcclProcessGroup(world_size={}, device_ids={:?}, nccl_version={})",
            self.ctxs.len(),
            self.device_ids,
            self.backend.nccl_version()
        )
    }
}
