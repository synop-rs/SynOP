//! Multi-Process / Multi-Node SPMD NCCL 2.x ProcessGroup PyO3 bindings
//! (`synop.dist.SpmdProcessGroup`, `synop.dist.SpmdWorkHandle`).

use std::sync::Arc;
use std::time::Duration;

use pyo3::prelude::*;

use synop_compute::ComputeContext;
use synop_dist::{NcclSpmdCommunicator, SpmdEnv, SpmdWorkHandle};
use synop_opschema::{DeviceHandle, DeviceId, DeviceKind};

use crate::python::{PyTensor, device_ctx};

use super::{dist_err, parse_reduce_op};

/// Non-blocking completion handle for an async SPMD collective on `comm_stream`.
#[pyclass(name = "SpmdWorkHandle")]
pub struct PySpmdWorkHandle {
    handle: SpmdWorkHandle,
    ctx: Arc<ComputeContext>,
}

#[pymethods]
impl PySpmdWorkHandle {
    /// Device-side stream wait: makes compute stream wait for this collective (zero host stall).
    fn wait_on_compute(&self) -> PyResult<()> {
        self.handle
            .wait_on_compute_stream(&self.ctx)
            .map_err(dist_err)
    }

    /// Host-side wait: blocks until this collective completes on the GPU.
    fn wait(&self) -> PyResult<()> {
        self.handle.synchronize_host(&self.ctx).map_err(dist_err)
    }

    fn is_completed(&self) -> PyResult<bool> {
        self.handle.is_complete(&self.ctx).map_err(dist_err)
    }
}

/// Real multi-process / multi-node SPMD NCCL 2.x process group (`1 process = 1 rank = 1 GPU`).
#[pyclass(name = "SpmdProcessGroup")]
pub struct PySpmdProcessGroup {
    comm: Arc<NcclSpmdCommunicator>,
}

#[pymethods]
impl PySpmdProcessGroup {
    /// Bootstraps from `RANK`, `LOCAL_RANK`, `WORLD_SIZE`, `MASTER_ADDR`, `MASTER_PORT`
    /// (or SLURM `SLURM_PROCID`, `SLURM_LOCALID`, `SLURM_NTASKS`).
    #[staticmethod]
    #[pyo3(signature = (group_name="default", timeout_secs=60.0))]
    fn init_from_env(group_name: &str, timeout_secs: f64) -> PyResult<Self> {
        let env = SpmdEnv::from_env().map_err(dist_err)?;
        let handle = DeviceHandle::new(DeviceKind::CUDA, DeviceId(env.local_rank as u32));
        let ctx = device_ctx(handle)?;
        let timeout = Duration::from_secs_f64(timeout_secs.max(1.0));
        let comm = NcclSpmdCommunicator::init(
            ctx,
            env.rank,
            env.world_size,
            env.local_rank,
            &env.master_addr,
            env.master_port,
            group_name,
            timeout,
        )
        .map_err(dist_err)?;
        Ok(Self { comm })
    }

    /// Bootstraps with explicit rank, world_size, local_rank, master_addr, and master_port.
    #[staticmethod]
    #[pyo3(signature = (rank, world_size, local_rank=None, master_addr="127.0.0.1", master_port=29500, group_name="default", timeout_secs=60.0))]
    fn init(
        rank: usize,
        world_size: usize,
        local_rank: Option<usize>,
        master_addr: &str,
        master_port: u16,
        group_name: &str,
        timeout_secs: f64,
    ) -> PyResult<Self> {
        let lr = local_rank.unwrap_or(rank);
        let handle = DeviceHandle::new(DeviceKind::CUDA, DeviceId(lr as u32));
        let ctx = device_ctx(handle)?;
        let timeout = Duration::from_secs_f64(timeout_secs.max(1.0));
        let comm = NcclSpmdCommunicator::init(
            ctx,
            rank,
            world_size,
            lr,
            master_addr,
            master_port,
            group_name,
            timeout,
        )
        .map_err(dist_err)?;
        Ok(Self { comm })
    }

    #[getter]
    fn rank(&self) -> usize {
        self.comm.rank()
    }

    #[getter]
    fn local_rank(&self) -> usize {
        self.comm.local_rank()
    }

    #[getter]
    fn world_size(&self) -> usize {
        self.comm.world_size()
    }

    #[getter]
    fn device(&self) -> String {
        format!("cuda:{}", self.comm.local_rank())
    }

    #[getter]
    fn nccl_version(&self) -> i32 {
        self.comm.nccl_version()
    }

    fn synchronize(&self) -> PyResult<()> {
        self.comm.synchronize().map_err(dist_err)
    }

    fn barrier(&self) -> PyResult<()> {
        self.comm.barrier().map_err(dist_err)
    }

    /// Splits this SPMD communicator into a subgroup via `ncclCommSplit` (for 2D/3D TP×DP×PP meshes).
    /// Pass `color = NCCL_SPLIT_NOCOLOR (-1)` to opt out while participating collectively.
    #[pyo3(signature = (color, key, new_rank, new_world_size))]
    fn split(
        &self,
        color: i32,
        key: i32,
        new_rank: usize,
        new_world_size: usize,
    ) -> PyResult<Option<Self>> {
        let sub = self
            .comm
            .split(color, key, new_rank, new_world_size)
            .map_err(dist_err)?;
        Ok(sub.map(|comm| Self { comm }))
    }

    #[pyo3(signature = (tensor, op="avg", async_op=false))]
    fn all_reduce(
        &self,
        tensor: PyRef<'_, PyTensor>,
        op: &str,
        async_op: bool,
    ) -> PyResult<Option<PySpmdWorkHandle>> {
        let reduce_op = parse_reduce_op(op)?;
        let h = self
            .comm
            .all_reduce_async(&tensor.inner, reduce_op)
            .map_err(dist_err)?;
        if async_op {
            Ok(Some(PySpmdWorkHandle {
                handle: h,
                ctx: Arc::clone(self.comm.context()),
            }))
        } else {
            h.wait_on_compute_stream(self.comm.context())
                .map_err(dist_err)?;
            h.synchronize_host(self.comm.context()).map_err(dist_err)?;
            Ok(None)
        }
    }

    #[pyo3(signature = (tensors, op="avg", async_op=false))]
    fn all_reduce_coalesced(
        &self,
        tensors: Vec<PyRef<'_, PyTensor>>,
        op: &str,
        async_op: bool,
    ) -> PyResult<Option<PySpmdWorkHandle>> {
        let reduce_op = parse_reduce_op(op)?;
        let clones: Vec<_> = tensors.iter().map(|t| t.inner.clone()).collect();
        let h = self
            .comm
            .all_reduce_coalesced_async(&clones, reduce_op)
            .map_err(dist_err)?;
        if async_op {
            Ok(Some(PySpmdWorkHandle {
                handle: h,
                ctx: Arc::clone(self.comm.context()),
            }))
        } else {
            h.wait_on_compute_stream(self.comm.context())
                .map_err(dist_err)?;
            h.synchronize_host(self.comm.context()).map_err(dist_err)?;
            Ok(None)
        }
    }

    #[pyo3(signature = (tensor, root=0, async_op=false))]
    fn broadcast(
        &self,
        tensor: PyRef<'_, PyTensor>,
        root: usize,
        async_op: bool,
    ) -> PyResult<Option<PySpmdWorkHandle>> {
        let h = self
            .comm
            .broadcast_async(&tensor.inner, root)
            .map_err(dist_err)?;
        if async_op {
            Ok(Some(PySpmdWorkHandle {
                handle: h,
                ctx: Arc::clone(self.comm.context()),
            }))
        } else {
            h.wait_on_compute_stream(self.comm.context())
                .map_err(dist_err)?;
            h.synchronize_host(self.comm.context()).map_err(dist_err)?;
            Ok(None)
        }
    }

    #[pyo3(signature = (send_shard, recv_full, async_op=false))]
    fn all_gather(
        &self,
        send_shard: PyRef<'_, PyTensor>,
        recv_full: PyRef<'_, PyTensor>,
        async_op: bool,
    ) -> PyResult<Option<PySpmdWorkHandle>> {
        let h = self
            .comm
            .all_gather_async(&send_shard.inner, &recv_full.inner)
            .map_err(dist_err)?;
        if async_op {
            Ok(Some(PySpmdWorkHandle {
                handle: h,
                ctx: Arc::clone(self.comm.context()),
            }))
        } else {
            h.wait_on_compute_stream(self.comm.context())
                .map_err(dist_err)?;
            h.synchronize_host(self.comm.context()).map_err(dist_err)?;
            Ok(None)
        }
    }

    #[pyo3(signature = (send_full, recv_shard, op="avg", async_op=false))]
    fn reduce_scatter(
        &self,
        send_full: PyRef<'_, PyTensor>,
        recv_shard: PyRef<'_, PyTensor>,
        op: &str,
        async_op: bool,
    ) -> PyResult<Option<PySpmdWorkHandle>> {
        let reduce_op = parse_reduce_op(op)?;
        let h = self
            .comm
            .reduce_scatter_async(&send_full.inner, &recv_shard.inner, reduce_op)
            .map_err(dist_err)?;
        if async_op {
            Ok(Some(PySpmdWorkHandle {
                handle: h,
                ctx: Arc::clone(self.comm.context()),
            }))
        } else {
            h.wait_on_compute_stream(self.comm.context())
                .map_err(dist_err)?;
            h.synchronize_host(self.comm.context()).map_err(dist_err)?;
            Ok(None)
        }
    }

    #[pyo3(signature = (send_buf, recv_buf, async_op=false))]
    fn all_to_all(
        &self,
        send_buf: PyRef<'_, PyTensor>,
        recv_buf: PyRef<'_, PyTensor>,
        async_op: bool,
    ) -> PyResult<Option<PySpmdWorkHandle>> {
        let h = self
            .comm
            .all_to_all_async(&send_buf.inner, &recv_buf.inner)
            .map_err(dist_err)?;
        if async_op {
            Ok(Some(PySpmdWorkHandle {
                handle: h,
                ctx: Arc::clone(self.comm.context()),
            }))
        } else {
            h.wait_on_compute_stream(self.comm.context())
                .map_err(dist_err)?;
            h.synchronize_host(self.comm.context()).map_err(dist_err)?;
            Ok(None)
        }
    }

    #[pyo3(signature = (send_buf, recv_buf, send_splits, recv_splits, async_op=false))]
    fn all_to_all_v(
        &self,
        send_buf: PyRef<'_, PyTensor>,
        recv_buf: PyRef<'_, PyTensor>,
        send_splits: Vec<usize>,
        recv_splits: Vec<usize>,
        async_op: bool,
    ) -> PyResult<Option<PySpmdWorkHandle>> {
        let h = self
            .comm
            .all_to_all_v_async(&send_buf.inner, &recv_buf.inner, &send_splits, &recv_splits)
            .map_err(dist_err)?;
        if async_op {
            Ok(Some(PySpmdWorkHandle {
                handle: h,
                ctx: Arc::clone(self.comm.context()),
            }))
        } else {
            h.wait_on_compute_stream(self.comm.context())
                .map_err(dist_err)?;
            h.synchronize_host(self.comm.context()).map_err(dist_err)?;
            Ok(None)
        }
    }

    #[pyo3(signature = (send_tensor=None, send_peer=None, recv_tensor=None, recv_peer=None, async_op=false))]
    fn send_recv(
        &self,
        send_tensor: Option<PyRef<'_, PyTensor>>,
        send_peer: Option<usize>,
        recv_tensor: Option<PyRef<'_, PyTensor>>,
        recv_peer: Option<usize>,
        async_op: bool,
    ) -> PyResult<Option<PySpmdWorkHandle>> {
        let s_pair = match (&send_tensor, send_peer) {
            (Some(t), Some(p)) => Some((&t.inner, p)),
            _ => None,
        };
        let r_pair = match (&recv_tensor, recv_peer) {
            (Some(t), Some(p)) => Some((&t.inner, p)),
            _ => None,
        };
        let h = self.comm.send_recv_async(s_pair, r_pair).map_err(dist_err)?;
        if async_op {
            Ok(Some(PySpmdWorkHandle {
                handle: h,
                ctx: Arc::clone(self.comm.context()),
            }))
        } else {
            h.wait_on_compute_stream(self.comm.context())
                .map_err(dist_err)?;
            h.synchronize_host(self.comm.context()).map_err(dist_err)?;
            Ok(None)
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "SpmdProcessGroup(rank={}/{}, local_rank={}, nccl_version={})",
            self.comm.rank(),
            self.comm.world_size(),
            self.comm.local_rank(),
            self.comm.nccl_version()
        )
    }
}
