use std::sync::Arc;

use napi::bindgen_prelude::*;
use napi_derive::napi;

use synop_compute::ComputeContext;
use synop_dist::{
    DTensor, DTensorSpec, DeviceMesh, InProcessCollectiveBackend, Placement, ReduceOp,
    distribute_tensor as rust_distribute_tensor, init_device_mesh as rust_init_device_mesh,
};

use crate::{NativeTensor, cpu_ctx};
use crate::foundation::parse_dtype;

pub(super) fn dist_err<E: std::fmt::Debug>(e: E) -> Error {
    Error::from_reason(format!("synop-dist error: {e:?}"))
}

fn parse_reduce_op(name: &str) -> Result<ReduceOp> {
    match name.to_ascii_lowercase().as_str() {
        "sum" => Ok(ReduceOp::Sum),
        "avg" | "mean" => Ok(ReduceOp::Avg),
        "max" => Ok(ReduceOp::Max),
        "min" => Ok(ReduceOp::Min),
        "prod" => Ok(ReduceOp::Prod),
        other => Err(Error::from_reason(format!(
            "unknown reduce_op '{other}' (expected sum/avg/max/min/prod)"
        ))),
    }
}

pub(super) fn parse_placement(spec: &str) -> Result<Placement> {
    let lower = spec.to_ascii_lowercase();
    if lower == "replicate" {
        return Ok(Placement::Replicate);
    }
    if let Some(rest) = lower.strip_prefix("shard:") {
        let dim: usize = rest
            .parse()
            .map_err(|_| Error::from_reason(format!("invalid shard dim in '{spec}'")))?;
        return Ok(Placement::Shard(dim));
    }
    if let Some(rest) = lower.strip_prefix("partial:") {
        return Ok(Placement::Partial(parse_reduce_op(rest)?));
    }
    Err(Error::from_reason(format!(
        "unknown placement '{spec}' (expected 'replicate', 'shard:<dim>', or 'partial:<op>')"
    )))
}

pub(super) fn build_world_ctxs(world_size: usize) -> Result<Vec<Arc<ComputeContext>>> {
    let base = cpu_ctx()?;
    Ok((0..world_size).map(|_| Arc::clone(&base)).collect())
}

// ============================================================================
// Placement, DeviceMesh, DTensorSpec & DTensor
// ============================================================================

/// DTensor per-axis placement specification (`synop_dist::Placement`).
#[napi]
#[derive(Clone, Copy)]
pub struct NativePlacement {
    pub(crate) inner: Placement,
}

#[napi]
impl NativePlacement {
    #[napi(factory)]
    pub fn shard(dim: u32) -> Self {
        Self {
            inner: Placement::Shard(dim as usize),
        }
    }

    #[napi(factory)]
    pub fn replicate() -> Self {
        Self {
            inner: Placement::Replicate,
        }
    }

    #[napi(factory)]
    pub fn partial(reduce_op: Option<String>) -> Result<Self> {
        let op = parse_reduce_op(reduce_op.as_deref().unwrap_or("sum"))?;
        Ok(Self {
            inner: Placement::Partial(op),
        })
    }

    #[napi(getter)]
    pub fn kind(&self) -> String {
        match self.inner {
            Placement::Shard(_) => "shard".to_string(),
            Placement::Replicate => "replicate".to_string(),
            Placement::Partial(_) => "partial".to_string(),
        }
    }

    #[napi(getter)]
    pub fn shard_dim(&self) -> Option<u32> {
        match self.inner {
            Placement::Shard(d) => Some(d as u32),
            _ => None,
        }
    }

    #[napi]
    pub fn equals(&self, other: &NativePlacement) -> bool {
        self.inner == other.inner
    }

    #[napi]
    pub fn repr(&self) -> String {
        format!("Placement({:?})", self.inner)
    }
}

/// N-dimensional logical device topology (`synop_dist::DeviceMesh`).
#[napi]
pub struct NativeDeviceMesh {
    pub(crate) inner: Arc<DeviceMesh>,
}

#[napi]
impl NativeDeviceMesh {
    #[napi(factory)]
    pub fn in_process(mesh_shape: Vec<u32>, dim_names: Vec<String>) -> Result<Self> {
        let shape: Vec<usize> = mesh_shape.into_iter().map(|d| d as usize).collect();
        let world_size: usize = shape
            .iter()
            .try_fold(1usize, |acc, &d| if d == 0 { None } else { acc.checked_mul(d) })
            .ok_or_else(|| Error::from_reason("invalid mesh_shape"))?;
        let mut ctxs = Vec::with_capacity(world_size);
        for _ in 0..world_size {
            ctxs.push(ComputeContext::cpu(1).map_err(dist_err)?);
        }
        let backend = InProcessCollectiveBackend::new(world_size);
        let name_refs: Vec<&str> = dim_names.iter().map(String::as_str).collect();
        let mesh = DeviceMesh::init(&ctxs, &shape, &name_refs, backend).map_err(dist_err)?;
        Ok(Self { inner: mesh })
    }

    #[napi(getter)]
    pub fn mesh_shape(&self) -> Vec<u32> {
        self.inner.mesh_shape().iter().map(|&d| d as u32).collect()
    }

    #[napi(getter)]
    pub fn dim_names(&self) -> Vec<String> {
        self.inner.mesh_dim_names().to_vec()
    }

    #[napi(getter)]
    pub fn ndim(&self) -> u32 {
        self.inner.ndim() as u32
    }

    #[napi(getter)]
    pub fn world_size(&self) -> u32 {
        self.inner.world_size() as u32
    }

    #[napi]
    pub fn dim_size(&self, dim_name: String) -> Result<u32> {
        Ok(self.inner.dim_size(&dim_name).map_err(dist_err)? as u32)
    }

    #[napi]
    pub fn coord_of(&self, global_rank: u32) -> Result<Vec<u32>> {
        Ok(self
            .inner
            .coord_of(global_rank as usize)
            .map_err(dist_err)?
            .into_iter()
            .map(|c| c as u32)
            .collect())
    }

    #[napi]
    pub fn global_rank_at(&self, coords: Vec<u32>) -> Result<u32> {
        let cs: Vec<usize> = coords.into_iter().map(|c| c as usize).collect();
        Ok(self.inner.global_rank_at(&cs).map_err(dist_err)? as u32)
    }

    #[napi]
    pub fn axis_group_ranks(&self, dim_name: String) -> Result<Vec<Vec<u32>>> {
        let groups = self.inner.axis_groups_named(&dim_name).map_err(dist_err)?;
        Ok(groups
            .iter()
            .map(|g| g.global_ranks.iter().map(|&r| r as u32).collect())
            .collect())
    }

    #[napi]
    pub fn flatten(&self, dim_names: Vec<String>, merged_name: String) -> Result<Self> {
        let refs: Vec<&str> = dim_names.iter().map(String::as_str).collect();
        let flat = self.inner.flatten(&refs, &merged_name).map_err(dist_err)?;
        Ok(Self { inner: flat })
    }

    #[napi]
    pub fn repr(&self) -> String {
        format!(
            "DeviceMesh(shape={:?}, dims={:?}, world_size={})",
            self.inner.mesh_shape(),
            self.inner.mesh_dim_names(),
            self.inner.world_size()
        )
    }
}

/// Top-level convenience constructor matching `synop_dist::init_device_mesh`.
#[napi]
pub fn dist_init_device_mesh(
    mesh_shape: Vec<u32>,
    dim_names: Vec<String>,
) -> Result<NativeDeviceMesh> {
    let shape: Vec<usize> = mesh_shape.into_iter().map(|d| d as usize).collect();
    let world_size: usize = shape
        .iter()
        .try_fold(1usize, |acc, &d| if d == 0 { None } else { acc.checked_mul(d) })
        .ok_or_else(|| Error::from_reason("invalid mesh_shape"))?;
    let mut ctxs = Vec::with_capacity(world_size);
    for _ in 0..world_size {
        ctxs.push(ComputeContext::cpu(1).map_err(dist_err)?);
    }
    let backend = InProcessCollectiveBackend::new(world_size);
    let name_refs: Vec<&str> = dim_names.iter().map(String::as_str).collect();
    let mesh = rust_init_device_mesh(&ctxs, &shape, &name_refs, backend).map_err(dist_err)?;
    Ok(NativeDeviceMesh { inner: mesh })
}

/// Logical distributed tensor specification (`synop_dist::DTensorSpec`).
#[napi]
pub struct NativeDTensorSpec {
    inner: DTensorSpec,
}

#[napi]
impl NativeDTensorSpec {
    #[napi(constructor)]
    pub fn new(
        global_shape: Vec<i64>,
        dtype: Option<String>,
        placements: Vec<&NativePlacement>,
    ) -> Result<Self> {
        let dt = match dtype {
            Some(ref s) => parse_dtype(s)?,
            None => synop_dtype::ScalarDType::F32,
        };
        Ok(Self {
            inner: DTensorSpec {
                global_shape,
                dtype: dt,
                placements: placements.iter().map(|p| p.inner).collect(),
            },
        })
    }

    #[napi(getter)]
    pub fn global_shape(&self) -> Vec<i64> {
        self.inner.global_shape.clone()
    }

    #[napi(getter)]
    pub fn dtype(&self) -> String {
        self.inner.dtype.canonical_name().to_string()
    }

    #[napi]
    pub fn placements(&self) -> Vec<NativePlacement> {
        self.inner
            .placements
            .iter()
            .copied()
            .map(|inner| NativePlacement { inner })
            .collect()
    }

    #[napi]
    pub fn local_padded_shape(&self, mesh: &NativeDeviceMesh) -> Result<Vec<i64>> {
        self.inner
            .local_padded_shape(&mesh.inner)
            .map_err(dist_err)
    }
}

/// N-D Distributed Tensor backed by per-rank local shards (`synop_dist::DTensor`).
#[napi]
pub struct NativeDTensor {
    pub(super) ctxs: Vec<Arc<ComputeContext>>,
    pub(super) inner: DTensor,
}

#[napi]
impl NativeDTensor {
    #[napi(factory)]
    pub fn distribute(
        mesh: &NativeDeviceMesh,
        global_tensor: &NativeTensor,
        placements: Vec<&NativePlacement>,
    ) -> Result<Self> {
        let ctxs = build_world_ctxs(mesh.inner.world_size())?;
        let ps: Vec<Placement> = placements.iter().map(|p| p.inner).collect();
        let inner =
            rust_distribute_tensor(Arc::clone(&mesh.inner), &ctxs, global_tensor.tensor_ref()?, &ps)
                .map_err(dist_err)?;
        Ok(Self { ctxs, inner })
    }

    #[napi(getter)]
    pub fn global_shape(&self) -> Vec<i64> {
        self.inner.global_shape().to_vec()
    }

    #[napi(getter)]
    pub fn dtype(&self) -> String {
        self.inner.dtype().canonical_name().to_string()
    }

    #[napi(getter)]
    pub fn local_bytes_per_rank(&self) -> i64 {
        self.inner.local_bytes_per_rank() as i64
    }

    #[napi]
    pub fn spec(&self) -> NativeDTensorSpec {
        NativeDTensorSpec {
            inner: self.inner.spec().clone(),
        }
    }

    #[napi]
    pub fn placements(&self) -> Vec<NativePlacement> {
        self.inner
            .placements()
            .iter()
            .copied()
            .map(|inner| NativePlacement { inner })
            .collect()
    }

    #[napi]
    pub fn local_shards(&self) -> Vec<NativeTensor> {
        self.inner
            .local_shards()
            .iter()
            .cloned()
            .map(NativeTensor::from_inner)
            .collect()
    }

    #[napi]
    pub fn redistribute(&self, target_placements: Vec<&NativePlacement>) -> Result<Self> {
        let ps: Vec<Placement> = target_placements.iter().map(|p| p.inner).collect();
        let next = self.inner.redistribute(&self.ctxs, &ps).map_err(dist_err)?;
        Ok(Self {
            ctxs: self.ctxs.clone(),
            inner: next,
        })
    }
}

/// Distributes a global tensor across `mesh` using `NativePlacement` descriptors, returning a `NativeDTensor`.
#[napi]
pub fn dist_distribute_dtensor(
    mesh: &NativeDeviceMesh,
    global_tensor: &NativeTensor,
    placements: Vec<&NativePlacement>,
) -> Result<NativeDTensor> {
    NativeDTensor::distribute(mesh, global_tensor, placements)
}
