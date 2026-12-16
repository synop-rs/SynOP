//! N-D [`DeviceMesh`] (`init_device_mesh` — PyTorch 2.x parity + N-D generalization):
//! - Organizes `world_size = prod(mesh_shape)` ranks into an N-dimensional logical grid
//!   (e.g., 2D HSDP `(2, 4)` named `["replicate", "shard"]`, or 4D `(dp_replicate, dp_shard, cp, tp)`).
//! - Pre-builds per-axis subgroup [`CollectiveBackend`] communicators via `split_group` (`ncclCommSplit`
//!   on NCCL 2.18+ or subgroup init fallback / `InProcessCollectiveBackend` on CPU).
//! - Owns a dedicated [`CommStreamPool`] for zero-host-stall compute↔communication stream overlap.
//! - Supports `submesh(...)` axis slicing and `flatten(...)` contiguous-axis merging.

use std::sync::Arc;

use synop_compute::{ComputeContext, ComputeError, ComputeResult};
use synop_hal::DeviceKind;

use crate::backend::{CollectiveBackend, CommStreamPool};

/// One orthogonal rank subgroup along a single [`DeviceMesh`] dimension (e.g., one 4-GPU `"shard"` group).
pub struct MeshAxisGroup {
    /// Ordered global rank indices belonging to this subgroup (length == `mesh_shape[dim]`).
    pub global_ranks: Vec<usize>,
    /// Dedicated subgroup collective communicator covering `global_ranks`.
    pub backend: Arc<dyn CollectiveBackend>,
}

/// Logical N-dimensional device topology with pre-split per-axis subgroup communicators and
/// dedicated high-priority communication streams.
pub struct DeviceMesh {
    device_kind: DeviceKind,
    mesh_shape: Vec<usize>,
    mesh_dim_names: Vec<String>,
    /// Row-major global rank table (length == `prod(mesh_shape)`).
    global_ranks: Vec<usize>,
    /// `axis_groups[dim]` lists all disjoint rank subgroups along axis `dim`.
    axis_groups: Vec<Vec<MeshAxisGroup>>,
    /// Root communicator covering all ranks in this mesh.
    root_backend: Arc<dyn CollectiveBackend>,
    /// Dedicated high-priority `all_gather` / `reduce_scatter` streams indexed by global rank.
    comm_streams: Arc<CommStreamPool>,
}

impl DeviceMesh {
    /// Initializes an N-D [`DeviceMesh`] matching PyTorch's `init_device_mesh(device, shape, dim_names)`.
    ///
    /// Example:
    /// `DeviceMesh::init(&ctxs, &[2, 4], &["replicate", "shard"], backend)` creates a 2×4 HSDP mesh
    /// with 4 `"replicate"` groups of size 2 (`[0,4],[1,5],[2,6],[3,7]`) and 2 `"shard"` groups of
    /// size 4 (`[0,1,2,3],[4,5,6,7]`).
    pub fn init(
        ctxs: &[Arc<ComputeContext>],
        mesh_shape: &[usize],
        mesh_dim_names: &[&str],
        root_backend: Arc<dyn CollectiveBackend>,
    ) -> ComputeResult<Arc<Self>> {
        if mesh_shape.is_empty() {
            return Err(ComputeError::InvalidArgument(
                "DeviceMesh requires at least 1 dimension",
            ));
        }
        if mesh_shape.len() != mesh_dim_names.len() {
            return Err(ComputeError::InvalidArgument(
                "DeviceMesh mesh_shape and mesh_dim_names length mismatch",
            ));
        }
        let mut world_size = 1usize;
        for &d in mesh_shape {
            if d == 0 {
                return Err(ComputeError::InvalidArgument(
                    "DeviceMesh dimension size must be >= 1",
                ));
            }
            world_size = world_size
                .checked_mul(d)
                .ok_or(ComputeError::InvalidArgument("DeviceMesh world_size overflow"))?;
        }
        if ctxs.len() != world_size || root_backend.world_size() != world_size {
            return Err(ComputeError::InvalidArgument(
                "DeviceMesh world_size must match ctxs.len() and root_backend.world_size()",
            ));
        }
        for i in 0..mesh_dim_names.len() {
            if mesh_dim_names[i].is_empty() {
                return Err(ComputeError::InvalidArgument(
                    "DeviceMesh dim name cannot be empty",
                ));
            }
            for j in (i + 1)..mesh_dim_names.len() {
                if mesh_dim_names[i] == mesh_dim_names[j] {
                    return Err(ComputeError::InvalidArgument(
                        "DeviceMesh dim names must be unique",
                    ));
                }
            }
        }

        let device_kind = ctxs[0].device().handle().kind;
        let global_ranks: Vec<usize> = (0..world_size).collect();
        let comm_streams = Arc::new(CommStreamPool::new(ctxs)?);
        let axis_groups = Self::build_axis_groups(mesh_shape, &global_ranks, root_backend.as_ref())?;

        Ok(Arc::new(Self {
            device_kind,
            mesh_shape: mesh_shape.to_vec(),
            mesh_dim_names: mesh_dim_names.iter().map(|s| (*s).to_string()).collect(),
            global_ranks,
            axis_groups,
            root_backend,
            comm_streams,
        }))
    }

    fn build_axis_groups(
        mesh_shape: &[usize],
        global_ranks: &[usize],
        root_backend: &dyn CollectiveBackend,
    ) -> ComputeResult<Vec<Vec<MeshAxisGroup>>> {
        let ndim = mesh_shape.len();
        let strides = compute_strides(mesh_shape);
        let mut all_axes = Vec::with_capacity(ndim);

        for dim in 0..ndim {
            let dim_size = mesh_shape[dim];
            let dim_stride = strides[dim];
            let outer_count = global_ranks.len() / dim_size;
            let mut groups = Vec::with_capacity(outer_count);

            // Enumerate every fixed coordinate tuple for all axes != `dim`.
            let other_dims: Vec<usize> = (0..ndim).filter(|&d| d != dim).collect();
            let other_shape: Vec<usize> = other_dims.iter().map(|&d| mesh_shape[d]).collect();

            for g_idx in 0..outer_count {
                let mut coords = vec![0usize; ndim];
                let mut rem = g_idx;
                for i in (0..other_dims.len()).rev() {
                    let s = other_shape[i];
                    coords[other_dims[i]] = rem % s;
                    rem /= s;
                }
                let mut base_flat = 0usize;
                for d in 0..ndim {
                    base_flat += coords[d] * strides[d];
                }
                let mut grp_ranks = Vec::with_capacity(dim_size);
                for k in 0..dim_size {
                    grp_ranks.push(global_ranks[base_flat + k * dim_stride]);
                }
                let color = ((dim as i32) << 16) | (g_idx as i32);
                let sub_backend = root_backend.split_group(&grp_ranks, color, 0)?;
                groups.push(MeshAxisGroup {
                    global_ranks: grp_ranks,
                    backend: sub_backend,
                });
            }
            all_axes.push(groups);
        }
        Ok(all_axes)
    }

    pub fn device_kind(&self) -> DeviceKind {
        self.device_kind
    }

    pub fn mesh_shape(&self) -> &[usize] {
        &self.mesh_shape
    }

    pub fn mesh_dim_names(&self) -> &[String] {
        &self.mesh_dim_names
    }

    pub fn ndim(&self) -> usize {
        self.mesh_shape.len()
    }

    pub fn world_size(&self) -> usize {
        self.global_ranks.len()
    }

    pub fn global_ranks(&self) -> &[usize] {
        &self.global_ranks
    }

    pub fn root_backend(&self) -> &Arc<dyn CollectiveBackend> {
        &self.root_backend
    }

    pub fn comm_streams(&self) -> &Arc<CommStreamPool> {
        &self.comm_streams
    }

    /// Resolves a named mesh axis to its dimension index (`0..ndim`).
    pub fn dim_index(&self, dim_name: &str) -> ComputeResult<usize> {
        self.mesh_dim_names
            .iter()
            .position(|n| n == dim_name)
            .ok_or(ComputeError::InvalidArgument("unknown DeviceMesh dim name"))
    }

    /// Size of the named mesh axis.
    pub fn dim_size(&self, dim_name: &str) -> ComputeResult<usize> {
        Ok(self.mesh_shape[self.dim_index(dim_name)?])
    }

    /// Size of axis `dim`.
    pub fn dim_size_at(&self, dim: usize) -> usize {
        self.mesh_shape[dim]
    }

    /// Returns all disjoint rank subgroups along axis `dim`.
    pub fn axis_groups(&self, dim: usize) -> &[MeshAxisGroup] {
        &self.axis_groups[dim]
    }

    /// Returns all disjoint rank subgroups along named axis `dim_name`.
    pub fn axis_groups_named(&self, dim_name: &str) -> ComputeResult<&[MeshAxisGroup]> {
        Ok(&self.axis_groups[self.dim_index(dim_name)?])
    }

    /// Returns the N-D coordinate vector of `global_rank` in this mesh.
    pub fn coord_of(&self, global_rank: usize) -> ComputeResult<Vec<usize>> {
        let flat = self
            .global_ranks
            .iter()
            .position(|&r| r == global_rank)
            .ok_or(ComputeError::InvalidArgument(
                "global_rank not present in DeviceMesh",
            ))?;
        let strides = compute_strides(&self.mesh_shape);
        let mut coords = vec![0usize; self.mesh_shape.len()];
        let mut rem = flat;
        for d in 0..self.mesh_shape.len() {
            coords[d] = rem / strides[d];
            rem %= strides[d];
        }
        Ok(coords)
    }

    /// Returns the global rank located at N-D `coords`.
    pub fn global_rank_at(&self, coords: &[usize]) -> ComputeResult<usize> {
        if coords.len() != self.mesh_shape.len() {
            return Err(ComputeError::InvalidArgument("coords ndim mismatch"));
        }
        let strides = compute_strides(&self.mesh_shape);
        let mut flat = 0usize;
        for d in 0..coords.len() {
            if coords[d] >= self.mesh_shape[d] {
                return Err(ComputeError::InvalidArgument("coord out of bounds"));
            }
            flat += coords[d] * strides[d];
        }
        Ok(self.global_ranks[flat])
    }

    /// Returns the subgroup containing `global_rank` along axis `dim`.
    pub fn group_for_rank(&self, dim: usize, global_rank: usize) -> ComputeResult<&MeshAxisGroup> {
        self.axis_groups[dim]
            .iter()
            .find(|g| g.global_ranks.contains(&global_rank))
            .ok_or(ComputeError::InvalidArgument(
                "rank not found in DeviceMesh axis groups",
            ))
    }

    /// Slices a sub-mesh containing only the requested `dim_names` anchored at `anchor_rank`
    /// (matching PyTorch's `mesh["shard"]` / `mesh["dp_replicate", "dp_shard"]`).
    pub fn submesh(
        &self,
        dim_names: &[&str],
        anchor_rank: usize,
    ) -> ComputeResult<Arc<DeviceMesh>> {
        if dim_names.is_empty() {
            return Err(ComputeError::InvalidArgument(
                "submesh requires at least 1 dim name",
            ));
        }
        let anchor_coords = self.coord_of(anchor_rank)?;
        let mut kept_dims = Vec::with_capacity(dim_names.len());
        let mut sub_shape = Vec::with_capacity(dim_names.len());
        let mut sub_names = Vec::with_capacity(dim_names.len());
        for &name in dim_names {
            let idx = self.dim_index(name)?;
            if kept_dims.contains(&idx) {
                return Err(ComputeError::InvalidArgument(
                    "duplicate dim name in submesh",
                ));
            }
            kept_dims.push(idx);
            sub_shape.push(self.mesh_shape[idx]);
            sub_names.push(name.to_string());
        }

        let sub_world: usize = sub_shape.iter().product();
        let sub_strides = compute_strides(&sub_shape);
        let mut sub_ranks = Vec::with_capacity(sub_world);
        for flat in 0..sub_world {
            let mut full_coords = anchor_coords.clone();
            let mut rem = flat;
            for i in 0..kept_dims.len() {
                let c = rem / sub_strides[i];
                rem %= sub_strides[i];
                full_coords[kept_dims[i]] = c;
            }
            sub_ranks.push(self.global_rank_at(&full_coords)?);
        }

        let sub_root = self.root_backend.split_group(&sub_ranks, 777, 0)?;
        let axis_groups = Self::build_axis_groups(&sub_shape, &sub_ranks, self.root_backend.as_ref())?;
        Ok(Arc::new(Self {
            device_kind: self.device_kind,
            mesh_shape: sub_shape,
            mesh_dim_names: sub_names,
            global_ranks: sub_ranks,
            axis_groups,
            root_backend: sub_root,
            comm_streams: Arc::clone(&self.comm_streams),
        }))
    }

    /// Flattens a contiguous range of named axes (e.g., `["dp_replicate", "dp_shard"] -> "dp"`)
    /// into a single combined mesh dimension (matching PyTorch's `mesh[...]._flatten()`).
    pub fn flatten(&self, dim_names: &[&str], merged_name: &str) -> ComputeResult<Arc<DeviceMesh>> {
        if dim_names.is_empty() || merged_name.is_empty() {
            return Err(ComputeError::InvalidArgument(
                "flatten requires non-empty dim_names and merged_name",
            ));
        }
        let mut indices = Vec::with_capacity(dim_names.len());
        for &name in dim_names {
            indices.push(self.dim_index(name)?);
        }
        for w in indices.windows(2) {
            if w[1] != w[0] + 1 {
                return Err(ComputeError::InvalidArgument(
                    "flatten requires contiguous mesh dimensions in order",
                ));
            }
        }
        let first = indices[0];
        let last = *indices
            .last()
            .ok_or(ComputeError::InvalidArgument("flatten requires >= 1 mesh dimension"))?;
        let merged_size: usize = indices.iter().map(|&i| self.mesh_shape[i]).product();

        let mut new_shape = Vec::new();
        let mut new_names = Vec::new();
        for d in 0..self.mesh_shape.len() {
            if d == first {
                new_shape.push(merged_size);
                new_names.push(merged_name.to_string());
            } else if d > first && d <= last {
                continue;
            } else {
                new_shape.push(self.mesh_shape[d]);
                new_names.push(self.mesh_dim_names[d].clone());
            }
        }
        let axis_groups =
            Self::build_axis_groups(&new_shape, &self.global_ranks, self.root_backend.as_ref())?;
        Ok(Arc::new(Self {
            device_kind: self.device_kind,
            mesh_shape: new_shape,
            mesh_dim_names: new_names,
            global_ranks: self.global_ranks.clone(),
            axis_groups,
            root_backend: Arc::clone(&self.root_backend),
            comm_streams: Arc::clone(&self.comm_streams),
        }))
    }
}

/// Top-level convenience constructor matching PyTorch's `init_device_mesh(...)`.
pub fn init_device_mesh(
    ctxs: &[Arc<ComputeContext>],
    mesh_shape: &[usize],
    mesh_dim_names: &[&str],
    root_backend: Arc<dyn CollectiveBackend>,
) -> ComputeResult<Arc<DeviceMesh>> {
    DeviceMesh::init(ctxs, mesh_shape, mesh_dim_names, root_backend)
}

pub(crate) fn compute_strides(shape: &[usize]) -> Vec<usize> {
    let mut strides = vec![1usize; shape.len()];
    for i in (0..shape.len()).rev() {
        if i + 1 < shape.len() {
            strides[i] = strides[i + 1] * shape[i + 1];
        }
    }
    strides
}
