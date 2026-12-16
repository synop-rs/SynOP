//! Per-Parameter Distributed Tensor ([`DTensor`], [`Placement`], [`distribute_tensor`], `redistribute`)
//! matching PyTorch 2.x `torch.distributed.tensor` semantics with automatic uneven-dim padding/unpadding.
//!
//! Supports arbitrary N-D [`DeviceMesh`] placements:
//! - [`Placement::Shard`]: Shards tensor along tensor dimension `dim` across a mesh axis (pads uneven sizes
//!   transparently so NCCL `AllGather`/`ReduceScatter`/`AllToAll` always receive uniform chunk counts).
//! - [`Placement::Replicate`]: Full replica along a mesh axis.
//! - [`Placement::Partial`]: Pending cross-rank reduction (`Sum`/`Avg`/`Max`/`Min`/`Prod`), lowered lazily
//!   via `AllReduce` (`Partial -> Replicate`) or `ReduceScatter` (`Partial -> Shard(d)`).

use std::sync::Arc;

use synop_compute::{ComputeContext, ComputeError, ComputeResult, DenseTensor};
use synop_dtype::ScalarDType;

use crate::backend::{upload_raw_bytes, ReduceOp};
use crate::mesh::DeviceMesh;

/// Placement of a [`DTensor`] along one [`DeviceMesh`] dimension.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Placement {
    /// Tensor is sharded evenly (with zero-padding if uneven) along tensor axis `dim`.
    Shard(usize),
    /// Tensor is replicated identically across all ranks along this mesh axis.
    Replicate,
    /// Tensor holds a partial contribution along this mesh axis pending `ReduceOp`.
    Partial(ReduceOp),
}

/// Logical distributed tensor specification over a [`DeviceMesh`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DTensorSpec {
    pub global_shape: Vec<i64>,
    pub dtype: ScalarDType,
    pub placements: Vec<Placement>,
}

impl DTensorSpec {
    /// Computes the uniform padded local tensor shape owned by every rank on `mesh`.
    pub fn local_padded_shape(&self, mesh: &DeviceMesh) -> ComputeResult<Vec<i64>> {
        if self.placements.len() != mesh.ndim() {
            return Err(ComputeError::InvalidArgument(
                "DTensorSpec placements length must equal DeviceMesh ndim",
            ));
        }
        let mut shape = self.global_shape.clone();
        for (axis, &p) in self.placements.iter().enumerate() {
            if let Placement::Shard(tdim) = p {
                if tdim >= shape.len() {
                    return Err(ComputeError::InvalidArgument(
                        "Placement::Shard tensor dimension out of bounds",
                    ));
                }
                let g = mesh.dim_size_at(axis) as i64;
                shape[tdim] = (shape[tdim] + g - 1) / g;
            }
        }
        Ok(shape)
    }
}

/// N-D Distributed Tensor backed by per-rank local [`DenseTensor`] shards over a [`DeviceMesh`].
pub struct DTensor {
    mesh: Arc<DeviceMesh>,
    spec: DTensorSpec,
    /// Local shards ordered identically to `mesh.global_ranks()`.
    local_shards: Vec<DenseTensor>,
}

impl DTensor {
    /// Constructs a [`DTensor`] directly from pre-sharded per-rank local tensors.
    pub fn from_local(
        mesh: Arc<DeviceMesh>,
        spec: DTensorSpec,
        local_shards: Vec<DenseTensor>,
    ) -> ComputeResult<Self> {
        if local_shards.len() != mesh.world_size() {
            return Err(ComputeError::InvalidArgument(
                "DTensor::from_local shard count must equal mesh.world_size()",
            ));
        }
        let expected = spec.local_padded_shape(&mesh)?;
        for t in &local_shards {
            let dims = tensor_shape(t);
            if dims != expected || t.dtype() != spec.dtype {
                return Err(ComputeError::InvalidArgument(
                    "DTensor::from_local shard shape or dtype mismatch",
                ));
            }
        }
        Ok(Self {
            mesh,
            spec,
            local_shards,
        })
    }

    pub fn mesh(&self) -> &Arc<DeviceMesh> {
        &self.mesh
    }

    pub fn spec(&self) -> &DTensorSpec {
        &self.spec
    }

    pub fn global_shape(&self) -> &[i64] {
        &self.spec.global_shape
    }

    pub fn placements(&self) -> &[Placement] {
        &self.spec.placements
    }

    pub fn dtype(&self) -> ScalarDType {
        self.spec.dtype
    }

    pub fn local_shards(&self) -> &[DenseTensor] {
        &self.local_shards
    }

    pub fn local_shards_mut(&mut self) -> &mut [DenseTensor] {
        &mut self.local_shards
    }

    /// Permanent local VRAM/RAM bytes held by a single rank (proves `1 / prod(shard_dims)` savings).
    pub fn local_bytes_per_rank(&self) -> usize {
        self.local_shards[0].byte_len()
    }

    /// Redistributes this [`DTensor`] to `target_placements` using minimum-communication collectives
    /// along each mesh dimension (`AllGather`, `AllReduce`, `ReduceScatter`, `AllToAll`, or zero-comm slice).
    pub fn redistribute(
        &self,
        ctxs: &[Arc<ComputeContext>],
        target_placements: &[Placement],
    ) -> ComputeResult<Self> {
        if target_placements.len() != self.mesh.ndim() {
            return Err(ComputeError::InvalidArgument(
                "redistribute target_placements length must equal mesh.ndim()",
            ));
        }
        let mut cur_placements = self.spec.placements.clone();
        let mut cur_shards = clone_shards(ctxs, self.mesh.global_ranks(), &self.local_shards)?;

        // Track current logical unpadded shape per rank (shrinks along sharded dims, restored when unsharded).
        let mut cur_logical_dim_limits = logical_limits_for(&self.spec.global_shape, &self.mesh, &cur_placements);

        for axis in 0..self.mesh.ndim() {
            let src = cur_placements[axis];
            let dst = target_placements[axis];
            if src == dst {
                continue;
            }
            let groups = self.mesh.axis_groups(axis);
            let group_size = self.mesh.dim_size_at(axis);

            match (src, dst) {
                (Placement::Replicate, Placement::Shard(tdim)) => {
                    let cur_shape = tensor_shape(&cur_shards[0]);
                    let full_d = cur_shape[tdim] as usize;
                    let chunk_d = (full_d + group_size - 1) / group_size;
                    let mut next_shape = cur_shape.clone();
                    next_shape[tdim] = chunk_d as i64;

                    let mut next_shards: Vec<Option<DenseTensor>> =
                        (0..self.mesh.world_size()).map(|_| None).collect();
                    for g in groups {
                        for (pos, &grank) in g.global_ranks.iter().enumerate() {
                            let m_idx = mesh_slot(&self.mesh, grank);
                            let raw = cur_shards[m_idx].to_raw_bytes(&ctxs[grank])?;
                            let sliced = slice_dim_padded(
                                &raw,
                                &cur_shape,
                                tdim,
                                pos * chunk_d,
                                chunk_d,
                                self.spec.dtype.byte_size(),
                            );
                            let mut out = DenseTensor::allocate(&ctxs[grank], &next_shape, self.spec.dtype)?;
                            upload_raw_bytes(&ctxs[grank], &mut out, &sliced)?;
                            next_shards[m_idx] = Some(out);
                        }
                    }
                    cur_shards = next_shards
                        .into_iter()
                        .map(|o| {
                            o.ok_or(ComputeError::InvalidArgument(
                                "DTensor Replicate->Shard missing shard slot",
                            ))
                        })
                        .collect::<ComputeResult<Vec<_>>>()?;
                    cur_placements[axis] = dst;
                    cur_logical_dim_limits =
                        logical_limits_for(&self.spec.global_shape, &self.mesh, &cur_placements);
                }

                (Placement::Shard(tdim), Placement::Replicate) => {
                    let cur_shape = tensor_shape(&cur_shards[0]);
                    let chunk_d = cur_shape[tdim] as usize;
                    let gathered_padded_d = chunk_d * group_size;
                    let mut next_placements = cur_placements.clone();
                    next_placements[axis] = Placement::Replicate;
                    let target_limits =
                        logical_limits_for(&self.spec.global_shape, &self.mesh, &next_placements);
                    let target_d = target_limits[tdim];
                    let mut out_shape = cur_shape.clone();
                    out_shape[tdim] = target_d as i64;

                    let shard_numel = cur_shards[0].numel();
                    let bsz = self.spec.dtype.byte_size();
                    let mut next_shards: Vec<Option<DenseTensor>> =
                        (0..self.mesh.world_size()).map(|_| None).collect();

                    for g in groups {
                        let sub_ctxs = select_ctxs(ctxs, &g.global_ranks);
                        let sub_in: Vec<DenseTensor> = g
                            .global_ranks
                            .iter()
                            .map(|&gr| {
                                let m_idx = mesh_slot(&self.mesh, gr);
                                cur_shards[m_idx].reshape(&[shard_numel as i64])
                            })
                            .collect::<ComputeResult<Vec<_>>>()?;
                        let mut sub_out = Vec::with_capacity(group_size);
                        for c in &sub_ctxs {
                            sub_out.push(DenseTensor::allocate(
                                c,
                                &[(shard_numel * group_size) as i64],
                                self.spec.dtype,
                            )?);
                        }
                        g.backend.all_gather(&sub_ctxs, &sub_in, &mut sub_out)?;

                        for (pos, &grank) in g.global_ranks.iter().enumerate() {
                            let gathered_raw = sub_out[pos].to_raw_bytes(&ctxs[grank])?;
                            let stitched = stitch_gathered_dim(
                                &gathered_raw,
                                &cur_shape,
                                tdim,
                                group_size,
                                target_d.min(gathered_padded_d),
                                bsz,
                            );
                            let mut t = DenseTensor::allocate(&ctxs[grank], &out_shape, self.spec.dtype)?;
                            upload_raw_bytes(&ctxs[grank], &mut t, &stitched)?;
                            next_shards[mesh_slot(&self.mesh, grank)] = Some(t);
                        }
                    }
                    cur_shards = next_shards
                        .into_iter()
                        .map(|o| {
                            o.ok_or(ComputeError::InvalidArgument(
                                "DTensor Shard->Replicate missing shard slot",
                            ))
                        })
                        .collect::<ComputeResult<Vec<_>>>()?;
                    cur_placements = next_placements;
                    cur_logical_dim_limits = target_limits;
                }

                (Placement::Partial(op), Placement::Replicate) => {
                    for g in groups {
                        let sub_ctxs = select_ctxs(ctxs, &g.global_ranks);
                        let mut sub_tensors: Vec<DenseTensor> = g
                            .global_ranks
                            .iter()
                            .map(|&gr| {
                                let m_idx = mesh_slot(&self.mesh, gr);
                                clone_one(&ctxs[gr], &cur_shards[m_idx])
                            })
                            .collect::<ComputeResult<Vec<_>>>()?;
                        g.backend.all_reduce(&sub_ctxs, &mut sub_tensors, op)?;
                        for (pos, &grank) in g.global_ranks.iter().enumerate() {
                            cur_shards[mesh_slot(&self.mesh, grank)] = sub_tensors[pos].clone_handle()?;
                        }
                    }
                    cur_placements[axis] = Placement::Replicate;
                    let _ = &cur_logical_dim_limits;
                }

                (Placement::Partial(op), Placement::Shard(tdim)) => {
                    let cur_shape = tensor_shape(&cur_shards[0]);
                    let full_d = cur_shape[tdim] as usize;
                    let chunk_d = (full_d + group_size - 1) / group_size;
                    let mut out_shape = cur_shape.clone();
                    out_shape[tdim] = chunk_d as i64;
                    let chunk_numel: usize = out_shape.iter().map(|&x| x as usize).product();
                    let bsz = self.spec.dtype.byte_size();

                    let mut next_shards: Vec<Option<DenseTensor>> =
                        (0..self.mesh.world_size()).map(|_| None).collect();

                    for g in groups {
                        let sub_ctxs = select_ctxs(ctxs, &g.global_ranks);
                        let mut packed_inputs = Vec::with_capacity(group_size);
                        let mut scattered = Vec::with_capacity(group_size);
                        for &grank in &g.global_ranks {
                            let m_idx = mesh_slot(&self.mesh, grank);
                            let raw = cur_shards[m_idx].to_raw_bytes(&ctxs[grank])?;
                            let mut packed = Vec::with_capacity(chunk_numel * group_size * bsz);
                            for dst_pos in 0..group_size {
                                let s = slice_dim_padded(
                                    &raw,
                                    &cur_shape,
                                    tdim,
                                    dst_pos * chunk_d,
                                    chunk_d,
                                    bsz,
                                );
                                packed.extend_from_slice(&s);
                            }
                            let mut pin = DenseTensor::allocate(
                                &ctxs[grank],
                                &[(chunk_numel * group_size) as i64],
                                self.spec.dtype,
                            )?;
                            upload_raw_bytes(&ctxs[grank], &mut pin, &packed)?;
                            packed_inputs.push(pin);
                            scattered.push(DenseTensor::allocate(
                                &ctxs[grank],
                                &[chunk_numel as i64],
                                self.spec.dtype,
                            )?);
                        }
                        g.backend
                            .reduce_scatter(&sub_ctxs, &packed_inputs, &mut scattered, op)?;
                        for (pos, &grank) in g.global_ranks.iter().enumerate() {
                            let shaped = scattered[pos].reshape(&out_shape)?;
                            next_shards[mesh_slot(&self.mesh, grank)] = Some(shaped);
                        }
                    }
                    cur_shards = next_shards
                        .into_iter()
                        .map(|o| {
                            o.ok_or(ComputeError::InvalidArgument(
                                "DTensor Partial->Shard missing shard slot",
                            ))
                        })
                        .collect::<ComputeResult<Vec<_>>>()?;
                    cur_placements[axis] = Placement::Shard(tdim);
                    cur_logical_dim_limits =
                        logical_limits_for(&self.spec.global_shape, &self.mesh, &cur_placements);
                }

                (Placement::Shard(d1), Placement::Shard(d2)) => {
                    // Direct AllToAll reshard: split along `d2`, exchange via `all_to_all`, stitch along `d1`.
                    let cur_shape = tensor_shape(&cur_shards[0]);
                    let chunk_d1 = cur_shape[d1] as usize;
                    let full_d2 = cur_shape[d2] as usize;
                    let chunk_d2 = (full_d2 + group_size - 1) / group_size;

                    let mut mid_shape = cur_shape.clone();
                    mid_shape[d2] = chunk_d2 as i64;
                    let mid_numel: usize = mid_shape.iter().map(|&x| x as usize).product();

                    let mut next_placements = cur_placements.clone();
                    next_placements[axis] = Placement::Shard(d2);
                    let target_limits =
                        logical_limits_for(&self.spec.global_shape, &self.mesh, &next_placements);
                    let target_d1 = target_limits[d1].min(chunk_d1 * group_size);

                    let mut out_shape = mid_shape.clone();
                    out_shape[d1] = target_d1 as i64;
                    let bsz = self.spec.dtype.byte_size();

                    let mut next_shards: Vec<Option<DenseTensor>> =
                        (0..self.mesh.world_size()).map(|_| None).collect();

                    for g in groups {
                        let sub_ctxs = select_ctxs(ctxs, &g.global_ranks);
                        let mut send_bufs = Vec::with_capacity(group_size);
                        let mut recv_bufs = Vec::with_capacity(group_size);
                        for &grank in &g.global_ranks {
                            let m_idx = mesh_slot(&self.mesh, grank);
                            let raw = cur_shards[m_idx].to_raw_bytes(&ctxs[grank])?;
                            let mut packed = Vec::with_capacity(mid_numel * group_size * bsz);
                            for dst_pos in 0..group_size {
                                let chunk = slice_dim_padded(
                                    &raw,
                                    &cur_shape,
                                    d2,
                                    dst_pos * chunk_d2,
                                    chunk_d2,
                                    bsz,
                                );
                                packed.extend_from_slice(&chunk);
                            }
                            let mut sb = DenseTensor::allocate(
                                &ctxs[grank],
                                &[(mid_numel * group_size) as i64],
                                self.spec.dtype,
                            )?;
                            upload_raw_bytes(&ctxs[grank], &mut sb, &packed)?;
                            send_bufs.push(sb);
                            recv_bufs.push(DenseTensor::allocate(
                                &ctxs[grank],
                                &[(mid_numel * group_size) as i64],
                                self.spec.dtype,
                            )?);
                        }
                        g.backend.all_to_all(&sub_ctxs, &send_bufs, &mut recv_bufs)?;

                        for (pos, &grank) in g.global_ranks.iter().enumerate() {
                            let rraw = recv_bufs[pos].to_raw_bytes(&ctxs[grank])?;
                            let stitched = stitch_gathered_dim(
                                &rraw,
                                &mid_shape,
                                d1,
                                group_size,
                                target_d1,
                                bsz,
                            );
                            let mut out = DenseTensor::allocate(&ctxs[grank], &out_shape, self.spec.dtype)?;
                            upload_raw_bytes(&ctxs[grank], &mut out, &stitched)?;
                            next_shards[mesh_slot(&self.mesh, grank)] = Some(out);
                        }
                    }
                    cur_shards = next_shards
                        .into_iter()
                        .map(|o| {
                            o.ok_or(ComputeError::InvalidArgument(
                                "DTensor Shard->Shard missing shard slot",
                            ))
                        })
                        .collect::<ComputeResult<Vec<_>>>()?;
                    cur_placements = next_placements;
                    cur_logical_dim_limits = target_limits;
                }

                (Placement::Replicate, Placement::Partial(ReduceOp::Sum)) => {
                    // Zero-comm conversion: rank 0 keeps data, ranks 1..w become zeros.
                    let cur_shape = tensor_shape(&cur_shards[0]);
                    let zero_bytes = vec![0u8; cur_shards[0].byte_len()];
                    for g in groups {
                        for (pos, &grank) in g.global_ranks.iter().enumerate() {
                            if pos > 0 {
                                let m_idx = mesh_slot(&self.mesh, grank);
                                let mut z = DenseTensor::allocate(&ctxs[grank], &cur_shape, self.spec.dtype)?;
                                upload_raw_bytes(&ctxs[grank], &mut z, &zero_bytes)?;
                                cur_shards[m_idx] = z;
                            }
                        }
                    }
                    cur_placements[axis] = Placement::Partial(ReduceOp::Sum);
                }

                _ => {
                    return Err(ComputeError::InvalidArgument(
                        "unsupported DTensor Placement redistribution transition",
                    ));
                }
            }
        }

        Ok(Self {
            mesh: Arc::clone(&self.mesh),
            spec: DTensorSpec {
                global_shape: self.spec.global_shape.clone(),
                dtype: self.spec.dtype,
                placements: target_placements.to_vec(),
            },
            local_shards: cur_shards,
        })
    }

    /// Reconstructs the exact unpadded global [`DenseTensor`] by redistributing to all-`Replicate`.
    pub fn full_tensor(&self, ctxs: &[Arc<ComputeContext>]) -> ComputeResult<DenseTensor> {
        let rep = vec![Placement::Replicate; self.mesh.ndim()];
        let full_dt = self.redistribute(ctxs, &rep)?;
        let grank0 = self.mesh.global_ranks()[0];
        let raw = full_dt.local_shards[0].to_raw_bytes(&ctxs[grank0])?;
        let cur_shape = tensor_shape(&full_dt.local_shards[0]);
        if cur_shape == self.spec.global_shape {
            return clone_one(&ctxs[grank0], &full_dt.local_shards[0]);
        }
        let unpadded = crop_nd(&raw, &cur_shape, &self.spec.global_shape, self.spec.dtype.byte_size());
        let mut out = DenseTensor::allocate(&ctxs[grank0], &self.spec.global_shape, self.spec.dtype)?;
        upload_raw_bytes(&ctxs[grank0], &mut out, &unpadded)?;
        Ok(out)
    }
}

/// Distributes a global [`DenseTensor`] onto `mesh` according to N-D `placements`
/// (matching PyTorch's `distribute_tensor(tensor, device_mesh, placements)`).
pub fn distribute_tensor(
    mesh: Arc<DeviceMesh>,
    ctxs: &[Arc<ComputeContext>],
    global_tensor: &DenseTensor,
    placements: &[Placement],
) -> ComputeResult<DTensor> {
    if placements.len() != mesh.ndim() {
        return Err(ComputeError::InvalidArgument(
            "distribute_tensor placements length must equal mesh.ndim()",
        ));
    }
    let global_shape = tensor_shape(global_tensor);
    let dtype = global_tensor.dtype();
    let bsz = dtype.byte_size();
    let global_raw = global_tensor.to_raw_bytes(&ctxs[mesh.global_ranks()[0]])?;

    let spec = DTensorSpec {
        global_shape: global_shape.clone(),
        dtype,
        placements: placements.to_vec(),
    };
    let local_shape = spec.local_padded_shape(&mesh)?;
    let mut local_shards = Vec::with_capacity(mesh.world_size());

    for &grank in mesh.global_ranks() {
        let coords = mesh.coord_of(grank)?;
        let mut cur_bytes = global_raw.clone();
        let mut cur_shape = global_shape.clone();
        let mut zero_out = false;

        for (axis, &p) in placements.iter().enumerate() {
            match p {
                Placement::Replicate => {}
                Placement::Shard(tdim) => {
                    let g = mesh.dim_size_at(axis);
                    let dim_len = cur_shape[tdim] as usize;
                    let chunk = (dim_len + g - 1) / g;
                    cur_bytes = slice_dim_padded(&cur_bytes, &cur_shape, tdim, coords[axis] * chunk, chunk, bsz);
                    cur_shape[tdim] = chunk as i64;
                }
                Placement::Partial(ReduceOp::Sum) => {
                    if coords[axis] != 0 {
                        zero_out = true;
                    }
                }
                Placement::Partial(_) => {
                    return Err(ComputeError::InvalidArgument(
                        "distribute_tensor only supports Partial(Sum) initialization",
                    ));
                }
            }
        }
        if zero_out {
            cur_bytes.fill(0);
        }
        debug_assert_eq!(cur_shape, local_shape);
        let mut t = DenseTensor::allocate(&ctxs[grank], &local_shape, dtype)?;
        upload_raw_bytes(&ctxs[grank], &mut t, &cur_bytes)?;
        local_shards.push(t);
    }

    Ok(DTensor {
        mesh,
        spec,
        local_shards,
    })
}

// ============================================================================
// Internal N-D Slicing / Stitching Helpers (Exact Byte-Level, All DTypes)
// ============================================================================

pub(crate) fn tensor_shape(t: &DenseTensor) -> Vec<i64> {
    t.dims()[..t.rank()].iter().map(|&d| d as i64).collect()
}

fn mesh_slot(mesh: &DeviceMesh, global_rank: usize) -> usize {
    mesh.global_ranks()
        .iter()
        .position(|&r| r == global_rank)
        .expect("global_rank in mesh")
}

fn select_ctxs(ctxs: &[Arc<ComputeContext>], ranks: &[usize]) -> Vec<Arc<ComputeContext>> {
    ranks.iter().map(|&r| Arc::clone(&ctxs[r])).collect()
}

fn clone_one(ctx: &ComputeContext, src: &DenseTensor) -> ComputeResult<DenseTensor> {
    let raw = src.to_raw_bytes(ctx)?;
    let mut dst = DenseTensor::allocate(ctx, &tensor_shape(src), src.dtype())?;
    upload_raw_bytes(ctx, &mut dst, &raw)?;
    Ok(dst)
}

fn clone_shards(
    ctxs: &[Arc<ComputeContext>],
    ranks: &[usize],
    shards: &[DenseTensor],
) -> ComputeResult<Vec<DenseTensor>> {
    let mut out = Vec::with_capacity(shards.len());
    for (&r, s) in ranks.iter().zip(shards.iter()) {
        out.push(clone_one(&ctxs[r], s)?);
    }
    Ok(out)
}

trait CloneHandleExt {
    fn clone_handle(&self) -> ComputeResult<DenseTensor>;
}

impl CloneHandleExt for DenseTensor {
    fn clone_handle(&self) -> ComputeResult<DenseTensor> {
        self.reshape(&tensor_shape(self))
    }
}

fn logical_limits_for(
    global_shape: &[i64],
    mesh: &DeviceMesh,
    placements: &[Placement],
) -> Vec<usize> {
    let mut limits: Vec<usize> = global_shape.iter().map(|&d| d as usize).collect();
    for (axis, &p) in placements.iter().enumerate() {
        if let Placement::Shard(tdim) = p {
            let g = mesh.dim_size_at(axis);
            limits[tdim] = (limits[tdim] + g - 1) / g;
        }
    }
    limits
}

/// Slices `raw` along `dim` for `[start .. start + len)`, zero-padding any out-of-range tail.
pub(crate) fn slice_dim_padded(
    raw: &[u8],
    shape: &[i64],
    dim: usize,
    start: usize,
    len: usize,
    bsz: usize,
) -> Vec<u8> {
    let outer: usize = shape[..dim].iter().map(|&d| d as usize).product::<usize>().max(1);
    let dim_size = shape[dim] as usize;
    let inner: usize = shape[dim + 1..].iter().map(|&d| d as usize).product::<usize>().max(1);
    let row_bytes = inner * bsz;
    let mut out = vec![0u8; outer * len * row_bytes];
    for o in 0..outer {
        for k in 0..len {
            let src_idx = start + k;
            if src_idx < dim_size {
                let src_off = (o * dim_size + src_idx) * row_bytes;
                let dst_off = (o * len + k) * row_bytes;
                out[dst_off..dst_off + row_bytes].copy_from_slice(&raw[src_off..src_off + row_bytes]);
            }
        }
    }
    out
}

/// Stitches `group_size` contiguous gathered rank chunks (each of shape `chunk_shape`) along `dim`
/// and crops to `target_dim_len`.
pub(crate) fn stitch_gathered_dim(
    gathered_raw: &[u8],
    chunk_shape: &[i64],
    dim: usize,
    group_size: usize,
    target_dim_len: usize,
    bsz: usize,
) -> Vec<u8> {
    let outer: usize = chunk_shape[..dim]
        .iter()
        .map(|&d| d as usize)
        .product::<usize>()
        .max(1);
    let chunk_d = chunk_shape[dim] as usize;
    let inner: usize = chunk_shape[dim + 1..]
        .iter()
        .map(|&d| d as usize)
        .product::<usize>()
        .max(1);
    let row_bytes = inner * bsz;
    let rank_bytes = outer * chunk_d * row_bytes;

    let mut out = vec![0u8; outer * target_dim_len * row_bytes];
    for o in 0..outer {
        for r in 0..group_size {
            let rank_base = r * rank_bytes + o * chunk_d * row_bytes;
            for k in 0..chunk_d {
                let dst_d = r * chunk_d + k;
                if dst_d < target_dim_len {
                    let src_off = rank_base + k * row_bytes;
                    let dst_off = (o * target_dim_len + dst_d) * row_bytes;
                    out[dst_off..dst_off + row_bytes]
                        .copy_from_slice(&gathered_raw[src_off..src_off + row_bytes]);
                }
            }
        }
    }
    out
}

fn crop_nd(raw: &[u8], src_shape: &[i64], dst_shape: &[i64], bsz: usize) -> Vec<u8> {
    let mut cur = raw.to_vec();
    let mut cur_s = src_shape.to_vec();
    for d in 0..dst_shape.len() {
        if cur_s[d] != dst_shape[d] {
            cur = slice_dim_padded(&cur, &cur_s, d, 0, dst_shape[d] as usize, bsz);
            cur_s[d] = dst_shape[d];
        }
    }
    cur
}
