//! Non-LLM Domain-Specialized Distributed Parallelism (0-D2H Device-Resident Paths)
//!
//! Extends `synop-dist` beyond language-model 5D parallelism with dedicated primitives for
//! multimodal generation, vision/3D video, scientific PDEs, protein folding, and RLVR:
//! 1. [`CfgParallelExecutor`]: Classifier-Free Guidance (CFG) 2-rank parallel execution
//!    (`cond` on rank 0, `uncond` on rank 1 -> `AllGather` -> `uncond + w * (cond - uncond)`).
//! 2. [`DistriFusionPatchCache`]: Asynchronous displaced patch parallelism for DiT/MMDiT/Video
//!    diffusion — overlaps step `t` KV `AllGather` on `CommStreamPool` with step `t` attention
//!    using step `t-1` stale peer KV.
//! 3. [`SpatialHaloExchange`]: 2D/3D Vision, Video VAE tiling, & PDE domain decomposition —
//!    exchanges only `halo_width` boundary slices with left/right neighbors via P2P ring (0 D2H).
//! 4. [`DynamicAxialParallelPair`]: AlphaFold / Pairformer 2D `[B, L, L, C]` Pair Representation
//!    Dynamic Axial Parallelism (`row_sharded <-> col_sharded` via `AllToAll`, 0 D2H).
//! 5. [`ModalityMeshPlanner`] & [`RolloutLearnerResharder`]: Asymmetric VLM/Audio-Visual modality
//!    submesh planning and zero-host-bounce RLVR Rollout <-> Learner `DTensor` weight resharding.

use std::sync::Arc;

use synop_compute::{
    add, binary_broadcast, cat_dim, permute_nd, sdpa, slice_dim, sub, BinaryBroadcastOp,
    ComputeContext, ComputeError, ComputeResult, DenseTensor,
};
use synop_dtype::ScalarDType;

use crate::backend::CommWorkHandle;
use crate::dtensor::{DTensor, Placement};
use crate::mesh::DeviceMesh;

fn mesh_slot(mesh: &DeviceMesh, global_rank: usize) -> usize {
    mesh.global_ranks()
        .iter()
        .position(|&r| r == global_rank)
        .expect("global_rank in mesh")
}

fn select_ctxs(ctxs: &[Arc<ComputeContext>], ranks: &[usize]) -> Vec<Arc<ComputeContext>> {
    ranks.iter().map(|&r| Arc::clone(&ctxs[r])).collect()
}

// ============================================================================
// 1. CFG Parallelism (Diffusion / MMDiT / Video / Audio Generation, 0 D2H)
// ============================================================================

/// Classifier-Free Guidance (CFG) Parallelism over a size-2 `cfg` mesh axis:
/// Rank 0 computes the conditional branch (`eps_cond`) and Rank 1 computes the unconditional
/// branch (`eps_uncond`) concurrently; `combine` exchanges both branches via `AllGather` and
/// computes `eps_uncond + guidance_scale * (eps_cond - eps_uncond)` on device (zero D2H).
pub struct CfgParallelExecutor {
    mesh: Arc<DeviceMesh>,
    cfg_axis: usize,
}

impl CfgParallelExecutor {
    pub fn new(mesh: Arc<DeviceMesh>, cfg_dim_name: &str) -> ComputeResult<Self> {
        let cfg_axis = mesh.dim_index(cfg_dim_name)?;
        if mesh.dim_size_at(cfg_axis) != 2 {
            return Err(ComputeError::InvalidArgument(
                "CfgParallelExecutor requires cfg mesh axis of size 2",
            ));
        }
        Ok(Self { mesh, cfg_axis })
    }

    /// Combines per-rank `[B, ...]` branch predictions (`local_rank 0 = cond`, `local_rank 1 = uncond`)
    /// into identical guided predictions on every rank strictly on device (zero D2H).
    pub fn combine(
        &self,
        ctxs: &[Arc<ComputeContext>],
        branch_preds_per_rank: &[DenseTensor],
        guidance_scale: f32,
    ) -> ComputeResult<Vec<DenseTensor>> {
        let w_world = self.mesh.world_size();
        let dtype = branch_preds_per_rank[0].dtype();
        let shape: Vec<i64> = branch_preds_per_rank[0].dims()[..branch_preds_per_rank[0].rank()]
            .iter()
            .map(|&d| d as i64)
            .collect();
        let elem_count = branch_preds_per_rank[0].numel() as i64;
        let mut out_by_slot: Vec<Option<DenseTensor>> = (0..w_world).map(|_| None).collect();

        for g in self.mesh.axis_groups(self.cfg_axis) {
            let sub_ctxs = select_ctxs(ctxs, &g.global_ranks);
            let mut flats = Vec::with_capacity(2);
            let mut gathered = Vec::with_capacity(2);
            for (pos, &gr) in g.global_ranks.iter().enumerate() {
                let slot = mesh_slot(&self.mesh, gr);
                flats.push(branch_preds_per_rank[slot].reshape(&[elem_count])?);
                gathered.push(DenseTensor::allocate(
                    &sub_ctxs[pos],
                    &[elem_count * 2],
                    dtype,
                )?);
            }
            g.backend.all_gather(&sub_ctxs, &flats, &mut gathered)?;

            for (pos, &gr) in g.global_ranks.iter().enumerate() {
                let slot = mesh_slot(&self.mesh, gr);
                let cond = slice_dim(&sub_ctxs[pos], &gathered[pos], 0, 0, elem_count as usize)?
                    .reshape(&shape)?;
                let uncond = slice_dim(
                    &sub_ctxs[pos],
                    &gathered[pos],
                    0,
                    elem_count as usize,
                    (elem_count * 2) as usize,
                )?
                .reshape(&shape)?;
                let diff = sub(&sub_ctxs[pos], &cond, &uncond)?;
                let scale_f32 =
                    DenseTensor::from_f32_slice(&sub_ctxs[pos], &[1], &[guidance_scale])?;
                let scale_t = if dtype == ScalarDType::F32 {
                    scale_f32
                } else {
                    scale_f32.cast(&sub_ctxs[pos], dtype)?
                };
                let scaled =
                    binary_broadcast(&sub_ctxs[pos], &diff, &scale_t, BinaryBroadcastOp::Mul)?;
                let guided = add(&sub_ctxs[pos], &uncond, &scaled)?;
                out_by_slot[slot] = Some(guided);
            }
        }
        Ok(out_by_slot.into_iter().map(|o| o.unwrap()).collect())
    }
}

// ============================================================================
// 2. DistriFusion Asynchronous Displaced Patch Cache Parallelism (DiT / Video)
// ============================================================================

/// DistriFusion / PipeFusion-style Displaced Patch Parallel Attention (`patch` axis):
/// - Step 0 (warmup): synchronous `AllGather` of K/V across patch ranks for exact attention.
/// - Step `t >= 1`: replaces only each rank's own local patch slice inside the cached full K/V
///   (reusing step `t-1` peer patches) while overlapping an async `all_gather_async` on
///   `CommStreamPool` so fresh peer KV is ready for step `t + 1` with zero host stall!
pub struct DistriFusionPatchCache {
    mesh: Arc<DeviceMesh>,
    patch_axis: usize,
    cached_k_full: Option<Vec<DenseTensor>>,
    cached_v_full: Option<Vec<DenseTensor>>,
    pending_k: Option<Vec<CommWorkHandle>>,
    pending_v: Option<Vec<CommWorkHandle>>,
    step_count: usize,
}

impl DistriFusionPatchCache {
    pub fn new(mesh: Arc<DeviceMesh>, patch_dim_name: &str) -> ComputeResult<Self> {
        let patch_axis = mesh.dim_index(patch_dim_name)?;
        Ok(Self {
            mesh,
            patch_axis,
            cached_k_full: None,
            cached_v_full: None,
            pending_k: None,
            pending_v: None,
            step_count: 0,
        })
    }

    pub fn step_count(&self) -> usize {
        self.step_count
    }

    pub fn reset(&mut self) {
        self.cached_k_full = None;
        self.cached_v_full = None;
        self.pending_k = None;
        self.pending_v = None;
        self.step_count = 0;
    }

    /// Runs one denoising step of patch-sharded non-causal attention `[B, P_loc, H, D]` (0 D2H).
    pub fn forward_step(
        &mut self,
        ctxs: &[Arc<ComputeContext>],
        q_local: &[DenseTensor],
        k_local: &[DenseTensor],
        v_local: &[DenseTensor],
    ) -> ComputeResult<Vec<DenseTensor>> {
        let w_world = self.mesh.world_size();
        let p_size = self.mesh.dim_size_at(self.patch_axis);
        let dims = &q_local[0].dims()[..q_local[0].rank()];
        let (b, p_loc, h, d) = (
            dims[0] as usize,
            dims[1] as usize,
            dims[2] as usize,
            dims[3] as usize,
        );
        let p_full = p_loc * p_size;
        let dtype = q_local[0].dtype();
        let flat_loc = (b * p_loc * h * d) as i64;
        let flat_full = (b * p_full * h * d) as i64;

        // If previous step launched async AllGather, wait on GPU compute streams now (0 host stall).
        if let (Some(hk), Some(hv)) = (self.pending_k.take(), self.pending_v.take()) {
            for (g, (k_h, v_h)) in self
                .mesh
                .axis_groups(self.patch_axis)
                .iter()
                .zip(hk.iter().zip(hv.iter()))
            {
                let sub_ctxs = select_ctxs(ctxs, &g.global_ranks);
                k_h.wait_on_compute_streams(&sub_ctxs)?;
                v_h.wait_on_compute_streams(&sub_ctxs)?;
            }
        }

        // Step 0 warmup: exact synchronous AllGather so initial cache is exact.
        if self.cached_k_full.is_none() {
            let mut full_k: Vec<Option<DenseTensor>> = (0..w_world).map(|_| None).collect();
            let mut full_v: Vec<Option<DenseTensor>> = (0..w_world).map(|_| None).collect();
            for g in self.mesh.axis_groups(self.patch_axis) {
                let sub_ctxs = select_ctxs(ctxs, &g.global_ranks);
                let mut ks = Vec::with_capacity(p_size);
                let mut vs = Vec::with_capacity(p_size);
                let mut gk = Vec::with_capacity(p_size);
                let mut gv = Vec::with_capacity(p_size);
                for (pos, &gr) in g.global_ranks.iter().enumerate() {
                    let slot = mesh_slot(&self.mesh, gr);
                    ks.push(k_local[slot].reshape(&[flat_loc])?);
                    vs.push(v_local[slot].reshape(&[flat_loc])?);
                    gk.push(DenseTensor::allocate(&sub_ctxs[pos], &[flat_full], dtype)?);
                    gv.push(DenseTensor::allocate(&sub_ctxs[pos], &[flat_full], dtype)?);
                }
                g.backend.all_gather(&sub_ctxs, &ks, &mut gk)?;
                g.backend.all_gather(&sub_ctxs, &vs, &mut gv)?;
                for (pos, &gr) in g.global_ranks.iter().enumerate() {
                    let slot = mesh_slot(&self.mesh, gr);
                    full_k[slot] = Some(gk[pos].clone());
                    full_v[slot] = Some(gv[pos].clone());
                }
            }
            self.cached_k_full = Some(full_k.into_iter().map(|o| o.unwrap()).collect());
            self.cached_v_full = Some(full_v.into_iter().map(|o| o.unwrap()).collect());
        }

        // Compute attention using cached full KV (fresh local slice + previous-step peer slices).
        let cached_k = self.cached_k_full.as_ref().unwrap();
        let cached_v = self.cached_v_full.as_ref().unwrap();
        let mut out_by_slot: Vec<Option<DenseTensor>> = (0..w_world).map(|_| None).collect();

        for g in self.mesh.axis_groups(self.patch_axis) {
            let sub_ctxs = select_ctxs(ctxs, &g.global_ranks);
            for (pos, &gr) in g.global_ranks.iter().enumerate() {
                let slot = mesh_slot(&self.mesh, gr);
                // Reassemble full K/V with fresh local slice at `pos` + cached peer slices.
                let k_stale_5d = cached_k[slot].reshape(&[
                    p_size as i64,
                    b as i64,
                    p_loc as i64,
                    h as i64,
                    d as i64,
                ])?;
                let v_stale_5d = cached_v[slot].reshape(&[
                    p_size as i64,
                    b as i64,
                    p_loc as i64,
                    h as i64,
                    d as i64,
                ])?;
                let mut k_parts = Vec::with_capacity(p_size);
                let mut v_parts = Vec::with_capacity(p_size);
                for r in 0..p_size {
                    if r == pos {
                        k_parts.push(k_local[slot].clone());
                        v_parts.push(v_local[slot].clone());
                    } else {
                        let ks = slice_dim(&sub_ctxs[pos], &k_stale_5d, 0, r, r + 1)?.reshape(&[
                            b as i64,
                            p_loc as i64,
                            h as i64,
                            d as i64,
                        ])?;
                        let vs = slice_dim(&sub_ctxs[pos], &v_stale_5d, 0, r, r + 1)?.reshape(&[
                            b as i64,
                            p_loc as i64,
                            h as i64,
                            d as i64,
                        ])?;
                        k_parts.push(ks);
                        v_parts.push(vs);
                    }
                }
                let k_refs: Vec<&DenseTensor> = k_parts.iter().collect();
                let v_refs: Vec<&DenseTensor> = v_parts.iter().collect();
                let k_full_bshd = cat_dim(&sub_ctxs[pos], &k_refs, 1)?;
                let v_full_bshd = cat_dim(&sub_ctxs[pos], &v_refs, 1)?;

                let q_bhsd = permute_nd(&sub_ctxs[pos], &q_local[slot], &[0, 2, 1, 3])?;
                let k_bhsd = permute_nd(&sub_ctxs[pos], &k_full_bshd, &[0, 2, 1, 3])?;
                let v_bhsd = permute_nd(&sub_ctxs[pos], &v_full_bshd, &[0, 2, 1, 3])?;
                let (o_bhsd, _) = sdpa(&sub_ctxs[pos], &q_bhsd, &k_bhsd, &v_bhsd, false)?;
                out_by_slot[slot] = Some(permute_nd(&sub_ctxs[pos], &o_bhsd, &[0, 2, 1, 3])?);
            }
        }

        // Launch non-blocking async AllGather for the NEXT step's cache refresh on `CommStreamPool`.
        let mut next_k_bufs: Vec<Option<DenseTensor>> = (0..w_world).map(|_| None).collect();
        let mut next_v_bufs: Vec<Option<DenseTensor>> = (0..w_world).map(|_| None).collect();
        let mut next_hk = Vec::new();
        let mut next_hv = Vec::new();
        for g in self.mesh.axis_groups(self.patch_axis) {
            let sub_ctxs = select_ctxs(ctxs, &g.global_ranks);
            let comm_streams = self.mesh.comm_streams().select_all_gather(&g.global_ranks);
            let mut ks = Vec::with_capacity(p_size);
            let mut vs = Vec::with_capacity(p_size);
            let mut gk = Vec::with_capacity(p_size);
            let mut gv = Vec::with_capacity(p_size);
            for (pos, &gr) in g.global_ranks.iter().enumerate() {
                let slot = mesh_slot(&self.mesh, gr);
                ks.push(k_local[slot].reshape(&[flat_loc])?);
                vs.push(v_local[slot].reshape(&[flat_loc])?);
                gk.push(DenseTensor::allocate(
                    &sub_ctxs[pos],
                    &[flat_full],
                    ScalarDType::F32,
                )?);
                gv.push(DenseTensor::allocate(
                    &sub_ctxs[pos],
                    &[flat_full],
                    ScalarDType::F32,
                )?);
            }
            next_hk.push(g.backend.all_gather_async(&sub_ctxs, &comm_streams, &ks, &mut gk)?);
            next_hv.push(g.backend.all_gather_async(&sub_ctxs, &comm_streams, &vs, &mut gv)?);
            for (pos, &gr) in g.global_ranks.iter().enumerate() {
                let slot = mesh_slot(&self.mesh, gr);
                next_k_bufs[slot] = Some(gk[pos].clone());
                next_v_bufs[slot] = Some(gv[pos].clone());
            }
        }
        self.cached_k_full = Some(next_k_bufs.into_iter().map(|o| o.unwrap()).collect());
        self.cached_v_full = Some(next_v_bufs.into_iter().map(|o| o.unwrap()).collect());
        self.pending_k = Some(next_hk);
        self.pending_v = Some(next_hv);
        self.step_count += 1;

        Ok(out_by_slot.into_iter().map(|o| o.unwrap()).collect())
    }
}

// ============================================================================
// 3. Spatial / Temporal Halo Exchange (2D/3D Vision, Video VAE Tiling, PDEs)
// ============================================================================

/// Domain-Decomposition Halo Exchange over a `spatial` mesh axis (0 D2H):
/// Given per-rank spatial tiles of arbitrary rank `N >= 1` split along `tensor_dim`, exchanges
/// ONLY `halo_width` boundary slices with immediate left (`pos - 1`) and right (`pos + 1`)
/// neighbors via P2P ring shifts, zero-padding global boundary ranks (`pos == 0` / `pos == P-1`).
pub struct SpatialHaloExchange {
    mesh: Arc<DeviceMesh>,
    spatial_axis: usize,
    tensor_dim: usize,
    halo_width: usize,
}

impl SpatialHaloExchange {
    pub fn new(
        mesh: Arc<DeviceMesh>,
        spatial_dim_name: &str,
        tensor_dim: usize,
        halo_width: usize,
    ) -> ComputeResult<Self> {
        let spatial_axis = mesh.dim_index(spatial_dim_name)?;
        if halo_width == 0 {
            return Err(ComputeError::InvalidArgument(
                "SpatialHaloExchange requires halo_width > 0",
            ));
        }
        Ok(Self {
            mesh,
            spatial_axis,
            tensor_dim,
            halo_width,
        })
    }

    /// Exchanges boundary halos and returns `[left_halo, interior, right_halo]` per rank (0 D2H).
    pub fn exchange(
        &self,
        ctxs: &[Arc<ComputeContext>],
        local_tiles: &[DenseTensor],
    ) -> ComputeResult<Vec<DenseTensor>> {
        let w_world = self.mesh.world_size();
        let rank = local_tiles[0].rank();
        if self.tensor_dim >= rank {
            return Err(ComputeError::InvalidArgument(
                "SpatialHaloExchange tensor_dim out of bounds",
            ));
        }
        let tile_len = local_tiles[0].dims()[self.tensor_dim];
        if self.halo_width > tile_len {
            return Err(ComputeError::InvalidArgument(
                "SpatialHaloExchange halo_width exceeds local tile length",
            ));
        }
        let mut halo_shape: Vec<i64> = local_tiles[0].dims()[..rank]
            .iter()
            .map(|&d| d as i64)
            .collect();
        halo_shape[self.tensor_dim] = self.halo_width as i64;
        let halo_flat: i64 = halo_shape.iter().product();
        let dtype = local_tiles[0].dtype();

        let mut out_by_slot: Vec<Option<DenseTensor>> = (0..w_world).map(|_| None).collect();

        for g in self.mesh.axis_groups(self.spatial_axis) {
            let sub_ctxs = select_ctxs(ctxs, &g.global_ranks);
            let p_size = g.global_ranks.len();

            // Right boundary of rank `pos` -> becomes left halo of rank `pos + 1` (shift = +1).
            // Left boundary of rank `pos`  -> becomes right halo of rank `pos - 1` (shift = -1).
            let mut send_right = Vec::with_capacity(p_size);
            let mut recv_left = Vec::with_capacity(p_size);
            let mut send_left = Vec::with_capacity(p_size);
            let mut recv_right = Vec::with_capacity(p_size);
            for (pos, &gr) in g.global_ranks.iter().enumerate() {
                let slot = mesh_slot(&self.mesh, gr);
                let r_slice = slice_dim(
                    &sub_ctxs[pos],
                    &local_tiles[slot],
                    self.tensor_dim,
                    tile_len - self.halo_width,
                    tile_len,
                )?
                .reshape(&[halo_flat])?;
                let l_slice = slice_dim(
                    &sub_ctxs[pos],
                    &local_tiles[slot],
                    self.tensor_dim,
                    0,
                    self.halo_width,
                )?
                .reshape(&[halo_flat])?;
                send_right.push(r_slice);
                send_left.push(l_slice);
                recv_left.push(DenseTensor::allocate(&sub_ctxs[pos], &[halo_flat], dtype)?);
                recv_right.push(DenseTensor::allocate(&sub_ctxs[pos], &[halo_flat], dtype)?);
            }

            g.backend.send_recv_ring(&sub_ctxs, &send_right, &mut recv_left, 1)?;
            g.backend
                .send_recv_ring(&sub_ctxs, &send_left, &mut recv_right, p_size - 1)?;

            for (pos, &gr) in g.global_ranks.iter().enumerate() {
                let slot = mesh_slot(&self.mesh, gr);
                let left_h = if pos == 0 {
                    DenseTensor::zeros(&sub_ctxs[pos], &halo_shape, dtype)?
                } else {
                    recv_left[pos].reshape(&halo_shape)?
                };
                let right_h = if pos + 1 == p_size {
                    DenseTensor::zeros(&sub_ctxs[pos], &halo_shape, dtype)?
                } else {
                    recv_right[pos].reshape(&halo_shape)?
                };
                out_by_slot[slot] = Some(cat_dim(
                    &sub_ctxs[pos],
                    &[&left_h, &local_tiles[slot], &right_h],
                    self.tensor_dim,
                )?);
            }
        }

        Ok(out_by_slot.into_iter().map(|o| o.unwrap()).collect())
    }
}

// ============================================================================
// 4. Dynamic Axial Parallelism (DAP) for Protein Folding Pair `[B, L, L, C]`
// ============================================================================

/// AlphaFold / Pairformer Dynamic Axial Parallelism (`dap` axis, 0 D2H):
/// Shards the $O(L^2)$ Pair Representation `[B, L, L, C]` across `P` GPUs and switches
/// seamlessly between:
/// - **Row-sharded** `[B, L/P, L, C]` (for `TriangleAttention(Starting)` & row-wise ops)
/// - **Col-sharded** `[B, L, L/P, C]` (for `TriangleAttention(Ending)` & col-wise ops)
/// via a single device-resident `AllToAll` transpose (zero D2H, $1/P$ activation memory per GPU).
pub struct DynamicAxialParallelPair {
    mesh: Arc<DeviceMesh>,
    dap_axis: usize,
}

impl DynamicAxialParallelPair {
    pub fn new(mesh: Arc<DeviceMesh>, dap_dim_name: &str) -> ComputeResult<Self> {
        let dap_axis = mesh.dim_index(dap_dim_name)?;
        Ok(Self { mesh, dap_axis })
    }

    /// Transposes Row-sharded `[B, L/P, L, C]` -> Col-sharded `[B, L, L/P, C]` via `AllToAll` (0 D2H).
    pub fn row_to_col(
        &self,
        ctxs: &[Arc<ComputeContext>],
        row_sharded: &[DenseTensor],
    ) -> ComputeResult<Vec<DenseTensor>> {
        let w_world = self.mesh.world_size();
        let p = self.mesh.dim_size_at(self.dap_axis);
        let dims = &row_sharded[0].dims()[..row_sharded[0].rank()];
        if dims.len() != 4 {
            return Err(ComputeError::InvalidArgument(
                "DynamicAxialParallelPair expects [B, L/P, L, C]",
            ));
        }
        let (b, l_loc, l_full, c) = (dims[0], dims[1], dims[2], dims[3]);
        if l_full != l_loc * p {
            return Err(ComputeError::InvalidArgument(
                "DynamicAxialParallelPair requires L == (L/P) * P",
            ));
        }
        let flat = (b * l_loc * l_full * c) as i64;
        let dtype = row_sharded[0].dtype();
        let mut out_by_slot: Vec<Option<DenseTensor>> = (0..w_world).map(|_| None).collect();

        for g in self.mesh.axis_groups(self.dap_axis) {
            let sub_ctxs = select_ctxs(ctxs, &g.global_ranks);
            let mut send_bufs = Vec::with_capacity(p);
            let mut recv_bufs = Vec::with_capacity(p);
            for (pos, &gr) in g.global_ranks.iter().enumerate() {
                let slot = mesh_slot(&self.mesh, gr);
                // [B, L_loc, P, L_loc, C] -> [P, B, L_loc, L_loc, C] -> flat
                let t5 = row_sharded[slot].reshape(&[
                    b as i64,
                    l_loc as i64,
                    p as i64,
                    l_loc as i64,
                    c as i64,
                ])?;
                send_bufs.push(permute_nd(&sub_ctxs[pos], &t5, &[2, 0, 1, 3, 4])?.reshape(&[flat])?);
                recv_bufs.push(DenseTensor::allocate(&sub_ctxs[pos], &[flat], dtype)?);
            }
            g.backend.all_to_all(&sub_ctxs, &send_bufs, &mut recv_bufs)?;
            for (pos, &gr) in g.global_ranks.iter().enumerate() {
                let slot = mesh_slot(&self.mesh, gr);
                // [P, B, L_loc, L_loc, C] -> [B, P, L_loc, L_loc, C] -> [B, L_full, L_loc, C]
                let r5 = recv_bufs[pos].reshape(&[
                    p as i64,
                    b as i64,
                    l_loc as i64,
                    l_loc as i64,
                    c as i64,
                ])?;
                out_by_slot[slot] = Some(
                    permute_nd(&sub_ctxs[pos], &r5, &[1, 0, 2, 3, 4])?
                        .reshape(&[b as i64, l_full as i64, l_loc as i64, c as i64])?,
                );
            }
        }
        Ok(out_by_slot.into_iter().map(|o| o.unwrap()).collect())
    }

    /// Transposes Col-sharded `[B, L, L/P, C]` -> Row-sharded `[B, L/P, L, C]` via `AllToAll` (0 D2H).
    pub fn col_to_row(
        &self,
        ctxs: &[Arc<ComputeContext>],
        col_sharded: &[DenseTensor],
    ) -> ComputeResult<Vec<DenseTensor>> {
        let w_world = self.mesh.world_size();
        let p = self.mesh.dim_size_at(self.dap_axis);
        let dims = &col_sharded[0].dims()[..col_sharded[0].rank()];
        let (b, l_full, l_loc, c) = (dims[0], dims[1], dims[2], dims[3]);
        if l_full != l_loc * p {
            return Err(ComputeError::InvalidArgument(
                "DynamicAxialParallelPair requires L == (L/P) * P",
            ));
        }
        let flat = (b * l_full * l_loc * c) as i64;
        let dtype = col_sharded[0].dtype();
        let mut out_by_slot: Vec<Option<DenseTensor>> = (0..w_world).map(|_| None).collect();

        for g in self.mesh.axis_groups(self.dap_axis) {
            let sub_ctxs = select_ctxs(ctxs, &g.global_ranks);
            let mut send_bufs = Vec::with_capacity(p);
            let mut recv_bufs = Vec::with_capacity(p);
            for (pos, &gr) in g.global_ranks.iter().enumerate() {
                let slot = mesh_slot(&self.mesh, gr);
                // [B, P, L_loc, L_loc, C] -> [P, B, L_loc, L_loc, C] -> flat
                let t5 = col_sharded[slot].reshape(&[
                    b as i64,
                    p as i64,
                    l_loc as i64,
                    l_loc as i64,
                    c as i64,
                ])?;
                send_bufs.push(permute_nd(&sub_ctxs[pos], &t5, &[1, 0, 2, 3, 4])?.reshape(&[flat])?);
                recv_bufs.push(DenseTensor::allocate(&sub_ctxs[pos], &[flat], dtype)?);
            }
            g.backend.all_to_all(&sub_ctxs, &send_bufs, &mut recv_bufs)?;
            for (pos, &gr) in g.global_ranks.iter().enumerate() {
                let slot = mesh_slot(&self.mesh, gr);
                // [P, B, L_loc, L_loc, C] -> [B, L_loc, P, L_loc, C] -> [B, L_loc, L_full, C]
                let r5 = recv_bufs[pos].reshape(&[
                    p as i64,
                    b as i64,
                    l_loc as i64,
                    l_loc as i64,
                    c as i64,
                ])?;
                out_by_slot[slot] = Some(
                    permute_nd(&sub_ctxs[pos], &r5, &[1, 2, 0, 3, 4])?
                        .reshape(&[b as i64, l_loc as i64, l_full as i64, c as i64])?,
                );
            }
        }
        Ok(out_by_slot.into_iter().map(|o| o.unwrap()).collect())
    }
}

// ============================================================================
// 5. Modality-Disaggregated Mesh Planner & RLVR Rollout <-> Learner Resharder
// ============================================================================

/// Asymmetric submesh assignment for a single modality (e.g., Vision Encoder vs Audio vs LLM).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModalityPlacementPlan {
    pub modality_name: String,
    pub ranks: Vec<usize>,
    pub mesh_shape: Vec<usize>,
    pub mesh_dim_names: Vec<String>,
}

/// Plans non-overlapping asymmetric submeshes across a cluster for Multimodal (VLM/AV) or
/// RLVR (Rollout vs Learner) disaggregation.
pub struct ModalityMeshPlanner {
    total_ranks: usize,
    next_free_rank: usize,
    plans: Vec<ModalityPlacementPlan>,
}

impl ModalityMeshPlanner {
    pub fn new(total_ranks: usize) -> Self {
        Self {
            total_ranks,
            next_free_rank: 0,
            plans: Vec::new(),
        }
    }

    pub fn allocate_modality(
        &mut self,
        modality_name: impl Into<String>,
        mesh_shape: &[usize],
        mesh_dim_names: &[&str],
    ) -> ComputeResult<&ModalityPlacementPlan> {
        let needed: usize = mesh_shape.iter().product();
        if needed == 0 || mesh_shape.len() != mesh_dim_names.len() {
            return Err(ComputeError::InvalidArgument(
                "ModalityMeshPlanner invalid mesh_shape / dim_names",
            ));
        }
        if self.next_free_rank + needed > self.total_ranks {
            return Err(ComputeError::InvalidArgument(
                "ModalityMeshPlanner exceeded total_ranks budget",
            ));
        }
        let ranks: Vec<usize> = (self.next_free_rank..self.next_free_rank + needed).collect();
        self.next_free_rank += needed;
        self.plans.push(ModalityPlacementPlan {
            modality_name: modality_name.into(),
            ranks,
            mesh_shape: mesh_shape.to_vec(),
            mesh_dim_names: mesh_dim_names.iter().map(|s| s.to_string()).collect(),
        });
        Ok(self.plans.last().unwrap())
    }

    pub fn plans(&self) -> &[ModalityPlacementPlan] {
        &self.plans
    }

    pub fn unallocated_ranks(&self) -> usize {
        self.total_ranks - self.next_free_rank
    }
}

/// RLVR Post-Training Weight Resharder:
/// Directly transitions a parameter `DTensor` from Learner sharding (e.g., `[Shard(0), Shard(1)]`)
/// to Rollout inference sharding (e.g., `[Replicate, Shard(1)]`) via `DTensor::redistribute`
/// strictly on device (zero host round-trip).
pub struct RolloutLearnerResharder;

impl RolloutLearnerResharder {
    pub fn reshard_learner_to_rollout(
        ctxs: &[Arc<ComputeContext>],
        learner_param: &DTensor,
        rollout_placements: &[Placement],
    ) -> ComputeResult<DTensor> {
        learner_param.redistribute(ctxs, rollout_placements)
    }
}
