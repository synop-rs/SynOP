use std::sync::Arc;

use synop_compute::{
    cascade_merge_lse, cat_dim, permute_nd, sdpa, slice_dim, ComputeContext, ComputeError,
    ComputeResult, DenseTensor,
};

use crate::mesh::DeviceMesh;

use super::{mesh_slot, select_ctxs};

// ============================================================================
// 1. ZigZag Ring Attention CP (`1.0x` Causal FLOP Load Balance, 0 D2H)
// ============================================================================

/// ZigZag Ring Attention Context Parallelism (`cp` axis).
///
/// Standard contiguous Ring Attention suffers severe causal FLOP imbalance because rank `P-1`
/// attends to all `P` chunks while rank `0` attends to only 1 chunk. `ZigZagRingAttentionCp`
/// splits the global sequence `S` into `2 * P` equal micro-chunks of length `c = S / (2P)` and
/// assigns symmetric pair `(chunk r, chunk 2P - 1 - r)` to rank `r`, achieving exact `1.0x`
/// causal FLOP balance across every rank with zero host synchronization.
pub struct ZigZagRingAttentionCp {
    mesh: Arc<DeviceMesh>,
    cp_axis: usize,
    causal: bool,
}

impl ZigZagRingAttentionCp {
    pub fn new(mesh: Arc<DeviceMesh>, cp_dim_name: &str, causal: bool) -> ComputeResult<Self> {
        let cp_axis = mesh.dim_index(cp_dim_name)?;
        Ok(Self {
            mesh,
            cp_axis,
            causal,
        })
    }

    /// Returns the pair of global chunk indices `(early_chunk, late_chunk)` owned by `rank_pos`
    /// in a `cp_size`-rank ZigZag ring (`2 * cp_size` total chunks).
    #[inline]
    pub fn chunk_pair(rank_pos: usize, cp_size: usize) -> (usize, usize) {
        (rank_pos, 2 * cp_size - 1 - rank_pos)
    }

    /// Packs a full sequence tensor `[B, S, H, D]` on `ctx` into per-rank ZigZag pairs
    /// `[B, 2*c, H, D]` strictly on device (zero D2H).
    pub fn pack_zigzag_chunks(
        ctxs: &[Arc<ComputeContext>],
        full_bshd: &DenseTensor,
        cp_size: usize,
    ) -> ComputeResult<Vec<DenseTensor>> {
        let dims = &full_bshd.dims()[..full_bshd.rank()];
        if dims.len() != 4 {
            return Err(ComputeError::InvalidArgument(
                "ZigZagRingAttentionCp expects [B, S, H, D] tensor",
            ));
        }
        let s = dims[1] as usize;
        if s % (2 * cp_size) != 0 {
            return Err(ComputeError::InvalidArgument(
                "ZigZagRingAttentionCp requires sequence length S divisible by 2 * cp_size",
            ));
        }
        let c = s / (2 * cp_size);
        let mut out = Vec::with_capacity(cp_size);
        for r in 0..cp_size {
            let (i0, i1) = Self::chunk_pair(r, cp_size);
            let t0 = slice_dim(&ctxs[r], full_bshd, 1, i0 * c, (i0 + 1) * c)?;
            let t1 = slice_dim(&ctxs[r], full_bshd, 1, i1 * c, (i1 + 1) * c)?;
            out.push(cat_dim(&ctxs[r], &[&t0, &t1], 1)?);
        }
        Ok(out)
    }

    /// Unpacks ZigZag per-rank `[B, 2*c, H, D]` chunks back into contiguous global order
    /// `[B, S, H, D]` on `dst_ctx` strictly on device (zero D2H).
    pub fn unpack_zigzag_chunks(
        dst_ctx: &ComputeContext,
        rank_chunks: &[DenseTensor],
    ) -> ComputeResult<DenseTensor> {
        let cp_size = rank_chunks.len();
        let dims = &rank_chunks[0].dims()[..rank_chunks[0].rank()];
        let c = (dims[1] as usize) / 2;
        let mut ordered: Vec<Option<DenseTensor>> = (0..2 * cp_size).map(|_| None).collect();
        for (r, chunk) in rank_chunks.iter().enumerate() {
            let (i0, i1) = Self::chunk_pair(r, cp_size);
            ordered[i0] = Some(slice_dim(dst_ctx, chunk, 1, 0, c)?);
            ordered[i1] = Some(slice_dim(dst_ctx, chunk, 1, c, 2 * c)?);
        }
        let parts: Vec<DenseTensor> = ordered.into_iter().map(|o| o.unwrap()).collect();
        let refs: Vec<&DenseTensor> = parts.iter().collect();
        cat_dim(dst_ctx, &refs, 1)
    }

    /// Runs exact ZigZag Ring Attention over `[B, 2*c, H, D]` per-rank tensors (zero D2H).
    pub fn forward(
        &self,
        ctxs: &[Arc<ComputeContext>],
        q_chunks: &[DenseTensor],
        k_chunks: &[DenseTensor],
        v_chunks: &[DenseTensor],
    ) -> ComputeResult<Vec<DenseTensor>> {
        let w_world = self.mesh.world_size();
        let cp_size = self.mesh.dim_size_at(self.cp_axis);
        let dims = &q_chunks[0].dims()[..q_chunks[0].rank()];
        let (b, s_loc, h, d) = (
            dims[0] as usize,
            dims[1] as usize,
            dims[2] as usize,
            dims[3] as usize,
        );
        if s_loc % 2 != 0 {
            return Err(ComputeError::InvalidArgument(
                "ZigZagRingAttentionCp requires local sequence length 2*c to be even",
            ));
        }
        let c = s_loc / 2;
        let dtype = q_chunks[0].dtype();
        let flat_len = (b * h * s_loc * d) as i64;
        let mut out_by_slot: Vec<Option<DenseTensor>> = (0..w_world).map(|_| None).collect();

        for g in self.mesh.axis_groups(self.cp_axis) {
            let sub_ctxs = select_ctxs(ctxs, &g.global_ranks);
            // Permute [B, 2c, H, D] -> [B, H, 2c, D] on device and split Q into (q0, q1).
            let mut q_halves: Vec<(DenseTensor, DenseTensor)> = Vec::with_capacity(cp_size);
            let mut cur_k = Vec::with_capacity(cp_size);
            let mut cur_v = Vec::with_capacity(cp_size);
            for (pos, &gr) in g.global_ranks.iter().enumerate() {
                let slot = mesh_slot(&self.mesh, gr);
                let qb = permute_nd(&sub_ctxs[pos], &q_chunks[slot], &[0, 2, 1, 3])?;
                let q0 = slice_dim(&sub_ctxs[pos], &qb, 2, 0, c)?;
                let q1 = slice_dim(&sub_ctxs[pos], &qb, 2, c, 2 * c)?;
                q_halves.push((q0, q1));
                cur_k.push(
                    permute_nd(&sub_ctxs[pos], &k_chunks[slot], &[0, 2, 1, 3])?
                        .reshape(&[flat_len])?,
                );
                cur_v.push(
                    permute_nd(&sub_ctxs[pos], &v_chunks[slot], &[0, 2, 1, 3])?
                        .reshape(&[flat_len])?,
                );
            }

            let mut acc0: Vec<Option<(DenseTensor, DenseTensor)>> =
                (0..cp_size).map(|_| None).collect();
            let mut acc1: Vec<Option<(DenseTensor, DenseTensor)>> =
                (0..cp_size).map(|_| None).collect();

            for round in 0..cp_size {
                for pos in 0..cp_size {
                    let kv_src_pos = (pos + cp_size - round) % cp_size;
                    let (q_idx0, q_idx1) = Self::chunk_pair(pos, cp_size);
                    let (k_idx0, k_idx1) = Self::chunk_pair(kv_src_pos, cp_size);

                    let k_4d =
                        cur_k[pos].reshape(&[b as i64, h as i64, s_loc as i64, d as i64])?;
                    let v_4d =
                        cur_v[pos].reshape(&[b as i64, h as i64, s_loc as i64, d as i64])?;
                    let k0 = slice_dim(&sub_ctxs[pos], &k_4d, 2, 0, c)?;
                    let k1 = slice_dim(&sub_ctxs[pos], &k_4d, 2, c, 2 * c)?;
                    let v0 = slice_dim(&sub_ctxs[pos], &v_4d, 2, 0, c)?;
                    let v1 = slice_dim(&sub_ctxs[pos], &v_4d, 2, c, 2 * c)?;

                    // Helper to attend one Q half against one K/V half respecting global chunk order.
                    let attend_pair = |acc: &mut Option<(DenseTensor, DenseTensor)>,
                                           q_half: &DenseTensor,
                                           q_gid: usize,
                                           k_half: &DenseTensor,
                                           v_half: &DenseTensor,
                                           k_gid: usize|
                     -> ComputeResult<()> {
                        if self.causal && k_gid > q_gid {
                            return Ok(());
                        }
                        let is_causal = self.causal && (k_gid == q_gid);
                        let (bo, blse) = sdpa(&sub_ctxs[pos], q_half, k_half, v_half, is_causal)?;
                        *acc = match acc.take() {
                            None => Some((bo, blse)),
                            Some((po, plse)) => {
                                Some(cascade_merge_lse(&sub_ctxs[pos], &po, &plse, &bo, &blse)?)
                            }
                        };
                        Ok(())
                    };

                    attend_pair(&mut acc0[pos], &q_halves[pos].0, q_idx0, &k0, &v0, k_idx0)?;
                    attend_pair(&mut acc0[pos], &q_halves[pos].0, q_idx0, &k1, &v1, k_idx1)?;
                    attend_pair(&mut acc1[pos], &q_halves[pos].1, q_idx1, &k0, &v0, k_idx0)?;
                    attend_pair(&mut acc1[pos], &q_halves[pos].1, q_idx1, &k1, &v1, k_idx1)?;
                }

                if round + 1 < cp_size {
                    let mut next_k = Vec::with_capacity(cp_size);
                    let mut next_v = Vec::with_capacity(cp_size);
                    for ctx in &sub_ctxs {
                        next_k.push(DenseTensor::allocate(ctx, &[flat_len], dtype)?);
                        next_v.push(DenseTensor::allocate(ctx, &[flat_len], dtype)?);
                    }
                    g.backend.send_recv_ring(&sub_ctxs, &cur_k, &mut next_k, 1)?;
                    g.backend.send_recv_ring(&sub_ctxs, &cur_v, &mut next_v, 1)?;
                    cur_k = next_k;
                    cur_v = next_v;
                }
            }

            for (pos, &gr) in g.global_ranks.iter().enumerate() {
                let slot = mesh_slot(&self.mesh, gr);
                let o0 = acc0[pos].take().unwrap().0;
                let o1 = acc1[pos].take().unwrap().0;
                let o_bhsd = cat_dim(&sub_ctxs[pos], &[&o0, &o1], 2)?;
                out_by_slot[slot] = Some(permute_nd(&sub_ctxs[pos], &o_bhsd, &[0, 2, 1, 3])?);
            }
        }

        out_by_slot
            .into_iter()
            .map(|o| {
                o.ok_or(ComputeError::InvalidArgument(
                    "ZigZagRingAttentionCp missing output slot",
                ))
            })
            .collect()
    }
}

// ============================================================================
// 2. 2D Hybrid Context Parallelism (`USP`: Ulysses × Ring, 0 D2H)
// ============================================================================

/// 2D Hybrid Context Parallelism (`USP`: Unified Sequence Parallelism):
/// Combines intra-node `Ulysses` All-to-All (`cp_ulysses_dim`, NVLink) with inter-node `Ring`
/// KV rotation (`cp_ring_dim`, InfiniBand) over a 2D `DeviceMesh` strictly on device (zero D2H).
pub struct HybridUlyssesRingCp {
    mesh: Arc<DeviceMesh>,
    ring_axis: usize,
    ulysses_axis: usize,
    causal: bool,
}

impl HybridUlyssesRingCp {
    pub fn new(
        mesh: Arc<DeviceMesh>,
        cp_ring_dim: &str,
        cp_ulysses_dim: &str,
        causal: bool,
    ) -> ComputeResult<Self> {
        let ring_axis = mesh.dim_index(cp_ring_dim)?;
        let ulysses_axis = mesh.dim_index(cp_ulysses_dim)?;
        if ring_axis == ulysses_axis {
            return Err(ComputeError::InvalidArgument(
                "HybridUlyssesRingCp requires two distinct mesh axes",
            ));
        }
        Ok(Self {
            mesh,
            ring_axis,
            ulysses_axis,
            causal,
        })
    }

    /// Executes 2D Hybrid CP over per-rank sequence-sharded `[B, S/(R*U), H, D]` tensors.
    /// Global sequence order follows `(ring_coord, ulysses_coord)` row-major chunking.
    pub fn forward(
        &self,
        ctxs: &[Arc<ComputeContext>],
        q_chunks: &[DenseTensor],
        k_chunks: &[DenseTensor],
        v_chunks: &[DenseTensor],
    ) -> ComputeResult<Vec<DenseTensor>> {
        let w_world = self.mesh.world_size();
        let r_size = self.mesh.dim_size_at(self.ring_axis);
        let u_size = self.mesh.dim_size_at(self.ulysses_axis);
        let dims = &q_chunks[0].dims()[..q_chunks[0].rank()];
        let (b, s_loc, h, d) = (
            dims[0] as usize,
            dims[1] as usize,
            dims[2] as usize,
            dims[3] as usize,
        );
        if h % u_size != 0 {
            return Err(ComputeError::InvalidArgument(
                "HybridUlyssesRingCp requires num_heads divisible by ulysses_size",
            ));
        }
        let h_loc = h / u_size;
        let s_ring = s_loc * u_size;
        let dtype = q_chunks[0].dtype();
        let u_flat = (b * s_loc * h * d) as i64;
        let r_flat = (b * h_loc * s_ring * d) as i64;

        // Stage 1: Intra-node Ulysses AllToAll `[B, S_loc, H, D]` -> `[B, H_loc, S_ring, D]`.
        let ulysses_seq_to_head = |chunks: &[DenseTensor]| -> ComputeResult<Vec<DenseTensor>> {
            let mut out: Vec<Option<DenseTensor>> = (0..w_world).map(|_| None).collect();
            for g in self.mesh.axis_groups(self.ulysses_axis) {
                let sub_ctxs = select_ctxs(ctxs, &g.global_ranks);
                let mut send_bufs = Vec::with_capacity(u_size);
                let mut recv_bufs = Vec::with_capacity(u_size);
                for &gr in &g.global_ranks {
                    let slot = mesh_slot(&self.mesh, gr);
                    let c5 = chunks[slot].reshape(&[
                        b as i64,
                        s_loc as i64,
                        u_size as i64,
                        h_loc as i64,
                        d as i64,
                    ])?;
                    send_bufs.push(
                        permute_nd(&ctxs[gr], &c5, &[2, 0, 1, 3, 4])?.reshape(&[u_flat])?,
                    );
                    recv_bufs.push(DenseTensor::allocate(&ctxs[gr], &[u_flat], dtype)?);
                }
                g.backend.all_to_all(&sub_ctxs, &send_bufs, &mut recv_bufs)?;
                for (pos, &gr) in g.global_ranks.iter().enumerate() {
                    let slot = mesh_slot(&self.mesh, gr);
                    let r5 = recv_bufs[pos].reshape(&[
                        u_size as i64,
                        b as i64,
                        s_loc as i64,
                        h_loc as i64,
                        d as i64,
                    ])?;
                    let bhsd = permute_nd(&sub_ctxs[pos], &r5, &[1, 3, 0, 2, 4])?
                        .reshape(&[b as i64, h_loc as i64, s_ring as i64, d as i64])?;
                    out[slot] = Some(bhsd);
                }
            }
            Ok(out.into_iter().map(|o| o.unwrap()).collect())
        };

        let q_h = ulysses_seq_to_head(q_chunks)?;
        let k_h = ulysses_seq_to_head(k_chunks)?;
        let v_h = ulysses_seq_to_head(v_chunks)?;

        // Stage 2: Inter-node Ring Attention along `ring_axis` on `[B, H_loc, S_ring, D]`.
        let mut ring_out: Vec<Option<DenseTensor>> = (0..w_world).map(|_| None).collect();
        for g in self.mesh.axis_groups(self.ring_axis) {
            let sub_ctxs = select_ctxs(ctxs, &g.global_ranks);
            let mut cur_k = Vec::with_capacity(r_size);
            let mut cur_v = Vec::with_capacity(r_size);
            let mut q_local = Vec::with_capacity(r_size);
            for &gr in &g.global_ranks {
                let slot = mesh_slot(&self.mesh, gr);
                q_local.push(q_h[slot].clone());
                cur_k.push(k_h[slot].reshape(&[r_flat])?);
                cur_v.push(v_h[slot].reshape(&[r_flat])?);
            }
            let mut acc: Vec<Option<(DenseTensor, DenseTensor)>> =
                (0..r_size).map(|_| None).collect();

            for round in 0..r_size {
                for pos in 0..r_size {
                    let kv_src_pos = (pos + r_size - round) % r_size;
                    if self.causal && kv_src_pos > pos {
                        continue;
                    }
                    let is_causal_block = self.causal && (kv_src_pos == pos);
                    let k_4d =
                        cur_k[pos].reshape(&[b as i64, h_loc as i64, s_ring as i64, d as i64])?;
                    let v_4d =
                        cur_v[pos].reshape(&[b as i64, h_loc as i64, s_ring as i64, d as i64])?;
                    let (bo, blse) =
                        sdpa(&sub_ctxs[pos], &q_local[pos], &k_4d, &v_4d, is_causal_block)?;
                    acc[pos] = match acc[pos].take() {
                        None => Some((bo, blse)),
                        Some((po, plse)) => {
                            Some(cascade_merge_lse(&sub_ctxs[pos], &po, &plse, &bo, &blse)?)
                        }
                    };
                }
                if round + 1 < r_size {
                    let mut next_k = Vec::with_capacity(r_size);
                    let mut next_v = Vec::with_capacity(r_size);
                    for ctx in &sub_ctxs {
                        next_k.push(DenseTensor::allocate(ctx, &[r_flat], dtype)?);
                        next_v.push(DenseTensor::allocate(ctx, &[r_flat], dtype)?);
                    }
                    g.backend.send_recv_ring(&sub_ctxs, &cur_k, &mut next_k, 1)?;
                    g.backend.send_recv_ring(&sub_ctxs, &cur_v, &mut next_v, 1)?;
                    cur_k = next_k;
                    cur_v = next_v;
                }
            }

            for (pos, &gr) in g.global_ranks.iter().enumerate() {
                let slot = mesh_slot(&self.mesh, gr);
                ring_out[slot] = Some(acc[pos].take().unwrap().0);
            }
        }
        let ring_out: Vec<DenseTensor> = ring_out.into_iter().map(|o| o.unwrap()).collect();

        // Stage 3: Reverse intra-node Ulysses AllToAll `[B, H_loc, S_ring, D]` -> `[B, S_loc, H, D]`.
        let mut final_out: Vec<Option<DenseTensor>> = (0..w_world).map(|_| None).collect();
        for g in self.mesh.axis_groups(self.ulysses_axis) {
            let sub_ctxs = select_ctxs(ctxs, &g.global_ranks);
            let mut rev_send = Vec::with_capacity(u_size);
            let mut rev_recv = Vec::with_capacity(u_size);
            for &gr in &g.global_ranks {
                let slot = mesh_slot(&self.mesh, gr);
                let o5 = ring_out[slot].reshape(&[
                    b as i64,
                    h_loc as i64,
                    u_size as i64,
                    s_loc as i64,
                    d as i64,
                ])?;
                rev_send.push(permute_nd(&ctxs[gr], &o5, &[2, 0, 3, 1, 4])?.reshape(&[u_flat])?);
                rev_recv.push(DenseTensor::allocate(&ctxs[gr], &[u_flat], dtype)?);
            }
            g.backend.all_to_all(&sub_ctxs, &rev_send, &mut rev_recv)?;
            for (pos, &gr) in g.global_ranks.iter().enumerate() {
                let slot = mesh_slot(&self.mesh, gr);
                let r5 = rev_recv[pos].reshape(&[
                    u_size as i64,
                    b as i64,
                    s_loc as i64,
                    h_loc as i64,
                    d as i64,
                ])?;
                final_out[slot] = Some(
                    permute_nd(&sub_ctxs[pos], &r5, &[1, 2, 0, 3, 4])?
                        .reshape(&[b as i64, s_loc as i64, h as i64, d as i64])?,
                );
            }
        }
        Ok(final_out.into_iter().map(|o| o.unwrap()).collect())
    }
}
