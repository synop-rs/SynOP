use std::sync::Arc;

use synop_compute::{
    cascade_merge_lse, permute_nd, sdpa, ComputeContext, ComputeError, ComputeResult, DenseTensor,
};

use crate::mesh::DeviceMesh;

use super::{mesh_slot, select_ctxs};

// ============================================================================
// 2. Context Parallel (`cp` axis): Ring Attention + DeepSpeed Ulysses All-to-All
// ============================================================================

/// Ring-Attention Context Parallelism (`cp` axis):
/// Splits sequence `S` into `S_local = S / cp_size` chunks `[B, S_local, H, D]`.
/// Rotates `(K, V)` chunks `cp_size` times around the ring via `send_recv_ring`, maintaining exact
/// FlashAttention online-softmax state `(m, l, acc)` with optional causal masking!
pub struct RingAttentionCp {
    mesh: Arc<DeviceMesh>,
    cp_axis: usize,
    causal: bool,
}

impl RingAttentionCp {
    pub fn new(mesh: Arc<DeviceMesh>, cp_dim_name: &str, causal: bool) -> ComputeResult<Self> {
        let cp_axis = mesh.dim_index(cp_dim_name)?;
        Ok(Self {
            mesh,
            cp_axis,
            causal,
        })
    }

    /// Runs Ring Attention across all `cp` subgroups.
    /// `q_chunks`, `k_chunks`, `v_chunks`: per-rank tensors of shape `[B, S_local, H, D]`.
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
        if dims.len() != 4 {
            return Err(ComputeError::InvalidArgument(
                "RingAttentionCp expects 4D [B, S_local, H, D] tensors",
            ));
        }
        let (b, s_loc, h, d) = (
            dims[0] as usize,
            dims[1] as usize,
            dims[2] as usize,
            dims[3] as usize,
        );
        let flat_len = (b * s_loc * h * d) as i64;
        let mut out_by_slot: Vec<Option<DenseTensor>> = (0..w_world).map(|_| None).collect();

        for g in self.mesh.axis_groups(self.cp_axis) {
            let sub_ctxs = select_ctxs(ctxs, &g.global_ranks);
            // Device-resident [B, S_loc, H, D] -> [B, H, S_loc, D] via permute_nd (zero D2H)
            let mut q_bhsd = Vec::with_capacity(cp_size);
            let mut cur_k = Vec::with_capacity(cp_size);
            let mut cur_v = Vec::with_capacity(cp_size);
            for &gr in &g.global_ranks {
                let slot = mesh_slot(&self.mesh, gr);
                q_bhsd.push(permute_nd(&ctxs[gr], &q_chunks[slot], &[0, 2, 1, 3])?);
                let kb = permute_nd(&ctxs[gr], &k_chunks[slot], &[0, 2, 1, 3])?;
                let vb = permute_nd(&ctxs[gr], &v_chunks[slot], &[0, 2, 1, 3])?;
                cur_k.push(kb.reshape(&[flat_len])?);
                cur_v.push(vb.reshape(&[flat_len])?);
            }

            // Per-rank device-resident (out [B, H, S_loc, D], lse [B, H, S_loc]) accumulators
            let mut acc_state: Vec<Option<(DenseTensor, DenseTensor)>> =
                (0..cp_size).map(|_| None).collect();

            for round in 0..cp_size {
                for pos in 0..cp_size {
                    let kv_src_pos = (pos + cp_size - round) % cp_size;
                    // Strictly future KV block in causal RingAttention contributes 0 — skip compute!
                    if self.causal && kv_src_pos > pos {
                        continue;
                    }
                    let is_causal_block = self.causal && (kv_src_pos == pos);
                    let k_4d =
                        cur_k[pos].reshape(&[b as i64, h as i64, s_loc as i64, d as i64])?;
                    let v_4d =
                        cur_v[pos].reshape(&[b as i64, h as i64, s_loc as i64, d as i64])?;
                    let (blk_out, blk_lse) = sdpa(
                        &sub_ctxs[pos],
                        &q_bhsd[pos],
                        &k_4d,
                        &v_4d,
                        is_causal_block,
                    )?;
                    acc_state[pos] = match acc_state[pos].take() {
                        None => Some((blk_out, blk_lse)),
                        Some((prev_o, prev_lse)) => Some(cascade_merge_lse(
                            &sub_ctxs[pos],
                            &prev_o,
                            &prev_lse,
                            &blk_out,
                            &blk_lse,
                        )?),
                    };
                }

                // Ring-rotate device-resident (K, V) to next rank `(pos + 1) % cp_size` via `send_recv_ring`.
                if round + 1 < cp_size {
                    let dtype = q_chunks[0].dtype();
                    let mut next_k = Vec::with_capacity(cp_size);
                    let mut next_v = Vec::with_capacity(cp_size);
                    for c in &sub_ctxs {
                        next_k.push(DenseTensor::allocate(c, &[flat_len], dtype)?);
                        next_v.push(DenseTensor::allocate(c, &[flat_len], dtype)?);
                    }
                    g.backend.send_recv_ring(&sub_ctxs, &cur_k, &mut next_k, 1)?;
                    g.backend.send_recv_ring(&sub_ctxs, &cur_v, &mut next_v, 1)?;
                    cur_k = next_k;
                    cur_v = next_v;
                }
            }

            // Permute [B, H, S_loc, D] -> [B, S_loc, H, D] strictly on device (zero D2H)
            let dtype = q_chunks[0].dtype();
            for (pos, &gr) in g.global_ranks.iter().enumerate() {
                let slot = mesh_slot(&self.mesh, gr);
                let out_bhsd = match acc_state[pos].take() {
                    Some((o, _lse)) => o,
                    None => DenseTensor::zeros(
                        &ctxs[gr],
                        &[b as i64, h as i64, s_loc as i64, d as i64],
                        dtype,
                    )?,
                };
                out_by_slot[slot] = Some(permute_nd(&ctxs[gr], &out_bhsd, &[0, 2, 1, 3])?);
            }
        }

        out_by_slot
            .into_iter()
            .map(|o| {
                o.ok_or(ComputeError::InvalidArgument(
                    "RingAttentionCp missing output slot",
                ))
            })
            .collect()
    }
}

/// DeepSpeed-Ulysses All-to-All Context Parallelism (`cp` axis):
/// Transforms sequence-sharded `[B, S/cp, H, D]` → head-sharded `[B, S, H/cp, D]` via `AllToAll`,
/// runs exact full-sequence local attention per rank, then reverses via `AllToAll` back to `[B, S/cp, H, D]`.
pub struct UlyssesAllToAllCp {
    mesh: Arc<DeviceMesh>,
    cp_axis: usize,
    causal: bool,
}

impl UlyssesAllToAllCp {
    pub fn new(mesh: Arc<DeviceMesh>, cp_dim_name: &str, causal: bool) -> ComputeResult<Self> {
        let cp_axis = mesh.dim_index(cp_dim_name)?;
        Ok(Self {
            mesh,
            cp_axis,
            causal,
        })
    }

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
        if h % cp_size != 0 {
            return Err(ComputeError::InvalidArgument(
                "UlyssesAllToAllCp requires num_heads divisible by cp_size",
            ));
        }
        let h_loc = h / cp_size;
        let s_full = s_loc * cp_size;
        let flat_len = (b * s_loc * h * d) as i64;
        let mut out_by_slot: Vec<Option<DenseTensor>> = (0..w_world).map(|_| None).collect();

        for g in self.mesh.axis_groups(self.cp_axis) {
            let sub_ctxs = select_ctxs(ctxs, &g.global_ranks);

            // Device-resident AllToAll `[B, S_loc, H, D]` -> `[B, H_loc, S_full, D]` (zero D2H!)
            let seq_to_head = |chunks: &[DenseTensor]| -> ComputeResult<Vec<DenseTensor>> {
                let mut send_bufs = Vec::with_capacity(cp_size);
                let mut recv_bufs = Vec::with_capacity(cp_size);
                let dtype = chunks[0].dtype();
                for &gr in &g.global_ranks {
                    let slot = mesh_slot(&self.mesh, gr);
                    // [B, S_loc, cp_size, H_loc, D] -> [cp_size, B, S_loc, H_loc, D] -> flat
                    let c5 = chunks[slot].reshape(&[
                        b as i64,
                        s_loc as i64,
                        cp_size as i64,
                        h_loc as i64,
                        d as i64,
                    ])?;
                    let packed = permute_nd(&ctxs[gr], &c5, &[2, 0, 1, 3, 4])?
                        .reshape(&[flat_len])?;
                    send_bufs.push(packed);
                    recv_bufs.push(DenseTensor::allocate(&ctxs[gr], &[flat_len], dtype)?);
                }
                g.backend.all_to_all(&sub_ctxs, &send_bufs, &mut recv_bufs)?;

                let mut head_sharded = Vec::with_capacity(cp_size);
                for pos in 0..cp_size {
                    // [cp_size, B, S_loc, H_loc, D] -> [B, H_loc, cp_size, S_loc, D] -> [B, H_loc, S_full, D]
                    let r5 = recv_bufs[pos].reshape(&[
                        cp_size as i64,
                        b as i64,
                        s_loc as i64,
                        h_loc as i64,
                        d as i64,
                    ])?;
                    let bhsd = permute_nd(&sub_ctxs[pos], &r5, &[1, 3, 0, 2, 4])?
                        .reshape(&[b as i64, h_loc as i64, s_full as i64, d as i64])?;
                    head_sharded.push(bhsd);
                }
                Ok(head_sharded)
            };

            let q_h = seq_to_head(q_chunks)?;
            let k_h = seq_to_head(k_chunks)?;
            let v_h = seq_to_head(v_chunks)?;

            // Local full-sequence native Layer-1 SDPA on `H_loc` heads, then device-resident reverse AllToAll
            let mut rev_send = Vec::with_capacity(cp_size);
            let mut rev_recv = Vec::with_capacity(cp_size);
            for pos in 0..cp_size {
                let (local_out_bhsd, _lse) = sdpa(
                    &sub_ctxs[pos],
                    &q_h[pos],
                    &k_h[pos],
                    &v_h[pos],
                    self.causal,
                )?;
                // [B, H_loc, cp_size, S_loc, D] -> [cp_size, B, S_loc, H_loc, D] -> flat
                let o5 = local_out_bhsd.reshape(&[
                    b as i64,
                    h_loc as i64,
                    cp_size as i64,
                    s_loc as i64,
                    d as i64,
                ])?;
                let packed = permute_nd(&sub_ctxs[pos], &o5, &[2, 0, 3, 1, 4])?
                    .reshape(&[flat_len])?;
                let out_dtype = local_out_bhsd.dtype();
                rev_send.push(packed);
                rev_recv.push(DenseTensor::allocate(&sub_ctxs[pos], &[flat_len], out_dtype)?);
            }

            g.backend.all_to_all(&sub_ctxs, &rev_send, &mut rev_recv)?;

            // Unpack `[cp_size, B, S_loc, H_loc, D]` -> `[B, S_loc, cp_size, H_loc, D]` -> `[B, S_loc, H, D]`
            for (pos, &gr) in g.global_ranks.iter().enumerate() {
                let r5 = rev_recv[pos].reshape(&[
                    cp_size as i64,
                    b as i64,
                    s_loc as i64,
                    h_loc as i64,
                    d as i64,
                ])?;
                let final_out = permute_nd(&ctxs[gr], &r5, &[1, 2, 0, 3, 4])?
                    .reshape(&[b as i64, s_loc as i64, h as i64, d as i64])?;
                let slot = mesh_slot(&self.mesh, gr);
                out_by_slot[slot] = Some(final_out);
            }
        }

        out_by_slot
            .into_iter()
            .map(|o| {
                o.ok_or(ComputeError::InvalidArgument(
                    "UlyssesAllToAllCp missing output slot",
                ))
            })
            .collect()
    }
}
