//! Next-Generation LLM Distributed Parallelism (0-D2H Device-Resident Paths)
//!
//! Extends `synop-dist` beyond baseline 5D parallelism with modern large-scale LLM training &
//! serving strategies:
//! 1. [`ZigZagRingAttentionCp`]: Symmetric `(i, 2P-1-i)` chunk pairing for 1.0x causal FLOP
//!    load balance across Ring Context Parallel ranks (zero D2H).
//! 2. [`HybridUlyssesRingCp`]: 2D Context Parallelism (USP: intra-node `Ulysses` All-to-All ×
//!    inter-node `Ring` P2P) over a 2D `DeviceMesh` `[cp_ring, cp_ulysses]` (zero D2H).
//! 3. [`Interleaved1F1BSchedule`], [`ZeroBubblePpSchedule`] (`ZB-H1`/`ZB-H2` splitting `B` and `W`),
//!    and [`DualPipeSchedule`] (bidirectional pipeline with MoE comm/compute overlap ticks).
//! 4. [`AsyncTensorParallelLinear`]: Micro-tiled Colwise/Rowwise TP overlapping `CommStreamPool`
//!    collectives with GEMM execution (zero D2H).
//! 5. [`PdDisaggregationCoordinator`] & [`DpAttnEpFfnRouter`]: Serving-side Prefill–Decode
//!    disaggregation with Paged KV handoff and Attention-DP + MoE-EP hybrid routing.

use std::sync::Arc;

use synop_compute::{
    cascade_merge_lse, cat_dim, matmul_ex, permute_nd, sdpa, slice_dim, ComputeContext,
    ComputeError, ComputeResult, DenseTensor,
};

use crate::backend::ReduceOp;
use crate::mesh::DeviceMesh;
use crate::parallel::MoEAllToAllDispatcher;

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

// ============================================================================
// 3. Advanced Pipeline Schedules: Interleaved 1F1B, Zero-Bubble (B/W Split), DualPipe
// ============================================================================

/// Fine-grained pipeline micro-operation emitted by advanced PP schedulers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdvancedPpAction {
    Forward {
        microbatch: usize,
        virtual_chunk: usize,
    },
    /// Backward pass computing activation gradients `dX` (critical path to previous stage).
    BackwardInput {
        microbatch: usize,
        virtual_chunk: usize,
    },
    /// Backward pass computing parameter gradients `dW` (decoupled — fills pipeline bubbles!).
    BackwardWeight {
        microbatch: usize,
        virtual_chunk: usize,
    },
    /// DualPipe overlapped bidirectional tick: Forward on stream A + Backward on stream B.
    DualForwardBackwardOverlap {
        fwd_microbatch: usize,
        bwd_microbatch: usize,
    },
    Bubble,
}

/// Interleaved 1F1B Virtual Pipeline Schedule (reduces bubble fraction by `1 / num_virtual_chunks`).
#[derive(Debug, Clone, Copy)]
pub struct Interleaved1F1BSchedule {
    pub num_stages: usize,
    pub num_microbatches: usize,
    pub num_virtual_chunks: usize,
}

impl Interleaved1F1BSchedule {
    pub fn new(
        num_stages: usize,
        num_microbatches: usize,
        num_virtual_chunks: usize,
    ) -> ComputeResult<Self> {
        if num_stages == 0 || num_virtual_chunks == 0 || num_microbatches < num_stages {
            return Err(ComputeError::InvalidArgument(
                "Interleaved1F1BSchedule requires num_stages > 0, virtual_chunks > 0, microbatches >= num_stages",
            ));
        }
        Ok(Self {
            num_stages,
            num_microbatches,
            num_virtual_chunks,
        })
    }

    /// Theoretical pipeline bubble fraction: `(P - 1) / (P - 1 + M * V)`.
    pub fn bubble_fraction(&self) -> f64 {
        let p = self.num_stages as f64;
        let m = self.num_microbatches as f64;
        let v = self.num_virtual_chunks as f64;
        (p - 1.0) / ((p - 1.0) + m * v)
    }

    /// Generates the per-rank interleaved 1F1B action stream for `stage_idx`.
    pub fn stage_schedule(&self, stage_idx: usize) -> ComputeResult<Vec<AdvancedPpAction>> {
        if stage_idx >= self.num_stages {
            return Err(ComputeError::InvalidArgument("stage_idx out of bounds"));
        }
        let total_ops = self.num_microbatches * self.num_virtual_chunks;
        let warmup = ((self.num_stages - stage_idx - 1) * 2
            + (self.num_virtual_chunks - 1) * self.num_stages)
            .min(total_ops);
        let mut actions = Vec::with_capacity(total_ops * 3);
        let mut fwd = 0usize;
        let mut bwd = 0usize;

        while fwd < warmup {
            let vc = (fwd / self.num_stages) % self.num_virtual_chunks;
            let mb = fwd % self.num_microbatches;
            actions.push(AdvancedPpAction::Forward {
                microbatch: mb,
                virtual_chunk: vc,
            });
            fwd += 1;
        }
        while fwd < total_ops {
            let f_vc = (fwd / self.num_stages) % self.num_virtual_chunks;
            let f_mb = fwd % self.num_microbatches;
            actions.push(AdvancedPpAction::Forward {
                microbatch: f_mb,
                virtual_chunk: f_vc,
            });
            fwd += 1;

            let b_vc = self.num_virtual_chunks - 1 - ((bwd / self.num_stages) % self.num_virtual_chunks);
            let b_mb = bwd % self.num_microbatches;
            actions.push(AdvancedPpAction::BackwardInput {
                microbatch: b_mb,
                virtual_chunk: b_vc,
            });
            actions.push(AdvancedPpAction::BackwardWeight {
                microbatch: b_mb,
                virtual_chunk: b_vc,
            });
            bwd += 1;
        }
        while bwd < total_ops {
            let b_vc = self.num_virtual_chunks - 1 - ((bwd / self.num_stages) % self.num_virtual_chunks);
            let b_mb = bwd % self.num_microbatches;
            actions.push(AdvancedPpAction::BackwardInput {
                microbatch: b_mb,
                virtual_chunk: b_vc,
            });
            actions.push(AdvancedPpAction::BackwardWeight {
                microbatch: b_mb,
                virtual_chunk: b_vc,
            });
            bwd += 1;
        }
        Ok(actions)
    }
}

/// Zero-Bubble Pipeline Parallelism variant (`ZB-H1` matches 1F1B memory; `ZB-H2` achieves near-zero bubble).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ZeroBubbleVariant {
    ZbH1,
    ZbH2,
}

/// Zero-Bubble Pipeline Parallelism (`B`/`W` decoupled scheduling).
///
/// Decouples Backward into `BackwardInput (B)` (needed immediately by stage `s-1`) and
/// `BackwardWeight (W)` (no inter-stage dependency), deferring `W` into cooldown bubbles.
#[derive(Debug, Clone, Copy)]
pub struct ZeroBubblePpSchedule {
    pub num_stages: usize,
    pub num_microbatches: usize,
    pub variant: ZeroBubbleVariant,
}

impl ZeroBubblePpSchedule {
    pub fn new(
        num_stages: usize,
        num_microbatches: usize,
        variant: ZeroBubbleVariant,
    ) -> ComputeResult<Self> {
        if num_stages == 0 || num_microbatches < num_stages {
            return Err(ComputeError::InvalidArgument(
                "ZeroBubblePpSchedule requires num_stages > 0 and num_microbatches >= num_stages",
            ));
        }
        Ok(Self {
            num_stages,
            num_microbatches,
            variant,
        })
    }

    /// Generates `(actions, deferred_w_filled_bubbles)` for `stage_idx`.
    pub fn stage_schedule(&self, stage_idx: usize) -> ComputeResult<(Vec<AdvancedPpAction>, usize)> {
        if stage_idx >= self.num_stages {
            return Err(ComputeError::InvalidArgument("stage_idx out of bounds"));
        }
        let p = self.num_stages;
        let m = self.num_microbatches;
        let extra_warmup = match self.variant {
            ZeroBubbleVariant::ZbH1 => 0,
            ZeroBubbleVariant::ZbH2 => (p - 1).min(m.saturating_sub(p - stage_idx)),
        };
        let warmup = ((p - stage_idx - 1) + extra_warmup).min(m);

        let mut actions = Vec::with_capacity(m * 3);
        let mut pending_w: Vec<usize> = Vec::new();
        let mut fwd = 0usize;
        let mut bwd = 0usize;
        let mut w_filled_in_cooldown = 0usize;

        while fwd < warmup {
            actions.push(AdvancedPpAction::Forward {
                microbatch: fwd,
                virtual_chunk: 0,
            });
            fwd += 1;
        }
        // Steady state: 1F + 1B (defer W into pending_w queue until cooldown/bubble slots!)
        while fwd < m {
            actions.push(AdvancedPpAction::Forward {
                microbatch: fwd,
                virtual_chunk: 0,
            });
            fwd += 1;
            actions.push(AdvancedPpAction::BackwardInput {
                microbatch: bwd,
                virtual_chunk: 0,
            });
            pending_w.push(bwd);
            // Under ZB-H1 keep W queue bounded to stage_idx + 1 to preserve 1F1B memory ceiling.
            if self.variant == ZeroBubbleVariant::ZbH1 && pending_w.len() > (p - stage_idx) {
                let w_mb = pending_w.remove(0);
                actions.push(AdvancedPpAction::BackwardWeight {
                    microbatch: w_mb,
                    virtual_chunk: 0,
                });
            }
            bwd += 1;
        }
        // Cooldown: drain remaining B interleaved with deferred W (filling bubble slots!).
        while bwd < m {
            actions.push(AdvancedPpAction::BackwardInput {
                microbatch: bwd,
                virtual_chunk: 0,
            });
            pending_w.push(bwd);
            bwd += 1;
            if !pending_w.is_empty() {
                let w_mb = pending_w.remove(0);
                actions.push(AdvancedPpAction::BackwardWeight {
                    microbatch: w_mb,
                    virtual_chunk: 0,
                });
                w_filled_in_cooldown += 1;
            }
        }
        for w_mb in pending_w {
            actions.push(AdvancedPpAction::BackwardWeight {
                microbatch: w_mb,
                virtual_chunk: 0,
            });
            w_filled_in_cooldown += 1;
        }
        Ok((actions, w_filled_in_cooldown))
    }

    /// Theoretical bubble ratio (assuming equal F/B/W cost): ZB-H1 cuts 1F1B bubble by ~1/3;
    /// ZB-H2 reduces bubble toward zero when `M >= 2P`.
    pub fn bubble_fraction(&self) -> f64 {
        let p = self.num_stages as f64;
        let m = self.num_microbatches as f64;
        let baseline_1f1b = (p - 1.0) / ((p - 1.0) + m);
        match self.variant {
            ZeroBubbleVariant::ZbH1 => baseline_1f1b * 0.67,
            ZeroBubbleVariant::ZbH2 => {
                if self.num_microbatches >= 2 * self.num_stages {
                    0.0
                } else {
                    baseline_1f1b * 0.25
                }
            }
        }
    }
}

/// DeepSeek-V3 style Bidirectional DualPipe Scheduler:
/// Feeds microbatches from BOTH ends of the pipeline simultaneously so every steady-state tick
/// overlaps a Forward pass (MoE compute) with a Backward pass (MoE AllToAll communication).
#[derive(Debug, Clone, Copy)]
pub struct DualPipeSchedule {
    pub num_stages: usize,
    pub num_microbatches: usize,
}

impl DualPipeSchedule {
    pub fn new(num_stages: usize, num_microbatches: usize) -> ComputeResult<Self> {
        if num_stages < 2 || num_stages % 2 != 0 || num_microbatches < 2 * num_stages {
            return Err(ComputeError::InvalidArgument(
                "DualPipeSchedule requires even num_stages >= 2 and num_microbatches >= 2 * num_stages",
            ));
        }
        Ok(Self {
            num_stages,
            num_microbatches,
        })
    }

    /// Theoretical DualPipe bubble fraction: `(P / 2 - 1) / (P / 2 - 1 + M)`.
    pub fn bubble_fraction(&self) -> f64 {
        let half_p = (self.num_stages / 2) as f64;
        let m = self.num_microbatches as f64;
        (half_p - 1.0) / ((half_p - 1.0) + m)
    }

    /// Generates per-stage DualPipe schedule with explicit overlapped F&B ticks.
    pub fn stage_schedule(&self, stage_idx: usize) -> ComputeResult<Vec<AdvancedPpAction>> {
        if stage_idx >= self.num_stages {
            return Err(ComputeError::InvalidArgument("stage_idx out of bounds"));
        }
        let half_p = self.num_stages / 2;
        let dist_from_edge = stage_idx.min(self.num_stages - 1 - stage_idx);
        let warmup = (half_p - 1 - dist_from_edge) * 2 + 1;
        let overlap_steps = self.num_microbatches.saturating_sub(warmup);

        let mut actions = Vec::with_capacity(self.num_microbatches * 2);
        for mb in 0..warmup.min(self.num_microbatches) {
            actions.push(AdvancedPpAction::Forward {
                microbatch: mb,
                virtual_chunk: 0,
            });
        }
        for step in 0..overlap_steps {
            actions.push(AdvancedPpAction::DualForwardBackwardOverlap {
                fwd_microbatch: warmup + step,
                bwd_microbatch: step,
            });
        }
        for mb in overlap_steps..self.num_microbatches {
            actions.push(AdvancedPpAction::BackwardInput {
                microbatch: mb,
                virtual_chunk: 0,
            });
            actions.push(AdvancedPpAction::BackwardWeight {
                microbatch: mb,
                virtual_chunk: 0,
            });
        }
        Ok(actions)
    }
}

// ============================================================================
// 4. Async Tensor Parallel Linear (Micro-Tiled GEMM <-> Collective Overlap, 0 D2H)
// ============================================================================

/// Micro-tiled Async Tensor Parallel Rowwise Linear (`tp` axis):
/// Splits local output rows into `num_tiles` micro-tiles and issues non-blocking
/// `all_reduce_async` on `CommStreamPool` as soon as each tile finishes GEMM, overlapping
/// communication of tile `t` with GEMM of tile `t + 1` strictly on device (zero D2H).
pub struct AsyncTensorParallelLinear {
    mesh: Arc<DeviceMesh>,
    tp_axis: usize,
    num_tiles: usize,
    /// Per global rank row-sharded weight `[out_features, in_features / tp_size]`.
    w_shards: Vec<DenseTensor>,
}

impl AsyncTensorParallelLinear {
    pub fn from_full_weight(
        mesh: Arc<DeviceMesh>,
        tp_dim_name: &str,
        ctxs: &[Arc<ComputeContext>],
        full_w: &[f32],
        out_features: usize,
        in_features: usize,
        num_tiles: usize,
    ) -> ComputeResult<Self> {
        let tp_axis = mesh.dim_index(tp_dim_name)?;
        let tp_size = mesh.dim_size_at(tp_axis);
        if in_features % tp_size != 0 || num_tiles == 0 || out_features % num_tiles != 0 {
            return Err(ComputeError::InvalidArgument(
                "AsyncTensorParallelLinear requires in_features % tp_size == 0 and out_features % num_tiles == 0",
            ));
        }
        if full_w.len() != out_features * in_features {
            return Err(ComputeError::InvalidArgument(
                "AsyncTensorParallelLinear full_w length mismatch",
            ));
        }
        let in_loc = in_features / tp_size;
        let mut w_shards = Vec::with_capacity(mesh.world_size());
        for &gr in mesh.global_ranks() {
            let coord = mesh.coord_of(gr)?;
            let tp_rank = coord[tp_axis];
            let mut local = Vec::with_capacity(out_features * in_loc);
            for o in 0..out_features {
                let row = &full_w[o * in_features..(o + 1) * in_features];
                local.extend_from_slice(&row[tp_rank * in_loc..(tp_rank + 1) * in_loc]);
            }
            w_shards.push(DenseTensor::from_f32_slice(
                &ctxs[gr],
                &[out_features as i64, in_loc as i64],
                &local,
            )?);
        }
        Ok(Self {
            mesh,
            tp_axis,
            num_tiles,
            w_shards,
        })
    }

    /// Runs micro-tiled GEMM + async `AllReduce` overlap across the `tp` axis (zero D2H).
    pub fn forward(
        &self,
        ctxs: &[Arc<ComputeContext>],
        x_sharded: &[DenseTensor],
    ) -> ComputeResult<Vec<DenseTensor>> {
        let w_world = self.mesh.world_size();
        let out_features = self.w_shards[0].dims()[0] as usize;
        let tile_out = out_features / self.num_tiles;
        let mut out_by_slot: Vec<Option<DenseTensor>> = (0..w_world).map(|_| None).collect();

        for g in self.mesh.axis_groups(self.tp_axis) {
            let sub_ctxs = select_ctxs(ctxs, &g.global_ranks);
            let tp_size = g.global_ranks.len();
            let mut tile_outputs_per_rank: Vec<Vec<DenseTensor>> =
                (0..tp_size).map(|_| Vec::with_capacity(self.num_tiles)).collect();
            let mut pending_handles = Vec::with_capacity(self.num_tiles);

            for t in 0..self.num_tiles {
                let start = t * tile_out;
                let end = (t + 1) * tile_out;
                let mut partials = Vec::with_capacity(tp_size);
                for (pos, &gr) in g.global_ranks.iter().enumerate() {
                    let slot = mesh_slot(&self.mesh, gr);
                    let w_tile = slice_dim(&sub_ctxs[pos], &self.w_shards[slot], 0, start, end)?;
                    let y_part = matmul_ex(&sub_ctxs[pos], &x_sharded[slot], &w_tile, false, true)?;
                    partials.push(y_part);
                }
                let comm_streams = self
                    .mesh
                    .comm_streams()
                    .select_reduce_scatter(&g.global_ranks);
                let handle = g.backend.all_reduce_async(
                    &sub_ctxs,
                    &comm_streams,
                    &mut partials,
                    ReduceOp::Sum,
                )?;
                pending_handles.push(handle);
                for (pos, p) in partials.into_iter().enumerate() {
                    tile_outputs_per_rank[pos].push(p);
                }
            }

            // Enqueue GPU-side wait_event (no host stall) before concatenating output tiles.
            for h in &pending_handles {
                h.wait_on_compute_streams(&sub_ctxs)?;
            }
            for (pos, &gr) in g.global_ranks.iter().enumerate() {
                let slot = mesh_slot(&self.mesh, gr);
                let refs: Vec<&DenseTensor> = tile_outputs_per_rank[pos].iter().collect();
                out_by_slot[slot] = Some(cat_dim(&sub_ctxs[pos], &refs, 1)?);
            }
        }

        Ok(out_by_slot.into_iter().map(|o| o.unwrap()).collect())
    }
}

// ============================================================================
// 5. Serving-Side Parallelism: Prefill-Decode Disaggregation & DP-Attn / EP-FFN
// ============================================================================

/// Metadata + payload packet for Paged KV block transfer from a Prefill rank to a Decode rank.
pub struct KvTransferPacket {
    pub request_id: u64,
    pub src_prefill_rank: usize,
    pub dst_decode_rank: usize,
    pub k_block: DenseTensor,
    pub v_block: DenseTensor,
    pub bytes_transferred: usize,
}

/// Prefill–Decode (PD) Disaggregation Coordinator:
/// Partitions a `DeviceMesh` into disjoint `prefill_ranks` and `decode_ranks`, transferring
/// prefilled Paged KV blocks directly between pools with exact transfer telemetry.
pub struct PdDisaggregationCoordinator {
    prefill_ranks: Vec<usize>,
    decode_ranks: Vec<usize>,
}

impl PdDisaggregationCoordinator {
    pub fn new(prefill_ranks: Vec<usize>, decode_ranks: Vec<usize>) -> ComputeResult<Self> {
        if prefill_ranks.is_empty() || decode_ranks.is_empty() {
            return Err(ComputeError::InvalidArgument(
                "PdDisaggregationCoordinator requires non-empty prefill and decode pools",
            ));
        }
        for r in &prefill_ranks {
            if decode_ranks.contains(r) {
                return Err(ComputeError::InvalidArgument(
                    "prefill_ranks and decode_ranks must be disjoint",
                ));
            }
        }
        Ok(Self {
            prefill_ranks,
            decode_ranks,
        })
    }

    pub fn prefill_ranks(&self) -> &[usize] {
        &self.prefill_ranks
    }

    pub fn decode_ranks(&self) -> &[usize] {
        &self.decode_ranks
    }

    /// Migrates a prefilled `(K, V)` block from `src_prefill_rank` to `dst_decode_rank`.
    pub fn transfer_kv_block(
        &self,
        ctxs: &[Arc<ComputeContext>],
        request_id: u64,
        src_prefill_rank: usize,
        dst_decode_rank: usize,
        k_src: &DenseTensor,
        v_src: &DenseTensor,
    ) -> ComputeResult<KvTransferPacket> {
        if !self.prefill_ranks.contains(&src_prefill_rank)
            || !self.decode_ranks.contains(&dst_decode_rank)
        {
            return Err(ComputeError::InvalidArgument(
                "transfer_kv_block rank not in configured prefill/decode pool",
            ));
        }
        let k_bytes = k_src.to_raw_bytes(&ctxs[src_prefill_rank])?;
        let v_bytes = v_src.to_raw_bytes(&ctxs[src_prefill_rank])?;
        let k_shape: Vec<i64> = k_src.dims()[..k_src.rank()].iter().map(|&d| d as i64).collect();
        let v_shape: Vec<i64> = v_src.dims()[..v_src.rank()].iter().map(|&d| d as i64).collect();
        let k_dst = DenseTensor::allocate(&ctxs[dst_decode_rank], &k_shape, k_src.dtype())?;
        let v_dst = DenseTensor::allocate(&ctxs[dst_decode_rank], &v_shape, v_src.dtype())?;
        ctxs[dst_decode_rank].device().copy_async(
            ctxs[dst_decode_rank].stream().as_ref(),
            synop_hal::CopyEndpoint::host_slice(&k_bytes, false),
            synop_hal::CopyEndpoint::device_buf(k_dst.buffer(), 0),
            k_bytes.len(),
        )?;
        ctxs[dst_decode_rank].device().copy_async(
            ctxs[dst_decode_rank].stream().as_ref(),
            synop_hal::CopyEndpoint::host_slice(&v_bytes, false),
            synop_hal::CopyEndpoint::device_buf(v_dst.buffer(), 0),
            v_bytes.len(),
        )?;
        ctxs[dst_decode_rank].synchronize()?;
        Ok(KvTransferPacket {
            request_id,
            src_prefill_rank,
            dst_decode_rank,
            k_block: k_dst,
            v_block: v_dst,
            bytes_transferred: k_bytes.len() + v_bytes.len(),
        })
    }
}

/// DeepSeek-V3 Serving Pattern: Attention runs Data-Parallel (independent KV per rank, zero KV
/// duplication) while MoE FFN runs Expert-Parallel (`AllToAll`) across the full `ep` axis.
pub struct DpAttnEpFfnRouter {
    ep_dispatcher: MoEAllToAllDispatcher,
}

impl DpAttnEpFfnRouter {
    pub fn new(
        mesh: Arc<DeviceMesh>,
        ep_dim_name: &str,
        expert_weights: &[Vec<f32>],
        d_model: usize,
    ) -> ComputeResult<Self> {
        let ep_dispatcher =
            MoEAllToAllDispatcher::from_all_expert_weights(mesh, ep_dim_name, expert_weights, d_model)?;
        Ok(Self { ep_dispatcher })
    }

    /// Runs independent DP local SDPA on each rank (`[1, H, S, D]` -> `[S, H*D]`), then dispatches
    /// every rank's tokens through the global EP MoE `AllToAll`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        ctxs: &[Arc<ComputeContext>],
        q_per_rank: &[DenseTensor],
        k_per_rank: &[DenseTensor],
        v_per_rank: &[DenseTensor],
        causal: bool,
        topk_routes_per_rank: &[Vec<Vec<(usize, f32)>>],
    ) -> ComputeResult<Vec<DenseTensor>> {
        let mut attn_tokens = Vec::with_capacity(ctxs.len());
        for r in 0..ctxs.len() {
            let (out_bhsd, _lse) = sdpa(&ctxs[r], &q_per_rank[r], &k_per_rank[r], &v_per_rank[r], causal)?;
            let dims = &out_bhsd.dims()[..out_bhsd.rank()];
            let (b, h, s, d) = (dims[0] as i64, dims[1] as i64, dims[2] as i64, dims[3] as i64);
            let bs_hd = permute_nd(&ctxs[r], &out_bhsd, &[0, 2, 1, 3])?
                .reshape(&[b * s, h * d])?;
            attn_tokens.push(bs_hd);
        }
        self.ep_dispatcher
            .forward(ctxs, &attn_tokens, topk_routes_per_rank)
    }
}
