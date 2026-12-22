use std::sync::Arc;

use synop_compute::{
    cat_dim, matmul_ex, permute_nd, sdpa, slice_dim, ComputeContext, ComputeError,
    ComputeResult, DenseTensor,
};

use crate::backend::ReduceOp;
use crate::mesh::DeviceMesh;
use crate::parallel::MoEAllToAllDispatcher;

use super::{mesh_slot, select_ctxs};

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
