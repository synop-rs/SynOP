use std::sync::Arc;

use synop_compute::{
    activation, add, binary_broadcast, cat_dim, index_select, matmul_ex, scatter_add_dim,
    slice_dim, ActivationOp, BinaryBroadcastOp, ComputeContext, ComputeError, ComputeResult,
    DenseTensor,
};

use crate::mesh::DeviceMesh;

use super::{mesh_slot, select_ctxs};

// ============================================================================
// 3. Expert Parallel (`ep` axis): MoE All-to-All Token Dispatcher
// ============================================================================

/// Expert-Parallel MoE All-to-All Dispatcher over the `ep` mesh axis:
/// Distributes `num_experts` evenly across `ep_size` ranks (`experts_per_rank = num_experts / ep_size`),
/// routes tokens to expert-owning ranks via `all_to_all`, executes local expert projections, and
/// combines weighted outputs back to originating ranks via reverse `all_to_all`.
pub struct MoEAllToAllDispatcher {
    mesh: Arc<DeviceMesh>,
    ep_axis: usize,
    num_experts: usize,
    experts_per_rank: usize,
    hidden_dim: usize,
    /// `local_expert_weights[rank_slot][local_e]` = linear matrix `[hidden_dim, hidden_dim]`.
    local_expert_weights: Vec<Vec<Vec<f32>>>,
}

impl MoEAllToAllDispatcher {
    pub fn from_all_expert_weights(
        mesh: Arc<DeviceMesh>,
        ep_dim_name: &str,
        expert_weights: &[Vec<f32>],
        hidden_dim: usize,
    ) -> ComputeResult<Self> {
        let ep_axis = mesh.dim_index(ep_dim_name)?;
        let ep_size = mesh.dim_size_at(ep_axis);
        let num_experts = expert_weights.len();
        if num_experts == 0 || num_experts % ep_size != 0 {
            return Err(ComputeError::InvalidArgument(
                "MoEAllToAllDispatcher requires num_experts divisible by ep_size",
            ));
        }
        let experts_per_rank = num_experts / ep_size;
        let mut local_expert_weights = Vec::with_capacity(mesh.world_size());
        for &gr in mesh.global_ranks() {
            let ep_rank = mesh.coord_of(gr)?[ep_axis];
            let start = ep_rank * experts_per_rank;
            local_expert_weights.push(expert_weights[start..start + experts_per_rank].to_vec());
        }
        Ok(Self {
            mesh,
            ep_axis,
            num_experts,
            experts_per_rank,
            hidden_dim,
            local_expert_weights,
        })
    }

    /// Runs Top-K Expert-Parallel dispatch + local expert compute + combine.
    /// - `tokens_per_rank[slot]`: `[T_local, hidden_dim]`
    /// - `topk_indices_per_rank[slot]`: length `T_local`, each `Vec<(expert_id, gate_weight)>`
    pub fn forward(
        &self,
        ctxs: &[Arc<ComputeContext>],
        tokens_per_rank: &[DenseTensor],
        topk_routes_per_rank: &[Vec<Vec<(usize, f32)>>],
    ) -> ComputeResult<Vec<DenseTensor>> {
        let w_world = self.mesh.world_size();
        let ep_size = self.mesh.dim_size_at(self.ep_axis);
        let h = self.hidden_dim;
        let t_local = tokens_per_rank[0].dims()[0];
        let mut out_by_slot: Vec<Option<DenseTensor>> = (0..w_world).map(|_| None).collect();

        for g in self.mesh.axis_groups(self.ep_axis) {
            let sub_ctxs = select_ctxs(ctxs, &g.global_ranks);

            // Fixed-capacity AllToAll slot count per (src_rank, dst_rank) pair.
            let mut max_cap = 1usize;
            for &gr in &g.global_ranks {
                let slot = mesh_slot(&self.mesh, gr);
                let mut per_dst = vec![0usize; ep_size];
                for routes in &topk_routes_per_rank[slot] {
                    for &(e_id, _) in routes {
                        if e_id >= self.num_experts {
                            return Err(ComputeError::InvalidArgument("expert_id out of bounds"));
                        }
                        per_dst[e_id / self.experts_per_rank] += 1;
                    }
                }
                for c in per_dst {
                    max_cap = max_cap.max(c);
                }
            }

            // Zero-D2H device-resident AllToAll dispatch/expert/combine:
            // Packet layout is pure hidden `[ep_size * max_cap, h]` (saves 2 floats/pkt vs host packing).
            let total_pkts = ep_size * max_cap;
            let flat_len = (total_pkts * h) as i64;
            let mut send_bufs = Vec::with_capacity(ep_size);
            let mut recv_bufs = Vec::with_capacity(ep_size);
            // `recv_expert_ids[dst_pos][src_pos * max_cap + pkt_i] = Some(local_e)`
            let mut recv_expert_ids: Vec<Vec<Option<usize>>> =
                (0..ep_size).map(|_| vec![None; total_pkts]).collect();
            // Per source rank: destination token row (`t_local` = dummy zero sink) and gate weight for each packet.
            let mut combine_tok_idx: Vec<Vec<u32>> = Vec::with_capacity(ep_size);
            let mut combine_gates: Vec<Vec<f32>> = Vec::with_capacity(ep_size);

            for (src_pos, &gr) in g.global_ranks.iter().enumerate() {
                let slot = mesh_slot(&self.mesh, gr);
                let mut gather_idx = vec![t_local as u32; total_pkts];
                let mut dst_tok_idx = vec![t_local as u32; total_pkts];
                let mut gates = vec![0.0f32; total_pkts];
                let mut dst_cursor = vec![0usize; ep_size];

                for (t_idx, routes) in topk_routes_per_rank[slot].iter().enumerate() {
                    for &(e_id, gate) in routes {
                        let dst_r = e_id / self.experts_per_rank;
                        let local_e = e_id % self.experts_per_rank;
                        let pkt_i = dst_cursor[dst_r];
                        dst_cursor[dst_r] += 1;
                        let send_slot = dst_r * max_cap + pkt_i;
                        gather_idx[send_slot] = t_idx as u32;
                        dst_tok_idx[send_slot] = t_idx as u32;
                        gates[send_slot] = gate;
                        recv_expert_ids[dst_r][src_pos * max_cap + pkt_i] = Some(local_e);
                    }
                }
                combine_tok_idx.push(dst_tok_idx);
                combine_gates.push(gates);

                let dtype = tokens_per_rank[slot].dtype();
                let zero_row = DenseTensor::zeros(&ctxs[gr], &[1, h as i64], dtype)?;
                let tok_plus_zero = cat_dim(&ctxs[gr], &[&tokens_per_rank[slot], &zero_row], 0)?;
                let idx_t = DenseTensor::from_slice(&ctxs[gr], &[total_pkts as i64], &gather_idx)?;
                let packed = index_select(&ctxs[gr], &tok_plus_zero, 0, &idx_t)?.reshape(&[flat_len])?;
                send_bufs.push(packed);
                recv_bufs.push(DenseTensor::allocate(&ctxs[gr], &[flat_len], dtype)?);
            }

            // 1. AllToAll Dispatch (device-resident)
            g.backend.all_to_all(&sub_ctxs, &send_bufs, &mut recv_bufs)?;

            // 2. Local Expert Compute strictly on device (`index_select` -> `matmul_ex` -> `ReLU` -> `scatter_add_dim`)
            let mut ret_send = Vec::with_capacity(ep_size);
            let mut ret_recv = Vec::with_capacity(ep_size);
            for (pos, &gr) in g.global_ranks.iter().enumerate() {
                let slot = mesh_slot(&self.mesh, gr);
                let recv_2d = recv_bufs[pos].reshape(&[total_pkts as i64, h as i64])?;
                let local_w = &self.local_expert_weights[slot];
                let mut acc_out = DenseTensor::zeros_f32(&sub_ctxs[pos], &[total_pkts as i64, h as i64])?;

                for (local_e, w_slice) in local_w.iter().take(self.experts_per_rank).enumerate() {
                    let pkt_ids: Vec<u32> = recv_expert_ids[pos]
                        .iter()
                        .enumerate()
                        .filter_map(|(i, &e)| if e == Some(local_e) { Some(i as u32) } else { None })
                        .collect();
                    if pkt_ids.is_empty() {
                        continue;
                    }
                    let id_t = DenseTensor::from_slice(&sub_ctxs[pos], &[pkt_ids.len() as i64], &pkt_ids)?;
                    let x_e = index_select(&sub_ctxs[pos], &recv_2d, 0, &id_t)?;
                    let w_e = DenseTensor::from_f32_slice(
                        &sub_ctxs[pos],
                        &[h as i64, h as i64],
                        w_slice,
                    )?;
                    let y_lin = matmul_ex(&sub_ctxs[pos], &x_e, &w_e, false, true)?;
                    let y_act = activation(&sub_ctxs[pos], &y_lin, ActivationOp::Relu)?;
                    let mut id_2d_vec = Vec::with_capacity(pkt_ids.len() * h);
                    for &pid in &pkt_ids {
                        for _ in 0..h {
                            id_2d_vec.push(pid);
                        }
                    }
                    let id_2d = DenseTensor::from_slice(
                        &sub_ctxs[pos],
                        &[pkt_ids.len() as i64, h as i64],
                        &id_2d_vec,
                    )?;
                    let scattered = scatter_add_dim(
                        &sub_ctxs[pos],
                        &[total_pkts as i64, h as i64],
                        0,
                        &id_2d,
                        &y_act,
                    )?;
                    acc_out = add(&sub_ctxs[pos], &acc_out, &scattered)?;
                }

                ret_send.push(acc_out.reshape(&[flat_len])?);
                ret_recv.push(DenseTensor::allocate(&sub_ctxs[pos], &[flat_len], acc_out.dtype())?);
            }

            // 3. Reverse AllToAll Combine (device-resident)
            g.backend.all_to_all(&sub_ctxs, &ret_send, &mut ret_recv)?;

            // 4. Weighted Top-K Reduction strictly on device (0 D2H!)
            for (pos, &gr) in g.global_ranks.iter().enumerate() {
                let recv_2d = ret_recv[pos].reshape(&[total_pkts as i64, h as i64])?;
                let gate_t = DenseTensor::from_f32_slice(
                    &sub_ctxs[pos],
                    &[total_pkts as i64, 1],
                    &combine_gates[pos],
                )?;
                let weighted = binary_broadcast(&sub_ctxs[pos], &recv_2d, &gate_t, BinaryBroadcastOp::Mul)?;
                let mut idx_2d_vec = Vec::with_capacity(total_pkts * h);
                for &tid in &combine_tok_idx[pos] {
                    for _ in 0..h {
                        idx_2d_vec.push(tid);
                    }
                }
                let idx_2d = DenseTensor::from_slice(
                    &sub_ctxs[pos],
                    &[total_pkts as i64, h as i64],
                    &idx_2d_vec,
                )?;
                let combined_plus_sink = scatter_add_dim(
                    &sub_ctxs[pos],
                    &[(t_local + 1) as i64, h as i64],
                    0,
                    &idx_2d,
                    &weighted,
                )?;
                let combined = slice_dim(&sub_ctxs[pos], &combined_plus_sink, 0, 0, t_local)?;
                let slot = mesh_slot(&self.mesh, gr);
                out_by_slot[slot] = Some(combined);
            }
        }

        out_by_slot
            .into_iter()
            .map(|o| {
                o.ok_or(ComputeError::InvalidArgument(
                    "MoEAllToAllDispatcher missing output slot",
                ))
            })
            .collect()
    }
}

// ============================================================================
// 5. Latent MoE Expert Parallel (`ep` axis): Compress -> AllToAll -> Experts -> AllToAll -> Expand
// ============================================================================

/// Communication savings telemetry for [`LatentMoEAllToAllDispatcher`].
#[derive(Debug, Clone, Copy)]
pub struct LatentEpCommStats {
    pub d_model: usize,
    pub d_latent: usize,
    /// Payload bytes transferred per rank in standard (uncompressed) EP `All-to-All`.
    pub standard_payload_bytes_per_rank: usize,
    /// Actual payload bytes transferred per rank in Latent EP `All-to-All`.
    pub latent_payload_bytes_per_rank: usize,
    pub compression_ratio: f32,
}

/// NVIDIA Nemotron / Latent MoE Expert-Parallel Dispatcher over the `ep` mesh axis:
/// Runs `W_down` (`D -> d_latent`) on GPU BEFORE `All-to-All` dispatch, executes local experts in
/// `d_latent` space, and runs `W_up` (`d_latent -> D`) on GPU AFTER `All-to-All` combine — slashing
/// cross-GPU `All-to-All` token payload traffic by `d_model / d_latent` (e.g., 4x)!
pub struct LatentMoEAllToAllDispatcher {
    mesh: Arc<DeviceMesh>,
    d_model: usize,
    d_latent: usize,
    /// Per global rank down-projection `[d_latent, d_model]`.
    w_down_per_rank: Vec<DenseTensor>,
    /// Per global rank up-projection `[d_model, d_latent]`.
    w_up_per_rank: Vec<DenseTensor>,
    inner_ep: MoEAllToAllDispatcher,
}

impl LatentMoEAllToAllDispatcher {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        mesh: Arc<DeviceMesh>,
        ep_dim_name: &str,
        ctxs: &[Arc<ComputeContext>],
        d_model: usize,
        d_latent: usize,
        w_down: &[f32],
        w_up: &[f32],
        latent_expert_weights: &[Vec<f32>],
    ) -> ComputeResult<Self> {
        if d_latent == 0 || d_latent > d_model {
            return Err(ComputeError::InvalidArgument(
                "LatentMoEAllToAllDispatcher requires 0 < d_latent <= d_model",
            ));
        }
        if w_down.len() != d_latent * d_model || w_up.len() != d_model * d_latent {
            return Err(ComputeError::InvalidArgument(
                "LatentMoEAllToAllDispatcher w_down/w_up shape mismatch",
            ));
        }
        let mut w_down_per_rank = Vec::with_capacity(mesh.world_size());
        let mut w_up_per_rank = Vec::with_capacity(mesh.world_size());
        for &gr in mesh.global_ranks() {
            w_down_per_rank.push(DenseTensor::from_f32_slice(
                &ctxs[gr],
                &[d_latent as i64, d_model as i64],
                w_down,
            )?);
            w_up_per_rank.push(DenseTensor::from_f32_slice(
                &ctxs[gr],
                &[d_model as i64, d_latent as i64],
                w_up,
            )?);
        }
        let inner_ep = MoEAllToAllDispatcher::from_all_expert_weights(
            Arc::clone(&mesh),
            ep_dim_name,
            latent_expert_weights,
            d_latent,
        )?;
        Ok(Self {
            mesh,
            d_model,
            d_latent,
            w_down_per_rank,
            w_up_per_rank,
            inner_ep,
        })
    }

    /// Runs GPU `W_down` -> 4-GPU NCCL `All-to-All` in `d_latent` -> Local Experts -> `All-to-All` -> GPU `W_up`.
    pub fn forward(
        &self,
        ctxs: &[Arc<ComputeContext>],
        tokens_per_rank: &[DenseTensor],
        topk_routes_per_rank: &[Vec<Vec<(usize, f32)>>],
    ) -> ComputeResult<(Vec<DenseTensor>, LatentEpCommStats)> {
        let w = self.mesh.world_size();
        let mut z_tokens = Vec::with_capacity(w);
        for (slot, &gr) in self.mesh.global_ranks().iter().enumerate() {
            z_tokens.push(matmul_ex(
                &ctxs[gr],
                &tokens_per_rank[slot],
                &self.w_down_per_rank[slot],
                false,
                true,
            )?);
        }

        let z_out = self
            .inner_ep
            .forward(ctxs, &z_tokens, topk_routes_per_rank)?;

        let mut y_out = Vec::with_capacity(w);
        for (slot, &gr) in self.mesh.global_ranks().iter().enumerate() {
            y_out.push(matmul_ex(
                &ctxs[gr],
                &z_out[slot],
                &self.w_up_per_rank[slot],
                false,
                true,
            )?);
        }

        let total_routed_per_rank: usize = topk_routes_per_rank[0].iter().map(|r| r.len()).sum();
        let stats = LatentEpCommStats {
            d_model: self.d_model,
            d_latent: self.d_latent,
            standard_payload_bytes_per_rank: total_routed_per_rank * self.d_model * 4 * 2,
            latent_payload_bytes_per_rank: total_routed_per_rank * self.d_latent * 4 * 2,
            compression_ratio: self.d_model as f32 / self.d_latent as f32,
        };
        Ok((y_out, stats))
    }
}
