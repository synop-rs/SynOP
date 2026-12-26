use std::sync::Arc;
use std::time::Instant;

use synop_compute::{add, ComputeContext, ComputeError, ComputeResult, DenseTensor};
use synop_dtype::ScalarDType;

use crate::backend::{clone_device_tensor, CommWorkHandle, ReduceOp};

use super::model::FullyShardedModel;
use super::state::{mesh_slot, pad_and_cast_grad_device, UnshardedUnitHandle};
use super::unit::{
    CpuOffloadPolicy, Fsdp2StepTelemetry, ReshardAfterForwardPolicy, UnitSavedCtx,
};

impl FullyShardedModel {
    /// Executes a complete device-resident FSDP2 / 2D HSDP forward + backward pass (and optional
    /// sharded AdamW step) across all ranks with zero-host-stall async overlap!
    #[allow(clippy::too_many_arguments)]
    pub fn forward_backward_step<F>(
        &mut self,
        ctxs: &[Arc<ComputeContext>],
        rank_inputs: &[DenseTensor],
        loss_grad_fn: F,
        no_sync: bool,
        step_optimizer: bool,
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        weight_decay: f32,
    ) -> ComputeResult<(Vec<DenseTensor>, Fsdp2StepTelemetry)>
    where
        F: Fn(usize, &DenseTensor) -> ComputeResult<DenseTensor>,
    {
        if !self.finalized {
            return Err(ComputeError::InvalidArgument(
                "call FullyShardedModel::finalize_root() before forward_backward_step",
            ));
        }
        let t_start = Instant::now();
        let w = self.mesh.world_size();
        if rank_inputs.len() != w {
            return Err(ComputeError::InvalidArgument(
                "rank_inputs length must equal mesh.world_size()",
            ));
        }
        let n_units = self.units.len();
        let any_cpu_offload = self
            .units
            .iter()
            .any(|u| !matches!(u.cfg.offload_policy, CpuOffloadPolicy::Disabled));
        let mut telemetry = Fsdp2StepTelemetry {
            permanent_device_bytes_per_rank: self.permanent_device_bytes_per_rank(),
            permanent_host_offload_bytes_per_rank: self.permanent_host_offload_bytes_per_rank(),
            device_resident_zero_host_copy: !any_cpu_offload,
            ..Default::default()
        };
        let mut cur_unsharded_bytes = 0usize;

        // ====================================================================
        // 1. FORWARD PASS WITH NEXT-UNIT ASYNC ALLGATHER PREFETCH (D2D ZERO-STALL)
        // ====================================================================
        let mut cur_acts: Vec<DenseTensor> = Vec::with_capacity(w);
        for (slot, &gr) in self.mesh.global_ranks().iter().enumerate() {
            cur_acts.push(clone_device_tensor(&ctxs[gr], &rank_inputs[slot])?);
        }

        let mut saved_per_unit: Vec<Vec<UnitSavedCtx>> = Vec::with_capacity(n_units);
        let mut prefetched_fwd: Vec<Option<UnshardedUnitHandle>> =
            (0..n_units).map(|_| None).collect();

        // Prime initial unit AllGather.
        let first_h = self.all_gather_unit_async(ctxs, 0, &mut telemetry)?;
        cur_unsharded_bytes += first_h.unsharded_bytes_per_rank;
        telemetry.peak_unsharded_bytes_per_rank =
            telemetry.peak_unsharded_bytes_per_rank.max(cur_unsharded_bytes);
        prefetched_fwd[0] = Some(first_h);

        for u_idx in 0..n_units {
            // Issue look-ahead prefetch BEFORE running current unit's compute!
            let prefetch_depth = self.units[u_idx].cfg.prefetch_depth;
            if prefetch_depth > 0 {
                let end = (u_idx + 1 + prefetch_depth).min(n_units);
                for (offset, slot) in prefetched_fwd[(u_idx + 1)..end].iter_mut().enumerate() {
                    let next_idx = u_idx + 1 + offset;
                    if slot.is_none() {
                        let next_h = self.all_gather_unit_async(ctxs, next_idx, &mut telemetry)?;
                        cur_unsharded_bytes += next_h.unsharded_bytes_per_rank;
                        telemetry.peak_unsharded_bytes_per_rank =
                            telemetry.peak_unsharded_bytes_per_rank.max(cur_unsharded_bytes);
                        telemetry.forward_prefetched_units += 1;
                        *slot = Some(next_h);
                    }
                }
            }

            let handle = if let Some(pref) = prefetched_fwd[u_idx].take() {
                pref
            } else {
                let h = self.all_gather_unit_async(ctxs, u_idx, &mut telemetry)?;
                cur_unsharded_bytes += h.unsharded_bytes_per_rank;
                telemetry.peak_unsharded_bytes_per_rank =
                    telemetry.peak_unsharded_bytes_per_rank.max(cur_unsharded_bytes);
                h
            };
            // Device-side stream wait (zero host CPU stall!).
            handle.wait_on_compute(ctxs, &self.mesh, self.shard_axis)?;

            let mut next_acts = Vec::with_capacity(w);
            let mut unit_saved = Vec::with_capacity(w);
            for (slot, &gr) in self.mesh.global_ranks().iter().enumerate() {
                let (out_t, saved) = self.units[u_idx].unit.forward_with_params(
                    &ctxs[gr],
                    &cur_acts[slot],
                    &handle.params_by_rank[slot],
                )?;
                let final_out = if let Some(out_dt) = self.units[u_idx].cfg.mp_policy.output_dtype {
                    if out_t.dtype() != out_dt {
                        out_t.cast(&ctxs[gr], out_dt)?
                    } else {
                        out_t
                    }
                } else {
                    out_t
                };
                next_acts.push(final_out);
                unit_saved.push(saved);
            }
            cur_acts = next_acts;
            saved_per_unit.push(unit_saved);

            // Apply `reshard_after_forward` policy (ZeRO-3 frees immediately, ZeRO-2 retains).
            match self.units[u_idx].cfg.reshard_after_forward {
                ReshardAfterForwardPolicy::Always => {
                    cur_unsharded_bytes =
                        cur_unsharded_bytes.saturating_sub(handle.unsharded_bytes_per_rank);
                    drop(handle);
                }
                ReshardAfterForwardPolicy::Never => {
                    self.units[u_idx].retained_unsharded = Some(handle);
                }
            }
        }

        let outputs = cur_acts;

        // ====================================================================
        // 2. BACKWARD PASS WITH PREV-UNIT PREFETCH + OVERLAPPED D2D REDUCESCATTER
        // ====================================================================
        let mut cur_grads = Vec::with_capacity(w);
        for (slot, out_t) in outputs.iter().enumerate() {
            cur_grads.push(loss_grad_fn(slot, out_t)?);
        }

        let mut prefetched_bwd: Vec<Option<UnshardedUnitHandle>> =
            (0..n_units).map(|_| None).collect();
        let mut pending_rs_handles: Vec<(Vec<Arc<ComputeContext>>, CommWorkHandle)> = Vec::new();
        let mut rs_outputs_by_unit: Vec<Vec<Vec<DenseTensor>>> =
            (0..n_units).map(|_| Vec::new()).collect();

        // Prime last unit for backward if it was resharded after forward.
        let last_idx = n_units - 1;
        if self.units[last_idx].retained_unsharded.is_none() {
            let h = self.all_gather_unit_async(ctxs, last_idx, &mut telemetry)?;
            cur_unsharded_bytes += h.unsharded_bytes_per_rank;
            telemetry.peak_unsharded_bytes_per_rank =
                telemetry.peak_unsharded_bytes_per_rank.max(cur_unsharded_bytes);
            prefetched_bwd[last_idx] = Some(h);
        }

        for u_idx in (0..n_units).rev() {
            // Prefetch previous unit (`u_idx - 1`) before backward compute of `u_idx`!
            if u_idx > 0 && self.units[u_idx].cfg.prefetch_depth > 0 {
                let prev = u_idx - 1;
                if self.units[prev].retained_unsharded.is_none() && prefetched_bwd[prev].is_none() {
                    let h = self.all_gather_unit_async(ctxs, prev, &mut telemetry)?;
                    cur_unsharded_bytes += h.unsharded_bytes_per_rank;
                    telemetry.peak_unsharded_bytes_per_rank =
                        telemetry.peak_unsharded_bytes_per_rank.max(cur_unsharded_bytes);
                    telemetry.backward_prefetched_units += 1;
                    prefetched_bwd[prev] = Some(h);
                }
            }

            let handle = if let Some(retained) = self.units[u_idx].retained_unsharded.take() {
                telemetry.backward_all_gathers_skipped_zero2 += 1;
                retained
            } else if let Some(pref) = prefetched_bwd[u_idx].take() {
                pref
            } else {
                let h = self.all_gather_unit_async(ctxs, u_idx, &mut telemetry)?;
                cur_unsharded_bytes += h.unsharded_bytes_per_rank;
                telemetry.peak_unsharded_bytes_per_rank =
                    telemetry.peak_unsharded_bytes_per_rank.max(cur_unsharded_bytes);
                h
            };
            handle.wait_on_compute(ctxs, &self.mesh, self.shard_axis)?;

            // Run unit backward across all ranks (100% on-device!).
            let n_params = self.units[u_idx].params.len();
            let mut next_grads = Vec::with_capacity(w);
            let mut param_grads_by_param: Vec<Vec<DenseTensor>> =
                (0..n_params).map(|_| Vec::with_capacity(w)).collect();

            for (slot, &gr) in self.mesh.global_ranks().iter().enumerate() {
                let (dx, pgrads) = self.units[u_idx].unit.backward_with_params(
                    &ctxs[gr],
                    &cur_grads[slot],
                    &handle.params_by_rank[slot],
                    &saved_per_unit[u_idx][slot],
                )?;
                next_grads.push(dx);
                for (p_idx, g) in pgrads.into_iter().enumerate() {
                    param_grads_by_param[p_idx].push(g);
                }
            }
            cur_grads = next_grads;

            // Immediately free unsharded params after unit backward!
            cur_unsharded_bytes =
                cur_unsharded_bytes.saturating_sub(handle.unsharded_bytes_per_rank);
            drop(handle);

            // Launch overlapped `ReduceScatter(Avg)` on dedicated `reduce_scatter_streams` (ZERO HOST STALL!).
            let reduce_dt = self.units[u_idx].cfg.mp_policy.reduce_dtype;
            let shard_groups = self.mesh.axis_groups(self.shard_axis);
            let shard_size = self.mesh.dim_size_at(self.shard_axis);

            let mut rs_outputs_per_param: Vec<Vec<Option<DenseTensor>>> =
                (0..n_params).map(|_| (0..w).map(|_| None).collect()).collect();

            for g in shard_groups {
                let sub_ctxs: Vec<Arc<ComputeContext>> =
                    g.global_ranks.iter().map(|&r| Arc::clone(&ctxs[r])).collect();
                let sub_streams = self
                    .mesh
                    .comm_streams()
                    .select_reduce_scatter(&g.global_ranks);

                if self.units[u_idx].cfg.coalesce_reduce_scatter && n_params > 1 {
                    let mut sub_full_grads: Vec<Vec<DenseTensor>> = Vec::with_capacity(n_params);
                    let mut sub_out_shards: Vec<Vec<DenseTensor>> = Vec::with_capacity(n_params);
                    for (p_idx, p) in self.units[u_idx].params.iter().enumerate() {
                        let mut fg = Vec::with_capacity(shard_size);
                        let mut os = Vec::with_capacity(shard_size);
                        for &gr in &g.global_ranks {
                            let slot = mesh_slot(&self.mesh, gr);
                            fg.push(pad_and_cast_grad_device(
                                &ctxs[gr],
                                &param_grads_by_param[p_idx][slot],
                                p.padded_numel,
                                reduce_dt,
                            )?);
                            os.push(DenseTensor::allocate(
                                &ctxs[gr],
                                &[p.shard_numel as i64],
                                reduce_dt,
                            )?);
                        }
                        sub_full_grads.push(fg);
                        sub_out_shards.push(os);
                    }
                    let refs: Vec<&[DenseTensor]> =
                        sub_full_grads.iter().map(|v| v.as_slice()).collect();
                    let mut h = g.backend.reduce_scatter_coalesced(
                        &sub_ctxs,
                        &sub_streams,
                        &refs,
                        &mut sub_out_shards,
                        ReduceOp::Avg,
                    )?;
                    // Keep `sub_full_grads` alive while async `reduce_scatter_coalesced` executes!
                    let mut ka = Vec::new();
                    for v in sub_full_grads {
                        ka.extend(v);
                    }
                    h = h.with_staging_buffers(ka);
                    telemetry.reduce_scatter_launches += 1;
                    telemetry.coalesced_rs_buckets += 1;
                    if u_idx > 0 {
                        telemetry.overlapped_reduce_scatters += 1;
                    }
                    pending_rs_handles.push((sub_ctxs, h));

                    for (p_idx, mut os_vec) in sub_out_shards.into_iter().enumerate() {
                        for (pos, &gr) in g.global_ranks.iter().enumerate().rev() {
                            let slot = mesh_slot(&self.mesh, gr);
                            rs_outputs_per_param[p_idx][slot] = Some(os_vec.swap_remove(pos));
                        }
                    }
                } else {
                    for (p_idx, p) in self.units[u_idx].params.iter().enumerate() {
                        let mut fg = Vec::with_capacity(shard_size);
                        let mut os = Vec::with_capacity(shard_size);
                        for &gr in &g.global_ranks {
                            let slot = mesh_slot(&self.mesh, gr);
                            fg.push(pad_and_cast_grad_device(
                                &ctxs[gr],
                                &param_grads_by_param[p_idx][slot],
                                p.padded_numel,
                                reduce_dt,
                            )?);
                            os.push(DenseTensor::allocate(
                                &ctxs[gr],
                                &[p.shard_numel as i64],
                                reduce_dt,
                            )?);
                        }
                        let h = g
                            .backend
                            .reduce_scatter_async(
                                &sub_ctxs,
                                &sub_streams,
                                &fg,
                                &mut os,
                                ReduceOp::Avg,
                            )?
                            .with_staging_buffers(fg);
                        telemetry.reduce_scatter_launches += 1;
                        if u_idx > 0 {
                            telemetry.overlapped_reduce_scatters += 1;
                        }
                        pending_rs_handles.push((sub_ctxs.clone(), h));

                        for (pos, &gr) in g.global_ranks.iter().enumerate().rev() {
                            let slot = mesh_slot(&self.mesh, gr);
                            rs_outputs_per_param[p_idx][slot] = Some(os.swap_remove(pos));
                        }
                    }
                }
            }

            rs_outputs_by_unit[u_idx] = rs_outputs_per_param
                .into_iter()
                .map(|row| {
                    row.into_iter()
                        .map(|o| {
                            o.ok_or(ComputeError::InvalidArgument(
                                "FSDP2 reduce_scatter missing gradient slot",
                            ))
                        })
                        .collect::<ComputeResult<Vec<_>>>()
                })
                .collect::<ComputeResult<Vec<_>>>()?;
        }

        // Wait on compute streams for all overlapped ReduceScatters (GPU-side event wait, no host stall!).
        for (sub_ctxs, h) in &pending_rs_handles {
            h.wait_on_compute_streams(sub_ctxs)?;
        }

        // Cast reduced grad shards to FP32 on-device and accumulate when `no_sync = true`.
        let mut unit_sharded_grads_f32: Vec<Vec<Vec<DenseTensor>>> = Vec::with_capacity(n_units);
        for u_idx in 0..n_units {
            let n_params = self.units[u_idx].params.len();
            let mut per_param = Vec::with_capacity(n_params);
            for (p_idx, p) in self.units[u_idx].params.iter_mut().enumerate() {
                let mut rank_f32 = Vec::with_capacity(w);
                for (slot, &gr) in self.mesh.global_ranks().iter().enumerate() {
                    let g_t = &rs_outputs_by_unit[u_idx][p_idx][slot];
                    let f32_t = if g_t.dtype() == ScalarDType::F32 {
                        clone_device_tensor(&ctxs[gr], g_t)?
                    } else {
                        g_t.cast(&ctxs[gr], ScalarDType::F32)?
                    };
                    rank_f32.push(f32_t);
                }
                if let Some(acc) = p.accum_grad_device.as_mut() {
                    for (slot, &gr) in self.mesh.global_ranks().iter().enumerate() {
                        acc[slot] = add(&ctxs[gr], &acc[slot], &rank_f32[slot])?;
                        rank_f32[slot] = clone_device_tensor(&ctxs[gr], &acc[slot])?;
                    }
                } else if no_sync {
                    let mut cloned = Vec::with_capacity(w);
                    for (slot, &gr) in self.mesh.global_ranks().iter().enumerate() {
                        cloned.push(clone_device_tensor(&ctxs[gr], &rank_f32[slot])?);
                    }
                    p.accum_grad_device = Some(cloned);
                }
                per_param.push(rank_f32);
            }
            unit_sharded_grads_f32.push(per_param);
        }
        // Safe to drop staging handles now that compute streams have consumed/copied reduced shards.
        for (sub_ctxs, h) in pending_rs_handles {
            h.synchronize_host(&sub_ctxs)?;
        }

        // ====================================================================
        // 3. 2D HSDP: REPLICATE-AXIS ALLREDUCE(AVG) ON-DEVICE (skipped when `no_sync`)
        // ====================================================================
        if !no_sync {
            if let Some(rep_axis) = self.replicate_axis {
                let rep_groups = self.mesh.axis_groups(rep_axis);
                for u_idx in 0..n_units {
                    let reduce_dt = self.units[u_idx].cfg.mp_policy.reduce_dtype;
                    let n_params = self.units[u_idx].params.len();
                    for p_idx in 0..n_params {
                        for g in rep_groups {
                            let sub_ctxs: Vec<Arc<ComputeContext>> =
                                g.global_ranks.iter().map(|&r| Arc::clone(&ctxs[r])).collect();
                            let sub_streams = self
                                .mesh
                                .comm_streams()
                                .select_reduce_scatter(&g.global_ranks);
                            let mut sub_tensors = Vec::with_capacity(g.global_ranks.len());
                            for &gr in &g.global_ranks {
                                let slot = mesh_slot(&self.mesh, gr);
                                let f32_t = &unit_sharded_grads_f32[u_idx][p_idx][slot];
                                if reduce_dt == ScalarDType::F32 {
                                    sub_tensors.push(clone_device_tensor(&ctxs[gr], f32_t)?);
                                } else {
                                    sub_tensors.push(f32_t.cast(&ctxs[gr], reduce_dt)?);
                                }
                            }
                            let h = g.backend.all_reduce_async(
                                &sub_ctxs,
                                &sub_streams,
                                &mut sub_tensors,
                                ReduceOp::Avg,
                            )?;
                            h.wait_on_compute_streams(&sub_ctxs)?;
                            telemetry.hsdp_all_reduce_launches += 1;

                            for (pos, &gr) in g.global_ranks.iter().enumerate() {
                                let slot = mesh_slot(&self.mesh, gr);
                                let out_f32 = if sub_tensors[pos].dtype() == ScalarDType::F32 {
                                    clone_device_tensor(&ctxs[gr], &sub_tensors[pos])?
                                } else {
                                    sub_tensors[pos].cast(&ctxs[gr], ScalarDType::F32)?
                                };
                                unit_sharded_grads_f32[u_idx][p_idx][slot] = out_f32;
                            }
                            h.synchronize_host(&sub_ctxs)?;
                        }
                        self.units[u_idx].params[p_idx].accum_grad_device = None;
                    }
                }
            } else {
                for u in &mut self.units {
                    for p in &mut u.params {
                        p.accum_grad_device = None;
                    }
                }
            }
        }

        // ====================================================================
        // 4. SHARDED ADAMW OPTIMIZER STEP (100% ON-DEVICE FOR `Disabled` OFFLOAD!)
        // ====================================================================
        if step_optimizer && !no_sync {
            self.step_count += 1;
            let step = self.step_count;
            for u_idx in 0..n_units {
                for p_idx in 0..self.units[u_idx].params.len() {
                    self.units[u_idx].params[p_idx].apply_adamw_on_shards(
                        ctxs,
                        &self.mesh,
                        &unit_sharded_grads_f32[u_idx][p_idx],
                        lr,
                        beta1,
                        beta2,
                        eps,
                        weight_decay,
                        step,
                    )?;
                }
            }
        }

        for &gr in self.mesh.global_ranks() {
            ctxs[gr].synchronize()?;
        }
        telemetry.step_elapsed_ms = t_start.elapsed().as_secs_f64() * 1000.0;
        self.last_telemetry = telemetry.clone();
        Ok((outputs, telemetry))
    }
}
