use std::sync::Arc;

use synop_compute::{ComputeContext, ComputeError, ComputeResult, DenseTensor};

use crate::backend::{clone_device_tensor, CommWorkHandle};
use crate::mesh::DeviceMesh;

use super::state::{
    mesh_slot, trim_and_shape_on_stream, Fsdp2ParamState, Fsdp2UnitState, ShardStorage,
    UnshardedUnitHandle,
};
use super::unit::{Fsdp2StepTelemetry, FullyShardConfig, ShardableUnit};

/// Root FSDP2 / 2D HSDP container managing a chain of [`fully_shard`]-wrapped units with automatic
/// forward/backward async prefetch, D2D coalesced collectives, ZeRO-3/ZeRO-2 resharding, CPU offload,
/// and 2D HSDP (`shard` ReduceScatter + `replicate` AllReduce).
pub struct FullyShardedModel {
    pub(super) mesh: Arc<DeviceMesh>,
    pub(super) shard_axis: usize,
    pub(super) replicate_axis: Option<usize>,
    root_cfg: FullyShardConfig,
    pub(super) units: Vec<Fsdp2UnitState>,
    pub(super) finalized: bool,
    pub(super) step_count: u32,
    pub(super) last_telemetry: Fsdp2StepTelemetry,
}

impl FullyShardedModel {
    /// Creates an empty FSDP2/HSDP root container bound to a 1D (`[shard]`) or 2D (`[replicate, shard]`)
    /// [`DeviceMesh`].
    pub fn new(mesh: Arc<DeviceMesh>, root_cfg: FullyShardConfig) -> ComputeResult<Self> {
        let (replicate_axis, shard_axis) = match mesh.ndim() {
            1 => (None, 0),
            2 => (Some(0), 1),
            _ => {
                return Err(ComputeError::InvalidArgument(
                    "FullyShardedModel expects a 1D ([shard]) or 2D ([replicate, shard]) DeviceMesh; slice with mesh.submesh(...) first",
                ));
            }
        };
        Ok(Self {
            mesh,
            shard_axis,
            replicate_axis,
            root_cfg,
            units: Vec::new(),
            finalized: false,
            step_count: 0,
            last_telemetry: Fsdp2StepTelemetry::default(),
        })
    }

    pub fn mesh(&self) -> &Arc<DeviceMesh> {
        &self.mesh
    }

    pub fn is_hsdp_2d(&self) -> bool {
        self.replicate_axis.is_some()
    }

    pub fn num_units(&self) -> usize {
        self.units.len()
    }

    pub fn last_telemetry(&self) -> &Fsdp2StepTelemetry {
        &self.last_telemetry
    }

    /// Permanent device VRAM bytes per rank across all sharded parameters and AdamW states.
    pub fn permanent_device_bytes_per_rank(&self) -> usize {
        self.units
            .iter()
            .flat_map(|u| u.params.iter())
            .map(|p| p.device_bytes_per_rank())
            .sum()
    }

    /// Permanent host RAM offload bytes per rank across all CPU-offloaded parameters & optimizer states.
    pub fn permanent_host_offload_bytes_per_rank(&self) -> usize {
        self.units
            .iter()
            .flat_map(|u| u.params.iter())
            .map(|p| p.host_bytes_per_rank())
            .sum()
    }

    /// Finalizes the root FSDP2 wrapper (equivalent to the final `fully_shard(model, mesh=mesh_2d)`),
    /// linking the forward/backward unit prefetch chain.
    pub fn finalize_root(&mut self) -> ComputeResult<()> {
        if self.units.is_empty() {
            return Err(ComputeError::InvalidArgument(
                "FullyShardedModel requires at least 1 sharded unit before finalize_root()",
            ));
        }
        self.finalized = true;
        Ok(())
    }

    pub(super) fn all_gather_unit_async(
        &self,
        ctxs: &[Arc<ComputeContext>],
        unit_idx: usize,
        telemetry: &mut Fsdp2StepTelemetry,
    ) -> ComputeResult<UnshardedUnitHandle> {
        let u = &self.units[unit_idx];
        let param_dt = u.cfg.mp_policy.param_dtype;
        let bsz = param_dt.byte_size();
        let w = self.mesh.world_size();
        let shard_groups = self.mesh.axis_groups(self.shard_axis);
        let shard_size = self.mesh.dim_size_at(self.shard_axis);

        // Stage local shards on each rank in `param_dtype` (100% on-device D2D when not offloaded!).
        let mut staged_per_param: Vec<Vec<DenseTensor>> = Vec::with_capacity(u.params.len());
        for p in &u.params {
            staged_per_param.push(p.materialize_local_shards_in_dtype(ctxs, &self.mesh, param_dt)?);
        }

        let mut params_by_rank: Vec<Vec<Option<DenseTensor>>> =
            (0..w).map(|_| (0..u.params.len()).map(|_| None).collect()).collect();
        let mut handles = Vec::with_capacity(shard_groups.len());

        for g in shard_groups {
            let sub_ctxs: Vec<Arc<ComputeContext>> =
                g.global_ranks.iter().map(|&r| Arc::clone(&ctxs[r])).collect();
            let sub_streams = self.mesh.comm_streams().select_all_gather(&g.global_ranks);

            if u.cfg.coalesce_all_gather && u.params.len() > 1 {
                let mut sub_shards_owned: Vec<Vec<DenseTensor>> = Vec::with_capacity(u.params.len());
                let mut sub_fulls: Vec<Vec<DenseTensor>> = Vec::with_capacity(u.params.len());
                for (p_idx, p) in u.params.iter().enumerate() {
                    let mut ps = Vec::with_capacity(shard_size);
                    let mut pf = Vec::with_capacity(shard_size);
                    for &gr in &g.global_ranks {
                        let slot = mesh_slot(&self.mesh, gr);
                        ps.push(clone_device_tensor(&ctxs[gr], &staged_per_param[p_idx][slot])?);
                        pf.push(DenseTensor::allocate(
                            &ctxs[gr],
                            &[p.padded_numel as i64],
                            param_dt,
                        )?);
                    }
                    sub_shards_owned.push(ps);
                    sub_fulls.push(pf);
                }
                let refs: Vec<&[DenseTensor]> =
                    sub_shards_owned.iter().map(|v| v.as_slice()).collect();
                let h = g.backend.all_gather_coalesced(
                    &sub_ctxs,
                    &sub_streams,
                    &refs,
                    &mut sub_fulls,
                )?;
                telemetry.all_gather_launches += 1;
                telemetry.coalesced_ag_buckets += 1;

                // Trim uneven tails on the SAME `comm_stream` (D2D, zero host stall!) and keep `sub_fulls` alive.
                let mut extra_keep_alive = Vec::new();
                for (p_idx, p) in u.params.iter().enumerate() {
                    for (pos, &gr) in g.global_ranks.iter().enumerate() {
                        let slot = mesh_slot(&self.mesh, gr);
                        let shaped = trim_and_shape_on_stream(
                            &ctxs[gr],
                            sub_streams[pos].as_ref(),
                            &sub_fulls[p_idx][pos],
                            p.orig_numel,
                            &p.shape,
                        )?;
                        params_by_rank[slot][p_idx] = Some(shaped);
                    }
                }
                for v in sub_fulls {
                    extra_keep_alive.extend(v);
                }
                for v in sub_shards_owned {
                    extra_keep_alive.extend(v);
                }
                // Re-record final event after any D2D trim on `sub_streams`.
                let mut evs = Vec::with_capacity(shard_size);
                for pos in 0..shard_size {
                    evs.push(sub_ctxs[pos].device().record_event(
                        sub_streams[pos].as_ref(),
                        synop_hal::EventFlags::DEFAULT,
                    )?);
                }
                drop(h);
                handles.push(
                    CommWorkHandle::from_stream_events(evs, sub_streams)
                        .with_staging_buffers(extra_keep_alive),
                );
            } else {
                let mut keep_alive = Vec::new();
                for (p_idx, p) in u.params.iter().enumerate() {
                    let mut ps = Vec::with_capacity(shard_size);
                    let mut pf = Vec::with_capacity(shard_size);
                    for &gr in &g.global_ranks {
                        let slot = mesh_slot(&self.mesh, gr);
                        ps.push(clone_device_tensor(&ctxs[gr], &staged_per_param[p_idx][slot])?);
                        pf.push(DenseTensor::allocate(
                            &ctxs[gr],
                            &[p.padded_numel as i64],
                            param_dt,
                        )?);
                    }
                    let _h = g
                        .backend
                        .all_gather_async(&sub_ctxs, &sub_streams, &ps, &mut pf)?;
                    telemetry.all_gather_launches += 1;

                    for (pos, &gr) in g.global_ranks.iter().enumerate() {
                        let slot = mesh_slot(&self.mesh, gr);
                        let shaped = trim_and_shape_on_stream(
                            &ctxs[gr],
                            sub_streams[pos].as_ref(),
                            &pf[pos],
                            p.orig_numel,
                            &p.shape,
                        )?;
                        params_by_rank[slot][p_idx] = Some(shaped);
                    }
                    keep_alive.extend(ps);
                    keep_alive.extend(pf);
                }
                let mut evs = Vec::with_capacity(shard_size);
                for pos in 0..shard_size {
                    evs.push(sub_ctxs[pos].device().record_event(
                        sub_streams[pos].as_ref(),
                        synop_hal::EventFlags::DEFAULT,
                    )?);
                }
                handles.push(
                    CommWorkHandle::from_stream_events(evs, sub_streams)
                        .with_staging_buffers(keep_alive),
                );
            }
        }

        let unsharded_bytes_per_rank: usize = u.params.iter().map(|p| p.padded_numel * bsz).sum();
        let finalized_params: Vec<Vec<DenseTensor>> = params_by_rank
            .into_iter()
            .map(|row| {
                row.into_iter()
                    .map(|o| {
                        o.ok_or(ComputeError::InvalidArgument(
                            "FSDP2 unshard missing parameter slot",
                        ))
                    })
                    .collect::<ComputeResult<Vec<_>>>()
            })
            .collect::<ComputeResult<Vec<_>>>()?;

        Ok(UnshardedUnitHandle {
            params_by_rank: finalized_params,
            handles,
            unsharded_bytes_per_rank,
        })
    }

    /// Reconstructs all full unpadded FP32 master weights on rank 0 (for checkpointing or parity check).
    pub fn gather_full_master_weights_f32(
        &self,
        ctxs: &[Arc<ComputeContext>],
    ) -> ComputeResult<Vec<(String, Vec<f32>)>> {
        let mut out = Vec::new();
        let shard_groups = self.mesh.axis_groups(self.shard_axis);
        let g0 = &shard_groups[0];
        for u in &self.units {
            for p in &u.params {
                let mut full = Vec::with_capacity(p.padded_numel);
                for &gr in &g0.global_ranks {
                    let slot = mesh_slot(&self.mesh, gr);
                    match &p.storage {
                        ShardStorage::Device { param_shards, .. } => {
                            full.extend_from_slice(&param_shards[slot].to_f32_vec(&ctxs[gr])?);
                        }
                        ShardStorage::HostOffload { param_shards, .. } => {
                            full.extend_from_slice(&param_shards[slot]);
                        }
                    }
                }
                full.truncate(p.orig_numel);
                out.push((p.name.clone(), full));
            }
        }
        Ok(out)
    }

    pub fn root_config(&self) -> FullyShardConfig {
        self.root_cfg
    }
}

/// Top-level `fully_shard` API matching PyTorch 2.x.
pub fn fully_shard<U: ShardableUnit>(
    model: &mut FullyShardedModel,
    ctxs: &[Arc<ComputeContext>],
    unit: U,
    cfg: FullyShardConfig,
) -> ComputeResult<()> {
    let specs = unit.param_specs();
    let mut params = Vec::with_capacity(specs.len());
    for s in &specs {
        params.push(Fsdp2ParamState::new(
            ctxs,
            &model.mesh,
            model.shard_axis,
            s,
            cfg.offload_policy,
        )?);
    }
    model.units.push(Fsdp2UnitState {
        unit: Box::new(unit),
        cfg,
        params,
        retained_unsharded: None,
    });
    Ok(())
}
