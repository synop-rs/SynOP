use std::sync::Arc;

use synop_compute::{adamw_step, ComputeContext, ComputeResult, DenseTensor};
use synop_dtype::ScalarDType;
use synop_hal::ExecutionStream;

use crate::backend::{clone_device_tensor, copy_d2d_on_stream, CommWorkHandle};
use crate::mesh::DeviceMesh;

use super::unit::{CpuOffloadPolicy, FullyShardConfig, ShardableUnit, UnitParamSpec};

pub(super) enum ShardStorage {
    Device {
        param_shards: Vec<DenseTensor>,
        m_shards: Vec<DenseTensor>,
        v_shards: Vec<DenseTensor>,
    },
    HostOffload {
        param_shards: Vec<Vec<f32>>,
        m_shards: Vec<Vec<f32>>,
        v_shards: Vec<Vec<f32>>,
    },
}

pub(super) struct Fsdp2ParamState {
    pub(super) name: String,
    pub(super) shape: Vec<i64>,
    pub(super) orig_numel: usize,
    pub(super) shard_numel: usize,
    pub(super) padded_numel: usize,
    pub(super) storage: ShardStorage,
    /// On-device accumulated sharded gradients when `no_sync = true` (zero host roundtrip!).
    pub(super) accum_grad_device: Option<Vec<DenseTensor>>,
}

impl Fsdp2ParamState {
    pub(super) fn new(
        ctxs: &[Arc<ComputeContext>],
        mesh: &DeviceMesh,
        shard_axis: usize,
        spec: &UnitParamSpec,
        offload: CpuOffloadPolicy,
    ) -> ComputeResult<Self> {
        let orig_numel = spec.init_f32.len();
        let shard_size = mesh.dim_size_at(shard_axis);
        let shard_numel = (orig_numel + shard_size - 1) / shard_size;
        let padded_numel = shard_numel * shard_size;
        let mut padded = vec![0.0f32; padded_numel];
        padded[..orig_numel].copy_from_slice(&spec.init_f32);

        let w = mesh.world_size();
        let storage = match offload {
            CpuOffloadPolicy::Disabled => {
                let mut param_shards = Vec::with_capacity(w);
                let mut m_shards = Vec::with_capacity(w);
                let mut v_shards = Vec::with_capacity(w);
                for &grank in mesh.global_ranks() {
                    let coords = mesh.coord_of(grank)?;
                    let s_pos = coords[shard_axis];
                    let slice = &padded[s_pos * shard_numel..(s_pos + 1) * shard_numel];
                    param_shards.push(DenseTensor::from_f32_slice(
                        &ctxs[grank],
                        &[shard_numel as i64],
                        slice,
                    )?);
                    m_shards.push(DenseTensor::zeros_f32(&ctxs[grank], &[shard_numel as i64])?);
                    v_shards.push(DenseTensor::zeros_f32(&ctxs[grank], &[shard_numel as i64])?);
                }
                ShardStorage::Device {
                    param_shards,
                    m_shards,
                    v_shards,
                }
            }
            CpuOffloadPolicy::CpuPinned { .. } => {
                let mut param_shards = Vec::with_capacity(w);
                let mut m_shards = Vec::with_capacity(w);
                let mut v_shards = Vec::with_capacity(w);
                for &grank in mesh.global_ranks() {
                    let coords = mesh.coord_of(grank)?;
                    let s_pos = coords[shard_axis];
                    let slice = &padded[s_pos * shard_numel..(s_pos + 1) * shard_numel];
                    param_shards.push(slice.to_vec());
                    m_shards.push(vec![0.0f32; shard_numel]);
                    v_shards.push(vec![0.0f32; shard_numel]);
                }
                ShardStorage::HostOffload {
                    param_shards,
                    m_shards,
                    v_shards,
                }
            }
        };

        Ok(Self {
            name: spec.name.clone(),
            shape: spec.shape.clone(),
            orig_numel,
            shard_numel,
            padded_numel,
            storage,
            accum_grad_device: None,
        })
    }

    pub(super) fn device_bytes_per_rank(&self) -> usize {
        match &self.storage {
            ShardStorage::Device {
                param_shards,
                m_shards,
                v_shards,
            } => param_shards[0].byte_len() + m_shards[0].byte_len() + v_shards[0].byte_len(),
            ShardStorage::HostOffload { .. } => 0,
        }
    }

    pub(super) fn host_bytes_per_rank(&self) -> usize {
        match &self.storage {
            ShardStorage::Device { .. } => 0,
            ShardStorage::HostOffload {
                param_shards,
                m_shards,
                v_shards,
            } => (param_shards[0].len() + m_shards[0].len() + v_shards[0].len()) * 4,
        }
    }

    /// Materializes local shards in `target_dtype` on device (100% D2D/on-device cast when `Disabled`,
    /// explicit H2D staging when `CpuPinned`).
    pub(super) fn materialize_local_shards_in_dtype(
        &self,
        ctxs: &[Arc<ComputeContext>],
        mesh: &DeviceMesh,
        target_dtype: ScalarDType,
    ) -> ComputeResult<Vec<DenseTensor>> {
        let mut out = Vec::with_capacity(mesh.world_size());
        match &self.storage {
            ShardStorage::Device { param_shards, .. } => {
                for (slot, &grank) in mesh.global_ranks().iter().enumerate() {
                    if target_dtype == ScalarDType::F32 {
                        out.push(clone_device_tensor(&ctxs[grank], &param_shards[slot])?);
                    } else {
                        out.push(param_shards[slot].cast(&ctxs[grank], target_dtype)?);
                    }
                }
            }
            ShardStorage::HostOffload { param_shards, .. } => {
                for (slot, &grank) in mesh.global_ranks().iter().enumerate() {
                    let f32_t = DenseTensor::from_f32_slice(
                        &ctxs[grank],
                        &[self.shard_numel as i64],
                        &param_shards[slot],
                    )?;
                    if target_dtype == ScalarDType::F32 {
                        out.push(f32_t);
                    } else {
                        out.push(f32_t.cast(&ctxs[grank], target_dtype)?);
                    }
                }
            }
        }
        Ok(out)
    }

    /// Applies sharded AdamW directly on device VRAM (or host when `CpuOffloadPolicy::CpuPinned`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn apply_adamw_on_shards(
        &mut self,
        ctxs: &[Arc<ComputeContext>],
        mesh: &DeviceMesh,
        grad_shards_f32: &[DenseTensor],
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        weight_decay: f32,
        step: u32,
    ) -> ComputeResult<()> {
        match &mut self.storage {
            ShardStorage::Device {
                param_shards,
                m_shards,
                v_shards,
            } => {
                for (slot, &grank) in mesh.global_ranks().iter().enumerate() {
                    adamw_step(
                        &ctxs[grank],
                        &mut param_shards[slot],
                        &grad_shards_f32[slot],
                        &mut m_shards[slot],
                        &mut v_shards[slot],
                        lr,
                        beta1,
                        beta2,
                        eps,
                        weight_decay,
                        step,
                    )?;
                }
            }
            ShardStorage::HostOffload {
                param_shards,
                m_shards,
                v_shards,
            } => {
                let bc1 = 1.0 - beta1.powi(step as i32);
                let bc2 = 1.0 - beta2.powi(step as i32);
                for (slot, &grank) in mesh.global_ranks().iter().enumerate() {
                    let g = grad_shards_f32[slot].to_f32_vec(&ctxs[grank])?;
                    let p = &mut param_shards[slot];
                    let m = &mut m_shards[slot];
                    let v = &mut v_shards[slot];
                    for i in 0..self.shard_numel {
                        p[i] -= lr * weight_decay * p[i];
                        m[i] = beta1 * m[i] + (1.0 - beta1) * g[i];
                        v[i] = beta2 * v[i] + (1.0 - beta2) * g[i] * g[i];
                        let m_hat = m[i] / bc1;
                        let v_hat = v[i] / bc2;
                        p[i] -= lr * m_hat / (v_hat.sqrt() + eps);
                    }
                }
            }
        }
        Ok(())
    }
}

pub(super) struct UnshardedUnitHandle {
    /// `params_by_rank[rank_slot][param_idx]` shaped to original parameter `shape`.
    pub(super) params_by_rank: Vec<Vec<DenseTensor>>,
    pub(super) handles: Vec<CommWorkHandle>,
    pub(super) unsharded_bytes_per_rank: usize,
}

impl UnshardedUnitHandle {
    pub(super) fn wait_on_compute(
        &self,
        ctxs: &[Arc<ComputeContext>],
        mesh: &DeviceMesh,
        shard_axis: usize,
    ) -> ComputeResult<()> {
        for (g, h) in mesh.axis_groups(shard_axis).iter().zip(self.handles.iter()) {
            let sub_ctxs: Vec<Arc<ComputeContext>> =
                g.global_ranks.iter().map(|&r| Arc::clone(&ctxs[r])).collect();
            h.wait_on_compute_streams(&sub_ctxs)?;
        }
        Ok(())
    }
}

/// One FSDP2/HSDP sharded module unit inside a [`FullyShardedModel`].
pub struct Fsdp2UnitState {
    pub(super) unit: Box<dyn ShardableUnit>,
    pub(super) cfg: FullyShardConfig,
    pub(super) params: Vec<Fsdp2ParamState>,
    /// Retained between forward and backward ONLY when `reshard_after_forward == Never` (ZeRO-2).
    pub(super) retained_unsharded: Option<UnshardedUnitHandle>,
}

impl Fsdp2UnitState {
    pub fn unit_name(&self) -> &str {
        self.unit.unit_name()
    }

    pub fn param_names(&self) -> Vec<&str> {
        self.params.iter().map(|p| p.name.as_str()).collect()
    }
}

pub(super) fn mesh_slot(mesh: &DeviceMesh, global_rank: usize) -> usize {
    mesh.global_ranks()
        .iter()
        .position(|&r| r == global_rank)
        .expect("global_rank in mesh")
}

/// Trims uneven shard padding and reshapes purely via async D2D copy on `stream` (zero host roundtrip!).
pub(super) fn trim_and_shape_on_stream(
    ctx: &ComputeContext,
    stream: &dyn ExecutionStream,
    flat_padded: &DenseTensor,
    orig_numel: usize,
    shape: &[i64],
) -> ComputeResult<DenseTensor> {
    let dt = flat_padded.dtype();
    if flat_padded.numel() == orig_numel {
        return flat_padded.reshape(shape);
    }
    let out = DenseTensor::allocate(ctx, shape, dt)?;
    copy_d2d_on_stream(ctx, stream, flat_padded, 0, &out, 0, orig_numel * dt.byte_size())?;
    Ok(out)
}

/// Pads uneven gradient tail with zeros and casts to `reduce_dt` 100% on-device (zero host roundtrip!).
pub(super) fn pad_and_cast_grad_device(
    ctx: &ComputeContext,
    grad: &DenseTensor,
    padded_numel: usize,
    reduce_dt: ScalarDType,
) -> ComputeResult<DenseTensor> {
    let grad_cast = if grad.dtype() == reduce_dt {
        clone_device_tensor(ctx, grad)?
    } else {
        grad.cast(ctx, reduce_dt)?
    };
    if grad_cast.numel() == padded_numel {
        return grad_cast.reshape(&[padded_numel as i64]);
    }
    // Allocate zeroed padded FP32 (then cast if needed) or zero-fill padded buffer on device.
    let zero_f32 = DenseTensor::zeros_f32(ctx, &[padded_numel as i64])?;
    let padded = if reduce_dt == ScalarDType::F32 {
        zero_f32
    } else {
        zero_f32.cast(ctx, reduce_dt)?
    };
    copy_d2d_on_stream(
        ctx,
        ctx.stream().as_ref(),
        &grad_cast,
        0,
        &padded,
        0,
        grad_cast.byte_len(),
    )?;
    Ok(padded)
}
