//! PyTorch 2.x FSDP2 / 2D HSDP (`fully_shard`) Engine over [`DeviceMesh`] & Async [`CollectiveBackend`]:
//! - **1D FSDP2** (`mesh = [shard]`) and **2D HSDP** (`mesh = [replicate, shard]`):
//!   intra-node `shard` axis `AllGather`/`ReduceScatter` + inter-node `replicate` axis `AllReduce(Avg)`.
//! - **Async Compute↔Comm Overlap**: forward next-unit `AllGather` prefetch on dedicated
//!   `all_gather_streams`, backward prev-unit `AllGather` prefetch + current-unit `ReduceScatter`
//!   overlap on dedicated `reduce_scatter_streams` via [`CommWorkHandle`].
//! - **Coalesced Bucketing**: packs all parameters/gradients in a module unit into one contiguous
//!   collective launch (`all_gather_coalesced` / `reduce_scatter_coalesced`).
//! - **MixedPrecisionPolicy**: `param_dtype` (e.g. `BF16` / `F8E4M3FN` / `F32`) for `AllGather` &
//!   compute, `reduce_dtype` (e.g. `F32`) for gradient `ReduceScatter` & HSDP `AllReduce`, FP32 sharded
//!   master weights & AdamW moments `(m, v)`.
//! - **ReshardAfterForwardPolicy**: `Always` (ZeRO-3) vs `Never` (ZeRO-2 — skips backward `AllGather`).
//! - **CpuOffloadPolicy**: offloads permanent sharded weights & AdamW states to host memory (zero
//!   permanent device VRAM between steps).
//! - **`no_sync` Gradient Accumulation**: defers HSDP `replicate`-axis `AllReduce` across micro-batches.

use std::sync::Arc;

use synop_compute::{adamw_step, ComputeContext, ComputeError, ComputeResult, DenseTensor};
use synop_dtype::ScalarDType;

use crate::backend::{upload_raw_bytes, CommWorkHandle, ReduceOp};
use crate::dtensor::tensor_shape;
use crate::mesh::DeviceMesh;

/// Mixed-precision execution policy matching PyTorch 2.x `MixedPrecisionPolicy`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MixedPrecisionPolicy {
    /// DType used for `AllGather` communication and forward/backward module compute (e.g. `BF16`, `F32`).
    pub param_dtype: ScalarDType,
    /// DType used for gradient `ReduceScatter` and HSDP `AllReduce` (typically `F32` for stability).
    pub reduce_dtype: ScalarDType,
    /// Optional output cast dtype at unit boundary.
    pub output_dtype: Option<ScalarDType>,
}

impl Default for MixedPrecisionPolicy {
    fn default() -> Self {
        Self {
            param_dtype: ScalarDType::F32,
            reduce_dtype: ScalarDType::F32,
            output_dtype: None,
        }
    }
}

impl MixedPrecisionPolicy {
    pub const fn bf16_mixed() -> Self {
        Self {
            param_dtype: ScalarDType::BF16,
            reduce_dtype: ScalarDType::F32,
            output_dtype: None,
        }
    }

    pub const fn fp8_e4m3_mixed() -> Self {
        Self {
            param_dtype: ScalarDType::F8E4M3FN,
            reduce_dtype: ScalarDType::F32,
            output_dtype: None,
        }
    }
}

/// Controls whether unsharded parameters are freed immediately after forward (ZeRO-3 vs ZeRO-2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReshardAfterForwardPolicy {
    /// ZeRO-3: free full unsharded weights right after each unit's forward pass (minimum peak VRAM).
    Always,
    /// ZeRO-2: keep full unsharded weights until backward completes (eliminates backward `AllGather`).
    Never,
}

/// Controls permanent parameter & optimizer shard residency (device VRAM vs host RAM offload).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CpuOffloadPolicy {
    Disabled,
    CpuPinned { pin_memory: bool },
}

/// Configuration for [`fully_shard`] on a module unit or root model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FullyShardConfig {
    pub mp_policy: MixedPrecisionPolicy,
    pub reshard_after_forward: ReshardAfterForwardPolicy,
    pub offload_policy: CpuOffloadPolicy,
    pub coalesce_all_gather: bool,
    pub coalesce_reduce_scatter: bool,
    /// Number of look-ahead units to prefetch asynchronously during forward/backward (`0` disables prefetch).
    pub prefetch_depth: usize,
}

impl Default for FullyShardConfig {
    fn default() -> Self {
        Self {
            mp_policy: MixedPrecisionPolicy::default(),
            reshard_after_forward: ReshardAfterForwardPolicy::Always,
            offload_policy: CpuOffloadPolicy::Disabled,
            coalesce_all_gather: true,
            coalesce_reduce_scatter: true,
            prefetch_depth: 1,
        }
    }
}

/// Parameter descriptor returned by a [`ShardableUnit`].
#[derive(Debug, Clone)]
pub struct UnitParamSpec {
    pub name: String,
    pub shape: Vec<i64>,
    pub init_f32: Vec<f32>,
}

/// Opaque per-rank activation context saved between forward and backward of one [`ShardableUnit`].
pub struct UnitSavedCtx {
    pub saved_tensors: Vec<DenseTensor>,
}

/// Open SPI for any module/block wrapped with [`fully_shard`] (FSDP2/HSDP).
pub trait ShardableUnit: Send + Sync + 'static {
    fn unit_name(&self) -> &str;
    fn param_specs(&self) -> Vec<UnitParamSpec>;

    /// Executes forward using materialized (unsharded) `params` on rank context `ctx`.
    fn forward_with_params(
        &self,
        ctx: &ComputeContext,
        input: &DenseTensor,
        params: &[DenseTensor],
    ) -> ComputeResult<(DenseTensor, UnitSavedCtx)>;

    /// Executes backward using materialized `params` and `saved`, returning `(grad_input, param_grads)`.
    fn backward_with_params(
        &self,
        ctx: &ComputeContext,
        grad_output: &DenseTensor,
        params: &[DenseTensor],
        saved: &UnitSavedCtx,
    ) -> ComputeResult<(DenseTensor, Vec<DenseTensor>)>;
}

/// Built-in 2-layer Residual MLP block (`y = x + ReLU(x @ W1) @ W2`) implementing [`ShardableUnit`]
/// with exact analytic forward & backward passes (works across F32/BF16/FP8 compute params).
pub struct MlpBlockUnit {
    name: String,
    hidden_dim: usize,
    ffn_dim: usize,
    w1_init: Vec<f32>,
    w2_init: Vec<f32>,
}

impl MlpBlockUnit {
    pub fn new(
        name: impl Into<String>,
        hidden_dim: usize,
        ffn_dim: usize,
        w1_init: Vec<f32>,
        w2_init: Vec<f32>,
    ) -> ComputeResult<Self> {
        if w1_init.len() != hidden_dim * ffn_dim || w2_init.len() != ffn_dim * hidden_dim {
            return Err(ComputeError::InvalidArgument(
                "MlpBlockUnit weight init length mismatch",
            ));
        }
        Ok(Self {
            name: name.into(),
            hidden_dim,
            ffn_dim,
            w1_init,
            w2_init,
        })
    }

    fn tensor_to_f32(ctx: &ComputeContext, t: &DenseTensor) -> ComputeResult<Vec<f32>> {
        if t.dtype() == ScalarDType::F32 {
            t.to_f32_vec(ctx)
        } else {
            let f32_t = t.cast(ctx, ScalarDType::F32)?;
            f32_t.to_f32_vec(ctx)
        }
    }
}

impl ShardableUnit for MlpBlockUnit {
    fn unit_name(&self) -> &str {
        &self.name
    }

    fn param_specs(&self) -> Vec<UnitParamSpec> {
        vec![
            UnitParamSpec {
                name: format!("{}.w1", self.name),
                shape: vec![self.hidden_dim as i64, self.ffn_dim as i64],
                init_f32: self.w1_init.clone(),
            },
            UnitParamSpec {
                name: format!("{}.w2", self.name),
                shape: vec![self.ffn_dim as i64, self.hidden_dim as i64],
                init_f32: self.w2_init.clone(),
            },
        ]
    }

    fn forward_with_params(
        &self,
        ctx: &ComputeContext,
        input: &DenseTensor,
        params: &[DenseTensor],
    ) -> ComputeResult<(DenseTensor, UnitSavedCtx)> {
        let b = input.dims()[0] as usize;
        let h = self.hidden_dim;
        let f = self.ffn_dim;
        let x = Self::tensor_to_f32(ctx, input)?;
        let w1 = Self::tensor_to_f32(ctx, &params[0])?;
        let w2 = Self::tensor_to_f32(ctx, &params[1])?;

        // pre_act[b, f] = x[b, h] @ w1[h, f]
        let mut pre_act = vec![0.0f32; b * f];
        let mut act = vec![0.0f32; b * f];
        for bi in 0..b {
            for fi in 0..f {
                let mut acc = 0.0f32;
                for hi in 0..h {
                    acc += x[bi * h + hi] * w1[hi * f + fi];
                }
                pre_act[bi * f + fi] = acc;
                act[bi * f + fi] = acc.max(0.0);
            }
        }
        // out[b, h] = x[b, h] + act[b, f] @ w2[f, h]
        let mut out = vec![0.0f32; b * h];
        for bi in 0..b {
            for hi in 0..h {
                let mut acc = x[bi * h + hi];
                for fi in 0..f {
                    acc += act[bi * f + fi] * w2[fi * h + hi];
                }
                out[bi * h + hi] = acc;
            }
        }

        let out_t = DenseTensor::from_f32_slice(ctx, &[b as i64, h as i64], &out)?;
        let saved_x = DenseTensor::from_f32_slice(ctx, &[b as i64, h as i64], &x)?;
        let saved_pre = DenseTensor::from_f32_slice(ctx, &[b as i64, f as i64], &pre_act)?;
        let saved_act = DenseTensor::from_f32_slice(ctx, &[b as i64, f as i64], &act)?;
        Ok((
            out_t,
            UnitSavedCtx {
                saved_tensors: vec![saved_x, saved_pre, saved_act],
            },
        ))
    }

    fn backward_with_params(
        &self,
        ctx: &ComputeContext,
        grad_output: &DenseTensor,
        params: &[DenseTensor],
        saved: &UnitSavedCtx,
    ) -> ComputeResult<(DenseTensor, Vec<DenseTensor>)> {
        let b = grad_output.dims()[0] as usize;
        let h = self.hidden_dim;
        let f = self.ffn_dim;

        let dy = Self::tensor_to_f32(ctx, grad_output)?;
        let x = saved.saved_tensors[0].to_f32_vec(ctx)?;
        let pre = saved.saved_tensors[1].to_f32_vec(ctx)?;
        let act = saved.saved_tensors[2].to_f32_vec(ctx)?;
        let w1 = Self::tensor_to_f32(ctx, &params[0])?;
        let w2 = Self::tensor_to_f32(ctx, &params[1])?;

        // dw2[f, h] = act^T @ dy
        let mut dw2 = vec![0.0f32; f * h];
        for fi in 0..f {
            for hi in 0..h {
                let mut acc = 0.0f32;
                for bi in 0..b {
                    acc += act[bi * f + fi] * dy[bi * h + hi];
                }
                dw2[fi * h + hi] = acc;
            }
        }
        // d_act[b, f] = dy @ w2^T, masked by ReLU(pre > 0)
        let mut d_pre = vec![0.0f32; b * f];
        for bi in 0..b {
            for fi in 0..f {
                if pre[bi * f + fi] > 0.0 {
                    let mut acc = 0.0f32;
                    for hi in 0..h {
                        acc += dy[bi * h + hi] * w2[fi * h + hi];
                    }
                    d_pre[bi * f + fi] = acc;
                }
            }
        }
        // dw1[h, f] = x^T @ d_pre
        let mut dw1 = vec![0.0f32; h * f];
        for hi in 0..h {
            for fi in 0..f {
                let mut acc = 0.0f32;
                for bi in 0..b {
                    acc += x[bi * h + hi] * d_pre[bi * f + fi];
                }
                dw1[hi * f + fi] = acc;
            }
        }
        // dx[b, h] = dy + d_pre @ w1^T (residual path + MLP path)
        let mut dx = vec![0.0f32; b * h];
        for bi in 0..b {
            for hi in 0..h {
                let mut acc = dy[bi * h + hi];
                for fi in 0..f {
                    acc += d_pre[bi * f + fi] * w1[hi * f + fi];
                }
                dx[bi * h + hi] = acc;
            }
        }

        let dx_t = DenseTensor::from_f32_slice(ctx, &[b as i64, h as i64], &dx)?;
        let dw1_t = DenseTensor::from_f32_slice(ctx, &[h as i64, f as i64], &dw1)?;
        let dw2_t = DenseTensor::from_f32_slice(ctx, &[f as i64, h as i64], &dw2)?;
        Ok((dx_t, vec![dw1_t, dw2_t]))
    }
}

/// Telemetry counters proving exact FSDP2/HSDP communication, coalescing, overlap, and VRAM behavior.
#[derive(Debug, Clone, Default)]
pub struct Fsdp2StepTelemetry {
    pub all_gather_launches: usize,
    pub reduce_scatter_launches: usize,
    pub hsdp_all_reduce_launches: usize,
    pub coalesced_ag_buckets: usize,
    pub coalesced_rs_buckets: usize,
    pub forward_prefetched_units: usize,
    pub backward_prefetched_units: usize,
    pub backward_all_gathers_skipped_zero2: usize,
    pub overlapped_reduce_scatters: usize,
    pub permanent_device_bytes_per_rank: usize,
    pub permanent_host_offload_bytes_per_rank: usize,
    pub peak_unsharded_bytes_per_rank: usize,
}

enum ShardStorage {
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

struct Fsdp2ParamState {
    name: String,
    shape: Vec<i64>,
    orig_numel: usize,
    shard_numel: usize,
    padded_numel: usize,
    storage: ShardStorage,
    /// Accumulated sharded gradients (used when `no_sync = true` across micro-batches).
    accum_grad_shards: Option<Vec<Vec<f32>>>,
}

impl Fsdp2ParamState {
    fn new(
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
            accum_grad_shards: None,
        })
    }

    fn device_bytes_per_rank(&self) -> usize {
        match &self.storage {
            ShardStorage::Device {
                param_shards,
                m_shards,
                v_shards,
            } => param_shards[0].byte_len() + m_shards[0].byte_len() + v_shards[0].byte_len(),
            ShardStorage::HostOffload { .. } => 0,
        }
    }

    fn host_bytes_per_rank(&self) -> usize {
        match &self.storage {
            ShardStorage::Device { .. } => 0,
            ShardStorage::HostOffload {
                param_shards,
                m_shards,
                v_shards,
            } => (param_shards[0].len() + m_shards[0].len() + v_shards[0].len()) * 4,
        }
    }

    /// Materializes this parameter's local shard on each rank in `target_dtype` (staging H2D if CPU-offloaded).
    fn materialize_local_shards_in_dtype(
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
                        let raw = param_shards[slot].to_raw_bytes(&ctxs[grank])?;
                        let mut c = DenseTensor::allocate(
                            &ctxs[grank],
                            &[self.shard_numel as i64],
                            ScalarDType::F32,
                        )?;
                        upload_raw_bytes(&ctxs[grank], &mut c, &raw)?;
                        out.push(c);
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

    fn apply_adamw_on_shards(
        &mut self,
        ctxs: &[Arc<ComputeContext>],
        mesh: &DeviceMesh,
        grad_shards_f32: &[Vec<f32>],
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
                    let g_t = DenseTensor::from_f32_slice(
                        &ctxs[grank],
                        &[self.shard_numel as i64],
                        &grad_shards_f32[slot],
                    )?;
                    adamw_step(
                        &ctxs[grank],
                        &mut param_shards[slot],
                        &g_t,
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
                for slot in 0..mesh.world_size() {
                    let p = &mut param_shards[slot];
                    let m = &mut m_shards[slot];
                    let v = &mut v_shards[slot];
                    let g = &grad_shards_f32[slot];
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

struct UnshardedUnitHandle {
    /// `params_by_rank[rank_slot][param_idx]` shaped to original parameter `shape`.
    params_by_rank: Vec<Vec<DenseTensor>>,
    handles: Vec<CommWorkHandle>,
    unsharded_bytes_per_rank: usize,
}

impl UnshardedUnitHandle {
    fn wait_on_compute(&self, ctxs: &[Arc<ComputeContext>], mesh: &DeviceMesh, shard_axis: usize) -> ComputeResult<()> {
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
    unit: Box<dyn ShardableUnit>,
    cfg: FullyShardConfig,
    params: Vec<Fsdp2ParamState>,
    /// Retained between forward and backward ONLY when `reshard_after_forward == Never` (ZeRO-2).
    retained_unsharded: Option<UnshardedUnitHandle>,
}

impl Fsdp2UnitState {
    pub fn unit_name(&self) -> &str {
        self.unit.unit_name()
    }

    pub fn param_names(&self) -> Vec<&str> {
        self.params.iter().map(|p| p.name.as_str()).collect()
    }
}

/// Root FSDP2 / 2D HSDP container managing a chain of [`fully_shard`]-wrapped units with automatic
/// forward/backward async prefetch, coalesced collectives, ZeRO-3/ZeRO-2 resharding, CPU offload,
/// and 2D HSDP (`shard` ReduceScatter + `replicate` AllReduce).
pub struct FullyShardedModel {
    mesh: Arc<DeviceMesh>,
    shard_axis: usize,
    replicate_axis: Option<usize>,
    root_cfg: FullyShardConfig,
    units: Vec<Fsdp2UnitState>,
    finalized: bool,
    step_count: u32,
    last_telemetry: Fsdp2StepTelemetry,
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

    fn all_gather_unit_async(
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

        // Stage local shards on each rank in `param_dtype`.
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
                        let raw = staged_per_param[p_idx][slot].to_raw_bytes(&ctxs[gr])?;
                        let mut c =
                            DenseTensor::allocate(&ctxs[gr], &[p.shard_numel as i64], param_dt)?;
                        upload_raw_bytes(&ctxs[gr], &mut c, &raw)?;
                        ps.push(c);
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
                handles.push(h);

                for (p_idx, p) in u.params.iter().enumerate() {
                    for (pos, &gr) in g.global_ranks.iter().enumerate() {
                        let slot = mesh_slot(&self.mesh, gr);
                        let shaped = trim_and_shape(
                            &ctxs[gr],
                            &sub_fulls[p_idx][pos],
                            p.orig_numel,
                            &p.shape,
                        )?;
                        params_by_rank[slot][p_idx] = Some(shaped);
                    }
                }
            } else {
                let mut last_h = None;
                for (p_idx, p) in u.params.iter().enumerate() {
                    let mut ps = Vec::with_capacity(shard_size);
                    let mut pf = Vec::with_capacity(shard_size);
                    for &gr in &g.global_ranks {
                        let slot = mesh_slot(&self.mesh, gr);
                        let raw = staged_per_param[p_idx][slot].to_raw_bytes(&ctxs[gr])?;
                        let mut c =
                            DenseTensor::allocate(&ctxs[gr], &[p.shard_numel as i64], param_dt)?;
                        upload_raw_bytes(&ctxs[gr], &mut c, &raw)?;
                        ps.push(c);
                        pf.push(DenseTensor::allocate(
                            &ctxs[gr],
                            &[p.padded_numel as i64],
                            param_dt,
                        )?);
                    }
                    let h = g
                        .backend
                        .all_gather_async(&sub_ctxs, &sub_streams, &ps, &mut pf)?;
                    telemetry.all_gather_launches += 1;
                    last_h = Some(h);

                    for (pos, &gr) in g.global_ranks.iter().enumerate() {
                        let slot = mesh_slot(&self.mesh, gr);
                        let shaped = trim_and_shape(&ctxs[gr], &pf[pos], p.orig_numel, &p.shape)?;
                        params_by_rank[slot][p_idx] = Some(shaped);
                    }
                }
                if let Some(h) = last_h {
                    handles.push(h);
                }
            }
        }

        let unsharded_bytes_per_rank: usize = u.params.iter().map(|p| p.padded_numel * bsz).sum();
        let finalized_params: Vec<Vec<DenseTensor>> = params_by_rank
            .into_iter()
            .map(|row| row.into_iter().map(|o| o.unwrap()).collect())
            .collect();

        Ok(UnshardedUnitHandle {
            params_by_rank: finalized_params,
            handles,
            unsharded_bytes_per_rank,
        })
    }

    /// Executes a complete FSDP2 / 2D HSDP forward + backward pass (and optional sharded AdamW step)
    /// across all ranks with:
    /// - Forward next-unit async `AllGather` prefetch
    /// - ZeRO-3 (`Always`) or ZeRO-2 (`Never`) resharding
    /// - Backward prev-unit `AllGather` prefetch & current-unit async `ReduceScatter` overlap
    /// - 2D HSDP `replicate`-axis `AllReduce(Avg)` (skipped when `no_sync = true` for grad accumulation)
    ///
    /// Returns per-rank forward outputs `[DenseTensor; world_size]` and per-rank loss gradients are
    /// driven by `loss_grad_fn(rank_slot, &output) -> grad_output`.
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
        let w = self.mesh.world_size();
        if rank_inputs.len() != w {
            return Err(ComputeError::InvalidArgument(
                "rank_inputs length must equal mesh.world_size()",
            ));
        }
        let n_units = self.units.len();
        let mut telemetry = Fsdp2StepTelemetry {
            permanent_device_bytes_per_rank: self.permanent_device_bytes_per_rank(),
            permanent_host_offload_bytes_per_rank: self.permanent_host_offload_bytes_per_rank(),
            ..Default::default()
        };
        let mut cur_unsharded_bytes = 0usize;

        // ====================================================================
        // 1. FORWARD PASS WITH NEXT-UNIT ASYNC ALLGATHER PREFETCH
        // ====================================================================
        let mut cur_acts: Vec<DenseTensor> = Vec::with_capacity(w);
        for (slot, &gr) in self.mesh.global_ranks().iter().enumerate() {
            let raw = rank_inputs[slot].to_raw_bytes(&ctxs[gr])?;
            let shape = tensor_shape(&rank_inputs[slot]);
            let mut copy = DenseTensor::allocate(&ctxs[gr], &shape, rank_inputs[slot].dtype())?;
            upload_raw_bytes(&ctxs[gr], &mut copy, &raw)?;
            cur_acts.push(copy);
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
                for next_idx in (u_idx + 1)..end {
                    if prefetched_fwd[next_idx].is_none() {
                        let next_h = self.all_gather_unit_async(ctxs, next_idx, &mut telemetry)?;
                        cur_unsharded_bytes += next_h.unsharded_bytes_per_rank;
                        telemetry.peak_unsharded_bytes_per_rank =
                            telemetry.peak_unsharded_bytes_per_rank.max(cur_unsharded_bytes);
                        telemetry.forward_prefetched_units += 1;
                        prefetched_fwd[next_idx] = Some(next_h);
                    }
                }
            }

            let handle = prefetched_fwd[u_idx].take().unwrap();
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
        // 2. BACKWARD PASS WITH PREV-UNIT PREFETCH + OVERLAPPED REDUCESCATTER
        // ====================================================================
        let mut cur_grads = Vec::with_capacity(w);
        for (slot, out_t) in outputs.iter().enumerate() {
            cur_grads.push(loss_grad_fn(slot, out_t)?);
        }

        let mut prefetched_bwd: Vec<Option<UnshardedUnitHandle>> =
            (0..n_units).map(|_| None).collect();
        let mut pending_rs_handles: Vec<(Vec<Arc<ComputeContext>>, CommWorkHandle)> = Vec::new();
        let mut unit_sharded_grads: Vec<Vec<Vec<Vec<f32>>>> =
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

            // Run unit backward across all ranks.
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

            // Launch overlapped `ReduceScatter(Avg)` on dedicated `reduce_scatter_streams`!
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
                            let padded_g = pad_and_cast_grad(
                                &ctxs[gr],
                                &param_grads_by_param[p_idx][slot],
                                p.padded_numel,
                                reduce_dt,
                            )?;
                            fg.push(padded_g);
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
                    let h = g.backend.reduce_scatter_coalesced(
                        &sub_ctxs,
                        &sub_streams,
                        &refs,
                        &mut sub_out_shards,
                        ReduceOp::Avg,
                    )?;
                    telemetry.reduce_scatter_launches += 1;
                    telemetry.coalesced_rs_buckets += 1;
                    if u_idx > 0 {
                        telemetry.overlapped_reduce_scatters += 1;
                    }
                    pending_rs_handles.push((sub_ctxs, h));
                    for p_idx in 0..n_params {
                        for (pos, &gr) in g.global_ranks.iter().enumerate() {
                            let slot = mesh_slot(&self.mesh, gr);
                            let raw = sub_out_shards[p_idx][pos].to_raw_bytes(&ctxs[gr])?;
                            let mut copy = DenseTensor::allocate(
                                &ctxs[gr],
                                &[self.units[u_idx].params[p_idx].shard_numel as i64],
                                reduce_dt,
                            )?;
                            upload_raw_bytes(&ctxs[gr], &mut copy, &raw)?;
                            rs_outputs_per_param[p_idx][slot] = Some(copy);
                        }
                    }
                } else {
                    for (p_idx, p) in self.units[u_idx].params.iter().enumerate() {
                        let mut fg = Vec::with_capacity(shard_size);
                        let mut os = Vec::with_capacity(shard_size);
                        for &gr in &g.global_ranks {
                            let slot = mesh_slot(&self.mesh, gr);
                            fg.push(pad_and_cast_grad(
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
                        let h = g.backend.reduce_scatter_async(
                            &sub_ctxs,
                            &sub_streams,
                            &fg,
                            &mut os,
                            ReduceOp::Avg,
                        )?;
                        telemetry.reduce_scatter_launches += 1;
                        if u_idx > 0 {
                            telemetry.overlapped_reduce_scatters += 1;
                        }
                        pending_rs_handles.push((sub_ctxs.clone(), h));
                        for (pos, &gr) in g.global_ranks.iter().enumerate() {
                            let slot = mesh_slot(&self.mesh, gr);
                            let raw = os[pos].to_raw_bytes(&ctxs[gr])?;
                            let mut copy = DenseTensor::allocate(
                                &ctxs[gr],
                                &[p.shard_numel as i64],
                                reduce_dt,
                            )?;
                            upload_raw_bytes(&ctxs[gr], &mut copy, &raw)?;
                            rs_outputs_per_param[p_idx][slot] = Some(copy);
                        }
                    }
                }
            }

            // Convert sharded gradients to FP32 and accumulate if `no_sync = true`.
            let mut per_param_f32: Vec<Vec<Vec<f32>>> = Vec::with_capacity(n_params);
            for (p_idx, p) in self.units[u_idx].params.iter_mut().enumerate() {
                let mut rank_vecs = Vec::with_capacity(w);
                for (slot, &gr) in self.mesh.global_ranks().iter().enumerate() {
                    let t = rs_outputs_per_param[p_idx][slot].as_ref().unwrap();
                    let f32_vec = if t.dtype() == ScalarDType::F32 {
                        t.to_f32_vec(&ctxs[gr])?
                    } else {
                        t.cast(&ctxs[gr], ScalarDType::F32)?.to_f32_vec(&ctxs[gr])?
                    };
                    rank_vecs.push(f32_vec);
                }
                if let Some(acc) = p.accum_grad_shards.as_mut() {
                    for slot in 0..w {
                        for i in 0..p.shard_numel {
                            acc[slot][i] += rank_vecs[slot][i];
                        }
                    }
                    per_param_f32.push(acc.clone());
                } else {
                    if no_sync {
                        p.accum_grad_shards = Some(rank_vecs.clone());
                    }
                    per_param_f32.push(rank_vecs);
                }
            }
            unit_sharded_grads[u_idx] = per_param_f32;
        }

        // Drain all overlapped ReduceScatter handles.
        for (sub_ctxs, h) in pending_rs_handles {
            h.synchronize_host(&sub_ctxs)?;
        }

        // ====================================================================
        // 3. 2D HSDP: REPLICATE-AXIS ALLREDUCE(AVG) (skipped when `no_sync`)
        // ====================================================================
        if !no_sync {
            if let Some(rep_axis) = self.replicate_axis {
                let rep_groups = self.mesh.axis_groups(rep_axis);
                for u_idx in 0..n_units {
                    let reduce_dt = self.units[u_idx].cfg.mp_policy.reduce_dtype;
                    let n_params = self.units[u_idx].params.len();
                    for p_idx in 0..n_params {
                        let sn = self.units[u_idx].params[p_idx].shard_numel;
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
                                let f32_t = DenseTensor::from_f32_slice(
                                    &ctxs[gr],
                                    &[sn as i64],
                                    &unit_sharded_grads[u_idx][p_idx][slot],
                                )?;
                                if reduce_dt == ScalarDType::F32 {
                                    sub_tensors.push(f32_t);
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
                            h.synchronize_host(&sub_ctxs)?;
                            telemetry.hsdp_all_reduce_launches += 1;

                            for (pos, &gr) in g.global_ranks.iter().enumerate() {
                                let slot = mesh_slot(&self.mesh, gr);
                                let f32_vec = if sub_tensors[pos].dtype() == ScalarDType::F32 {
                                    sub_tensors[pos].to_f32_vec(&ctxs[gr])?
                                } else {
                                    sub_tensors[pos]
                                        .cast(&ctxs[gr], ScalarDType::F32)?
                                        .to_f32_vec(&ctxs[gr])?
                                };
                                unit_sharded_grads[u_idx][p_idx][slot] = f32_vec;
                            }
                        }
                        self.units[u_idx].params[p_idx].accum_grad_shards = None;
                    }
                }
            } else {
                for u in &mut self.units {
                    for p in &mut u.params {
                        p.accum_grad_shards = None;
                    }
                }
            }
        }

        // ====================================================================
        // 4. SHARDED ADAMW OPTIMIZER STEP (1 / shard_size per rank!)
        // ====================================================================
        if step_optimizer && !no_sync {
            self.step_count += 1;
            let step = self.step_count;
            for u_idx in 0..n_units {
                for p_idx in 0..self.units[u_idx].params.len() {
                    self.units[u_idx].params[p_idx].apply_adamw_on_shards(
                        ctxs,
                        &self.mesh,
                        &unit_sharded_grads[u_idx][p_idx],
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

        self.last_telemetry = telemetry.clone();
        Ok((outputs, telemetry))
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

/// Top-level `fully_shard` API matching PyTorch 2.x:
/// ```ignore
/// let mesh_2d = init_device_mesh(&ctxs, &[2, 4], &["replicate", "shard"], backend)?;
/// let mut model = FullyShardedModel::new(mesh_2d.clone(), cfg)?;
/// for block in blocks {
///     fully_shard(&mut model, &ctxs, block, cfg)?;
/// }
/// model.finalize_root()?;
/// ```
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

fn mesh_slot(mesh: &DeviceMesh, global_rank: usize) -> usize {
    mesh.global_ranks()
        .iter()
        .position(|&r| r == global_rank)
        .expect("global_rank in mesh")
}

fn trim_and_shape(
    ctx: &ComputeContext,
    flat_padded: &DenseTensor,
    orig_numel: usize,
    shape: &[i64],
) -> ComputeResult<DenseTensor> {
    let dt = flat_padded.dtype();
    if flat_padded.numel() == orig_numel {
        return flat_padded.reshape(shape);
    }
    let raw = flat_padded.to_raw_bytes(ctx)?;
    let trimmed = &raw[..orig_numel * dt.byte_size()];
    let mut out = DenseTensor::allocate(ctx, shape, dt)?;
    upload_raw_bytes(ctx, &mut out, trimmed)?;
    Ok(out)
}

fn pad_and_cast_grad(
    ctx: &ComputeContext,
    grad: &DenseTensor,
    padded_numel: usize,
    reduce_dt: ScalarDType,
) -> ComputeResult<DenseTensor> {
    let mut f32_v = if grad.dtype() == ScalarDType::F32 {
        grad.to_f32_vec(ctx)?
    } else {
        grad.cast(ctx, ScalarDType::F32)?.to_f32_vec(ctx)?
    };
    if f32_v.len() < padded_numel {
        f32_v.resize(padded_numel, 0.0);
    }
    let f32_t = DenseTensor::from_f32_slice(ctx, &[padded_numel as i64], &f32_v)?;
    if reduce_dt == ScalarDType::F32 {
        Ok(f32_t)
    } else {
        f32_t.cast(ctx, reduce_dt)
    }
}
