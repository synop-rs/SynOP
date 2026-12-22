use synop_compute::{
    activation, activation_bwd, add, matmul, matmul_ex, ActivationOp, ComputeContext,
    ComputeError, ComputeResult, DenseTensor,
};
use synop_dtype::ScalarDType;

use crate::backend::clone_device_tensor;

/// Mixed-precision execution policy matching PyTorch 2.x `MixedPrecisionPolicy`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MixedPrecisionPolicy {
    /// DType used for `AllGather` communication and forward/backward module compute (e.g. `BF16`, `F8E4M3FN`, `F32`).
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
/// via 100% device-resident `synop-compute` CUDA/CPU kernels (`matmul`, `matmul_ex`, `activation`,
/// `activation_bwd`, `add` — zero host roundtrip on GPU!).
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

    fn ensure_f32(ctx: &ComputeContext, t: &DenseTensor) -> ComputeResult<DenseTensor> {
        if t.dtype() == ScalarDType::F32 {
            clone_device_tensor(ctx, t)
        } else {
            t.cast(ctx, ScalarDType::F32)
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
        let x = Self::ensure_f32(ctx, input)?;
        let w1 = Self::ensure_f32(ctx, &params[0])?;
        let w2 = Self::ensure_f32(ctx, &params[1])?;

        // 100% device-resident CUDA/CPU compute (zero host roundtrip!)
        let pre_act = matmul(ctx, &x, &w1, false)?;
        let act = activation(ctx, &pre_act, ActivationOp::Relu)?;
        let proj2 = matmul(ctx, &act, &w2, false)?;
        let out = add(ctx, &x, &proj2)?;

        Ok((
            out,
            UnitSavedCtx {
                saved_tensors: vec![x, pre_act, act],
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
        let dy = Self::ensure_f32(ctx, grad_output)?;
        let x = &saved.saved_tensors[0];
        let pre = &saved.saved_tensors[1];
        let act = &saved.saved_tensors[2];
        let w1 = Self::ensure_f32(ctx, &params[0])?;
        let w2 = Self::ensure_f32(ctx, &params[1])?;

        // dw2[f, h] = act^T @ dy
        let dw2 = matmul_ex(ctx, act, &dy, true, false)?;
        // d_act[b, f] = dy @ w2^T, then ReLU backward mask
        let d_act = matmul_ex(ctx, &dy, &w2, false, true)?;
        let d_pre = activation_bwd(ctx, &d_act, pre, ActivationOp::Relu)?;
        // dw1[h, f] = x^T @ d_pre
        let dw1 = matmul_ex(ctx, x, &d_pre, true, false)?;
        // dx[b, h] = dy + d_pre @ w1^T (residual + MLP path)
        let dx_mlp = matmul_ex(ctx, &d_pre, &w1, false, true)?;
        let dx = add(ctx, &dy, &dx_mlp)?;

        Ok((dx, vec![dw1, dw2]))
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
    /// True when the entire step ran device-resident without D2H/H2D host roundtrips.
    pub device_resident_zero_host_copy: bool,
    /// Wall-clock milliseconds for the full forward + backward + optimizer step.
    pub step_elapsed_ms: f64,
}
