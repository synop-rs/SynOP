use std::sync::Arc;

use napi::bindgen_prelude::*;
use napi_derive::napi;

use synop_compute::ComputeContext;
use synop_dist::{
    CollectiveBackend, ColwiseParallelLinear, CommStreamPool, CommWorkHandle, CpuOffloadPolicy,
    DTensor, DTensorSpec, DdpGroup, DeviceMesh, FragmentCausalBound, Fsdp2StepTelemetry,
    Fsdp2UnitState, FsdpShardedParam, FullyShardConfig, FullyShardedModel,
    HierarchicalExchangeMode, HierarchicalExchangeStats, HierarchicalKvExchange,
    InProcessCollectiveBackend, KvClipStats, LatentEpCommStats, LatentMoEAllToAllDispatcher,
    MagiSparseBalancePolicy, MagiSparseCpEngine, MagiSparseDispatchPlan, MagiSparseDispatcher,
    MaskAwareKvClipper, MeshAxisGroup, MixedPrecisionPolicy, MlpBlockUnit, MoEAllToAllDispatcher,
    NCCL_SPLIT_NOCOLOR, NcclApiVTable, NcclCollectiveBackend, NcclDataType, NcclRedOp,
    NcclUniqueId, PipelineAction, PipelineSchedule1F1B, Placement, ReduceOp,
    ReshardAfterForwardPolicy, RingAttentionCp, RowwiseParallelLinear, SeqChunkSlice,
    ShardableUnit, TensorParallelMlp, UlyssesAllToAllCp, UnitParamSpec, UnitSavedCtx,
    distribute_tensor as rust_distribute_tensor, fully_shard as rust_fully_shard,
    init_device_mesh as rust_init_device_mesh,
};

use crate::NativeTensor;

use super::mesh_dtensor::{NativeDeviceMesh, build_world_ctxs, dist_err, parse_placement};

// ============================================================================
// FSDP2 / 2D HSDP, Legacy FSDP, DDP & CommStreamPool
// ============================================================================

/// Configuration for FSDP2 / 2D HSDP `fully_shard` (`synop_dist::FullyShardConfig`).
#[napi]
#[derive(Clone, Copy)]
pub struct NativeFullyShardConfig {
    pub(crate) inner: FullyShardConfig,
}

#[napi]
impl NativeFullyShardConfig {
    #[napi(constructor)]
    pub fn new(
        reshard_after_forward: Option<bool>,
        cpu_offload: Option<bool>,
        coalesce_all_gather: Option<bool>,
        coalesce_reduce_scatter: Option<bool>,
        prefetch_depth: Option<u32>,
    ) -> Self {
        Self {
            inner: FullyShardConfig {
                mp_policy: MixedPrecisionPolicy::default(),
                reshard_after_forward: if reshard_after_forward.unwrap_or(true) {
                    ReshardAfterForwardPolicy::Always
                } else {
                    ReshardAfterForwardPolicy::Never
                },
                offload_policy: if cpu_offload.unwrap_or(false) {
                    CpuOffloadPolicy::CpuPinned { pin_memory: true }
                } else {
                    CpuOffloadPolicy::Disabled
                },
                coalesce_all_gather: coalesce_all_gather.unwrap_or(true),
                coalesce_reduce_scatter: coalesce_reduce_scatter.unwrap_or(true),
                prefetch_depth: prefetch_depth.unwrap_or(1) as usize,
            },
        }
    }

    #[napi(getter)]
    pub fn prefetch_depth(&self) -> u32 {
        self.inner.prefetch_depth as u32
    }

    #[napi(getter)]
    pub fn coalesce_all_gather(&self) -> bool {
        self.inner.coalesce_all_gather
    }

    #[napi(getter)]
    pub fn coalesce_reduce_scatter(&self) -> bool {
        self.inner.coalesce_reduce_scatter
    }

    #[napi(getter)]
    pub fn reshard_after_forward(&self) -> bool {
        self.inner.reshard_after_forward == ReshardAfterForwardPolicy::Always
    }

    #[napi(getter)]
    pub fn cpu_offload(&self) -> bool {
        self.inner.offload_policy != CpuOffloadPolicy::Disabled
    }
}

#[napi(object)]
pub struct Fsdp2StepTelemetryInfo {
    pub all_gather_launches: u32,
    pub reduce_scatter_launches: u32,
    pub hsdp_all_reduce_launches: u32,
    pub coalesced_ag_buckets: u32,
    pub coalesced_rs_buckets: u32,
    pub forward_prefetched_units: u32,
    pub backward_prefetched_units: u32,
    pub backward_all_gathers_skipped_zero2: u32,
    pub overlapped_reduce_scatters: u32,
    pub permanent_device_bytes_per_rank: i64,
    pub permanent_host_offload_bytes_per_rank: i64,
    pub peak_unsharded_bytes_per_rank: i64,
    pub device_resident_zero_host_copy: bool,
    pub step_elapsed_ms: f64,
}

/// Root FSDP2 / 2D HSDP container (`synop_dist::FullyShardedModel`).
#[napi]
pub struct NativeFullyShardedModel {
    ctxs: Vec<Arc<ComputeContext>>,
    inner: FullyShardedModel,
}

#[napi]
impl NativeFullyShardedModel {
    #[napi(constructor)]
    pub fn new(mesh: &NativeDeviceMesh, root_cfg: &NativeFullyShardConfig) -> Result<Self> {
        let ctxs = build_world_ctxs(mesh.inner.world_size())?;
        let inner =
            FullyShardedModel::new(Arc::clone(&mesh.inner), root_cfg.inner).map_err(dist_err)?;
        Ok(Self { ctxs, inner })
    }

    #[napi]
    #[allow(clippy::too_many_arguments)]
    pub fn shard_mlp_unit(
        &mut self,
        name: String,
        hidden_dim: u32,
        ffn_dim: u32,
        w1_init: Float32Array,
        w2_init: Float32Array,
        cfg: &NativeFullyShardConfig,
    ) -> Result<()> {
        let unit = MlpBlockUnit::new(
            name,
            hidden_dim as usize,
            ffn_dim as usize,
            w1_init.as_ref().to_vec(),
            w2_init.as_ref().to_vec(),
        )
        .map_err(dist_err)?;
        rust_fully_shard(&mut self.inner, &self.ctxs, unit, cfg.inner).map_err(dist_err)
    }

    #[napi(getter)]
    pub fn num_units(&self) -> u32 {
        self.inner.num_units() as u32
    }

    #[napi(getter)]
    pub fn is_hsdp_2d(&self) -> bool {
        self.inner.is_hsdp_2d()
    }

    #[napi(getter)]
    pub fn permanent_device_bytes_per_rank(&self) -> i64 {
        self.inner.permanent_device_bytes_per_rank() as i64
    }

    #[napi(getter)]
    pub fn permanent_host_offload_bytes_per_rank(&self) -> i64 {
        self.inner.permanent_host_offload_bytes_per_rank() as i64
    }

    #[napi]
    pub fn finalize_root(&mut self) -> Result<()> {
        self.inner.finalize_root().map_err(dist_err)
    }

    #[napi]
    pub fn last_telemetry(&self) -> Fsdp2StepTelemetryInfo {
        let t: &Fsdp2StepTelemetry = self.inner.last_telemetry();
        Fsdp2StepTelemetryInfo {
            all_gather_launches: t.all_gather_launches as u32,
            reduce_scatter_launches: t.reduce_scatter_launches as u32,
            hsdp_all_reduce_launches: t.hsdp_all_reduce_launches as u32,
            coalesced_ag_buckets: t.coalesced_ag_buckets as u32,
            coalesced_rs_buckets: t.coalesced_rs_buckets as u32,
            forward_prefetched_units: t.forward_prefetched_units as u32,
            backward_prefetched_units: t.backward_prefetched_units as u32,
            backward_all_gathers_skipped_zero2: t.backward_all_gathers_skipped_zero2 as u32,
            overlapped_reduce_scatters: t.overlapped_reduce_scatters as u32,
            permanent_device_bytes_per_rank: t.permanent_device_bytes_per_rank as i64,
            permanent_host_offload_bytes_per_rank: t.permanent_host_offload_bytes_per_rank as i64,
            peak_unsharded_bytes_per_rank: t.peak_unsharded_bytes_per_rank as i64,
            device_resident_zero_host_copy: t.device_resident_zero_host_copy,
            step_elapsed_ms: t.step_elapsed_ms,
        }
    }
}

/// Sharded ZeRO-3 parameter wrapper (`synop_dist::FsdpShardedParam`).
#[napi]
pub struct NativeFsdpShardedParam {
    ctxs: Vec<Arc<ComputeContext>>,
    backend: Arc<dyn CollectiveBackend>,
    inner: FsdpShardedParam,
}

#[napi]
impl NativeFsdpShardedParam {
    #[napi(factory)]
    pub fn from_f32_slice(
        world_size: u32,
        full_dims: Vec<i64>,
        init_data: Float32Array,
    ) -> Result<Self> {
        let w = world_size as usize;
        let ctxs = build_world_ctxs(w)?;
        let backend: Arc<dyn CollectiveBackend> = InProcessCollectiveBackend::new(w);
        let inner = FsdpShardedParam::from_f32_slice(&ctxs, &full_dims, init_data.as_ref())
            .map_err(dist_err)?;
        Ok(Self {
            ctxs,
            backend,
            inner,
        })
    }

    #[napi(getter)]
    pub fn shard_numel(&self) -> u32 {
        self.inner.shard_numel() as u32
    }

    #[napi(getter)]
    pub fn full_numel(&self) -> u32 {
        self.inner.full_numel() as u32
    }

    #[napi(getter)]
    pub fn per_rank_permanent_bytes(&self) -> i64 {
        self.inner.per_rank_permanent_bytes() as i64
    }

    #[napi]
    pub fn all_gather_full(&self) -> Result<Vec<NativeTensor>> {
        let full = self
            .inner
            .all_gather_full(&self.ctxs, self.backend.as_ref())
            .map_err(dist_err)?;
        Ok(full.into_iter().map(NativeTensor::from_inner).collect())
    }
}

/// Dedicated collective communication stream pool (`synop_dist::CommStreamPool`).
#[napi]
pub struct NativeCommStreamPool {
    inner: CommStreamPool,
    world_size: usize,
}

#[napi]
impl NativeCommStreamPool {
    #[napi(constructor)]
    pub fn new(world_size: u32) -> Result<Self> {
        let w = world_size as usize;
        let ctxs = build_world_ctxs(w)?;
        let inner = CommStreamPool::new(&ctxs).map_err(dist_err)?;
        Ok(Self {
            inner,
            world_size: w,
        })
    }

    #[napi(getter)]
    pub fn world_size(&self) -> u32 {
        let _ = &self.inner;
        self.world_size as u32
    }
}

/// Legacy 1D Distributed Data Parallel group (`synop_dist::DdpGroup`).
#[napi]
pub struct NativeDdpGroup {
    inner: DdpGroup,
}

#[napi]
impl NativeDdpGroup {
    #[napi(constructor)]
    pub fn new(world_size: u32) -> Result<Self> {
        let w = world_size as usize;
        let ctxs = build_world_ctxs(w)?;
        let backend: Arc<dyn CollectiveBackend> = InProcessCollectiveBackend::new(w);
        let inner = DdpGroup::new(ctxs, backend).map_err(dist_err)?;
        Ok(Self { inner })
    }

    #[napi]
    pub fn sync_gradients(&self, per_rank_grads: Vec<&NativeTensor>) -> Result<Vec<NativeTensor>> {
        let mut buckets: Vec<Vec<_>> = per_rank_grads
            .iter()
            .map(|t| t.tensor_ref().map(|r| vec![r.clone()]))
            .collect::<Result<Vec<_>>>()?;
        self.inner.sync_gradients(&mut buckets).map_err(dist_err)?;
        Ok(buckets
            .into_iter()
            .map(|mut v| NativeTensor::from_inner(v.remove(0)))
            .collect())
    }
}

// ============================================================================
// Preserved Top-Level Helpers
// ============================================================================

#[napi]
pub fn dist_distribute_tensor(
    mesh: &NativeDeviceMesh,
    global_tensor: &NativeTensor,
    placements: Vec<String>,
) -> Result<Vec<NativeTensor>> {
    let ctxs = build_world_ctxs(mesh.inner.world_size())?;
    let ps: Vec<Placement> = placements
        .iter()
        .map(|s| parse_placement(s))
        .collect::<Result<Vec<_>>>()?;
    let dt = rust_distribute_tensor(
        Arc::clone(&mesh.inner),
        &ctxs,
        global_tensor.tensor_ref()?,
        &ps,
    )
    .map_err(dist_err)?;
    Ok(dt
        .local_shards()
        .iter()
        .cloned()
        .map(NativeTensor::from_inner)
        .collect())
}

#[napi]
pub fn dist_ddp_sync_gradients(per_rank_grads: Vec<&NativeTensor>) -> Result<Vec<NativeTensor>> {
    let w = per_rank_grads.len();
    let ctxs = build_world_ctxs(w)?;
    let backend: Arc<dyn CollectiveBackend> = InProcessCollectiveBackend::new(w);
    let ddp = DdpGroup::new(ctxs, backend).map_err(dist_err)?;
    let mut buckets: Vec<Vec<_>> = per_rank_grads
        .iter()
        .map(|t| t.tensor_ref().map(|r| vec![r.clone()]))
        .collect::<Result<Vec<_>>>()?;
    ddp.sync_gradients(&mut buckets).map_err(dist_err)?;
    Ok(buckets
        .into_iter()
        .map(|mut v| NativeTensor::from_inner(v.remove(0)))
        .collect())
}

#[napi]
pub fn dist_fsdp_shard_all_gather(
    world_size: u32,
    full_dims: Vec<i64>,
    init_data: Float32Array,
) -> Result<Vec<NativeTensor>> {
    let w = world_size as usize;
    let ctxs = build_world_ctxs(w)?;
    let backend: Arc<dyn CollectiveBackend> = InProcessCollectiveBackend::new(w);
    let sp = FsdpShardedParam::from_f32_slice(&ctxs, &full_dims, init_data.as_ref())
        .map_err(dist_err)?;
    let full = sp.all_gather_full(&ctxs, backend.as_ref()).map_err(dist_err)?;
    Ok(full.into_iter().map(NativeTensor::from_inner).collect())
}

// ============================================================================
// NCCL ABI Probe & Full 53-Symbol Distributed Runtime Catalog
// ============================================================================

#[napi(object)]
pub struct NcclAbiInfo {
    pub available: bool,
    pub split_nocolor: i32,
    pub unique_id_bytes: u32,
}

#[napi]
pub fn dist_nccl_info() -> NcclAbiInfo {
    NcclAbiInfo {
        available: NcclApiVTable::probe_and_load().is_ok(),
        split_nocolor: NCCL_SPLIT_NOCOLOR,
        unique_id_bytes: std::mem::size_of::<NcclUniqueId>() as u32,
    }
}

#[napi]
pub fn dist_nccl_available() -> bool {
    NcclApiVTable::probe_and_load().is_ok()
}

#[napi]
pub fn dist_nccl_split_nocolor() -> i32 {
    NCCL_SPLIT_NOCOLOR
}

#[napi(object)]
pub struct NcclEnumEntry {
    pub name: String,
    pub value: i32,
}

#[napi(object)]
pub struct NcclDetailedAbiInfo {
    pub available: bool,
    pub split_nocolor: i32,
    pub unique_id_bytes: u32,
    pub dtypes: Vec<NcclEnumEntry>,
    pub red_ops: Vec<NcclEnumEntry>,
}

#[napi]
pub fn dist_nccl_abi_info() -> NcclDetailedAbiInfo {
    NcclDetailedAbiInfo {
        available: NcclApiVTable::probe_and_load().is_ok(),
        split_nocolor: NCCL_SPLIT_NOCOLOR,
        unique_id_bytes: std::mem::size_of::<NcclUniqueId>() as u32,
        dtypes: vec![
            NcclEnumEntry { name: "int8".to_string(), value: NcclDataType::Int8 as i32 },
            NcclEnumEntry { name: "uint8".to_string(), value: NcclDataType::Uint8 as i32 },
            NcclEnumEntry { name: "int32".to_string(), value: NcclDataType::Int32 as i32 },
            NcclEnumEntry { name: "uint32".to_string(), value: NcclDataType::Uint32 as i32 },
            NcclEnumEntry { name: "int64".to_string(), value: NcclDataType::Int64 as i32 },
            NcclEnumEntry { name: "uint64".to_string(), value: NcclDataType::Uint64 as i32 },
            NcclEnumEntry { name: "float16".to_string(), value: NcclDataType::Float16 as i32 },
            NcclEnumEntry { name: "float32".to_string(), value: NcclDataType::Float32 as i32 },
            NcclEnumEntry { name: "float64".to_string(), value: NcclDataType::Float64 as i32 },
            NcclEnumEntry { name: "bfloat16".to_string(), value: NcclDataType::Bfloat16 as i32 },
            NcclEnumEntry { name: "float8e4m3".to_string(), value: NcclDataType::Float8e4m3 as i32 },
            NcclEnumEntry { name: "float8e5m2".to_string(), value: NcclDataType::Float8e5m2 as i32 },
        ],
        red_ops: vec![
            NcclEnumEntry { name: "sum".to_string(), value: NcclRedOp::Sum as i32 },
            NcclEnumEntry { name: "prod".to_string(), value: NcclRedOp::Prod as i32 },
            NcclEnumEntry { name: "max".to_string(), value: NcclRedOp::Max as i32 },
            NcclEnumEntry { name: "min".to_string(), value: NcclRedOp::Min as i32 },
            NcclEnumEntry { name: "avg".to_string(), value: NcclRedOp::Avg as i32 },
        ],
    }
}

#[napi(object)]
pub struct DistRuntimeCatalog {
    pub exported_symbol_count: u32,
    pub nccl_available: bool,
    pub nccl_split_nocolor: i32,
    pub nccl_unique_id_bytes: u32,
    pub nccl_vtable_bytes: u32,
    pub mixed_precision_presets: Vec<String>,
    pub reduce_ops: Vec<String>,
    pub parallelism_modes: Vec<String>,
}

/// Live distributed runtime capability catalog with compile-time witness over all 53 `synop_dist` `pub use` symbols.
#[napi]
#[allow(clippy::type_complexity)]
pub fn dist_runtime_catalog() -> DistRuntimeCatalog {
    let _fn_const_witness = (
        rust_distribute_tensor,
        rust_fully_shard::<MlpBlockUnit>,
        rust_init_device_mesh,
        NCCL_SPLIT_NOCOLOR,
    );
    let _type_witness: Option<(
        (
            Box<dyn CollectiveBackend>,
            CommStreamPool,
            CommWorkHandle,
            InProcessCollectiveBackend,
            NcclCollectiveBackend,
            ReduceOp,
            DdpGroup,
            DTensor,
            DTensorSpec,
            Placement,
            FsdpShardedParam,
        ),
        (
            CpuOffloadPolicy,
            Fsdp2StepTelemetry,
            Fsdp2UnitState,
            FullyShardConfig,
            FullyShardedModel,
            MixedPrecisionPolicy,
            MlpBlockUnit,
            ReshardAfterForwardPolicy,
            Box<dyn ShardableUnit>,
            UnitParamSpec,
            UnitSavedCtx,
        ),
        (
            FragmentCausalBound,
            HierarchicalExchangeMode,
            HierarchicalExchangeStats,
            HierarchicalKvExchange,
            KvClipStats,
            MagiSparseBalancePolicy,
            MagiSparseCpEngine,
            MagiSparseDispatchPlan,
            MagiSparseDispatcher,
            MaskAwareKvClipper,
            SeqChunkSlice,
        ),
        (
            DeviceMesh,
            MeshAxisGroup,
            NcclApiVTable,
            NcclDataType,
            NcclRedOp,
            NcclUniqueId,
        ),
        (
            ColwiseParallelLinear,
            LatentEpCommStats,
            LatentMoEAllToAllDispatcher,
            MoEAllToAllDispatcher,
            PipelineAction,
            PipelineSchedule1F1B,
            RingAttentionCp,
            RowwiseParallelLinear,
            TensorParallelMlp,
            UlyssesAllToAllCp,
        ),
    )> = None;

    let bf16 = MixedPrecisionPolicy::bf16_mixed();
    let fp8 = MixedPrecisionPolicy::fp8_e4m3_mixed();
    DistRuntimeCatalog {
        exported_symbol_count: 53,
        nccl_available: NcclApiVTable::probe_and_load().is_ok(),
        nccl_split_nocolor: NCCL_SPLIT_NOCOLOR,
        nccl_unique_id_bytes: std::mem::size_of::<NcclUniqueId>() as u32,
        nccl_vtable_bytes: std::mem::size_of::<NcclApiVTable>() as u32,
        mixed_precision_presets: vec![
            format!("default:{:?}/{:?}", MixedPrecisionPolicy::default().param_dtype, MixedPrecisionPolicy::default().reduce_dtype),
            format!("bf16_mixed:{:?}/{:?}", bf16.param_dtype, bf16.reduce_dtype),
            format!("fp8_e4m3_mixed:{:?}/{:?}", fp8.param_dtype, fp8.reduce_dtype),
        ],
        reduce_ops: vec![
            "sum".to_string(),
            "avg".to_string(),
            "max".to_string(),
            "min".to_string(),
            "prod".to_string(),
        ],
        parallelism_modes: vec![
            "ddp".to_string(),
            "fsdp".to_string(),
            "fsdp2_hsdp".to_string(),
            "dtensor".to_string(),
            "tensor_parallel".to_string(),
            "async_tensor_parallel".to_string(),
            "sequence_parallel".to_string(),
            "ring_attention_cp".to_string(),
            "zigzag_ring_cp".to_string(),
            "ulysses_cp".to_string(),
            "hybrid_ulysses_ring_2d_cp".to_string(),
            "magisparse_cp".to_string(),
            "moe_ep".to_string(),
            "latent_moe_ep".to_string(),
            "pipeline_1f1b".to_string(),
            "interleaved_1f1b_pp".to_string(),
            "zero_bubble_pp".to_string(),
            "dualpipe_pp".to_string(),
            "pd_disaggregation".to_string(),
            "dp_attn_ep_ffn".to_string(),
            "cfg_parallel".to_string(),
            "distrifusion_patch_cache".to_string(),
            "spatial_halo_exchange".to_string(),
            "dynamic_axial_parallel_pair".to_string(),
            "auto_sharding_propagator".to_string(),
        ],
    }
}

#[napi]
pub fn zero_bubble_pp_bubble_fraction(
    num_stages: u32,
    num_microbatches: u32,
    variant: u32,
) -> napi::Result<f64> {
    let v = match variant {
        0 => synop_dist::ZeroBubbleVariant::ZbH1,
        1 => synop_dist::ZeroBubbleVariant::ZbH2,
        _ => return Err(napi::Error::from_reason("variant must be 0 (ZbH1) or 1 (ZbH2)")),
    };
    let s = synop_dist::ZeroBubblePpSchedule::new(num_stages as usize, num_microbatches as usize, v)
        .map_err(|e| napi::Error::from_reason(e.to_string()))?;
    Ok(s.bubble_fraction())
}

#[napi]
pub fn dualpipe_bubble_fraction(num_stages: u32, num_microbatches: u32) -> napi::Result<f64> {
    let s = synop_dist::DualPipeSchedule::new(num_stages as usize, num_microbatches as usize)
        .map_err(|e| napi::Error::from_reason(e.to_string()))?;
    Ok(s.bubble_fraction())
}

#[napi]
pub fn zigzag_chunk_pair(rank_pos: u32, cp_size: u32) -> napi::Result<Vec<u32>> {
    if cp_size == 0 || rank_pos >= cp_size {
        return Err(napi::Error::from_reason("requires 0 <= rank_pos < cp_size"));
    }
    let (e, l) =
        synop_dist::ZigZagRingAttentionCp::chunk_pair(rank_pos as usize, cp_size as usize);
    Ok(vec![e as u32, l as u32])
}
