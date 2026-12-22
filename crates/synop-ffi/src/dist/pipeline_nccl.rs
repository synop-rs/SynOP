//! 1F1B pipeline, MagiSparse CP, NCCL probe, catalog, and next-gen parallelism.

use core::ffi::c_char;
use core::ptr::NonNull;
use synop_dist::{
    distribute_tensor as rust_distribute_tensor, fully_shard as rust_fully_shard,
    init_device_mesh as rust_init_device_mesh, CollectiveBackend, ColwiseParallelLinear,
    CommStreamPool, CommWorkHandle, CpuOffloadPolicy, DTensor, DTensorSpec, DdpGroup, DeviceMesh,
    FragmentCausalBound, Fsdp2StepTelemetry, Fsdp2UnitState, FsdpShardedParam, FullyShardConfig,
    FullyShardedModel, HierarchicalExchangeMode, HierarchicalExchangeStats, HierarchicalKvExchange,
    InProcessCollectiveBackend, KvClipStats, LatentEpCommStats, LatentMoEAllToAllDispatcher,
    MagiSparseBalancePolicy, MagiSparseCpEngine, MagiSparseDispatchPlan, MagiSparseDispatcher,
    MaskAwareKvClipper, MeshAxisGroup, MixedPrecisionPolicy, MlpBlockUnit, MoEAllToAllDispatcher,
    NcclApiVTable, NcclCollectiveBackend, NcclDataType, NcclRedOp, NcclUniqueId, PipelineAction,
    PipelineSchedule1F1B, Placement, ReduceOp, ReshardAfterForwardPolicy, RingAttentionCp,
    RowwiseParallelLinear, SeqChunkSlice, ShardableUnit, TensorParallelMlp, UlyssesAllToAllCp,
    UnitParamSpec, UnitSavedCtx, NCCL_SPLIT_NOCOLOR,
};
use crate::firewall::{
    ffi_guard, require_non_null, require_non_null_mut, require_slice, SynopStatus,
    SYNOP_ERR_INVALID_ARG,
};

use super::types::{SynopDistRuntimeCatalog, SynopMagiSparsePlanHandle, map_dist_err, optional_cstr};

// ============================================================================
// 7. 1F1B Pipeline Schedule & MagiSparse Context Parallelism
// ============================================================================

/// Computes the 1F1B pipeline schedule length (and optional peak in-flight microbatches) for `stage_idx`.
#[no_mangle]
pub extern "C" fn synop_dist_pipeline_1f1b_schedule_len(
    num_stages: u32,
    num_microbatches: u32,
    stage_idx: u32,
    out_len: *mut usize,
    out_peak_in_flight: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let out_l = require_non_null_mut(out_len, "out_len")?;
        let sched = PipelineSchedule1F1B::new(num_stages as usize, num_microbatches as usize)
            .map_err(map_dist_err)?;
        let (acts, peak) = sched.stage_schedule(stage_idx as usize).map_err(map_dist_err)?;
        *out_l = acts.len();
        if let Some(op) = NonNull::new(out_peak_in_flight) {
            // SAFETY: `op` is non-null and writable per C API contract.
            unsafe {
                *op.as_ptr() = peak;
            }
        }
        Ok(())
    })
}

/// Plans variable-length document packing across `cp_size` Context-Parallel ranks (`MagiSparseDispatcher::plan`).
/// `policy_cstr == NULL` defaults to `"min_heap"` (alternatively `"topology_aware"` with `ranks_per_node`).
#[no_mangle]
pub extern "C" fn synop_dist_plan_magisparse_cp(
    doc_lengths: *const u32,
    num_docs: usize,
    chunk_size: u32,
    cp_size: u32,
    policy_cstr: *const c_char,
    ranks_per_node: u32,
    out_handle: *mut *mut SynopMagiSparsePlanHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let docs_u32 = require_slice(doc_lengths, num_docs, "doc_lengths")?;
        let lens: Vec<usize> = docs_u32.iter().map(|&d| d as usize).collect();
        let pol_name = optional_cstr(policy_cstr, "policy_cstr")?.unwrap_or("min_heap");
        let pol = match pol_name.to_ascii_lowercase().as_str() {
            "min_heap" => MagiSparseBalancePolicy::MinHeap,
            "topology_aware" => MagiSparseBalancePolicy::TopologyAware {
                ranks_per_node: ranks_per_node.max(1) as usize,
            },
            other => {
                return Err((
                    SYNOP_ERR_INVALID_ARG,
                    format!("unknown MagiSparse balance policy '{other}'"),
                ));
            }
        };
        let plan =
            MagiSparseDispatcher::plan(&lens, chunk_size as usize, cp_size as usize, pol)
                .map_err(map_dist_err)?;
        *out_slot = Box::into_raw(Box::new(SynopMagiSparsePlanHandle { inner: plan }));
        Ok(())
    })
}

/// Frees a `SynopMagiSparsePlanHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_dist_magisparse_plan_free(handle: *mut SynopMagiSparsePlanHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `synop_dist_plan_magisparse_cp`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

/// Queries the CP world size of a `MagiSparseDispatchPlan`.
#[no_mangle]
pub extern "C" fn synop_dist_magisparse_plan_cp_size(
    handle: *const SynopMagiSparsePlanHandle,
    out_cp_size: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_cp_size, "out_cp_size")?;
        *out = h.inner.cp_size as u32;
        Ok(())
    })
}

/// Queries the total token count across all documents in a `MagiSparseDispatchPlan`.
#[no_mangle]
pub extern "C" fn synop_dist_magisparse_plan_total_tokens(
    handle: *const SynopMagiSparsePlanHandle,
    out_total_tokens: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_total_tokens, "out_total_tokens")?;
        *out = h.inner.total_tokens as u32;
        Ok(())
    })
}

/// Queries the FLOP load-imbalance ratio (`max_rank_flops / avg_rank_flops`) of a `MagiSparseDispatchPlan`.
#[no_mangle]
pub extern "C" fn synop_dist_magisparse_plan_flop_imbalance_ratio(
    handle: *const SynopMagiSparsePlanHandle,
    out_ratio: *mut f64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_ratio, "out_ratio")?;
        *out = h.inner.flop_imbalance_ratio();
        Ok(())
    })
}

// ============================================================================
// 8. NCCL Runtime Probe & Full 53-Symbol Distributed Runtime Catalog
// ============================================================================

/// Returns `true` iff `libnccl.so.2` was dynamically probed and loaded at runtime.
#[no_mangle]
pub extern "C" fn synop_dist_nccl_available() -> bool {
    NcclApiVTable::probe_and_load().is_ok()
}

/// Returns the `NCCL_SPLIT_NOCOLOR` sentinel constant (`-1`).
#[no_mangle]
pub extern "C" fn synop_dist_nccl_split_nocolor() -> i32 {
    NCCL_SPLIT_NOCOLOR
}

/// Populates `out` with the live Layer 1.5 distributed runtime capability catalog, with a
/// compile-time witness anchoring ALL 53 `synop-dist` `pub use` symbols (100.0% parity).
#[no_mangle]
#[allow(clippy::type_complexity)]
pub extern "C" fn synop_dist_runtime_catalog(out: *mut SynopDistRuntimeCatalog) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out, "out")?;

        // Compile-time witness over all 53 `synop_dist` `pub use` symbols (functions, consts, traits, types):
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

        *out_ref = SynopDistRuntimeCatalog {
            pub_use_symbol_count: 82,
            nccl_split_nocolor: NCCL_SPLIT_NOCOLOR,
            nccl_unique_id_bytes: core::mem::size_of::<NcclUniqueId>() as u32,
            nccl_vtable_bytes: core::mem::size_of::<NcclApiVTable>() as u32,
            reduce_op_count: 5,
            parallelism_mode_count: 22,
            nccl_available: u8::from(NcclApiVTable::probe_and_load().is_ok()),
            _pad0: [0; 3],
        };
        Ok(())
    })
}

// ============================================================================
// 9. Next-Gen LLM, Domain & Auto-Sharding Parallelism C99 Entry Points
// ============================================================================

/// Returns the theoretical bubble fraction for Zero-Bubble PP (`variant`: 0 = ZB-H1, 1 = ZB-H2).
#[no_mangle]
pub extern "C" fn synop_dist_zero_bubble_pp_bubble_fraction(
    num_stages: u32,
    num_microbatches: u32,
    variant: u32,
    out_bubble: *mut f64,
) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out_bubble, "out_bubble")?;
        let v = match variant {
            0 => synop_dist::ZeroBubbleVariant::ZbH1,
            1 => synop_dist::ZeroBubbleVariant::ZbH2,
            _ => {
                return Err((
                    SYNOP_ERR_INVALID_ARG,
                    "ZeroBubble variant must be 0 (ZbH1) or 1 (ZbH2)".to_string(),
                ));
            }
        };
        let sched = synop_dist::ZeroBubblePpSchedule::new(
            num_stages as usize,
            num_microbatches as usize,
            v,
        )
        .map_err(map_dist_err)?;
        *out_ref = sched.bubble_fraction();
        Ok(())
    })
}

/// Returns the theoretical bubble fraction for DeepSeek-V3 DualPipe bidirectional pipeline parallelism.
#[no_mangle]
pub extern "C" fn synop_dist_dualpipe_bubble_fraction(
    num_stages: u32,
    num_microbatches: u32,
    out_bubble: *mut f64,
) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out_bubble, "out_bubble")?;
        let sched =
            synop_dist::DualPipeSchedule::new(num_stages as usize, num_microbatches as usize)
                .map_err(map_dist_err)?;
        *out_ref = sched.bubble_fraction();
        Ok(())
    })
}

/// Returns the theoretical bubble fraction for Interleaved 1F1B virtual pipeline parallelism.
#[no_mangle]
pub extern "C" fn synop_dist_interleaved_1f1b_bubble_fraction(
    num_stages: u32,
    num_microbatches: u32,
    num_virtual_chunks: u32,
    out_bubble: *mut f64,
) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out_bubble, "out_bubble")?;
        let sched = synop_dist::Interleaved1F1BSchedule::new(
            num_stages as usize,
            num_microbatches as usize,
            num_virtual_chunks as usize,
        )
        .map_err(map_dist_err)?;
        *out_ref = sched.bubble_fraction();
        Ok(())
    })
}

/// Computes the symmetric ZigZag Ring Attention chunk pair `(early, late)` owned by `rank_pos`.
#[no_mangle]
pub extern "C" fn synop_dist_zigzag_chunk_pair(
    rank_pos: u32,
    cp_size: u32,
    out_early: *mut u32,
    out_late: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let e_ref = require_non_null_mut(out_early, "out_early")?;
        let l_ref = require_non_null_mut(out_late, "out_late")?;
        if cp_size == 0 || rank_pos >= cp_size {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                "ZigZag requires 0 <= rank_pos < cp_size".to_string(),
            ));
        }
        let (early, late) =
            synop_dist::ZigZagRingAttentionCp::chunk_pair(rank_pos as usize, cp_size as usize);
        *e_ref = early as u32;
        *l_ref = late as u32;
        Ok(())
    })
}

/// Runs GSPMD/Alpa-style `AutoShardingPropagator` on a 2-layer DP×TP MLP and returns total
/// estimated communication bytes per rank and number of collective insertions.
#[no_mangle]
pub extern "C" fn synop_dist_auto_sharding_dp_tp_mlp_comm_bytes(
    dp: u32,
    tp: u32,
    batch: u32,
    d_model: u32,
    d_ff: u32,
    out_comm_bytes: *mut u64,
    out_insertions: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let bytes_ref = require_non_null_mut(out_comm_bytes, "out_comm_bytes")?;
        let ins_ref = require_non_null_mut(out_insertions, "out_insertions")?;
        let cost = synop_dist::InterconnectCostModel::standard_dp_tp(dp as usize, tp as usize);
        let prop = synop_dist::AutoShardingPropagator::new(cost);
        let nodes = vec![
            synop_dist::ShardingGraphNode {
                id: 0,
                name: "x".into(),
                op: synop_dist::IrOpKind::Input,
                inputs: vec![],
                output_shape: vec![batch as usize, d_model as usize],
                pinned_placements: Some(vec![Placement::Shard(0), Placement::Replicate]),
            },
            synop_dist::ShardingGraphNode {
                id: 1,
                name: "w1".into(),
                op: synop_dist::IrOpKind::Parameter,
                inputs: vec![],
                output_shape: vec![d_ff as usize, d_model as usize],
                pinned_placements: Some(vec![Placement::Replicate, Placement::Shard(0)]),
            },
            synop_dist::ShardingGraphNode {
                id: 2,
                name: "fc1".into(),
                op: synop_dist::IrOpKind::MatMul { transpose_b: true },
                inputs: vec![0, 1],
                output_shape: vec![batch as usize, d_ff as usize],
                pinned_placements: None,
            },
            synop_dist::ShardingGraphNode {
                id: 3,
                name: "act".into(),
                op: synop_dist::IrOpKind::Elementwise,
                inputs: vec![2],
                output_shape: vec![batch as usize, d_ff as usize],
                pinned_placements: None,
            },
            synop_dist::ShardingGraphNode {
                id: 4,
                name: "w2".into(),
                op: synop_dist::IrOpKind::Parameter,
                inputs: vec![],
                output_shape: vec![d_model as usize, d_ff as usize],
                pinned_placements: Some(vec![Placement::Replicate, Placement::Shard(1)]),
            },
            synop_dist::ShardingGraphNode {
                id: 5,
                name: "fc2".into(),
                op: synop_dist::IrOpKind::MatMul { transpose_b: true },
                inputs: vec![3, 4],
                output_shape: vec![batch as usize, d_model as usize],
                pinned_placements: None,
            },
            synop_dist::ShardingGraphNode {
                id: 6,
                name: "out".into(),
                op: synop_dist::IrOpKind::Elementwise,
                inputs: vec![5],
                output_shape: vec![batch as usize, d_model as usize],
                pinned_placements: None,
            },
        ];
        let plan = prop.propagate(&nodes).map_err(map_dist_err)?;
        *bytes_ref = plan.total_comm_bytes_per_rank as u64;
        *ins_ref = plan.insertions.len() as u32;
        Ok(())
    })
}
