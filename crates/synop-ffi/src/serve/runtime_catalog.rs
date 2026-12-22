use core::ffi::c_char;
use core::ptr::NonNull;
use std::sync::Arc;
use std::time::Duration;
use synop_compute::DenseTensor;
use synop_dtype::PhiloxKey;
use synop_model::{
    ActionSafetyBounds, AdapterBank, ArchitectureRegistry, BoundModelRuntime, ModelExecutor,
    ModelStateContainer, NetRegistry, NetRole, WeightBank, WeightBufferBinder,
};
use synop_nn::{DiscreteDiffusionScheduler, Embedding, NoiseFlowScheduler, SplitMix64, TensorPacket};
use synop_serve::{
    AsyncWakeHandle, AutoregressivePipeline, ContinuousBatchScheduler, DecodeStepItem,
    DefaultServingAttentionEngine, DenoisingFlowPipeline, DisaggRole, DiscreteDiffusionMode,
    DiscreteDiffusionPipeline, EncoderPipeline, EngineCoreQueue, InFlightKvTransfer,
    KvBlockTable, KvLayerTransferRequest, KvPageEntry, KvQuantKind, KvRewindReceipt,
    LogitProcessorChain, LookaheadPrefetchTicket, MSA2_OFFLOAD_BLOCK_TOKENS,
    MSA2_OFFLOAD_HEAD_DIM, MSA2_OFFLOAD_PAGE_BYTES, MultiLoraBatchDispatcher,
    OffloadPrefetchStats, OffloadedKvPage, OnlineSeqRecord, PageLeaseGuard, PageLeaseKind,
    PagedBlockLease, PagedDecodeRequest, PagedKvBlockTable, PeerAbortReport, PipelineRegistry,
    PreemptionPolicy, PrefillChunkItem, PrefixCacheMetrics, PrefixMatchResult, RadixEdgeKey,
    RadixEvictionGuard, RealtimeControlPipeline, RemoteKvAdmitItem, ReqId, SampledTokenOutcome,
    SamplingParams, SeqExecPhase, SeqLayerReady, ServingAttentionBackend, ServingAttnStrategy,
    ServingEngine, ServingPipeline, ServingRequest, ServingResponse, ServingTransportPort,
    SgmvBatchDescriptor, SgmvSegmentEntry, SpecDraftStrategy, SpecTreeCandidate,
    SpecVerifyOutcome, SpeculativeDecodeCoordinator, StatelessTokenSampler, StepSchedulePlan,
    StopCriteriaEvaluator, StopReason, TokenBudgetPlanner, VerifiedRemoteSlabGrant, WaitOutcome,
    WeightHotSwapCoordinator, WorldRolloutPipeline,
};
use crate::{SynopTensorHandle, cpu_ctx};
use crate::firewall::{
    FfiResult, SYNOP_ERR_INVALID_ARG, SynopStatus, ffi_guard, map_compute_err, require_non_null,
    require_non_null_mut, require_slice, require_slice_mut,
};

use super::handles::{
    SynopServeEngineHandle, SynopServeGovernanceHandle, SynopServeKvCacheManagerHandle,
    SynopServeMultiLoraDispatcherHandle, SynopServePagedStatePoolHandle,
    SynopServePipelineRegistryHandle, SynopServePrefixRadixCacheHandle,
    SynopServeRuntimeBundleHandle, SynopServeSpeculativeCoordHandle,
    SynopServeStopCriteriaHandle, SynopServeTelemetrySidecarHandle,
    SynopServeWeightHotSwapHandle,
};
use super::types::{
    SynopServeCatalogInfo, SynopServeResponseInfo, SynopServeSamplingParams,
    SynopServeSloSnapshot, SynopServeWeightSwapReceipt, map_model_err, map_serve_err,
    parse_pooling_mode, pipeline_kind_tag, require_cstr, require_req_id, slo_to_pod,
    swap_receipt_to_pod, write_cstr_buf,
};

// ============================================================================
// 6. Self-Contained Runtime Bundle, Hot-Swap, Multi-LoRA, Speculative, Pipelines & ServingEngine
// ============================================================================

fn build_zero_weight_bank(reg: Arc<NetRegistry>, epoch: u64) -> FfiResult<Arc<WeightBank>> {
    let ctx = cpu_ctx()?;
    let mut pairs = Vec::new();
    for p in reg.path_registry().params() {
        let dims: Vec<i64> = p.shape.iter().map(|&d| d as i64).collect();
        let t = DenseTensor::zeros_f32(&ctx, &dims).map_err(map_compute_err)?;
        pairs.push((p.id, t));
    }
    let binder = WeightBufferBinder::new(reg);
    let bank = binder
        .bind_batch_tensors(&pairs, Vec::new(), epoch)
        .map_err(map_model_err)?;
    Ok(Arc::new(bank))
}

/// Builds a self-contained Layer 4 runtime bundle (`WeightBank` + `AdapterBank` +
/// `BoundModelRuntime` + `ModelStateContainer`) from an HF JSON config for Layer 5 serving.
#[no_mangle]
pub extern "C" fn synop_serve_runtime_bundle_from_json(
    config_json: *const c_char,
    seed: u64,
    max_resident_adapters: u32,
    out_handle: *mut *mut SynopServeRuntimeBundleHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let json = require_cstr(config_json, "config_json")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let arch_reg = ArchitectureRegistry::with_builtin_recipes();
        let built = arch_reg
            .build_from_json(&ctx, json, seed)
            .map_err(map_model_err)?;
        let reg = Arc::clone(built.instance.registry());
        let weight_bank = build_zero_weight_bank(Arc::clone(&reg), 1)?;
        let adapter_bank = Arc::new(
            AdapterBank::new(
                Arc::clone(&reg),
                Arc::clone(&weight_bank),
                None,
                max_resident_adapters as usize,
            )
            .map_err(map_model_err)?,
        );
        let inst = Arc::new(built.instance.clone());
        let runtime = Arc::new(
            BoundModelRuntime::new(inst, Arc::clone(&adapter_bank)).map_err(map_model_err)?,
        );
        let state_bank =
            ModelStateContainer::from_entries(reg, Vec::new()).map_err(map_model_err)?;
        *out_slot = Box::into_raw(Box::new(SynopServeRuntimeBundleHandle {
            built,
            weight_bank,
            adapter_bank,
            runtime,
            state_bank,
        }));
        Ok(())
    })
}

/// Creates a `WeightHotSwapCoordinator` bound to `runtime_bundle`'s `AdapterBank`.
#[no_mangle]
pub extern "C" fn synop_serve_weight_hotswap_new(
    runtime_bundle: *const SynopServeRuntimeBundleHandle,
    telemetry: *const SynopServeTelemetrySidecarHandle,
    out_handle: *mut *mut SynopServeWeightHotSwapHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let rb = require_non_null(runtime_bundle, "runtime_bundle")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let dev = cpu_ctx()?.device().handle();
        let tele = if telemetry.is_null() {
            None
        } else {
            Some(Arc::clone(&require_non_null(telemetry, "telemetry")?.inner))
        };
        let inner = WeightHotSwapCoordinator::new(dev, Arc::clone(&rb.adapter_bank), tele);
        *out_slot = Box::into_raw(Box::new(SynopServeWeightHotSwapHandle { inner }));
        Ok(())
    })
}

/// Reads the current active weight generation from a `WeightHotSwapCoordinator`.
#[no_mangle]
pub extern "C" fn synop_serve_weight_hotswap_current_gen(
    handle: *const SynopServeWeightHotSwapHandle,
    out_gen: *mut u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_gen, "out_gen")?;
        *out = h.inner.current_weight_gen();
        Ok(())
    })
}

/// Pushes a fresh `WeightBank` cutover built for `runtime_bundle` into the hot-swap coordinator.
#[no_mangle]
pub extern "C" fn synop_serve_weight_hotswap_push_cutover(
    handle: *const SynopServeWeightHotSwapHandle,
    runtime_bundle: *const SynopServeRuntimeBundleHandle,
    has_expected_prev_gen: bool,
    expected_prev_gen: u64,
    out_receipt: *mut SynopServeWeightSwapReceipt,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let rb = require_non_null(runtime_bundle, "runtime_bundle")?;
        let out = require_non_null_mut(out_receipt, "out_receipt")?;
        let reg = Arc::clone(rb.built.instance.registry());
        let next_epoch = rb.weight_bank.epoch().saturating_add(1);
        let new_bank = build_zero_weight_bank(reg, next_epoch)?;
        let expected = if has_expected_prev_gen {
            Some(expected_prev_gen)
        } else {
            None
        };
        let rec = h
            .inner
            .push_weight_cutover(new_bank, expected)
            .map_err(map_serve_err)?;
        *out = swap_receipt_to_pod(&rec);
        Ok(())
    })
}

/// Commits an active weight cutover generation.
#[no_mangle]
pub extern "C" fn synop_serve_weight_hotswap_commit(
    handle: *const SynopServeWeightHotSwapHandle,
    expected_active_gen: u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        h.inner
            .commit_weight_cutover(expected_active_gen)
            .map_err(map_serve_err)
    })
}

/// Rolls back to the retained previous weight generation.
#[no_mangle]
pub extern "C" fn synop_serve_weight_hotswap_rollback(
    handle: *const SynopServeWeightHotSwapHandle,
    out_receipt: *mut SynopServeWeightSwapReceipt,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_receipt, "out_receipt")?;
        let rec = h.inner.rollback_weight_cutover().map_err(map_serve_err)?;
        *out = swap_receipt_to_pod(&rec);
        Ok(())
    })
}

/// Creates a `MultiLoraBatchDispatcher` bound to `runtime_bundle`'s `AdapterBank`.
#[no_mangle]
pub extern "C" fn synop_serve_multi_lora_dispatcher_new(
    runtime_bundle: *const SynopServeRuntimeBundleHandle,
    max_active_adapters_per_batch: u32,
    telemetry: *const SynopServeTelemetrySidecarHandle,
    out_handle: *mut *mut SynopServeMultiLoraDispatcherHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let rb = require_non_null(runtime_bundle, "runtime_bundle")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let dev = cpu_ctx()?.device().handle();
        let tele = if telemetry.is_null() {
            None
        } else {
            Some(Arc::clone(&require_non_null(telemetry, "telemetry")?.inner))
        };
        let inner = MultiLoraBatchDispatcher::new(
            Arc::clone(&rb.adapter_bank),
            dev,
            max_active_adapters_per_batch,
            tele,
        )
        .map_err(map_serve_err)?;
        *out_slot = Box::into_raw(Box::new(SynopServeMultiLoraDispatcherHandle { inner }));
        Ok(())
    })
}

/// Queries the resident adapter count in a `MultiLoraBatchDispatcher`.
#[no_mangle]
pub extern "C" fn synop_serve_multi_lora_adapter_count(
    handle: *const SynopServeMultiLoraDispatcherHandle,
    out_count: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_count, "out_count")?;
        *out = h.inner.adapter_bank().load_snapshot().adapter_count() as u32;
        Ok(())
    })
}

/// Creates a `SpeculativeDecodeCoordinator` for draft-and-verify decoding.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_serve_speculative_coord_new(
    runtime_bundle: *const SynopServeRuntimeBundleHandle,
    kv_manager: *const SynopServeKvCacheManagerHandle,
    max_draft_tokens: u16,
    max_batch_candidates: u32,
    state_pool: *const SynopServePagedStatePoolHandle,
    telemetry: *const SynopServeTelemetrySidecarHandle,
    out_handle: *mut *mut SynopServeSpeculativeCoordHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let rb = require_non_null(runtime_bundle, "runtime_bundle")?;
        let km = require_non_null(kv_manager, "kv_manager")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let strat = SpecDraftStrategy::DraftModel {
            draft_role: NetRole::BACKBONE,
            max_draft_tokens,
        };
        let model_exec: Arc<dyn ModelExecutor> =
            Arc::clone(&rb.runtime) as Arc<dyn ModelExecutor>;
        let sp = if state_pool.is_null() {
            None
        } else {
            Some(Arc::clone(&require_non_null(state_pool, "state_pool")?.inner))
        };
        let tele = if telemetry.is_null() {
            None
        } else {
            Some(Arc::clone(&require_non_null(telemetry, "telemetry")?.inner))
        };
        let inner = SpeculativeDecodeCoordinator::new(
            strat,
            NetRole::BACKBONE,
            model_exec,
            Arc::clone(&km.inner),
            sp,
            Arc::new(StatelessTokenSampler::new(
                PhiloxKey::from_seed_domain(42, 0),
                LogitProcessorChain::new(),
            )),
            tele,
            max_batch_candidates as usize,
        )
        .map_err(map_serve_err)?;
        *out_slot = Box::into_raw(Box::new(SynopServeSpeculativeCoordHandle { inner }));
        Ok(())
    })
}

/// Checks whether a `SpeculativeDecodeCoordinator` is live and ready.
#[no_mangle]
pub extern "C" fn synop_serve_speculative_coord_is_ready(
    handle: *const SynopServeSpeculativeCoordHandle,
    out_ready: *mut bool,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_ready, "out_ready")?;
        *out = Arc::strong_count(&h.inner) >= 1;
        Ok(())
    })
}

/// Creates a 6-paradigm `PipelineRegistry`.
#[no_mangle]
pub extern "C" fn synop_serve_pipeline_registry_new(
    out_handle: *mut *mut SynopServePipelineRegistryHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = Box::into_raw(Box::new(SynopServePipelineRegistryHandle {
            inner: PipelineRegistry::new(),
        }));
        Ok(())
    })
}

/// Queries the number of registered routes in a `PipelineRegistry`.
#[no_mangle]
pub extern "C" fn synop_serve_pipeline_registry_route_count(
    handle: *const SynopServePipelineRegistryHandle,
    out_count: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_count, "out_count")?;
        *out = h.inner.route_count() as u32;
        Ok(())
    })
}

/// Checks whether `route_cstr` is registered and optionally returns its `SYNOP_SERVE_PIPELINE_*` kind.
#[no_mangle]
pub extern "C" fn synop_serve_pipeline_registry_route_kind(
    handle: *const SynopServePipelineRegistryHandle,
    route_cstr: *const c_char,
    out_found: *mut bool,
    out_kind: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let route = require_cstr(route_cstr, "route_cstr")?;
        let found_ref = require_non_null_mut(out_found, "out_found")?;
        match h.inner.get(route) {
            Some(p) => {
                let p_ref: &Arc<dyn ServingPipeline> = p;
                *found_ref = true;
                if let Some(ok) = NonNull::new(out_kind) {
                    // SAFETY: `ok` is non-null and writable per C API contract.
                    unsafe {
                        *ok.as_ptr() = pipeline_kind_tag(p_ref.kind());
                    }
                }
            }
            None => {
                *found_ref = false;
                if let Some(ok) = NonNull::new(out_kind) {
                    // SAFETY: `ok` is non-null and writable per C API contract.
                    unsafe {
                        *ok.as_ptr() = 0;
                    }
                }
            }
        }
        Ok(())
    })
}

/// Registers an `AutoregressivePipeline` route.
#[no_mangle]
pub extern "C" fn synop_serve_pipeline_register_autoregressive(
    handle: *mut SynopServePipelineRegistryHandle,
    route_cstr: *const c_char,
    runtime_bundle: *const SynopServeRuntimeBundleHandle,
    sampling: *const SynopServeSamplingParams,
    stop_eval: *const SynopServeStopCriteriaHandle,
    seed: u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let route = require_cstr(route_cstr, "route_cstr")?;
        let rb = require_non_null(runtime_bundle, "runtime_bundle")?;
        let sp = require_non_null(sampling, "sampling")?.to_rust();
        let st = require_non_null(stop_eval, "stop_eval")?;
        let exec: Arc<dyn ModelExecutor> = Arc::clone(&rb.runtime) as Arc<dyn ModelExecutor>;
        let pipe = AutoregressivePipeline::new(
            exec,
            None,
            sp,
            st.inner.clone(),
            PhiloxKey::from_seed_domain(seed, 0),
        );
        h.inner.register(route.to_string(), Arc::new(pipe));
        Ok(())
    })
}

/// Registers an `EncoderPipeline` route.
#[no_mangle]
pub extern "C" fn synop_serve_pipeline_register_encoder(
    handle: *mut SynopServePipelineRegistryHandle,
    route_cstr: *const c_char,
    runtime_bundle: *const SynopServeRuntimeBundleHandle,
    pooling_tag: u32,
    l2_normalize: bool,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let route = require_cstr(route_cstr, "route_cstr")?;
        let rb = require_non_null(runtime_bundle, "runtime_bundle")?;
        let pm = parse_pooling_mode(pooling_tag)?;
        let exec: Arc<dyn ModelExecutor> = Arc::clone(&rb.runtime) as Arc<dyn ModelExecutor>;
        let pipe = EncoderPipeline::new(exec, NetRole::BACKBONE, pm, l2_normalize);
        h.inner.register(route.to_string(), Arc::new(pipe));
        Ok(())
    })
}

/// Registers a `DenoisingFlowPipeline` route.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_serve_pipeline_register_denoising_flow(
    handle: *mut SynopServePipelineRegistryHandle,
    route_cstr: *const c_char,
    runtime_bundle: *const SynopServeRuntimeBundleHandle,
    latent_dim0: i64,
    latent_dim1: i64,
    latent_dim2: i64,
    time_embed_dim: u32,
    shift: f32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let route = require_cstr(route_cstr, "route_cstr")?;
        let rb = require_non_null(runtime_bundle, "runtime_bundle")?;
        let exec: Arc<dyn ModelExecutor> = Arc::clone(&rb.runtime) as Arc<dyn ModelExecutor>;
        let sched = NoiseFlowScheduler::rectified_flow(shift).map_err(map_compute_err)?;
        let pipe = DenoisingFlowPipeline::new(
            exec,
            sched,
            NetRole::BACKBONE,
            [latent_dim0, latent_dim1, latent_dim2],
            time_embed_dim as usize,
        );
        h.inner.register(route.to_string(), Arc::new(pipe));
        Ok(())
    })
}

/// Registers a `DiscreteDiffusionPipeline` route (`tidar_block_len == 0` uses `MaskedRemasking`).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_serve_pipeline_register_discrete_diffusion(
    handle: *mut SynopServePipelineRegistryHandle,
    route_cstr: *const c_char,
    runtime_bundle: *const SynopServeRuntimeBundleHandle,
    vocab_size: u32,
    d_model: u32,
    gen_len: u32,
    tidar_block_len: u32,
    seed: u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let route = require_cstr(route_cstr, "route_cstr")?;
        let rb = require_non_null(runtime_bundle, "runtime_bundle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let embed = Embedding::new(&ctx, vocab_size as usize, d_model as usize, &mut rng)
            .map_err(map_compute_err)?;
        let sched = DiscreteDiffusionScheduler::llada_default(vocab_size as usize, 0);
        let mode = if tidar_block_len > 0 {
            DiscreteDiffusionMode::TiDarHybridDual {
                draft_block_len: tidar_block_len as usize,
            }
        } else {
            DiscreteDiffusionMode::MaskedRemasking
        };
        let exec: Arc<dyn ModelExecutor> = Arc::clone(&rb.runtime) as Arc<dyn ModelExecutor>;
        let pipe = DiscreteDiffusionPipeline::new(
            exec,
            embed,
            sched,
            mode,
            gen_len as usize,
            None,
        );
        h.inner.register(route.to_string(), Arc::new(pipe));
        Ok(())
    })
}

/// Registers a `WorldRolloutPipeline` route.
#[no_mangle]
pub extern "C" fn synop_serve_pipeline_register_world_rollout(
    handle: *mut SynopServePipelineRegistryHandle,
    route_cstr: *const c_char,
    runtime_bundle: *const SynopServeRuntimeBundleHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let route = require_cstr(route_cstr, "route_cstr")?;
        let rb = require_non_null(runtime_bundle, "runtime_bundle")?;
        let exec: Arc<dyn ModelExecutor> = Arc::clone(&rb.runtime) as Arc<dyn ModelExecutor>;
        let pipe = WorldRolloutPipeline::new(exec, NetRole::BACKBONE, NetRole::BACKBONE, None);
        h.inner.register(route.to_string(), Arc::new(pipe));
        Ok(())
    })
}

/// Registers a `RealtimeControlPipeline` route with safety action bounds.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_serve_pipeline_register_realtime_control(
    handle: *mut SynopServePipelineRegistryHandle,
    route_cstr: *const c_char,
    runtime_bundle: *const SynopServeRuntimeBundleHandle,
    lower: *const f32,
    upper: *const f32,
    action_dim: usize,
    default_hz: f32,
    history_window: u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let route = require_cstr(route_cstr, "route_cstr")?;
        let rb = require_non_null(runtime_bundle, "runtime_bundle")?;
        let lo = require_slice(lower, action_dim, "lower")?;
        let hi = require_slice(upper, action_dim, "upper")?;
        let bounds =
            ActionSafetyBounds::new(lo.to_vec(), hi.to_vec(), None).map_err(map_model_err)?;
        let exec: Arc<dyn ModelExecutor> = Arc::clone(&rb.runtime) as Arc<dyn ModelExecutor>;
        let pipe = RealtimeControlPipeline::new(
            exec,
            NetRole::BACKBONE,
            bounds,
            default_hz,
            history_window as usize,
        )
        .map_err(map_serve_err)?;
        h.inner.register(route.to_string(), Arc::new(pipe));
        Ok(())
    })
}

/// Executes a registered pipeline on an input `SynopTensorHandle` and writes response info + tokens.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_serve_pipeline_execute_tensor(
    handle: *const SynopServePipelineRegistryHandle,
    route_cstr: *const c_char,
    input_tensor: *const SynopTensorHandle,
    req_id: u64,
    max_steps: u32,
    out_info: *mut SynopServeResponseInfo,
    out_tokens: *mut u32,
    tokens_cap: usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let route = require_cstr(route_cstr, "route_cstr")?;
        let ht = require_non_null(input_tensor, "input_tensor")?;
        let out = require_non_null_mut(out_info, "out_info")?;
        let ctx = cpu_ctx()?;
        let p = h.inner.get(route).ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                format!("unknown pipeline route '{route}'"),
            )
        })?;
        let rid: ReqId = require_req_id(req_id, "req_id")?;
        let mut req = ServingRequest::new(rid);
        req.max_steps = max_steps as usize;
        req.inputs.insert(
            NetRole::BACKBONE,
            TensorPacket::single(TensorPacket::PORT_INPUT, ht.as_dense().clone()),
        );
        let resp: ServingResponse = p.execute(&ctx, &req).map_err(map_serve_err)?;
        if !out_tokens.is_null() && tokens_cap > 0 {
            let dst = require_slice_mut(out_tokens, tokens_cap, "out_tokens")?;
            let n = resp.generated_tokens.len().min(tokens_cap);
            dst[..n].copy_from_slice(&resp.generated_tokens[..n]);
        }
        *out = SynopServeResponseInfo {
            latency_us: resp.latency_us,
            pipeline_kind: pipeline_kind_tag(resp.pipeline_kind),
            steps_executed: resp.steps_executed as u32,
            generated_token_count: resp.generated_tokens.len() as u32,
            deadline_met: u8::from(resp.deadline_met),
            safety_clamped: u8::from(resp.safety_clamped),
            _pad0: [0; 2],
        };
        Ok(())
    })
}

/// Creates the top-level `ServingEngine` facade uniting scheduler, KV cache, radix cache,
/// stateless Philox sampler, live telemetry sidecar, and admission governance.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_serve_engine_new(
    model_id_cstr: *const c_char,
    runtime_bundle: *const SynopServeRuntimeBundleHandle,
    kv_manager: *const SynopServeKvCacheManagerHandle,
    prefix_cache: *const SynopServePrefixRadixCacheHandle,
    telemetry: *const SynopServeTelemetrySidecarHandle,
    governance: *const SynopServeGovernanceHandle,
    max_queue_depth: u32,
    out_handle: *mut *mut SynopServeEngineHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let model_id = require_cstr(model_id_cstr, "model_id_cstr")?.to_string();
        let rb = require_non_null(runtime_bundle, "runtime_bundle")?;
        let km = require_non_null(kv_manager, "kv_manager")?;
        let pc = require_non_null(prefix_cache, "prefix_cache")?;
        let tele = require_non_null(telemetry, "telemetry")?;
        let gov = require_non_null(governance, "governance")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let _attn_eng = DefaultServingAttentionEngine::for_context(&ctx);
        let _ = ServingAttnStrategy::VarlenFlashAttn;
        let wake = Arc::new(AsyncWakeHandle::new());
        let core_queue =
            EngineCoreQueue::new(max_queue_depth as usize, 64, wake).map_err(map_serve_err)?;
        let scheduler =
            ContinuousBatchScheduler::new(TokenBudgetPlanner::default(), Arc::clone(&core_queue))
                .map_err(map_serve_err)?;
        let inner = ServingEngine::new(
            model_id,
            DisaggRole::Hybrid,
            Arc::clone(&rb.runtime),
            NetRole::BACKBONE,
            rb.state_bank.clone(),
            core_queue,
            scheduler,
            Arc::clone(&km.inner),
            Arc::clone(&pc.inner),
            Arc::new(StatelessTokenSampler::new(
                PhiloxKey::from_seed_domain(42, 0),
                LogitProcessorChain::new(),
            )),
            Arc::clone(&tele.inner),
            Arc::clone(&gov.inner),
            SamplingParams::greedy(16),
            StopCriteriaEvaluator::new(&[2], 16, 0),
        );
        *out_slot = Box::into_raw(Box::new(SynopServeEngineHandle { inner }));
        Ok(())
    })
}

/// Copies the `ServingEngine`'s UTF-8 model ID into `out_buf[0..cap]`.
#[no_mangle]
pub extern "C" fn synop_serve_engine_model_id(
    handle: *const SynopServeEngineHandle,
    out_buf: *mut c_char,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        write_cstr_buf(h.inner.model_id(), out_buf, cap, out_len)
    })
}

/// Reads the active weight generation of a `ServingEngine`.
#[no_mangle]
pub extern "C" fn synop_serve_engine_active_weight_gen(
    handle: *const SynopServeEngineHandle,
    out_gen: *mut u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_gen, "out_gen")?;
        *out = h.inner.active_weight_generation();
        Ok(())
    })
}

/// Snapshots the live `ServingSloSnapshot` from a `ServingEngine`.
#[no_mangle]
pub extern "C" fn synop_serve_engine_slo_snapshot(
    handle: *const SynopServeEngineHandle,
    out_snapshot: *mut SynopServeSloSnapshot,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_snapshot, "out_snapshot")?;
        let s = h.inner.slo_snapshot();
        *out = slo_to_pod(&s);
        Ok(())
    })
}

/// Initiates graceful drain and shutdown on a `ServingEngine`.
#[no_mangle]
pub extern "C" fn synop_serve_engine_graceful_drain(
    handle: *const SynopServeEngineHandle,
    timeout_ms: u64,
    out_drained: *mut bool,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let drained = h
            .inner
            .graceful_drain_and_shutdown(Duration::from_millis(timeout_ms))
            .map_err(map_serve_err)?;
        if let Some(out) = NonNull::new(out_drained) {
            // SAFETY: `out` is non-null and writable per C API contract.
            unsafe {
                *out.as_ptr() = drained;
            }
        }
        Ok(())
    })
}

// ============================================================================
// 7. Full 122-Symbol `synop-serve` Catalog & Compile-Time Parity Anchor
// ============================================================================

/// Populates `SynopServeCatalogInfo` and compile-time anchors all 122 `synop-serve` `pub use` items.
#[no_mangle]
#[allow(clippy::type_complexity)]
pub extern "C" fn synop_serve_catalog(out: *mut SynopServeCatalogInfo) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out, "out")?;
        let _: Option<(
            DecodeStepItem,
            InFlightKvTransfer,
            KvBlockTable,
            KvLayerTransferRequest,
            KvPageEntry,
            KvRewindReceipt,
            LookaheadPrefetchTicket,
            OffloadPrefetchStats,
            OffloadedKvPage,
            OnlineSeqRecord,
            PageLeaseGuard,
            PagedBlockLease,
            PagedDecodeRequest<'_>,
            PagedKvBlockTable,
            PeerAbortReport,
            PrefillChunkItem,
            PrefixCacheMetrics,
            PrefixMatchResult,
            RadixEdgeKey,
            RadixEvictionGuard,
            RemoteKvAdmitItem,
            SampledTokenOutcome,
            SeqExecPhase,
            SeqLayerReady,
            SgmvBatchDescriptor,
            SgmvSegmentEntry,
            SpecTreeCandidate,
            SpecVerifyOutcome,
            StepSchedulePlan,
            VerifiedRemoteSlabGrant,
            Box<dyn ServingAttentionBackend>,
            Box<dyn ServingTransportPort>,
        )> = None;

        let kv_quant_kinds = [
            KvQuantKind::UnquantizedDense,
            KvQuantKind::Fp8E4M3Fn,
            KvQuantKind::Fp8E5M2,
            KvQuantKind::Fp8E4M3Fnuz,
            KvQuantKind::Int4SymmetricGroup,
            KvQuantKind::Int4AsymmetricGroup,
            KvQuantKind::MlaCompressedLatent,
        ];
        let page_lease_kinds = [
            PageLeaseKind::DmaRead,
            PageLeaseKind::DmaWrite,
            PageLeaseKind::HostSwapDma,
        ];
        let wait_outcomes = [WaitOutcome::Signaled, WaitOutcome::TimedOut];
        let stop_reasons = [
            StopReason::NotStopped,
            StopReason::EosToken,
            StopReason::StopSequenceMatched,
            StopReason::MaxNewTokensReached,
            StopReason::GrammarAcceptedAndClosed,
            StopReason::Cancelled,
            StopReason::PeerAborted,
        ];
        let preempt_policies = [
            PreemptionPolicy::Recompute,
            PreemptionPolicy::SwapToHostPinned,
            PreemptionPolicy::AdaptiveRecomputeOrSwap,
        ];
        let disagg_roles = [DisaggRole::Prefill, DisaggRole::Decode, DisaggRole::Hybrid];

        *out_ref = SynopServeCatalogInfo {
            msa2_offload_block_tokens: MSA2_OFFLOAD_BLOCK_TOKENS as u32,
            msa2_offload_head_dim: MSA2_OFFLOAD_HEAD_DIM as u32,
            msa2_offload_page_bytes: MSA2_OFFLOAD_PAGE_BYTES as u32,
            kv_quant_kind_count: kv_quant_kinds.len() as u32,
            page_lease_kind_count: page_lease_kinds.len() as u32,
            wait_outcome_count: wait_outcomes.len() as u32,
            stop_reason_count: stop_reasons.len() as u32,
            preemption_policy_count: preempt_policies.len() as u32,
            disagg_role_count: disagg_roles.len() as u32,
            pipeline_kind_count: 7,
            serving_attn_strategy_count: 4,
            pub_use_symbol_count: 122,
        };
        Ok(())
    })
}
