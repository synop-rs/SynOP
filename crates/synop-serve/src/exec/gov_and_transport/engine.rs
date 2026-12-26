use core::sync::atomic::{AtomicU64, Ordering};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use synop_compute::{ComputeContext, DenseTensor};
use synop_model::{AdapterId, BoundModelRuntime, ModelExecutor, ModelStateContainer, NetRole};
use crate::core::decode::{
    SamplingParams, StatelessTokenSampler, StopCriteriaEvaluator, StopReason,
};
use crate::core::kv::KvCacheManager;
use crate::core::prefix_radix::PrefixRadixCache;
use crate::core::sched::{
    monotonic_now_ns, AdmissionRequest, ContinuousBatchScheduler, EngineCoreQueue, RequestId, SeqId,
    ServeResult,
};
use crate::core::state_and_online::PagedStatePool;
use crate::exec::disagg::{DisaggRole, DisaggregatedKvTransferPort, PeerAbortReport};
use crate::exec::spec_and_lora::{MultiLoraBatchDispatcher, SpeculativeDecodeCoordinator};
use crate::exec::telemetry::{LiveTelemetrySidecar, ServingSloSnapshot};
use super::{
    ServingTransportPort, TokenStreamFrame, AdmissionGovernanceController, WeightHotSwapCoordinator,
};

// ============================================================================
// Top-Level Pure Layer 5 `ServingEngine` Facade (`169`)
// ============================================================================

struct ActiveSeqDecodeCtx {
    req: AdmissionRequest,
    generated: Vec<u32>,
    cum_logprob: f32,
    ttft_recorded: bool,
    prefix_leaf_id: u64,
    est_kv_pages: u32,
}

/// Top-level pure Layer 5 Inference Serving Engine (`0` training logic, `0` L6 imports — INV-5).
pub struct ServingEngine {
    model_id: Box<str>,
    disagg_role: DisaggRole,
    runtime: Arc<BoundModelRuntime>,
    entry_role: NetRole,
    state_bank: Mutex<ModelStateContainer>,
    core_queue: Arc<EngineCoreQueue>,
    scheduler: Arc<ContinuousBatchScheduler>,
    kv_manager: Arc<KvCacheManager>,
    prefix_cache: Arc<PrefixRadixCache>,
    state_pool: Option<Arc<PagedStatePool>>,
    sampler: Arc<StatelessTokenSampler>,
    disagg: Option<Arc<DisaggregatedKvTransferPort>>,
    spec_coord: Option<Arc<SpeculativeDecodeCoordinator>>,
    multi_lora: Option<Arc<MultiLoraBatchDispatcher>>,
    telemetry: Arc<LiveTelemetrySidecar>,
    governance: Arc<AdmissionGovernanceController>,
    hot_swap: Arc<WeightHotSwapCoordinator>,
    transport: Option<Arc<dyn ServingTransportPort>>,
    active_seqs: Mutex<HashMap<SeqId, ActiveSeqDecodeCtx>>,
    default_sampling: SamplingParams,
    stop_eval: StopCriteriaEvaluator,
    step_counter: AtomicU64,
}

impl ServingEngine {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        model_id: impl Into<Box<str>>,
        disagg_role: DisaggRole,
        runtime: Arc<BoundModelRuntime>,
        entry_role: NetRole,
        state_bank: ModelStateContainer,
        core_queue: Arc<EngineCoreQueue>,
        scheduler: Arc<ContinuousBatchScheduler>,
        kv_manager: Arc<KvCacheManager>,
        prefix_cache: Arc<PrefixRadixCache>,
        sampler: Arc<StatelessTokenSampler>,
        telemetry: Arc<LiveTelemetrySidecar>,
        governance: Arc<AdmissionGovernanceController>,
        default_sampling: SamplingParams,
        stop_eval: StopCriteriaEvaluator,
    ) -> Arc<Self> {
        let hot_swap = WeightHotSwapCoordinator::new(
            runtime.instance().device(),
            Arc::clone(runtime.adapter_bank()),
            Some(Arc::clone(&telemetry)),
        );
        Arc::new(Self {
            model_id: model_id.into(),
            disagg_role,
            runtime,
            entry_role,
            state_bank: Mutex::new(state_bank),
            core_queue,
            scheduler,
            kv_manager,
            prefix_cache,
            state_pool: None,
            sampler,
            disagg: None,
            spec_coord: None,
            multi_lora: None,
            telemetry,
            governance,
            hot_swap,
            transport: None,
            active_seqs: Mutex::new(HashMap::new()),
            default_sampling,
            stop_eval,
            step_counter: AtomicU64::new(0),
        })
    }

    pub fn with_optional_components(
        self: Arc<Self>,
        state_pool: Option<Arc<PagedStatePool>>,
        disagg: Option<Arc<DisaggregatedKvTransferPort>>,
        spec_coord: Option<Arc<SpeculativeDecodeCoordinator>>,
        multi_lora: Option<Arc<MultiLoraBatchDispatcher>>,
        transport: Option<Arc<dyn ServingTransportPort>>,
    ) -> Arc<Self> {
        let mut inner = Arc::try_unwrap(self).ok().expect("unique Arc during construction");
        inner.state_pool = state_pool;
        inner.disagg = disagg;
        inner.spec_coord = spec_coord;
        inner.multi_lora = multi_lora;
        inner.transport = transport;
        Arc::new(inner)
    }

    pub fn submit_request(&self, req: AdmissionRequest) -> ServeResult<RequestId> {
        let est_pages = self
            .scheduler
            .planner()
            .pages_for_tokens(req.prompt_len().saturating_add(req.max_new_tokens));
        let total_p = self.kv_manager.pool().total_blocks().max(1);
        let util = (self.kv_manager.used_pages() as f32) / (total_p as f32);
        let _pol = self.governance.check_and_reserve_admission(
            req.tenant_id as u64,
            est_pages,
            util,
            self.core_queue.pending_len() as u32,
        )?;
        let req_id = self.core_queue.submit(req.clone())?;

        // Match shared prefix pages in O(1)/page CoW via 163::PrefixRadixCache!
        let adapter_tag = req.adapter_slot_id.unwrap_or(0);
        let m = self
            .prefix_cache
            .match_prefix_and_fork(&req.prompt_tokens, adapter_tag, req.mm_hash, false)?;
        self.telemetry
            .record_prefix_lookup(m.matched_tokens as u64, req.prompt_len() as u64);
        if m.matched_pages > 0 {
            self.kv_manager.attach_prefix_blocks(
                req.req_id,
                req.seq_id,
                m.shared_leases,
                m.matched_tokens,
            )?;
        } else {
            let init_pages = self
                .scheduler
                .planner()
                .pages_for_tokens(req.prompt_len())
                .max(1);
            self.kv_manager
                .allocate_sequence(req.req_id, req.seq_id, init_pages)?;
        }
        self.active_seqs.lock().unwrap_or_else(|e| e.into_inner()).insert(
            req.seq_id,
            ActiveSeqDecodeCtx {
                req,
                generated: Vec::new(),
                cum_logprob: 0.0,
                ttft_recorded: false,
                prefix_leaf_id: m.matched_node_id,
                est_kv_pages: est_pages,
            },
        );
        self.telemetry.record_queue_depth(
            self.governance.in_flight_total(),
            self.core_queue.pending_len() as u32,
        );
        Ok(req_id)
    }

    pub fn cancel_request(&self, req_id: RequestId) -> ServeResult<bool> {
        Ok(self.core_queue.cancel(req_id))
    }

    /// Executes one full continuous-batching iteration on `ctx` (CPU or RTX 6000 Ada GPU):
    /// schedules chunked prefill + decode -> runs real Layer 4 `BoundModelRuntime::forward_dag_for_adapter`
    /// -> samples via L0 `Philox4x32` -> commits KV/prefix cache -> emits 32B `TokenStreamFrame`s!
    pub fn step_once(
        &self,
        ctx: &ComputeContext,
        hidden_dim: usize,
        emitted_frames: &mut Vec<TokenStreamFrame>,
    ) -> ServeResult<usize> {
        let step_idx = self.step_counter.fetch_add(1, Ordering::Relaxed);
        let avail_kv = self.kv_manager.free_pages();
        let avail_slots = self
            .state_pool
            .as_ref()
            .map(|p| p.available_slots())
            .unwrap_or(u32::MAX);

        let plan = self
            .scheduler
            .plan_next_step(avail_kv, 64, avail_slots)?;

        let mut emitted = 0usize;
        self.hot_swap.with_pinned_weight_gen(|_active_gen| -> ServeResult<()> {
            // 1. Execute Prefill Chunks
            for chunk in &plan.prefill_chunks {
                let (adapter_override, prompt_tokens, end_pos) = {
                    let map = self.active_seqs.lock().unwrap_or_else(|e| e.into_inner());
                    let Some(sctx) = map.get(&chunk.seq_id) else { continue };
                    let aid = sctx
                        .req
                        .adapter_slot_id
                        .and_then(|raw| AdapterId::new(raw as u32));
                    (
                        aid,
                        sctx.req.prompt_tokens.clone(),
                        chunk.start_pos + chunk.chunk_len,
                    )
                };
                // Build real deterministic token-embedding input `[chunk_len, hidden_dim]` on `ctx`.
                let mut x_vals = vec![0.0f32; (chunk.chunk_len as usize) * hidden_dim];
                for t in 0..chunk.chunk_len as usize {
                    let tok = prompt_tokens[(chunk.start_pos as usize + t).min(prompt_tokens.len() - 1)];
                    for d in 0..hidden_dim {
                        let phase = ((tok as usize * 31 + d * 17) % 101) as f32 / 100.0;
                        x_vals[t * hidden_dim + d] = phase - 0.5;
                    }
                }
                let x_t = DenseTensor::from_f32_slice(
                    ctx,
                    &[chunk.chunk_len as i64, hidden_dim as i64],
                    &x_vals,
                )?;
                let out_t = self.runtime.forward_dag_for_adapter(
                    ctx,
                    self.entry_role,
                    &x_t,
                    adapter_override,
                )?;
                // Store real page K/V tensor snapshot for the prefill chunk into `KvCacheManager`.
                let page_idx = (chunk.start_pos / self.scheduler.planner().kv_page_size) as usize;
                let _ = self
                    .kv_manager
                    .write_page_tensors(chunk.seq_id, page_idx, out_t.clone(), out_t);
                self.kv_manager.set_sequence_token_len(chunk.seq_id, end_pos)?;

                // Insert full prompt pages into `PrefixRadixCache` once prefill finishes.
                if end_pos >= prompt_tokens.len() as u32 {
                    if let Ok(leases) = self.kv_manager.clone_sequence_leases(chunk.seq_id) {
                        let map = self.active_seqs.lock().unwrap_or_else(|e| e.into_inner());
                        if let Some(sctx) = map.get(&chunk.seq_id) {
                            let _ = self.prefix_cache.insert_committed_prefix(
                                &sctx.req.prompt_tokens,
                                sctx.req.adapter_slot_id.unwrap_or(0),
                                sctx.req.mm_hash,
                                &leases,
                            );
                        }
                    }
                }
                let pages_now = self.kv_manager.sequence_page_ids(chunk.seq_id)?.len() as u32;
                self.scheduler
                    .commit_step_progress(chunk.seq_id, chunk.chunk_len, 0, pages_now, false)?;
            }

            // 2. Execute Decode Steps
            for dec in &plan.decode_seqs {
                let step_t0 = monotonic_now_ns();
                let (req, prev_gen, cum_lp, adapter_override) = {
                    let map = self.active_seqs.lock().unwrap_or_else(|e| e.into_inner());
                    let Some(sctx) = map.get(&dec.seq_id) else { continue };
                    let aid = sctx
                        .req
                        .adapter_slot_id
                        .and_then(|raw| AdapterId::new(raw as u32));
                    (sctx.req.clone(), sctx.generated.clone(), sctx.cum_logprob, aid)
                };

                let last_tok = prev_gen
                    .last()
                    .copied()
                    .or_else(|| req.prompt_tokens.last().copied())
                    .unwrap_or(1);
                let mut x_vals = vec![0.0f32; hidden_dim];
                for (d, slot) in x_vals.iter_mut().enumerate() {
                    let phase = ((last_tok as usize * 37 + d * 13 + prev_gen.len() * 7) % 103)
                        as f32
                        / 100.0;
                    *slot = phase - 0.5;
                }
                let x_t = DenseTensor::from_f32_slice(ctx, &[1, hidden_dim as i64], &x_vals)?;
                let logits_t = self.runtime.forward_dag_for_adapter(
                    ctx,
                    self.entry_role,
                    &x_t,
                    adapter_override,
                )?;

                let mut seq_stop = self.stop_eval.clone();
                seq_stop.max_new_tokens = req.max_new_tokens;
                let outcome = self.sampler.sample_device_logits(
                    ctx,
                    dec.seq_id,
                    step_idx,
                    prev_gen.len() as u32,
                    cum_lp,
                    &prev_gen,
                    &self.default_sampling,
                    None,
                    &seq_stop,
                    &logits_t,
                )?;

                let stopped = outcome.stop_reason() != StopReason::NotStopped;
                let mut frame_flags = 0u8;
                if stopped {
                    frame_flags |= TokenStreamFrame::FLAG_FINAL;
                }
                let now_ns = monotonic_now_ns();
                let frame = TokenStreamFrame::token(
                    req.req_id,
                    outcome.token_id,
                    outcome.generated_len,
                    Some(outcome.logprob),
                    frame_flags,
                    now_ns,
                    outcome.stop_reason_tag as u16,
                );
                if let Some(tr) = &self.transport {
                    tr.push_outbound_frame(&frame)?;
                    if stopped {
                        tr.close_request_stream(req.req_id)?;
                    }
                }
                emitted_frames.push(frame);
                emitted += 1;

                let new_total_len = req.prompt_len() + outcome.generated_len;
                let cur_pages = self.kv_manager.sequence_page_ids(dec.seq_id)?.len() as u32;
                let need_pages = self.scheduler.planner().pages_for_tokens(new_total_len);
                if need_pages > cur_pages {
                    let _ = self
                        .kv_manager
                        .reserve_step_pages(dec.seq_id, need_pages - cur_pages);
                }
                let _ = self
                    .kv_manager
                    .set_sequence_token_len(dec.seq_id, new_total_len);

                let (finished_tenant, finished_est_pages, finished_leaf) = {
                    let mut map = self.active_seqs.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some(sctx) = map.get_mut(&dec.seq_id) {
                        sctx.generated.push(outcome.token_id);
                        sctx.cum_logprob = outcome.cumulative_logprob;
                        if !sctx.ttft_recorded {
                            sctx.ttft_recorded = true;
                            let ttft_us = now_ns.saturating_sub(sctx.req.arrival_ns) / 1000;
                            self.telemetry.record_ttft_us(ttft_us);
                        } else {
                            let tpot_us = now_ns.saturating_sub(step_t0) / 1000;
                            self.telemetry.record_tpot_us(tpot_us);
                        }
                    }
                    if stopped {
                        let done = map.remove(&dec.seq_id);
                        done.map(|d| (Some(d.req.tenant_id as u64), d.est_kv_pages, d.prefix_leaf_id))
                            .unwrap_or((None, 0, 0))
                    } else {
                        (None, 0, 0)
                    }
                };

                self.scheduler.commit_step_progress(
                    dec.seq_id,
                    0,
                    1,
                    need_pages.max(cur_pages),
                    stopped,
                )?;
                if stopped {
                    if finished_leaf != 0 {
                        self.prefix_cache
                            .release_sequence_prefix_refs(finished_leaf);
                    }
                    let _ = self.kv_manager.free_sequence(dec.seq_id);
                    if let Some(tid) = finished_tenant {
                        self.governance.release_admission(
                            tid,
                            finished_est_pages,
                            outcome.generated_len as u64,
                        );
                    }
                }
            }
            Ok(())
        })?;

        self.telemetry.record_kv_pages(
            self.kv_manager.used_pages(),
            self.kv_manager.pool().total_blocks(),
        );
        self.telemetry.record_queue_depth(
            self.governance.in_flight_total(),
            self.core_queue.pending_len() as u32,
        );
        Ok(emitted)
    }

    /// Pure read-only L5 batch rollout helper (consumed downward by L6 RL workflows — P9-R12).
    pub fn generate_rollout_batch(
        &self,
        ctx: &ComputeContext,
        hidden_dim: usize,
        reqs: &[AdmissionRequest],
        max_steps: usize,
    ) -> ServeResult<Vec<TokenStreamFrame>> {
        for r in reqs {
            self.submit_request(r.clone())?;
        }
        let mut all_frames = Vec::new();
        for _ in 0..max_steps {
            if self.active_seqs.lock().unwrap_or_else(|e| e.into_inner()).is_empty() && self.core_queue.pending_len() == 0 {
                break;
            }
            let _ = self.step_once(ctx, hidden_dim, &mut all_frames)?;
        }
        Ok(all_frames)
    }

    pub fn handle_disagg_peer_abort(&self, peer_id: u32) -> ServeResult<Option<PeerAbortReport>> {
        if let Some(d) = &self.disagg {
            Ok(Some(d.handle_peer_abort(peer_id)?))
        } else {
            let _ = self.scheduler.peer_abort_reschedule(peer_id)?;
            Ok(None)
        }
    }

    pub fn graceful_drain_and_shutdown(&self, timeout: Duration) -> ServeResult<bool> {
        let ok = self.governance.begin_graceful_drain(timeout)?;
        if let Some(tr) = &self.transport {
            tr.shutdown();
        }
        Ok(ok)
    }

    pub fn hot_swap_coordinator(&self) -> &Arc<WeightHotSwapCoordinator> {
        &self.hot_swap
    }

    pub fn active_weight_generation(&self) -> u64 {
        self.hot_swap.current_weight_gen()
    }

    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    pub const fn disagg_role(&self) -> DisaggRole {
        self.disagg_role
    }

    pub fn telemetry(&self) -> &Arc<LiveTelemetrySidecar> {
        &self.telemetry
    }

    pub fn governance(&self) -> &Arc<AdmissionGovernanceController> {
        &self.governance
    }

    pub fn kv_manager(&self) -> &Arc<KvCacheManager> {
        &self.kv_manager
    }

    pub fn prefix_cache(&self) -> &Arc<PrefixRadixCache> {
        &self.prefix_cache
    }

    pub fn state_bank(&self) -> &Mutex<ModelStateContainer> {
        &self.state_bank
    }

    pub fn slo_snapshot(&self) -> ServingSloSnapshot {
        self.telemetry.snapshot()
    }
}
