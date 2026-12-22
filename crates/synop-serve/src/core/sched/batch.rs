use core::sync::atomic::{AtomicU64, Ordering};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use synop_hal::{ForkEpochStamp, HalEventToken};
use super::{
    monotonic_now_ns, AsyncWakeHandle, PreemptionPolicy, RequestId, SeqExecPhase, SeqId, ServeError,
    ServeResult, WaitOutcome, AdmissionRequest, EngineCoreQueue, PreemptionActionItem,
    PreemptionCandidate, PreemptionCoordinator, TokenBudgetPlanner,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefillChunkItem {
    pub seq_id: SeqId,
    pub start_pos: u32,
    pub chunk_len: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodeStepItem {
    pub seq_id: SeqId,
    pub num_new_tokens: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RemoteKvAdmitItem {
    pub seq_id: SeqId,
    pub dma_fence: HalEventToken,
}

/// Immutable iteration output of `ContinuousBatchScheduler::plan_next_step`.
#[derive(Debug, Clone)]
pub struct StepSchedulePlan {
    pub iteration_id: u64,
    pub prefill_chunks: Vec<PrefillChunkItem>,
    pub decode_seqs: Vec<DecodeStepItem>,
    pub admitted_from_remote_kv: Vec<RemoteKvAdmitItem>,
    pub preemptions: Vec<PreemptionActionItem>,
    pub total_scheduled_tokens: u32,
    pub estimated_new_kv_pages: u32,
    pub estimated_new_state_slots: u32,
    pub budget_utilization_ppm: u32,
}

impl StepSchedulePlan {
    pub fn is_empty(&self) -> bool {
        self.prefill_chunks.is_empty()
            && self.decode_seqs.is_empty()
            && self.admitted_from_remote_kv.is_empty()
    }

    pub fn active_seq_count(&self) -> usize {
        self.prefill_chunks.len() + self.decode_seqs.len()
    }

    pub fn symbolic_step_dims(&self) -> (i64, i64, i64) {
        (
            self.active_seq_count() as i64,
            self.total_scheduled_tokens as i64,
            self.estimated_new_kv_pages as i64,
        )
    }
}

#[derive(Debug, Clone)]
struct SeqSchedState {
    req: AdmissionRequest,
    phase: SeqExecPhase,
    prompt_computed: u32,
    generated_tokens: u32,
    allocated_kv_pages: u32,
    dma_pin_count: u32,
    ready_layers_mask: [u64; 4], // supports up to 256 layers
    ready_layer_count: u16,
    last_remote_fence: Option<HalEventToken>,
    admitted_remote_pending: bool,
}

impl SeqSchedState {
    fn total_computed_tokens(&self) -> u32 {
        self.prompt_computed.saturating_add(self.generated_tokens)
    }
}

/// Iteration-level continuous batch scheduler combining chunked prefill, decode interleaving,
/// disaggregated `SeqLayerReady` 0.0ms admission, and DMA-pin-safe preemption.
pub struct ContinuousBatchScheduler {
    planner: TokenBudgetPlanner,
    preemption: PreemptionCoordinator,
    queue: Arc<EngineCoreQueue>,
    wakeup_handle: Arc<AsyncWakeHandle>,
    iteration_counter: AtomicU64,
    seqs: Mutex<HashMap<SeqId, SeqSchedState>>,
    fork_epoch: ForkEpochStamp,
}

impl ContinuousBatchScheduler {
    pub fn new(
        planner: TokenBudgetPlanner,
        queue: Arc<EngineCoreQueue>,
    ) -> ServeResult<Arc<Self>> {
        planner.validate()?;
        let wakeup_handle = Arc::clone(queue.wakeup_handle());
        Ok(Arc::new(Self {
            preemption: PreemptionCoordinator::from_planner(&planner),
            planner,
            queue,
            wakeup_handle,
            iteration_counter: AtomicU64::new(0),
            seqs: Mutex::new(HashMap::new()),
            fork_epoch: ForkEpochStamp::current(),
        }))
    }

    pub fn wait_for_event(&self, timeout: Option<Duration>) -> ServeResult<WaitOutcome> {
        self.fork_epoch
            .verify_current()
            .map_err(|(expected_epoch, actual_epoch)| ServeError::ForkedChildInvalid {
                expected_epoch,
                actual_epoch,
            })?;
        Ok(self.wakeup_handle.wait(timeout))
    }

    /// Invoked downward by `162::SeqLayerReady::deliver_to(&sched)` (P9-R5).
    /// Returns `Ok(true)` once all `total_layers` have arrived and the sequence transitions to `Decoding`.
    pub fn notify_seq_layer_ready(
        &self,
        _req_id: RequestId,
        seq_id: SeqId,
        layer_idx: u16,
        total_layers: u16,
        dma_fence: HalEventToken,
    ) -> ServeResult<bool> {
        if total_layers == 0 || layer_idx >= total_layers || total_layers > 256 {
            return Err(ServeError::LayerIndexOutOfBounds {
                layer_idx,
                total_layers,
            });
        }
        let mut seqs = self.seqs.lock().unwrap_or_else(|e| e.into_inner());
        let st = seqs
            .get_mut(&seq_id)
            .ok_or(ServeError::UnknownSequence(seq_id))?;
        let word = (layer_idx / 64) as usize;
        let bit = 1u64 << (layer_idx % 64);
        if (st.ready_layers_mask[word] & bit) != 0 {
            return Err(ServeError::DuplicateLayerReady { seq_id, layer_idx });
        }
        st.ready_layers_mask[word] |= bit;
        st.ready_layer_count += 1;
        st.last_remote_fence = Some(dma_fence);
        let all_ready = st.ready_layer_count >= total_layers;
        if all_ready && st.phase == SeqExecPhase::WaitingRemoteKv {
            st.prompt_computed = st.req.prompt_len();
            st.phase = SeqExecPhase::Decoding;
            st.admitted_remote_pending = true;
            drop(seqs);
            self.wakeup_handle.notify_one();
            return Ok(true);
        }
        Ok(false)
    }

    pub fn set_seq_dma_pin_count(&self, seq_id: SeqId, pin_count: u32) -> ServeResult<()> {
        let mut seqs = self.seqs.lock().unwrap_or_else(|e| e.into_inner());
        let st = seqs
            .get_mut(&seq_id)
            .ok_or(ServeError::UnknownSequence(seq_id))?;
        st.dma_pin_count = pin_count;
        Ok(())
    }

    pub fn get_request(&self, seq_id: SeqId) -> Option<AdmissionRequest> {
        self.seqs.lock().unwrap_or_else(|e| e.into_inner()).get(&seq_id).map(|s| s.req.clone())
    }

    pub fn sequence_phase(&self, seq_id: SeqId) -> Option<SeqExecPhase> {
        self.seqs.lock().unwrap_or_else(|e| e.into_inner()).get(&seq_id).map(|s| s.phase)
    }

    pub fn active_sequence_count(&self) -> usize {
        self.seqs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .filter(|s| !s.phase.is_terminal())
            .count()
    }

    /// Plans one iteration of continuous batching (decode-priority + chunked prefill + DMA-safe preemption).
    pub fn plan_next_step(
        &self,
        available_kv_pages: u32,
        available_host_swap_pages: u32,
        mut available_state_slots: u32,
    ) -> ServeResult<StepSchedulePlan> {
        let iteration_id = self.iteration_counter.fetch_add(1, Ordering::Relaxed) + 1;
        let mut seqs = self.seqs.lock().unwrap_or_else(|e| e.into_inner());

        // 1. Prune cancelled requests from active map.
        for st in seqs.values_mut() {
            if !st.phase.is_terminal() && self.queue.is_cancelled(st.req.req_id) {
                st.phase = SeqExecPhase::Cancelled;
                self.queue.release_tenant_slot(st.req.tenant_id);
            }
        }

        // 2. Admit new requests from EngineCoreQueue up to max_running_seqs.
        let active_cnt = seqs.values().filter(|s| !s.phase.is_terminal()).count();
        let admit_cap = (self.planner.max_running_seqs as usize).saturating_sub(active_cnt);
        let mut newly_admitted = Vec::new();
        if admit_cap > 0 {
            self.queue.drain_pending(admit_cap, &mut newly_admitted);
        }
        let mut estimated_new_state_slots = 0u32;
        for req in newly_admitted {
            if req.requires_hybrid_state {
                if available_state_slots == 0 {
                    // Put back in queue if state slots are exhausted.
                    let _ = self.queue.submit(req);
                    continue;
                }
                available_state_slots -= 1;
                estimated_new_state_slots += 1;
            }
            let init_phase = if req.disagg_peer_id.is_some() {
                SeqExecPhase::WaitingRemoteKv
            } else {
                SeqExecPhase::PrefillChunked
            };
            seqs.insert(
                req.seq_id,
                SeqSchedState {
                    req,
                    phase: init_phase,
                    prompt_computed: 0,
                    generated_tokens: 0,
                    allocated_kv_pages: 0,
                    dma_pin_count: 0,
                    ready_layers_mask: [0; 4],
                    ready_layer_count: 0,
                    last_remote_fence: None,
                    admitted_remote_pending: false,
                },
            );
        }

        let mut rem_budget = self.planner.step_token_budget;
        let mut avail_pages = available_kv_pages;
        let mut decode_seqs = Vec::new();
        let mut prefill_chunks = Vec::new();
        let mut admitted_from_remote_kv = Vec::new();
        let mut preemptions = Vec::new();
        let mut est_new_kv_pages = 0u32;

        // Collect active sequence IDs ordered by (priority DESC, arrival ASC).
        let mut ordered_ids: Vec<(SeqId, u8, u64)> = seqs
            .values()
            .filter(|s| s.phase.is_active_on_device())
            .map(|s| (s.req.seq_id, s.req.priority, s.req.arrival_ns))
            .collect();
        ordered_ids.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.2.cmp(&b.2)));

        // 3. Schedule Decode sequences first (low TPOT latency).
        for &(sid, _, _) in &ordered_ids {
            if rem_budget == 0 {
                break;
            }
            let Some(st) = seqs.get_mut(&sid) else {
                continue;
            };
            if st.phase != SeqExecPhase::Decoding {
                continue;
            }
            if st.admitted_remote_pending {
                if let Some(fence) = st.last_remote_fence {
                    admitted_from_remote_kv.push(RemoteKvAdmitItem {
                        seq_id: sid,
                        dma_fence: fence,
                    });
                }
                st.admitted_remote_pending = false;
            }
            let need = self
                .planner
                .additional_pages_needed(st.total_computed_tokens(), 1);
            if need > avail_pages {
                // Attempt DMA-pin-safe preemption to satisfy deficit.
                let cands: Vec<PreemptionCandidate> = seqs
                    .values()
                    .filter(|c| c.req.seq_id != sid && c.phase.is_active_on_device())
                    .map(|c| PreemptionCandidate {
                        seq_id: c.req.seq_id,
                        priority: c.req.priority,
                        arrival_ns: c.req.arrival_ns,
                        computed_tokens: c.total_computed_tokens(),
                        kv_pages: c.allocated_kv_pages,
                        is_dma_pinned: c.dma_pin_count > 0,
                    })
                    .collect();
                let deficit = need.saturating_sub(avail_pages);
                let (acts, freed) =
                    self.preemption
                        .plan_preemptions(&cands, deficit, available_host_swap_pages);
                if freed >= deficit {
                    for act in &acts {
                        if let Some(v) = seqs.get_mut(&act.seq_id) {
                            v.phase = if act.policy == PreemptionPolicy::SwapToHostPinned {
                                SeqExecPhase::SwappedOut
                            } else {
                                v.prompt_computed = 0;
                                v.allocated_kv_pages = 0;
                                SeqExecPhase::PrefillChunked
                            };
                        }
                    }
                    avail_pages = avail_pages.saturating_add(freed);
                    preemptions.extend(acts);
                } else {
                    continue;
                }
            }
            avail_pages = avail_pages.saturating_sub(need);
            est_new_kv_pages = est_new_kv_pages.saturating_add(need);
            rem_budget = rem_budget.saturating_sub(1);
            decode_seqs.push(DecodeStepItem {
                seq_id: sid,
                num_new_tokens: 1,
            });
        }

        // 4. Schedule Chunked Prefill sequences with remaining token budget.
        let mut batched_prefills = 0u32;
        for &(sid, _, _) in &ordered_ids {
            if rem_budget == 0 || batched_prefills >= self.planner.max_num_batched_prefills {
                break;
            }
            let Some(st) = seqs.get(&sid) else {
                continue;
            };
            if st.phase != SeqExecPhase::PrefillChunked {
                continue;
            }
            let rem_prompt = st.req.prompt_len().saturating_sub(st.prompt_computed);
            let chunk = self.planner.compute_prefill_chunk(
                rem_prompt,
                st.prompt_computed,
                rem_budget,
                avail_pages,
            );
            if chunk == 0 {
                continue;
            }
            let need = self
                .planner
                .additional_pages_needed(st.prompt_computed, chunk);
            avail_pages = avail_pages.saturating_sub(need);
            est_new_kv_pages = est_new_kv_pages.saturating_add(need);
            rem_budget = rem_budget.saturating_sub(chunk);
            batched_prefills += 1;
            prefill_chunks.push(PrefillChunkItem {
                seq_id: sid,
                start_pos: st.prompt_computed,
                chunk_len: chunk,
            });
        }

        let total_scheduled_tokens = self.planner.step_token_budget.saturating_sub(rem_budget);
        let budget_utilization_ppm = ((total_scheduled_tokens as u64 * 1_000_000)
            / (self.planner.step_token_budget.max(1) as u64)) as u32;

        Ok(StepSchedulePlan {
            iteration_id,
            prefill_chunks,
            decode_seqs,
            admitted_from_remote_kv,
            preemptions,
            total_scheduled_tokens,
            estimated_new_kv_pages: est_new_kv_pages,
            estimated_new_state_slots,
            budget_utilization_ppm,
        })
    }

    pub fn commit_step_progress(
        &self,
        seq_id: SeqId,
        prompt_tokens_advanced: u32,
        decode_tokens_added: u32,
        allocated_kv_pages: u32,
        finished: bool,
    ) -> ServeResult<()> {
        let mut seqs = self.seqs.lock().unwrap_or_else(|e| e.into_inner());
        let st = seqs
            .get_mut(&seq_id)
            .ok_or(ServeError::UnknownSequence(seq_id))?;
        st.prompt_computed = st
            .prompt_computed
            .saturating_add(prompt_tokens_advanced)
            .min(st.req.prompt_len());
        st.generated_tokens = st.generated_tokens.saturating_add(decode_tokens_added);
        st.allocated_kv_pages = allocated_kv_pages;
        if finished || st.generated_tokens >= st.req.max_new_tokens {
            st.phase = SeqExecPhase::Completed;
            self.queue.release_tenant_slot(st.req.tenant_id);
        } else if st.phase == SeqExecPhase::PrefillChunked
            && st.prompt_computed >= st.req.prompt_len()
        {
            st.phase = SeqExecPhase::Decoding;
        }
        Ok(())
    }

    /// Isolates a failed disaggregated peer: cancels ONLY sequences waiting on `peer_id`
    /// and requeues them for local prefill with 0.0ms blast radius to surviving sequences.
    pub fn peer_abort_reschedule(&self, peer_id: u32) -> ServeResult<Vec<(RequestId, SeqId)>> {
        let mut seqs = self.seqs.lock().unwrap_or_else(|e| e.into_inner());
        let mut affected_ids = Vec::new();
        let mut affected_reqs = Vec::new();
        for st in seqs.values_mut() {
            if st.req.disagg_peer_id == Some(peer_id) && !st.phase.is_terminal() {
                st.phase = SeqExecPhase::PeerAbortedReschedule;
                affected_ids.push((st.req.req_id, st.req.seq_id));
                affected_reqs.push(st.req.clone());
            }
        }
        for &(_, sid) in &affected_ids {
            seqs.remove(&sid);
        }
        drop(seqs);
        if !affected_reqs.is_empty() {
            self.queue.requeue_peer_aborted(peer_id, affected_reqs)?;
        }
        Ok(affected_ids)
    }

    pub const fn planner(&self) -> &TokenBudgetPlanner {
        &self.planner
    }

    pub fn queue(&self) -> &Arc<EngineCoreQueue> {
        &self.queue
    }

    pub fn current_iteration(&self) -> u64 {
        self.iteration_counter.load(Ordering::Relaxed)
    }

    pub fn now_ns() -> u64 {
        monotonic_now_ns()
    }
}
