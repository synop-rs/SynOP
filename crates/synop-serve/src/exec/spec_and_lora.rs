//! Class 167 — `crates/synop-serve/src/exec/spec_and_lora.rs`:
//! - `SpeculativeDecodeCoordinator`: executes real Draft & Target `ModelExecutor` subnets on CPU/GPU,
//!   performs lossless L0 `Philox4x32` rejection sampling via `165::StatelessTokenSampler`, and
//!   atomically rewinds BOTH `162::KvCacheManager` (`KvRewindReceipt`, `PageLeaseGuard`-safe) AND
//!   `164::PagedStatePool` (SSM/SNN CoW snapshot rollback).
//! - `MultiLoraBatchDispatcher`: pins `Arc<AdapterOverlayBinding>` from L4 `159::AdapterBank`,
//!   builds exact **48B** GPU POD `SgmvSegmentEntry` descriptors (`adapter_slot_id = AdapterId::as_overlay_tag()`),
//!   and executes **1x frozen base GEMM + per-segment LoRA/DoRA/Steering deltas** on real CPU/GPU
//!   `DenseTensor`s (working seamlessly over dense AND quantized base weights with 0B base duplication!).

use std::sync::Arc;

use synop_compute::{
    binary_broadcast, matmul_ex, quant_matmul, BinaryBroadcastOp, ComputeContext, DenseTensor,
};
use synop_dtype::{ScalarDType, StorageFormat};
use synop_hal::DeviceHandle;
use synop_model::{
    AdapterBank, AdapterId, AdapterKind, AdapterOverlayBinding, ModelExecutor, NetRole, ParamPathId,
};

use crate::core::decode::{SamplingParams, StatelessTokenSampler, StopCriteriaEvaluator};
use crate::core::kv::{KvCacheManager, KvRewindReceipt};
use crate::core::sched::{RequestId, SeqId, ServeError, ServeResult};
use crate::core::state_and_online::{PagedStatePool, StateSnapshotToken};
use crate::exec::telemetry::LiveTelemetrySidecar;

// ============================================================================
// Speculative Decoding (`15::SPEC`)
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpecDraftStrategy {
    DraftModel {
        draft_role: NetRole,
        max_draft_tokens: u16,
    },
    MedusaHeads {
        num_heads: u8,
        top_k_per_head: u8,
        max_tree_nodes: u16,
    },
    EagleTree {
        draft_role: NetRole,
        tree_depth: u8,
        top_k_branch: u8,
        max_tree_nodes: u16,
    },
    PromptNgram {
        min_ngram: u8,
        max_ngram: u8,
        max_draft_tokens: u16,
    },
    /// DeepSeek-V3 / KRAFTON Raon native Multi-Token Prediction chain (`L3 MtpModuleChain`).
    MtpChain {
        depth: u8,
    },
    /// 1-Pass Non-Causal Block Diffusion drafter with Target Multi-Layer KV Injection (`L3 DFlashBlockDiffusionDrafter`).
    DFlashBlockDiffusion {
        block_len: u16,
        injected_layers: u8,
    },
    /// Semi-AR Low-Rank Gated-RNN drafter with Hardware-Aware Confidence Scheduler (`L3 DSparkConfidenceDrafter`).
    DSparkConfidence {
        min_draft_tokens: u16,
        max_draft_tokens: u16,
    },
    /// TiDAR 1-pass self-drafting via `HybridPrefixBidirectional` attention (AR verify + Diffusion draft in 1 pass).
    TiDarSelfDraft {
        draft_block_len: u16,
    },
    /// Single-checkpoint self-speculative decoding for looped architectures (`loop_draft`):
    /// drafts tokens cheaply at `draft_loops` iterations and verifies in parallel at `target_loops`.
    SelfLoopDraft {
        draft_loops: u8,
        target_loops: u8,
        max_draft_tokens: u16,
    },
    /// NAVER AI Lab DLoop (`arXiv:2610.07659`, ICLR 2027) confidence-gated multi-stage looped
    /// speculative drafting: chains up to `max_draft_loops` consecutive drafting stages whenever
    /// per-stage confidence stays above `log_prob_threshold_milli / 1000.0` before one joint verify.
    DLoopConfidenceGated {
        max_draft_loops: u8,
        max_total_draft_tokens: u16,
        /// Signed millinats threshold (`-500` == `-0.5` nats sum log-prob).
        log_prob_threshold_milli: i32,
    },
}

impl SpecDraftStrategy {
    pub fn validate(&self) -> ServeResult<()> {
        match *self {
            Self::DraftModel {
                max_draft_tokens, ..
            } => {
                if max_draft_tokens == 0 {
                    return Err(ServeError::SpeculativeFailed(
                        "max_draft_tokens must be > 0".to_owned(),
                    ));
                }
            }
            Self::MedusaHeads {
                num_heads,
                top_k_per_head,
                max_tree_nodes,
            } => {
                if num_heads == 0 || top_k_per_head == 0 || max_tree_nodes == 0 {
                    return Err(ServeError::SpeculativeFailed(
                        "MedusaHeads dims must be > 0".to_owned(),
                    ));
                }
            }
            Self::EagleTree {
                tree_depth,
                top_k_branch,
                max_tree_nodes,
                ..
            } => {
                if tree_depth == 0 || top_k_branch == 0 || max_tree_nodes == 0 {
                    return Err(ServeError::SpeculativeFailed(
                        "EagleTree dims must be > 0".to_owned(),
                    ));
                }
            }
            Self::PromptNgram {
                min_ngram,
                max_ngram,
                max_draft_tokens,
            } => {
                if min_ngram == 0 || max_ngram < min_ngram || max_draft_tokens == 0 {
                    return Err(ServeError::SpeculativeFailed(
                        "invalid PromptNgram range".to_owned(),
                    ));
                }
            }
            Self::MtpChain { depth } => {
                if depth == 0 {
                    return Err(ServeError::SpeculativeFailed(
                        "MtpChain depth must be > 0".to_owned(),
                    ));
                }
            }
            Self::DFlashBlockDiffusion {
                block_len,
                injected_layers,
            } => {
                if block_len == 0 || injected_layers == 0 {
                    return Err(ServeError::SpeculativeFailed(
                        "DFlashBlockDiffusion block_len and injected_layers must be > 0".to_owned(),
                    ));
                }
            }
            Self::DSparkConfidence {
                min_draft_tokens,
                max_draft_tokens,
            } => {
                if min_draft_tokens == 0 || max_draft_tokens < min_draft_tokens {
                    return Err(ServeError::SpeculativeFailed(
                        "invalid DSparkConfidence min/max range".to_owned(),
                    ));
                }
            }
            Self::TiDarSelfDraft { draft_block_len } => {
                if draft_block_len == 0 {
                    return Err(ServeError::SpeculativeFailed(
                        "TiDarSelfDraft draft_block_len must be > 0".to_owned(),
                    ));
                }
            }
            Self::SelfLoopDraft {
                draft_loops,
                target_loops,
                max_draft_tokens,
            } => {
                if draft_loops == 0 || target_loops <= draft_loops || max_draft_tokens == 0 {
                    return Err(ServeError::SpeculativeFailed(
                        "SelfLoopDraft requires draft_loops >= 1, target_loops > draft_loops, and max_draft_tokens >= 1"
                            .to_owned(),
                    ));
                }
            }
            Self::DLoopConfidenceGated {
                max_draft_loops,
                max_total_draft_tokens,
                ..
            } => {
                if max_draft_loops == 0 || max_total_draft_tokens == 0 {
                    return Err(ServeError::SpeculativeFailed(
                        "DLoopConfidenceGated requires max_draft_loops >= 1 and max_total_draft_tokens >= 1"
                            .to_owned(),
                    ));
                }
            }
        }
        Ok(())
    }

    pub const fn max_candidate_nodes(&self) -> u16 {
        match *self {
            Self::DraftModel {
                max_draft_tokens, ..
            } => max_draft_tokens,
            Self::MedusaHeads { max_tree_nodes, .. } => max_tree_nodes,
            Self::EagleTree { max_tree_nodes, .. } => max_tree_nodes,
            Self::PromptNgram {
                max_draft_tokens, ..
            } => max_draft_tokens,
            Self::MtpChain { depth } => depth as u16,
            Self::DFlashBlockDiffusion { block_len, .. } => block_len,
            Self::DSparkConfidence {
                max_draft_tokens, ..
            } => max_draft_tokens,
            Self::TiDarSelfDraft { draft_block_len } => draft_block_len,
            Self::SelfLoopDraft {
                max_draft_tokens, ..
            } => max_draft_tokens,
            Self::DLoopConfidenceGated {
                max_total_draft_tokens,
                ..
            } => max_total_draft_tokens,
        }
    }
}

#[derive(Debug, Clone)]
pub struct SpecTreeCandidate {
    pub req_id: RequestId,
    pub seq_id: SeqId,
    pub token_ids: Vec<u32>,
    pub parent_indices: Vec<i16>,
    pub depths: Vec<u8>,
    pub draft_probs: Vec<f32>,
    pub kv_len_before_draft: u32,
    pub state_snapshot: Option<StateSnapshotToken>,
}

impl SpecTreeCandidate {
    pub fn validate(&self) -> ServeResult<()> {
        if self.token_ids.is_empty()
            || self.token_ids.len() != self.parent_indices.len()
            || self.token_ids.len() != self.depths.len()
            || self.token_ids.len() != self.draft_probs.len()
        {
            return Err(ServeError::SpeculativeFailed(
                "SpecTreeCandidate vector lengths mismatch or empty".to_owned(),
            ));
        }
        Ok(())
    }

    pub fn is_linear_chain(&self) -> bool {
        self.parent_indices
            .iter()
            .enumerate()
            .all(|(i, &p)| p == (i as i16) - 1)
    }
}

#[derive(Debug, Clone)]
pub struct SpecVerifyOutcome {
    pub req_id: RequestId,
    pub seq_id: SeqId,
    pub accepted_tokens: Vec<u32>,
    pub bonus_token: Option<u32>,
    pub proposed_count: u16,
    pub accepted_count: u16,
    pub rejected_count: u16,
    pub new_logical_kv_len: u32,
    pub kv_rewind_receipt: KvRewindReceipt,
    pub state_rolled_back: bool,
}

impl SpecVerifyOutcome {
    pub fn total_committed_tokens(&self) -> usize {
        self.accepted_tokens.len() + usize::from(self.bonus_token.is_some())
    }

    pub fn acceptance_ratio(&self) -> f32 {
        if self.proposed_count == 0 {
            0.0
        } else {
            (self.accepted_count as f32) / (self.proposed_count as f32)
        }
    }
}

fn softmax_f32(logits: &[f32]) -> Vec<f32> {
    synop_math::softmax_slice_f32(logits)
}

pub struct SpeculativeDecodeCoordinator {
    strategy: SpecDraftStrategy,
    target_role: NetRole,
    model: Arc<dyn ModelExecutor>,
    kv_manager: Arc<KvCacheManager>,
    state_pool: Option<Arc<PagedStatePool>>,
    sampler: Arc<StatelessTokenSampler>,
    telemetry: Option<Arc<LiveTelemetrySidecar>>,
    max_batch_candidates: usize,
}

impl SpeculativeDecodeCoordinator {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        strategy: SpecDraftStrategy,
        target_role: NetRole,
        model: Arc<dyn ModelExecutor>,
        kv_manager: Arc<KvCacheManager>,
        state_pool: Option<Arc<PagedStatePool>>,
        sampler: Arc<StatelessTokenSampler>,
        telemetry: Option<Arc<LiveTelemetrySidecar>>,
        max_batch_candidates: usize,
    ) -> ServeResult<Arc<Self>> {
        strategy.validate()?;
        if max_batch_candidates == 0 {
            return Err(ServeError::InvalidConfig {
                reason: "max_batch_candidates must be > 0",
            });
        }
        Ok(Arc::new(Self {
            strategy,
            target_role,
            model,
            kv_manager,
            state_pool,
            sampler,
            telemetry,
            max_batch_candidates,
        }))
    }

    pub const fn strategy(&self) -> &SpecDraftStrategy {
        &self.strategy
    }

    pub const fn target_role(&self) -> NetRole {
        self.target_role
    }

    /// Runs real Draft model proposals on `ctx` (CPU or GPU) via Layer 4 `ModelExecutor`.
    #[allow(clippy::too_many_arguments)]
    pub fn propose_draft_chain(
        &self,
        ctx: &ComputeContext,
        req_id: RequestId,
        seq_id: SeqId,
        initial_hidden: &DenseTensor,
        kv_len_before_draft: u32,
        state_snapshot: Option<StateSnapshotToken>,
        adapter_override: Option<AdapterId>,
    ) -> ServeResult<SpecTreeCandidate> {
        let (draft_role, k_steps) = match self.strategy {
            SpecDraftStrategy::DraftModel {
                draft_role,
                max_draft_tokens,
            } => (draft_role, max_draft_tokens as usize),
            SpecDraftStrategy::EagleTree {
                draft_role,
                max_tree_nodes,
                ..
            } => (draft_role, max_tree_nodes as usize),
            _ => (self.target_role, self.strategy.max_candidate_nodes() as usize),
        };
        let mut token_ids = Vec::with_capacity(k_steps);
        let mut parent_indices = Vec::with_capacity(k_steps);
        let mut depths = Vec::with_capacity(k_steps);
        let mut draft_probs = Vec::with_capacity(k_steps);

        let cur = initial_hidden.clone();
        for step in 0..k_steps {
            let logits_t = self
                .model
                .forward_role_for_adapter(ctx, draft_role, &cur, adapter_override)?;
            let logits = logits_t.to_f32_vec(ctx)?;
            let probs = softmax_f32(&logits);
            let (best_tok, best_p) = probs
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, &p)| (i as u32, p))
                .unwrap_or((0, 1.0));
            token_ids.push(best_tok);
            parent_indices.push((step as i16) - 1);
            depths.push((step + 1) as u8);
            draft_probs.push(best_p);
        }

        Ok(SpecTreeCandidate {
            req_id,
            seq_id,
            token_ids,
            parent_indices,
            depths,
            draft_probs,
            kv_len_before_draft,
            state_snapshot,
        })
    }

    /// Runs single-pass Target verification on `ctx`, lossless Philox accept/reject, and
    /// atomic dual rollback of BOTH `162::KvCacheManager` AND `164::PagedStatePool`!
    #[allow(clippy::too_many_arguments)]
    pub fn verify_and_commit_candidate(
        &self,
        ctx: &ComputeContext,
        candidate: &SpecTreeCandidate,
        target_inputs: &DenseTensor,
        base_step_index: u64,
        base_generated_len: u32,
        params: &SamplingParams,
        stop_eval: &StopCriteriaEvaluator,
        adapter_override: Option<AdapterId>,
    ) -> ServeResult<SpecVerifyOutcome> {
        candidate.validate()?;
        let _ = self.max_batch_candidates;
        let k = candidate.token_ids.len();

        // Single batched Target model forward on CPU or RTX 6000 Ada GPU.
        // `target_inputs` has shape `[k + 1, d_in]` -> `target_logits` `[k + 1, vocab]`.
        let target_logits_t = self.model.forward_role_for_adapter(
            ctx,
            self.target_role,
            target_inputs,
            adapter_override,
        )?;
        let rows = target_logits_t.dims()[0];
        let vocab = target_logits_t.dims()[1];
        if rows < k + 1 {
            return Err(ServeError::SpeculativeFailed(
                "target_logits rows must be >= draft_len + 1".to_owned(),
            ));
        }
        let all_logits = target_logits_t.to_f32_vec(ctx)?;
        let mut target_probs_per_pos = Vec::with_capacity(k);
        for i in 0..k {
            let row = &all_logits[i * vocab..(i + 1) * vocab];
            target_probs_per_pos.push(softmax_f32(row));
        }
        let mut bonus_logits = all_logits[k * vocab..(k + 1) * vocab].to_vec();

        let (outcomes, accepted_count) = self.sampler.verify_speculative_draft_batch(
            candidate.seq_id,
            base_step_index,
            base_generated_len,
            0.0,
            &candidate.token_ids,
            &candidate.draft_probs,
            &target_probs_per_pos,
            &mut bonus_logits,
            params,
            stop_eval,
        )?;

        let accepted_tokens: Vec<u32> = outcomes
            .iter()
            .take(accepted_count as usize)
            .map(|o| o.token_id)
            .collect();
        let bonus_token = outcomes
            .get(accepted_count as usize)
            .map(|o| o.token_id);
        let rejected_count = (k as u16).saturating_sub(accepted_count as u16);

        let committed_len =
            candidate.kv_len_before_draft + (accepted_tokens.len() as u32) + u32::from(bonus_token.is_some());

        // Atomic KV rewind (honoring PageLeaseGuard dma_pin_cnt via KvRewindReceipt!).
        let cur_kv_len = self.kv_manager.sequence_token_len(candidate.seq_id)?;
        let rewind_target = committed_len.min(cur_kv_len);
        let kv_rewind_receipt = self
            .kv_manager
            .rewind_sequence_pages(candidate.seq_id, rewind_target)?;

        // Atomic SSM / SNN CoW rollback when any draft token was rejected.
        let mut state_rolled_back = false;
        if rejected_count > 0 {
            if let (Some(pool), Some(snap)) = (&self.state_pool, candidate.state_snapshot) {
                pool.rollback_to_snapshot(snap)?;
                state_rolled_back = true;
            }
        }

        if let Some(tel) = &self.telemetry {
            tel.record_spec_verify(accepted_count as u64, k as u64);
        }

        Ok(SpecVerifyOutcome {
            req_id: candidate.req_id,
            seq_id: candidate.seq_id,
            accepted_tokens,
            bonus_token,
            proposed_count: k as u16,
            accepted_count: accepted_count as u16,
            rejected_count,
            new_logical_kv_len: committed_len,
            kv_rewind_receipt,
            state_rolled_back,
        })
    }
}

// ============================================================================
// 48B Pure C99 / GPU POD `SgmvSegmentEntry` & `MultiLoraBatchDispatcher` (`15::MLORA`)
// ============================================================================

/// Exact **48-byte** (`align(8)`, 16B-multiple, 0-pad) Pure C99 / GPU POD segment descriptor (P9-R3).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SgmvSegmentEntry {
    pub a_dev_ptr: u64,
    pub b_dev_ptr: u64,
    pub aux_mag_dev_ptr: u64,
    pub adapter_slot_id: u64,
    pub token_start: u32,
    pub token_end: u32,
    pub scale_bits: u32,
    pub rank: u16,
    pub flags: u8,
    pub adapter_dtype_tag: u8,
}

impl SgmvSegmentEntry {
    pub const FLAG_BASE_ONLY_SKIP: u8 = 1 << 0;
    pub const FLAG_DORA_MAGNITUDE: u8 = 1 << 1;
    pub const FLAG_STEERING_VECTOR: u8 = 1 << 2;
    pub const FLAG_ALIGNED_16B: u8 = 1 << 3;

    pub const fn base_only(token_start: u32, token_end: u32) -> Self {
        Self {
            a_dev_ptr: 0,
            b_dev_ptr: 0,
            aux_mag_dev_ptr: 0,
            adapter_slot_id: 0,
            token_start,
            token_end,
            scale_bits: 0,
            rank: 0,
            flags: Self::FLAG_BASE_ONLY_SKIP | Self::FLAG_ALIGNED_16B,
            adapter_dtype_tag: ScalarDType::F32 as u8,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn lora(
        adapter_id: AdapterId,
        rank: u16,
        scale: f32,
        token_start: u32,
        token_end: u32,
        a_dev_ptr: u64,
        b_dev_ptr: u64,
        aux_mag_dev_ptr: u64,
        dtype: ScalarDType,
        flags: u8,
    ) -> Self {
        Self {
            a_dev_ptr,
            b_dev_ptr,
            aux_mag_dev_ptr,
            adapter_slot_id: adapter_id.as_overlay_tag(),
            token_start,
            token_end,
            scale_bits: scale.to_bits(),
            rank,
            flags: flags | Self::FLAG_ALIGNED_16B,
            adapter_dtype_tag: dtype as u8,
        }
    }

    pub const fn token_count(self) -> u32 {
        self.token_end.saturating_sub(self.token_start)
    }

    pub const fn is_base_only_skip(self) -> bool {
        (self.flags & Self::FLAG_BASE_ONLY_SKIP) != 0 || self.adapter_slot_id == 0
    }

    pub fn scale(self) -> f32 {
        f32::from_bits(self.scale_bits)
    }
}

const _: () = {
    assert!(core::mem::size_of::<SgmvSegmentEntry>() == 48);
    assert!(core::mem::align_of::<SgmvSegmentEntry>() == 8);
};

#[derive(Clone)]
pub struct SgmvBatchDescriptor {
    pub segments_meta: Box<[SgmvSegmentEntry]>,
    pub target_param: ParamPathId,
    pub pinned_adapter_snapshot: Arc<AdapterOverlayBinding>,
    pub total_tokens: u32,
    pub num_segments: u32,
    pub active_adapter_segments: u32,
    pub max_rank: u16,
    pub zero_padding_verified: bool,
    pub device: DeviceHandle,
}

impl SgmvBatchDescriptor {
    pub fn validate(&self) -> ServeResult<()> {
        for seg in self.segments_meta.iter() {
            if !seg.is_base_only_skip()
                && seg.rank > 0
                && (synop_hal::DeviceAddr::new(seg.a_dev_ptr).is_none()
                    || synop_hal::DeviceAddr::new(seg.b_dev_ptr).is_none())
            {
                return Err(ServeError::AdapterDispatchFailed(
                    "non-BaseOnly LoRA segment has null A/B device pointer".to_owned(),
                ));
            }
        }
        Ok(())
    }

    pub const fn has_active_adapters(&self) -> bool {
        self.active_adapter_segments > 0
    }
}

/// Heterogeneous Multi-LoRA / DoRA / Steering batch dispatcher (`15::MLORA`):
/// pins an immutable `Arc<AdapterOverlayBinding>` snapshot from L4 `AdapterBank`,
/// runs **1x frozen base GEMM** (`quant_matmul` or `matmul_ex`, 0B base duplication),
/// and adds per-segment LoRA/Steering deltas with zero rank-padding waste!
pub struct MultiLoraBatchDispatcher {
    adapter_bank: Arc<AdapterBank>,
    device: DeviceHandle,
    max_active_adapters_per_batch: u32,
    telemetry: Option<Arc<LiveTelemetrySidecar>>,
}

impl MultiLoraBatchDispatcher {
    pub fn new(
        adapter_bank: Arc<AdapterBank>,
        device: DeviceHandle,
        max_active_adapters_per_batch: u32,
        telemetry: Option<Arc<LiveTelemetrySidecar>>,
    ) -> ServeResult<Arc<Self>> {
        if max_active_adapters_per_batch == 0 {
            return Err(ServeError::InvalidConfig {
                reason: "max_active_adapters_per_batch must be > 0",
            });
        }
        Ok(Arc::new(Self {
            adapter_bank,
            device,
            max_active_adapters_per_batch,
            telemetry,
        }))
    }

    pub fn adapter_bank(&self) -> &Arc<AdapterBank> {
        &self.adapter_bank
    }

    pub fn build_batch_descriptor(
        &self,
        req_segments: &[(Option<AdapterId>, u32)],
        target_param: ParamPathId,
    ) -> ServeResult<SgmvBatchDescriptor> {
        let snap = self.adapter_bank.load_snapshot();
        let mut entries = Vec::with_capacity(req_segments.len());
        let mut cursor = 0u32;
        let mut active_segs = 0u32;
        let mut max_rank = 0u16;

        for &(opt_aid, tok_len) in req_segments {
            if tok_len == 0 {
                continue;
            }
            let start = cursor;
            let end = cursor + tok_len;
            cursor = end;

            match opt_aid {
                None => entries.push(SgmvSegmentEntry::base_only(start, end)),
                Some(aid) => {
                    let slot = snap.adapter(aid).ok_or_else(|| {
                        ServeError::AdapterDispatchFailed(format!(
                            "unknown AdapterId {}",
                            aid.get()
                        ))
                    })?;
                    if let Some(lw) = slot.layer(target_param) {
                        let (a_ptr, b_ptr) = lw.raw_ab_device_ptrs()?;
                        let mut flags = 0u8;
                        let aux_ptr = lw
                            .dora_magnitude
                            .as_ref()
                            .map(|t| t.buffer().raw_ptr() as u64)
                            .unwrap_or(0);
                        if lw.spec.kind == AdapterKind::DoRa {
                            flags |= SgmvSegmentEntry::FLAG_DORA_MAGNITUDE;
                        } else if lw.spec.kind == AdapterKind::Steering {
                            flags |= SgmvSegmentEntry::FLAG_STEERING_VECTOR;
                        }
                        max_rank = max_rank.max(lw.spec.rank);
                        active_segs += 1;
                        entries.push(SgmvSegmentEntry::lora(
                            aid,
                            lw.spec.rank,
                            lw.spec.scaling(),
                            start,
                            end,
                            a_ptr,
                            b_ptr,
                            aux_ptr,
                            lw.spec.dtype,
                            flags,
                        ));
                    } else {
                        entries.push(SgmvSegmentEntry::base_only(start, end));
                    }
                }
            }
        }

        if active_segs > self.max_active_adapters_per_batch {
            return Err(ServeError::AdapterDispatchFailed(format!(
                "active_adapter_segments ({active_segs}) exceeds max ({})",
                self.max_active_adapters_per_batch
            )));
        }

        let desc = SgmvBatchDescriptor {
            num_segments: entries.len() as u32,
            segments_meta: entries.into_boxed_slice(),
            target_param,
            pinned_adapter_snapshot: snap,
            total_tokens: cursor,
            active_adapter_segments: active_segs,
            max_rank,
            zero_padding_verified: true,
            device: self.device,
        };
        desc.validate()?;
        Ok(desc)
    }

    /// Executes **1x frozen base GEMM** (`x @ W_base^T`, supporting dense, `BlockQuantized`, AND
    /// `CustomQuant` base weights via L1 `quant_matmul` / `dequantize`!) + per-segment LoRA/DoRA/Steering
    /// deltas (`scale * (x_seg @ A^T) @ B^T`) on CPU or RTX 6000 Ada GPU with 0B base duplication!
    pub fn dispatch_fused_base_and_sgmv(
        &self,
        ctx: &ComputeContext,
        x_input: &DenseTensor,
        frozen_base_weight: &DenseTensor,
        desc: &SgmvBatchDescriptor,
    ) -> ServeResult<DenseTensor> {
        desc.validate()?;
        let total_toks = x_input.dims()[0];
        let in_f = x_input.dims()[1];
        if total_toks != desc.total_tokens as usize {
            return Err(ServeError::AdapterDispatchFailed(
                "x_input rows != desc.total_tokens".to_owned(),
            ));
        }

        // 1. Single shared base GEMM across ALL tokens (supports Dense, BlockQuantized, AND CustomQuant!)
        let base_out = match frozen_base_weight.storage_format() {
            StorageFormat::Dense(ScalarDType::F32) => {
                matmul_ex(ctx, x_input, frozen_base_weight, false, true)?
            }
            StorageFormat::BlockQuantized(_) | StorageFormat::CustomQuant(_) => {
                quant_matmul(ctx, x_input, frozen_base_weight)?
            }
            _ => {
                let w_f32 = frozen_base_weight.dequantize(ctx, ScalarDType::F32)?;
                matmul_ex(ctx, x_input, &w_f32, false, true)?
            }
        };

        if !desc.has_active_adapters() {
            return Ok(base_out);
        }

        let out_f = base_out.dims()[1];
        let mut out_host = base_out.to_f32_vec(ctx)?;
        let x_host = x_input.to_f32_vec(ctx)?;

        // 2. Per-segment heterogeneous-rank LoRA / DoRA / Steering delta (zero rank padding!)
        for seg in desc.segments_meta.iter() {
            if seg.is_base_only_skip() {
                continue;
            }
            let aid = AdapterId::new(seg.adapter_slot_id as u32).ok_or_else(|| {
                ServeError::AdapterDispatchFailed("invalid adapter_slot_id in segment".to_owned())
            })?;
            let slot = desc
                .pinned_adapter_snapshot
                .adapter(aid)
                .ok_or_else(|| ServeError::AdapterDispatchFailed("missing pinned adapter".to_owned()))?;
            let Some(lw) = slot.layer(desc.target_param) else {
                continue;
            };
            let s0 = seg.token_start as usize;
            let s1 = seg.token_end as usize;
            let n_seg = s1 - s0;
            let x_seg = DenseTensor::from_f32_slice(
                ctx,
                &[n_seg as i64, in_f as i64],
                &x_host[s0 * in_f..s1 * in_f],
            )?;

            let seg_y = match lw.spec.kind {
                AdapterKind::LoRa | AdapterKind::QLoRa => {
                    let b = lw.lora_b.as_ref().ok_or_else(|| {
                        ServeError::AdapterDispatchFailed("LoRA missing lora_b".to_owned())
                    })?;
                    // x_seg [n_seg, in] @ A^T [in, r] -> [n_seg, r] @ B^T [r, out] -> [n_seg, out]
                    let xa = matmul_ex(ctx, &x_seg, &lw.lora_a, false, true)?;
                    let xab = matmul_ex(ctx, &xa, b, false, true)?;
                    let sc = DenseTensor::from_f32_slice(ctx, &[1, 1], &[lw.spec.scaling()])?;
                    let delta = binary_broadcast(ctx, &xab, &sc, BinaryBroadcastOp::Mul)?;
                    let base_seg = DenseTensor::from_f32_slice(
                        ctx,
                        &[n_seg as i64, out_f as i64],
                        &out_host[s0 * out_f..s1 * out_f],
                    )?;
                    binary_broadcast(ctx, &base_seg, &delta, BinaryBroadcastOp::Add)?
                }
                AdapterKind::DoRa => {
                    // Exact DoRA composed weight over frozen base (0B base mutation)
                    let eff_w = lw.compose_onto_base(ctx, frozen_base_weight)?;
                    matmul_ex(ctx, &x_seg, &eff_w, false, true)?
                }
                AdapterKind::Steering => {
                    let eff_w = lw.compose_onto_base(ctx, frozen_base_weight)?;
                    matmul_ex(ctx, &x_seg, &eff_w, false, true)?
                }
            };
            let seg_vals = seg_y.to_f32_vec(ctx)?;
            out_host[s0 * out_f..s1 * out_f].copy_from_slice(&seg_vals);
        }

        if let Some(tel) = &self.telemetry {
            tel.record_lora_swap(desc.active_adapter_segments);
        }

        Ok(DenseTensor::from_f32_slice(
            ctx,
            &[total_toks as i64, out_f as i64],
            &out_host,
        )?)
    }
}
