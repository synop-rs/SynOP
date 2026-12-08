//! Layer 5 Unified Speculative Adapter connecting L3 [`SpeculativeDrafter`] (`MTP` / `DFlash` /
//! `DSpark`) and [`VerificationLengthScheduler`] directly into L5 [`SpecDraftStrategy`],
//! [`SpecTreeCandidate`], and `ParamOverlay` (LoRA/QLoRA) verification/rollback!

use std::sync::Arc;

use synop_compute::ComputeContext;
use synop_nn::{
    DraftContext, DraftProposal, DrafterKind, NoopParamOverlay, ParamOverlay, SpeculativeDrafter,
    VerificationLengthScheduler,
};

use crate::core::sched::{RequestId, SeqId, ServeError, ServeResult};
use crate::core::state_and_online::StateSnapshotToken;
use crate::exec::spec_and_lora::{SpecDraftStrategy, SpecTreeCandidate};

/// Bridges any L3 [`SpeculativeDrafter`] (`MTP` / `DFlash` / `DSpark`) + [`VerificationLengthScheduler`]
/// into L5 [`SpecDraftStrategy`] and [`SpecTreeCandidate`] with full `ParamOverlay` propagation.
pub struct FrontierSpeculativeBridge {
    pub drafter: Arc<dyn SpeculativeDrafter>,
    pub scheduler: Arc<dyn VerificationLengthScheduler>,
}

impl FrontierSpeculativeBridge {
    pub fn new(
        drafter: Arc<dyn SpeculativeDrafter>,
        scheduler: Arc<dyn VerificationLengthScheduler>,
    ) -> Self {
        Self { drafter, scheduler }
    }

    /// Returns the canonical L5 [`SpecDraftStrategy`] descriptor matching this drafter & scheduler.
    pub fn strategy_descriptor(&self) -> SpecDraftStrategy {
        match self.drafter.drafter_kind() {
            DrafterKind::MtpChain => SpecDraftStrategy::MtpChain {
                depth: self.drafter.max_draft_tokens().min(255).max(1) as u8,
            },
            DrafterKind::DFlashBlockDiffusion => SpecDraftStrategy::DFlashBlockDiffusion {
                block_len: self.drafter.max_draft_tokens().max(1) as u16,
                injected_layers: 1,
            },
            DrafterKind::DSparkConfidence => SpecDraftStrategy::DSparkConfidence {
                min_draft_tokens: self.scheduler.min_draft_len().max(1) as u16,
                max_draft_tokens: self
                    .scheduler
                    .max_draft_len()
                    .min(self.drafter.max_draft_tokens())
                    .max(1) as u16,
            },
        }
    }

    /// Executes the configured L3 drafter with a no-op overlay.
    pub fn draft_candidates(
        &self,
        ctx: &ComputeContext,
        draft_ctx: &DraftContext,
        req_ids: &[RequestId],
        seq_ids: &[SeqId],
        kv_lens_before: &[u32],
        state_snapshots: &[Option<StateSnapshotToken>],
    ) -> ServeResult<(Vec<SpecTreeCandidate>, DraftProposal, usize)> {
        self.draft_candidates_with_overlay(
            ctx,
            draft_ctx,
            req_ids,
            seq_ids,
            kv_lens_before,
            state_snapshots,
            "drafter",
            &NoopParamOverlay,
        )
    }

    /// Overlay-aware drafting propagating live LoRA/QLoRA/Adapter weights through the L3 drafter
    /// and validating the resulting [`SpecDraftStrategy`] & [`SpecTreeCandidate`]s!
    #[allow(clippy::too_many_arguments)]
    pub fn draft_candidates_with_overlay(
        &self,
        ctx: &ComputeContext,
        draft_ctx: &DraftContext,
        req_ids: &[RequestId],
        seq_ids: &[SeqId],
        kv_lens_before: &[u32],
        state_snapshots: &[Option<StateSnapshotToken>],
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ServeResult<(Vec<SpecTreeCandidate>, DraftProposal, usize)> {
        self.strategy_descriptor().validate()?;
        let proposal = self
            .drafter
            .propose_draft(ctx, draft_ctx, self.scheduler.as_ref(), prefix, overlay)
            .map_err(|e| ServeError::SpeculativeFailed(format!("L3 drafter failed: {e:?}")))?;
        let batch = proposal.draft_tokens.len();
        if req_ids.len() != batch
            || seq_ids.len() != batch
            || kv_lens_before.len() != batch
            || state_snapshots.len() != batch
        {
            return Err(ServeError::SpeculativeFailed(
                "FrontierSpeculativeBridge batch metadata length mismatch".to_owned(),
            ));
        }

        let verify_len = if batch > 0 {
            self.scheduler
                .choose_verify_length(&proposal.step_confidences[0])
                .min(proposal.draft_tokens[0].len())
                .max(1)
        } else {
            0
        };

        let mut candidates = Vec::with_capacity(batch);
        for bi in 0..batch {
            let k = verify_len.min(proposal.draft_tokens[bi].len());
            let token_ids = proposal.draft_tokens[bi][..k].to_vec();
            let draft_probs = proposal.draft_probs[bi][..k].to_vec();
            let parent_indices: Vec<i16> = (0..k).map(|i| (i as i16) - 1).collect();
            let depths: Vec<u8> = (0..k).map(|i| (i + 1) as u8).collect();
            let cand = SpecTreeCandidate {
                req_id: req_ids[bi],
                seq_id: seq_ids[bi],
                token_ids,
                parent_indices,
                depths,
                draft_probs,
                kv_len_before_draft: kv_lens_before[bi],
                state_snapshot: state_snapshots[bi],
            };
            cand.validate()?;
            candidates.push(cand);
        }
        Ok((candidates, proposal, verify_len))
    }
}
