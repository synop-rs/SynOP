//! Pillar 5: Multi-Token & Parallel Speculative Drafting SPI (`MTP` / `DFlash` / `DSpark` / `DLoop`)
//!
//! Unifies frontier speculative decoding paradigms behind composable L3 SPIs:
//! 1. [`SpeculativeDrafter`] SPI:
//!    - [`MtpModuleChain`]: DeepSeek-V3 / KRAFTON Raon native Multi-Token Prediction chain
//!      ($h^{(k)} = \text{MTP}_k(\text{RMSNorm}(h^{(k-1)}), \text{RMSNorm}(\text{Emb}(t_{i+k})))$),
//!      supporting both **training auxiliary cross-entropy loss** (`compute_mtp_training_loss`)
//!      and **inference sequential multi-token drafting**.
//!    - [`DFlashBlockDiffusionDrafter`]: 1-Pass Non-Causal Block Diffusion Drafter with **Target
//!      Multi-Layer KV Injection** (`kv_inject_layers`: projects stacked target-model hidden/KV
//!      context into block-diffusion keys/values so all `block_len` masked draft tokens are
//!      denoised in parallel in a single non-causal attention pass!).
//!    - [`DSparkConfidenceDrafter`]: Semi-Autoregressive Low-Rank Gated-RNN / Markov Drafter with
//!      a **Calibrated Confidence Head** (`p_accept_hat(step) in (0, 1)`) that predicts per-token
//!      acceptance probability for dynamic stopping.
//!    - [`DLoopSpeculativeDrafter`]: NAVER AI Lab's **DLoop: Looped Speculative Decoding**
//!      (`arXiv:2610.07659`, ICLR 2027) — zero-extra-parameter higher-order wrapper chaining
//!      consecutive unverified drafting stages via self-hidden states $\tilde{h}$ under a
//!      confidence gate, plus loop-aware multi-stage training (`compute_dloop_loop_aware_loss`).
//! 2. [`VerificationLengthScheduler`] SPI:
//!    - [`StaticVerificationScheduler`]: fixed verification budget `K`.
//!    - [`HardwareAwareConfidenceScheduler`]: DSpark hardware-aware dynamic scheduler that halts
//!      drafting as soon as the expected accepted length gain per verification FLOP/latency cost
//!      (`alpha_target_ratio`, memory-bandwidth roof) drops below the optimal threshold!

use synop_compute::{
    activation, add, binary_broadcast, block_diffusion_attn_fwd, cat_dim, concat_last_dim_2d_fwd,
    dlm_token_confidence_fwd, slice_dim, softmax, ActivationOp, BinaryBroadcastOp, BlockDiffMaskTag,
    ComputeContext, ComputeError, ComputeResult, DenseTensor,
};

use crate::layers::{Embedding, Linear, RmsNorm, SplitMix64};
use crate::module::{join_param_path, NoopParamOverlay, ParamOverlay, UnaryModule};

// ============================================================================
// 1. Core Data Contracts & SPIs
// ============================================================================

/// Kind of speculative drafter paradigm.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DrafterKind {
    /// DeepSeek-V3 / Raon sequential Multi-Token Prediction heads.
    MtpChain,
    /// DFlash 1-pass non-causal block diffusion with Target Multi-Layer KV Injection.
    DFlashBlockDiffusion,
    /// DSpark semi-AR low-rank gated RNN with calibrated acceptance-confidence head.
    DSparkConfidence,
}

/// Target-model context passed into any [`SpeculativeDrafter`] at draft time.
#[derive(Clone)]
pub struct DraftContext {
    /// Final-layer target hidden state at the current anchor token `[B, D]`.
    pub last_hidden: DenseTensor,
    /// Last accepted token IDs `[B]`.
    pub anchor_tokens: Vec<u32>,
    /// Multi-layer target hidden/KV snapshots `[L_sel][B, S_ctx, D]` (used by DFlash KV Injection).
    pub target_layer_contexts: Vec<DenseTensor>,
}

/// Output of a single drafting step across batch `B` and `K` proposed tokens.
#[derive(Clone)]
pub struct DraftProposal {
    pub kind: DrafterKind,
    /// Proposed draft token IDs per batch item: `[B][K]`.
    pub draft_tokens: Vec<Vec<u32>>,
    /// Draft sampling probabilities `q(x_k)` for lossless rejection sampling: `[B][K]`.
    pub draft_probs: Vec<Vec<f32>>,
    /// Per-step calibrated acceptance confidence `c_k in [0, 1]` (DSpark / DFlash / MTP): `[B][K]`.
    pub step_confidences: Vec<Vec<f32>>,
    /// Number of forward passes executed inside the drafter (`1` for DFlash block diffusion!).
    pub drafter_forward_passes: usize,
    /// Full draft logits `[B, K, V]` when requested for training / KL verification.
    pub draft_logits: Option<DenseTensor>,
    /// Drafter's own final unverified hidden state $\tilde{h}$ (`[B, D]`) for the last drafted
    /// token in this stage, fed directly into subsequent DLoop stages without target verification.
    pub final_hidden: Option<DenseTensor>,
}

/// Dyn-compatible SPI for hardware-aware dynamic verification length scheduling (DSpark).
pub trait VerificationLengthScheduler: Send + Sync {
    fn scheduler_name(&self) -> &'static str;
    fn min_draft_len(&self) -> usize;
    fn max_draft_len(&self) -> usize;
    /// Decides whether to stop drafting after `step_confidences` have been observed so far.
    fn should_stop_drafting(&self, step_confidences: &[f32]) -> bool;
    /// Chooses the optimal verification prefix length `L in [min, max]` given predicted per-step
    /// acceptance confidences `[c_0, c_1, ..., c_{K-1}]`.
    fn choose_verify_length(&self, step_confidences: &[f32]) -> usize;
}

const _: Option<&dyn VerificationLengthScheduler> = None;

/// Fixed-budget verification scheduler (standard Speculative Decoding / fixed MTP).
#[derive(Debug, Clone, Copy)]
pub struct StaticVerificationScheduler {
    pub draft_len: usize,
}

impl VerificationLengthScheduler for StaticVerificationScheduler {
    fn scheduler_name(&self) -> &'static str {
        "static_verify_len"
    }

    fn min_draft_len(&self) -> usize {
        self.draft_len.max(1)
    }

    fn max_draft_len(&self) -> usize {
        self.draft_len.max(1)
    }

    fn should_stop_drafting(&self, step_confidences: &[f32]) -> bool {
        step_confidences.len() >= self.draft_len.max(1)
    }

    fn choose_verify_length(&self, step_confidences: &[f32]) -> usize {
        step_confidences.len().min(self.draft_len).max(1)
    }
}

/// DSpark Hardware-Aware Confidence Verification Length Scheduler.
///
/// Models target-verify latency as $T_{\text{ver}}(L) = t_0 + t_{\text{tok}} \cdot L$ and expected
/// accepted tokens as $E[A(L)] = 1 + \sum_{k=1}^{L} \prod_{j=0}^{k-1} c_j$, picking the exact
/// $L^\star \in [L_{\min}, L_{\max}]$ that maximizes tokens-per-second $E[A(L)] / (T_{\text{draft}}(L) + T_{\text{ver}}(L))$
/// and supports early stop when cumulative survival probability $\prod c_j < \tau_{\text{stop}}$.
#[derive(Debug, Clone, Copy)]
pub struct HardwareAwareConfidenceScheduler {
    pub min_len: usize,
    pub max_len: usize,
    /// Fixed target verify launch latency (relative units, e.g. `1.0`).
    pub target_base_latency: f32,
    /// Incremental target verify latency per draft token (e.g. `0.04` on memory-bound GPUs).
    pub target_per_token_latency: f32,
    /// Drafter latency per step (e.g. `0.06` for semi-AR DSpark, `0.01` amortized for DFlash).
    pub draft_per_token_latency: f32,
    /// Early-stop threshold on cumulative survival probability $\prod_{j} c_j$.
    pub survival_stop_threshold: f32,
}

impl Default for HardwareAwareConfidenceScheduler {
    fn default() -> Self {
        Self {
            min_len: 1,
            max_len: 16,
            target_base_latency: 1.0,
            target_per_token_latency: 0.04,
            draft_per_token_latency: 0.06,
            survival_stop_threshold: 0.25,
        }
    }
}

impl VerificationLengthScheduler for HardwareAwareConfidenceScheduler {
    fn scheduler_name(&self) -> &'static str {
        "dspark_hw_confidence"
    }

    fn min_draft_len(&self) -> usize {
        self.min_len.max(1)
    }

    fn max_draft_len(&self) -> usize {
        self.max_len.max(self.min_len.max(1))
    }

    fn should_stop_drafting(&self, step_confidences: &[f32]) -> bool {
        if step_confidences.len() >= self.max_draft_len() {
            return true;
        }
        if step_confidences.len() < self.min_draft_len() {
            return false;
        }
        let surv = step_confidences
            .iter()
            .fold(1.0f32, |acc, &c| acc * c.clamp(0.0, 1.0));
        surv < self.survival_stop_threshold
    }

    fn choose_verify_length(&self, step_confidences: &[f32]) -> usize {
        let cap = step_confidences.len().min(self.max_draft_len());
        if cap == 0 {
            return self.min_draft_len();
        }
        let lo = self.min_draft_len().min(cap);
        let mut best_l = lo;
        let mut best_tps = -1.0f32;
        let mut survival = 1.0f32;
        let mut exp_accepted = 1.0f32; // +1 for guaranteed bonus token from target
        for l in 1..=cap {
            survival *= step_confidences[l - 1].clamp(0.0, 1.0);
            exp_accepted += survival;
            if l >= lo {
                let lat = self.target_base_latency
                    + (self.target_per_token_latency + self.draft_per_token_latency) * (l as f32);
                let tps = exp_accepted / lat.max(1e-6);
                if tps > best_tps {
                    best_tps = tps;
                    best_l = l;
                }
            }
        }
        best_l
    }
}

/// Dyn-compatible SPI unifying `MTP`, `DFlash`, and `DSpark` drafters across L3 & L5.
pub trait SpeculativeDrafter: Send + Sync {
    fn drafter_name(&self) -> &'static str;
    fn drafter_kind(&self) -> DrafterKind;
    fn vocab_size(&self) -> usize;
    fn d_model(&self) -> usize;
    fn max_draft_tokens(&self) -> usize;

    fn propose_draft(
        &self,
        ctx: &ComputeContext,
        draft_ctx: &DraftContext,
        scheduler: &dyn VerificationLengthScheduler,
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<DraftProposal>;
}

const _: Option<&dyn SpeculativeDrafter> = None;

/// Device-resident argmax + softmax confidence over logits `[B, V]` using GPU `dlm_token_confidence_fwd`
/// (reads back only compact `[B]` scalars instead of full `[B, V]` vocab distribution!).
fn greedy_token_and_prob(
    ctx: &ComputeContext,
    logits_bv: &DenseTensor,
) -> ComputeResult<(Vec<u32>, Vec<f32>)> {
    let (pred_t, conf_t, _, _) = dlm_token_confidence_fwd(ctx, logits_bv, 1.0)?;
    let pred_bytes = pred_t.to_raw_bytes(ctx)?;
    let toks: Vec<u32> = pred_bytes
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as u32)
        .collect();
    let ps: Vec<f32> = conf_t
        .to_f32_vec(ctx)?
        .into_iter()
        .map(|p| p.clamp(1e-6, 1.0))
        .collect();
    Ok((toks, ps))
}

/// Device-resident 2D last-dim concat `[B, Da] + [B, Db] -> [B, Da + Db]` (0 host readbacks!).
fn concat_last_dim_2d(
    ctx: &ComputeContext,
    a: &DenseTensor,
    b: &DenseTensor,
) -> ComputeResult<DenseTensor> {
    concat_last_dim_2d_fwd(ctx, a, b)
}

/// Concatenates per-step/per-stage `[B, K_i, V]` logit chunks along the sequence dimension (`dim=1`).
fn concat_logits_dim1(
    ctx: &ComputeContext,
    mut chunks: Vec<DenseTensor>,
) -> ComputeResult<Option<DenseTensor>> {
    match chunks.len() {
        0 => Ok(None),
        1 => Ok(chunks.pop()),
        _ => {
            let refs: Vec<&DenseTensor> = chunks.iter().collect();
            Ok(Some(cat_dim(ctx, &refs, 1)?))
        }
    }
}

// ============================================================================
// 2. `MtpModuleChain` — DeepSeek-V3 / Raon Native Multi-Token Prediction
// ============================================================================

/// Single MTP depth module: fuses `RMSNorm(h_prev)` and `RMSNorm(Emb(tok))` via a `2D -> D`
/// projection + gated FFN refinement, sharing `tok_emb` and `lm_head` with the base model.
pub struct MtpDepthHead {
    pub norm_hidden: RmsNorm,
    pub norm_embed: RmsNorm,
    pub fuse_proj: Linear,
    pub refine_proj: Linear,
}

impl MtpDepthHead {
    pub fn new(ctx: &ComputeContext, d_model: usize, seed: u64) -> ComputeResult<Self> {
        let mut rng = SplitMix64::new(seed);
        Ok(Self {
            norm_hidden: RmsNorm::new(ctx, d_model, 1e-6)?,
            norm_embed: RmsNorm::new(ctx, d_model, 1e-6)?,
            fuse_proj: Linear::new(ctx, d_model * 2, d_model, &mut rng)?,
            refine_proj: Linear::new(ctx, d_model, d_model, &mut rng)?,
        })
    }

    pub fn step(
        &self,
        ctx: &ComputeContext,
        h_prev: &DenseTensor,
        tok_emb: &DenseTensor,
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<DenseTensor> {
        let nh = self.norm_hidden.forward_infer_with_overlay(
            ctx,
            h_prev,
            &join_param_path(prefix, "norm_hidden"),
            overlay,
        )?;
        let ne = self.norm_embed.forward_infer_with_overlay(
            ctx,
            tok_emb,
            &join_param_path(prefix, "norm_embed"),
            overlay,
        )?;
        let cat = concat_last_dim_2d(ctx, &nh, &ne)?;
        let fused = self.fuse_proj.forward_infer_with_overlay(
            ctx,
            &cat,
            &join_param_path(prefix, "fuse_proj"),
            overlay,
        )?;
        let act = activation(ctx, &fused, ActivationOp::Silu)?;
        let delta = self.refine_proj.forward_infer_with_overlay(
            ctx,
            &act,
            &join_param_path(prefix, "refine_proj"),
            overlay,
        )?;
        add(ctx, &fused, &delta)
    }
}

/// DeepSeek-V3 / Raon Native MTP Chain supporting both training aux CE loss and inference drafting.
pub struct MtpModuleChain {
    pub d_model: usize,
    pub vocab_size: usize,
    pub depth: usize,
    pub loss_weight: f32,
    pub shared_embed: Embedding,
    pub shared_lm_head: Linear,
    pub heads: Vec<MtpDepthHead>,
}

impl MtpModuleChain {
    pub fn new(
        ctx: &ComputeContext,
        vocab_size: usize,
        d_model: usize,
        depth: usize,
        loss_weight: f32,
        seed: u64,
    ) -> ComputeResult<Self> {
        if vocab_size == 0 || d_model == 0 || depth == 0 {
            return Err(ComputeError::InvalidArgument(
                "MtpModuleChain requires vocab_size, d_model, depth >= 1",
            ));
        }
        let mut rng = SplitMix64::new(seed);
        let shared_embed = Embedding::new(ctx, vocab_size, d_model, &mut rng)?;
        let shared_lm_head = Linear::new(ctx, d_model, vocab_size, &mut rng)?;
        let mut heads = Vec::with_capacity(depth);
        for k in 0..depth {
            heads.push(MtpDepthHead::new(
                ctx,
                d_model,
                seed.wrapping_add((k as u64 + 1) * 0x9E37),
            )?);
        }
        Ok(Self {
            d_model,
            vocab_size,
            depth,
            loss_weight,
            shared_embed,
            shared_lm_head,
            heads,
        })
    }

    /// DeepSeek-V3 Training Auxiliary Loss: computes weighted average Cross-Entropy across all
    /// `depth` MTP prediction heads over sequence hidden states `h_seq[B, S, D]` and token IDs `[B][S]`.
    pub fn compute_mtp_training_loss(
        &self,
        ctx: &ComputeContext,
        h_seq: &DenseTensor,
        token_ids: &[Vec<u32>],
    ) -> ComputeResult<(f32, Vec<f32>)> {
        if h_seq.rank() != 3 {
            return Err(ComputeError::InvalidArgument(
                "compute_mtp_training_loss expects h_seq[B, S, D]",
            ));
        }
        let (b, s, d) = (h_seq.dims()[0], h_seq.dims()[1], h_seq.dims()[2]);
        if token_ids.len() != b || token_ids.iter().any(|row| row.len() != s) {
            return Err(ComputeError::InvalidArgument(
                "compute_mtp_training_loss token_ids shape mismatch",
            ));
        }
        let h_all = h_seq.to_f32_vec(ctx)?;
        let mut per_depth_ce = vec![0.0f32; self.depth];

        // Evaluate valid anchor positions t where t + depth < s.
        let valid_t = s.saturating_sub(self.depth + 1);
        if valid_t == 0 {
            return Ok((0.0, per_depth_ce));
        }

        for t in 0..valid_t {
            let mut h_step_v = vec![0.0f32; b * d];
            for bi in 0..b {
                let off = (bi * s + t) * d;
                h_step_v[bi * d..(bi + 1) * d].copy_from_slice(&h_all[off..off + d]);
            }
            let mut h_cur = DenseTensor::from_f32_slice(ctx, &[b as i64, d as i64], &h_step_v)?;
            for (k, head) in self.heads.iter().enumerate() {
                let in_toks: Vec<u32> = (0..b).map(|bi| token_ids[bi][t + k + 1]).collect();
                let target_toks: Vec<u32> = (0..b).map(|bi| token_ids[bi][t + k + 2]).collect();
                let ids_t = DenseTensor::from_slice::<u32>(ctx, &[b as i64, 1], &in_toks)?;
                let emb_3d = self.shared_embed.forward_infer(ctx, &ids_t)?;
                let emb_2d = emb_3d.reshape(&[b as i64, d as i64])?;
                h_cur = head.step(ctx, &h_cur, &emb_2d, &format!("mtp.{k}"), &NoopParamOverlay)?;
                let logits = self.shared_lm_head.forward_infer_with_overlay(
                    ctx,
                    &h_cur,
                    "lm_head",
                    &NoopParamOverlay,
                )?;
                let probs = softmax(ctx, &logits)?.to_f32_vec(ctx)?;
                let mut ce_batch = 0.0f32;
                for bi in 0..b {
                    let tgt = (target_toks[bi] as usize).min(self.vocab_size - 1);
                    let p = probs[bi * self.vocab_size + tgt].clamp(1e-7, 1.0);
                    ce_batch += -p.ln();
                }
                per_depth_ce[k] += ce_batch / (b as f32);
            }
        }

        let mut mean_ce = 0.0f32;
        for c in &mut per_depth_ce {
            *c /= valid_t as f32;
            mean_ce += *c;
        }
        mean_ce /= self.depth as f32;
        Ok((self.loss_weight * mean_ce, per_depth_ce))
    }
}

impl SpeculativeDrafter for MtpModuleChain {
    fn drafter_name(&self) -> &'static str {
        "mtp_module_chain"
    }

    fn drafter_kind(&self) -> DrafterKind {
        DrafterKind::MtpChain
    }

    fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    fn d_model(&self) -> usize {
        self.d_model
    }

    fn max_draft_tokens(&self) -> usize {
        self.depth
    }

    fn propose_draft(
        &self,
        ctx: &ComputeContext,
        draft_ctx: &DraftContext,
        scheduler: &dyn VerificationLengthScheduler,
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<DraftProposal> {
        let b = draft_ctx.last_hidden.dims()[0];
        let k_max = self.depth.min(scheduler.max_draft_len());
        let mut h_cur = draft_ctx.last_hidden.clone();
        let mut tok_cur = draft_ctx.anchor_tokens.clone();

        let mut draft_tokens = vec![Vec::with_capacity(k_max); b];
        let mut draft_probs = vec![Vec::with_capacity(k_max); b];
        let mut step_confidences = vec![Vec::with_capacity(k_max); b];
        let mut step_logits = Vec::with_capacity(k_max);
        let mut passes = 0usize;

        for k in 0..k_max {
            let ids_t = DenseTensor::from_slice::<u32>(ctx, &[b as i64, 1], &tok_cur)?;
            let emb_3d = self.shared_embed.forward_infer(ctx, &ids_t)?;
            let emb_2d = emb_3d.reshape(&[b as i64, self.d_model as i64])?;
            h_cur = self.heads[k].step(
                ctx,
                &h_cur,
                &emb_2d,
                &join_param_path(prefix, &format!("mtp.{k}")),
                overlay,
            )?;
            let logits = self.shared_lm_head.forward_infer_with_overlay(
                ctx,
                &h_cur,
                &join_param_path(prefix, "lm_head"),
                overlay,
            )?;
            let (next_toks, next_ps) = greedy_token_and_prob(ctx, &logits)?;
            step_logits.push(logits.reshape(&[b as i64, 1, self.vocab_size as i64])?);
            passes += 1;
            for bi in 0..b {
                draft_tokens[bi].push(next_toks[bi]);
                draft_probs[bi].push(next_ps[bi]);
                step_confidences[bi].push(next_ps[bi]);
            }
            tok_cur = next_toks;
            if scheduler.should_stop_drafting(&step_confidences[0]) {
                break;
            }
        }

        let draft_logits = concat_logits_dim1(ctx, step_logits)?;
        let final_hidden = if passes > 0 { Some(h_cur) } else { None };

        Ok(DraftProposal {
            kind: DrafterKind::MtpChain,
            draft_tokens,
            draft_probs,
            step_confidences,
            drafter_forward_passes: passes,
            draft_logits,
            final_hidden,
        })
    }
}

// ============================================================================
// 3. `DFlashBlockDiffusionDrafter` — 1-Pass Non-Causal Block Diffusion + Multi-Layer KV Injection
// ============================================================================

/// DFlash 1-Pass Block Diffusion Speculative Drafter.
///
/// Key architectural property:
/// - **Target Multi-Layer KV Injection**: fuses stacked hidden/KV representations from multiple
///   selected layers of the target LLM (`target_layer_contexts: Vec<DenseTensor>`) into shared
///   cross-attention Keys & Values.
/// - **1-Pass Non-Causal Block Denoising**: projects `block_len` learned mask-slot queries and
///   executes a SINGLE bidirectional (non-causal!) attention + FFN pass across all `block_len`
///   tokens simultaneously (`drafter_forward_passes == 1`), drafting the entire block in parallel!
pub struct DFlashBlockDiffusionDrafter {
    pub d_model: usize,
    pub vocab_size: usize,
    pub block_len: usize,
    pub num_injected_layers: usize,
    /// Learned positional mask embeddings `[block_len, D]` for parallel masked-slot queries.
    pub mask_slot_emb: DenseTensor,
    /// Multi-layer target context fusion projection `(L_inj * D) -> D` or additive per-layer weight.
    pub kv_inject_proj: Linear,
    pub q_proj: Linear,
    pub k_proj: Linear,
    pub v_proj: Linear,
    pub o_proj: Linear,
    pub ffn_up: Linear,
    pub ffn_down: Linear,
    pub lm_head: Linear,
    pub norm: RmsNorm,
}

impl DFlashBlockDiffusionDrafter {
    pub fn new(
        ctx: &ComputeContext,
        vocab_size: usize,
        d_model: usize,
        block_len: usize,
        num_injected_layers: usize,
        seed: u64,
    ) -> ComputeResult<Self> {
        if vocab_size == 0 || d_model == 0 || block_len == 0 || num_injected_layers == 0 {
            return Err(ComputeError::InvalidArgument(
                "DFlashBlockDiffusionDrafter requires non-zero dims",
            ));
        }
        let mut rng = SplitMix64::new(seed ^ 0xDF1A);
        let scale = 1.0 / (d_model as f32).sqrt();
        let slots: Vec<f32> = (0..block_len * d_model)
            .map(|_| (rng.next_f32_open() * 2.0 - 1.0) * scale)
            .collect();
        let mask_slot_emb =
            DenseTensor::from_f32_slice(ctx, &[block_len as i64, d_model as i64], &slots)?;
        Ok(Self {
            d_model,
            vocab_size,
            block_len,
            num_injected_layers,
            mask_slot_emb,
            kv_inject_proj: Linear::new(ctx, d_model, d_model, &mut rng)?,
            q_proj: Linear::new(ctx, d_model, d_model, &mut rng)?,
            k_proj: Linear::new(ctx, d_model, d_model, &mut rng)?,
            v_proj: Linear::new(ctx, d_model, d_model, &mut rng)?,
            o_proj: Linear::new(ctx, d_model, d_model, &mut rng)?,
            ffn_up: Linear::new(ctx, d_model, d_model * 2, &mut rng)?,
            ffn_down: Linear::new(ctx, d_model * 2, d_model, &mut rng)?,
            lm_head: Linear::new(ctx, d_model, vocab_size, &mut rng)?,
            norm: RmsNorm::new(ctx, d_model, 1e-6)?,
        })
    }
}

impl SpeculativeDrafter for DFlashBlockDiffusionDrafter {
    fn drafter_name(&self) -> &'static str {
        "dflash_block_diffusion"
    }

    fn drafter_kind(&self) -> DrafterKind {
        DrafterKind::DFlashBlockDiffusion
    }

    fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    fn d_model(&self) -> usize {
        self.d_model
    }

    fn max_draft_tokens(&self) -> usize {
        self.block_len
    }

    fn propose_draft(
        &self,
        ctx: &ComputeContext,
        draft_ctx: &DraftContext,
        scheduler: &dyn VerificationLengthScheduler,
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<DraftProposal> {
        let b = draft_ctx.last_hidden.dims()[0];
        let d = self.d_model;
        let k_len = self.block_len.min(scheduler.max_draft_len());

        // 1. Target Multi-Layer KV Injection: fuse target_layer_contexts `[L][B, S_c, D]` (or fallback to last_hidden).
        let injected_kv_ctx = if draft_ctx.target_layer_contexts.is_empty() {
            draft_ctx
                .last_hidden
                .reshape(&[b as i64, 1, d as i64])?
        } else {
            let mut sum = draft_ctx.target_layer_contexts[0].clone();
            let take = draft_ctx
                .target_layer_contexts
                .len()
                .min(self.num_injected_layers);
            for layer_t in &draft_ctx.target_layer_contexts[1..take] {
                sum = add(ctx, &sum, layer_t)?;
            }
            let inv = DenseTensor::from_f32_slice(ctx, &[1], &[1.0 / (take as f32)])?;
            let avg = binary_broadcast(ctx, &sum, &inv, BinaryBroadcastOp::Mul)?;
            self.kv_inject_proj.forward_infer_with_overlay(
                ctx,
                &avg,
                &join_param_path(prefix, "kv_inject_proj"),
                overlay,
            )?
        };
        let s_ctx = injected_kv_ctx.dims()[1];

        // 2. Build parallel masked draft queries `[B, K, D]` = anchor_hidden[:, None, :] + mask_slot_emb[:K, :] on GPU!
        let anchor_3d = draft_ctx
            .last_hidden
            .reshape(&[b as i64, 1, d as i64])?;
        let slots_k = slice_dim(ctx, &self.mask_slot_emb, 0, 0, k_len)?;
        let slots_3d = slots_k.reshape(&[1, k_len as i64, d as i64])?;
        let q_in_t = binary_broadcast(ctx, &anchor_3d, &slots_3d, BinaryBroadcastOp::Add)?;

        // 3. SINGLE Device-Resident Non-Causal Block-Diffusion Attention Pass via L1 `block_diffusion_attn_fwd`!
        let q_proj = self.q_proj.forward_infer_with_overlay(
            ctx,
            &q_in_t,
            &join_param_path(prefix, "q_proj"),
            overlay,
        )?;
        let k_tgt = self.k_proj.forward_infer_with_overlay(
            ctx,
            &injected_kv_ctx,
            &join_param_path(prefix, "k_proj"),
            overlay,
        )?;
        let v_tgt = self.v_proj.forward_infer_with_overlay(
            ctx,
            &injected_kv_ctx,
            &join_param_path(prefix, "v_proj"),
            overlay,
        )?;
        let k_blk = self.k_proj.forward_infer_with_overlay(
            ctx,
            &q_in_t,
            &join_param_path(prefix, "k_proj"),
            overlay,
        )?;
        let v_blk = self.v_proj.forward_infer_with_overlay(
            ctx,
            &q_in_t,
            &join_param_path(prefix, "v_proj"),
            overlay,
        )?;

        let s_tot = s_ctx + k_len;
        let k_all = cat_dim(ctx, &[&k_tgt, &k_blk], 1)?;
        let v_all = cat_dim(ctx, &[&v_tgt, &v_blk], 1)?;
        let q_4d = q_proj.reshape(&[b as i64, 1, k_len as i64, d as i64])?;
        let k_4d = k_all.reshape(&[b as i64, 1, s_tot as i64, d as i64])?;
        let v_4d = v_all.reshape(&[b as i64, 1, s_tot as i64, d as i64])?;
        let (attn_4d, _lse) = block_diffusion_attn_fwd(
            ctx,
            &q_4d,
            &k_4d,
            &v_4d,
            BlockDiffMaskTag::Bidirectional,
            0,
            0,
            0.0,
        )?;
        let attn_t = attn_4d.reshape(&[b as i64, k_len as i64, d as i64])?;
        let o = self.o_proj.forward_infer_with_overlay(
            ctx,
            &attn_t,
            &join_param_path(prefix, "o_proj"),
            overlay,
        )?;
        let h1 = add(ctx, &q_in_t, &o)?;
        let h1n = self
            .norm
            .forward_infer_with_overlay(ctx, &h1, &join_param_path(prefix, "norm"), overlay)?;
        let up = self.ffn_up.forward_infer_with_overlay(
            ctx,
            &h1n,
            &join_param_path(prefix, "ffn_up"),
            overlay,
        )?;
        let act = activation(ctx, &up, ActivationOp::Silu)?;
        let down = self.ffn_down.forward_infer_with_overlay(
            ctx,
            &act,
            &join_param_path(prefix, "ffn_down"),
            overlay,
        )?;
        let h_final = add(ctx, &h1, &down)?;

        // Parallel logits `[B, K, V]` in ONE pass, decoded on-GPU via `dlm_token_confidence_fwd`!
        let logits_bkv = self.lm_head.forward_infer_with_overlay(
            ctx,
            &h_final,
            &join_param_path(prefix, "lm_head"),
            overlay,
        )?;
        let (pred_t, conf_t, _, _) = dlm_token_confidence_fwd(ctx, &logits_bkv, 1.0)?;
        let pred_bytes = pred_t.to_raw_bytes(ctx)?;
        let pred_ids: Vec<u32> = pred_bytes
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as u32)
            .collect();
        let conf_v = conf_t.to_f32_vec(ctx)?;

        let mut draft_tokens = vec![Vec::with_capacity(k_len); b];
        let mut draft_probs = vec![Vec::with_capacity(k_len); b];
        let mut step_confidences = vec![Vec::with_capacity(k_len); b];
        for bi in 0..b {
            for ki in 0..k_len {
                let idx = bi * k_len + ki;
                let p = conf_v[idx].clamp(1e-6, 1.0);
                draft_tokens[bi].push(pred_ids[idx]);
                draft_probs[bi].push(p);
                step_confidences[bi].push(p);
            }
        }

        // Apply verification length scheduler truncation if configured.
        let keep_len = scheduler.choose_verify_length(&step_confidences[0]).min(k_len);
        for bi in 0..b {
            draft_tokens[bi].truncate(keep_len);
            draft_probs[bi].truncate(keep_len);
            step_confidences[bi].truncate(keep_len);
        }

        let final_hidden = if keep_len > 0 {
            let last_h = slice_dim(ctx, &h_final, 1, keep_len - 1, keep_len)?;
            Some(last_h.reshape(&[b as i64, d as i64])?)
        } else {
            None
        };
        let draft_logits = if keep_len == 0 {
            None
        } else if keep_len < k_len {
            Some(slice_dim(ctx, &logits_bkv, 1, 0, keep_len)?)
        } else {
            Some(logits_bkv)
        };

        Ok(DraftProposal {
            kind: DrafterKind::DFlashBlockDiffusion,
            draft_tokens,
            draft_probs,
            step_confidences,
            drafter_forward_passes: 1, // True 1-pass parallel block diffusion!
            draft_logits,
            final_hidden,
        })
    }
}

// ============================================================================
// 4. `DSparkConfidenceDrafter` — Semi-AR Low-Rank Gated RNN + Calibrated Confidence Head
// ============================================================================

/// DSpark Semi-Autoregressive Low-Rank Gated-RNN Drafter with Calibrated Confidence Head.
///
/// Updates a compact low-rank state $s_k \in \mathbb{R}^{r}$ ($r \ll D$) via a Markov/Gated RNN:
/// $$g_k = \sigma(W_g [s_{k-1}; e_k]), \quad \tilde{s}_k = \text{SiLU}(W_u [s_{k-1}; e_k]), \quad s_k = (1 - g_k) s_{k-1} + g_k \tilde{s}_k$$
/// and predicts BOTH next-token logits and a calibrated acceptance confidence
/// $c_k = \sigma(w_c^\top s_k + b_c)$ used by [`HardwareAwareConfidenceScheduler`] to dynamically
/// choose the optimal verification length!
pub struct DSparkConfidenceDrafter {
    pub d_model: usize,
    pub low_rank: usize,
    pub vocab_size: usize,
    pub max_steps: usize,
    pub embed: Embedding,
    pub init_proj: Linear,
    pub emb_down: Linear,
    pub gate_proj: Linear,
    pub cand_proj: Linear,
    pub out_up: Linear,
    pub lm_head: Linear,
    /// Calibrated confidence head: `low_rank -> 1` + temperature/bias calibration.
    pub confidence_head: Linear,
    pub confidence_bias: f32,
}

impl DSparkConfidenceDrafter {
    pub fn new(
        ctx: &ComputeContext,
        vocab_size: usize,
        d_model: usize,
        low_rank: usize,
        max_steps: usize,
        seed: u64,
    ) -> ComputeResult<Self> {
        if vocab_size == 0 || d_model == 0 || low_rank == 0 || max_steps == 0 {
            return Err(ComputeError::InvalidArgument(
                "DSparkConfidenceDrafter requires non-zero dims",
            ));
        }
        let mut rng = SplitMix64::new(seed ^ 0xD1);
        Ok(Self {
            d_model,
            low_rank,
            vocab_size,
            max_steps,
            embed: Embedding::new(ctx, vocab_size, d_model, &mut rng)?,
            init_proj: Linear::new(ctx, d_model, low_rank, &mut rng)?,
            emb_down: Linear::new(ctx, d_model, low_rank, &mut rng)?,
            gate_proj: Linear::new(ctx, low_rank * 2, low_rank, &mut rng)?,
            cand_proj: Linear::new(ctx, low_rank * 2, low_rank, &mut rng)?,
            out_up: Linear::new(ctx, low_rank, d_model, &mut rng)?,
            lm_head: Linear::new(ctx, d_model, vocab_size, &mut rng)?,
            confidence_head: Linear::new(ctx, low_rank, 1, &mut rng)?,
            confidence_bias: 0.5,
        })
    }

    pub fn with_confidence_bias(mut self, bias: f32) -> Self {
        self.confidence_bias = bias;
        self
    }
}

impl SpeculativeDrafter for DSparkConfidenceDrafter {
    fn drafter_name(&self) -> &'static str {
        "dspark_confidence_drafter"
    }

    fn drafter_kind(&self) -> DrafterKind {
        DrafterKind::DSparkConfidence
    }

    fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    fn d_model(&self) -> usize {
        self.d_model
    }

    fn max_draft_tokens(&self) -> usize {
        self.max_steps
    }

    fn propose_draft(
        &self,
        ctx: &ComputeContext,
        draft_ctx: &DraftContext,
        scheduler: &dyn VerificationLengthScheduler,
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<DraftProposal> {
        let b = draft_ctx.last_hidden.dims()[0];
        let k_max = self.max_steps.min(scheduler.max_draft_len());

        let mut state = self.init_proj.forward_infer_with_overlay(
            ctx,
            &draft_ctx.last_hidden,
            &join_param_path(prefix, "init_proj"),
            overlay,
        )?;
        let mut tok_cur = draft_ctx.anchor_tokens.clone();

        let mut draft_tokens = vec![Vec::with_capacity(k_max); b];
        let mut draft_probs = vec![Vec::with_capacity(k_max); b];
        let mut step_confidences = vec![Vec::with_capacity(k_max); b];
        let mut step_logits = Vec::with_capacity(k_max);
        let mut last_h_up: Option<DenseTensor> = None;
        let mut passes = 0usize;

        let one = DenseTensor::from_f32_slice(ctx, &[1], &[1.0])?;
        let bias_t = DenseTensor::from_f32_slice(ctx, &[1], &[self.confidence_bias])?;

        for _step in 0..k_max {
            let ids_t = DenseTensor::from_slice::<u32>(ctx, &[b as i64, 1], &tok_cur)?;
            let emb_3d = self.embed.forward_infer(ctx, &ids_t)?;
            let emb_2d = emb_3d.reshape(&[b as i64, self.d_model as i64])?;
            let e_low = self.emb_down.forward_infer_with_overlay(
                ctx,
                &emb_2d,
                &join_param_path(prefix, "emb_down"),
                overlay,
            )?;
            let cat = concat_last_dim_2d(ctx, &state, &e_low)?;
            let g_raw = self.gate_proj.forward_infer_with_overlay(
                ctx,
                &cat,
                &join_param_path(prefix, "gate_proj"),
                overlay,
            )?;
            let g = activation(ctx, &g_raw, ActivationOp::Sigmoid)?;
            let c_raw = self.cand_proj.forward_infer_with_overlay(
                ctx,
                &cat,
                &join_param_path(prefix, "cand_proj"),
                overlay,
            )?;
            let cand = activation(ctx, &c_raw, ActivationOp::Silu)?;
            let one_minus_g = binary_broadcast(ctx, &one, &g, BinaryBroadcastOp::Sub)?;
            let keep = binary_broadcast(ctx, &one_minus_g, &state, BinaryBroadcastOp::Mul)?;
            let write = binary_broadcast(ctx, &g, &cand, BinaryBroadcastOp::Mul)?;
            state = add(ctx, &keep, &write)?;

            // Predict calibrated acceptance confidence c_k in (0, 1).
            let conf_raw = self.confidence_head.forward_infer_with_overlay(
                ctx,
                &state,
                &join_param_path(prefix, "confidence_head"),
                overlay,
            )?;
            let conf_biased = binary_broadcast(ctx, &conf_raw, &bias_t, BinaryBroadcastOp::Add)?;
            let conf_sig = activation(ctx, &conf_biased, ActivationOp::Sigmoid)?;
            let conf_v = conf_sig.to_f32_vec(ctx)?;

            // Predict next token via low-rank up-projection + LM head.
            let h_up = self.out_up.forward_infer_with_overlay(
                ctx,
                &state,
                &join_param_path(prefix, "out_up"),
                overlay,
            )?;
            let logits = self.lm_head.forward_infer_with_overlay(
                ctx,
                &h_up,
                &join_param_path(prefix, "lm_head"),
                overlay,
            )?;
            let (next_toks, next_ps) = greedy_token_and_prob(ctx, &logits)?;
            step_logits.push(logits.reshape(&[b as i64, 1, self.vocab_size as i64])?);
            last_h_up = Some(h_up);
            passes += 1;
            for bi in 0..b {
                draft_tokens[bi].push(next_toks[bi]);
                draft_probs[bi].push(next_ps[bi]);
                step_confidences[bi].push(conf_v[bi].clamp(1e-4, 0.9999));
            }
            tok_cur = next_toks;
            if scheduler.should_stop_drafting(&step_confidences[0]) {
                break;
            }
        }

        let draft_logits = concat_logits_dim1(ctx, step_logits)?;

        Ok(DraftProposal {
            kind: DrafterKind::DSparkConfidence,
            draft_tokens,
            draft_probs,
            step_confidences,
            drafter_forward_passes: passes,
            draft_logits,
            final_hidden: last_h_up,
        })
    }
}

// ============================================================================
// 5. `DLoopSpeculativeDrafter` — NAVER AI Lab DLoop: Looped Speculative Decoding
//    (`arXiv:2610.07659`, ICLR 2027, `naver-ai/DLoop`)
// ============================================================================

const DLOOP_PROB_EPS: f32 = 1e-7;

/// Confidence aggregation metric governing NAVER AI Lab's DLoop confidence-gated drafting loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum DLoopConfidenceMetric {
    /// Canonical DLoop formulation: $c_s = \sum_{i=1}^{K_s} \ln(\max(q_i, \varepsilon)) \le 0$.
    #[default]
    SumLogProb,
    /// Length-normalized log-probability: $c_s = \frac{1}{K_s} \sum_{i=1}^{K_s} \ln(\max(q_i, \varepsilon))$.
    MeanLogProb,
    /// Joint stage acceptance product: $c_s = \prod_{i=1}^{K_s} q_i \in [0, 1]$.
    ProductProb,
}

/// Computes the exact stage confidence score $c_s$ over drafted token probabilities `probs`.
///
/// Rejects empty slices, non-finite values, or negative probabilities.
pub fn dloop_stage_confidence(
    probs: &[f32],
    metric: DLoopConfidenceMetric,
) -> ComputeResult<f32> {
    if probs.is_empty() {
        return Err(ComputeError::InvalidArgument(
            "dloop_stage_confidence requires non-empty probabilities",
        ));
    }
    for &p in probs {
        if !p.is_finite() {
            return Err(ComputeError::InvalidArgument(
                "dloop_stage_confidence encountered non-finite probability",
            ));
        }
        if p < 0.0 {
            return Err(ComputeError::InvalidArgument(
                "dloop_stage_confidence requires non-negative probabilities",
            ));
        }
    }

    let score = match metric {
        DLoopConfidenceMetric::SumLogProb => {
            let sum_lp: f64 = probs
                .iter()
                .map(|&p| (p.clamp(DLOOP_PROB_EPS, 1.0) as f64).ln())
                .sum();
            sum_lp as f32
        }
        DLoopConfidenceMetric::MeanLogProb => {
            let sum_lp: f64 = probs
                .iter()
                .map(|&p| (p.clamp(DLOOP_PROB_EPS, 1.0) as f64).ln())
                .sum();
            (sum_lp / (probs.len() as f64)) as f32
        }
        DLoopConfidenceMetric::ProductProb => {
            let prod: f64 = probs
                .iter()
                .fold(1.0f64, |acc, &p| acc * (p.clamp(0.0, 1.0) as f64));
            prod as f32
        }
    };

    if !score.is_finite() {
        return Err(ComputeError::InvalidArgument(
            "dloop_stage_confidence produced non-finite score",
        ));
    }
    Ok(score)
}

/// Configuration for [`DLoopSpeculativeDrafter`] confidence-gated looping and loop-aware training.
#[derive(Debug, Clone, PartialEq)]
pub struct DLoopConfig {
    /// Maximum number of consecutive unverified drafting stages before target verification (`>= 1`).
    pub max_draft_loops: usize,
    /// Hard cap on total accumulated draft tokens across all looped stages (`>= 1`).
    pub max_total_draft_tokens: usize,
    /// Confidence gate threshold $\tau$: loop continues iff $c_s \ge \tau$ (default `-0.5` for
    /// `SumLogProb`, i.e. $\prod q_i \ge e^{-0.5} \approx 0.6065$).
    pub confidence_threshold: f32,
    /// Stage confidence aggregation metric (default [`DLoopConfidenceMetric::SumLogProb`]).
    pub metric: DLoopConfidenceMetric,
    /// Optional per-stage weights for loop-aware training loss. Empty defaults to uniform `1.0`
    /// across all stages; shorter vectors pad trailing stages with `1.0`.
    pub loop_aware_stage_weights: Vec<f32>,
}

impl Default for DLoopConfig {
    fn default() -> Self {
        Self {
            max_draft_loops: 4,
            max_total_draft_tokens: 32,
            confidence_threshold: -0.5,
            metric: DLoopConfidenceMetric::SumLogProb,
            loop_aware_stage_weights: Vec::new(),
        }
    }
}

impl DLoopConfig {
    /// Validates all DLoop hyperparameters before drafting or loop-aware training.
    pub fn validate(&self) -> ComputeResult<()> {
        if self.max_draft_loops == 0 {
            return Err(ComputeError::InvalidArgument(
                "DLoopConfig::max_draft_loops must be >= 1",
            ));
        }
        if self.max_total_draft_tokens == 0 {
            return Err(ComputeError::InvalidArgument(
                "DLoopConfig::max_total_draft_tokens must be >= 1",
            ));
        }
        if !self.confidence_threshold.is_finite() {
            return Err(ComputeError::InvalidArgument(
                "DLoopConfig::confidence_threshold must be finite",
            ));
        }
        for &w in &self.loop_aware_stage_weights {
            if !w.is_finite() || w < 0.0 {
                return Err(ComputeError::InvalidArgument(
                    "DLoopConfig::loop_aware_stage_weights entries must be finite and >= 0",
                ));
            }
        }
        Ok(())
    }

    /// Resolves per-stage training weights for `num_stages` stages, defaulting omitted stages to `1.0`.
    pub fn effective_stage_weights(&self, num_stages: usize) -> Vec<f32> {
        (0..num_stages)
            .map(|s| self.loop_aware_stage_weights.get(s).copied().unwrap_or(1.0))
            .collect()
    }
}

/// Telemetry for a single unverified drafting stage inside [`DLoopSpeculativeDrafter`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DLoopStageRecord {
    /// 0-based stage index (`0..max_draft_loops`).
    pub stage_index: usize,
    /// Number of draft tokens contributed by this stage (after `max_total_draft_tokens` cap).
    pub tokens_proposed: usize,
    /// Synchronized batch-minimum stage confidence score $c_s$.
    pub confidence_score: f32,
    /// `true` iff this stage passed the confidence gate and chained into stage `stage_index + 1`.
    pub continued_loop: bool,
}

/// Full result of a DLoop confidence-gated multi-stage speculative drafting cycle.
#[derive(Clone)]
pub struct DLoopLoopedProposal {
    /// Accumulated proposal across all executed drafting stages (`[B][sum K_s]`).
    pub proposal: DraftProposal,
    /// Per-stage confidence and continuation telemetry.
    pub stages: Vec<DLoopStageRecord>,
    /// Total number of consecutive drafting stages executed (`>= 1`).
    pub stages_executed: usize,
    /// Target-model verification passes eliminated by looping (`stages_executed.saturating_sub(1)`).
    pub saved_target_verifies: usize,
    /// `true` iff looping halted specifically because `confidence_score < confidence_threshold`.
    pub stopped_by_confidence_gate: bool,
}

/// Loop-aware multi-stage training loss and confidence report across unverified DLoop rollouts.
#[derive(Debug, Clone, PartialEq)]
pub struct DLoopLoopAwareLossReport {
    /// Mean cross-entropy loss at each drafting stage `0..stages_trained`.
    pub per_stage_ce_loss: Vec<f32>,
    /// Normalized weighted cross-entropy loss: `(sum_s w_s * L_s) / (sum_s w_s)`.
    pub weighted_total_loss: f32,
    /// Mean top-1 draft token probability (`mean_i max_v softmax(z_i)_v`) per stage.
    pub per_stage_mean_confidence: Vec<f32>,
    /// Number of consecutive drafting stages evaluated.
    pub stages_trained: usize,
}

/// Computes exact per-stage and normalized weighted cross-entropy loss across multi-stage DLoop
/// rollout logits (`[B, K_s, V]` or `[N_s, V]`) and ground-truth token targets (`[B * K_s]`).
///
/// Empty `stage_weights` defaults to uniform `1.0` per stage; non-empty `stage_weights` must match
/// `stage_logits.len()` with finite non-negative entries summing to a strictly positive value.
pub fn compute_dloop_loop_aware_loss(
    ctx: &ComputeContext,
    stage_logits: &[&DenseTensor],
    stage_targets: &[&[u32]],
    stage_weights: &[f32],
) -> ComputeResult<DLoopLoopAwareLossReport> {
    if stage_logits.is_empty() {
        return Err(ComputeError::InvalidArgument(
            "compute_dloop_loop_aware_loss requires at least one stage",
        ));
    }
    if stage_logits.len() != stage_targets.len() {
        return Err(ComputeError::InvalidArgument(
            "compute_dloop_loop_aware_loss stage_logits / stage_targets length mismatch",
        ));
    }
    let num_stages = stage_logits.len();
    if !stage_weights.is_empty() && stage_weights.len() != num_stages {
        return Err(ComputeError::InvalidArgument(
            "compute_dloop_loop_aware_loss stage_weights length mismatch",
        ));
    }

    let mut resolved_weights = Vec::with_capacity(num_stages);
    let mut weight_sum = 0.0f64;
    for s in 0..num_stages {
        let w = if stage_weights.is_empty() {
            1.0f32
        } else {
            stage_weights[s]
        };
        if !w.is_finite() || w < 0.0 {
            return Err(ComputeError::InvalidArgument(
                "compute_dloop_loop_aware_loss stage weight must be finite and >= 0",
            ));
        }
        resolved_weights.push(w);
        weight_sum += w as f64;
    }
    if weight_sum <= 0.0 || !weight_sum.is_finite() {
        return Err(ComputeError::InvalidArgument(
            "compute_dloop_loop_aware_loss stage weights sum must be > 0",
        ));
    }

    let mut per_stage_ce_loss = Vec::with_capacity(num_stages);
    let mut per_stage_mean_confidence = Vec::with_capacity(num_stages);
    let mut weighted_ce_acc = 0.0f64;

    for s in 0..num_stages {
        let logits = stage_logits[s];
        let targets = stage_targets[s];
        let (n_rows, vocab) = match logits.rank() {
            2 => (logits.dims()[0], logits.dims()[1]),
            3 => (
                logits
                    .dims()[0]
                    .checked_mul(logits.dims()[1])
                    .ok_or(ComputeError::InvalidArgument(
                        "compute_dloop_loop_aware_loss logit row count overflow",
                    ))?,
                logits.dims()[2],
            ),
            _ => {
                return Err(ComputeError::InvalidArgument(
                    "compute_dloop_loop_aware_loss expects logits of shape [B, K, V] or [N, V]",
                ));
            }
        };
        if n_rows == 0 || vocab == 0 {
            return Err(ComputeError::InvalidArgument(
                "compute_dloop_loop_aware_loss requires non-empty logits",
            ));
        }
        if targets.len() != n_rows {
            return Err(ComputeError::InvalidArgument(
                "compute_dloop_loop_aware_loss targets length does not match logit positions",
            ));
        }

        let raw = logits.to_f32_vec(ctx)?;
        if raw.len() != n_rows * vocab {
            return Err(ComputeError::InvalidArgument(
                "compute_dloop_loop_aware_loss logit buffer length mismatch",
            ));
        }

        let mut stage_nll = 0.0f64;
        let mut stage_conf = 0.0f64;
        for (r, &tgt_u32) in targets.iter().enumerate() {
            let tgt = tgt_u32 as usize;
            if tgt >= vocab {
                return Err(ComputeError::InvalidArgument(
                    "compute_dloop_loop_aware_loss target token id out of vocab range",
                ));
            }
            let row = &raw[r * vocab..(r + 1) * vocab];
            let mut max_val = f64::NEG_INFINITY;
            for &z in row {
                if !z.is_finite() {
                    return Err(ComputeError::InvalidArgument(
                        "compute_dloop_loop_aware_loss encountered non-finite logit",
                    ));
                }
                let zf = z as f64;
                if zf > max_val {
                    max_val = zf;
                }
            }
            let mut sum_exp = 0.0f64;
            for &z in row {
                sum_exp += ((z as f64) - max_val).exp();
            }
            let log_z = max_val + sum_exp.ln();
            let log_p_tgt = (row[tgt] as f64) - log_z;
            let top1_prob = (max_val - log_z).exp();
            stage_nll += -log_p_tgt;
            stage_conf += top1_prob;
        }

        let mean_ce = stage_nll / (n_rows as f64);
        let mean_conf = stage_conf / (n_rows as f64);
        if !mean_ce.is_finite() || !mean_conf.is_finite() {
            return Err(ComputeError::InvalidArgument(
                "compute_dloop_loop_aware_loss produced non-finite loss or confidence",
            ));
        }
        per_stage_ce_loss.push(mean_ce as f32);
        per_stage_mean_confidence.push(mean_conf as f32);
        weighted_ce_acc += (resolved_weights[s] as f64) * mean_ce;
    }

    let weighted_total_loss = (weighted_ce_acc / weight_sum) as f32;
    if !weighted_total_loss.is_finite() {
        return Err(ComputeError::InvalidArgument(
            "compute_dloop_loop_aware_loss produced non-finite weighted_total_loss",
        ));
    }

    Ok(DLoopLoopAwareLossReport {
        per_stage_ce_loss,
        weighted_total_loss,
        per_stage_mean_confidence,
        stages_trained: num_stages,
    })
}

/// Zero-extra-parameter higher-order wrapper implementing NAVER AI Lab's **DLoop: Looped
/// Speculative Decoding** (`arXiv:2610.07659`, ICLR 2027) over ANY [`SpeculativeDrafter`].
///
/// Chains consecutive unverified drafting stages by feeding the wrapped drafter's own final hidden
/// state $\tilde{h}$ (`DraftProposal::final_hidden`) and last drafted anchor tokens back into the
/// next drafting stage whenever the stage confidence score $c_s$ passes `config.confidence_threshold`,
/// preserving `target_layer_contexts` and eliminating intermediate target-model verifications.
pub struct DLoopSpeculativeDrafter<D: SpeculativeDrafter> {
    pub inner: D,
    pub config: DLoopConfig,
}

impl<D: SpeculativeDrafter> DLoopSpeculativeDrafter<D> {
    /// Wraps any [`SpeculativeDrafter`] with DLoop confidence-gated looping (zero extra weights).
    pub fn new(inner: D, config: DLoopConfig) -> ComputeResult<Self> {
        config.validate()?;
        Ok(Self { inner, config })
    }

    /// Executes confidence-gated multi-stage drafting and returns full stage telemetry alongside
    /// the accumulated [`DraftProposal`].
    pub fn propose_looped_draft(
        &self,
        ctx: &ComputeContext,
        draft_ctx: &DraftContext,
        scheduler: &dyn VerificationLengthScheduler,
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<DLoopLoopedProposal> {
        self.config.validate()?;
        if draft_ctx.last_hidden.rank() != 2 {
            return Err(ComputeError::InvalidArgument(
                "DLoopSpeculativeDrafter expects draft_ctx.last_hidden of shape [B, D]",
            ));
        }
        let b = draft_ctx.last_hidden.dims()[0];
        let d = draft_ctx.last_hidden.dims()[1];
        if b == 0 || d != self.inner.d_model() {
            return Err(ComputeError::InvalidArgument(
                "DLoopSpeculativeDrafter last_hidden batch or d_model mismatch",
            ));
        }
        if draft_ctx.anchor_tokens.len() != b {
            return Err(ComputeError::InvalidArgument(
                "DLoopSpeculativeDrafter anchor_tokens batch mismatch",
            ));
        }

        let mut cur_ctx = draft_ctx.clone();
        let mut acc_tokens = vec![Vec::new(); b];
        let mut acc_probs = vec![Vec::new(); b];
        let mut acc_confs = vec![Vec::new(); b];
        let mut stage_logits_chunks = Vec::with_capacity(self.config.max_draft_loops);
        let mut all_have_logits = true;
        let mut total_passes = 0usize;
        let mut total_tokens = 0usize;
        let mut last_final_hidden: Option<DenseTensor> = None;
        let mut stages = Vec::with_capacity(self.config.max_draft_loops);
        let mut stopped_by_confidence_gate = false;

        for stage_idx in 0..self.config.max_draft_loops {
            let stage_prop =
                self.inner
                    .propose_draft(ctx, &cur_ctx, scheduler, prefix, overlay)?;
            if stage_prop.draft_tokens.len() != b
                || stage_prop.draft_probs.len() != b
                || stage_prop.step_confidences.len() != b
            {
                return Err(ComputeError::InvalidArgument(
                    "DLoop inner drafter returned mismatched batch size",
                ));
            }
            let stage_k = stage_prop.draft_tokens[0].len();
            if stage_k == 0 {
                return Err(ComputeError::InvalidArgument(
                    "DLoop inner drafter proposed zero tokens in stage",
                ));
            }
            for bi in 0..b {
                if stage_prop.draft_tokens[bi].len() != stage_k
                    || stage_prop.draft_probs[bi].len() != stage_k
                    || stage_prop.step_confidences[bi].len() != stage_k
                {
                    return Err(ComputeError::InvalidArgument(
                        "DLoop inner drafter returned ragged batch lengths",
                    ));
                }
            }

            let remaining = self
                .config
                .max_total_draft_tokens
                .saturating_sub(total_tokens);
            let take_k = stage_k.min(remaining);
            if take_k == 0 {
                break;
            }

            // Synchronize batch safely by gating on the minimum confidence across all batch items.
            let mut min_conf = f32::INFINITY;
            for probs_row in &stage_prop.draft_probs {
                let c = dloop_stage_confidence(&probs_row[..take_k], self.config.metric)?;
                if c < min_conf {
                    min_conf = c;
                }
            }

            for bi in 0..b {
                acc_tokens[bi].extend_from_slice(&stage_prop.draft_tokens[bi][..take_k]);
                acc_probs[bi].extend_from_slice(&stage_prop.draft_probs[bi][..take_k]);
                acc_confs[bi].extend_from_slice(&stage_prop.step_confidences[bi][..take_k]);
            }
            total_passes += stage_prop.drafter_forward_passes;
            total_tokens += take_k;

            if all_have_logits {
                if let Some(logits) = stage_prop.draft_logits {
                    if logits.rank() == 3 && logits.dims()[0] == b && logits.dims()[1] >= take_k {
                        let clipped = if logits.dims()[1] > take_k {
                            slice_dim(ctx, &logits, 1, 0, take_k)?
                        } else {
                            logits
                        };
                        stage_logits_chunks.push(clipped);
                    } else {
                        all_have_logits = false;
                        stage_logits_chunks.clear();
                    }
                } else {
                    all_have_logits = false;
                    stage_logits_chunks.clear();
                }
            }

            let next_hidden = stage_prop.final_hidden;
            last_final_hidden = next_hidden.clone();

            let hit_loop_cap = stage_idx + 1 >= self.config.max_draft_loops;
            let hit_token_cap = total_tokens >= self.config.max_total_draft_tokens;
            let missing_hidden = next_hidden.is_none();
            let failed_confidence = min_conf < self.config.confidence_threshold;
            let continued_loop =
                !(hit_loop_cap || hit_token_cap || missing_hidden || failed_confidence);

            stages.push(DLoopStageRecord {
                stage_index: stage_idx,
                tokens_proposed: take_k,
                confidence_score: min_conf,
                continued_loop,
            });

            if !continued_loop {
                if !hit_loop_cap && !hit_token_cap && !missing_hidden && failed_confidence {
                    stopped_by_confidence_gate = true;
                }
                break;
            }

            if let Some(self_hidden) = next_hidden {
                if self_hidden.rank() != 2
                    || self_hidden.dims()[0] != b
                    || self_hidden.dims()[1] != d
                {
                    return Err(ComputeError::InvalidArgument(
                        "DLoop inner drafter returned final_hidden with mismatched [B, D] shape",
                    ));
                }
                let mut next_anchors = Vec::with_capacity(b);
                for row in &acc_tokens {
                    let Some(&tok) = row.last() else {
                        return Err(ComputeError::InvalidArgument(
                            "DLoop anchor token missing after stage",
                        ));
                    };
                    next_anchors.push(tok);
                }
                // Chain unverified self-hidden state \tilde{h} & last drafted tokens while
                // preserving verified `target_layer_contexts` with zero target-model calls.
                cur_ctx.last_hidden = self_hidden;
                cur_ctx.anchor_tokens = next_anchors;
            }
        }

        let draft_logits = if all_have_logits {
            concat_logits_dim1(ctx, stage_logits_chunks)?
        } else {
            None
        };
        let stages_executed = stages.len();
        let saved_target_verifies = stages_executed.saturating_sub(1);

        Ok(DLoopLoopedProposal {
            proposal: DraftProposal {
                kind: self.inner.drafter_kind(),
                draft_tokens: acc_tokens,
                draft_probs: acc_probs,
                step_confidences: acc_confs,
                drafter_forward_passes: total_passes,
                draft_logits,
                final_hidden: last_final_hidden,
            },
            stages,
            stages_executed,
            saved_target_verifies,
            stopped_by_confidence_gate,
        })
    }

    /// Loop-Aware Training rollout: executes `num_stages` unverified chained drafting stages by
    /// feeding each stage's self-hidden state $\tilde{h}$ into the next stage (ignoring the
    /// inference early-stop gate so every stage trains on self-generated hidden states) and
    /// computes exact per-stage & weighted cross-entropy loss via [`compute_dloop_loop_aware_loss`].
    #[allow(clippy::too_many_arguments)]
    pub fn run_loop_aware_training_rollout(
        &self,
        ctx: &ComputeContext,
        initial_ctx: &DraftContext,
        target_sequences: &[Vec<u32>],
        num_stages: usize,
        scheduler: &dyn VerificationLengthScheduler,
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<DLoopLoopAwareLossReport> {
        self.config.validate()?;
        if num_stages == 0 {
            return Err(ComputeError::InvalidArgument(
                "run_loop_aware_training_rollout requires num_stages >= 1",
            ));
        }
        if initial_ctx.last_hidden.rank() != 2 {
            return Err(ComputeError::InvalidArgument(
                "run_loop_aware_training_rollout expects initial_ctx.last_hidden [B, D]",
            ));
        }
        let b = initial_ctx.last_hidden.dims()[0];
        let d = initial_ctx.last_hidden.dims()[1];
        if b == 0 || d != self.inner.d_model() {
            return Err(ComputeError::InvalidArgument(
                "run_loop_aware_training_rollout batch or d_model mismatch",
            ));
        }
        if initial_ctx.anchor_tokens.len() != b || target_sequences.len() != b {
            return Err(ComputeError::InvalidArgument(
                "run_loop_aware_training_rollout anchor_tokens or target_sequences batch mismatch",
            ));
        }

        let mut cur_ctx = initial_ctx.clone();
        let mut stage_logits_owned = Vec::with_capacity(num_stages);
        let mut stage_targets_owned = Vec::with_capacity(num_stages);
        let mut token_offset = 0usize;

        for stage_idx in 0..num_stages {
            let stage_prop =
                self.inner
                    .propose_draft(ctx, &cur_ctx, scheduler, prefix, overlay)?;
            let Some(logits) = stage_prop.draft_logits else {
                return Err(ComputeError::InvalidArgument(
                    "run_loop_aware_training_rollout requires inner drafter to return draft_logits",
                ));
            };
            if logits.rank() != 3
                || logits.dims()[0] != b
                || logits.dims()[2] != self.inner.vocab_size()
            {
                return Err(ComputeError::InvalidArgument(
                    "run_loop_aware_training_rollout stage draft_logits shape mismatch",
                ));
            }
            let stage_k = logits.dims()[1];
            if stage_k == 0 {
                return Err(ComputeError::InvalidArgument(
                    "run_loop_aware_training_rollout stage proposed zero tokens",
                ));
            }

            let mut flat_targets = Vec::with_capacity(b * stage_k);
            for seq in target_sequences {
                if seq.len() < token_offset + stage_k {
                    return Err(ComputeError::InvalidArgument(
                        "run_loop_aware_training_rollout target_sequences too short for rollout",
                    ));
                }
                flat_targets.extend_from_slice(&seq[token_offset..token_offset + stage_k]);
            }
            token_offset += stage_k;

            stage_logits_owned.push(logits);
            stage_targets_owned.push(flat_targets);

            if stage_idx + 1 < num_stages {
                let Some(self_hidden) = stage_prop.final_hidden else {
                    return Err(ComputeError::InvalidArgument(
                        "run_loop_aware_training_rollout requires inner drafter final_hidden for chaining",
                    ));
                };
                if self_hidden.rank() != 2
                    || self_hidden.dims()[0] != b
                    || self_hidden.dims()[1] != d
                {
                    return Err(ComputeError::InvalidArgument(
                        "run_loop_aware_training_rollout final_hidden shape mismatch",
                    ));
                }
                if stage_prop.draft_tokens.len() != b {
                    return Err(ComputeError::InvalidArgument(
                        "run_loop_aware_training_rollout draft_tokens batch mismatch",
                    ));
                }
                let mut next_anchors = Vec::with_capacity(b);
                for row in &stage_prop.draft_tokens {
                    let Some(&tok) = row.last() else {
                        return Err(ComputeError::InvalidArgument(
                            "run_loop_aware_training_rollout stage produced empty draft_tokens",
                        ));
                    };
                    next_anchors.push(tok);
                }
                cur_ctx.last_hidden = self_hidden;
                cur_ctx.anchor_tokens = next_anchors;
            }
        }

        let logit_refs: Vec<&DenseTensor> = stage_logits_owned.iter().collect();
        let target_refs: Vec<&[u32]> = stage_targets_owned.iter().map(Vec::as_slice).collect();
        let weights = self.config.effective_stage_weights(num_stages);

        compute_dloop_loop_aware_loss(ctx, &logit_refs, &target_refs, &weights)
    }
}

impl<D: SpeculativeDrafter> SpeculativeDrafter for DLoopSpeculativeDrafter<D> {
    fn drafter_name(&self) -> &'static str {
        "dloop_speculative_drafter"
    }

    fn drafter_kind(&self) -> DrafterKind {
        self.inner.drafter_kind()
    }

    fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }

    fn d_model(&self) -> usize {
        self.inner.d_model()
    }

    fn max_draft_tokens(&self) -> usize {
        self.config.max_total_draft_tokens
    }

    fn propose_draft(
        &self,
        ctx: &ComputeContext,
        draft_ctx: &DraftContext,
        scheduler: &dyn VerificationLengthScheduler,
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<DraftProposal> {
        self.propose_looped_draft(ctx, draft_ctx, scheduler, prefix, overlay)
            .map(|looped| looped.proposal)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;

    fn make_draft_ctx(ctx: &ComputeContext, b: usize, d: usize, seed: u64) -> DraftContext {
        let mut rng = SplitMix64::new(seed);
        let last_hidden =
            DenseTensor::from_f32_slice(ctx, &[b as i64, d as i64], &rng.normal_vec(b * d, 0.5))
                .expect("last_hidden");
        let tgt_l1 = DenseTensor::from_f32_slice(
            ctx,
            &[b as i64, 4, d as i64],
            &rng.normal_vec(b * 4 * d, 0.4),
        )
        .expect("tgt_l1");
        let tgt_l2 = DenseTensor::from_f32_slice(
            ctx,
            &[b as i64, 4, d as i64],
            &rng.normal_vec(b * 4 * d, 0.4),
        )
        .expect("tgt_l2");
        let anchor_tokens = (0..b).map(|i| (i as u32) + 3).collect();
        DraftContext {
            last_hidden,
            anchor_tokens,
            target_layer_contexts: vec![tgt_l1, tgt_l2],
        }
    }

    #[test]
    fn dloop_stage_confidence_metrics_and_validation() {
        let probs = [0.8f32, 0.5, 0.9];
        let expected_sum_lp = (0.8f64.ln() + 0.5f64.ln() + 0.9f64.ln()) as f32;
        let expected_mean_lp = expected_sum_lp / 3.0;
        let expected_prod = (0.8f64 * 0.5 * 0.9) as f32;

        let sum_lp = dloop_stage_confidence(&probs, DLoopConfidenceMetric::SumLogProb).unwrap();
        let mean_lp = dloop_stage_confidence(&probs, DLoopConfidenceMetric::MeanLogProb).unwrap();
        let prod = dloop_stage_confidence(&probs, DLoopConfidenceMetric::ProductProb).unwrap();

        assert!((sum_lp - expected_sum_lp).abs() < 1e-6);
        assert!(sum_lp <= 0.0);
        assert!((mean_lp - expected_mean_lp).abs() < 1e-6);
        assert!((prod - expected_prod).abs() < 1e-6);
        assert!((0.0..=1.0).contains(&prod));

        // Zero probability stays finite via eps clamp for log metrics and equals 0 for ProductProb.
        let z_lp = dloop_stage_confidence(&[0.0, 1.0], DLoopConfidenceMetric::SumLogProb).unwrap();
        assert!(z_lp.is_finite() && z_lp < 0.0);
        let z_prod =
            dloop_stage_confidence(&[0.0, 1.0], DLoopConfidenceMetric::ProductProb).unwrap();
        assert_eq!(z_prod, 0.0);

        // Reject empty, NaN, +/-Inf, and negative inputs.
        assert!(dloop_stage_confidence(&[], DLoopConfidenceMetric::SumLogProb).is_err());
        assert!(dloop_stage_confidence(&[0.5, f32::NAN], DLoopConfidenceMetric::SumLogProb).is_err());
        assert!(
            dloop_stage_confidence(&[f32::INFINITY], DLoopConfidenceMetric::MeanLogProb).is_err()
        );
        assert!(
            dloop_stage_confidence(&[f32::NEG_INFINITY], DLoopConfidenceMetric::ProductProb).is_err()
        );
        assert!(dloop_stage_confidence(&[-0.1, 0.5], DLoopConfidenceMetric::ProductProb).is_err());
    }

    #[test]
    fn dloop_config_defaults_and_validation() {
        let def = DLoopConfig::default();
        assert_eq!(def.max_draft_loops, 4);
        assert_eq!(def.max_total_draft_tokens, 32);
        assert!((def.confidence_threshold - (-0.5)).abs() < 1e-6);
        assert_eq!(def.metric, DLoopConfidenceMetric::SumLogProb);
        assert!(def.validate().is_ok());
        assert_eq!(def.effective_stage_weights(3), vec![1.0, 1.0, 1.0]);

        assert!(DLoopConfig {
            max_draft_loops: 0,
            ..DLoopConfig::default()
        }
        .validate()
        .is_err());
        assert!(DLoopConfig {
            max_total_draft_tokens: 0,
            ..DLoopConfig::default()
        }
        .validate()
        .is_err());
        assert!(DLoopConfig {
            confidence_threshold: f32::NAN,
            ..DLoopConfig::default()
        }
        .validate()
        .is_err());
        assert!(DLoopConfig {
            loop_aware_stage_weights: vec![1.0, -0.2],
            ..DLoopConfig::default()
        }
        .validate()
        .is_err());
        assert!(DLoopConfig {
            loop_aware_stage_weights: vec![f32::INFINITY],
            ..DLoopConfig::default()
        }
        .validate()
        .is_err());
    }

    #[allow(clippy::too_many_arguments)]
    fn verify_dloop_behavior_for_drafter<D: SpeculativeDrafter + 'static>(
        ctx: &ComputeContext,
        make_inner: impl Fn() -> D,
        expected_kind: DrafterKind,
        stage_tokens: usize,
        expected_passes_per_stage: usize,
        b: usize,
        d: usize,
        v: usize,
    ) {
        let dctx = make_draft_ctx(ctx, b, d, 9001);
        let sched = StaticVerificationScheduler {
            draft_len: stage_tokens,
        };

        // 1. Permissive threshold: runs all 3 stages, saves 2 target verifies.
        let permissive_cfg = DLoopConfig {
            max_draft_loops: 3,
            max_total_draft_tokens: 32,
            confidence_threshold: -100.0,
            metric: DLoopConfidenceMetric::SumLogProb,
            loop_aware_stage_weights: Vec::new(),
        };
        let dloop = DLoopSpeculativeDrafter::new(make_inner(), permissive_cfg).unwrap();
        assert_eq!(dloop.drafter_kind(), expected_kind);
        assert_eq!(dloop.d_model(), d);
        assert_eq!(dloop.vocab_size(), v);
        assert_eq!(dloop.max_draft_tokens(), 32);

        let looped = dloop
            .propose_looped_draft(ctx, &dctx, &sched, "dloop", &NoopParamOverlay)
            .unwrap();
        assert_eq!(looped.stages_executed, 3);
        assert_eq!(looped.saved_target_verifies, 2);
        assert!(!looped.stopped_by_confidence_gate);
        assert_eq!(looped.stages.len(), 3);
        assert!(looped.stages[0].continued_loop);
        assert!(looped.stages[1].continued_loop);
        assert!(!looped.stages[2].continued_loop);
        assert_eq!(looped.proposal.kind, expected_kind);
        assert_eq!(
            looped.proposal.drafter_forward_passes,
            3 * expected_passes_per_stage
        );
        for bi in 0..b {
            assert_eq!(looped.proposal.draft_tokens[bi].len(), 3 * stage_tokens);
            assert_eq!(looped.proposal.draft_probs[bi].len(), 3 * stage_tokens);
            assert_eq!(looped.proposal.step_confidences[bi].len(), 3 * stage_tokens);
        }
        let final_h = looped
            .proposal
            .final_hidden
            .as_ref()
            .expect("final_hidden populated");
        assert_eq!(final_h.rank(), 2);
        assert_eq!(&final_h.dims()[..2], &[b, d]);
        let init_h_v = dctx.last_hidden.to_f32_vec(ctx).unwrap();
        let final_h_v = final_h.to_f32_vec(ctx).unwrap();
        assert!(final_h_v.iter().all(|x| x.is_finite()));
        let hidden_delta = init_h_v
            .iter()
            .zip(final_h_v.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(
            hidden_delta > 1e-4,
            "self-hidden state must evolve across chained drafting stages"
        );
        let logits = looped
            .proposal
            .draft_logits
            .as_ref()
            .expect("draft_logits populated");
        assert_eq!(logits.rank(), 3);
        assert_eq!(&logits.dims()[..3], &[b, 3 * stage_tokens, v]);
        assert!(logits.to_f32_vec(ctx).unwrap().iter().all(|x| x.is_finite()));

        // Verify transparent `Arc<dyn SpeculativeDrafter>` compatibility (e.g. FrontierSpeculativeBridge).
        let dyn_drafter: Arc<dyn SpeculativeDrafter> = Arc::new(dloop);
        let dyn_prop = dyn_drafter
            .propose_draft(ctx, &dctx, &sched, "dloop", &NoopParamOverlay)
            .unwrap();
        assert_eq!(dyn_prop.kind, expected_kind);
        assert_eq!(dyn_prop.draft_tokens[0].len(), 3 * stage_tokens);

        // 2. Strict threshold: halts after stage 1 via confidence gate.
        let strict_cfg = DLoopConfig {
            max_draft_loops: 3,
            max_total_draft_tokens: 32,
            confidence_threshold: -1e-6,
            metric: DLoopConfidenceMetric::SumLogProb,
            loop_aware_stage_weights: Vec::new(),
        };
        let dloop_strict = DLoopSpeculativeDrafter::new(make_inner(), strict_cfg).unwrap();
        let gated = dloop_strict
            .propose_looped_draft(ctx, &dctx, &sched, "dloop", &NoopParamOverlay)
            .unwrap();
        assert_eq!(gated.stages_executed, 1);
        assert_eq!(gated.saved_target_verifies, 0);
        assert!(gated.stopped_by_confidence_gate);
        assert_eq!(gated.stages.len(), 1);
        assert!(!gated.stages[0].continued_loop);
        assert_eq!(gated.proposal.draft_tokens[0].len(), stage_tokens);
        assert_eq!(
            gated.proposal.drafter_forward_passes,
            expected_passes_per_stage
        );

        // 3. Token cap truncation across looped stages.
        let cap_tokens = stage_tokens + 1;
        let cap_cfg = DLoopConfig {
            max_draft_loops: 4,
            max_total_draft_tokens: cap_tokens,
            confidence_threshold: -100.0,
            metric: DLoopConfidenceMetric::SumLogProb,
            loop_aware_stage_weights: Vec::new(),
        };
        let dloop_cap = DLoopSpeculativeDrafter::new(make_inner(), cap_cfg).unwrap();
        let capped = dloop_cap
            .propose_looped_draft(ctx, &dctx, &sched, "dloop", &NoopParamOverlay)
            .unwrap();
        assert_eq!(capped.stages_executed, 2);
        assert_eq!(capped.saved_target_verifies, 1);
        assert!(!capped.stopped_by_confidence_gate);
        assert_eq!(capped.proposal.draft_tokens[0].len(), cap_tokens);
        let capped_logits = capped.proposal.draft_logits.as_ref().unwrap();
        assert_eq!(capped_logits.rank(), 3);
        assert_eq!(&capped_logits.dims()[..3], &[b, cap_tokens, v]);
    }

    #[test]
    fn dloop_wraps_mtp_dflash_and_dspark_confidence_gates() {
        let ctx = ComputeContext::cpu(1).unwrap();
        let (b, d, v) = (2usize, 16usize, 32usize);

        verify_dloop_behavior_for_drafter(
            &ctx,
            || MtpModuleChain::new(&ctx, v, d, 3, 0.3, 101).unwrap(),
            DrafterKind::MtpChain,
            3,
            3,
            b,
            d,
            v,
        );
        verify_dloop_behavior_for_drafter(
            &ctx,
            || DFlashBlockDiffusionDrafter::new(&ctx, v, d, 4, 2, 202).unwrap(),
            DrafterKind::DFlashBlockDiffusion,
            4,
            1,
            b,
            d,
            v,
        );
        verify_dloop_behavior_for_drafter(
            &ctx,
            || DSparkConfidenceDrafter::new(&ctx, v, d, 8, 4, 303).unwrap(),
            DrafterKind::DSparkConfidence,
            4,
            4,
            b,
            d,
            v,
        );
    }

    #[test]
    fn dloop_loop_aware_loss_exact_closed_form() {
        let ctx = ComputeContext::cpu(1).unwrap();
        // Stage 0: [B=1, K=2, V=3], uniform logits -> exact CE = ln(3), top1 prob = 1/3.
        let s0 = DenseTensor::from_f32_slice(&ctx, &[1, 2, 3], &[0.0, 0.0, 0.0, 2.0, 2.0, 2.0])
            .unwrap();
        // Stage 1: [B=1, K=2, V=3], peaked logits [log(2), 0, 0] -> softmax = [0.5, 0.25, 0.25].
        let ln2 = 2.0f32.ln();
        let s1 = DenseTensor::from_f32_slice(&ctx, &[1, 2, 3], &[ln2, 0.0, 0.0, 0.0, ln2, 0.0])
            .unwrap();
        // Stage 2: rank-2 [N=1, V=3], logits [0, 0, log(2)] -> softmax = [0.25, 0.25, 0.5], target 0 -> CE = ln(4).
        let s2 = DenseTensor::from_f32_slice(&ctx, &[1, 3], &[0.0, 0.0, ln2]).unwrap();

        let weights = [1.0f32, 0.5, 0.25];
        let report = compute_dloop_loop_aware_loss(
            &ctx,
            &[&s0, &s1, &s2],
            &[&[0u32, 2], &[0u32, 1], &[0u32]],
            &weights,
        )
        .unwrap();

        let exp_l0 = 3.0f64.ln();
        let exp_l1 = 2.0f64.ln();
        let exp_l2 = 4.0f64.ln();
        let exp_weighted = (1.0 * exp_l0 + 0.5 * exp_l1 + 0.25 * exp_l2) / 1.75;

        assert_eq!(report.stages_trained, 3);
        assert!((report.per_stage_ce_loss[0] as f64 - exp_l0).abs() < 1e-5);
        assert!((report.per_stage_ce_loss[1] as f64 - exp_l1).abs() < 1e-5);
        assert!((report.per_stage_ce_loss[2] as f64 - exp_l2).abs() < 1e-5);
        assert!((report.weighted_total_loss as f64 - exp_weighted).abs() < 1e-5);
        assert!((report.per_stage_mean_confidence[0] - (1.0 / 3.0)).abs() < 1e-5);
        assert!((report.per_stage_mean_confidence[1] - 0.5).abs() < 1e-5);
        assert!((report.per_stage_mean_confidence[2] - 0.5).abs() < 1e-5);

        // Error paths: empty stages, out-of-range target, length mismatch, non-finite weight.
        assert!(compute_dloop_loop_aware_loss(&ctx, &[], &[], &[]).is_err());
        assert!(compute_dloop_loop_aware_loss(&ctx, &[&s2], &[&[3u32]], &[1.0]).is_err());
        assert!(compute_dloop_loop_aware_loss(&ctx, &[&s2], &[&[0u32, 1]], &[1.0]).is_err());
        assert!(compute_dloop_loop_aware_loss(&ctx, &[&s2], &[&[0u32]], &[0.0]).is_err());
    }

    #[test]
    fn dloop_loop_aware_training_rollout_all_three_drafters() {
        let ctx = ComputeContext::cpu(1).unwrap();
        let (b, d, v) = (2usize, 16usize, 32usize);
        let dctx = make_draft_ctx(&ctx, b, d, 777);
        let targets: Vec<Vec<u32>> = (0..b)
            .map(|bi| (0..24).map(|t| ((bi * 7 + t * 3 + 1) % v) as u32).collect())
            .collect();
        // Use a strict inference threshold to prove training rollout ignores early-stop gating
        // and trains across ALL requested unverified stages.
        let train_cfg = DLoopConfig {
            max_draft_loops: 3,
            max_total_draft_tokens: 32,
            confidence_threshold: -1e-6,
            metric: DLoopConfidenceMetric::SumLogProb,
            loop_aware_stage_weights: vec![1.0, 0.7, 0.4],
        };

        let mtp = DLoopSpeculativeDrafter::new(
            MtpModuleChain::new(&ctx, v, d, 3, 0.3, 404).unwrap(),
            train_cfg.clone(),
        )
        .unwrap();
        let dflash = DLoopSpeculativeDrafter::new(
            DFlashBlockDiffusionDrafter::new(&ctx, v, d, 4, 2, 505).unwrap(),
            train_cfg.clone(),
        )
        .unwrap();
        let dspark = DLoopSpeculativeDrafter::new(
            DSparkConfidenceDrafter::new(&ctx, v, d, 8, 4, 606).unwrap(),
            train_cfg,
        )
        .unwrap();

        let mtp_rep = mtp
            .run_loop_aware_training_rollout(
                &ctx,
                &dctx,
                &targets,
                3,
                &StaticVerificationScheduler { draft_len: 3 },
                "mtp",
                &NoopParamOverlay,
            )
            .unwrap();
        let dflash_rep = dflash
            .run_loop_aware_training_rollout(
                &ctx,
                &dctx,
                &targets,
                3,
                &StaticVerificationScheduler { draft_len: 4 },
                "dflash",
                &NoopParamOverlay,
            )
            .unwrap();
        let dspark_rep = dspark
            .run_loop_aware_training_rollout(
                &ctx,
                &dctx,
                &targets,
                3,
                &StaticVerificationScheduler { draft_len: 4 },
                "dspark",
                &NoopParamOverlay,
            )
            .unwrap();

        for rep in [&mtp_rep, &dflash_rep, &dspark_rep] {
            assert_eq!(rep.stages_trained, 3);
            assert_eq!(rep.per_stage_ce_loss.len(), 3);
            assert_eq!(rep.per_stage_mean_confidence.len(), 3);
            assert!(rep.weighted_total_loss.is_finite() && rep.weighted_total_loss > 0.0);
            for (&ce, &conf) in rep
                .per_stage_ce_loss
                .iter()
                .zip(rep.per_stage_mean_confidence.iter())
            {
                assert!(ce.is_finite() && ce > 0.0);
                assert!(conf.is_finite() && conf > 0.0 && conf <= 1.0);
            }
            let expected_w = (1.0 * rep.per_stage_ce_loss[0]
                + 0.7 * rep.per_stage_ce_loss[1]
                + 0.4 * rep.per_stage_ce_loss[2])
                / 2.1;
            assert!((rep.weighted_total_loss - expected_w).abs() < 1e-5);
        }
    }
}
