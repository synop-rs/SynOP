//! Pillar 5: Multi-Token & Parallel Speculative Drafting SPI (`MTP` / `DFlash` / `DSpark`)
//!
//! Unifies three frontier speculative decoding paradigms behind two composable L3 SPIs:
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
//! 2. [`VerificationLengthScheduler`] SPI:
//!    - [`StaticVerificationScheduler`]: fixed verification budget `K`.
//!    - [`HardwareAwareConfidenceScheduler`]: DSpark hardware-aware dynamic scheduler that halts
//!      drafting as soon as the expected accepted length gain per verification FLOP/latency cost
//!      (`alpha_target_ratio`, memory-bandwidth roof) drops below the optimal threshold!

use synop_compute::{
    activation, add, binary_broadcast, i32_tensor_from_slice, matmul, softmax, ActivationOp,
    BinaryBroadcastOp, ComputeContext, ComputeError, ComputeResult, DenseTensor,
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

/// Helper: argmax + softmax max probability from logits `[B, V]`.
fn greedy_token_and_prob(
    ctx: &ComputeContext,
    logits_bv: &DenseTensor,
) -> ComputeResult<(Vec<u32>, Vec<f32>)> {
    let probs = softmax(ctx, logits_bv)?;
    let pv = probs.to_f32_vec(ctx)?;
    let b = logits_bv.dims()[0];
    let v = logits_bv.dims()[1];
    let mut toks = Vec::with_capacity(b);
    let mut ps = Vec::with_capacity(b);
    for bi in 0..b {
        let row = &pv[bi * v..(bi + 1) * v];
        let mut best_i = 0usize;
        let mut best_p = -1.0f32;
        for (i, &p) in row.iter().enumerate() {
            if p > best_p {
                best_p = p;
                best_i = i;
            }
        }
        toks.push(best_i as u32);
        ps.push(best_p.clamp(1e-6, 1.0));
    }
    Ok((toks, ps))
}

/// Helper: concatenate two `[B, D]` tensors along last dim -> `[B, 2D]`.
fn concat_last_dim_2d(
    ctx: &ComputeContext,
    a: &DenseTensor,
    b: &DenseTensor,
) -> ComputeResult<DenseTensor> {
    let batch = a.dims()[0];
    let da = a.dims()[1];
    let db = b.dims()[1];
    let av = a.to_f32_vec(ctx)?;
    let bv = b.to_f32_vec(ctx)?;
    let mut out = vec![0.0f32; batch * (da + db)];
    for bi in 0..batch {
        out[bi * (da + db)..bi * (da + db) + da].copy_from_slice(&av[bi * da..(bi + 1) * da]);
        out[bi * (da + db) + da..(bi + 1) * (da + db)]
            .copy_from_slice(&bv[bi * db..(bi + 1) * db]);
    }
    DenseTensor::from_f32_slice(ctx, &[batch as i64, (da + db) as i64], &out)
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
                let in_i32: Vec<i32> = in_toks.iter().map(|&u| u as i32).collect();
                let ids_t = i32_tensor_from_slice(ctx, &[b as i64, 1], &in_i32)?;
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
        let mut passes = 0usize;

        for k in 0..k_max {
            let in_i32: Vec<i32> = tok_cur.iter().map(|&u| u as i32).collect();
            let ids_t = i32_tensor_from_slice(ctx, &[b as i64, 1], &in_i32)?;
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

        Ok(DraftProposal {
            kind: DrafterKind::MtpChain,
            draft_tokens,
            draft_probs,
            step_confidences,
            drafter_forward_passes: passes,
            draft_logits: None,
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

        // 2. Build parallel masked draft queries `[B, K, D]` = anchor_hidden[:, None, :] + mask_slot_emb[:K, :].
        let anchor_v = draft_ctx.last_hidden.to_f32_vec(ctx)?;
        let slots_v = self.mask_slot_emb.to_f32_vec(ctx)?;
        let mut q_in = vec![0.0f32; b * k_len * d];
        for bi in 0..b {
            for ki in 0..k_len {
                let dst = (bi * k_len + ki) * d;
                for j in 0..d {
                    q_in[dst + j] = anchor_v[bi * d + j] + slots_v[ki * d + j];
                }
            }
        }
        let q_in_t = DenseTensor::from_f32_slice(ctx, &[b as i64, k_len as i64, d as i64], &q_in)?;

        // 3. SINGLE Non-Causal Block-Diffusion Attention Pass (`Q: [B, K, D]` attends bidirectionally
        //    to BOTH `[Target Multi-Layer KV: S_ctx]` AND `[Parallel Block Tokens: K]`).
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
        let qv = q_proj.to_f32_vec(ctx)?;
        let ktv = k_tgt.to_f32_vec(ctx)?;
        let vtv = v_tgt.to_f32_vec(ctx)?;
        let kbv = k_blk.to_f32_vec(ctx)?;
        let vbv = v_blk.to_f32_vec(ctx)?;
        let inv_sqrt_d = 1.0f32 / (d as f32).sqrt();

        // Full non-causal bidirectional attention across `s_tot = s_ctx + k_len` keys!
        let mut attn_v = vec![0.0f32; b * k_len * d];
        for bi in 0..b {
            let mut scores = vec![0.0f32; s_tot];
            for qi in 0..k_len {
                let q_off = (bi * k_len + qi) * d;
                let mut mx = f32::NEG_INFINITY;
                for kj in 0..s_tot {
                    let k_sl = if kj < s_ctx {
                        &ktv[(bi * s_ctx + kj) * d..(bi * s_ctx + kj + 1) * d]
                    } else {
                        &kbv[(bi * k_len + (kj - s_ctx)) * d..(bi * k_len + (kj - s_ctx) + 1) * d]
                    };
                    let mut dot = 0.0f32;
                    for j in 0..d {
                        dot += qv[q_off + j] * k_sl[j];
                    }
                    scores[kj] = dot * inv_sqrt_d;
                    mx = mx.max(scores[kj]);
                }
                let mut sum_e = 0.0f32;
                for s in &mut scores {
                    *s = (*s - mx).exp();
                    sum_e += *s;
                }
                let dst = (bi * k_len + qi) * d;
                for kj in 0..s_tot {
                    let w = scores[kj] / sum_e;
                    let v_sl = if kj < s_ctx {
                        &vtv[(bi * s_ctx + kj) * d..(bi * s_ctx + kj + 1) * d]
                    } else {
                        &vbv[(bi * k_len + (kj - s_ctx)) * d..(bi * k_len + (kj - s_ctx) + 1) * d]
                    };
                    for j in 0..d {
                        attn_v[dst + j] += w * v_sl[j];
                    }
                }
            }
        }
        let attn_t = DenseTensor::from_f32_slice(ctx, &[b as i64, k_len as i64, d as i64], &attn_v)?;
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

        // Parallel logits `[B, K, V]` in ONE pass!
        let logits_bkv = self.lm_head.forward_infer_with_overlay(
            ctx,
            &h_final,
            &join_param_path(prefix, "lm_head"),
            overlay,
        )?;
        let probs_bkv = softmax(ctx, &logits_bkv)?.to_f32_vec(ctx)?;

        let mut draft_tokens = vec![Vec::with_capacity(k_len); b];
        let mut draft_probs = vec![Vec::with_capacity(k_len); b];
        let mut step_confidences = vec![Vec::with_capacity(k_len); b];
        for bi in 0..b {
            for ki in 0..k_len {
                let row =
                    &probs_bkv[(bi * k_len + ki) * self.vocab_size..(bi * k_len + ki + 1) * self.vocab_size];
                let mut best_i = 0usize;
                let mut best_p = -1.0f32;
                for (vi, &p) in row.iter().enumerate() {
                    if p > best_p {
                        best_p = p;
                        best_i = vi;
                    }
                }
                draft_tokens[bi].push(best_i as u32);
                draft_probs[bi].push(best_p.clamp(1e-6, 1.0));
                step_confidences[bi].push(best_p.clamp(1e-6, 1.0));
            }
        }

        // Apply verification length scheduler truncation if configured.
        let keep_len = scheduler.choose_verify_length(&step_confidences[0]).min(k_len);
        for bi in 0..b {
            draft_tokens[bi].truncate(keep_len);
            draft_probs[bi].truncate(keep_len);
            step_confidences[bi].truncate(keep_len);
        }

        Ok(DraftProposal {
            kind: DrafterKind::DFlashBlockDiffusion,
            draft_tokens,
            draft_probs,
            step_confidences,
            drafter_forward_passes: 1, // True 1-pass parallel block diffusion!
            draft_logits: Some(logits_bkv),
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
        let mut passes = 0usize;

        let one = DenseTensor::from_f32_slice(ctx, &[1], &[1.0])?;
        let bias_t = DenseTensor::from_f32_slice(ctx, &[1], &[self.confidence_bias])?;

        for _step in 0..k_max {
            let in_i32: Vec<i32> = tok_cur.iter().map(|&u| u as i32).collect();
            let ids_t = i32_tensor_from_slice(ctx, &[b as i64, 1], &in_i32)?;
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

        let _ = matmul;
        Ok(DraftProposal {
            kind: DrafterKind::DSparkConfidence,
            draft_tokens,
            draft_probs,
            step_confidences,
            drafter_forward_passes: passes,
            draft_logits: None,
        })
    }
}
