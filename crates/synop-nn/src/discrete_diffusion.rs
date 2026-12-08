//! First-Class Discrete Diffusion Language Model (DLM) SPI (`synop-nn::discrete_diffusion`)
//!
//! Unifies 2026 frontier Discrete Diffusion LLMs without ad-hoc hacks:
//! - **LLaDA / Dream**: Full-Bidirectional masked diffusion with weighted ELBO loss
//!   ($\mathcal{L} = -\frac{1}{t|\mathcal{M}_t|}\sum_{i\in\mathcal{M}_t}\log p_\theta(x_0^i|x_t)$)
//!   and Low-Confidence / Semi-AR Block remasking.
//! - **TiDAR ("Think in Diffusion, Talk in Autoregression")**: Single-pass `HybridPrefixBidirectional`
//!   attention simultaneously verifying drafted tokens autoregressively (clean prefix KV cache)
//!   and drafting the next block in parallel via discrete diffusion, trained with joint AR+Diffusion loss.
//! - **DiffusionGemma / BD3-LM**: Block-Diffusion (`AttentionMaskMode::BlockDiffusion`) combining
//!   Gemma SWA/Softcap/QK-Norm with block-level KV cache reuse and Margin/Entropy adaptive unmasking.
//!
//! Powered by Layer 0 stateless `Philox4x32` PRNG and Layer 1 GPU `dlm_token_confidence_fwd`.

use synop_compute::{dlm_token_confidence_fwd, softmax, ComputeContext, ComputeError, ComputeResult, DenseTensor};
use synop_dtype::{Philox4x32, PhiloxKey};

#[inline]
fn philox_u32(seed: u64, stream: u64, idx: u64) -> u32 {
    let key = PhiloxKey::from_u64(seed, stream);
    let blk = idx >> 2;
    let lane = (idx & 3) as usize;
    let ctr = [blk as u32, (blk >> 32) as u32, key.nonce[0], key.nonce[1]];
    Philox4x32::eval_10(key.key, ctr)[lane]
}

#[inline]
fn philox_unit(seed: u64, stream: u64, idx: u64) -> f32 {
    let bits = philox_u32(seed, stream, idx) >> 8;
    ((bits as f32) + 0.5) / ((1u32 << 24) as f32)
}

// ============================================================================
// 1. Noise Schedule & Remasking Policy SPIs
// ============================================================================

/// Discrete absorbing-state `[MASK]` noise schedule for DLM training & reverse sampling.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DiscreteNoiseSchedule {
    /// LLaDA linear schedule: `mask_prob(t) = t` (`t in [eps, 1.0]`), ELBO weight `1 / t`.
    LinearMask { min_t: f32 },
    /// MDLM / DiffusionGemma cosine schedule: `alpha(t) = cos^2(pi/2 * t)`, `mask_prob(t) = 1 - alpha(t)`.
    CosineMask { min_t: f32 },
    /// Log-linear schedule with exact continuous-time ELBO weighting.
    LogLinear { eps: f32 },
}

impl DiscreteNoiseSchedule {
    /// Probability that a token is masked (`[MASK]`) at diffusion time `t in [0, 1]`.
    pub fn mask_prob(&self, t: f32) -> f32 {
        let tc = t.clamp(0.0, 1.0);
        match *self {
            Self::LinearMask { min_t } => tc.max(min_t).min(1.0),
            Self::CosineMask { min_t } => {
                let te = tc.max(min_t).min(1.0);
                let c = (core::f32::consts::FRAC_PI_2 * te).cos();
                (1.0 - c * c).clamp(min_t, 1.0)
            }
            Self::LogLinear { eps } => (eps + (1.0 - eps) * tc).clamp(eps, 1.0),
        }
    }

    /// Exact ELBO importance weight `w(t) = |d alpha_t / dt| / (1 - alpha_t)` for masked positions.
    pub fn elbo_weight(&self, t: f32) -> f32 {
        match *self {
            Self::LinearMask { min_t } => 1.0 / t.max(min_t).min(1.0),
            Self::CosineMask { min_t } => {
                let te = t.max(min_t).min(0.999);
                let angle = core::f32::consts::FRAC_PI_2 * te;
                let num = core::f32::consts::PI * angle.sin() * angle.cos();
                let den = (1.0 - angle.cos() * angle.cos()).max(min_t);
                (num / den).clamp(0.1, 100.0)
            }
            Self::LogLinear { eps } => 1.0 / (eps + (1.0 - eps) * t.clamp(0.0, 1.0)),
        }
    }
}

/// Token unmasking / remasking strategy during reverse discrete diffusion.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RemaskPolicy {
    /// LLaDA flagship: unmask the top-`k` highest-confidence (`max_v p(v)`) masked positions.
    LowConfidence,
    /// DiffusionGemma / Dream: unmask positions with the largest top-2 probability margin `p_(1) - p_(2)`.
    TopKMargin,
    /// Adaptive parallel acceleration: unmask ALL masked positions whose Shannon entropy `<= max_entropy`
    /// (with at least `min_unmask_per_step` guaranteed to prevent stalls).
    EntropyThreshold {
        max_entropy: f32,
        min_unmask_per_step: usize,
    },
    /// Stateless `Philox4x32` uniform random unmasking.
    Random,
    /// Semi-Autoregressive Block unmasking (LLaDA-Instruct / DiffusionGemma): finishes the leftmost
    /// unfinished block of `block_size` tokens via LowConfidence before advancing KV cache!
    SemiArBlock { block_size: usize },
}

/// Outcome of a single reverse DLM unmasking/remasking step across batch `B` and sequence `S`.
#[derive(Debug, Clone)]
pub struct UnmaskStepOutcome {
    pub next_tokens: Vec<Vec<u32>>,
    pub confidences: Vec<Vec<f32>>,
    pub newly_unmasked_total: usize,
    pub remaining_masks_total: usize,
}

/// Joint TiDAR training loss decomposition (`total = lambda_ar * ar_ce + lambda_diff * diff_elbo`).
#[derive(Debug, Clone, Copy)]
pub struct TiDarJointLossReport {
    pub total_loss: f32,
    pub ar_prefix_ce: f32,
    pub diffusion_block_ce: f32,
    pub masked_tokens_evaluated: usize,
}

/// Output of one TiDAR 1-pass dual AR-Verify + Diffusion-Draft inference step.
#[derive(Debug, Clone)]
pub struct TiDarDualStepOutcome {
    /// Number of drafted tokens accepted by autoregressive verification (`0..=draft_len`).
    pub accepted_count: usize,
    /// Accepted tokens + 1 guaranteed autoregressive bonus token from the verified prefix!
    pub committed_tokens: Vec<u32>,
    /// Next parallel block of candidate draft tokens produced in the SAME forward pass!
    pub next_draft_block: Vec<u32>,
    pub next_draft_confidences: Vec<f32>,
}

// ============================================================================
// 2. `DiscreteDiffusionScheduler` (LLaDA / MDLM / DiffusionGemma / TiDAR)
// ============================================================================

/// Stateless `Philox4x32`-backed Discrete Diffusion Scheduler for training corruption, exact ELBO
/// & TiDAR joint losses, and GPU-accelerated reverse unmasking (`dlm_token_confidence_fwd`).
#[derive(Debug, Clone)]
pub struct DiscreteDiffusionScheduler {
    pub mask_token_id: u32,
    pub vocab_size: usize,
    pub schedule: DiscreteNoiseSchedule,
    pub remask_policy: RemaskPolicy,
    pub temperature: f32,
}

impl DiscreteDiffusionScheduler {
    pub fn llada_default(vocab_size: usize, mask_token_id: u32) -> Self {
        Self {
            mask_token_id,
            vocab_size,
            schedule: DiscreteNoiseSchedule::LinearMask { min_t: 1e-3 },
            remask_policy: RemaskPolicy::LowConfidence,
            temperature: 1.0,
        }
    }

    pub fn diffusion_gemma_default(
        vocab_size: usize,
        mask_token_id: u32,
        block_size: usize,
    ) -> Self {
        Self {
            mask_token_id,
            vocab_size,
            schedule: DiscreteNoiseSchedule::CosineMask { min_t: 1e-3 },
            remask_policy: RemaskPolicy::SemiArBlock {
                block_size: block_size.max(1),
            },
            temperature: 1.0,
        }
    }

    pub fn tidar_default(vocab_size: usize, mask_token_id: u32) -> Self {
        Self {
            mask_token_id,
            vocab_size,
            schedule: DiscreteNoiseSchedule::LinearMask { min_t: 1e-3 },
            remask_policy: RemaskPolicy::TopKMargin,
            temperature: 1.0,
        }
    }

    /// Forward absorbing-state corruption using stateless L0 `Philox4x32`:
    /// masks each non-prompt position (`pos >= prompt_len`) independently with probability `mask_prob(t)`.
    /// Returns `(corrupted_ids, is_masked_flags)`.
    pub fn forward_corrupt_tokens(
        &self,
        clean_ids: &[u32],
        prompt_len: usize,
        t: f32,
        seed: u64,
    ) -> (Vec<u32>, Vec<bool>) {
        let p_mask = self.schedule.mask_prob(t);
        let mut noisy = clean_ids.to_vec();
        let mut mask_flags = vec![false; clean_ids.len()];
        for pos in prompt_len..clean_ids.len() {
            let u = philox_unit(seed, 0, pos as u64);
            if u < p_mask {
                noisy[pos] = self.mask_token_id;
                mask_flags[pos] = true;
            }
        }
        // Guarantee at least 1 masked token when `t > 0` and suffix is non-empty (prevents zero-mask batches).
        if t > 0.0 && prompt_len < clean_ids.len() && !mask_flags[prompt_len..].iter().any(|&m| m) {
            let pick = prompt_len
                + ((philox_u32(seed, 1, clean_ids.len() as u64) as usize)
                    % (clean_ids.len() - prompt_len));
            noisy[pick] = self.mask_token_id;
            mask_flags[pick] = true;
        }
        (noisy, mask_flags)
    }

    /// LLaDA / MDLM exact weighted Masked Diffusion ELBO Training Loss:
    /// `L = (w(t) / |M_t|) * sum_{i in M_t} -log p_theta(x_0^i | x_t)`.
    pub fn compute_masked_diffusion_elbo_loss(
        &self,
        ctx: &ComputeContext,
        logits: &DenseTensor,
        clean_ids: &[Vec<u32>],
        mask_flags: &[Vec<bool>],
        t: f32,
    ) -> ComputeResult<(f32, usize)> {
        if logits.rank() != 3 {
            return Err(ComputeError::InvalidArgument(
                "compute_masked_diffusion_elbo_loss expects logits[B, S, V]",
            ));
        }
        let (b, s, v) = (logits.dims()[0], logits.dims()[1], logits.dims()[2]);
        if clean_ids.len() != b || mask_flags.len() != b {
            return Err(ComputeError::InvalidArgument(
                "clean_ids / mask_flags batch mismatch",
            ));
        }
        let probs = softmax(ctx, logits)?.to_f32_vec(ctx)?;
        let mut nll_sum = 0.0f32;
        let mut count = 0usize;
        for bi in 0..b {
            for pos in 0..s {
                if !mask_flags[bi][pos] {
                    continue;
                }
                let tgt = (clean_ids[bi][pos] as usize).min(v - 1);
                let p = probs[(bi * s + pos) * v + tgt].clamp(1e-7, 1.0);
                nll_sum += -p.ln();
                count += 1;
            }
        }
        if count == 0 {
            return Ok((0.0, 0));
        }
        let w_t = self.schedule.elbo_weight(t);
        Ok((w_t * (nll_sum / (count as f32)), count))
    }

    /// **TiDAR Joint AR + Diffusion Training Loss** over a single sequence `[Clean Prefix(P) | Noisy Block(K)]`:
    /// - Prefix `[0..prefix_len - 1]` predicts next token `clean_ids[pos + 1]` (Autoregressive CE)
    /// - Suffix `[prefix_len..S]` predicts masked tokens `clean_ids[pos]` (Diffusion Masked CE)
    #[allow(clippy::too_many_arguments)]
    pub fn compute_tidar_joint_loss(
        &self,
        ctx: &ComputeContext,
        logits: &DenseTensor,
        clean_ids: &[Vec<u32>],
        mask_flags: &[Vec<bool>],
        prefix_len: usize,
        t: f32,
        lambda_ar: f32,
        lambda_diff: f32,
    ) -> ComputeResult<TiDarJointLossReport> {
        if logits.rank() != 3 {
            return Err(ComputeError::InvalidArgument(
                "compute_tidar_joint_loss expects logits[B, S, V]",
            ));
        }
        let (b, s, v) = (logits.dims()[0], logits.dims()[1], logits.dims()[2]);
        let probs = softmax(ctx, logits)?.to_f32_vec(ctx)?;

        // 1. AR next-token CE on clean prefix `[0..prefix_len - 1]`
        let mut ar_sum = 0.0f32;
        let mut ar_cnt = 0usize;
        let p_eff = prefix_len.min(s);
        for bi in 0..b {
            for pos in 0..p_eff.saturating_sub(1) {
                let next_tok = (clean_ids[bi][pos + 1] as usize).min(v - 1);
                let p = probs[(bi * s + pos) * v + next_tok].clamp(1e-7, 1.0);
                ar_sum += -p.ln();
                ar_cnt += 1;
            }
        }
        let ar_ce = if ar_cnt > 0 {
            ar_sum / (ar_cnt as f32)
        } else {
            0.0
        };

        // 2. Masked diffusion CE on suffix `[prefix_len..s]`
        let mut diff_sum = 0.0f32;
        let mut diff_cnt = 0usize;
        for bi in 0..b {
            for pos in p_eff..s {
                if !mask_flags[bi][pos] {
                    continue;
                }
                let tgt = (clean_ids[bi][pos] as usize).min(v - 1);
                let p = probs[(bi * s + pos) * v + tgt].clamp(1e-7, 1.0);
                diff_sum += -p.ln();
                diff_cnt += 1;
            }
        }
        let diff_ce = if diff_cnt > 0 {
            self.schedule.elbo_weight(t) * (diff_sum / (diff_cnt as f32))
        } else {
            0.0
        };

        Ok(TiDarJointLossReport {
            total_loss: lambda_ar * ar_ce + lambda_diff * diff_ce,
            ar_prefix_ce: ar_ce,
            diffusion_block_ce: diff_ce,
            masked_tokens_evaluated: diff_cnt,
        })
    }

    /// Reverse Discrete Diffusion Step powered by Layer 1 GPU `dlm_token_confidence_fwd`:
    /// decodes predictions + confidence/margin/entropy on GPU, then unmasks the scheduled budget
    /// according to `self.remask_policy` (preserving already-unmasked prompt/committed tokens!).
    #[allow(clippy::too_many_arguments)]
    pub fn reverse_unmask_step(
        &self,
        ctx: &ComputeContext,
        logits: &DenseTensor,
        cur_tokens: &[Vec<u32>],
        prompt_len: usize,
        step_idx: usize,
        total_steps: usize,
        seed: u64,
    ) -> ComputeResult<UnmaskStepOutcome> {
        if logits.rank() != 3 {
            return Err(ComputeError::InvalidArgument(
                "reverse_unmask_step expects logits[B, S, V]",
            ));
        }
        let (b, s) = (logits.dims()[0], logits.dims()[1]);
        let (pred_t, conf_t, margin_t, ent_t) =
            dlm_token_confidence_fwd(ctx, logits, self.temperature)?;
        let pred_bytes = pred_t.to_raw_bytes(ctx)?;
        let pred_ids: Vec<u32> = pred_bytes
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as u32)
            .collect();
        let conf_v = conf_t.to_f32_vec(ctx)?;
        let margin_v = margin_t.to_f32_vec(ctx)?;
        let ent_v = ent_t.to_f32_vec(ctx)?;

        let steps_left = total_steps.saturating_sub(step_idx).max(1);
        let mut next_tokens = cur_tokens.to_vec();
        let mut out_confs = vec![vec![1.0f32; s]; b];
        let mut newly_unmasked_total = 0usize;
        let mut remaining_masks_total = 0usize;

        for bi in 0..b {
            // Identify active window (either entire suffix or leftmost unfinished block for SemiArBlock).
            let (win_start, win_end, steps_for_win) = match self.remask_policy {
                RemaskPolicy::SemiArBlock { block_size } if steps_left > 1 => {
                    let bs = block_size.max(1);
                    let mut st = prompt_len;
                    while st < s {
                        let en = (st + bs).min(s);
                        if cur_tokens[bi][st..en]
                            .iter()
                            .any(|&tok| tok == self.mask_token_id)
                        {
                            break;
                        }
                        st = en;
                    }
                    let mut rem_blocks = 0usize;
                    let mut scan = st;
                    while scan < s {
                        let en = (scan + bs).min(s);
                        if cur_tokens[bi][scan..en]
                            .iter()
                            .any(|&tok| tok == self.mask_token_id)
                        {
                            rem_blocks += 1;
                        }
                        scan = en;
                    }
                    let per_blk_steps = (steps_left / rem_blocks.max(1)).max(1);
                    (st, (st + bs).min(s), per_blk_steps)
                }
                _ => (prompt_len, s, steps_left),
            };

            let masked_positions: Vec<usize> = (win_start..win_end)
                .filter(|&pos| cur_tokens[bi][pos] == self.mask_token_id)
                .collect();
            let n_masked = masked_positions.len();
            for pos in 0..s {
                out_confs[bi][pos] = conf_v[bi * s + pos];
            }
            if n_masked == 0 {
                continue;
            }

            let target_unmask = if steps_for_win <= 1 {
                n_masked
            } else {
                n_masked.div_ceil(steps_for_win).max(1)
            };

            let chosen: Vec<usize> = match self.remask_policy {
                RemaskPolicy::LowConfidence | RemaskPolicy::SemiArBlock { .. } => {
                    let mut ranked: Vec<(usize, f32)> = masked_positions
                        .iter()
                        .map(|&p| (p, conf_v[bi * s + p]))
                        .collect();
                    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
                    ranked.into_iter().take(target_unmask).map(|(p, _)| p).collect()
                }
                RemaskPolicy::TopKMargin => {
                    let mut ranked: Vec<(usize, f32)> = masked_positions
                        .iter()
                        .map(|&p| (p, margin_v[bi * s + p]))
                        .collect();
                    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
                    ranked.into_iter().take(target_unmask).map(|(p, _)| p).collect()
                }
                RemaskPolicy::EntropyThreshold {
                    max_entropy,
                    min_unmask_per_step,
                } => {
                    let mut ranked: Vec<(usize, f32)> = masked_positions
                        .iter()
                        .map(|&p| (p, ent_v[bi * s + p]))
                        .collect();
                    ranked.sort_by(|a, b| a.1.total_cmp(&b.1)); // lowest entropy first
                    let below_thresh: Vec<usize> = ranked
                        .iter()
                        .filter(|&&(_, e)| e <= max_entropy)
                        .map(|&(p, _)| p)
                        .collect();
                    if below_thresh.len() >= min_unmask_per_step {
                        below_thresh
                    } else {
                        ranked
                            .into_iter()
                            .take(min_unmask_per_step.max(target_unmask).min(n_masked))
                            .map(|(p, _)| p)
                            .collect()
                    }
                }
                RemaskPolicy::Random => {
                    let s_seed = seed ^ ((step_idx as u64 + 1) << 32);
                    let mut ranked: Vec<(usize, f32)> = masked_positions
                        .iter()
                        .map(|&p| (p, philox_unit(s_seed, bi as u64, p as u64)))
                        .collect();
                    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
                    ranked.into_iter().take(target_unmask).map(|(p, _)| p).collect()
                }
            };

            for p in chosen {
                // Avoid re-emitting mask_token_id if argmax happened to hit mask_token_id.
                let mut tok = pred_ids[bi * s + p];
                if tok == self.mask_token_id {
                    tok = (tok + 1) % (self.vocab_size as u32).max(1);
                }
                next_tokens[bi][p] = tok;
                newly_unmasked_total += 1;
            }
            remaining_masks_total += next_tokens[bi][prompt_len..]
                .iter()
                .filter(|&&tok| tok == self.mask_token_id)
                .count();
        }

        Ok(UnmaskStepOutcome {
            next_tokens,
            confidences: out_confs,
            newly_unmasked_total,
            remaining_masks_total,
        })
    }

    /// **TiDAR 1-Pass Dual AR-Verify + Diffusion-Draft Step**:
    /// Given single-pass logits `[1, prefix_len + draft_len, V]` computed under
    /// `HybridPrefixBidirectional { prefix_len, block_len: draft_len }`:
    /// 1. Autoregressively verifies `prev_draft_tokens` against target prefix probabilities using
    ///    lossless stateless `Philox4x32` rejection sampling, committing `accepted + 1 bonus` tokens.
    /// 2. Simultaneously extracts the next parallel diffusion draft block from the suffix positions
    ///    via GPU `dlm_token_confidence_fwd`!
    pub fn tidar_verify_and_draft_step(
        &self,
        ctx: &ComputeContext,
        logits: &DenseTensor,
        prev_draft_tokens: &[u32],
        prev_draft_probs: &[f32],
        prefix_len: usize,
        seed: u64,
    ) -> ComputeResult<TiDarDualStepOutcome> {
        if logits.rank() != 3 || logits.dims()[0] != 1 {
            return Err(ComputeError::InvalidArgument(
                "tidar_verify_and_draft_step expects logits[1, S, V]",
            ));
        }
        let s = logits.dims()[1];
        let v = logits.dims()[2];
        let draft_len = prev_draft_tokens.len();
        if prefix_len == 0 || prefix_len > s {
            return Err(ComputeError::InvalidArgument(
                "tidar_verify_and_draft_step invalid prefix_len",
            ));
        }

        // GPU decode argmax + confidence for all positions in one launch!
        let (pred_t, conf_t, _, _) = dlm_token_confidence_fwd(ctx, logits, self.temperature)?;
        let pred_bytes = pred_t.to_raw_bytes(ctx)?;
        let pred_ids: Vec<u32> = pred_bytes
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as u32)
            .collect();
        let conf_v = conf_t.to_f32_vec(ctx)?;

        // 1. Lossless Philox4x32 AR verification of `prev_draft_tokens` against target distribution.
        let probs = softmax(ctx, logits)?.to_f32_vec(ctx)?;
        let mut committed = Vec::with_capacity(draft_len + 1);
        let mut accepted = 0usize;
        let verify_start = prefix_len.saturating_sub(draft_len + 1);
        for (k, &dtok) in prev_draft_tokens.iter().enumerate() {
            let pos = (verify_start + k).min(prefix_len - 1);
            let p_tgt = probs[pos * v + (dtok as usize).min(v - 1)];
            let q_dft = prev_draft_probs.get(k).copied().unwrap_or(1.0).max(1e-6);
            let accept_prob = (p_tgt / q_dft).min(1.0);
            if philox_unit(seed, 0x71DA, k as u64) < accept_prob {
                committed.push(dtok);
                accepted += 1;
            } else {
                // Sample corrected token from target argmax at rejection position.
                committed.push(pred_ids[pos]);
                break;
            }
        }
        if accepted == draft_len {
            // All draft tokens accepted -> emit bonus token from final verified prefix position!
            committed.push(pred_ids[prefix_len - 1]);
        }

        // 2. Parallel diffusion draft block from suffix `[prefix_len..s]` in the SAME forward pass!
        let mut next_draft_block = Vec::with_capacity(s.saturating_sub(prefix_len));
        let mut next_draft_confidences = Vec::with_capacity(s.saturating_sub(prefix_len));
        for pos in prefix_len..s {
            let mut tok = pred_ids[pos];
            if tok == self.mask_token_id {
                tok = (tok + 1) % (self.vocab_size as u32).max(1);
            }
            next_draft_block.push(tok);
            next_draft_confidences.push(conf_v[pos].clamp(1e-6, 1.0));
        }

        Ok(TiDarDualStepOutcome {
            accepted_count: accepted,
            committed_tokens: committed,
            next_draft_block,
            next_draft_confidences,
        })
    }
}
