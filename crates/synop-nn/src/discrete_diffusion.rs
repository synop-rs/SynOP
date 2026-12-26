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

use synop_compute::{
    dlm_token_confidence_fwd, sample_gumbel_max_logits, sample_lossless_residual_f64, softmax,
    ComputeContext, ComputeError, ComputeResult, DenseTensor,
};
use synop_dtype::{Philox4x32, PhiloxKey, PhiloxRng, RngDomain};
use synop_math::probability::shannon_entropy;

/// Computes exact Shannon entropy (nats) of a token probability distribution via `synop_math::probability`.
pub fn token_distribution_entropy(probs: &[f32]) -> ComputeResult<f32> {
    let p64: Vec<f64> = probs.iter().map(|&v| v as f64).collect();
    Ok(shannon_entropy(&p64)? as f32)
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

    /// Official `ML-GSAI/LLaDA` `get_num_transfer_tokens(n_masked, steps)` uniform integer
    /// quotient+remainder transfer budget (`base = n_masked / steps`, `rem = n_masked % steps`,
    /// first `rem` steps unmask `base + 1`, remaining steps unmask `base`).
    pub fn get_num_transfer_tokens(n_masked: usize, steps: usize) -> Vec<usize> {
        let s = steps.max(1);
        let base = n_masked / s;
        let rem = n_masked % s;
        (0..s).map(|i| base + usize::from(i < rem)).collect()
    }

    /// Forward absorbing-state corruption using domain-separated L0 `Philox4x32` (53-bit uniform
    /// + Lemire unbiased guaranteed-mask fallback): masks each non-prompt position (`pos >= prompt_len`)
    ///   independently with probability `mask_prob(t)`.
    ///
    /// Returns `(corrupted_ids, is_masked_flags)`.
    pub fn forward_corrupt_tokens(
        &self,
        clean_ids: &[u32],
        prompt_len: usize,
        t: f32,
        seed: u64,
    ) -> (Vec<u32>, Vec<bool>) {
        self.forward_corrupt_tokens_with_key(
            clean_ids,
            prompt_len,
            t,
            PhiloxKey::from_seed_domain(seed, RngDomain::DLM_CORRUPT),
        )
    }

    /// Batch-independent forward absorbing-state corruption: folds `(step_idx, batch_idx)` into
    /// each sequence's [`PhiloxKey`] so distinct samples in a batch never share a mask pattern!
    pub fn forward_corrupt_batch(
        &self,
        clean_batch: &[Vec<u32>],
        prompt_lens: &[usize],
        t_per_sample: &[f32],
        seed: u64,
        step_idx: u64,
    ) -> Vec<(Vec<u32>, Vec<bool>)> {
        let base = PhiloxKey::from_seed_domain_stream(seed, RngDomain::DLM_CORRUPT, step_idx);
        clean_batch
            .iter()
            .enumerate()
            .map(|(bi, ids)| {
                let plen = prompt_lens.get(bi).copied().unwrap_or(0);
                let t = t_per_sample.get(bi).copied().unwrap_or(0.5);
                self.forward_corrupt_tokens_with_key(ids, plen, t, base.fold_in(bi as u64))
            })
            .collect()
    }

    fn forward_corrupt_tokens_with_key(
        &self,
        clean_ids: &[u32],
        prompt_len: usize,
        t: f32,
        key: PhiloxKey,
    ) -> (Vec<u32>, Vec<bool>) {
        let p_mask = self.schedule.mask_prob(t) as f64;
        let mut noisy = clean_ids.to_vec();
        let mut mask_flags = vec![false; clean_ids.len()];
        for pos in prompt_len..clean_ids.len() {
            let u = Philox4x32::sample_unit_f64(key, pos as u64);
            if u < p_mask {
                noisy[pos] = self.mask_token_id;
                mask_flags[pos] = true;
            }
        }
        // Guarantee at least 1 masked token when `t > 0` and suffix is non-empty (unbiased Lemire draw).
        if t > 0.0 && prompt_len < clean_ids.len() && !mask_flags[prompt_len..].iter().any(|&m| m) {
            let span = (clean_ids.len() - prompt_len) as u64;
            let offset = Philox4x32::sample_bounded_u64(
                key.fold_in(0xF02C_E001),
                clean_ids.len() as u64,
                span,
            ) as usize;
            let pick = prompt_len + offset;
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
        let (b, s, v) = (logits.dims()[0], logits.dims()[1], logits.dims()[2]);
        let (_, conf_t, margin_t, ent_t) =
            dlm_token_confidence_fwd(ctx, logits, self.temperature)?;
        let mut conf_v = conf_t.to_f32_vec(ctx)?;
        let margin_v = margin_t.to_f32_vec(ctx)?;
        let ent_v = ent_t.to_f32_vec(ctx)?;

        // Exact LLaDA / MDLM / DiffusionGemma stochastic Gumbel-Max sampling (or greedy when T <= 1e-6)
        // with pre-softmax `[MASK]` token suppression so `mask_token_id` is never emitted and
        // confidence reflects the *actually sampled* token!
        let logits_host = logits.to_f32_vec(ctx)?;
        let sample_step_key = PhiloxKey::from_seed_domain_stream(
            seed,
            RngDomain::DLM_SAMPLE,
            step_idx as u64,
        );
        let mut sampled_ids = vec![0u32; b * s];
        for bi in 0..b {
            let b_key = sample_step_key.fold_in(bi as u64);
            for pos in 0..s {
                let idx = bi * s + pos;
                let row_logits = &logits_host[idx * v..(idx + 1) * v];
                let forbid = if v > 1 { Some(self.mask_token_id) } else { None };
                let (tok, tok_prob) = sample_gumbel_max_logits(
                    row_logits,
                    self.temperature,
                    forbid,
                    b_key.fold_in(pos as u64),
                )?;
                sampled_ids[idx] = tok;
                conf_v[idx] = tok_prob;
            }
        }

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
                        if cur_tokens[bi][st..en].contains(&self.mask_token_id)
                        {
                            break;
                        }
                        st = en;
                    }
                    let mut rem_blocks = 0usize;
                    let mut scan = st;
                    while scan < s {
                        let en = (scan + bs).min(s);
                        if cur_tokens[bi][scan..en].contains(&self.mask_token_id)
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
                // Exact LLaDA `get_num_transfer_tokens` schedule: uniform quotient+remainder budget.
                Self::get_num_transfer_tokens(n_masked, steps_for_win)[0].max(1)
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
                    let remask_key = PhiloxKey::from_seed_domain_stream(
                        seed,
                        RngDomain::DLM_REMASK,
                        step_idx as u64,
                    )
                    .fold_in(bi as u64);
                    let mut ranked: Vec<(usize, f64)> = masked_positions
                        .iter()
                        .map(|&p| (p, Philox4x32::sample_unit_f64(remask_key, p as u64)))
                        .collect();
                    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
                    ranked.into_iter().take(target_unmask).map(|(p, _)| p).collect()
                }
            };

            for p in chosen {
                next_tokens[bi][p] = sampled_ids[bi * s + p];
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

        // Temperature-consistent host logits & probabilities for exact lossless verification + drafting.
        let logits_host = logits.to_f32_vec(ctx)?;
        let inv_t = if self.temperature > 1e-6 {
            1.0f64 / (self.temperature as f64)
        } else {
            1.0f64
        };
        let forbid_mask = if v > 1 { Some(self.mask_token_id as usize) } else { None };
        let row_probs = |pos: usize| -> Vec<f32> {
            let row = &logits_host[pos * v..(pos + 1) * v];
            let max_s = row
                .iter()
                .enumerate()
                .filter(|&(idx, _)| forbid_mask != Some(idx))
                .map(|(_, &x)| (x as f64) * inv_t)
                .fold(f64::NEG_INFINITY, f64::max);
            let mut exps = Vec::with_capacity(v);
            let mut sum = 0.0f64;
            for (idx, &x) in row.iter().enumerate() {
                let e = if forbid_mask == Some(idx) {
                    0.0
                } else {
                    ((x as f64) * inv_t - max_s).exp()
                };
                sum += e;
                exps.push(e);
            }
            let inv_sum = if sum > 0.0 { 1.0 / sum } else { 0.0 };
            exps.into_iter().map(|e| (e * inv_sum) as f32).collect()
        };

        // 1. Lossless 53-bit Philox4x32 AR verification of `prev_draft_tokens` against target distribution
        //    with exact Leviathan residual sampling on rejection and temperature-consistent bonus token!
        let verify_key = PhiloxKey::from_seed_domain_stream(seed, RngDomain::SPEC_VERIFY, 0x71DA);
        let mut committed = Vec::with_capacity(draft_len + 1);
        let mut accepted = 0usize;
        let verify_start = prefix_len.saturating_sub(draft_len + 1);
        for (k, &dtok) in prev_draft_tokens.iter().enumerate() {
            let pos = (verify_start + k).min(prefix_len - 1);
            let p_row = row_probs(pos);
            let p_tgt = p_row[(dtok as usize).min(v - 1)] as f64;
            let q_dft = (prev_draft_probs.get(k).copied().unwrap_or(1.0) as f64).max(1e-12);
            let accept_prob = (p_tgt / q_dft).min(1.0);
            let u = Philox4x32::sample_unit_f64(verify_key, k as u64);
            if u < accept_prob {
                committed.push(dtok);
                accepted += 1;
            } else {
                // Exact lossless residual draw: norm(max(0, p_target - q_draft)).
                let mut res_rng = PhiloxRng::from_key(verify_key.fold_in(0x5245_5300 + k as u64));
                let corrected = sample_lossless_residual_f64(
                    &p_row,
                    None,
                    (dtok as usize).min(v - 1),
                    q_dft as f32,
                    &mut res_rng,
                );
                committed.push(corrected);
                break;
            }
        }
        if accepted == draft_len {
            // All draft tokens accepted -> emit temperature-consistent bonus token from final verified position!
            let bonus_pos = prefix_len - 1;
            let forbid = if v > 1 { Some(self.mask_token_id) } else { None };
            let (bonus_tok, _) = sample_gumbel_max_logits(
                &logits_host[bonus_pos * v..(bonus_pos + 1) * v],
                self.temperature,
                forbid,
                verify_key.fold_in(0xB040_5000),
            )?;
            committed.push(bonus_tok);
        }

        // 2. Parallel diffusion draft block from suffix `[prefix_len..s]` in the SAME forward pass!
        let draft_key = PhiloxKey::from_seed_domain_stream(seed, RngDomain::DLM_SAMPLE, 0x71DA);
        let mut next_draft_block = Vec::with_capacity(s.saturating_sub(prefix_len));
        let mut next_draft_confidences = Vec::with_capacity(s.saturating_sub(prefix_len));
        for pos in prefix_len..s {
            let forbid = if v > 1 { Some(self.mask_token_id) } else { None };
            let (tok, prob) = sample_gumbel_max_logits(
                &logits_host[pos * v..(pos + 1) * v],
                self.temperature,
                forbid,
                draft_key.fold_in(pos as u64),
            )?;
            next_draft_block.push(tok);
            next_draft_confidences.push(prob.clamp(1e-6, 1.0));
        }

        Ok(TiDarDualStepOutcome {
            accepted_count: accepted,
            committed_tokens: committed,
            next_draft_block,
            next_draft_confidences,
        })
    }
}
