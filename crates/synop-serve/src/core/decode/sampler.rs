use synop_compute::{ComputeContext, DenseTensor};
use synop_dtype::{Philox4x32, PhiloxKey};
use crate::core::sched::{SeqId, ServeError, ServeResult};
use super::{
    GrammarBitmaskFsm, SampledTokenOutcome, SamplingParams, StopReason, LogitProcessorChain,
    StopCriteriaEvaluator,
};

// ============================================================================
// Stateless L0 `Philox4x32` Token Sampler (ADR-002 Batch-Invariant)
// ============================================================================

/// Batch-invariant stateless Philox sampler using L0 `synop_dtype::PhiloxKey` & `Philox4x32`.
pub struct StatelessTokenSampler {
    root_key: PhiloxKey,
    logit_chain: LogitProcessorChain,
}

impl StatelessTokenSampler {
    pub const DOMAIN_SAMPLING: u64 = 5;

    pub fn new(root_seed: PhiloxKey, logit_chain: LogitProcessorChain) -> Self {
        Self {
            root_key: root_seed.fold_in(Self::DOMAIN_SAMPLING),
            logit_chain,
        }
    }

    pub fn derive_step_key(&self, seq_id: SeqId, step_index: u64, request_seed: u64) -> PhiloxKey {
        self.root_key
            .fold_in(request_seed)
            .fold_in(seq_id.raw())
            .fold_in(step_index)
    }

    pub fn logit_chain(&self) -> &LogitProcessorChain {
        &self.logit_chain
    }

    /// Samples directly from a CPU or GPU `DenseTensor` `[vocab]` or `[1, vocab]`.
    #[allow(clippy::too_many_arguments)]
    pub fn sample_device_logits(
        &self,
        ctx: &ComputeContext,
        seq_id: SeqId,
        step_index: u64,
        generated_len: u32,
        prev_cum_logprob: f32,
        history_tokens: &[u32],
        params: &SamplingParams,
        grammar: Option<(&GrammarBitmaskFsm, u32)>,
        stop_eval: &StopCriteriaEvaluator,
        logits_tensor: &DenseTensor,
    ) -> ServeResult<SampledTokenOutcome> {
        let mut host = logits_tensor.to_f32_vec(ctx)?;
        self.sample_host_step(
            seq_id,
            step_index,
            generated_len,
            prev_cum_logprob,
            history_tokens,
            params,
            grammar,
            stop_eval,
            &mut host,
        )
    }

    /// Batch-invariant single-step host sampling (greedy or top-k / top-p / min-p via `Philox4x32`).
    #[allow(clippy::too_many_arguments)]
    pub fn sample_host_step(
        &self,
        seq_id: SeqId,
        step_index: u64,
        generated_len: u32,
        prev_cum_logprob: f32,
        history_tokens: &[u32],
        params: &SamplingParams,
        grammar: Option<(&GrammarBitmaskFsm, u32)>,
        stop_eval: &StopCriteriaEvaluator,
        logits: &mut [f32],
    ) -> ServeResult<SampledTokenOutcome> {
        if logits.is_empty() {
            return Err(ServeError::EmptyVocabAfterMask { seq_id });
        }
        self.logit_chain
            .process_host_logits(seq_id, history_tokens, params, grammar, logits)?;

        let mut max_l = f32::NEG_INFINITY;
        let mut argmax = 0usize;
        for (i, &v) in logits.iter().enumerate() {
            if v > max_l {
                max_l = v;
                argmax = i;
            }
        }
        if !max_l.is_finite() {
            return Err(ServeError::EmptyVocabAfterMask { seq_id });
        }

        // Compute stable log-softmax denominator in f64.
        let mut sum_exp = 0.0f64;
        for &v in logits.iter() {
            if v.is_finite() {
                sum_exp += ((v - max_l) as f64).exp();
            }
        }
        let log_z = (max_l as f64) + sum_exp.ln();

        let (chosen_idx, chosen_logprob, mut flags) = if params.is_greedy() {
            let lp = (logits[argmax] as f64 - log_z) as f32;
            (argmax as u32, lp, SampledTokenOutcome::FLAG_IS_GREEDY)
        } else {
            let mut cands: Vec<(u32, f32)> = logits
                .iter()
                .enumerate()
                .filter_map(|(i, &v)| {
                    if v.is_finite() {
                        Some((i as u32, ((v as f64 - log_z).exp()) as f32))
                    } else {
                        None
                    }
                })
                .collect();
            cands.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

            // min_p filter
            if params.min_p > 0.0 && !cands.is_empty() {
                let thresh = cands[0].1 * params.min_p;
                cands.retain(|&(_, p)| p >= thresh);
                if cands.is_empty() {
                    cands.push((argmax as u32, 1.0));
                }
            }
            // top_k filter
            if params.top_k > 0 && (params.top_k as usize) < cands.len() {
                cands.truncate(params.top_k as usize);
            }
            // top_p nucleus filter
            if params.top_p < 1.0 && cands.len() > 1 {
                let mut cum = 0.0f32;
                let mut keep = 0usize;
                for &(_, p) in &cands {
                    cum += p;
                    keep += 1;
                    if cum >= params.top_p {
                        break;
                    }
                }
                cands.truncate(keep.max(1));
            }
            let total_p: f64 = cands.iter().map(|&(_, p)| p as f64).sum();
            let key = self.derive_step_key(seq_id, step_index, params.seed);
            // Full 53-bit IEEE-754 uniform draw eliminates 24-bit tail quantization on 128K+ vocabs.
            let u = Philox4x32::sample_unit_f64(key, 0) * total_p;
            let mut acc = 0.0f64;
            let mut picked = cands.last().map(|&(tok, _)| tok).unwrap_or(argmax as u32);
            for &(tok, p) in &cands {
                acc += p as f64;
                if u < acc {
                    picked = tok;
                    break;
                }
            }
            let lp = (logits[picked as usize] as f64 - log_z) as f32;
            (picked, lp, 0u8)
        };

        let (next_grammar_state, grammar_accepted) = if let Some((fsm, state)) = grammar {
            flags |= SampledTokenOutcome::FLAG_GRAMMAR_CONSTRAINED;
            let ns = fsm.advance_state(state, chosen_idx)?;
            (ns, fsm.is_accept_state(ns))
        } else {
            (SampledTokenOutcome::NO_GRAMMAR_STATE, false)
        };

        let new_gen_len = generated_len + 1;
        let stop = stop_eval.evaluate(history_tokens, chosen_idx, new_gen_len, grammar_accepted);
        Ok(SampledTokenOutcome {
            seq_id_raw: seq_id.raw(),
            step_index,
            token_id: chosen_idx,
            logprob: chosen_logprob,
            cumulative_logprob: prev_cum_logprob + chosen_logprob,
            next_grammar_state,
            generated_len: new_gen_len,
            stop_reason_tag: stop as u8,
            flags,
            _pad: [0; 2],
        })
    }

    /// Lossless speculative decoding verification (Leviathan et al. / Chen et al.) using
    /// stateless L0 `Philox4x32`: accepts draft token `i` iff `u_i < min(1, p_i / q_i)`,
    /// and draws 1 residual/bonus token at the first rejection (or after all K accept).
    #[allow(clippy::too_many_arguments)]
    pub fn verify_speculative_draft_batch(
        &self,
        seq_id: SeqId,
        base_step_index: u64,
        base_generated_len: u32,
        mut cum_logprob: f32,
        draft_tokens: &[u32],
        draft_probs: &[f32],
        target_probs_per_pos: &[Vec<f32>],
        bonus_target_logits: &mut [f32],
        params: &SamplingParams,
        stop_eval: &StopCriteriaEvaluator,
    ) -> ServeResult<(Vec<SampledTokenOutcome>, u32)> {
        if draft_tokens.len() != draft_probs.len() || draft_tokens.len() != target_probs_per_pos.len()
        {
            return Err(ServeError::SpeculativeFailed(
                "draft_tokens / draft_probs / target_probs_per_pos length mismatch".to_owned(),
            ));
        }
        let mut outcomes = Vec::with_capacity(draft_tokens.len() + 1);
        let mut accepted_count = 0u32;
        let mut gen_history: Vec<u32> = Vec::new();
        let mut rejected_at: Option<usize> = None;

        for (i, &tok) in draft_tokens.iter().enumerate() {
            let p_vec = &target_probs_per_pos[i];
            let p_tok = p_vec.get(tok as usize).copied().unwrap_or(0.0).max(0.0);
            let q_tok = draft_probs[i].max(1e-12);
            let accept_prob = ((p_tok as f64) / (q_tok as f64)).min(1.0);
            let key = self.derive_step_key(seq_id, base_step_index + i as u64, params.seed);
            let u = Philox4x32::sample_unit_f64(key, 0);
            if u < accept_prob {
                let lp = p_tok.max(1e-30).ln();
                cum_logprob += lp;
                let g_len = base_generated_len + (i as u32) + 1;
                let stop = stop_eval.evaluate(&gen_history, tok, g_len, false);
                gen_history.push(tok);
                accepted_count += 1;
                outcomes.push(SampledTokenOutcome {
                    seq_id_raw: seq_id.raw(),
                    step_index: base_step_index + i as u64,
                    token_id: tok,
                    logprob: lp,
                    cumulative_logprob: cum_logprob,
                    next_grammar_state: SampledTokenOutcome::NO_GRAMMAR_STATE,
                    generated_len: g_len,
                    stop_reason_tag: stop as u8,
                    flags: 0,
                    _pad: [0; 2],
                });
                if stop != StopReason::NotStopped {
                    return Ok((outcomes, accepted_count));
                }
            } else {
                rejected_at = Some(i);
                break;
            }
        }

        // Draw 1 residual or bonus token.
        let bonus_step = base_step_index + (accepted_count as u64);
        let bonus_gen_len = base_generated_len + accepted_count + 1;
        let bonus_outcome = if let Some(rej_i) = rejected_at {
            // Exact 53-bit Leviathan residual distribution: norm(max(0, p - q)) with tail-safe fallback.
            let key = self
                .derive_step_key(seq_id, bonus_step, params.seed)
                .fold_in(synop_dtype::RngDomain::SPEC_VERIFY);
            let mut rng = synop_dtype::PhiloxRng::from_key(key);
            let picked = synop_compute::sample_lossless_residual_f64(
                &target_probs_per_pos[rej_i],
                None,
                draft_tokens[rej_i] as usize,
                draft_probs[rej_i],
                &mut rng,
            );
            let lp = target_probs_per_pos[rej_i]
                .get(picked as usize)
                .copied()
                .unwrap_or(1e-30)
                .max(1e-30)
                .ln();
            cum_logprob += lp;
            let stop = stop_eval.evaluate(&gen_history, picked, bonus_gen_len, false);
            SampledTokenOutcome {
                seq_id_raw: seq_id.raw(),
                step_index: bonus_step,
                token_id: picked,
                logprob: lp,
                cumulative_logprob: cum_logprob,
                next_grammar_state: SampledTokenOutcome::NO_GRAMMAR_STATE,
                generated_len: bonus_gen_len,
                stop_reason_tag: stop as u8,
                flags: SampledTokenOutcome::FLAG_IS_BONUS_TOKEN,
                _pad: [0; 2],
            }
        } else {
            let mut b = self.sample_host_step(
                seq_id,
                bonus_step,
                base_generated_len + accepted_count,
                cum_logprob,
                &gen_history,
                params,
                None,
                stop_eval,
                bonus_target_logits,
            )?;
            b.flags |= SampledTokenOutcome::FLAG_IS_BONUS_TOKEN;
            b
        };
        outcomes.push(bonus_outcome);
        Ok((outcomes, accepted_count))
    }
}

// ============================================================================
// Dyn-Compatible Pure-Rust Incremental UTF-8 `StreamingDetokenizer` (0 Python)
// ============================================================================

pub trait StreamingDetokenizer: Send + Sync {
    fn detokenizer_name(&self) -> &'static str;
    fn vocab_size(&self) -> u32;
    fn decode_delta(
        &self,
        prev_tokens: &[u32],
        new_token: u32,
        pending_utf8_buf: &mut Vec<u8>,
        out_utf8: &mut String,
    ) -> ServeResult<usize>;
    fn flush_pending(
        &self,
        pending_utf8_buf: &mut Vec<u8>,
        out_utf8: &mut String,
    ) -> ServeResult<usize>;
    fn is_special_token(&self, token_id: u32) -> bool;
}

const _: Option<&dyn StreamingDetokenizer> = None;

/// Pure-Rust incremental UTF-8 byte-level streaming detokenizer (buffers split multi-byte UTF-8 / emoji).
#[derive(Debug, Clone)]
pub struct ByteVocabDetokenizer {
    vocab_bytes: Vec<Vec<u8>>,
    special_ids: Vec<u32>,
}

impl ByteVocabDetokenizer {
    pub fn new(vocab_bytes: Vec<Vec<u8>>, special_ids: Vec<u32>) -> Self {
        Self {
            vocab_bytes,
            special_ids,
        }
    }
}

impl StreamingDetokenizer for ByteVocabDetokenizer {
    fn detokenizer_name(&self) -> &'static str {
        "synop.byte_vocab_utf8"
    }

    fn vocab_size(&self) -> u32 {
        self.vocab_bytes.len() as u32
    }

    fn decode_delta(
        &self,
        _prev_tokens: &[u32],
        new_token: u32,
        pending_utf8_buf: &mut Vec<u8>,
        out_utf8: &mut String,
    ) -> ServeResult<usize> {
        if self.is_special_token(new_token) {
            return Ok(0);
        }
        let bytes = self
            .vocab_bytes
            .get(new_token as usize)
            .ok_or_else(|| ServeError::DetokenizerFailed(format!("unknown token id {new_token}")))?;
        pending_utf8_buf.extend_from_slice(bytes);
        let before = out_utf8.len();
        loop {
            match core::str::from_utf8(pending_utf8_buf) {
                Ok(valid) => {
                    out_utf8.push_str(valid);
                    pending_utf8_buf.clear();
                    break;
                }
                Err(e) => {
                    let valid_up_to = e.valid_up_to();
                    if valid_up_to > 0 {
                        let valid_str = core::str::from_utf8(&pending_utf8_buf[..valid_up_to])
                            .map_err(|err| ServeError::DetokenizerFailed(err.to_string()))?;
                        out_utf8.push_str(valid_str);
                        pending_utf8_buf.drain(..valid_up_to);
                    }
                    match e.error_len() {
                        None => break, // Incomplete trailing multi-byte UTF-8 sequence — keep buffered!
                        Some(bad_len) => {
                            out_utf8.push('\u{FFFD}');
                            pending_utf8_buf.drain(..bad_len);
                        }
                    }
                }
            }
        }
        Ok(out_utf8.len() - before)
    }

    fn flush_pending(
        &self,
        pending_utf8_buf: &mut Vec<u8>,
        out_utf8: &mut String,
    ) -> ServeResult<usize> {
        if pending_utf8_buf.is_empty() {
            return Ok(0);
        }
        let before = out_utf8.len();
        let lossy = String::from_utf8_lossy(pending_utf8_buf);
        out_utf8.push_str(&lossy);
        pending_utf8_buf.clear();
        Ok(out_utf8.len() - before)
    }

    fn is_special_token(&self, token_id: u32) -> bool {
        self.special_ids.contains(&token_id)
    }
}
