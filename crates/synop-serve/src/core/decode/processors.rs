use crate::core::sched::{SeqId, ServeResult};
use super::{GrammarBitmaskFsm, SamplingParams, StopReason};

// ============================================================================
// Dyn-Compatible `LogitProcessor`, `LogitProcessorChain` & `StopCriteriaEvaluator`
// ============================================================================

pub trait LogitProcessor: Send + Sync {
    fn processor_name(&self) -> &'static str;
    fn apply_host_logits(
        &self,
        seq_id: SeqId,
        history_tokens: &[u32],
        params: &SamplingParams,
        logits: &mut [f32],
    ) -> ServeResult<()>;
    fn is_noop_for(&self, params: &SamplingParams) -> bool;
}

const _: Option<&dyn LogitProcessor> = None;

#[derive(Default)]
pub struct LogitProcessorChain {
    custom_stages: Vec<Box<dyn LogitProcessor>>,
    post_temp_warpers: Vec<Box<dyn LogitProcessor>>,
}

impl LogitProcessorChain {
    pub fn new() -> Self {
        Self {
            custom_stages: Vec::new(),
            post_temp_warpers: Vec::new(),
        }
    }

    /// Appends a pre-temperature `LogitProcessor` (e.g., `NoRepeatNGramLogitsProcessor`, bias).
    pub fn push_stage(&mut self, stage: Box<dyn LogitProcessor>) {
        self.custom_stages.push(stage);
    }

    /// Appends a post-temperature HuggingFace `transformers`-style `LogitsWarper`
    /// (e.g., [`TypicalLogitsWarper`], [`EtaLogitsWarper`], [`EpsilonLogitsWarper`]).
    pub fn push_warper(&mut self, warper: Box<dyn LogitProcessor>) {
        self.post_temp_warpers.push(warper);
    }

    pub fn custom_stage_count(&self) -> usize {
        self.custom_stages.len() + self.post_temp_warpers.len()
    }

    /// Deterministic FP32 pipeline matching HuggingFace `transformers` generation order:
    /// 1. Repetition / Presence / Frequency penalties
    /// 2. 1-bit `GrammarBitmaskFsm` mask (BEFORE softmax / top-p!)
    /// 3. Custom pre-temperature `dyn LogitProcessor` stages (e.g. NoRepeatNGram)
    /// 4. Temperature scaling
    /// 5. Post-temperature `dyn LogitsWarper` stages (Typical / Eta / Epsilon)
    pub fn process_host_logits(
        &self,
        seq_id: SeqId,
        history_tokens: &[u32],
        params: &SamplingParams,
        grammar: Option<(&GrammarBitmaskFsm, u32)>,
        logits: &mut [f32],
    ) -> ServeResult<()> {
        params.validate()?;
        let vocab = logits.len();
        // 1. Penalties
        if !history_tokens.is_empty()
            && (params.repetition_penalty != 1.0
                || params.presence_penalty != 0.0
                || params.frequency_penalty != 0.0)
        {
            let mut counts: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
            for &t in history_tokens {
                if (t as usize) < vocab {
                    *counts.entry(t).or_insert(0) += 1;
                }
            }
            for (tok, cnt) in counts {
                let l = &mut logits[tok as usize];
                if l.is_finite() {
                    if params.repetition_penalty != 1.0 {
                        if *l > 0.0 {
                            *l /= params.repetition_penalty;
                        } else {
                            *l *= params.repetition_penalty;
                        }
                    }
                    *l -= params.presence_penalty + params.frequency_penalty * (cnt as f32);
                }
            }
        }
        // 2. Grammar bitmask BEFORE softmax/top-p
        if let Some((fsm, state)) = grammar {
            fsm.apply_mask_to_logits(seq_id, state, logits)?;
        }
        // 3. Custom pre-temperature dyn stages
        for st in &self.custom_stages {
            if !st.is_noop_for(params) {
                st.apply_host_logits(seq_id, history_tokens, params, logits)?;
            }
        }
        // 4. Temperature scaling (only when non-greedy)
        if !params.is_greedy() && params.temperature != 1.0 {
            let inv_t = 1.0f32 / params.temperature;
            for l in logits.iter_mut() {
                if l.is_finite() {
                    *l *= inv_t;
                }
            }
        }
        // 5. Post-temperature HuggingFace-style logits warpers (skipped in greedy mode)
        if !params.is_greedy() {
            for w in &self.post_temp_warpers {
                if !w.is_noop_for(params) {
                    w.apply_host_logits(seq_id, history_tokens, params, logits)?;
                }
            }
        }
        Ok(())
    }
}

/// HuggingFace `transformers::NoRepeatNGramLogitsProcessor`: bans any token that would complete
/// an n-gram already present in `history_tokens` (runs pre-temperature).
pub struct NoRepeatNGramLogitsProcessor {
    pub ngram_size: usize,
}

impl LogitProcessor for NoRepeatNGramLogitsProcessor {
    fn processor_name(&self) -> &'static str {
        "no_repeat_ngram"
    }

    fn is_noop_for(&self, _params: &SamplingParams) -> bool {
        self.ngram_size == 0
    }

    fn apply_host_logits(
        &self,
        _seq_id: SeqId,
        history_tokens: &[u32],
        _params: &SamplingParams,
        logits: &mut [f32],
    ) -> ServeResult<()> {
        let n = self.ngram_size;
        if n == 0 || history_tokens.len() + 1 < n {
            return Ok(());
        }
        if n == 1 {
            for &tok in history_tokens {
                if (tok as usize) < logits.len() {
                    logits[tok as usize] = f32::NEG_INFINITY;
                }
            }
            return Ok(());
        }
        let prefix = &history_tokens[history_tokens.len() - (n - 1)..];
        for win in history_tokens.windows(n) {
            if &win[..n - 1] == prefix {
                let banned = win[n - 1] as usize;
                if banned < logits.len() {
                    logits[banned] = f32::NEG_INFINITY;
                }
            }
        }
        Ok(())
    }
}

/// HuggingFace `transformers::TypicalLogitsWarper` (Meister et al. 2023):
/// keeps tokens whose information content `-log p(v)` is closest to Shannon entropy `H(p)`
/// until cumulative probability reaches `mass`, preserving at least `min_tokens_to_keep`.
pub struct TypicalLogitsWarper {
    pub mass: f32,
    pub min_tokens_to_keep: usize,
}

impl LogitProcessor for TypicalLogitsWarper {
    fn processor_name(&self) -> &'static str {
        "typical_logits_warper"
    }

    fn is_noop_for(&self, params: &SamplingParams) -> bool {
        params.is_greedy() || self.mass >= 1.0 || self.mass <= 0.0
    }

    fn apply_host_logits(
        &self,
        _seq_id: SeqId,
        _history_tokens: &[u32],
        _params: &SamplingParams,
        logits: &mut [f32],
    ) -> ServeResult<()> {
        let max_l = logits
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .fold(f32::NEG_INFINITY, f32::max);
        if !max_l.is_finite() {
            return Ok(());
        }
        let mut sum_exp = 0.0f64;
        for &v in logits.iter() {
            if v.is_finite() {
                sum_exp += ((v - max_l) as f64).exp();
            }
        }
        let log_z = (max_l as f64) + sum_exp.ln();
        let mut ent = 0.0f64;
        let mut items: Vec<(usize, f64, f64)> = Vec::new(); // (idx, prob, neg_log_p)
        for (i, &v) in logits.iter().enumerate() {
            if v.is_finite() {
                let lp = (v as f64) - log_z;
                let p = lp.exp();
                ent -= p * lp;
                items.push((i, p, -lp));
            }
        }
        if items.len() <= self.min_tokens_to_keep.max(1) {
            return Ok(());
        }
        // Sort ascending by `|(-log p) - H(p)|` (exact HF `TypicalLogitsWarper`!).
        let mut shifted: Vec<(usize, f64, f64)> = items
            .into_iter()
            .map(|(i, p, nlp)| (i, p, (nlp - ent).abs()))
            .collect();
        shifted.sort_by(|a, b| a.2.total_cmp(&b.2).then_with(|| a.0.cmp(&b.0)));

        let min_keep = self.min_tokens_to_keep.max(1);
        let mut cum = 0.0f64;
        let mut cutoff = shifted.len();
        for (rank, &(_, p, _)) in shifted.iter().enumerate() {
            cum += p;
            if cum >= self.mass as f64 {
                cutoff = (rank + 1).max(min_keep);
                break;
            }
        }
        for &(idx, _, _) in &shifted[cutoff.min(shifted.len())..] {
            logits[idx] = f32::NEG_INFINITY;
        }
        Ok(())
    }
}

/// HuggingFace `transformers::EtaLogitsWarper` (Hewitt et al. 2022):
/// removes tokens with `p(v) < min(epsilon, sqrt(epsilon) * exp(-H(p)))`, always preserving
/// the top `min_tokens_to_keep` highest-logit tokens.
pub struct EtaLogitsWarper {
    pub epsilon: f32,
    pub min_tokens_to_keep: usize,
}

impl LogitProcessor for EtaLogitsWarper {
    fn processor_name(&self) -> &'static str {
        "eta_logits_warper"
    }

    fn is_noop_for(&self, params: &SamplingParams) -> bool {
        params.is_greedy() || self.epsilon <= 0.0
    }

    fn apply_host_logits(
        &self,
        _seq_id: SeqId,
        _history_tokens: &[u32],
        _params: &SamplingParams,
        logits: &mut [f32],
    ) -> ServeResult<()> {
        let max_l = logits
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .fold(f32::NEG_INFINITY, f32::max);
        if !max_l.is_finite() {
            return Ok(());
        }
        let mut sum_exp = 0.0f64;
        for &v in logits.iter() {
            if v.is_finite() {
                sum_exp += ((v - max_l) as f64).exp();
            }
        }
        let log_z = (max_l as f64) + sum_exp.ln();
        let mut ent = 0.0f64;
        let mut ranked: Vec<(usize, f64)> = Vec::new();
        for (i, &v) in logits.iter().enumerate() {
            if v.is_finite() {
                let lp = (v as f64) - log_z;
                let p = lp.exp();
                ent -= p * lp;
                ranked.push((i, p));
            }
        }
        let eps = self.epsilon as f64;
        let eta = eps.min(eps.sqrt() * (-ent).exp());
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let min_keep = self.min_tokens_to_keep.max(1);
        for (rank, &(idx, p)) in ranked.iter().enumerate() {
            if rank >= min_keep && p < eta {
                logits[idx] = f32::NEG_INFINITY;
            }
        }
        Ok(())
    }
}

/// HuggingFace `transformers::EpsilonLogitsWarper`:
/// removes tokens with `p(v) < epsilon`, preserving at least `min_tokens_to_keep`.
pub struct EpsilonLogitsWarper {
    pub epsilon: f32,
    pub min_tokens_to_keep: usize,
}

impl LogitProcessor for EpsilonLogitsWarper {
    fn processor_name(&self) -> &'static str {
        "epsilon_logits_warper"
    }

    fn is_noop_for(&self, params: &SamplingParams) -> bool {
        params.is_greedy() || self.epsilon <= 0.0
    }

    fn apply_host_logits(
        &self,
        _seq_id: SeqId,
        _history_tokens: &[u32],
        _params: &SamplingParams,
        logits: &mut [f32],
    ) -> ServeResult<()> {
        let max_l = logits
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .fold(f32::NEG_INFINITY, f32::max);
        if !max_l.is_finite() {
            return Ok(());
        }
        let mut sum_exp = 0.0f64;
        for &v in logits.iter() {
            if v.is_finite() {
                sum_exp += ((v - max_l) as f64).exp();
            }
        }
        let log_z = (max_l as f64) + sum_exp.ln();
        let mut ranked: Vec<(usize, f64)> = logits
            .iter()
            .enumerate()
            .filter_map(|(i, &v)| {
                if v.is_finite() {
                    Some((i, ((v as f64) - log_z).exp()))
                } else {
                    None
                }
            })
            .collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let min_keep = self.min_tokens_to_keep.max(1);
        for (rank, &(idx, p)) in ranked.iter().enumerate() {
            if rank >= min_keep && p < self.epsilon as f64 {
                logits[idx] = f32::NEG_INFINITY;
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct StopCriteriaEvaluator {
    pub eos_token_ids: Vec<u32>,
    pub stop_token_sequences: Vec<Vec<u32>>,
    pub max_new_tokens: u32,
    pub min_new_tokens: u32,
    pub stop_on_grammar_accept: bool,
}

impl StopCriteriaEvaluator {
    pub fn new(eos_token_ids: &[u32], max_new_tokens: u32, min_new_tokens: u32) -> Self {
        Self {
            eos_token_ids: eos_token_ids.to_vec(),
            stop_token_sequences: Vec::new(),
            max_new_tokens,
            min_new_tokens,
            stop_on_grammar_accept: false,
        }
    }

    pub fn evaluate(
        &self,
        prev_generated: &[u32],
        new_token: u32,
        new_generated_len: u32,
        grammar_accept_state: bool,
    ) -> StopReason {
        if new_generated_len >= self.min_new_tokens {
            if self.eos_token_ids.contains(&new_token) {
                return StopReason::EosToken;
            }
            for seq in &self.stop_token_sequences {
                if seq.is_empty() || seq.last().copied() != Some(new_token) {
                    continue;
                }
                let prefix_need = seq.len() - 1;
                if prev_generated.len() >= prefix_need
                    && prev_generated[prev_generated.len() - prefix_need..] == seq[..prefix_need]
                {
                    return StopReason::StopSequenceMatched;
                }
            }
            if self.stop_on_grammar_accept && grammar_accept_state {
                return StopReason::GrammarAcceptedAndClosed;
            }
        }
        if new_generated_len >= self.max_new_tokens {
            return StopReason::MaxNewTokensReached;
        }
        StopReason::NotStopped
    }
}
