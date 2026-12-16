//! Class 165 — `crates/synop-serve/src/core/decode.rs`:
//! Batch-invariant stateless L0 `Philox4x32` sampler (ADR-002), 32x HBM-compressed L0
//! `BitPackedWord` `GrammarBitmaskFsm`, dyn-compatible `LogitProcessor` & `StreamingDetokenizer`
//! (`0 E0191`, 0 Python dep, incremental multi-byte UTF-8), 48B `SamplingParams`, 40B `SampledTokenOutcome`.

use core::hash::{Hash, Hasher};

use synop_compute::{ComputeContext, DenseTensor};
use synop_dtype::{BitPackedSliceCodec, BitPackedWord, Philox4x32, PhiloxKey};

use crate::core::sched::{SeqId, ServeError, ServeResult};

// ============================================================================
// Fixed-Layout PODs & 1B `StopReason` (165)
// ============================================================================

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StopReason {
    NotStopped = 0,
    EosToken = 1,
    StopSequenceMatched = 2,
    MaxNewTokensReached = 3,
    GrammarAcceptedAndClosed = 4,
    Cancelled = 5,
    PeerAborted = 6,
}

impl StopReason {
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::NotStopped),
            1 => Some(Self::EosToken),
            2 => Some(Self::StopSequenceMatched),
            3 => Some(Self::MaxNewTokensReached),
            4 => Some(Self::GrammarAcceptedAndClosed),
            5 => Some(Self::Cancelled),
            6 => Some(Self::PeerAborted),
            _ => None,
        }
    }
}

/// Exact **48-byte** Pure C99 POD sampling configuration with canonical float `Eq`/`Hash`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SamplingParams {
    pub seed: u64,
    pub temperature: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub top_k: u32,
    pub max_new_tokens: u32,
    pub min_new_tokens: u32,
    pub flags: u32,
}

impl SamplingParams {
    pub const FLAG_GREEDY: u32 = 1 << 0;
    pub const FLAG_RETURN_LOGPROBS: u32 = 1 << 1;
    pub const FLAG_INCLUDE_STOP_TOKEN: u32 = 1 << 2;
    pub const FLAG_PENALIZE_PROMPT: u32 = 1 << 3;
    pub const FLAG_USE_GRAMMAR_MASK: u32 = 1 << 4;

    pub const fn greedy(max_new_tokens: u32) -> Self {
        Self {
            seed: 0,
            temperature: 0.0,
            top_p: 1.0,
            min_p: 0.0,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            top_k: 0,
            max_new_tokens,
            min_new_tokens: 0,
            flags: Self::FLAG_GREEDY | Self::FLAG_RETURN_LOGPROBS,
        }
    }

    pub const fn stochastic(seed: u64, temperature: f32, top_k: u32, top_p: f32, max_new_tokens: u32) -> Self {
        Self {
            seed,
            temperature,
            top_p,
            min_p: 0.0,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            top_k,
            max_new_tokens,
            min_new_tokens: 0,
            flags: Self::FLAG_RETURN_LOGPROBS,
        }
    }

    pub fn validate(&self) -> ServeResult<()> {
        if !self.temperature.is_finite() || self.temperature < 0.0 {
            return Err(ServeError::InvalidSamplingParams("temperature must be finite >= 0.0"));
        }
        if !self.top_p.is_finite() || self.top_p <= 0.0 || self.top_p > 1.0 {
            return Err(ServeError::InvalidSamplingParams("top_p must be in (0.0, 1.0]"));
        }
        if !self.min_p.is_finite() || self.min_p < 0.0 || self.min_p > 1.0 {
            return Err(ServeError::InvalidSamplingParams("min_p must be in [0.0, 1.0]"));
        }
        if !self.repetition_penalty.is_finite() || self.repetition_penalty <= 0.0 {
            return Err(ServeError::InvalidSamplingParams("repetition_penalty must be > 0.0"));
        }
        if self.max_new_tokens == 0 {
            return Err(ServeError::InvalidSamplingParams("max_new_tokens must be > 0"));
        }
        Ok(())
    }

    pub fn is_greedy(&self) -> bool {
        (self.flags & Self::FLAG_GREEDY) != 0 || self.temperature == 0.0
    }

    #[inline]
    fn canon_f32(v: f32) -> u32 {
        if v.is_nan() {
            0x7FC0_0000
        } else if v == 0.0 {
            0
        } else {
            v.to_bits()
        }
    }
}

impl PartialEq for SamplingParams {
    fn eq(&self, other: &Self) -> bool {
        self.seed == other.seed
            && Self::canon_f32(self.temperature) == Self::canon_f32(other.temperature)
            && Self::canon_f32(self.top_p) == Self::canon_f32(other.top_p)
            && Self::canon_f32(self.min_p) == Self::canon_f32(other.min_p)
            && Self::canon_f32(self.repetition_penalty) == Self::canon_f32(other.repetition_penalty)
            && Self::canon_f32(self.presence_penalty) == Self::canon_f32(other.presence_penalty)
            && Self::canon_f32(self.frequency_penalty) == Self::canon_f32(other.frequency_penalty)
            && self.top_k == other.top_k
            && self.max_new_tokens == other.max_new_tokens
            && self.min_new_tokens == other.min_new_tokens
            && self.flags == other.flags
    }
}

impl Eq for SamplingParams {}

impl Hash for SamplingParams {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.seed.hash(state);
        Self::canon_f32(self.temperature).hash(state);
        Self::canon_f32(self.top_p).hash(state);
        Self::canon_f32(self.min_p).hash(state);
        Self::canon_f32(self.repetition_penalty).hash(state);
        Self::canon_f32(self.presence_penalty).hash(state);
        Self::canon_f32(self.frequency_penalty).hash(state);
        self.top_k.hash(state);
        self.max_new_tokens.hash(state);
        self.min_new_tokens.hash(state);
        self.flags.hash(state);
    }
}

/// Exact **40-byte** Pure C99 POD sampled token outcome packet.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SampledTokenOutcome {
    pub seq_id_raw: u64,
    pub step_index: u64,
    pub token_id: u32,
    pub logprob: f32,
    pub cumulative_logprob: f32,
    pub next_grammar_state: u32,
    pub generated_len: u32,
    pub stop_reason_tag: u8,
    pub flags: u8,
    pub _pad: [u8; 2],
}

impl SampledTokenOutcome {
    pub const NO_GRAMMAR_STATE: u32 = u32::MAX;
    pub const FLAG_IS_BONUS_TOKEN: u8 = 1 << 0;
    pub const FLAG_IS_GREEDY: u8 = 1 << 1;
    pub const FLAG_GRAMMAR_CONSTRAINED: u8 = 1 << 2;
    pub const FLAG_UTF8_BOUNDARY_PENDING: u8 = 1 << 3;

    pub const fn stop_reason(self) -> StopReason {
        match StopReason::from_u8(self.stop_reason_tag) {
            Some(r) => r,
            None => StopReason::NotStopped,
        }
    }
}

const _: () = {
    assert!(core::mem::size_of::<StopReason>() == 1);
    assert!(core::mem::size_of::<SamplingParams>() == 48);
    assert!(core::mem::align_of::<SamplingParams>() == 8);
    assert!(core::mem::size_of::<SampledTokenOutcome>() == 40);
    assert!(core::mem::align_of::<SampledTokenOutcome>() == 8);
};

// ============================================================================
// 1-Bit `BitPackedWord` Constrained Decoding FSM (`GrammarBitmaskFsm`)
// ============================================================================

/// 32x HBM-compressed 1-bit vocabulary mask FSM backed by L0 `synop_dtype::BitPackedWord`.
#[derive(Debug, Clone)]
pub struct GrammarBitmaskFsm {
    vocab_size: u32,
    words_per_state: u32,
    state_count: u32,
    initial_state: u32,
    accept_state_bits: Box<[BitPackedWord]>,
    allowed_vocab_masks: Box<[BitPackedWord]>,
    trans_row_ptr: Box<[u32]>,
    trans_token_next: Box<[(u32, u32)]>,
}

impl GrammarBitmaskFsm {
    pub fn new(
        vocab_size: u32,
        state_count: u32,
        initial_state: u32,
        mut accept_state_bits: Box<[BitPackedWord]>,
        mut allowed_vocab_masks: Box<[BitPackedWord]>,
        trans_row_ptr: Box<[u32]>,
        trans_token_next: Box<[(u32, u32)]>,
    ) -> ServeResult<Self> {
        if vocab_size == 0 || state_count == 0 || initial_state >= state_count {
            return Err(ServeError::GrammarFsmInvalid(
                "invalid vocab_size, state_count, or initial_state",
            ));
        }
        let words_per_state = BitPackedSliceCodec::required_words(vocab_size as u64)
            .map_err(|_| ServeError::GrammarFsmInvalid("vocab word count overflow"))?
            as u32;
        if allowed_vocab_masks.len() != (state_count as usize) * (words_per_state as usize) {
            return Err(ServeError::GrammarFsmInvalid(
                "allowed_vocab_masks len != state_count * words_per_state",
            ));
        }
        let acc_words = BitPackedSliceCodec::required_words(state_count as u64)
            .map_err(|_| ServeError::GrammarFsmInvalid("accept word count overflow"))?
            as usize;
        if accept_state_bits.len() != acc_words {
            return Err(ServeError::GrammarFsmInvalid("accept_state_bits length mismatch"));
        }
        if trans_row_ptr.len() != (state_count as usize) + 1 {
            return Err(ServeError::GrammarFsmInvalid("trans_row_ptr len != state_count + 1"));
        }
        // Enforce Layer 0 `BitPackedSliceCodec::tail_mask` zeroing on every state & accept slice!
        let vocab_tail = BitPackedSliceCodec::tail_mask(vocab_size as u64);
        for s in 0..state_count as usize {
            let last_idx = (s + 1) * (words_per_state as usize) - 1;
            allowed_vocab_masks[last_idx] =
                BitPackedWord::from_u64(allowed_vocab_masks[last_idx].raw() & vocab_tail);
        }
        let acc_tail = BitPackedSliceCodec::tail_mask(state_count as u64);
        if let Some(last) = accept_state_bits.last_mut() {
            *last = BitPackedWord::from_u64(last.raw() & acc_tail);
        }
        Ok(Self {
            vocab_size,
            words_per_state,
            state_count,
            initial_state,
            accept_state_bits,
            allowed_vocab_masks,
            trans_row_ptr,
            trans_token_next,
        })
    }

    pub fn state_vocab_mask(&self, state_id: u32) -> ServeResult<&[BitPackedWord]> {
        if state_id >= self.state_count {
            return Err(ServeError::GrammarFsmInvalid("state_id out of bounds"));
        }
        let start = (state_id as usize) * (self.words_per_state as usize);
        let end = start + (self.words_per_state as usize);
        Ok(&self.allowed_vocab_masks[start..end])
    }

    /// Applies 1-bit mask BEFORE softmax/top-p (`-inf` for disallowed tokens); returns allowed count.
    pub fn apply_mask_to_logits(
        &self,
        seq_id: SeqId,
        state_id: u32,
        logits: &mut [f32],
    ) -> ServeResult<u32> {
        if logits.len() < self.vocab_size as usize {
            return Err(ServeError::GrammarFsmInvalid("logits shorter than FSM vocab_size"));
        }
        let mask = self.state_vocab_mask(state_id)?;
        let mut allowed = 0u32;
        for (tok, logit) in logits.iter_mut().enumerate().take(self.vocab_size as usize) {
            let w = mask[tok >> 6].raw();
            if ((w >> (tok & 63)) & 1) == 0 {
                *logit = f32::NEG_INFINITY;
            } else if logit.is_finite() {
                allowed += 1;
            }
        }
        if allowed == 0 {
            return Err(ServeError::EmptyVocabAfterMask { seq_id });
        }
        Ok(allowed)
    }

    /// O(log d) zero-alloc CSR binary search transition.
    pub fn advance_state(&self, state_id: u32, emitted_token: u32) -> ServeResult<u32> {
        if state_id >= self.state_count {
            return Err(ServeError::GrammarFsmInvalid("state_id out of bounds"));
        }
        let s = self.trans_row_ptr[state_id as usize] as usize;
        let e = self.trans_row_ptr[state_id as usize + 1] as usize;
        let row = &self.trans_token_next[s..e];
        match row.binary_search_by_key(&emitted_token, |&(tok, _)| tok) {
            Ok(pos) => Ok(row[pos].1),
            Err(_) => Err(ServeError::GrammarFsmInvalid(
                "emitted token has no valid FSM transition from current state",
            )),
        }
    }

    pub fn is_accept_state(&self, state_id: u32) -> bool {
        if state_id >= self.state_count {
            return false;
        }
        let w = self.accept_state_bits[(state_id >> 6) as usize].raw();
        ((w >> (state_id & 63)) & 1) != 0
    }

    pub const fn vocab_size(&self) -> u32 {
        self.vocab_size
    }
    pub const fn initial_state(&self) -> u32 {
        self.initial_state
    }
    pub const fn state_count(&self) -> u32 {
        self.state_count
    }
    pub const fn words_per_state(&self) -> u32 {
        self.words_per_state
    }
}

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
