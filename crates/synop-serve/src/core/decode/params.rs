use core::hash::{Hash, Hasher};
use synop_dtype::{BitPackedSliceCodec, BitPackedWord};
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
