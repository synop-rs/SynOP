use napi::bindgen_prelude::*;
use napi_derive::napi;

use synop_dtype::{BitPackedWord, PhiloxKey};
use synop_model::ModalityHash;
use synop_serve::{
    GrammarBitmaskFsm, LogitProcessor, LogitProcessorChain, NoRepeatNGramLogitsProcessor,
    SamplingParams, SeqId, ServeError, StatelessTokenSampler, StopCriteriaEvaluator, StopReason,
    monotonic_now_ns as rust_monotonic_now_ns,
};

pub(super) fn serve_err(e: ServeError) -> Error {
    match e {
        ServeError::InvalidConfig { .. }
        | ServeError::InvalidSamplingParams(_)
        | ServeError::InvalidKvQuantSpec(_)
        | ServeError::PrefixIsolationMismatch(_) => Error::new(Status::InvalidArg, format!("{e:?}")),
        _ => Error::new(Status::GenericFailure, format!("{e:?}")),
    }
}

fn stop_reason_name(r: StopReason) -> &'static str {
    match r {
        StopReason::NotStopped => "not_stopped",
        StopReason::EosToken => "eos_token",
        StopReason::StopSequenceMatched => "stop_sequence_matched",
        StopReason::MaxNewTokensReached => "max_new_tokens_reached",
        StopReason::GrammarAcceptedAndClosed => "grammar_accepted_and_closed",
        StopReason::Cancelled => "cancelled",
        StopReason::PeerAborted => "peer_aborted",
    }
}

pub(super) fn parse_mm_hash(raw: Option<Buffer>) -> Result<ModalityHash> {
    let Some(bytes) = raw else {
        return Ok(ModalityHash::NONE);
    };
    if bytes.len() != 32 {
        return Err(Error::new(
            Status::InvalidArg,
            "mmHash must be exactly 32 bytes (BLAKE2b-256 digest)",
        ));
    }
    let mut digest = [0u8; 32];
    digest.copy_from_slice(bytes.as_ref());
    Ok(ModalityHash { digest })
}

#[napi]
pub fn serve_monotonic_now_ns() -> BigInt {
    BigInt::from(rust_monotonic_now_ns())
}

// ============================================================================
// Sampling & Constrained Decoding
// ============================================================================

#[napi]
pub struct NativeSamplingParams {
    pub(super) inner: SamplingParams,
}

#[napi]
impl NativeSamplingParams {
    #[napi(factory)]
    pub fn greedy(max_new_tokens: u32) -> Result<Self> {
        let sp = SamplingParams::greedy(max_new_tokens);
        sp.validate().map_err(serve_err)?;
        Ok(Self { inner: sp })
    }

    #[napi(factory)]
    #[allow(clippy::too_many_arguments)]
    pub fn stochastic(
        seed: Option<BigInt>,
        temperature: Option<f64>,
        top_k: Option<u32>,
        top_p: Option<f64>,
        max_new_tokens: Option<u32>,
        min_p: Option<f64>,
        repetition_penalty: Option<f64>,
    ) -> Result<Self> {
        let mut sp = SamplingParams::stochastic(
            seed.map_or(42u64, |b| b.get_u64().1),
            temperature.unwrap_or(1.0) as f32,
            top_k.unwrap_or(0),
            top_p.unwrap_or(1.0) as f32,
            max_new_tokens.unwrap_or(64),
        );
        sp.min_p = min_p.unwrap_or(0.0) as f32;
        sp.repetition_penalty = repetition_penalty.unwrap_or(1.0) as f32;
        sp.validate().map_err(serve_err)?;
        Ok(Self { inner: sp })
    }

    #[napi(getter)]
    pub fn seed(&self) -> BigInt {
        BigInt::from(self.inner.seed)
    }
    #[napi(getter)]
    pub fn temperature(&self) -> f64 {
        self.inner.temperature as f64
    }
    #[napi(getter)]
    pub fn top_k(&self) -> u32 {
        self.inner.top_k
    }
    #[napi(getter)]
    pub fn top_p(&self) -> f64 {
        self.inner.top_p as f64
    }
    #[napi(getter)]
    pub fn max_new_tokens(&self) -> u32 {
        self.inner.max_new_tokens
    }
    #[napi(getter)]
    pub fn is_greedy(&self) -> bool {
        self.inner.is_greedy()
    }
}

#[napi]
pub struct NativeStopCriteriaEvaluator {
    pub(super) inner: StopCriteriaEvaluator,
}

#[napi]
impl NativeStopCriteriaEvaluator {
    #[napi(constructor)]
    pub fn new(
        eos_token_ids: Vec<u32>,
        max_new_tokens: u32,
        min_new_tokens: Option<u32>,
        stop_sequences: Option<Vec<Vec<u32>>>,
    ) -> Self {
        let mut inner =
            StopCriteriaEvaluator::new(&eos_token_ids, max_new_tokens, min_new_tokens.unwrap_or(0));
        if let Some(seqs) = stop_sequences {
            inner.stop_token_sequences = seqs;
        }
        Self { inner }
    }

    #[napi]
    pub fn evaluate(
        &self,
        prev_generated: Vec<u32>,
        new_token: u32,
        new_generated_len: u32,
        grammar_accept: Option<bool>,
    ) -> String {
        stop_reason_name(self.inner.evaluate(
            &prev_generated,
            new_token,
            new_generated_len,
            grammar_accept.unwrap_or(false),
        ))
        .to_string()
    }
}

#[napi(object)]
pub struct SampledTokenInfo {
    pub token_id: u32,
    pub logprob: f64,
    pub cumulative_logprob: f64,
    pub generated_len: u32,
    pub stop_reason: String,
}

#[napi]
pub struct NativeStatelessTokenSampler {
    pub(super) inner: StatelessTokenSampler,
}

#[napi]
impl NativeStatelessTokenSampler {
    #[napi(constructor)]
    pub fn new(seed: Option<BigInt>) -> Self {
        let key = PhiloxKey::from_u64(seed.map_or(42u64, |b| b.get_u64().1), 0);
        Self {
            inner: StatelessTokenSampler::new(key, LogitProcessorChain::new()),
        }
    }

    #[napi]
    #[allow(clippy::too_many_arguments)]
    pub fn sample_step(
        &self,
        logits: Float32Array,
        params: &NativeSamplingParams,
        seq_id: Option<BigInt>,
        step_index: Option<BigInt>,
        generated_len: Option<u32>,
        prev_cum_logprob: Option<f64>,
        history_tokens: Option<Vec<u32>>,
        eos_token_ids: Option<Vec<u32>>,
    ) -> Result<SampledTokenInfo> {
        let sid = SeqId::new(seq_id.map_or(1u64, |b| b.get_u64().1))
            .ok_or_else(|| Error::new(Status::InvalidArg, "seqId must be > 0"))?;
        let hist = history_tokens.unwrap_or_default();
        let eos = eos_token_ids.unwrap_or_default();
        let stop = StopCriteriaEvaluator::new(
            &eos,
            params.inner.max_new_tokens,
            params.inner.min_new_tokens,
        );
        let mut buf = logits.as_ref().to_vec();
        let out = self
            .inner
            .sample_host_step(
                sid,
                step_index.map_or(0u64, |b| b.get_u64().1),
                generated_len.unwrap_or(0),
                prev_cum_logprob.unwrap_or(0.0) as f32,
                &hist,
                &params.inner,
                None,
                &stop,
                &mut buf,
            )
            .map_err(serve_err)?;
        let reason = StopReason::from_u8(out.stop_reason_tag).unwrap_or(StopReason::NotStopped);
        Ok(SampledTokenInfo {
            token_id: out.token_id,
            logprob: out.logprob as f64,
            cumulative_logprob: out.cumulative_logprob as f64,
            generated_len: out.generated_len,
            stop_reason: stop_reason_name(reason).to_string(),
        })
    }
}

#[napi]
pub fn serve_apply_no_repeat_ngram(
    logits: Float32Array,
    history_tokens: Vec<u32>,
    ngram_size: u32,
) -> Result<Float32Array> {
    let proc = NoRepeatNGramLogitsProcessor {
        ngram_size: ngram_size as usize,
    };
    let sid = SeqId::new(1).unwrap();
    let sp = SamplingParams::greedy(8);
    let mut buf = logits.as_ref().to_vec();
    proc.apply_host_logits(sid, &history_tokens, &sp, &mut buf)
        .map_err(serve_err)?;
    Ok(Float32Array::new(buf))
}

#[napi(object)]
pub struct GrammarMaskResult {
    pub logits: Float32Array,
    pub allowed_count: u32,
}

#[napi]
pub struct NativeGrammarBitmaskFsm {
    inner: GrammarBitmaskFsm,
}

#[napi]
impl NativeGrammarBitmaskFsm {
    #[napi(factory)]
    pub fn from_allowed_tokens(vocab_size: u32, allowed_tokens: Vec<u32>) -> Result<Self> {
        let words_per_state = (vocab_size as usize).div_ceil(64);
        let mut mask_words = vec![0u64; words_per_state.max(1)];
        let mut trans: Vec<(u32, u32)> = Vec::new();
        for tok in allowed_tokens {
            if tok < vocab_size {
                let w = (tok / 64) as usize;
                let b = tok % 64;
                mask_words[w] |= 1u64 << b;
                trans.push((tok, 0));
            }
        }
        trans.sort_unstable_by_key(|&(t, _)| t);
        trans.dedup_by_key(|x| x.0);
        let accept = vec![BitPackedWord::from_u64(1u64)].into_boxed_slice();
        let allowed: Box<[BitPackedWord]> = mask_words
            .into_iter()
            .map(BitPackedWord::from_u64)
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let row_ptr = vec![0u32, trans.len() as u32].into_boxed_slice();
        let inner = GrammarBitmaskFsm::new(
            vocab_size,
            1,
            0,
            accept,
            allowed,
            row_ptr,
            trans.into_boxed_slice(),
        )
        .map_err(serve_err)?;
        Ok(Self { inner })
    }

    #[napi]
    pub fn apply_mask(
        &self,
        logits: Float32Array,
        state_id: Option<u32>,
        seq_id: Option<BigInt>,
    ) -> Result<GrammarMaskResult> {
        let sid = SeqId::new(seq_id.map_or(1u64, |b| b.get_u64().1))
            .ok_or_else(|| Error::new(Status::InvalidArg, "seqId must be > 0"))?;
        let mut buf = logits.as_ref().to_vec();
        let allowed_count = self
            .inner
            .apply_mask_to_logits(sid, state_id.unwrap_or(0), &mut buf)
            .map_err(serve_err)?;
        Ok(GrammarMaskResult {
            logits: Float32Array::new(buf),
            allowed_count,
        })
    }
}
