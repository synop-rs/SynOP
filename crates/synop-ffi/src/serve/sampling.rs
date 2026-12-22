use core::ffi::c_char;
use core::ptr::NonNull;
use synop_dtype::{BitPackedWord, PhiloxKey};
use synop_serve::{
    ByteVocabDetokenizer, EpsilonLogitsWarper, EtaLogitsWarper, GrammarBitmaskFsm,
    LogitProcessor, LogitProcessorChain, NoRepeatNGramLogitsProcessor, SampledTokenOutcome,
    SamplingParams, StatelessTokenSampler, StopCriteriaEvaluator, StopReason,
    StreamingDetokenizer, TypicalLogitsWarper, monotonic_now_ns as rust_monotonic_now_ns,
};
use crate::firewall::{
    SYNOP_ERR_INVALID_ARG, SynopStatus, ffi_guard, require_non_null, require_non_null_mut,
    require_slice, require_slice_mut,
};

use super::handles::{
    SynopServeDetokenizerHandle, SynopServeGrammarFsmHandle,
    SynopServeLogitProcessorChainHandle, SynopServeStopCriteriaHandle,
    SynopServeTokenSamplerHandle,
};
use super::types::{
    SynopServeSampledTokenInfo, SynopServeSamplingParams, map_serve_err, require_seq_id,
    write_cstr_buf,
};

// ============================================================================
// 1. Monotonic Clock & Sampling / Constrained Decoding
// ============================================================================

/// Returns a monotonic nanosecond timestamp from `synop_serve::monotonic_now_ns`.
#[no_mangle]
pub extern "C" fn synop_serve_monotonic_now_ns() -> u64 {
    rust_monotonic_now_ns()
}

/// Initializes a validated greedy `SynopServeSamplingParams`.
#[no_mangle]
pub extern "C" fn synop_serve_sampling_params_greedy(
    max_new_tokens: u32,
    out: *mut SynopServeSamplingParams,
) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out, "out")?;
        let sp = SamplingParams::greedy(max_new_tokens);
        sp.validate().map_err(map_serve_err)?;
        *out_ref = SynopServeSamplingParams::from_rust(sp);
        Ok(())
    })
}

/// Initializes a validated stochastic `SynopServeSamplingParams`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_serve_sampling_params_stochastic(
    seed: u64,
    temperature: f32,
    top_k: u32,
    top_p: f32,
    max_new_tokens: u32,
    min_p: f32,
    repetition_penalty: f32,
    out: *mut SynopServeSamplingParams,
) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out, "out")?;
        let mut sp = SamplingParams::stochastic(seed, temperature, top_k, top_p, max_new_tokens);
        sp.min_p = min_p;
        sp.repetition_penalty = repetition_penalty;
        sp.validate().map_err(map_serve_err)?;
        *out_ref = SynopServeSamplingParams::from_rust(sp);
        Ok(())
    })
}

/// Validates a `SynopServeSamplingParams` struct and reports whether it is greedy.
#[no_mangle]
pub extern "C" fn synop_serve_sampling_params_validate(
    params: *const SynopServeSamplingParams,
    out_is_greedy: *mut bool,
) -> SynopStatus {
    ffi_guard(|| {
        let p = require_non_null(params, "params")?;
        let sp = p.to_rust();
        sp.validate().map_err(map_serve_err)?;
        if let Some(og) = NonNull::new(out_is_greedy) {
            // SAFETY: `og` is non-null and writable per C API contract.
            unsafe {
                *og.as_ptr() = sp.is_greedy();
            }
        }
        Ok(())
    })
}

/// Creates a `StopCriteriaEvaluator` with EOS token IDs and optional stop token sequences.
#[no_mangle]
pub extern "C" fn synop_serve_stop_criteria_new(
    eos_token_ids: *const u32,
    eos_len: usize,
    max_new_tokens: u32,
    min_new_tokens: u32,
    out_handle: *mut *mut SynopServeStopCriteriaHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let eos = require_slice(eos_token_ids, eos_len, "eos_token_ids")?;
        let inner = StopCriteriaEvaluator::new(eos, max_new_tokens, min_new_tokens);
        *out_slot = Box::into_raw(Box::new(SynopServeStopCriteriaHandle { inner }));
        Ok(())
    })
}

/// Appends a stop token sequence to an existing `StopCriteriaEvaluator`.
#[no_mangle]
pub extern "C" fn synop_serve_stop_criteria_add_sequence(
    handle: *mut SynopServeStopCriteriaHandle,
    seq_tokens: *const u32,
    seq_len: usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let seq = require_slice(seq_tokens, seq_len, "seq_tokens")?;
        if seq.is_empty() {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                "stop token sequence cannot be empty".to_string(),
            ));
        }
        h.inner.stop_token_sequences.push(seq.to_vec());
        Ok(())
    })
}

/// Evaluates stop criteria and writes a `SYNOP_SERVE_STOP_*` tag to `out_stop_reason`.
#[no_mangle]
pub extern "C" fn synop_serve_stop_criteria_evaluate(
    handle: *const SynopServeStopCriteriaHandle,
    prev_generated: *const u32,
    prev_len: usize,
    new_token: u32,
    new_generated_len: u32,
    grammar_accept: bool,
    out_stop_reason: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out_ref = require_non_null_mut(out_stop_reason, "out_stop_reason")?;
        let prev = require_slice(prev_generated, prev_len, "prev_generated")?;
        let reason = h
            .inner
            .evaluate(prev, new_token, new_generated_len, grammar_accept);
        *out_ref = reason as u32;
        Ok(())
    })
}

/// Creates a new `LogitProcessorChain`.
#[no_mangle]
pub extern "C" fn synop_serve_logit_chain_new(
    out_handle: *mut *mut SynopServeLogitProcessorChainHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = Box::into_raw(Box::new(SynopServeLogitProcessorChainHandle {
            inner: LogitProcessorChain::new(),
        }));
        Ok(())
    })
}

/// Adds a `NoRepeatNGramLogitsProcessor` stage to the logit processor chain.
#[no_mangle]
pub extern "C" fn synop_serve_logit_chain_add_no_repeat_ngram(
    handle: *mut SynopServeLogitProcessorChainHandle,
    ngram_size: u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        h.inner.push_stage(Box::new(NoRepeatNGramLogitsProcessor {
            ngram_size: ngram_size as usize,
        }));
        Ok(())
    })
}

/// Adds a `TypicalLogitsWarper` warper to the logit processor chain.
#[no_mangle]
pub extern "C" fn synop_serve_logit_chain_add_typical_warper(
    handle: *mut SynopServeLogitProcessorChainHandle,
    mass: f32,
    min_tokens_to_keep: u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        h.inner.push_warper(Box::new(TypicalLogitsWarper {
            mass,
            min_tokens_to_keep: min_tokens_to_keep as usize,
        }));
        Ok(())
    })
}

/// Adds an `EtaLogitsWarper` warper to the logit processor chain.
#[no_mangle]
pub extern "C" fn synop_serve_logit_chain_add_eta_warper(
    handle: *mut SynopServeLogitProcessorChainHandle,
    epsilon: f32,
    min_tokens_to_keep: u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        h.inner.push_warper(Box::new(EtaLogitsWarper {
            epsilon,
            min_tokens_to_keep: min_tokens_to_keep as usize,
        }));
        Ok(())
    })
}

/// Adds an `EpsilonLogitsWarper` warper to the logit processor chain.
#[no_mangle]
pub extern "C" fn synop_serve_logit_chain_add_epsilon_warper(
    handle: *mut SynopServeLogitProcessorChainHandle,
    epsilon: f32,
    min_tokens_to_keep: u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        h.inner.push_warper(Box::new(EpsilonLogitsWarper {
            epsilon,
            min_tokens_to_keep: min_tokens_to_keep as usize,
        }));
        Ok(())
    })
}

/// Queries the number of custom processor/warper stages registered in the chain.
#[no_mangle]
pub extern "C" fn synop_serve_logit_chain_stage_count(
    handle: *const SynopServeLogitProcessorChainHandle,
    out_count: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_count, "out_count")?;
        *out = h.inner.custom_stage_count();
        Ok(())
    })
}

/// Applies the `LogitProcessorChain` in-place to `logits[0..vocab_size]`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_serve_logit_chain_process(
    handle: *const SynopServeLogitProcessorChainHandle,
    seq_id: u64,
    history_tokens: *const u32,
    history_len: usize,
    params: *const SynopServeSamplingParams,
    grammar: *const SynopServeGrammarFsmHandle,
    grammar_state_id: u32,
    logits: *mut f32,
    vocab_size: usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let sid = require_seq_id(seq_id, "seq_id")?;
        let hist = require_slice(history_tokens, history_len, "history_tokens")?;
        let sp = require_non_null(params, "params")?.to_rust();
        let buf = require_slice_mut(logits, vocab_size, "logits")?;
        let gram = if grammar.is_null() {
            None
        } else {
            let g = require_non_null(grammar, "grammar")?;
            Some((&g.inner, grammar_state_id))
        };
        h.inner
            .process_host_logits(sid, hist, &sp, gram, buf)
            .map_err(map_serve_err)
    })
}

/// Applies `NoRepeatNGramLogitsProcessor` in-place to `logits[0..vocab_size]`.
#[no_mangle]
pub extern "C" fn synop_serve_apply_no_repeat_ngram(
    logits: *mut f32,
    vocab_size: usize,
    history_tokens: *const u32,
    history_len: usize,
    ngram_size: u32,
) -> SynopStatus {
    ffi_guard(|| {
        let buf = require_slice_mut(logits, vocab_size, "logits")?;
        let hist = require_slice(history_tokens, history_len, "history_tokens")?;
        let proc = NoRepeatNGramLogitsProcessor {
            ngram_size: ngram_size as usize,
        };
        let sid = require_seq_id(1, "seq_id")?;
        let sp = SamplingParams::greedy(8);
        proc.apply_host_logits(sid, hist, &sp, buf)
            .map_err(map_serve_err)
    })
}

/// Creates a batch-invariant stateless Philox4x32 `StatelessTokenSampler`.
#[no_mangle]
pub extern "C" fn synop_serve_token_sampler_new(
    seed: u64,
    out_handle: *mut *mut SynopServeTokenSamplerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let key = PhiloxKey::from_u64(seed, 0);
        let inner = StatelessTokenSampler::new(key, LogitProcessorChain::new());
        *out_slot = Box::into_raw(Box::new(SynopServeTokenSamplerHandle { inner }));
        Ok(())
    })
}

/// Runs one batch-invariant sampling step over `logits[0..vocab_size]`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_serve_token_sampler_step(
    handle: *const SynopServeTokenSamplerHandle,
    logits: *const f32,
    vocab_size: usize,
    params: *const SynopServeSamplingParams,
    seq_id: u64,
    step_index: u64,
    generated_len: u32,
    prev_cum_logprob: f32,
    history_tokens: *const u32,
    history_len: usize,
    eos_token_ids: *const u32,
    eos_len: usize,
    grammar: *const SynopServeGrammarFsmHandle,
    grammar_state_id: u32,
    out_info: *mut SynopServeSampledTokenInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let logits_s = require_slice(logits, vocab_size, "logits")?;
        let sp = require_non_null(params, "params")?.to_rust();
        let out_ref = require_non_null_mut(out_info, "out_info")?;
        let sid = require_seq_id(seq_id, "seq_id")?;
        let hist = require_slice(history_tokens, history_len, "history_tokens")?;
        let eos = require_slice(eos_token_ids, eos_len, "eos_token_ids")?;
        let stop = StopCriteriaEvaluator::new(eos, sp.max_new_tokens, sp.min_new_tokens);
        let gram = if grammar.is_null() {
            None
        } else {
            let g = require_non_null(grammar, "grammar")?;
            Some((&g.inner, grammar_state_id))
        };
        let mut buf = logits_s.to_vec();
        let out: SampledTokenOutcome = h
            .inner
            .sample_host_step(
                sid,
                step_index,
                generated_len,
                prev_cum_logprob,
                hist,
                &sp,
                gram,
                &stop,
                &mut buf,
            )
            .map_err(map_serve_err)?;
        let reason = StopReason::from_u8(out.stop_reason_tag).unwrap_or(StopReason::NotStopped);
        *out_ref = SynopServeSampledTokenInfo {
            logprob: out.logprob as f64,
            cumulative_logprob: out.cumulative_logprob as f64,
            token_id: out.token_id,
            generated_len: out.generated_len,
            stop_reason: reason as u32,
            _pad0: 0,
        };
        Ok(())
    })
}

/// Creates a single-state `GrammarBitmaskFsm` allowing only `allowed_tokens[0..allowed_len]`.
#[no_mangle]
pub extern "C" fn synop_serve_grammar_fsm_from_allowed(
    vocab_size: u32,
    allowed_tokens: *const u32,
    allowed_len: usize,
    out_handle: *mut *mut SynopServeGrammarFsmHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let allowed_s = require_slice(allowed_tokens, allowed_len, "allowed_tokens")?;
        let words_per_state = (vocab_size as usize).div_ceil(64);
        let mut mask_words = vec![0u64; words_per_state.max(1)];
        let mut trans: Vec<(u32, u32)> = Vec::new();
        for &tok in allowed_s {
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
        .map_err(map_serve_err)?;
        *out_slot = Box::into_raw(Box::new(SynopServeGrammarFsmHandle { inner }));
        Ok(())
    })
}

/// Applies the grammar bitmask in-place to `logits[0..vocab_size]` and writes allowed count.
#[no_mangle]
pub extern "C" fn synop_serve_grammar_fsm_apply_mask(
    handle: *const SynopServeGrammarFsmHandle,
    seq_id: u64,
    state_id: u32,
    logits: *mut f32,
    vocab_size: usize,
    out_allowed_count: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let sid = require_seq_id(seq_id, "seq_id")?;
        let buf = require_slice_mut(logits, vocab_size, "logits")?;
        let out_ref = require_non_null_mut(out_allowed_count, "out_allowed_count")?;
        let count = h
            .inner
            .apply_mask_to_logits(sid, state_id, buf)
            .map_err(map_serve_err)?;
        *out_ref = count;
        Ok(())
    })
}

/// Creates a streaming UTF-8 `ByteVocabDetokenizer` from `vocab_count` byte entries.
#[no_mangle]
pub extern "C" fn synop_serve_detokenizer_new(
    vocab_ptrs: *const *const u8,
    vocab_lens: *const usize,
    vocab_count: usize,
    special_ids: *const u32,
    special_len: usize,
    out_handle: *mut *mut SynopServeDetokenizerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ptrs = require_slice(vocab_ptrs, vocab_count, "vocab_ptrs")?;
        let lens = require_slice(vocab_lens, vocab_count, "vocab_lens")?;
        let specials = require_slice(special_ids, special_len, "special_ids")?;
        let mut vb = Vec::with_capacity(vocab_count);
        for (i, (&p, &l)) in ptrs.iter().zip(lens.iter()).enumerate() {
            let entry = require_slice(p, l, &format!("vocab_ptrs[{i}]"))?;
            vb.push(entry.to_vec());
        }
        let inner = ByteVocabDetokenizer::new(vb, specials.to_vec());
        *out_slot = Box::into_raw(Box::new(SynopServeDetokenizerHandle {
            inner,
            pending_utf8: Vec::new(),
            prev_tokens: Vec::new(),
        }));
        Ok(())
    })
}

/// Pushes one token into the streaming detokenizer and writes the UTF-8 delta string.
#[no_mangle]
pub extern "C" fn synop_serve_detokenizer_push_token(
    handle: *mut SynopServeDetokenizerHandle,
    token_id: u32,
    out_buf: *mut c_char,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let mut out = String::new();
        h.inner
            .decode_delta(&h.prev_tokens, token_id, &mut h.pending_utf8, &mut out)
            .map_err(map_serve_err)?;
        h.prev_tokens.push(token_id);
        write_cstr_buf(&out, out_buf, cap, out_len)
    })
}

/// Flushes any pending incomplete UTF-8 sequence from the streaming detokenizer.
#[no_mangle]
pub extern "C" fn synop_serve_detokenizer_flush(
    handle: *mut SynopServeDetokenizerHandle,
    out_buf: *mut c_char,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let mut out = String::new();
        h.inner
            .flush_pending(&mut h.pending_utf8, &mut out)
            .map_err(map_serve_err)?;
        write_cstr_buf(&out, out_buf, cap, out_len)
    })
}

