use core::ffi::c_char;
use core::ptr::NonNull;
use std::collections::HashMap;
use std::sync::Arc;

use synop_model::{
    ByteLevelBpeTokenizer, SpecialTokenIds, TokenizerLoader, TokenizerRegistry, UnigramTokenizer,
    WordPieceTokenizer, gpt2_byte_to_unicode as rust_gpt2_byte_to_unicode,
};

use crate::firewall::{
    SYNOP_ERR_NON_FINITE, SynopStatus, ffi_guard, require_non_null, require_non_null_mut,
    require_slice,
};

use super::types::{
    SynopModelTokenizerHandle, SynopModelTokenizerRegistryHandle, map_model_err, optional_cstr,
    require_cstr, write_cstr_buf, write_u32_buf,
};

// ============================================================================
// 5. Pure-Rust Multilingual Tokenizers
// ============================================================================

/// Loads any supported HuggingFace `tokenizer.json` into a `SynopModelTokenizerHandle`.
#[no_mangle]
pub extern "C" fn synop_model_tokenizer_from_hf_json(
    json_cstr: *const c_char,
    out_handle: *mut *mut SynopModelTokenizerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let json = require_cstr(json_cstr, "json_cstr")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let inner = TokenizerLoader::from_hf_tokenizer_json(json).map_err(map_model_err)?;
        *out_slot = Box::into_raw(Box::new(SynopModelTokenizerHandle { inner }));
        Ok(())
    })
}

/// Constructs a `ByteLevelBpeTokenizer` and wraps it as a `SynopModelTokenizerHandle`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_model_tokenizer_byte_level_bpe_new(
    vocab_tokens: *const *const c_char,
    vocab_ids: *const u32,
    vocab_len: usize,
    merge_lefts: *const *const c_char,
    merge_rights: *const *const c_char,
    merge_len: usize,
    special_ids: *const u32,
    special_len: usize,
    out_handle: *mut *mut SynopModelTokenizerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let tok_ptrs = require_slice(vocab_tokens, vocab_len, "vocab_tokens")?;
        let id_slice = require_slice(vocab_ids, vocab_len, "vocab_ids")?;
        let mut vocab = HashMap::with_capacity(vocab_len);
        for (i, (&tp, &id)) in tok_ptrs.iter().zip(id_slice.iter()).enumerate() {
            let t = require_cstr(tp, &format!("vocab_tokens[{i}]"))?;
            vocab.insert(t.to_string(), id);
        }
        let mut merges = Vec::with_capacity(merge_len);
        if merge_len > 0 {
            let lefts = require_slice(merge_lefts, merge_len, "merge_lefts")?;
            let rights = require_slice(merge_rights, merge_len, "merge_rights")?;
            for (i, (&lp, &rp)) in lefts.iter().zip(rights.iter()).enumerate() {
                let l = require_cstr(lp, &format!("merge_lefts[{i}]"))?;
                let r = require_cstr(rp, &format!("merge_rights[{i}]"))?;
                merges.push((l.to_string(), r.to_string()));
            }
        }
        let specials = require_slice(special_ids, special_len, "special_ids")?;
        let tok = ByteLevelBpeTokenizer::new(vocab, &merges, specials, SpecialTokenIds::default())
            .map_err(map_model_err)?;
        *out_slot = Box::into_raw(Box::new(SynopModelTokenizerHandle {
            inner: Arc::new(tok),
        }));
        Ok(())
    })
}

/// Constructs a `WordPieceTokenizer` and wraps it as a `SynopModelTokenizerHandle`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_model_tokenizer_wordpiece_new(
    vocab_tokens: *const *const c_char,
    vocab_ids: *const u32,
    vocab_len: usize,
    continuing_prefix_cstr: *const c_char,
    special_ids: *const u32,
    special_len: usize,
    lowercase: bool,
    out_handle: *mut *mut SynopModelTokenizerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let tok_ptrs = require_slice(vocab_tokens, vocab_len, "vocab_tokens")?;
        let id_slice = require_slice(vocab_ids, vocab_len, "vocab_ids")?;
        let mut vocab = HashMap::with_capacity(vocab_len);
        for (i, (&tp, &id)) in tok_ptrs.iter().zip(id_slice.iter()).enumerate() {
            let t = require_cstr(tp, &format!("vocab_tokens[{i}]"))?;
            vocab.insert(t.to_string(), id);
        }
        let prefix =
            optional_cstr(continuing_prefix_cstr, "continuing_prefix_cstr")?.unwrap_or("##");
        let specials = require_slice(special_ids, special_len, "special_ids")?;
        let tok = WordPieceTokenizer::new(
            vocab,
            prefix,
            specials,
            SpecialTokenIds::default(),
            lowercase,
        )
        .map_err(map_model_err)?;
        *out_slot = Box::into_raw(Box::new(SynopModelTokenizerHandle {
            inner: Arc::new(tok),
        }));
        Ok(())
    })
}

/// Constructs a SentencePiece Viterbi `UnigramTokenizer` and wraps it as a `SynopModelTokenizerHandle`.
#[no_mangle]
pub extern "C" fn synop_model_tokenizer_unigram_new(
    pieces: *const *const c_char,
    scores: *const f64,
    piece_len: usize,
    special_ids: *const u32,
    special_len: usize,
    add_dummy_prefix: bool,
    out_handle: *mut *mut SynopModelTokenizerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let piece_ptrs = require_slice(pieces, piece_len, "pieces")?;
        let score_slice = require_slice(scores, piece_len, "scores")?;
        let mut pairs = Vec::with_capacity(piece_len);
        for (i, (&pp, &sc)) in piece_ptrs.iter().zip(score_slice.iter()).enumerate() {
            if !sc.is_finite() {
                return Err((
                    SYNOP_ERR_NON_FINITE,
                    format!("non-finite unigram score at index {i}"),
                ));
            }
            let p = require_cstr(pp, &format!("pieces[{i}]"))?;
            pairs.push((p.to_string(), sc));
        }
        let specials = require_slice(special_ids, special_len, "special_ids")?;
        let tok =
            UnigramTokenizer::new(pairs, specials, SpecialTokenIds::default(), add_dummy_prefix)
                .map_err(map_model_err)?;
        *out_slot = Box::into_raw(Box::new(SynopModelTokenizerHandle {
            inner: Arc::new(tok),
        }));
        Ok(())
    })
}

/// Frees a `SynopModelTokenizerHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_model_tokenizer_free(handle: *mut SynopModelTokenizerHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was allocated via `Box::into_raw` in `synop_model_tokenizer_*`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

/// Writes the tokenizer algorithm name (e.g. `"ByteLevelBPE"`, `"WordPiece"`, `"Unigram"`) into `out_buf`.
#[no_mangle]
pub extern "C" fn synop_model_tokenizer_algorithm_name(
    handle: *const SynopModelTokenizerHandle,
    out_buf: *mut c_char,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        write_cstr_buf(h.inner.algorithm_name(), out_buf, cap, out_len)
    })
}

/// Queries the vocabulary size of a `SynopModelTokenizerHandle`.
#[no_mangle]
pub extern "C" fn synop_model_tokenizer_vocab_size(
    handle: *const SynopModelTokenizerHandle,
    out_size: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_size, "out_size")?;
        *out = h.inner.vocab_size() as u32;
        Ok(())
    })
}

/// Resolves a token string to its integer ID (`*out_found = false` if missing).
#[no_mangle]
pub extern "C" fn synop_model_tokenizer_token_to_id(
    handle: *const SynopModelTokenizerHandle,
    token_cstr: *const c_char,
    out_id: *mut u32,
    out_found: *mut bool,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let tok = require_cstr(token_cstr, "token_cstr")?;
        let id_ref = require_non_null_mut(out_id, "out_id")?;
        let found_ref = require_non_null_mut(out_found, "out_found")?;
        match h.inner.token_to_id(tok) {
            Some(id) => {
                *id_ref = id;
                *found_ref = true;
            }
            None => {
                *id_ref = 0;
                *found_ref = false;
            }
        }
        Ok(())
    })
}

/// Resolves a token integer ID to its UTF-8 string (`*out_found = false` if missing).
#[no_mangle]
pub extern "C" fn synop_model_tokenizer_id_to_token(
    handle: *const SynopModelTokenizerHandle,
    id: u32,
    out_buf: *mut c_char,
    cap: usize,
    out_len: *mut usize,
    out_found: *mut bool,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let found_ref = require_non_null_mut(out_found, "out_found")?;
        match h.inner.id_to_token(id) {
            Some(s) => {
                *found_ref = true;
                write_cstr_buf(s, out_buf, cap, out_len)
            }
            None => {
                *found_ref = false;
                if let Some(olen) = NonNull::new(out_len) {
                    // SAFETY: `olen` is non-null and writable per C API contract.
                    unsafe {
                        *olen.as_ptr() = 0;
                    }
                }
                if !out_buf.is_null() && cap > 0 {
                    // SAFETY: `out_buf` is non-null with `cap > 0`.
                    unsafe {
                        *out_buf = 0;
                    }
                }
                Ok(())
            }
        }
    })
}

/// Queries whether `id` is registered as a special token.
#[no_mangle]
pub extern "C" fn synop_model_tokenizer_is_special_token(
    handle: *const SynopModelTokenizerHandle,
    id: u32,
    out_is_special: *mut bool,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_is_special, "out_is_special")?;
        *out = h.inner.is_special_token(id);
        Ok(())
    })
}

/// Encodes `text_cstr` into token IDs (`out_ids == NULL && cap == 0` queries required length).
#[no_mangle]
pub extern "C" fn synop_model_tokenizer_encode(
    handle: *const SynopModelTokenizerHandle,
    text_cstr: *const c_char,
    add_special_tokens: bool,
    out_ids: *mut u32,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let text = require_cstr(text_cstr, "text_cstr")?;
        let ids = h
            .inner
            .encode(text, add_special_tokens)
            .map_err(map_model_err)?;
        write_u32_buf(&ids, out_ids, cap, out_len)
    })
}

/// Decodes token IDs into a UTF-8 string (`out_buf == NULL && cap == 0` queries required byte length).
#[no_mangle]
pub extern "C" fn synop_model_tokenizer_decode(
    handle: *const SynopModelTokenizerHandle,
    ids: *const u32,
    ids_len: usize,
    skip_special_tokens: bool,
    out_buf: *mut c_char,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let id_slice = require_slice(ids, ids_len, "ids")?;
        let text = h
            .inner
            .decode(id_slice, skip_special_tokens)
            .map_err(map_model_err)?;
        write_cstr_buf(&text, out_buf, cap, out_len)
    })
}

/// Creates a new `TokenizerRegistry`.
#[no_mangle]
pub extern "C" fn synop_model_tokenizer_registry_new(
    out_handle: *mut *mut SynopModelTokenizerRegistryHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = Box::into_raw(Box::new(SynopModelTokenizerRegistryHandle {
            inner: TokenizerRegistry::new(),
        }));
        Ok(())
    })
}

/// Frees a `SynopModelTokenizerRegistryHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_model_tokenizer_registry_free(
    handle: *mut SynopModelTokenizerRegistryHandle,
) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was allocated via `Box::into_raw` in `synop_model_tokenizer_registry_new`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

/// Loads a HuggingFace `tokenizer.json` string through `TokenizerRegistry`.
#[no_mangle]
pub extern "C" fn synop_model_tokenizer_registry_load_hf_json(
    handle: *const SynopModelTokenizerRegistryHandle,
    json_cstr: *const c_char,
    out_tokenizer: *mut *mut SynopModelTokenizerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let json = require_cstr(json_cstr, "json_cstr")?;
        let out_slot = require_non_null_mut(out_tokenizer, "out_tokenizer")?;
        let inner = h
            .inner
            .load_hf_tokenizer_json(json)
            .map_err(map_model_err)?;
        *out_slot = Box::into_raw(Box::new(SynopModelTokenizerHandle { inner }));
        Ok(())
    })
}

/// Writes the reversible GPT-2 byte-to-Unicode character for `byte_val` (`0..=255`) as UTF-8.
#[no_mangle]
pub extern "C" fn synop_model_gpt2_byte_to_unicode_at(
    byte_val: u8,
    out_buf: *mut c_char,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let (b2u, _) = rust_gpt2_byte_to_unicode();
        let ch = b2u[usize::from(byte_val)];
        let mut tmp = [0u8; 4];
        let s = ch.encode_utf8(&mut tmp);
        write_cstr_buf(s, out_buf, cap, out_len)
    })
}
