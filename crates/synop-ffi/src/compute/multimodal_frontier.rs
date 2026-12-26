use core::ptr::NonNull;

use synop_compute::{
    fast_dct_action_decode as rust_fast_dct_action_decode,
    fast_dct_action_encode as rust_fast_dct_action_encode,
    radial_spatiotemporal_attn as rust_radial_spatiotemporal_attn,
    sage_smooth_quant_attn as rust_sage_smooth_quant_attn,
    svg2_semantic_block_sparse_attn as rust_svg2_semantic_block_sparse_attn,
    tdt_greedy_decode as rust_tdt_greedy_decode,
    tdt_transducer_forward_loss as rust_tdt_transducer_forward_loss,
};

use crate::firewall::{
    SYNOP_ERR_INVALID_ARG, SYNOP_ERR_NON_FINITE, SYNOP_ERR_NULL_POINTER, SynopStatus, ffi_guard,
    map_compute_err, require_non_null, require_non_null_mut, require_slice, require_slice_mut,
};
use crate::{SynopTensorHandle, cpu_ctx};

use super::types::write_optional_tensor;

// ============================================================================
// 10h. Multimodal Frontier Ops: Radial Attention, SVG2, SageAttention,
//      TDT Transducer Loss/Decode & FAST DCT Action Codec
// ============================================================================

/// Hierarchical `O(N log N)` radial spatiotemporal sparse attention over `[B, H, N, D]` F32
/// queries and `[B, H_kv, N, D]` F32 keys/values (`N == frames * spatial_tokens`, `H % H_kv == 0`).
///
/// Writes output tensor `[B, H, N, D]` F32 to `*out_tensor` and optional active attention density
/// in `(0, 1]` to `*out_density_or_null`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_radial_spatiotemporal_attn(
    q: *const SynopTensorHandle,
    k: *const SynopTensorHandle,
    v: *const SynopTensorHandle,
    frames: usize,
    spatial_tokens: usize,
    base_band_width: usize,
    causal_temporal: u8,
    out_tensor: *mut *mut SynopTensorHandle,
    out_density_or_null: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let hq = require_non_null(q, "q")?;
        let hk = require_non_null(k, "k")?;
        let hv = require_non_null(v, "v")?;
        let out_slot = require_non_null_mut(out_tensor, "out_tensor")?;
        let ctx = cpu_ctx()?;
        let (out, density) = rust_radial_spatiotemporal_attn(
            &ctx,
            hq.as_dense(),
            hk.as_dense(),
            hv.as_dense(),
            frames,
            spatial_tokens,
            base_band_width,
            causal_temporal != 0,
        )
        .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        if let Some(od) = NonNull::new(out_density_or_null) {
            // SAFETY: `od` is non-null and writable per C API contract.
            unsafe {
                *od.as_ptr() = density;
            }
        }
        Ok(())
    })
}

/// Deterministic semantic k-means permutation + centroid-routed block-sparse attention (SVG2).
///
/// Writes output tensor `[B, H, N, D]` F32 to `*out_tensor` and optional active density in `(0, 1]`
/// to `*out_density_or_null`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_svg2_semantic_block_sparse_attn(
    q: *const SynopTensorHandle,
    k: *const SynopTensorHandle,
    v: *const SynopTensorHandle,
    num_clusters: usize,
    top_k_clusters: usize,
    kmeans_iters: usize,
    causal: u8,
    out_tensor: *mut *mut SynopTensorHandle,
    out_density_or_null: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let hq = require_non_null(q, "q")?;
        let hk = require_non_null(k, "k")?;
        let hv = require_non_null(v, "v")?;
        let out_slot = require_non_null_mut(out_tensor, "out_tensor")?;
        let ctx = cpu_ctx()?;
        let (out, density) = rust_svg2_semantic_block_sparse_attn(
            &ctx,
            hq.as_dense(),
            hk.as_dense(),
            hv.as_dense(),
            num_clusters,
            top_k_clusters,
            kmeans_iters,
            causal != 0,
        )
        .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        if let Some(od) = NonNull::new(out_density_or_null) {
            // SAFETY: `od` is non-null and writable per C API contract.
            unsafe {
                *od.as_ptr() = density;
            }
        }
        Ok(())
    })
}

/// Outlier-smoothed per-block symmetric INT8 quantized attention (SageAttention).
///
/// Writes output tensor `[B, H, N, D]` F32 to `*out_tensor`.
#[no_mangle]
pub extern "C" fn synop_sage_smooth_quant_attn(
    q: *const SynopTensorHandle,
    k: *const SynopTensorHandle,
    v: *const SynopTensorHandle,
    block_size: usize,
    causal: u8,
    out_tensor: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hq = require_non_null(q, "q")?;
        let hk = require_non_null(k, "k")?;
        let hv = require_non_null(v, "v")?;
        let out_slot = require_non_null_mut(out_tensor, "out_tensor")?;
        let ctx = cpu_ctx()?;
        let out = rust_sage_smooth_quant_attn(
            &ctx,
            hq.as_dense(),
            hk.as_dense(),
            hv.as_dense(),
            block_size,
            causal != 0,
        )
        .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// Exact log-space Token-and-Duration Transducer (TDT) forward negative log-likelihood loss.
///
/// Ragged per-batch targets are passed as flattened `targets_flat[0..targets_flat_len]`
/// partitioned by `target_lengths[0..batch_size]`. Writes batch-mean NLL to `*out_loss`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_tdt_transducer_forward_loss(
    token_logits: *const SynopTensorHandle,
    duration_logits: *const SynopTensorHandle,
    targets_flat: *const u32,
    targets_flat_len: usize,
    target_lengths: *const usize,
    input_lengths: *const usize,
    batch_size: usize,
    durations: *const usize,
    num_durations: usize,
    blank_id: u32,
    out_loss: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let h_tok = require_non_null(token_logits, "token_logits")?;
        let h_dur = require_non_null(duration_logits, "duration_logits")?;
        let loss_ref = require_non_null_mut(out_loss, "out_loss")?;
        if target_lengths.is_null() {
            return Err((
                SYNOP_ERR_NULL_POINTER,
                "null pointer: target_lengths".to_string(),
            ));
        }
        if input_lengths.is_null() {
            return Err((
                SYNOP_ERR_NULL_POINTER,
                "null pointer: input_lengths".to_string(),
            ));
        }
        if durations.is_null() {
            return Err((
                SYNOP_ERR_NULL_POINTER,
                "null pointer: durations".to_string(),
            ));
        }
        if batch_size == 0 {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                "tdt_transducer_forward_loss requires batch_size > 0".to_string(),
            ));
        }
        if num_durations == 0 {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                "tdt_transducer_forward_loss requires num_durations > 0".to_string(),
            ));
        }

        let flat_s = require_slice(targets_flat, targets_flat_len, "targets_flat")?;
        let target_lens_s = require_slice(target_lengths, batch_size, "target_lengths")?;
        let input_lens_s = require_slice(input_lengths, batch_size, "input_lengths")?;
        let durations_s = require_slice(durations, num_durations, "durations")?;

        let mut total = 0usize;
        for &l in target_lens_s {
            total = total.checked_add(l).ok_or_else(|| {
                (
                    SYNOP_ERR_INVALID_ARG,
                    "tdt_transducer_forward_loss: target_lengths sum overflow".to_string(),
                )
            })?;
        }
        if total != flat_s.len() {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!(
                    "tdt_transducer_forward_loss: sum(target_lengths)={total} != targets_flat_len={}",
                    flat_s.len()
                ),
            ));
        }

        let mut targets = Vec::with_capacity(batch_size);
        let mut offset = 0usize;
        for &l in target_lens_s {
            targets.push(flat_s[offset..offset + l].to_vec());
            offset += l;
        }

        let ctx = cpu_ctx()?;
        let loss = rust_tdt_transducer_forward_loss(
            &ctx,
            h_tok.as_dense(),
            h_dur.as_dense(),
            &targets,
            input_lens_s,
            durations_s,
            blank_id,
        )
        .map_err(map_compute_err)?;
        *loss_ref = loss;
        Ok(())
    })
}

/// Single-utterance Token-and-Duration Transducer (TDT) greedy decoding with multi-frame skipping.
///
/// Always writes emitted count to `*out_len` and (if non-null) skipped frame count to
/// `*out_frames_skipped_or_null`. Copies emitted token IDs into `out_tokens[0..out_cap]` and
/// (if non-null) frame timestamps into `out_timestamps_or_null[0..out_cap]`. If `out_cap` is
/// smaller than the emitted count, writes `*out_len` and returns `SYNOP_ERR_INVALID_ARG`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_tdt_greedy_decode(
    token_logits: *const SynopTensorHandle,
    duration_logits: *const SynopTensorHandle,
    durations: *const usize,
    num_durations: usize,
    blank_id: u32,
    max_symbols_per_step: usize,
    out_tokens: *mut u32,
    out_timestamps_or_null: *mut usize,
    out_cap: usize,
    out_len: *mut usize,
    out_frames_skipped_or_null: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h_tok = require_non_null(token_logits, "token_logits")?;
        let h_dur = require_non_null(duration_logits, "duration_logits")?;
        let out_len_ref = require_non_null_mut(out_len, "out_len")?;
        if durations.is_null() {
            return Err((
                SYNOP_ERR_NULL_POINTER,
                "null pointer: durations".to_string(),
            ));
        }
        if out_cap > 0 && out_tokens.is_null() {
            return Err((
                SYNOP_ERR_NULL_POINTER,
                "null pointer: out_tokens".to_string(),
            ));
        }
        if num_durations == 0 {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                "tdt_greedy_decode requires num_durations > 0".to_string(),
            ));
        }
        let durations_s = require_slice(durations, num_durations, "durations")?;
        let ctx = cpu_ctx()?;
        let (tokens, timestamps, frames_skipped) = rust_tdt_greedy_decode(
            &ctx,
            h_tok.as_dense(),
            h_dur.as_dense(),
            durations_s,
            blank_id,
            max_symbols_per_step,
        )
        .map_err(map_compute_err)?;

        *out_len_ref = tokens.len();
        if let Some(ofs) = NonNull::new(out_frames_skipped_or_null) {
            // SAFETY: `ofs` is non-null and writable per C API contract.
            unsafe {
                *ofs.as_ptr() = frames_skipped;
            }
        }
        if tokens.is_empty() {
            return Ok(());
        }
        let tok_dst = require_slice_mut(out_tokens, out_cap, "out_tokens")?;
        if out_cap < tokens.len() {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!(
                    "tdt_greedy_decode: out_cap {out_cap} < emitted count {}",
                    tokens.len()
                ),
            ));
        }
        tok_dst[..tokens.len()].copy_from_slice(&tokens);
        if !out_timestamps_or_null.is_null() {
            let ts_dst = require_slice_mut(out_timestamps_or_null, out_cap, "out_timestamps_or_null")?;
            ts_dst[..timestamps.len()].copy_from_slice(&timestamps);
        }
        Ok(())
    })
}

/// Orthonormal Type-II DCT action-chunk encoder along horizon axis `H` of `[B, H, A]` F32 actions.
///
/// Writes quantized I32 tokens `[B, H, A]` to `*out_tokens_i32` and optional exact F32 DCT-II
/// coefficients `[B, H, A]` to `*out_coeffs_f32_or_null`.
#[no_mangle]
pub extern "C" fn synop_fast_dct_action_encode(
    actions: *const SynopTensorHandle,
    scale: f32,
    out_tokens_i32: *mut *mut SynopTensorHandle,
    out_coeffs_f32_or_null: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let ha = require_non_null(actions, "actions")?;
        let tok_slot = require_non_null_mut(out_tokens_i32, "out_tokens_i32")?;
        if !scale.is_finite() {
            return Err((
                SYNOP_ERR_NON_FINITE,
                format!("fast_dct_action_encode: non-finite scale {scale}"),
            ));
        }
        if scale <= 0.0 {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("fast_dct_action_encode: scale must be > 0, got {scale}"),
            ));
        }
        let ctx = cpu_ctx()?;
        let (tokens_i32, coeffs_f32) =
            rust_fast_dct_action_encode(&ctx, ha.as_dense(), scale).map_err(map_compute_err)?;
        *tok_slot = SynopTensorHandle::into_raw(tokens_i32);
        write_optional_tensor(out_coeffs_f32_or_null, coeffs_f32);
        Ok(())
    })
}

/// Dequantization + orthonormal Type-III IDCT action-chunk decoder along horizon axis `H`.
///
/// Accepts dense 3D `[B, H, A]` I32 or F32 `tokens` and writes reconstructed `[B, H, A]` F32
/// actions to `*out_actions`.
#[no_mangle]
pub extern "C" fn synop_fast_dct_action_decode(
    tokens: *const SynopTensorHandle,
    scale: f32,
    out_actions: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let ht = require_non_null(tokens, "tokens")?;
        let out_slot = require_non_null_mut(out_actions, "out_actions")?;
        if !scale.is_finite() {
            return Err((
                SYNOP_ERR_NON_FINITE,
                format!("fast_dct_action_decode: non-finite scale {scale}"),
            ));
        }
        if scale <= 0.0 {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("fast_dct_action_decode: scale must be > 0, got {scale}"),
            ));
        }
        let ctx = cpu_ctx()?;
        let actions =
            rust_fast_dct_action_decode(&ctx, ht.as_dense(), scale).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(actions);
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compute::{synop_compute_sdpa, synop_compute_tensor_copy_i32};
    use crate::firewall::SYNOP_OK;
    use crate::{synop_tensor_copy_f32, synop_tensor_free, synop_tensor_from_f32_finite};
    use core::ptr;

    fn pseudo_vec(len: usize, seed: u64) -> Vec<f32> {
        let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((s >> 33) as f32) / ((1u64 << 31) as f32);
            out.push((u - 0.5) * 2.0);
        }
        out
    }

    fn make_f32(data: &[f32], dims: &[i64]) -> *mut SynopTensorHandle {
        let mut h: *mut SynopTensorHandle = ptr::null_mut();
        assert_eq!(
            synop_tensor_from_f32_finite(
                data.as_ptr(),
                data.len(),
                dims.as_ptr(),
                dims.len(),
                &mut h,
            ),
            SYNOP_OK
        );
        h
    }

    fn read_f32(h: *const SynopTensorHandle, n: usize) -> Vec<f32> {
        let mut buf = vec![0.0f32; n];
        assert_eq!(synop_tensor_copy_f32(h, buf.as_mut_ptr(), n), SYNOP_OK);
        buf
    }

    #[test]
    fn multimodal_frontier_null_and_invalid_guards() {
        let mut out: *mut SynopTensorHandle = ptr::null_mut();
        let mut density = 0.0f32;
        assert_eq!(
            synop_radial_spatiotemporal_attn(
                ptr::null(),
                ptr::null(),
                ptr::null(),
                2,
                4,
                2,
                0,
                &mut out,
                &mut density,
            ),
            SYNOP_ERR_NULL_POINTER
        );
        assert_eq!(
            synop_svg2_semantic_block_sparse_attn(
                ptr::null(),
                ptr::null(),
                ptr::null(),
                2,
                1,
                2,
                0,
                &mut out,
                &mut density,
            ),
            SYNOP_ERR_NULL_POINTER
        );
        assert_eq!(
            synop_sage_smooth_quant_attn(ptr::null(), ptr::null(), ptr::null(), 4, 0, &mut out),
            SYNOP_ERR_NULL_POINTER
        );

        let dummy = make_f32(&[1.0f32, 2.0], &[2]);
        let durs = [0usize, 1, 2];
        let mut loss = 0.0f32;
        let t_lens = [1usize];
        let in_lens = [2usize];
        let t_flat = [1u32];
        assert_eq!(
            synop_tdt_transducer_forward_loss(
                ptr::null(),
                dummy,
                t_flat.as_ptr(),
                1,
                t_lens.as_ptr(),
                in_lens.as_ptr(),
                1,
                durs.as_ptr(),
                3,
                0,
                &mut loss,
            ),
            SYNOP_ERR_NULL_POINTER
        );
        assert_eq!(
            synop_tdt_transducer_forward_loss(
                dummy,
                dummy,
                t_flat.as_ptr(),
                1,
                ptr::null(),
                in_lens.as_ptr(),
                1,
                durs.as_ptr(),
                3,
                0,
                &mut loss,
            ),
            SYNOP_ERR_NULL_POINTER
        );
        assert_eq!(
            synop_tdt_transducer_forward_loss(
                dummy,
                dummy,
                t_flat.as_ptr(),
                1,
                t_lens.as_ptr(),
                in_lens.as_ptr(),
                0,
                durs.as_ptr(),
                3,
                0,
                &mut loss,
            ),
            SYNOP_ERR_INVALID_ARG
        );

        let mut dec_len = 0usize;
        assert_eq!(
            synop_tdt_greedy_decode(
                dummy,
                dummy,
                durs.as_ptr(),
                3,
                0,
                2,
                ptr::null_mut(),
                ptr::null_mut(),
                8,
                &mut dec_len,
                ptr::null_mut(),
            ),
            SYNOP_ERR_NULL_POINTER
        );
        assert_eq!(
            synop_fast_dct_action_encode(ptr::null(), 10.0, &mut out, ptr::null_mut()),
            SYNOP_ERR_NULL_POINTER
        );
        assert_eq!(
            synop_fast_dct_action_encode(dummy, f32::NAN, &mut out, ptr::null_mut()),
            SYNOP_ERR_NON_FINITE
        );
        assert_eq!(
            synop_fast_dct_action_encode(dummy, 0.0, &mut out, ptr::null_mut()),
            SYNOP_ERR_INVALID_ARG
        );
        assert_eq!(
            synop_fast_dct_action_decode(ptr::null(), 10.0, &mut out),
            SYNOP_ERR_NULL_POINTER
        );
        assert_eq!(
            synop_fast_dct_action_decode(dummy, -1.0, &mut out),
            SYNOP_ERR_INVALID_ARG
        );
        synop_tensor_free(dummy);
    }

    #[test]
    fn radial_svg2_and_sage_attention_numerical_correctness() {
        let (b, h_q, h_kv, frames, sp, d) = (1usize, 4, 2, 4, 4, 8);
        let n = frames * sp;
        let qv = pseudo_vec(b * h_q * n * d, 11);
        let kv = pseudo_vec(b * h_kv * n * d, 22);
        let vv = pseudo_vec(b * h_kv * n * d, 33);
        let q = make_f32(&qv, &[b as i64, h_q as i64, n as i64, d as i64]);
        let k = make_f32(&kv, &[b as i64, h_kv as i64, n as i64, d as i64]);
        let v = make_f32(&vv, &[b as i64, h_kv as i64, n as i64, d as i64]);

        let mut sdpa_o: *mut SynopTensorHandle = ptr::null_mut();
        assert_eq!(synop_compute_sdpa(q, k, v, false, &mut sdpa_o, ptr::null_mut()), SYNOP_OK);
        let sdpa_v = read_f32(sdpa_o, b * h_q * n * d);

        // 1. Radial: dense single-frame match & multi-frame sparse
        let mut rad_dense: *mut SynopTensorHandle = ptr::null_mut();
        let mut dens = 0.0f32;
        assert_eq!(
            synop_radial_spatiotemporal_attn(q, k, v, 1, n, n, 0, &mut rad_dense, &mut dens),
            SYNOP_OK
        );
        assert!((dens - 1.0).abs() < 1e-6);
        let rad_dense_v = read_f32(rad_dense, b * h_q * n * d);
        for (a, b_val) in rad_dense_v.iter().zip(sdpa_v.iter()) {
            assert!((a - b_val).abs() < 1e-5);
        }

        let mut rad_sparse: *mut SynopTensorHandle = ptr::null_mut();
        let mut dens_sp = 0.0f32;
        assert_eq!(
            synop_radial_spatiotemporal_attn(
                q,
                k,
                v,
                frames,
                sp,
                2,
                1,
                &mut rad_sparse,
                &mut dens_sp,
            ),
            SYNOP_OK
        );
        assert!(dens_sp > 0.0 && dens_sp < 1.0);
        assert!(read_f32(rad_sparse, b * h_q * n * d).iter().all(|x| x.is_finite()));

        // 2. SVG2: exact dense match when top_k_clusters == num_clusters
        let mut svg_dense: *mut SynopTensorHandle = ptr::null_mut();
        let mut svg_dens = 0.0f32;
        assert_eq!(
            synop_svg2_semantic_block_sparse_attn(q, k, v, 4, 4, 3, 0, &mut svg_dense, &mut svg_dens),
            SYNOP_OK
        );
        assert!((svg_dens - 1.0).abs() < 1e-6);
        let svg_v = read_f32(svg_dense, b * h_q * n * d);
        for (a, b_val) in svg_v.iter().zip(sdpa_v.iter()) {
            assert!((a - b_val).abs() < 1e-5);
        }

        // 3. SageAttention: close to dense SDPA despite INT8 quantization
        let mut sage_o: *mut SynopTensorHandle = ptr::null_mut();
        assert_eq!(synop_sage_smooth_quant_attn(q, k, v, 4, 0, &mut sage_o), SYNOP_OK);
        let sage_v = read_f32(sage_o, b * h_q * n * d);
        let max_err = sage_v
            .iter()
            .zip(sdpa_v.iter())
            .map(|(a, b_val)| (a - b_val).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 0.05, "sage max_err={max_err}");

        for h in [q, k, v, sdpa_o, rad_dense, rad_sparse, svg_dense, sage_o] {
            synop_tensor_free(h);
        }
    }

    #[test]
    fn tdt_loss_decode_and_fast_dct_roundtrip() {
        // TDT loss: B=1, T=4, U+1=3, V=4, D_dur=3 ([0, 1, 2])
        let tok_data = vec![0.1f32; 4 * 3 * 4];
        let dur_data = vec![0.2f32; 4 * 3 * 3];
        let tok_h = make_f32(&tok_data, &[1, 4, 3, 4]);
        let dur_h = make_f32(&dur_data, &[1, 4, 3, 3]);
        let targets_flat = [1u32, 2u32];
        let target_lens = [2usize];
        let input_lens = [4usize];
        let durs = [0usize, 1, 2];
        let mut loss = 0.0f32;
        assert_eq!(
            synop_tdt_transducer_forward_loss(
                tok_h,
                dur_h,
                targets_flat.as_ptr(),
                targets_flat.len(),
                target_lens.as_ptr(),
                input_lens.as_ptr(),
                1,
                durs.as_ptr(),
                durs.len(),
                0,
                &mut loss,
            ),
            SYNOP_OK
        );
        assert!(loss.is_finite() && loss > 0.0);

        // TDT greedy decode: 4 frames, frame 0 emits token 2 with dur=2 (skips frame 1),
        // frame 2 emits blank (0) with dur=2 (skips frame 3) -> 1 emitted token, 2 skipped frames.
        let mut dec_tok = vec![-10.0f32; 4 * 4];
        let mut dec_dur = vec![-10.0f32; 4 * 3];
        dec_tok[0 * 4 + 2] = 10.0;
        dec_dur[0 * 3 + 2] = 10.0; // dur=2
        dec_tok[2 * 4 + 0] = 10.0; // blank
        dec_dur[2 * 3 + 2] = 10.0; // dur=2
        let dec_tok_h = make_f32(&dec_tok, &[4, 4]);
        let dec_dur_h = make_f32(&dec_dur, &[4, 3]);

        let mut out_toks = [0u32; 8];
        let mut out_ts = [0usize; 8];
        let mut out_len = 0usize;
        let mut skipped = 0usize;
        assert_eq!(
            synop_tdt_greedy_decode(
                dec_tok_h,
                dec_dur_h,
                durs.as_ptr(),
                durs.len(),
                0,
                4,
                out_toks.as_mut_ptr(),
                out_ts.as_mut_ptr(),
                out_toks.len(),
                &mut out_len,
                &mut skipped,
            ),
            SYNOP_OK
        );
        assert_eq!(out_len, 1);
        assert_eq!(out_toks[0], 2);
        assert_eq!(out_ts[0], 0);
        assert_eq!(skipped, 2);

        // FAST DCT action encode/decode round-trip
        let act_data = pseudo_vec(2 * 8 * 4, 77);
        let act_h = make_f32(&act_data, &[2, 8, 4]);
        let mut toks_i32_h: *mut SynopTensorHandle = ptr::null_mut();
        let mut coeffs_f32_h: *mut SynopTensorHandle = ptr::null_mut();
        assert_eq!(
            synop_fast_dct_action_encode(act_h, 100.0, &mut toks_i32_h, &mut coeffs_f32_h),
            SYNOP_OK
        );
        let mut i32_buf = vec![0i32; 2 * 8 * 4];
        assert_eq!(
            synop_compute_tensor_copy_i32(toks_i32_h, i32_buf.as_mut_ptr(), i32_buf.len()),
            SYNOP_OK
        );

        let mut rec_exact_h: *mut SynopTensorHandle = ptr::null_mut();
        let mut rec_quant_h: *mut SynopTensorHandle = ptr::null_mut();
        assert_eq!(synop_fast_dct_action_decode(coeffs_f32_h, 1.0, &mut rec_exact_h), SYNOP_OK);
        assert_eq!(synop_fast_dct_action_decode(toks_i32_h, 100.0, &mut rec_quant_h), SYNOP_OK);

        let rec_exact = read_f32(rec_exact_h, act_data.len());
        let rec_quant = read_f32(rec_quant_h, act_data.len());
        for i in 0..act_data.len() {
            assert!((rec_exact[i] - act_data[i]).abs() < 1e-5);
            assert!((rec_quant[i] - act_data[i]).abs() < 0.02);
        }

        for h in [
            tok_h,
            dur_h,
            dec_tok_h,
            dec_dur_h,
            act_h,
            toks_i32_h,
            coeffs_f32_h,
            rec_exact_h,
            rec_quant_h,
        ] {
            synop_tensor_free(h);
        }
    }
}
