use synop_compute::{
    adaln_rmsnorm as rust_adaln_rmsnorm,
    adaptive_delta_state_update as rust_adaptive_delta_state_update,
    gated_deltaproduct_recurrence as rust_gated_deltaproduct_recurrence,
};

use crate::firewall::{
    SYNOP_ERR_INVALID_ARG, SYNOP_ERR_NON_FINITE, SynopStatus, ffi_guard, map_compute_err,
    require_non_null, require_non_null_mut,
};
use crate::{SynopTensorHandle, cpu_ctx};

// ============================================================================
// 10g. Householder Gated DeltaProduct (GDP), AdaLN-RMSNorm & Adaptive-Delta
// ============================================================================

/// Householder-product Gated DeltaProduct (GDP) recurrence with `n_h >= 1` reflections per token.
///
/// Mutates `state_inout` (`[B, H_v, D_k, D_v]`, F32) in place and writes output
/// `[B, S, H_v, D_v]` (F32) to `*out_tensor`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_compute_gated_deltaproduct_recurrence(
    q: *const SynopTensorHandle,
    k: *const SynopTensorHandle,
    v: *const SynopTensorHandle,
    a: *const SynopTensorHandle,
    b: *const SynopTensorHandle,
    a_log: *const SynopTensorHandle,
    dt_bias: *const SynopTensorHandle,
    allow_neg_eigval: u8,
    state_inout: *mut SynopTensorHandle,
    out_tensor: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let state_const = state_inout as *const SynopTensorHandle;
        if !state_inout.is_null()
            && (state_const == q
                || state_const == k
                || state_const == v
                || state_const == a
                || state_const == b
                || state_const == a_log
                || state_const == dt_bias)
        {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                "gated_deltaproduct_recurrence: state_inout must not alias any input tensor"
                    .to_string(),
            ));
        }
        let hq = require_non_null(q, "q")?;
        let hk = require_non_null(k, "k")?;
        let hv = require_non_null(v, "v")?;
        let ha = require_non_null(a, "a")?;
        let hb = require_non_null(b, "b")?;
        let halog = require_non_null(a_log, "a_log")?;
        let hdt = require_non_null(dt_bias, "dt_bias")?;
        let hstate = require_non_null_mut(state_inout, "state_inout")?;
        let out_slot = require_non_null_mut(out_tensor, "out_tensor")?;
        let ctx = cpu_ctx()?;
        let out = rust_gated_deltaproduct_recurrence(
            &ctx,
            hq.as_dense(),
            hk.as_dense(),
            hv.as_dense(),
            ha.as_dense(),
            hb.as_dense(),
            halog.as_dense(),
            hdt.as_dense(),
            allow_neg_eigval != 0,
            hstate.as_dense_mut(),
        )
        .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// AdaLN-modulated RMSNorm:
/// `y = (x * rsqrt(mean(x^2, -1) + eps) * weight) * (1.0 + scale) + shift`.
#[no_mangle]
pub extern "C" fn synop_compute_adaln_rmsnorm(
    x: *const SynopTensorHandle,
    weight: *const SynopTensorHandle,
    scale: *const SynopTensorHandle,
    shift: *const SynopTensorHandle,
    eps: f32,
    out_tensor: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let hw = require_non_null(weight, "weight")?;
        let hscale = require_non_null(scale, "scale")?;
        let hshift = require_non_null(shift, "shift")?;
        let out_slot = require_non_null_mut(out_tensor, "out_tensor")?;
        if !eps.is_finite() {
            return Err((
                SYNOP_ERR_NON_FINITE,
                format!("adaln_rmsnorm: non-finite eps {eps}"),
            ));
        }
        if eps < 0.0 {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("adaln_rmsnorm: eps must be >= 0, got {eps}"),
            ));
        }
        let ctx = cpu_ctx()?;
        let y = rust_adaln_rmsnorm(
            &ctx,
            hx.as_dense(),
            hw.as_dense(),
            hscale.as_dense(),
            hshift.as_dense(),
            eps,
        )
        .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(y);
        Ok(())
    })
}

/// Adaptive-delta gated state update:
/// `out = state + sigmoid(gate_logits) * softplus(base_alpha_raw) * (proposal - state)`.
#[no_mangle]
pub extern "C" fn synop_compute_adaptive_delta_state_update(
    state: *const SynopTensorHandle,
    proposal: *const SynopTensorHandle,
    gate_logits: *const SynopTensorHandle,
    base_alpha_raw: *const SynopTensorHandle,
    out_tensor: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hs = require_non_null(state, "state")?;
        let hp = require_non_null(proposal, "proposal")?;
        let hg = require_non_null(gate_logits, "gate_logits")?;
        let ha = require_non_null(base_alpha_raw, "base_alpha_raw")?;
        let out_slot = require_non_null_mut(out_tensor, "out_tensor")?;
        let ctx = cpu_ctx()?;
        let y = rust_adaptive_delta_state_update(
            &ctx,
            hs.as_dense(),
            hp.as_dense(),
            hg.as_dense(),
            ha.as_dense(),
        )
        .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(y);
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compute::synop_compute_rmsnorm;
    use crate::firewall::{SYNOP_ERR_NULL_POINTER, SYNOP_OK};
    use crate::{
        synop_tensor_copy_f32, synop_tensor_free, synop_tensor_from_f32_finite,
        synop_tensor_zeros_f32,
    };
    use core::ptr;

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
    fn hybrid_loop_null_and_alias_rejection() {
        let mut out: *mut SynopTensorHandle = ptr::null_mut();
        assert_eq!(
            synop_compute_gated_deltaproduct_recurrence(
                ptr::null(),
                ptr::null(),
                ptr::null(),
                ptr::null(),
                ptr::null(),
                ptr::null(),
                ptr::null(),
                0,
                ptr::null_mut(),
                &mut out,
            ),
            SYNOP_ERR_NULL_POINTER
        );
        assert_eq!(
            synop_compute_adaln_rmsnorm(
                ptr::null(),
                ptr::null(),
                ptr::null(),
                ptr::null(),
                1e-6,
                &mut out,
            ),
            SYNOP_ERR_NULL_POINTER
        );
        assert_eq!(
            synop_compute_adaptive_delta_state_update(
                ptr::null(),
                ptr::null(),
                ptr::null(),
                ptr::null(),
                &mut out,
            ),
            SYNOP_ERR_NULL_POINTER
        );

        let dummy = make_f32(&[1.0f32, 2.0f32], &[2]);
        assert_eq!(
            synop_compute_gated_deltaproduct_recurrence(
                dummy, dummy, dummy, dummy, dummy, dummy, dummy, 0, dummy, &mut out,
            ),
            SYNOP_ERR_INVALID_ARG
        );
        assert_eq!(
            synop_compute_adaln_rmsnorm(dummy, dummy, dummy, dummy, f32::NAN, &mut out),
            SYNOP_ERR_NON_FINITE
        );
        assert_eq!(
            synop_compute_adaln_rmsnorm(dummy, dummy, dummy, dummy, -1e-5, &mut out),
            SYNOP_ERR_INVALID_ARG
        );
        synop_tensor_free(dummy);
    }

    #[test]
    fn gdp_recurrence_nh3_inplace_state_and_eigval_modes() {
        // B=1, S=2, n_h=3, H_k=1, H_v=2, D_k=2, D_v=2
        let (b_sz, s_len, n_h, h_k, h_v, d_k, d_v) = (1i64, 2i64, 3i64, 1i64, 2i64, 2i64, 2i64);
        let q_data: Vec<f32> = (0..(b_sz * s_len * h_k * d_k) as usize)
            .map(|i| 0.25 * (i as f32 + 1.0))
            .collect();
        let k_data: Vec<f32> = (0..(b_sz * s_len * n_h * h_k * d_k) as usize)
            .map(|i| 0.15 * ((i % 7) as f32 - 3.0))
            .collect();
        let v_data: Vec<f32> = (0..(b_sz * s_len * n_h * h_v * d_v) as usize)
            .map(|i| 0.2 * ((i % 5) as f32 - 2.0))
            .collect();
        let a_data = vec![0.1f32, -0.2, 0.3, -0.1];
        let b_data: Vec<f32> = (0..(b_sz * s_len * n_h * h_v) as usize)
            .map(|i| -0.4 + 0.15 * (i as f32))
            .collect();
        let a_log_data = vec![-0.5f32, -0.3];
        let dt_bias_data = vec![0.05f32, -0.05];

        let q = make_f32(&q_data, &[b_sz, s_len, h_k, d_k]);
        let k = make_f32(&k_data, &[b_sz, s_len, n_h, h_k, d_k]);
        let v = make_f32(&v_data, &[b_sz, s_len, n_h, h_v, d_v]);
        let a = make_f32(&a_data, &[b_sz, s_len, h_v]);
        let b = make_f32(&b_data, &[b_sz, s_len, n_h, h_v]);
        let a_log = make_f32(&a_log_data, &[h_v]);
        let dt_bias = make_f32(&dt_bias_data, &[h_v]);

        let state_dims = [b_sz, h_v, d_k, d_v];
        let state_numel = (b_sz * h_v * d_k * d_v) as usize;
        let out_numel = (b_sz * s_len * h_v * d_v) as usize;

        let mut state_pos: *mut SynopTensorHandle = ptr::null_mut();
        let mut state_neg: *mut SynopTensorHandle = ptr::null_mut();
        assert_eq!(
            synop_tensor_zeros_f32(state_dims.as_ptr(), state_dims.len(), &mut state_pos),
            SYNOP_OK
        );
        assert_eq!(
            synop_tensor_zeros_f32(state_dims.as_ptr(), state_dims.len(), &mut state_neg),
            SYNOP_OK
        );

        let mut out_pos: *mut SynopTensorHandle = ptr::null_mut();
        let mut out_neg: *mut SynopTensorHandle = ptr::null_mut();
        assert_eq!(
            synop_compute_gated_deltaproduct_recurrence(
                q,
                k,
                v,
                a,
                b,
                a_log,
                dt_bias,
                0,
                state_pos,
                &mut out_pos,
            ),
            SYNOP_OK
        );
        assert_eq!(
            synop_compute_gated_deltaproduct_recurrence(
                q,
                k,
                v,
                a,
                b,
                a_log,
                dt_bias,
                1,
                state_neg,
                &mut out_neg,
            ),
            SYNOP_OK
        );

        let y_pos = read_f32(out_pos, out_numel);
        let y_neg = read_f32(out_neg, out_numel);
        let s_pos = read_f32(state_pos, state_numel);
        let s_neg = read_f32(state_neg, state_numel);

        assert!(y_pos.iter().all(|x| x.is_finite()));
        assert!(y_neg.iter().all(|x| x.is_finite()));
        assert!(s_pos.iter().any(|&x| x.abs() > 1e-6));
        assert!(s_neg.iter().any(|&x| x.abs() > 1e-6));
        // `allow_neg_eigval = 1` doubles beta and changes the Householder reflection result.
        assert!(
            y_pos
                .iter()
                .zip(y_neg.iter())
                .any(|(p, n)| (p - n).abs() > 1e-5)
        );

        for h in [
            q, k, v, a, b, a_log, dt_bias, state_pos, state_neg, out_pos, out_neg,
        ] {
            synop_tensor_free(h);
        }
    }

    #[test]
    fn adaln_rmsnorm_identity_and_nonzero_modulation() {
        let x = make_f32(&[1.0, -2.0, 3.0, -4.0, 0.5, 1.5, -0.5, 2.5], &[2, 4]);
        let w = make_f32(&[1.0, 0.5, 1.5, 2.0], &[4]);
        let zero4 = make_f32(&[0.0, 0.0, 0.0, 0.0], &[4]);
        let scale = make_f32(&[0.2, -0.1, 0.5, 0.0], &[4]);
        let shift = make_f32(&[0.1, -0.2, 0.3, -0.4], &[4]);

        let mut y_rms: *mut SynopTensorHandle = ptr::null_mut();
        let mut y_id: *mut SynopTensorHandle = ptr::null_mut();
        let mut y_mod: *mut SynopTensorHandle = ptr::null_mut();
        assert_eq!(
            synop_compute_rmsnorm(x, w, 1e-6, &mut y_rms, ptr::null_mut()),
            SYNOP_OK
        );
        assert_eq!(
            synop_compute_adaln_rmsnorm(x, w, zero4, zero4, 1e-6, &mut y_id),
            SYNOP_OK
        );
        assert_eq!(
            synop_compute_adaln_rmsnorm(x, w, scale, shift, 1e-6, &mut y_mod),
            SYNOP_OK
        );

        let v_rms = read_f32(y_rms, 8);
        let v_id = read_f32(y_id, 8);
        let v_mod = read_f32(y_mod, 8);
        let sc = [0.2f32, -0.1, 0.5, 0.0];
        let sh = [0.1f32, -0.2, 0.3, -0.4];

        for i in 0..8 {
            assert!((v_rms[i] - v_id[i]).abs() < 1e-6);
            let expected = v_rms[i] * (1.0 + sc[i % 4]) + sh[i % 4];
            assert!((v_mod[i] - expected).abs() < 1e-5);
        }

        for h in [x, w, zero4, scale, shift, y_rms, y_id, y_mod] {
            synop_tensor_free(h);
        }
    }

    #[test]
    fn adaptive_delta_state_update_exact_formula() {
        let state_v = [1.0f32, -0.5, 2.0, 0.25, -1.0, 0.75];
        let prop_v = [3.0f32, 1.5, -2.0, 2.25, 1.0, -0.25];
        let gate_v = [0.0f32, 1.0]; // [2, 1] broadcast over D=3
        let alpha_v = [0.5f32, -0.25, 1.2]; // [3]

        let s = make_f32(&state_v, &[2, 3]);
        let p = make_f32(&prop_v, &[2, 3]);
        let g = make_f32(&gate_v, &[2, 1]);
        let a = make_f32(&alpha_v, &[3]);
        let mut out: *mut SynopTensorHandle = ptr::null_mut();

        assert_eq!(
            synop_compute_adaptive_delta_state_update(s, p, g, a, &mut out),
            SYNOP_OK
        );
        let y = read_f32(out, 6);
        for (row, &gv) in gate_v.iter().enumerate() {
            let sig = 1.0f32 / (1.0f32 + (-gv).exp());
            for (col, &av) in alpha_v.iter().enumerate() {
                let idx = row * 3 + col;
                let sp = (1.0f32 + av.exp()).ln();
                let expected = state_v[idx] + sig * sp * (prop_v[idx] - state_v[idx]);
                assert!((y[idx] - expected).abs() < 1e-5);
            }
        }

        for h in [s, p, g, a, out] {
            synop_tensor_free(h);
        }
    }
}
