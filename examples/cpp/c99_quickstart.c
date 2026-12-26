/* SynOP Pure C99 Quickstart (zero external libraries beyond libc/libm + libsynop_ffi).
 *
 * Compile & run (strict ISO C99):
 *   CUDA_VISIBLE_DEVICES= gcc -std=c99 -Wall -Wextra -Werror -pedantic \
 *     -Icpp/include -Igenerated/include examples/cpp/c99_quickstart.c \
 *     -Ltarget/release -Wl,-rpath,$PWD/target/release -lsynop_ffi -lm \
 *     -o /tmp/synop_c99_quickstart && /tmp/synop_c99_quickstart
 */

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#include "synop/synop_c.h"
#include "synop/synop_c_compute.h"
#include "synop/synop_c_nn.h"
#include "synop/synop_c_rl.h"
#include "synop/synop_c_serve.h"
#include "synop/synop_c_translate.h"

static void fill_wave(float* dst, size_t len, float seed, float bias, float scale) {
    for (size_t i = 0; i < len; ++i) {
        dst[i] = (float)(sin(((double)(i + 1u)) * 0.37 + (double)seed) * (double)scale + (double)bias);
    }
}

static int fail_status(const char* label, SynopStatus st) {
    size_t len = 0u;
    const char* msg = synop_last_error_utf8(&len);
    fprintf(stderr, "ERROR [%s] status=%u: %.*s\n", label, (unsigned)st, (int)len, msg ? msg : "");
    return 1;
}

#define CHECK_OK(label, expr)          \
    do {                               \
        SynopStatus _st = (expr);      \
        if (_st != SYNOP_OK) {         \
            rc = fail_status((label), _st); \
            goto cleanup;              \
        }                              \
    } while (0)

int main(void) {
    int rc = 0;

    /* All native handles initialized to NULL for deterministic cleanup via `goto cleanup`. */
    SynopTensorHandle* scores = NULL;
    SynopTensorHandle* mask = NULL;
    SynopTensorHandle* masked = NULL;
    SynopTensorHandle* probs = NULL;
    SynopTensorHandle* w = NULL;
    SynopTensorHandle* x = NULL;
    SynopTensorHandle* w_fp8 = NULL;
    SynopTensorHandle* w_scale = NULL;
    SynopTensorHandle* y_fp8 = NULL;
    SynopTensorHandle* gdp_q = NULL;
    SynopTensorHandle* gdp_k = NULL;
    SynopTensorHandle* gdp_v = NULL;
    SynopTensorHandle* gdp_a = NULL;
    SynopTensorHandle* gdp_b = NULL;
    SynopTensorHandle* gdp_alog = NULL;
    SynopTensorHandle* gdp_dt = NULL;
    SynopTensorHandle* gdp_state = NULL;
    SynopTensorHandle* gdp_out = NULL;
    SynopTensorHandle* h_in = NULL;
    SynopTensorHandle* norm_w = NULL;
    SynopTensorHandle* scale_t = NULL;
    SynopTensorHandle* shift_t = NULL;
    SynopTensorHandle* normed = NULL;
    SynopTensorHandle* gate_logits = NULL;
    SynopTensorHandle* base_alpha = NULL;
    SynopTensorHandle* loop_state = NULL;
    char* rule_json = NULL;

    printf(
        "=== SynOP Pure C99 Quickstart (version=%s, abi=0x%08x, coreOps=%u, backends=%zu) ===\n",
        synop_version_utf8(),
        (unsigned)synop_abi_version(),
        (unsigned)synop_core_op_count(),
        synop_target_backends_count()
    );

    /* 1. Causal MaskSafe Softmax */
    {
        const float score_data[9] = {0.5f, 1.2f, -0.3f, 0.1f, 0.8f, 0.4f, -0.2f, 0.3f, 1.5f};
        const int64_t dims3x3[2] = {3, 3};
        float p_vals[9] = {0.0f};
        CHECK_OK("from_f32_finite", synop_tensor_from_f32_finite(score_data, 9u, dims3x3, 2u, &scores));
        CHECK_OK("causal_mask_f32", synop_tensor_causal_mask_f32(3u, &mask));
        CHECK_OK("apply_additive_mask", synop_tensor_apply_additive_mask(scores, mask, &masked));
        CHECK_OK("softmax_mask_safe", synop_tensor_softmax_mask_safe(masked, &probs));
        CHECK_OK("copy_f32(probs)", synop_tensor_copy_f32(probs, p_vals, 9u));
        printf(
            "1. Causal SoftmaxMaskSafe [3x3]: row0=[%.4f, %.4f, %.4f], row1=[%.4f, %.4f, %.4f]\n",
            p_vals[0], p_vals[1], p_vals[2], p_vals[3], p_vals[4], p_vals[5]
        );
    }

    /* 2. Layer 1 FP8 E4M3 Quantization + Scaled Linear */
    {
        float w_data[64];
        float x_data[32];
        const int64_t w_dims[2] = {2, 32};
        const int64_t x_dims[2] = {1, 32};
        float y_vals[2] = {0.0f, 0.0f};
        for (size_t i = 0; i < 64u; ++i) {
            w_data[i] = ((float)((int)(i % 11u) - 5)) * 0.05f;
        }
        for (size_t i = 0; i < 32u; ++i) {
            x_data[i] = ((float)((int)(i % 7u) - 3)) * 0.1f;
        }
        CHECK_OK("from_f32(w)", synop_tensor_from_f32(w_data, 64u, w_dims, 2u, &w));
        CHECK_OK("from_f32(x)", synop_tensor_from_f32(x_data, 32u, x_dims, 2u, &x));
        CHECK_OK("quantize_fp8_e4m3", synop_compute_quantize_fp8_e4m3(w, true, &w_fp8, &w_scale));
        CHECK_OK("fp8_scaled_linear", synop_compute_fp8_scaled_linear(x, w_fp8, w_scale, false, NULL, &y_fp8));
        CHECK_OK("copy_f32(y_fp8)", synop_tensor_copy_f32(y_fp8, y_vals, 2u));
        printf("2. FP8 E4M3 ScaledLinear [1x32 -> 1x2]: [%.5f, %.5f]\n", y_vals[0], y_vals[1]);
    }

    /* 3. Householder Gated DeltaProduct (n_h=3) + AdaLN-RMSNorm + Adaptive-Delta */
    {
        float q_buf[24];   /* [1, 3, 2, 4] */
        float k_buf[72];   /* [1, 3, 3, 2, 4] */
        float v_buf[72];   /* [1, 3, 3, 4, 2] */
        float a_buf[12];   /* [1, 3, 4] */
        float b_buf[36];   /* [1, 3, 3, 4] */
        const float alog_buf[4] = {-2.0f, -1.5f, -2.2f, -1.8f};
        const float dt_buf[4] = {-0.8f, -1.0f, -0.5f, -1.2f};
        const int64_t q_dims[4] = {1, 3, 2, 4};
        const int64_t k_dims[5] = {1, 3, 3, 2, 4};
        const int64_t v_dims[5] = {1, 3, 3, 4, 2};
        const int64_t a_dims[3] = {1, 3, 4};
        const int64_t b_dims[4] = {1, 3, 3, 4};
        const int64_t hv_dims[1] = {4};
        const int64_t st_dims[4] = {1, 4, 4, 2};
        float gdp_vals[24] = {0.0f};

        fill_wave(q_buf, 24u, 1.1f, 0.0f, 0.5f);
        fill_wave(k_buf, 72u, 2.3f, 0.0f, 0.5f);
        fill_wave(v_buf, 72u, 3.7f, 0.0f, 0.5f);
        fill_wave(a_buf, 12u, 4.9f, -2.5f, 0.25f);
        fill_wave(b_buf, 36u, 5.5f, 1.0f, 0.4f);

        CHECK_OK("gdp_q", synop_tensor_from_f32(q_buf, 24u, q_dims, 4u, &gdp_q));
        CHECK_OK("gdp_k", synop_tensor_from_f32(k_buf, 72u, k_dims, 5u, &gdp_k));
        CHECK_OK("gdp_v", synop_tensor_from_f32(v_buf, 72u, v_dims, 5u, &gdp_v));
        CHECK_OK("gdp_a", synop_tensor_from_f32(a_buf, 12u, a_dims, 3u, &gdp_a));
        CHECK_OK("gdp_b", synop_tensor_from_f32(b_buf, 36u, b_dims, 4u, &gdp_b));
        CHECK_OK("gdp_alog", synop_tensor_from_f32(alog_buf, 4u, hv_dims, 1u, &gdp_alog));
        CHECK_OK("gdp_dt", synop_tensor_from_f32(dt_buf, 4u, hv_dims, 1u, &gdp_dt));
        CHECK_OK("gdp_state", synop_tensor_zeros_f32(st_dims, 4u, &gdp_state));
        CHECK_OK(
            "gated_deltaproduct_recurrence",
            synop_compute_gated_deltaproduct_recurrence(
                gdp_q, gdp_k, gdp_v, gdp_a, gdp_b, gdp_alog, gdp_dt, 1u, gdp_state, &gdp_out
            )
        );
        CHECK_OK("copy_f32(gdp_out)", synop_tensor_copy_f32(gdp_out, gdp_vals, 24u));

        const float h_buf[8] = {0.8f, -0.4f, 1.2f, 0.3f, -0.6f, 0.9f, 0.2f, -1.1f};
        const float nw_buf[4] = {1.0f, 1.0f, 1.0f, 1.0f};
        const float sc_buf[4] = {0.15f, -0.10f, 0.20f, 0.05f};
        const float sh_buf[4] = {0.02f, -0.03f, 0.01f, 0.04f};
        const float gl_buf[2] = {0.6f, -0.4f};
        const float al_buf[4] = {0.2f, 0.4f, -0.1f, 0.3f};
        const int64_t dims2x4[2] = {2, 4};
        const int64_t dims4[1] = {4};
        const int64_t dims2x1[2] = {2, 1};
        float loop_vals[8] = {0.0f};

        CHECK_OK("h_in", synop_tensor_from_f32(h_buf, 8u, dims2x4, 2u, &h_in));
        CHECK_OK("norm_w", synop_tensor_from_f32(nw_buf, 4u, dims4, 1u, &norm_w));
        CHECK_OK("scale_t", synop_tensor_from_f32(sc_buf, 4u, dims4, 1u, &scale_t));
        CHECK_OK("shift_t", synop_tensor_from_f32(sh_buf, 4u, dims4, 1u, &shift_t));
        CHECK_OK("adaln_rmsnorm", synop_compute_adaln_rmsnorm(h_in, norm_w, scale_t, shift_t, 1e-6f, &normed));
        CHECK_OK("gate_logits", synop_tensor_from_f32(gl_buf, 2u, dims2x1, 2u, &gate_logits));
        CHECK_OK("base_alpha", synop_tensor_from_f32(al_buf, 4u, dims4, 1u, &base_alpha));
        CHECK_OK(
            "adaptive_delta_state_update",
            synop_compute_adaptive_delta_state_update(h_in, normed, gate_logits, base_alpha, &loop_state)
        );
        CHECK_OK("copy_f32(loop_state)", synop_tensor_copy_f32(loop_state, loop_vals, 8u));
        printf(
            "3. GDP(n_h=3) out[0..2]=[%.4f, %.4f] | AdaLN+AdaptiveDelta[0..4]=[%.4f, %.4f, %.4f, %.4f]\n",
            gdp_vals[0], gdp_vals[1], loop_vals[0], loop_vals[1], loop_vals[2], loop_vals[3]
        );
    }

    /* 4. NAVER DLoop Stage Confidence + LastLoop KV Slots */
    {
        const float dloop_probs[3] = {0.92f, 0.85f, 0.78f};
        float c_sum = 0.0f;
        float c_mean = 0.0f;
        float c_prod = 0.0f;
        size_t slots_per = 0u;
        size_t slots_last = 0u;
        CHECK_OK(
            "dloop(sum)",
            synop_nn_dloop_stage_confidence(dloop_probs, 3u, SYNOP_NN_DLOOP_SUM_LOG_PROB, &c_sum)
        );
        CHECK_OK(
            "dloop(mean)",
            synop_nn_dloop_stage_confidence(dloop_probs, 3u, SYNOP_NN_DLOOP_MEAN_LOG_PROB, &c_mean)
        );
        CHECK_OK(
            "dloop(prod)",
            synop_nn_dloop_stage_confidence(dloop_probs, 3u, SYNOP_NN_DLOOP_PRODUCT_PROB, &c_prod)
        );
        CHECK_OK(
            "kv_slots(per_loop)",
            synop_serve_recurrent_kv_effective_slots(SYNOP_SERVE_RECURRENT_KV_PER_LOOP, 4u, &slots_per)
        );
        CHECK_OK(
            "kv_slots(last_loop)",
            synop_serve_recurrent_kv_effective_slots(SYNOP_SERVE_RECURRENT_KV_LAST_LOOP, 4u, &slots_last)
        );
        printf(
            "4. NAVER DLoop conf(sum=%.4f, mean=%.4f, prod=%.4f) | KV slots PerLoop=%zu -> LastLoop=%zu\n",
            c_sum, c_mean, c_prod, slots_per, slots_last
        );
    }

    /* 5. Calibrated Decision Scoring & System-2 Escalation Gate */
    {
        const double raw_scores[3] = {0.3, 2.4, -0.5};
        double dec_probs[3] = {0.0, 0.0, 0.0};
        SynopServeDecisionSummary dec_summary;
        SynopServeEscalationResult gate_fast;
        const double amb_probs[3] = {0.36, 0.34, 0.30};
        SynopServeEscalationResult gate_esc;

        CHECK_OK(
            "score_decision_candidates",
            synop_serve_score_decision_candidates(raw_scores, 3u, 1.0, NULL, dec_probs, &dec_summary)
        );
        CHECK_OK(
            "evaluate_escalation_gate(fast)",
            synop_serve_evaluate_escalation_gate(dec_probs, 3u, 0.75, 0.25, 0.60, &gate_fast)
        );
        CHECK_OK(
            "evaluate_escalation_gate(ambiguous)",
            synop_serve_evaluate_escalation_gate(amb_probs, 3u, 0.75, 0.25, 0.60, &gate_esc)
        );
        printf(
            "5. Calibrated Decision best=%llu conf=%.4f | fastAccept=%u, ambiguousFastAccept=%u\n",
            (unsigned long long)dec_summary.best_index,
            dec_summary.confidence,
            (unsigned)gate_fast.fast_accepted,
            (unsigned)gate_esc.fast_accepted
        );
    }

    /* 6. Layer 6 RLCD Loss + Elastic Depth Distillation (Ladder k <- k+1) */
    {
        const double cand_logits[3] = {0.6, 1.4, -0.3};
        const double ref_logits[3] = {0.2, 0.5, 0.1};
        double rlcd_probs[3] = {0.0, 0.0, 0.0};
        double rlcd_grads[3] = {0.0, 0.0, 0.0};
        SynopRlCalibratedLossResult rlcd_res;

        const double s_logits[4] = {0.6, 1.1, -0.2, 0.1};
        const double t_logits[4] = {0.4, 1.5, -0.3, 0.0};
        const double a_logits[4] = {0.2, 2.0, -0.4, -0.1};
        double dd_grads[4] = {0.0, 0.0, 0.0, 0.0};
        SynopDepthDistillationResult dd_res;

        CHECK_OK(
            "calibrated_decision_loss",
            synop_rl_calibrated_decision_loss(
                cand_logits, ref_logits, 3u, 1u, SYNOP_RL_SCORING_HYBRID, 0.1, 1.0,
                rlcd_probs, rlcd_grads, &rlcd_res
            )
        );
        CHECK_OK(
            "distill_depth_step",
            synop_distill_depth_step(
                s_logits, t_logits, a_logits, 4u, 1, 1u, 2u, 4u, 1.25,
                SYNOP_DISTILL_MODE_LADDER, SYNOP_DISTILL_DIV_FORWARD_KL,
                1.0, 0.25, 0.05, dd_grads, &dd_res
            )
        );
        printf(
            "6. RLCD loss=%.5f (kl=%.5f) | DepthDistill(1<-2) total=%.5f, selfSpecAccept=%.4f, top1Match=%u\n",
            rlcd_res.total_loss,
            rlcd_res.kl_anchor,
            dd_res.total_loss,
            dd_res.self_spec_accept_prob,
            (unsigned)dd_res.teacher_student_top1_match
        );
    }

    /* 7. SynOP Central Hub Transpiler */
    {
        CHECK_OK(
            "symbol_through_hub_json",
            synop_translate_symbol_through_hub_json("pytorch", "F.silu", "jax_flax_linen", &rule_json)
        );
        printf("7. Central Hub rewrite: %s\n", rule_json);
    }

cleanup:
    synop_string_free(rule_json);
    synop_tensor_free(loop_state);
    synop_tensor_free(base_alpha);
    synop_tensor_free(gate_logits);
    synop_tensor_free(normed);
    synop_tensor_free(shift_t);
    synop_tensor_free(scale_t);
    synop_tensor_free(norm_w);
    synop_tensor_free(h_in);
    synop_tensor_free(gdp_out);
    synop_tensor_free(gdp_state);
    synop_tensor_free(gdp_dt);
    synop_tensor_free(gdp_alog);
    synop_tensor_free(gdp_b);
    synop_tensor_free(gdp_a);
    synop_tensor_free(gdp_v);
    synop_tensor_free(gdp_k);
    synop_tensor_free(gdp_q);
    synop_tensor_free(y_fp8);
    synop_tensor_free(w_scale);
    synop_tensor_free(w_fp8);
    synop_tensor_free(x);
    synop_tensor_free(w);
    synop_tensor_free(probs);
    synop_tensor_free(masked);
    synop_tensor_free(mask);
    synop_tensor_free(scores);
    return rc;
}
