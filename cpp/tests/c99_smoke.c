#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

#include "synop/synop_c.h"

int main(void) {
    /* 1. SSOT ABI metadata */
    assert(synop_abi_version() == SYNOP_SCHEMA_ABI_VERSION);
    assert(synop_core_op_count() == SYNOP_CORE_OP_COUNT);
    assert(strlen(synop_version_utf8()) > 0);
    assert(synop_target_backends_count() >= 4);

    /* 2. Physical NULL rejection at C99 boundary */
    assert(synop_tensor_assert_finite(NULL) == SYNOP_ERR_NULL_POINTER);
    assert(synop_last_error_code() == SYNOP_ERR_NULL_POINTER);
    size_t err_len = 0;
    const char* err_msg = synop_last_error_utf8(&err_len);
    assert(err_msg != NULL && err_len > 0);
    assert(!synop_is_valid_device_addr(0));
    assert(synop_is_valid_device_addr(4096));

    /* 3. Domain scalar & NaN/Inf validation */
    float pos_out = 0.0f;
    assert(synop_validate_positive_f32(1e-5f, &pos_out) == SYNOP_OK);
    assert(synop_validate_positive_f32(0.0f, &pos_out) == SYNOP_ERR_OUT_OF_DOMAIN);
    assert(synop_validate_positive_f32((float)NAN, &pos_out) == SYNOP_ERR_NON_FINITE);
    assert(synop_validate_unit_interval_f32(0.5f, &pos_out) == SYNOP_OK);
    assert(synop_validate_unit_interval_f32(1.5f, &pos_out) == SYNOP_ERR_OUT_OF_DOMAIN);

    /* 4. Tensor finite + MaskSafe causal softmax purification */
    assert(synop_numeric_status_clear() == SYNOP_OK);
    SynopTensorHandle* mask = NULL;
    assert(synop_tensor_causal_mask_f32(3, &mask) == SYNOP_OK);
    assert(mask != NULL);
    assert(synop_tensor_assert_mask_safe(mask) == SYNOP_OK);
    assert(synop_tensor_assert_finite(mask) == SYNOP_ERR_NON_FINITE);

    SynopTensorHandle* probs = NULL;
    assert(synop_tensor_softmax_mask_safe(mask, &probs) == SYNOP_OK);
    assert(synop_tensor_assert_finite(probs) == SYNOP_OK);
    float out_probs[9] = {0};
    assert(synop_tensor_copy_f32(probs, out_probs, 9) == SYNOP_OK);
    assert(fabsf(out_probs[0] - 1.0f) < 1e-5f && out_probs[1] == 0.0f && out_probs[2] == 0.0f);

    synop_tensor_free(probs);
    synop_tensor_free(mask);
    synop_tensor_free(NULL); /* NULL-safe no-op */
    assert(synop_numeric_status_clear() == SYNOP_OK);

    /* 5. Hybrid loop / DLoop / RecurrentKV / Elastic Depth Distillation C99 ABI */
    assert(sizeof(SynopDepthDistillationResult) == 56);
    {
        const float stage_probs[3] = {0.9f, 0.8f, 0.5f};
        float conf = 0.0f;
        assert(synop_nn_dloop_stage_confidence(
                   stage_probs, 3, SYNOP_NN_DLOOP_PRODUCT_PROB, &conf) == SYNOP_OK);
        assert(fabsf(conf - 0.36f) < 1e-5f);
        assert(synop_nn_dloop_stage_confidence(stage_probs, 3, 99u, &conf) ==
               SYNOP_ERR_INVALID_ARG);

        size_t slots = 0;
        assert(synop_serve_recurrent_kv_effective_slots(
                   SYNOP_SERVE_RECURRENT_KV_PER_LOOP, 4, &slots) == SYNOP_OK);
        assert(slots == 4);
        assert(synop_serve_recurrent_kv_effective_slots(
                   SYNOP_SERVE_RECURRENT_KV_LAST_LOOP, 4, &slots) == SYNOP_OK);
        assert(slots == 1);
        assert(synop_serve_recurrent_kv_effective_slots(
                   SYNOP_SERVE_RECURRENT_KV_PER_LOOP, 0, &slots) == SYNOP_ERR_INVALID_ARG);

        const double s_logits[3] = {1.0, -0.5, 0.25};
        const double t_logits[3] = {1.0, -0.5, 0.25};
        double d_student[3] = {0.0, 0.0, 0.0};
        SynopDepthDistillationResult dd_res;
        memset(&dd_res, 0, sizeof(dd_res));
        assert(synop_distill_depth_step(
                   s_logits, t_logits, NULL, 3, -1, 1u, 2u, 4u, 1.0,
                   SYNOP_DISTILL_MODE_LADDER, SYNOP_DISTILL_DIV_FORWARD_KL,
                   1.0, 0.0, 0.0, d_student, &dd_res) == SYNOP_OK);
        assert(fabs(dd_res.kl_loss) < 1e-12);
        assert(fabs(dd_res.self_spec_accept_prob - 1.0) < 1e-12);
        assert(dd_res.teacher_student_top1_match == 1u);
        assert(dd_res.student_depth == 1u && dd_res.teacher_depth == 2u);
    }

    /* 6. Phase 4B-1: Multimodal / Looped Diffusion / Physical AI C99 ABI */
    assert(sizeof(SynopMeanFlowResult) == 64);
    assert(sizeof(SynopShortcutScfmResult) == 48);
    assert(sizeof(SynopGrpoGuardConfig) == 40);
    assert(sizeof(SynopGrpoGuardResult) == 32);
    assert(sizeof(SynopReinFlowConfig) == 56);
    assert(sizeof(SynopReinFlowResult) == 64);
    assert(sizeof(SynopFqlConfig) == 40);
    assert(sizeof(SynopFqlResult) == 64);
    {
        const float prev[6] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
        const float prop[6] = {10.0f, 20.0f, 30.0f, 40.0f, 50.0f, 60.0f};
        float blended[6] = {0};
        assert(synop_rtc_blend_prefix_inpaint(prev, prop, 3, 2, 1, 1, 2.0f, blended, 6) ==
               SYNOP_OK);
        assert(blended[0] == prev[0] && blended[1] == prev[1]);
        assert(blended[4] == prop[4] && blended[5] == prop[5]);

        const char* ref_w[2] = {"hello", "world"};
        const char* hyp_w[2] = {"hello", "synop"};
        double wer_rew = 0.0;
        assert(synop_negative_wer_reward(ref_w, 2, hyp_w, 2, &wer_rew) == SYNOP_OK);
        assert(fabs(wer_rew - (-0.5)) < 1e-12);
    }

    /* 7. CuTe Swizzle, EVT Matmul & SubCubic-LLM (arXiv:2612.40290) C99 ABI */
    assert(sizeof(SynopSubCubicConfig) == 40);
    assert(sizeof(SynopSubCubicPlanResult) == 32);
    {
        size_t swz1 = 0;
        size_t swz2 = 0;
        assert(synop_cute_swizzle_offset(3u, 3u, 3u, 37u, NULL) == SYNOP_ERR_NULL_POINTER);
        assert(synop_cute_swizzle_offset(3u, 3u, 2u, 37u, &swz1) == SYNOP_ERR_INVALID_ARG);
        assert(synop_cute_swizzle_offset(3u, 3u, 3u, 37u, &swz1) == SYNOP_OK);
        assert(synop_cute_swizzle_offset(3u, 3u, 3u, swz1, &swz2) == SYNOP_OK);
        assert(swz2 == 37u);

        SynopSubCubicPlanResult plan;
        memset(&plan, 0, sizeof(plan));
        assert(synop_subcubic_select_plan(512u, 1024u, 512u, NULL, &plan) == SYNOP_OK);
        assert(plan.recursion_mode == 1u);
        assert(plan.sub_gemm_count == 7u);
        assert(plan.k1_kernel_count == 1u);
        assert(plan.k4_kernel_count == 6u);
        assert(fabs(plan.theoretical_flop_ratio - 0.875) < 1e-12);
        assert(plan.preserves_bf16_output == 0u);

        const float a_d[4] = {1.0f, 2.0f, 3.0f, 4.0f};
        const float b_d[4] = {0.5f, -0.5f, 1.0f, 0.25f};
        const float bias_d[2] = {0.1f, -0.2f};
        const int64_t dims2x2[2] = {2, 2};
        const int64_t dims2[1] = {2};
        SynopTensorHandle* ta = NULL;
        SynopTensorHandle* tb = NULL;
        SynopTensorHandle* tbias = NULL;
        SynopTensorHandle* tevt = NULL;
        SynopTensorHandle* tsc = NULL;
        SynopTensorHandle* tfused = NULL;
        assert(synop_tensor_from_f32_finite(a_d, 4u, dims2x2, 2u, &ta) == SYNOP_OK);
        assert(synop_tensor_from_f32_finite(b_d, 4u, dims2x2, 2u, &tb) == SYNOP_OK);
        assert(synop_tensor_from_f32_finite(bias_d, 2u, dims2, 1u, &tbias) == SYNOP_OK);

        assert(synop_evt_matmul(
                   ta, tb, 0u, tbias, NULL, 1.0f, 0.0f, SYNOP_EVT_ACT_RELU, 0u, &tevt) == SYNOP_OK);
        assert(synop_tensor_assert_finite(tevt) == SYNOP_OK);

        SynopSubCubicConfig sc_cfg;
        memset(&sc_cfg, 0, sizeof(sc_cfg));
        sc_cfg.recursion_mode = SYNOP_SUBCUBIC_RECURSION_SW1;
        sc_cfg.precision_mode = SYNOP_SUBCUBIC_PRECISION_FP32;
        sc_cfg.cubic_cutoff_min_dim = 2u;
        sc_cfg.sw2_min_dim = 2048u;
        sc_cfg.seed = 42u;
        sc_cfg.enable_permutation = 1u;

        assert(synop_subcubic_matmul(ta, tb, &sc_cfg, &tsc) == SYNOP_OK);
        assert(synop_tensor_assert_finite(tsc) == SYNOP_OK);

        assert(synop_subcubic_matmul_swiglu_fused(ta, tb, tb, &sc_cfg, &tfused) == SYNOP_OK);
        assert(synop_tensor_assert_finite(tfused) == SYNOP_OK);

        synop_tensor_free(tfused);
        synop_tensor_free(tsc);
        synop_tensor_free(tevt);
        synop_tensor_free(tbias);
        synop_tensor_free(tb);
        synop_tensor_free(ta);

        size_t evict_order[8] = {0};
        size_t evict_len = 0u;
        assert(synop_subcubic_dyadic_eviction_order(8u, evict_order, 8u, &evict_len) == SYNOP_OK);
        assert(evict_len == 8u);
        assert(evict_order[0] == 4u);
    }

    printf("[C99 pedantic smoke] PASS (ABI=0x%08x, ops=%u)\n",
           synop_abi_version(), synop_core_op_count());
    return 0;
}
