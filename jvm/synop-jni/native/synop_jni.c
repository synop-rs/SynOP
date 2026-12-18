/* Strict C99 JNI bridge forwarding rs.synop.jni.SynopJniBridge directly to libsynop_ffi. */
#include <jni.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "synop/synop_c.h"

SYNOP_STATIC_ASSERT(sizeof(jfloat) == sizeof(float), "jfloat must match C float");
SYNOP_STATIC_ASSERT(sizeof(jdouble) == sizeof(double), "jdouble must match C double");

static inline jlong synop_ptr_to_jlong(const SynopTensorHandle *ptr) {
    return (jlong)(uint64_t)(uintptr_t)ptr;
}

static inline SynopTensorHandle *synop_jlong_to_ptr(jlong handle) {
    return (SynopTensorHandle *)(uintptr_t)(uint64_t)handle;
}

static jint synop_write_out_handle(JNIEnv *env, jlongArray out_handle, SynopStatus st, SynopTensorHandle *handle) {
    jlong value = (st == SYNOP_OK) ? synop_ptr_to_jlong(handle) : (jlong)0;
    (*env)->SetLongArrayRegion(env, out_handle, 0, 1, &value);
    return (jint)st;
}

static SynopStatus synop_validate_out_handle_array(JNIEnv *env, jlongArray out_handle) {
    if (out_handle == NULL) {
        return SYNOP_ERR_NULL_POINTER;
    }
    if ((*env)->GetArrayLength(env, out_handle) < 1) {
        return SYNOP_ERR_INVALID_ARG;
    }
    return SYNOP_OK;
}

static SynopStatus synop_get_direct_f32_buffer(
    JNIEnv *env,
    jobject direct_buf,
    jint numel,
    void **out_addr
) {
    if (direct_buf == NULL || out_addr == NULL) {
        return SYNOP_ERR_NULL_POINTER;
    }
    if (numel < 0) {
        return SYNOP_ERR_INVALID_ARG;
    }
    void *addr = (*env)->GetDirectBufferAddress(env, direct_buf);
    jlong byte_cap = (*env)->GetDirectBufferCapacity(env, direct_buf);
    if (addr == NULL || byte_cap < 0) {
        return SYNOP_ERR_INVALID_ARG;
    }
    uint64_t required_bytes = ((uint64_t)(uint32_t)numel) * (uint64_t)sizeof(float);
    if (required_bytes > (uint64_t)byte_cap) {
        return SYNOP_ERR_INVALID_ARG;
    }
    *out_addr = addr;
    return SYNOP_OK;
}

/* =========================================================================
 * Metadata & PanicFirewall
 * ========================================================================= */

JNIEXPORT jstring JNICALL
Java_rs_synop_jni_SynopJniBridge_versionUtf8(JNIEnv *env, jclass cls) {
    (void)cls;
    const char *ver = synop_version_utf8();
    if (ver == NULL) {
        return (*env)->NewStringUTF(env, "");
    }
    return (*env)->NewStringUTF(env, ver);
}

JNIEXPORT jint JNICALL
Java_rs_synop_jni_SynopJniBridge_abiVersion(JNIEnv *env, jclass cls) {
    (void)env;
    (void)cls;
    return (jint)synop_abi_version();
}

JNIEXPORT jint JNICALL
Java_rs_synop_jni_SynopJniBridge_coreOpCount(JNIEnv *env, jclass cls) {
    (void)env;
    (void)cls;
    return (jint)synop_core_op_count();
}

JNIEXPORT jint JNICALL
Java_rs_synop_jni_SynopJniBridge_lastErrorCode(JNIEnv *env, jclass cls) {
    (void)env;
    (void)cls;
    return (jint)synop_last_error_code();
}

JNIEXPORT jstring JNICALL
Java_rs_synop_jni_SynopJniBridge_lastErrorUtf8(JNIEnv *env, jclass cls) {
    (void)cls;
    size_t len = 0;
    const char *msg = synop_last_error_utf8(&len);
    if (msg == NULL || len == 0) {
        return (*env)->NewStringUTF(env, "");
    }
    if (len < 512u) {
        char stack_buf[512];
        memcpy(stack_buf, msg, len);
        stack_buf[len] = '\0';
        return (*env)->NewStringUTF(env, stack_buf);
    }
    char *heap_buf = (char *)malloc(len + 1u);
    if (heap_buf == NULL) {
        return (*env)->NewStringUTF(env, "");
    }
    memcpy(heap_buf, msg, len);
    heap_buf[len] = '\0';
    jstring result = (*env)->NewStringUTF(env, heap_buf);
    free(heap_buf);
    return result;
}

JNIEXPORT void JNICALL
Java_rs_synop_jni_SynopJniBridge_clearLastError(JNIEnv *env, jclass cls) {
    (void)env;
    (void)cls;
    synop_clear_last_error();
}

/* =========================================================================
 * Safety Primitives
 * ========================================================================= */

JNIEXPORT jint JNICALL
Java_rs_synop_jni_SynopJniBridge_validateFiniteF32(JNIEnv *env, jclass cls, jfloat value) {
    (void)env;
    (void)cls;
    float out_val = 0.0f;
    return (jint)synop_validate_finite_f32((float)value, &out_val);
}

JNIEXPORT jint JNICALL
Java_rs_synop_jni_SynopJniBridge_validatePositiveF32(JNIEnv *env, jclass cls, jfloat value) {
    (void)env;
    (void)cls;
    float out_val = 0.0f;
    return (jint)synop_validate_positive_f32((float)value, &out_val);
}

JNIEXPORT jint JNICALL
Java_rs_synop_jni_SynopJniBridge_validateUnitIntervalF32(JNIEnv *env, jclass cls, jfloat value) {
    (void)env;
    (void)cls;
    float out_val = 0.0f;
    return (jint)synop_validate_unit_interval_f32((float)value, &out_val);
}

JNIEXPORT jint JNICALL
Java_rs_synop_jni_SynopJniBridge_validateLogProbF32(JNIEnv *env, jclass cls, jfloat value) {
    (void)env;
    (void)cls;
    float out_val = 0.0f;
    return (jint)synop_validate_log_prob_f32((float)value, &out_val);
}

JNIEXPORT jboolean JNICALL
Java_rs_synop_jni_SynopJniBridge_isValidDeviceAddr(JNIEnv *env, jclass cls, jlong addr) {
    (void)env;
    (void)cls;
    return synop_is_valid_device_addr((uint64_t)addr) ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jint JNICALL
Java_rs_synop_jni_SynopJniBridge_numericStatusClear(JNIEnv *env, jclass cls) {
    (void)env;
    (void)cls;
    return (jint)synop_numeric_status_clear();
}

JNIEXPORT jboolean JNICALL
Java_rs_synop_jni_SynopJniBridge_numericStatusIsClean(JNIEnv *env, jclass cls) {
    (void)env;
    (void)cls;
    SynopNumericStatusInfo info;
    memset(&info, 0, sizeof(info));
    SynopStatus st = synop_numeric_status_snapshot(&info);
    return (st == SYNOP_OK && info.is_clean != 0u) ? JNI_TRUE : JNI_FALSE;
}

/* =========================================================================
 * Zero-Copy DirectByteBuffer Tensor Ops
 * ========================================================================= */

static jint synop_tensor_from_direct_f32_impl(
    JNIEnv *env,
    jobject direct_buf,
    jint numel,
    jlongArray dims,
    jlongArray out_handle,
    bool mask_safe
) {
    SynopStatus out_st = synop_validate_out_handle_array(env, out_handle);
    if (out_st != SYNOP_OK) {
        return (jint)out_st;
    }
    if (dims == NULL) {
        return synop_write_out_handle(env, out_handle, SYNOP_ERR_NULL_POINTER, NULL);
    }

    void *addr = NULL;
    SynopStatus buf_st = synop_get_direct_f32_buffer(env, direct_buf, numel, &addr);
    if (buf_st != SYNOP_OK) {
        return synop_write_out_handle(env, out_handle, buf_st, NULL);
    }

    jsize rank = (*env)->GetArrayLength(env, dims);
    if (rank < 0) {
        return synop_write_out_handle(env, out_handle, SYNOP_ERR_INVALID_ARG, NULL);
    }

    jlong *dims_elems = NULL;
    if (rank > 0) {
        dims_elems = (*env)->GetLongArrayElements(env, dims, NULL);
        if (dims_elems == NULL) {
            return synop_write_out_handle(env, out_handle, SYNOP_ERR_COMPUTE, NULL);
        }
    }

    int64_t stack_dims[16];
    int64_t *dims_i64 = stack_dims;
    bool heap_allocated = false;
    if (rank > 16) {
        dims_i64 = (int64_t *)malloc((size_t)rank * sizeof(int64_t));
        if (dims_i64 == NULL) {
            if (dims_elems != NULL) {
                (*env)->ReleaseLongArrayElements(env, dims, dims_elems, JNI_ABORT);
            }
            return synop_write_out_handle(env, out_handle, SYNOP_ERR_COMPUTE, NULL);
        }
        heap_allocated = true;
    }
    for (jsize i = 0; i < rank; ++i) {
        dims_i64[i] = (int64_t)dims_elems[i];
    }

    if (dims_elems != NULL) {
        (*env)->ReleaseLongArrayElements(env, dims, dims_elems, JNI_ABORT);
    }

    SynopTensorHandle *handle = NULL;
    SynopStatus st = mask_safe
        ? synop_tensor_from_f32_mask_safe(
            (const float *)addr,
            (size_t)numel,
            dims_i64,
            (size_t)rank,
            &handle
        )
        : synop_tensor_from_f32_finite(
            (const float *)addr,
            (size_t)numel,
            dims_i64,
            (size_t)rank,
            &handle
        );

    if (heap_allocated) {
        free(dims_i64);
    }
    return synop_write_out_handle(env, out_handle, st, handle);
}

JNIEXPORT jint JNICALL
Java_rs_synop_jni_SynopJniBridge_tensorFromDirectF32Finite(
    JNIEnv *env,
    jclass cls,
    jobject direct_buf,
    jint numel,
    jlongArray dims,
    jlongArray out_handle
) {
    (void)cls;
    return synop_tensor_from_direct_f32_impl(env, direct_buf, numel, dims, out_handle, false);
}

JNIEXPORT jint JNICALL
Java_rs_synop_jni_SynopJniBridge_tensorFromDirectF32MaskSafe(
    JNIEnv *env,
    jclass cls,
    jobject direct_buf,
    jint numel,
    jlongArray dims,
    jlongArray out_handle
) {
    (void)cls;
    return synop_tensor_from_direct_f32_impl(env, direct_buf, numel, dims, out_handle, true);
}

JNIEXPORT jint JNICALL
Java_rs_synop_jni_SynopJniBridge_tensorCausalMaskF32(
    JNIEnv *env,
    jclass cls,
    jlong seq_len,
    jlongArray out_handle
) {
    (void)cls;
    SynopStatus out_st = synop_validate_out_handle_array(env, out_handle);
    if (out_st != SYNOP_OK) {
        return (jint)out_st;
    }
    if (seq_len < 0) {
        return synop_write_out_handle(env, out_handle, SYNOP_ERR_INVALID_ARG, NULL);
    }
    SynopTensorHandle *handle = NULL;
    SynopStatus st = synop_tensor_causal_mask_f32((size_t)seq_len, &handle);
    return synop_write_out_handle(env, out_handle, st, handle);
}

JNIEXPORT jint JNICALL
Java_rs_synop_jni_SynopJniBridge_tensorApplyAdditiveMask(
    JNIEnv *env,
    jclass cls,
    jlong scores_handle,
    jlong mask_handle,
    jlongArray out_handle
) {
    (void)cls;
    SynopStatus out_st = synop_validate_out_handle_array(env, out_handle);
    if (out_st != SYNOP_OK) {
        return (jint)out_st;
    }
    SynopTensorHandle *handle = NULL;
    SynopStatus st = synop_tensor_apply_additive_mask(
        synop_jlong_to_ptr(scores_handle),
        synop_jlong_to_ptr(mask_handle),
        &handle
    );
    return synop_write_out_handle(env, out_handle, st, handle);
}

JNIEXPORT jint JNICALL
Java_rs_synop_jni_SynopJniBridge_tensorSoftmaxMaskSafe(
    JNIEnv *env,
    jclass cls,
    jlong logits_handle,
    jlongArray out_handle
) {
    (void)cls;
    SynopStatus out_st = synop_validate_out_handle_array(env, out_handle);
    if (out_st != SYNOP_OK) {
        return (jint)out_st;
    }
    SynopTensorHandle *handle = NULL;
    SynopStatus st = synop_tensor_softmax_mask_safe(
        synop_jlong_to_ptr(logits_handle),
        &handle
    );
    return synop_write_out_handle(env, out_handle, st, handle);
}

JNIEXPORT jint JNICALL
Java_rs_synop_jni_SynopJniBridge_tensorLogSoftmaxMaskSafe(
    JNIEnv *env,
    jclass cls,
    jlong logits_handle,
    jlongArray out_handle
) {
    (void)cls;
    SynopStatus out_st = synop_validate_out_handle_array(env, out_handle);
    if (out_st != SYNOP_OK) {
        return (jint)out_st;
    }
    SynopTensorHandle *handle = NULL;
    SynopStatus st = synop_tensor_log_softmax_mask_safe(
        synop_jlong_to_ptr(logits_handle),
        &handle
    );
    return synop_write_out_handle(env, out_handle, st, handle);
}

JNIEXPORT jint JNICALL
Java_rs_synop_jni_SynopJniBridge_tensorAddFinite(
    JNIEnv *env,
    jclass cls,
    jlong a_handle,
    jlong b_handle,
    jlongArray out_handle
) {
    (void)cls;
    SynopStatus out_st = synop_validate_out_handle_array(env, out_handle);
    if (out_st != SYNOP_OK) {
        return (jint)out_st;
    }
    SynopTensorHandle *handle = NULL;
    SynopStatus st = synop_tensor_add_finite(
        synop_jlong_to_ptr(a_handle),
        synop_jlong_to_ptr(b_handle),
        &handle
    );
    return synop_write_out_handle(env, out_handle, st, handle);
}

JNIEXPORT jint JNICALL
Java_rs_synop_jni_SynopJniBridge_tensorMatmul(
    JNIEnv *env,
    jclass cls,
    jlong a_handle,
    jlong b_handle,
    jboolean transpose_b,
    jlongArray out_handle
) {
    (void)cls;
    SynopStatus out_st = synop_validate_out_handle_array(env, out_handle);
    if (out_st != SYNOP_OK) {
        return (jint)out_st;
    }
    SynopTensorHandle *handle = NULL;
    SynopStatus st = synop_tensor_matmul(
        synop_jlong_to_ptr(a_handle),
        synop_jlong_to_ptr(b_handle),
        transpose_b != JNI_FALSE,
        &handle
    );
    return synop_write_out_handle(env, out_handle, st, handle);
}

JNIEXPORT jint JNICALL
Java_rs_synop_jni_SynopJniBridge_tensorCopyToDirectF32(
    JNIEnv *env,
    jclass cls,
    jlong handle,
    jobject direct_buf,
    jint cap
) {
    (void)cls;
    void *addr = NULL;
    SynopStatus buf_st = synop_get_direct_f32_buffer(env, direct_buf, cap, &addr);
    if (buf_st != SYNOP_OK) {
        return (jint)buf_st;
    }
    return (jint)synop_tensor_copy_f32(
        synop_jlong_to_ptr(handle),
        (float *)addr,
        (size_t)cap
    );
}

JNIEXPORT jlong JNICALL
Java_rs_synop_jni_SynopJniBridge_tensorNumel(JNIEnv *env, jclass cls, jlong handle) {
    (void)env;
    (void)cls;
    size_t numel = 0;
    SynopStatus st = synop_tensor_numel(synop_jlong_to_ptr(handle), &numel);
    if (st != SYNOP_OK) {
        return (jlong)-1;
    }
    return (jlong)numel;
}

JNIEXPORT void JNICALL
Java_rs_synop_jni_SynopJniBridge_tensorFree(JNIEnv *env, jclass cls, jlong handle) {
    (void)env;
    (void)cls;
    if (handle != 0) {
        synop_tensor_free(synop_jlong_to_ptr(handle));
    }
}

/* =========================================================================
 * Layer 6 RL
 * ========================================================================= */

JNIEXPORT jint JNICALL
Java_rs_synop_jni_SynopJniBridge_rlGrpoLoss(
    JNIEnv *env,
    jclass cls,
    jfloatArray policy,
    jfloatArray old_probs,
    jfloatArray ref_probs,
    jfloatArray adv,
    jdouble clip_low,
    jdouble clip_high,
    jdouble kl_beta,
    jdoubleArray out5
) {
    (void)cls;
    if (policy == NULL || old_probs == NULL || adv == NULL || out5 == NULL) {
        return (jint)SYNOP_ERR_NULL_POINTER;
    }

    jsize len = (*env)->GetArrayLength(env, policy);
    if (len < 0 ||
        (*env)->GetArrayLength(env, old_probs) != len ||
        (ref_probs != NULL && (*env)->GetArrayLength(env, ref_probs) != len) ||
        (*env)->GetArrayLength(env, adv) != len ||
        (*env)->GetArrayLength(env, out5) < 5) {
        return (jint)SYNOP_ERR_INVALID_ARG;
    }

    jfloat *p_policy = (*env)->GetFloatArrayElements(env, policy, NULL);
    if (p_policy == NULL) {
        return (jint)SYNOP_ERR_COMPUTE;
    }
    jfloat *p_old = (*env)->GetFloatArrayElements(env, old_probs, NULL);
    if (p_old == NULL) {
        (*env)->ReleaseFloatArrayElements(env, policy, p_policy, JNI_ABORT);
        return (jint)SYNOP_ERR_COMPUTE;
    }
    jfloat *p_ref = NULL;
    if (ref_probs != NULL) {
        p_ref = (*env)->GetFloatArrayElements(env, ref_probs, NULL);
        if (p_ref == NULL) {
            (*env)->ReleaseFloatArrayElements(env, old_probs, p_old, JNI_ABORT);
            (*env)->ReleaseFloatArrayElements(env, policy, p_policy, JNI_ABORT);
            return (jint)SYNOP_ERR_COMPUTE;
        }
    }
    jfloat *p_adv = (*env)->GetFloatArrayElements(env, adv, NULL);
    if (p_adv == NULL) {
        if (p_ref != NULL) {
            (*env)->ReleaseFloatArrayElements(env, ref_probs, p_ref, JNI_ABORT);
        }
        (*env)->ReleaseFloatArrayElements(env, old_probs, p_old, JNI_ABORT);
        (*env)->ReleaseFloatArrayElements(env, policy, p_policy, JNI_ABORT);
        return (jint)SYNOP_ERR_COMPUTE;
    }

    SynopGrpoLossResult res;
    memset(&res, 0, sizeof(res));
    SynopStatus st = synop_rl_grpo_loss(
        (const float *)p_policy,
        (const float *)p_old,
        (const float *)p_ref,
        (const float *)p_adv,
        (size_t)len,
        (double)clip_low,
        (double)clip_high,
        (double)kl_beta,
        &res
    );

    (*env)->ReleaseFloatArrayElements(env, adv, p_adv, JNI_ABORT);
    if (p_ref != NULL) {
        (*env)->ReleaseFloatArrayElements(env, ref_probs, p_ref, JNI_ABORT);
    }
    (*env)->ReleaseFloatArrayElements(env, old_probs, p_old, JNI_ABORT);
    (*env)->ReleaseFloatArrayElements(env, policy, p_policy, JNI_ABORT);

    if (st == SYNOP_OK) {
        jdouble out_buf[5];
        out_buf[0] = (jdouble)res.total_loss;
        out_buf[1] = (jdouble)res.policy_loss;
        out_buf[2] = (jdouble)res.kl_loss;
        out_buf[3] = (jdouble)res.clip_fraction;
        out_buf[4] = (jdouble)res.approx_kl;
        (*env)->SetDoubleArrayRegion(env, out5, 0, 5, out_buf);
    }

    return (jint)st;
}

JNIEXPORT jint JNICALL
Java_rs_synop_jni_SynopJniBridge_rlOpdDivergenceLoss(
    JNIEnv *env,
    jclass cls,
    jfloatArray student_log_probs,
    jfloatArray teacher_log_probs,
    jint mode,
    jdoubleArray out_loss
) {
    (void)cls;
    if (student_log_probs == NULL || teacher_log_probs == NULL || out_loss == NULL) {
        return (jint)SYNOP_ERR_NULL_POINTER;
    }

    jsize len = (*env)->GetArrayLength(env, student_log_probs);
    if (len < 0 ||
        mode < 0 ||
        (*env)->GetArrayLength(env, teacher_log_probs) != len ||
        (*env)->GetArrayLength(env, out_loss) < 1) {
        return (jint)SYNOP_ERR_INVALID_ARG;
    }

    jfloat *p_student = (*env)->GetFloatArrayElements(env, student_log_probs, NULL);
    if (p_student == NULL) {
        return (jint)SYNOP_ERR_COMPUTE;
    }
    jfloat *p_teacher = (*env)->GetFloatArrayElements(env, teacher_log_probs, NULL);
    if (p_teacher == NULL) {
        (*env)->ReleaseFloatArrayElements(env, student_log_probs, p_student, JNI_ABORT);
        return (jint)SYNOP_ERR_COMPUTE;
    }

    double loss = 0.0;
    SynopStatus st = synop_rl_opd_divergence_loss(
        (const float *)p_student,
        (const float *)p_teacher,
        (size_t)len,
        (uint32_t)mode,
        &loss
    );

    (*env)->ReleaseFloatArrayElements(env, teacher_log_probs, p_teacher, JNI_ABORT);
    (*env)->ReleaseFloatArrayElements(env, student_log_probs, p_student, JNI_ABORT);

    if (st == SYNOP_OK) {
        jdouble out_val = (jdouble)loss;
        (*env)->SetDoubleArrayRegion(env, out_loss, 0, 1, &out_val);
    }

    return (jint)st;
}

/* =========================================================================
 * Stage 1 Foundation & Layer 0 HAL Introspection
 * ========================================================================= */

JNIEXPORT jint JNICALL
Java_rs_synop_jni_SynopJniBridge_dtypeCount(JNIEnv *env, jclass cls) {
    (void)env;
    (void)cls;
    return (jint)synop_dtype_count();
}

JNIEXPORT jint JNICALL
Java_rs_synop_jni_SynopJniBridge_quantSchemeCount(JNIEnv *env, jclass cls) {
    (void)env;
    (void)cls;
    return (jint)synop_dtype_quant_scheme_count();
}

JNIEXPORT jint JNICALL
Java_rs_synop_jni_SynopJniBridge_dtypeCodecCatalogCounts(
    JNIEnv *env,
    jclass cls,
    jintArray out
) {
    (void)cls;
    if (out == NULL) {
        return (jint)SYNOP_ERR_NULL_POINTER;
    }
    if ((*env)->GetArrayLength(env, out) < 13) {
        return (jint)SYNOP_ERR_INVALID_ARG;
    }

    SynopDTypeCodecCatalog cat;
    memset(&cat, 0, sizeof(cat));
    SynopStatus st = synop_dtype_codec_catalog(&cat);
    if (st == SYNOP_OK) {
        jint buf[13];
        buf[0] = (jint)cat.complex32_bytes;
        buf[1] = (jint)cat.complex64_bytes;
        buf[2] = (jint)cat.complex128_bytes;
        buf[3] = (jint)cat.complex256_bytes;
        buf[4] = (jint)cat.gguf_q4_0_block_bytes;
        buf[5] = (jint)cat.gguf_q8_0_block_bytes;
        buf[6] = (jint)cat.gguf_q4_k_block_bytes;
        buf[7] = (jint)cat.gguf_q5_k_block_bytes;
        buf[8] = (jint)cat.gguf_q6_k_block_bytes;
        buf[9] = (jint)cat.gguf_iq2_xxs_block_bytes;
        buf[10] = (jint)cat.gguf_iq4_nl_block_bytes;
        buf[11] = (jint)cat.dtype_tag_bytes;
        buf[12] = (jint)cat.storage_format_tag_bytes;
        (*env)->SetIntArrayRegion(env, out, 0, 13, buf);
    }
    return (jint)st;
}

JNIEXPORT jint JNICALL
Java_rs_synop_jni_SynopJniBridge_opSchemaSlotCatalogCounts(
    JNIEnv *env,
    jclass cls,
    jintArray out
) {
    (void)cls;
    if (out == NULL) {
        return (jint)SYNOP_ERR_NULL_POINTER;
    }
    if ((*env)->GetArrayLength(env, out) < 9) {
        return (jint)SYNOP_ERR_INVALID_ARG;
    }

    SynopOpSchemaSlotCatalog cat;
    memset(&cat, 0, sizeof(cat));
    SynopStatus st = synop_opschema_slot_catalog(&cat);
    if (st == SYNOP_OK) {
        jint buf[9];
        buf[0] = (jint)cat.schema_abi_version;
        buf[1] = (jint)cat.core_op_table_len;
        buf[2] = (jint)cat.core_op_slots_len;
        buf[3] = (jint)cat.active_slot_count;
        buf[4] = (jint)cat.path_id_bytes;
        buf[5] = (jint)cat.region_id_bytes;
        buf[6] = (jint)cat.sharding_spec_id_bytes;
        buf[7] = (jint)cat.sym_dim_id_bytes;
        buf[8] = (jint)cat.alias_group_id_bytes;
        (*env)->SetIntArrayRegion(env, out, 0, 9, buf);
    }
    return (jint)st;
}

JNIEXPORT jint JNICALL
Java_rs_synop_jni_SynopJniBridge_halCpuIsaSummary(
    JNIEnv *env,
    jclass cls,
    jintArray out
) {
    (void)cls;
    if (out == NULL) {
        return (jint)SYNOP_ERR_NULL_POINTER;
    }
    if ((*env)->GetArrayLength(env, out) < 4) {
        return (jint)SYNOP_ERR_INVALID_ARG;
    }

    SynopCpuIsaInfo info;
    memset(&info, 0, sizeof(info));
    SynopStatus st = synop_hal_probe_cpu_isa(&info);
    if (st == SYNOP_OK) {
        jint buf[4];
        buf[0] = (jint)info.vector_width_bytes;
        buf[1] = (jint)info.forced_by_env;
        buf[2] = (jint)info.has_fma;
        buf[3] = (jint)info.has_f16c;
        (*env)->SetIntArrayRegion(env, out, 0, 4, buf);
    }
    return (jint)st;
}

JNIEXPORT jint JNICALL
Java_rs_synop_jni_SynopJniBridge_halGpuArchSmVersion(
    JNIEnv *env,
    jclass cls,
    jint sm_code
) {
    (void)env;
    (void)cls;
    if (sm_code < 0) {
        return (jint)-1;
    }
    uint32_t major = (uint32_t)(sm_code / 10);
    uint32_t minor = (uint32_t)(sm_code % 10);
    SynopGpuArchProfileInfo info;
    memset(&info, 0, sizeof(info));
    SynopStatus st = synop_hal_gpu_profile_from_sm(major, minor, &info);
    if (st != SYNOP_OK) {
        return (jint)-1;
    }
    return (jint)info.sm_arch;
}

JNIEXPORT jint JNICALL
Java_rs_synop_jni_SynopJniBridge_halAbiCatalogCounts(
    JNIEnv *env,
    jclass cls,
    jintArray out
) {
    (void)cls;
    if (out == NULL) {
        return (jint)SYNOP_ERR_NULL_POINTER;
    }
    if ((*env)->GetArrayLength(env, out) < 14) {
        return (jint)SYNOP_ERR_INVALID_ARG;
    }

    SynopHalAbiCatalog cat;
    memset(&cat, 0, sizeof(cat));
    SynopStatus st = synop_hal_abi_catalog(&cat);
    if (st == SYNOP_OK) {
        jint buf[14];
        buf[0] = (jint)cat.pjrt_buffer_type_f32;
        buf[1] = (jint)cat.pjrt_buffer_type_f16;
        buf[2] = (jint)cat.pjrt_buffer_type_bf16;
        buf[3] = (jint)cat.pjrt_buffer_type_u8;
        buf[4] = (jint)cat.pjrt_host_semantics_immutable;
        buf[5] = (jint)cat.cuda_vtable_bytes;
        buf[6] = (jint)cat.cublaslt_vtable_bytes;
        buf[7] = (jint)cat.cufft_vtable_bytes;
        buf[8] = (jint)cat.hip_vtable_bytes;
        buf[9] = (jint)cat.metal_vtable_bytes;
        buf[10] = (jint)cat.vulkan_vtable_bytes;
        buf[11] = (jint)cat.pjrt_vtable_bytes;
        buf[12] = (jint)cat.simd_vtable_bytes;
        buf[13] = (jint)cat.pub_use_symbol_count;
        (*env)->SetIntArrayRegion(env, out, 0, 14, buf);
    }
    return (jint)st;
}

/* =========================================================================
 * Stage 2 Mobile-Critical Layer 1-2 Compute, Dist, Graph, Linalg & I/O
 * ========================================================================= */

JNIEXPORT jint JNICALL
Java_rs_synop_jni_SynopJniBridge_computeRmsNorm(
    JNIEnv *env,
    jclass cls,
    jlong x_handle,
    jlong weight_handle,
    jfloat eps,
    jlongArray out_handle
) {
    (void)cls;
    SynopStatus out_st = synop_validate_out_handle_array(env, out_handle);
    if (out_st != SYNOP_OK) {
        return (jint)out_st;
    }
    SynopTensorHandle *y = NULL;
    SynopStatus st = synop_compute_rmsnorm(
        synop_jlong_to_ptr(x_handle),
        synop_jlong_to_ptr(weight_handle),
        (float)eps,
        &y,
        NULL
    );
    return synop_write_out_handle(env, out_handle, st, y);
}

JNIEXPORT jint JNICALL
Java_rs_synop_jni_SynopJniBridge_computeSilu(
    JNIEnv *env,
    jclass cls,
    jlong x_handle,
    jlongArray out_handle
) {
    (void)cls;
    SynopStatus out_st = synop_validate_out_handle_array(env, out_handle);
    if (out_st != SYNOP_OK) {
        return (jint)out_st;
    }
    SynopTensorHandle *out = NULL;
    SynopStatus st = synop_compute_activation(
        synop_jlong_to_ptr(x_handle),
        SYNOP_ACT_SILU,
        0.0f,
        0.0f,
        &out
    );
    return synop_write_out_handle(env, out_handle, st, out);
}

JNIEXPORT jint JNICALL
Java_rs_synop_jni_SynopJniBridge_computeGelu(
    JNIEnv *env,
    jclass cls,
    jlong x_handle,
    jlongArray out_handle
) {
    (void)cls;
    SynopStatus out_st = synop_validate_out_handle_array(env, out_handle);
    if (out_st != SYNOP_OK) {
        return (jint)out_st;
    }
    SynopTensorHandle *out = NULL;
    SynopStatus st = synop_compute_activation(
        synop_jlong_to_ptr(x_handle),
        SYNOP_ACT_GELU,
        0.0f,
        0.0f,
        &out
    );
    return synop_write_out_handle(env, out_handle, st, out);
}

JNIEXPORT jstring JNICALL
Java_rs_synop_jni_SynopJniBridge_computeFlashAttnResolveVersion(
    JNIEnv *env,
    jclass cls,
    jint sm_major,
    jint sm_minor,
    jstring requested
) {
    (void)cls;
    if (sm_major < 0 || sm_minor < 0) {
        return (*env)->NewStringUTF(env, "");
    }
    const char *req_cstr = NULL;
    if (requested != NULL) {
        req_cstr = (*env)->GetStringUTFChars(env, requested, NULL);
        if (req_cstr == NULL) {
            return (*env)->NewStringUTF(env, "");
        }
    }
    char out_buf[64];
    memset(out_buf, 0, sizeof(out_buf));
    size_t out_len = 0;
    SynopStatus st = synop_compute_resolve_flash_attn_version(
        (uint32_t)sm_major,
        (uint32_t)sm_minor,
        req_cstr,
        out_buf,
        sizeof(out_buf),
        &out_len
    );
    if (req_cstr != NULL) {
        (*env)->ReleaseStringUTFChars(env, requested, req_cstr);
    }
    if (st != SYNOP_OK) {
        return (*env)->NewStringUTF(env, "");
    }
    out_buf[sizeof(out_buf) - 1u] = '\0';
    return (*env)->NewStringUTF(env, out_buf);
}

JNIEXPORT jint JNICALL
Java_rs_synop_jni_SynopJniBridge_computeKernelCatalogCounts(
    JNIEnv *env,
    jclass cls,
    jintArray out
) {
    (void)cls;
    if (out == NULL) {
        return (jint)SYNOP_ERR_NULL_POINTER;
    }
    if ((*env)->GetArrayLength(env, out) < 12) {
        return (jint)SYNOP_ERR_INVALID_ARG;
    }
    SynopComputeKernelCatalog cat;
    memset(&cat, 0, sizeof(cat));
    SynopStatus st = synop_compute_kernel_catalog(&cat);
    if (st == SYNOP_OK) {
        jint buf[12];
        buf[0] = (jint)cat.pub_use_symbol_count;
        buf[1] = (jint)cat.flash_attn_cuda_src_bytes;
        buf[2] = (jint)cat.audio_vision_3d_cuda_src_bytes;
        buf[3] = (jint)cat.dense_tensor_bytes;
        buf[4] = (jint)cat.quantized_q4_0_bytes;
        buf[5] = (jint)cat.generator_bytes;
        buf[6] = (jint)cat.generator_state_bytes;
        buf[7] = (jint)cat.broadcast_plan_bytes;
        buf[8] = (jint)cat.numeric_status_bytes;
        buf[9] = (jint)cat.typed_tensor_finite_bytes;
        buf[10] = (jint)cat.typed_tensor_mask_safe_bytes;
        buf[11] = (jint)cat.caching_allocator_bytes;
        (*env)->SetIntArrayRegion(env, out, 0, 12, buf);
    }
    return (jint)st;
}

JNIEXPORT jint JNICALL
Java_rs_synop_jni_SynopJniBridge_distCatalogCounts(
    JNIEnv *env,
    jclass cls,
    jintArray out
) {
    (void)cls;
    if (out == NULL) {
        return (jint)SYNOP_ERR_NULL_POINTER;
    }
    if ((*env)->GetArrayLength(env, out) < 7) {
        return (jint)SYNOP_ERR_INVALID_ARG;
    }
    SynopDistRuntimeCatalog cat;
    memset(&cat, 0, sizeof(cat));
    SynopStatus st = synop_dist_runtime_catalog(&cat);
    if (st == SYNOP_OK) {
        jint buf[7];
        buf[0] = (jint)cat.pub_use_symbol_count;
        buf[1] = (jint)cat.nccl_split_nocolor;
        buf[2] = (jint)cat.nccl_unique_id_bytes;
        buf[3] = (jint)cat.nccl_vtable_bytes;
        buf[4] = (jint)cat.reduce_op_count;
        buf[5] = (jint)cat.parallelism_mode_count;
        buf[6] = (jint)cat.nccl_available;
        (*env)->SetIntArrayRegion(env, out, 0, 7, buf);
    }
    return (jint)st;
}

JNIEXPORT jint JNICALL
Java_rs_synop_jni_SynopJniBridge_graphCatalogCounts(
    JNIEnv *env,
    jclass cls,
    jintArray out
) {
    (void)cls;
    if (out == NULL) {
        return (jint)SYNOP_ERR_NULL_POINTER;
    }
    if ((*env)->GetArrayLength(env, out) < 7) {
        return (jint)SYNOP_ERR_INVALID_ARG;
    }
    SynopGraphCompilerCatalog cat;
    memset(&cat, 0, sizeof(cat));
    SynopStatus st = synop_graph_compiler_catalog(&cat);
    if (st == SYNOP_OK) {
        jint buf[7];
        buf[0] = (jint)cat.pub_use_symbol_count;
        buf[1] = (jint)cat.cached_cpu_jit_kernels;
        buf[2] = (jint)cat.codegen_target_count;
        buf[3] = (jint)cat.attention_mask_count;
        buf[4] = (jint)cat.jit_tier_count;
        buf[5] = (jint)cat.host_supports_native_jit;
        buf[6] = (jint)cat.cuda_supports_graph_capture;
        (*env)->SetIntArrayRegion(env, out, 0, 7, buf);
    }
    return (jint)st;
}

JNIEXPORT jint JNICALL
Java_rs_synop_jni_SynopJniBridge_tensorCatalogCounts(
    JNIEnv *env,
    jclass cls,
    jintArray out
) {
    (void)cls;
    if (out == NULL) {
        return (jint)SYNOP_ERR_NULL_POINTER;
    }
    if ((*env)->GetArrayLength(env, out) < 7) {
        return (jint)SYNOP_ERR_INVALID_ARG;
    }
    SynopTensorBackendCatalog cat;
    memset(&cat, 0, sizeof(cat));
    SynopStatus st = synop_tensor_backend_catalog(&cat);
    if (st == SYNOP_OK) {
        jint buf[7];
        buf[0] = (jint)cat.cusolver_vtable_bytes;
        buf[1] = (jint)cat.csr_device_buffers_bytes;
        buf[2] = (jint)cat.inline_shape_strides_bytes;
        buf[3] = (jint)cat.tensor_meta_bytes;
        buf[4] = (jint)cat.pub_use_symbol_count;
        buf[5] = (jint)cat.linalg_backends_registered;
        buf[6] = (jint)cat.sparse_spatial_backends_registered;
        (*env)->SetIntArrayRegion(env, out, 0, 7, buf);
    }
    return (jint)st;
}

JNIEXPORT jint JNICALL
Java_rs_synop_jni_SynopJniBridge_ioCatalogCounts(
    JNIEnv *env,
    jclass cls,
    jintArray out
) {
    (void)cls;
    if (out == NULL) {
        return (jint)SYNOP_ERR_NULL_POINTER;
    }
    if ((*env)->GetArrayLength(env, out) < 15) {
        return (jint)SYNOP_ERR_INVALID_ARG;
    }
    SynopIoFormatCatalog cat;
    memset(&cat, 0, sizeof(cat));
    SynopStatus st = synop_io_format_catalog(&cat);
    if (st == SYNOP_OK) {
        jint buf[15];
        buf[0] = (jint)cat.ggml_type_f32;
        buf[1] = (jint)cat.ggml_type_f16;
        buf[2] = (jint)cat.ggml_type_bf16;
        buf[3] = (jint)cat.ggml_type_q4_0;
        buf[4] = (jint)cat.ggml_type_q8_0;
        buf[5] = (jint)cat.ggml_type_q4_k;
        buf[6] = (jint)cat.ggml_type_q5_k;
        buf[7] = (jint)cat.ggml_type_q6_k;
        buf[8] = (jint)cat.ggml_type_iq2_xxs;
        buf[9] = (jint)cat.gguf_tensor_info_bytes;
        buf[10] = (jint)cat.gguf_meta_value_bytes;
        buf[11] = (jint)cat.dataloader_config_bytes;
        buf[12] = (jint)cat.sampler_kind_bytes;
        buf[13] = (jint)cat.mmap_file_bytes;
        buf[14] = (jint)cat.pub_use_symbol_count;
        (*env)->SetIntArrayRegion(env, out, 0, 15, buf);
    }
    return (jint)st;
}

JNIEXPORT jint JNICALL
Java_rs_synop_jni_SynopJniBridge_linalgCholesky(
    JNIEnv *env,
    jclass cls,
    jlong a_handle,
    jlongArray out_handle
) {
    (void)cls;
    SynopStatus out_st = synop_validate_out_handle_array(env, out_handle);
    if (out_st != SYNOP_OK) {
        return (jint)out_st;
    }
    SynopTensorHandle *out = NULL;
    SynopStatus st = synop_linalg_cholesky(synop_jlong_to_ptr(a_handle), false, &out);
    return synop_write_out_handle(env, out_handle, st, out);
}

JNIEXPORT jint JNICALL
Java_rs_synop_jni_SynopJniBridge_linalgSolve(
    JNIEnv *env,
    jclass cls,
    jlong a_handle,
    jlong b_handle,
    jlongArray out_handle
) {
    (void)cls;
    SynopStatus out_st = synop_validate_out_handle_array(env, out_handle);
    if (out_st != SYNOP_OK) {
        return (jint)out_st;
    }
    SynopTensorHandle *out = NULL;
    SynopStatus st = synop_linalg_solve(
        synop_jlong_to_ptr(a_handle),
        synop_jlong_to_ptr(b_handle),
        &out
    );
    return synop_write_out_handle(env, out_handle, st, out);
}

JNIEXPORT jint JNICALL
Java_rs_synop_jni_SynopJniBridge_linalgSlogdet(
    JNIEnv *env,
    jclass cls,
    jlong a_handle,
    jdoubleArray out_sign_logabsdet
) {
    (void)cls;
    if (out_sign_logabsdet == NULL) {
        return (jint)SYNOP_ERR_NULL_POINTER;
    }
    if ((*env)->GetArrayLength(env, out_sign_logabsdet) < 2) {
        return (jint)SYNOP_ERR_INVALID_ARG;
    }
    SynopSlogdetResult res;
    memset(&res, 0, sizeof(res));
    SynopStatus st = synop_linalg_slogdet(synop_jlong_to_ptr(a_handle), &res);
    if (st == SYNOP_OK) {
        jdouble buf[2];
        buf[0] = (jdouble)res.sign;
        buf[1] = (jdouble)res.logabsdet;
        (*env)->SetDoubleArrayRegion(env, out_sign_logabsdet, 0, 2, buf);
    }
    return (jint)st;
}

JNIEXPORT jbyteArray JNICALL
Java_rs_synop_jni_SynopJniBridge_ioSafetensorsSerializeSingle(
    JNIEnv *env,
    jclass cls,
    jstring name,
    jlong tensor_handle
) {
    (void)cls;
    if (name == NULL || tensor_handle == 0) {
        return NULL;
    }
    const char *name_cstr = (*env)->GetStringUTFChars(env, name, NULL);
    if (name_cstr == NULL) {
        return NULL;
    }
    const char *names[1] = { name_cstr };
    const SynopTensorHandle *tensors[1] = { synop_jlong_to_ptr(tensor_handle) };
    size_t req_len = 0;
    SynopStatus st = synop_io_serialize_safetensors(
        names, tensors, 1u, NULL, NULL, 0u, NULL, 0u, &req_len
    );
    if (st != SYNOP_OK || req_len == 0u || req_len > (size_t)INT32_MAX) {
        (*env)->ReleaseStringUTFChars(env, name, name_cstr);
        return NULL;
    }
    uint8_t *buf = (uint8_t *)malloc(req_len);
    if (buf == NULL) {
        (*env)->ReleaseStringUTFChars(env, name, name_cstr);
        return NULL;
    }
    size_t written = 0;
    st = synop_io_serialize_safetensors(
        names, tensors, 1u, NULL, NULL, 0u, buf, req_len, &written
    );
    (*env)->ReleaseStringUTFChars(env, name, name_cstr);
    if (st != SYNOP_OK) {
        free(buf);
        return NULL;
    }
    jbyteArray out = (*env)->NewByteArray(env, (jsize)written);
    if (out != NULL) {
        (*env)->SetByteArrayRegion(env, out, 0, (jsize)written, (const jbyte *)buf);
    }
    free(buf);
    return out;
}

JNIEXPORT jint JNICALL
Java_rs_synop_jni_SynopJniBridge_ioSafetensorsDeserializeSingle(
    JNIEnv *env,
    jclass cls,
    jbyteArray bytes,
    jstring name,
    jlongArray out_handle
) {
    (void)cls;
    SynopStatus out_st = synop_validate_out_handle_array(env, out_handle);
    if (out_st != SYNOP_OK) {
        return (jint)out_st;
    }
    if (bytes == NULL || name == NULL) {
        return synop_write_out_handle(env, out_handle, SYNOP_ERR_NULL_POINTER, NULL);
    }
    jsize len = (*env)->GetArrayLength(env, bytes);
    if (len <= 0) {
        return synop_write_out_handle(env, out_handle, SYNOP_ERR_INVALID_ARG, NULL);
    }
    jbyte *raw = (*env)->GetByteArrayElements(env, bytes, NULL);
    if (raw == NULL) {
        return synop_write_out_handle(env, out_handle, SYNOP_ERR_COMPUTE, NULL);
    }
    const char *name_cstr = (*env)->GetStringUTFChars(env, name, NULL);
    if (name_cstr == NULL) {
        (*env)->ReleaseByteArrayElements(env, bytes, raw, JNI_ABORT);
        return synop_write_out_handle(env, out_handle, SYNOP_ERR_COMPUTE, NULL);
    }

    SynopSafetensorsBundleHandle *bundle = NULL;
    SynopStatus st = synop_io_deserialize_safetensors((const uint8_t *)raw, (size_t)len, &bundle);
    (*env)->ReleaseByteArrayElements(env, bytes, raw, JNI_ABORT);

    SynopTensorHandle *tensor = NULL;
    if (st == SYNOP_OK && bundle != NULL) {
        st = synop_io_bundle_get_tensor(bundle, name_cstr, &tensor);
    }
    (*env)->ReleaseStringUTFChars(env, name, name_cstr);
    if (bundle != NULL) {
        synop_io_bundle_free(bundle);
    }
    return synop_write_out_handle(env, out_handle, st, tensor);
}

JNIEXPORT jint JNICALL
Java_rs_synop_jni_SynopJniBridge_ioSafetensorsVerifyRoundtrip(
    JNIEnv *env,
    jclass cls,
    jbyteArray bytes
) {
    (void)cls;
    if (bytes == NULL) {
        return (jint)SYNOP_ERR_NULL_POINTER;
    }
    jsize len = (*env)->GetArrayLength(env, bytes);
    if (len <= 0) {
        return (jint)SYNOP_ERR_INVALID_ARG;
    }
    jbyte *raw = (*env)->GetByteArrayElements(env, bytes, NULL);
    if (raw == NULL) {
        return (jint)SYNOP_ERR_COMPUTE;
    }

    SynopSafetensorsBundleHandle *bundle = NULL;
    SynopStatus st = synop_io_deserialize_safetensors((const uint8_t *)raw, (size_t)len, &bundle);
    (*env)->ReleaseByteArrayElements(env, bytes, raw, JNI_ABORT);
    if (st != SYNOP_OK || bundle == NULL) {
        return (jint)st;
    }

    size_t count = 0;
    st = synop_io_bundle_len(bundle, &count);
    if (st != SYNOP_OK || count == 0u) {
        synop_io_bundle_free(bundle);
        return (jint)(st == SYNOP_OK ? SYNOP_ERR_INVALID_ARG : st);
    }

    for (size_t i = 0; i < count; ++i) {
        size_t key_len = 0;
        st = synop_io_bundle_key_at(bundle, i, NULL, 0u, &key_len);
        if (st != SYNOP_OK) {
            synop_io_bundle_free(bundle);
            return (jint)st;
        }
        char *key_buf = (char *)malloc(key_len + 1u);
        if (key_buf == NULL) {
            synop_io_bundle_free(bundle);
            return (jint)SYNOP_ERR_COMPUTE;
        }
        st = synop_io_bundle_key_at(bundle, i, key_buf, key_len + 1u, &key_len);
        if (st != SYNOP_OK) {
            free(key_buf);
            synop_io_bundle_free(bundle);
            return (jint)st;
        }
        SynopTensorHandle *tensor = NULL;
        st = synop_io_bundle_get_tensor(bundle, key_buf, &tensor);
        if (st == SYNOP_OK && tensor != NULL) {
            const char *single_name[1] = { key_buf };
            const SynopTensorHandle *single_tensor[1] = { tensor };
            size_t reser_len = 0;
            st = synop_io_serialize_safetensors(
                single_name, single_tensor, 1u, NULL, NULL, 0u, NULL, 0u, &reser_len
            );
            synop_tensor_free(tensor);
            if (st == SYNOP_OK && reser_len == 0u) {
                st = SYNOP_ERR_COMPUTE;
            }
        }
        free(key_buf);
        if (st != SYNOP_OK) {
            synop_io_bundle_free(bundle);
            return (jint)st;
        }
    }

    synop_io_bundle_free(bundle);
    return (jint)SYNOP_OK;
}

/* =========================================================================
 * Stage 3 Mobile Media/Audio/3DGS & Layer 3 Catalogs
 * ========================================================================= */

JNIEXPORT jint JNICALL
Java_rs_synop_jni_SynopJniBridge_visionArgb8888ToNchwF32(
    JNIEnv *env,
    jclass cls,
    jintArray argb_pixels,
    jint width,
    jint height,
    jlongArray out_handle
) {
    (void)cls;
    SynopStatus out_st = synop_validate_out_handle_array(env, out_handle);
    if (out_st != SYNOP_OK) {
        return (jint)out_st;
    }
    if (argb_pixels == NULL) {
        return synop_write_out_handle(env, out_handle, SYNOP_ERR_NULL_POINTER, NULL);
    }
    if (width <= 0 || height <= 0) {
        return synop_write_out_handle(env, out_handle, SYNOP_ERR_INVALID_ARG, NULL);
    }
    uint64_t plane_size_u64 = (uint64_t)(uint32_t)width * (uint64_t)(uint32_t)height;
    if (plane_size_u64 > (uint64_t)INT32_MAX / 3u) {
        return synop_write_out_handle(env, out_handle, SYNOP_ERR_INVALID_ARG, NULL);
    }
    jsize pixel_len = (*env)->GetArrayLength(env, argb_pixels);
    if ((uint64_t)(uint32_t)pixel_len < plane_size_u64) {
        return synop_write_out_handle(env, out_handle, SYNOP_ERR_INVALID_ARG, NULL);
    }

    size_t plane_size = (size_t)plane_size_u64;
    size_t total_floats = plane_size * 3u;
    float *nchw = (float *)malloc(total_floats * sizeof(float));
    if (nchw == NULL) {
        return synop_write_out_handle(env, out_handle, SYNOP_ERR_COMPUTE, NULL);
    }

    jint *pixels = (*env)->GetIntArrayElements(env, argb_pixels, NULL);
    if (pixels == NULL) {
        free(nchw);
        return synop_write_out_handle(env, out_handle, SYNOP_ERR_COMPUTE, NULL);
    }

    const float inv255 = 1.0f / 255.0f;
    float *r_plane = nchw;
    float *g_plane = nchw + plane_size;
    float *b_plane = nchw + (plane_size * 2u);
    for (size_t i = 0; i < plane_size; ++i) {
        uint32_t px = (uint32_t)pixels[i];
        r_plane[i] = (float)((px >> 16u) & 0xFFu) * inv255;
        g_plane[i] = (float)((px >> 8u) & 0xFFu) * inv255;
        b_plane[i] = (float)(px & 0xFFu) * inv255;
    }
    (*env)->ReleaseIntArrayElements(env, argb_pixels, pixels, JNI_ABORT);

    int64_t dims[4] = { 1, 3, (int64_t)height, (int64_t)width };
    SynopTensorHandle *tensor = NULL;
    SynopStatus st = synop_tensor_from_f32_finite(nchw, total_floats, dims, 4u, &tensor);
    free(nchw);
    return synop_write_out_handle(env, out_handle, st, tensor);
}

JNIEXPORT jint JNICALL
Java_rs_synop_jni_SynopJniBridge_visionBoxNms(
    JNIEnv *env,
    jclass cls,
    jfloatArray boxes_xyxy,
    jfloatArray scores,
    jfloat iou_threshold,
    jintArray out_indices
) {
    (void)cls;
    if (boxes_xyxy == NULL || scores == NULL || out_indices == NULL) {
        return -(jint)SYNOP_ERR_NULL_POINTER;
    }
    jsize count = (*env)->GetArrayLength(env, scores);
    jsize boxes_len = (*env)->GetArrayLength(env, boxes_xyxy);
    jsize out_cap = (*env)->GetArrayLength(env, out_indices);
    if (count < 0 || out_cap < 0 || (uint64_t)(uint32_t)boxes_len != (uint64_t)(uint32_t)count * 4u) {
        return -(jint)SYNOP_ERR_INVALID_ARG;
    }
    if (count == 0) {
        return 0;
    }

    jfloat *b_ptr = (*env)->GetFloatArrayElements(env, boxes_xyxy, NULL);
    if (b_ptr == NULL) {
        return -(jint)SYNOP_ERR_COMPUTE;
    }
    jfloat *s_ptr = (*env)->GetFloatArrayElements(env, scores, NULL);
    if (s_ptr == NULL) {
        (*env)->ReleaseFloatArrayElements(env, boxes_xyxy, b_ptr, JNI_ABORT);
        return -(jint)SYNOP_ERR_COMPUTE;
    }

    SynopVisionBox4 *boxes = (SynopVisionBox4 *)malloc((size_t)count * sizeof(SynopVisionBox4));
    uint32_t *keep = (uint32_t *)malloc((size_t)(out_cap > 0 ? out_cap : 1) * sizeof(uint32_t));
    if (boxes == NULL || keep == NULL) {
        free(keep);
        free(boxes);
        (*env)->ReleaseFloatArrayElements(env, scores, s_ptr, JNI_ABORT);
        (*env)->ReleaseFloatArrayElements(env, boxes_xyxy, b_ptr, JNI_ABORT);
        return -(jint)SYNOP_ERR_COMPUTE;
    }

    for (jsize i = 0; i < count; ++i) {
        boxes[i].x1 = (float)b_ptr[(size_t)i * 4u + 0u];
        boxes[i].y1 = (float)b_ptr[(size_t)i * 4u + 1u];
        boxes[i].x2 = (float)b_ptr[(size_t)i * 4u + 2u];
        boxes[i].y2 = (float)b_ptr[(size_t)i * 4u + 3u];
    }

    size_t kept = 0u;
    SynopStatus st = synop_vision_nms_2d(
        boxes,
        (const float *)s_ptr,
        (size_t)count,
        (float)iou_threshold,
        keep,
        (size_t)out_cap,
        &kept
    );

    (*env)->ReleaseFloatArrayElements(env, scores, s_ptr, JNI_ABORT);
    (*env)->ReleaseFloatArrayElements(env, boxes_xyxy, b_ptr, JNI_ABORT);
    free(boxes);

    if (st != SYNOP_OK) {
        free(keep);
        return -(jint)st;
    }

    if (kept > 0u) {
        jint *jkeep = (jint *)malloc(kept * sizeof(jint));
        if (jkeep == NULL) {
            free(keep);
            return -(jint)SYNOP_ERR_COMPUTE;
        }
        for (size_t i = 0; i < kept; ++i) {
            jkeep[i] = (jint)keep[i];
        }
        (*env)->SetIntArrayRegion(env, out_indices, 0, (jsize)kept, jkeep);
        free(jkeep);
    }
    free(keep);
    return (jint)kept;
}

JNIEXPORT jint JNICALL
Java_rs_synop_jni_SynopJniBridge_visionCatalogCounts(
    JNIEnv *env,
    jclass cls,
    jintArray out
) {
    (void)cls;
    if (out == NULL) {
        return (jint)SYNOP_ERR_NULL_POINTER;
    }
    if ((*env)->GetArrayLength(env, out) < 32) {
        return (jint)SYNOP_ERR_INVALID_ARG;
    }
    SynopVisionLayerCatalog cat;
    memset(&cat, 0, sizeof(cat));
    SynopStatus st = synop_vision_layer_catalog(&cat);
    if (st == SYNOP_OK) {
        jint buf[32];
        buf[0] = (jint)cat.pub_use_symbol_count;
        buf[1] = (jint)cat.block_count;
        buf[2] = (jint)cat.reexported_nn_layer_count;
        buf[3] = (jint)cat.op_fn_count;
        buf[4] = (jint)cat.adaptive_avg_pool2d_bytes;
        buf[5] = (jint)cat.avg_pool2d_bytes;
        buf[6] = (jint)cat.batch_norm1d_bytes;
        buf[7] = (jint)cat.batch_norm2d_bytes;
        buf[8] = (jint)cat.conv1d_bytes;
        buf[9] = (jint)cat.conv2d_bytes;
        buf[10] = (jint)cat.drop_path_bytes;
        buf[11] = (jint)cat.dropout2d_bytes;
        buf[12] = (jint)cat.group_norm_bytes;
        buf[13] = (jint)cat.instance_norm2d_bytes;
        buf[14] = (jint)cat.layer_norm_bytes;
        buf[15] = (jint)cat.max_pool2d_bytes;
        buf[16] = (jint)cat.pad2d_bytes;
        buf[17] = (jint)cat.pixel_shuffle_bytes;
        buf[18] = (jint)cat.pixel_unshuffle_bytes;
        buf[19] = (jint)cat.upsample2d_bytes;
        buf[20] = (jint)cat.convnext_block_bytes;
        buf[21] = (jint)cat.fpn_bytes;
        buf[22] = (jint)cat.layer_scale2d_bytes;
        buf[23] = (jint)cat.mbconv_block_bytes;
        buf[24] = (jint)cat.patch_embed2d_bytes;
        buf[25] = (jint)cat.squeeze_excite2d_bytes;
        buf[26] = (jint)cat.swin_block_bytes;
        buf[27] = (jint)cat.vit_block_bytes;
        buf[28] = (jint)cat.grid_padding_mode_bytes;
        buf[29] = (jint)cat.pad_mode_bytes;
        buf[30] = (jint)cat.vision_pipeline_bytes;
        buf[31] = (jint)cat.vision_transform_op_bytes;
        (*env)->SetIntArrayRegion(env, out, 0, 32, buf);
    }
    return (jint)st;
}

JNIEXPORT jint JNICALL
Java_rs_synop_jni_SynopJniBridge_audioPcm16ToMonoTensorF32(
    JNIEnv *env,
    jclass cls,
    jshortArray pcm_samples,
    jint channels,
    jlongArray out_handle
) {
    (void)cls;
    SynopStatus out_st = synop_validate_out_handle_array(env, out_handle);
    if (out_st != SYNOP_OK) {
        return (jint)out_st;
    }
    if (pcm_samples == NULL) {
        return synop_write_out_handle(env, out_handle, SYNOP_ERR_NULL_POINTER, NULL);
    }
    jsize total_samples = (*env)->GetArrayLength(env, pcm_samples);
    if (channels <= 0 || total_samples <= 0 || (total_samples % channels) != 0) {
        return synop_write_out_handle(env, out_handle, SYNOP_ERR_INVALID_ARG, NULL);
    }

    size_t num_frames = (size_t)(total_samples / channels);
    float *mono = (float *)malloc(num_frames * sizeof(float));
    if (mono == NULL) {
        return synop_write_out_handle(env, out_handle, SYNOP_ERR_COMPUTE, NULL);
    }
    jshort *pcm = (*env)->GetShortArrayElements(env, pcm_samples, NULL);
    if (pcm == NULL) {
        free(mono);
        return synop_write_out_handle(env, out_handle, SYNOP_ERR_COMPUTE, NULL);
    }

    const float scale = 1.0f / (32768.0f * (float)channels);
    for (size_t f = 0; f < num_frames; ++f) {
        float acc = 0.0f;
        size_t base = f * (size_t)channels;
        for (jint c = 0; c < channels; ++c) {
            acc += (float)pcm[base + (size_t)c];
        }
        mono[f] = acc * scale;
    }
    (*env)->ReleaseShortArrayElements(env, pcm_samples, pcm, JNI_ABORT);

    int64_t dims[1] = { (int64_t)num_frames };
    SynopTensorHandle *tensor = NULL;
    SynopStatus st = synop_tensor_from_f32_finite(mono, num_frames, dims, 1u, &tensor);
    free(mono);
    return synop_write_out_handle(env, out_handle, st, tensor);
}

JNIEXPORT jint JNICALL
Java_rs_synop_jni_SynopJniBridge_audioLogMelSpectrogram(
    JNIEnv *env,
    jclass cls,
    jlong waveform_handle,
    jint sample_rate,
    jint n_fft,
    jint hop_length,
    jint n_mels,
    jlongArray out_handle
) {
    (void)cls;
    SynopStatus out_st = synop_validate_out_handle_array(env, out_handle);
    if (out_st != SYNOP_OK) {
        return (jint)out_st;
    }
    if (waveform_handle == 0) {
        return synop_write_out_handle(env, out_handle, SYNOP_ERR_NULL_POINTER, NULL);
    }
    if (sample_rate <= 0 || n_fft <= 0 || hop_length <= 0 || n_mels <= 0) {
        return synop_write_out_handle(env, out_handle, SYNOP_ERR_INVALID_ARG, NULL);
    }

    const SynopTensorHandle *wf = synop_jlong_to_ptr(waveform_handle);
    size_t numel = 0u;
    SynopStatus st = synop_tensor_numel(wf, &numel);
    if (st != SYNOP_OK || numel == 0u) {
        return synop_write_out_handle(
            env, out_handle, st == SYNOP_OK ? SYNOP_ERR_INVALID_ARG : st, NULL);
    }

    float *buf = (float *)malloc(numel * sizeof(float));
    if (buf == NULL) {
        return synop_write_out_handle(env, out_handle, SYNOP_ERR_COMPUTE, NULL);
    }
    st = synop_tensor_copy_f32(wf, buf, numel);
    if (st != SYNOP_OK) {
        free(buf);
        return synop_write_out_handle(env, out_handle, st, NULL);
    }

    SynopTensorHandle *mel = NULL;
    st = synop_audio_log_mel_spectrogram(
        buf,
        numel,
        (double)sample_rate,
        (uint32_t)n_fft,
        (uint32_t)hop_length,
        (uint32_t)n_mels,
        1e-6f,
        &mel
    );
    free(buf);
    return synop_write_out_handle(env, out_handle, st, mel);
}

JNIEXPORT jint JNICALL
Java_rs_synop_jni_SynopJniBridge_audioCatalogCounts(
    JNIEnv *env,
    jclass cls,
    jintArray out
) {
    (void)cls;
    if (out == NULL) {
        return (jint)SYNOP_ERR_NULL_POINTER;
    }
    if ((*env)->GetArrayLength(env, out) < 18) {
        return (jint)SYNOP_ERR_INVALID_ARG;
    }
    SynopAudioCatalog cat;
    memset(&cat, 0, sizeof(cat));
    SynopStatus st = synop_audio_catalog(&cat);
    if (st == SYNOP_OK) {
        jint buf[18];
        buf[0] = (jint)cat.pub_use_symbol_count;
        buf[1] = (jint)cat.dsp_fn_count;
        buf[2] = (jint)cat.frontend_count;
        buf[3] = (jint)cat.model_count;
        buf[4] = (jint)cat.cmvn_transform_bytes;
        buf[5] = (jint)cat.griffin_lim_vocoder_bytes;
        buf[6] = (jint)cat.log_mel_frontend_bytes;
        buf[7] = (jint)cat.mfcc_frontend_bytes;
        buf[8] = (jint)cat.mu_law_codec_bytes;
        buf[9] = (jint)cat.pitch_shift_transform_bytes;
        buf[10] = (jint)cat.sinc_resampler_bytes;
        buf[11] = (jint)cat.spec_augment_transform_bytes;
        buf[12] = (jint)cat.spectrogram_controller_bytes;
        buf[13] = (jint)cat.time_stretch_transform_bytes;
        buf[14] = (jint)cat.conformer_block_bytes;
        buf[15] = (jint)cat.fsq_quantizer_bytes;
        buf[16] = (jint)cat.rvq_bytes;
        buf[17] = (jint)cat.rnnt_model_bytes;
        (*env)->SetIntArrayRegion(env, out, 0, 18, buf);
    }
    return (jint)st;
}

JNIEXPORT jint JNICALL
Java_rs_synop_jni_SynopJniBridge_threeDCameraRender3dgs(
    JNIEnv *env,
    jclass cls,
    jfloatArray means,
    jfloatArray scales,
    jfloatArray quats,
    jfloatArray opacities,
    jfloatArray colors,
    jfloatArray intrinsics9_and_pose7,
    jint width,
    jint height,
    jlongArray out_handle
) {
    (void)cls;
    SynopStatus out_st = synop_validate_out_handle_array(env, out_handle);
    if (out_st != SYNOP_OK) {
        return (jint)out_st;
    }
    if (means == NULL || scales == NULL || quats == NULL || opacities == NULL || colors == NULL) {
        return synop_write_out_handle(env, out_handle, SYNOP_ERR_NULL_POINTER, NULL);
    }
    if (width <= 0 || height <= 0) {
        return synop_write_out_handle(env, out_handle, SYNOP_ERR_INVALID_ARG, NULL);
    }
    jsize n = (*env)->GetArrayLength(env, opacities);
    if (n <= 0 ||
        (*env)->GetArrayLength(env, means) != n * 3 ||
        (*env)->GetArrayLength(env, scales) != n * 3 ||
        (*env)->GetArrayLength(env, quats) != n * 4 ||
        (*env)->GetArrayLength(env, colors) != n * 3) {
        return synop_write_out_handle(env, out_handle, SYNOP_ERR_INVALID_ARG, NULL);
    }

    SynopCameraIntrinsics cam;
    memset(&cam, 0, sizeof(cam));
    if (intrinsics9_and_pose7 == NULL) {
        SynopStatus cst = synop_3d_camera_intrinsics_identity(
            (uint32_t)width, (uint32_t)height, (float)width, &cam);
        if (cst != SYNOP_OK) {
            return synop_write_out_handle(env, out_handle, cst, NULL);
        }
    } else {
        if ((*env)->GetArrayLength(env, intrinsics9_and_pose7) < 16) {
            return synop_write_out_handle(env, out_handle, SYNOP_ERR_INVALID_ARG, NULL);
        }
        jfloat ip[16];
        (*env)->GetFloatArrayRegion(env, intrinsics9_and_pose7, 0, 16, ip);
        cam.width = (uint32_t)width;
        cam.height = (uint32_t)height;
        cam.fx = (float)ip[0];
        cam.fy = (float)ip[4];
        cam.cx = (float)ip[2];
        cam.cy = (float)ip[5];
        float qw = (float)ip[9];
        float qx = (float)ip[10];
        float qy = (float)ip[11];
        float qz = (float)ip[12];
        cam.view_r[0] = 1.0f - 2.0f * (qy * qy + qz * qz);
        cam.view_r[1] = 2.0f * (qx * qy - qz * qw);
        cam.view_r[2] = 2.0f * (qx * qz + qy * qw);
        cam.view_r[3] = 2.0f * (qx * qy + qz * qw);
        cam.view_r[4] = 1.0f - 2.0f * (qx * qx + qz * qz);
        cam.view_r[5] = 2.0f * (qy * qz - qx * qw);
        cam.view_r[6] = 2.0f * (qx * qz - qy * qw);
        cam.view_r[7] = 2.0f * (qy * qz + qx * qw);
        cam.view_r[8] = 1.0f - 2.0f * (qx * qx + qy * qy);
        cam.view_t[0] = (float)ip[13];
        cam.view_t[1] = (float)ip[14];
        cam.view_t[2] = (float)ip[15];
    }

    jfloat *p_means = (*env)->GetFloatArrayElements(env, means, NULL);
    jfloat *p_scales = (*env)->GetFloatArrayElements(env, scales, NULL);
    jfloat *p_quats = (*env)->GetFloatArrayElements(env, quats, NULL);
    jfloat *p_opas = (*env)->GetFloatArrayElements(env, opacities, NULL);
    jfloat *p_cols = (*env)->GetFloatArrayElements(env, colors, NULL);
    if (p_means == NULL || p_scales == NULL || p_quats == NULL || p_opas == NULL || p_cols == NULL) {
        if (p_cols != NULL) (*env)->ReleaseFloatArrayElements(env, colors, p_cols, JNI_ABORT);
        if (p_opas != NULL) (*env)->ReleaseFloatArrayElements(env, opacities, p_opas, JNI_ABORT);
        if (p_quats != NULL) (*env)->ReleaseFloatArrayElements(env, quats, p_quats, JNI_ABORT);
        if (p_scales != NULL) (*env)->ReleaseFloatArrayElements(env, scales, p_scales, JNI_ABORT);
        if (p_means != NULL) (*env)->ReleaseFloatArrayElements(env, means, p_means, JNI_ABORT);
        return synop_write_out_handle(env, out_handle, SYNOP_ERR_COMPUTE, NULL);
    }

    SynopProjectedSplatSetHandle *proj = NULL;
    SynopStatus st = synop_3d_gaussian_project_splats(
        (const float *)p_means,
        (const float *)p_scales,
        (const float *)p_quats,
        (const float *)p_cols,
        (const float *)p_opas,
        (size_t)n,
        &cam,
        &proj
    );

    (*env)->ReleaseFloatArrayElements(env, colors, p_cols, JNI_ABORT);
    (*env)->ReleaseFloatArrayElements(env, opacities, p_opas, JNI_ABORT);
    (*env)->ReleaseFloatArrayElements(env, quats, p_quats, JNI_ABORT);
    (*env)->ReleaseFloatArrayElements(env, scales, p_scales, JNI_ABORT);
    (*env)->ReleaseFloatArrayElements(env, means, p_means, JNI_ABORT);

    if (st != SYNOP_OK || proj == NULL) {
        return synop_write_out_handle(env, out_handle, st, NULL);
    }

    size_t vis_count = 0u;
    st = synop_3d_projected_splats_count(proj, &vis_count);
    if (st != SYNOP_OK) {
        synop_3d_projected_splats_free(proj);
        return synop_write_out_handle(env, out_handle, st, NULL);
    }

    if (vis_count == 0u) {
        synop_3d_projected_splats_free(proj);
        int64_t img_dims[3] = { (int64_t)height, (int64_t)width, 3 };
        SynopTensorHandle *blank = NULL;
        st = synop_tensor_zeros_f32(img_dims, 3u, &blank);
        return synop_write_out_handle(env, out_handle, st, blank);
    }

    float *m2d = (float *)malloc(vis_count * 2u * sizeof(float));
    float *con = (float *)malloc(vis_count * 3u * sizeof(float));
    float *col = (float *)malloc(vis_count * 3u * sizeof(float));
    float *opa = (float *)malloc(vis_count * sizeof(float));
    if (m2d == NULL || con == NULL || col == NULL || opa == NULL) {
        free(opa);
        free(col);
        free(con);
        free(m2d);
        synop_3d_projected_splats_free(proj);
        return synop_write_out_handle(env, out_handle, SYNOP_ERR_COMPUTE, NULL);
    }

    size_t out_len = 0u;
    if (st == SYNOP_OK) st = synop_3d_projected_splats_copy_means2d(proj, m2d, vis_count * 2u, &out_len);
    if (st == SYNOP_OK) st = synop_3d_projected_splats_copy_conics(proj, con, vis_count * 3u, &out_len);
    if (st == SYNOP_OK) st = synop_3d_projected_splats_copy_colors(proj, col, vis_count * 3u, &out_len);
    if (st == SYNOP_OK) st = synop_3d_projected_splats_copy_opacities(proj, opa, vis_count, &out_len);
    synop_3d_projected_splats_free(proj);

    SynopTensorHandle *t_m2d = NULL;
    SynopTensorHandle *t_con = NULL;
    SynopTensorHandle *t_col = NULL;
    SynopTensorHandle *t_opa = NULL;
    int64_t d2[2] = { (int64_t)vis_count, 2 };
    int64_t d3[2] = { (int64_t)vis_count, 3 };
    int64_t d1[1] = { (int64_t)vis_count };
    if (st == SYNOP_OK) st = synop_tensor_from_f32(m2d, vis_count * 2u, d2, 2u, &t_m2d);
    if (st == SYNOP_OK) st = synop_tensor_from_f32(con, vis_count * 3u, d3, 2u, &t_con);
    if (st == SYNOP_OK) st = synop_tensor_from_f32(col, vis_count * 3u, d3, 2u, &t_col);
    if (st == SYNOP_OK) st = synop_tensor_from_f32(opa, vis_count, d1, 1u, &t_opa);
    free(opa);
    free(col);
    free(con);
    free(m2d);

    SynopTensorHandle *out_img = NULL;
    SynopTensorHandle *out_tr = NULL;
    const float bg_rgb[3] = { 0.0f, 0.0f, 0.0f };
    if (st == SYNOP_OK) {
        st = synop_3d_gaussian_splat_rasterize_fwd(
            t_m2d, t_con, t_col, t_opa, (uint32_t)height, (uint32_t)width, bg_rgb, &out_img, &out_tr);
    }

    if (out_tr != NULL) synop_tensor_free(out_tr);
    if (t_opa != NULL) synop_tensor_free(t_opa);
    if (t_col != NULL) synop_tensor_free(t_col);
    if (t_con != NULL) synop_tensor_free(t_con);
    if (t_m2d != NULL) synop_tensor_free(t_m2d);

    return synop_write_out_handle(env, out_handle, st, out_img);
}

JNIEXPORT jint JNICALL
Java_rs_synop_jni_SynopJniBridge_threeDCatalogCounts(
    JNIEnv *env,
    jclass cls,
    jintArray out
) {
    (void)cls;
    if (out == NULL) {
        return (jint)SYNOP_ERR_NULL_POINTER;
    }
    if ((*env)->GetArrayLength(env, out) < 11) {
        return (jint)SYNOP_ERR_INVALID_ARG;
    }
    SynopThreeDCatalog cat;
    memset(&cat, 0, sizeof(cat));
    SynopStatus st = synop_3d_catalog(&cat);
    if (st == SYNOP_OK) {
        jint buf[11];
        buf[0] = (jint)cat.pub_use_symbol_count;
        buf[1] = (jint)cat.op_fn_count;
        buf[2] = (jint)cat.struct_count;
        buf[3] = (jint)cat.camera_intrinsics_bytes;
        buf[4] = (jint)cat.hash_grid_config_bytes;
        buf[5] = (jint)cat.projected_splat_set_bytes;
        buf[6] = (jint)cat.gs3d_scene_bytes;
        buf[7] = (jint)cat.nerf_model_bytes;
        buf[8] = (jint)cat.pointnet2_bytes;
        buf[9] = (jint)cat.default_hash_grid_levels;
        buf[10] = (jint)cat.default_hash_grid_out_dim;
        (*env)->SetIntArrayRegion(env, out, 0, 11, buf);
    }
    return (jint)st;
}

JNIEXPORT jint JNICALL
Java_rs_synop_jni_SynopJniBridge_autogradCatalogCounts(
    JNIEnv *env,
    jclass cls,
    jintArray out
) {
    (void)cls;
    if (out == NULL) {
        return (jint)SYNOP_ERR_NULL_POINTER;
    }
    if ((*env)->GetArrayLength(env, out) < 6) {
        return (jint)SYNOP_ERR_INVALID_ARG;
    }
    SynopAutogradRuntimeCatalog cat;
    memset(&cat, 0, sizeof(cat));
    SynopStatus st = synop_autograd_runtime_catalog(&cat);
    if (st == SYNOP_OK) {
        jint buf[6];
        buf[0] = (jint)cat.exported_symbol_count;
        buf[1] = (jint)cat.optimizer_count;
        buf[2] = (jint)cat.scheduler_count;
        buf[3] = (jint)cat.max_forward_dual_nesting;
        buf[4] = (jint)cat.forward_dual_guard_bytes;
        buf[5] = (jint)cat.diff_level_id_bytes;
        (*env)->SetIntArrayRegion(env, out, 0, 6, buf);
    }
    return (jint)st;
}

JNIEXPORT jint JNICALL
Java_rs_synop_jni_SynopJniBridge_nnCatalogCounts(
    JNIEnv *env,
    jclass cls,
    jintArray out
) {
    (void)cls;
    if (out == NULL) {
        return (jint)SYNOP_ERR_NULL_POINTER;
    }
    if ((*env)->GetArrayLength(env, out) < 16) {
        return (jint)SYNOP_ERR_INVALID_ARG;
    }
    SynopNnCatalog cat;
    memset(&cat, 0, sizeof(cat));
    SynopStatus st = synop_nn_catalog(&cat);
    if (st == SYNOP_OK) {
        jint buf[16];
        buf[0] = (jint)cat.pub_use_symbol_count;
        buf[1] = (jint)cat.linear_bytes;
        buf[2] = (jint)cat.llama_config_bytes;
        buf[3] = (jint)cat.llama_model_bytes;
        buf[4] = (jint)cat.kv_cache_bytes;
        buf[5] = (jint)cat.universal_attn_bytes;
        buf[6] = (jint)cat.linear_attn_bytes;
        buf[7] = (jint)cat.universal_moe_bytes;
        buf[8] = (jint)cat.sparse_attn_bytes;
        buf[9] = (jint)cat.engram_block_bytes;
        buf[10] = (jint)cat.hnet_block_bytes;
        buf[11] = (jint)cat.noise_flow_scheduler_bytes;
        buf[12] = (jint)cat.discrete_diffusion_bytes;
        buf[13] = (jint)cat.spikformer_block_bytes;
        buf[14] = (jint)cat.graph_batch_bytes;
        buf[15] = (jint)cat.action_dynamics_bytes;
        (*env)->SetIntArrayRegion(env, out, 0, 16, buf);
    }
    return (jint)st;
}

JNIEXPORT jint JNICALL
Java_rs_synop_jni_SynopJniBridge_inspectCatalogCounts(
    JNIEnv *env,
    jclass cls,
    jintArray out
) {
    (void)cls;
    if (out == NULL) {
        return (jint)SYNOP_ERR_NULL_POINTER;
    }
    if ((*env)->GetArrayLength(env, out) < 6) {
        return (jint)SYNOP_ERR_INVALID_ARG;
    }
    SynopInspectRuntimeCatalog cat;
    memset(&cat, 0, sizeof(cat));
    SynopStatus st = synop_inspect_runtime_catalog(&cat);
    if (st == SYNOP_OK) {
        jint buf[6];
        buf[0] = (jint)cat.exported_symbol_count;
        buf[1] = (jint)cat.grad_tap_bytes;
        buf[2] = (jint)cat.probe_weave_directive_bytes;
        buf[3] = (jint)cat.step_boundary_marker_bytes;
        buf[4] = (jint)cat.hw_telemetry_sample_bytes;
        buf[5] = (jint)cat.param_geometry_config_bytes;
        (*env)->SetIntArrayRegion(env, out, 0, 6, buf);
    }
    return (jint)st;
}

/* =========================================================================
 * Stage 4 Mobile-Critical Layer 4-6 Model, Serving, Framework & RL
 * ========================================================================= */

static inline jlong synop_replay_ptr_to_jlong(const SynopUniformReplayBufferHandle *ptr) {
    return (jlong)(uint64_t)(uintptr_t)ptr;
}

static inline SynopUniformReplayBufferHandle *synop_jlong_to_replay_ptr(jlong handle) {
    return (SynopUniformReplayBufferHandle *)(uintptr_t)(uint64_t)handle;
}

JNIEXPORT jint JNICALL
Java_rs_synop_jni_SynopJniBridge_modelArchitectureFamilyCount(JNIEnv *env, jclass cls) {
    (void)env;
    (void)cls;
    size_t count = 0u;
    SynopStatus st = synop_model_builtin_recipe_count(&count);
    if (st != SYNOP_OK) {
        return (jint)-1;
    }
    return (jint)count;
}

JNIEXPORT jint JNICALL
Java_rs_synop_jni_SynopJniBridge_modelCatalogCounts(
    JNIEnv *env,
    jclass cls,
    jintArray out
) {
    (void)cls;
    if (out == NULL) {
        return (jint)SYNOP_ERR_NULL_POINTER;
    }
    if ((*env)->GetArrayLength(env, out) < 11) {
        return (jint)SYNOP_ERR_INVALID_ARG;
    }
    SynopModelArchitectureCatalog cat;
    memset(&cat, 0, sizeof(cat));
    SynopStatus st = synop_model_architecture_catalog(&cat);
    if (st == SYNOP_OK) {
        jint buf[11];
        buf[0] = (jint)cat.exported_symbol_count;
        buf[1] = (jint)cat.builtin_recipe_count;
        buf[2] = (jint)cat.quant_recipe_preset_count;
        buf[3] = (jint)cat.weight_source_format_count;
        buf[4] = (jint)cat.gpt2_unicode_vocab_size;
        buf[5] = (jint)cat.model_config_bytes;
        buf[6] = (jint)cat.path_precision_entry_bytes;
        buf[7] = (jint)cat.state_epoch_stamp_bytes;
        buf[8] = (jint)cat.modality_hash_bytes;
        buf[9] = (jint)cat.modality_span_header_bytes;
        buf[10] = (jint)cat.weight_shard_entry_bytes;
        (*env)->SetIntArrayRegion(env, out, 0, 11, buf);
    }
    return (jint)st;
}

JNIEXPORT jint JNICALL
Java_rs_synop_jni_SynopJniBridge_serveSampleGreedyToken(
    JNIEnv *env,
    jclass cls,
    jfloatArray logits
) {
    (void)cls;
    if (logits == NULL) {
        return -(jint)SYNOP_ERR_NULL_POINTER;
    }
    jsize vocab_size = (*env)->GetArrayLength(env, logits);
    if (vocab_size <= 0) {
        return -(jint)SYNOP_ERR_INVALID_ARG;
    }

    SynopServeSamplingParams params;
    memset(&params, 0, sizeof(params));
    SynopStatus st = synop_serve_sampling_params_greedy(1u, &params);
    if (st != SYNOP_OK) {
        return -(jint)st;
    }

    SynopServeTokenSamplerHandle *sampler = NULL;
    st = synop_serve_token_sampler_new(0u, &sampler);
    if (st != SYNOP_OK || sampler == NULL) {
        return -(jint)((st == SYNOP_OK) ? SYNOP_ERR_COMPUTE : st);
    }

    jfloat *p_logits = (*env)->GetFloatArrayElements(env, logits, NULL);
    if (p_logits == NULL) {
        synop_serve_token_sampler_free(sampler);
        return -(jint)SYNOP_ERR_COMPUTE;
    }

    uint32_t empty_u32 = 0u;
    SynopServeSampledTokenInfo info;
    memset(&info, 0, sizeof(info));
    st = synop_serve_token_sampler_step(
        sampler,
        (const float *)p_logits,
        (size_t)vocab_size,
        &params,
        1u,
        0u,
        0u,
        0.0f,
        &empty_u32,
        0u,
        &empty_u32,
        0u,
        NULL,
        0u,
        &info
    );

    (*env)->ReleaseFloatArrayElements(env, logits, p_logits, JNI_ABORT);
    synop_serve_token_sampler_free(sampler);

    if (st != SYNOP_OK) {
        return -(jint)st;
    }
    return (jint)info.token_id;
}

JNIEXPORT jint JNICALL
Java_rs_synop_jni_SynopJniBridge_serveCatalogCounts(
    JNIEnv *env,
    jclass cls,
    jintArray out
) {
    (void)cls;
    if (out == NULL) {
        return (jint)SYNOP_ERR_NULL_POINTER;
    }
    if ((*env)->GetArrayLength(env, out) < 12) {
        return (jint)SYNOP_ERR_INVALID_ARG;
    }
    SynopServeCatalogInfo cat;
    memset(&cat, 0, sizeof(cat));
    SynopStatus st = synop_serve_catalog(&cat);
    if (st == SYNOP_OK) {
        jint buf[12];
        buf[0] = (jint)cat.msa2_offload_block_tokens;
        buf[1] = (jint)cat.msa2_offload_head_dim;
        buf[2] = (jint)cat.msa2_offload_page_bytes;
        buf[3] = (jint)cat.kv_quant_kind_count;
        buf[4] = (jint)cat.page_lease_kind_count;
        buf[5] = (jint)cat.wait_outcome_count;
        buf[6] = (jint)cat.stop_reason_count;
        buf[7] = (jint)cat.preemption_policy_count;
        buf[8] = (jint)cat.disagg_role_count;
        buf[9] = (jint)cat.pipeline_kind_count;
        buf[10] = (jint)cat.serving_attn_strategy_count;
        buf[11] = (jint)cat.pub_use_symbol_count;
        (*env)->SetIntArrayRegion(env, out, 0, 12, buf);
    }
    return (jint)st;
}

JNIEXPORT jint JNICALL
Java_rs_synop_jni_SynopJniBridge_frameworkCatalogCounts(
    JNIEnv *env,
    jclass cls,
    jintArray out
) {
    (void)cls;
    if (out == NULL) {
        return (jint)SYNOP_ERR_NULL_POINTER;
    }
    if ((*env)->GetArrayLength(env, out) < 8) {
        return (jint)SYNOP_ERR_INVALID_ARG;
    }
    SynopFrameworkCatalog cat;
    memset(&cat, 0, sizeof(cat));
    SynopStatus st = synop_framework_runtime_catalog(&cat);
    if (st == SYNOP_OK) {
        jint buf[8];
        buf[0] = (jint)cat.pub_use_symbol_count;
        buf[1] = (jint)cat.callback_action_count;
        buf[2] = (jint)cat.train_event_kind_count;
        buf[3] = (jint)cat.train_config_bytes;
        buf[4] = (jint)cat.grad_accum_bytes;
        buf[5] = (jint)cat.step_summary_bytes;
        buf[6] = (jint)cat.train_run_summary_bytes;
        buf[7] = (jint)cat.checkpoint_meta_bytes;
        (*env)->SetIntArrayRegion(env, out, 0, 8, buf);
    }
    return (jint)st;
}

JNIEXPORT jint JNICALL
Java_rs_synop_jni_SynopJniBridge_rlCatalogCounts(
    JNIEnv *env,
    jclass cls,
    jintArray out
) {
    (void)cls;
    if (out == NULL) {
        return (jint)SYNOP_ERR_NULL_POINTER;
    }
    if ((*env)->GetArrayLength(env, out) < 8) {
        return (jint)SYNOP_ERR_INVALID_ARG;
    }
    SynopRlCatalog cat;
    memset(&cat, 0, sizeof(cat));
    SynopStatus st = synop_rl_catalog(&cat);
    if (st == SYNOP_OK) {
        jint buf[8];
        buf[0] = (jint)cat.rl_pub_use_symbol_count;
        buf[1] = (jint)cat.loss_kernel_count;
        buf[2] = (jint)cat.advantage_estimator_count;
        buf[3] = (jint)cat.trainer_family_count;
        buf[4] = (jint)cat.replay_buffer_count;
        buf[5] = (jint)cat.adapter_count;
        buf[6] = (jint)cat.kl_estimator_count;
        buf[7] = (jint)cat.opd_divergence_count;
        (*env)->SetIntArrayRegion(env, out, 0, 8, buf);
    }
    return (jint)st;
}

JNIEXPORT jint JNICALL
Java_rs_synop_jni_SynopJniBridge_rlGrpoAdvantages(
    JNIEnv *env,
    jclass cls,
    jlongArray group_ids,
    jfloatArray rewards,
    jboolean scale_by_std,
    jdouble eps,
    jfloatArray out_adv
) {
    (void)cls;
    if (group_ids == NULL || rewards == NULL || out_adv == NULL) {
        return (jint)SYNOP_ERR_NULL_POINTER;
    }
    jsize len = (*env)->GetArrayLength(env, group_ids);
    if (len <= 0 ||
        (*env)->GetArrayLength(env, rewards) != len ||
        (*env)->GetArrayLength(env, out_adv) < len) {
        return (jint)SYNOP_ERR_INVALID_ARG;
    }

    jlong *p_gids = (*env)->GetLongArrayElements(env, group_ids, NULL);
    if (p_gids == NULL) {
        return (jint)SYNOP_ERR_COMPUTE;
    }
    jfloat *p_rewards = (*env)->GetFloatArrayElements(env, rewards, NULL);
    if (p_rewards == NULL) {
        (*env)->ReleaseLongArrayElements(env, group_ids, p_gids, JNI_ABORT);
        return (jint)SYNOP_ERR_COMPUTE;
    }

    uint64_t stack_gids[64];
    float stack_adv[64];
    uint64_t *gids_u64 = stack_gids;
    float *adv_buf = stack_adv;
    bool heap_alloc = false;
    if (len > 64) {
        gids_u64 = (uint64_t *)malloc((size_t)len * sizeof(uint64_t));
        adv_buf = (float *)malloc((size_t)len * sizeof(float));
        if (gids_u64 == NULL || adv_buf == NULL) {
            free(adv_buf);
            free(gids_u64);
            (*env)->ReleaseFloatArrayElements(env, rewards, p_rewards, JNI_ABORT);
            (*env)->ReleaseLongArrayElements(env, group_ids, p_gids, JNI_ABORT);
            return (jint)SYNOP_ERR_COMPUTE;
        }
        heap_alloc = true;
    }

    for (jsize i = 0; i < len; ++i) {
        gids_u64[i] = (uint64_t)p_gids[i];
    }

    SynopStatus st = synop_rl_grpo_advantages(
        gids_u64,
        (const float *)p_rewards,
        (size_t)len,
        scale_by_std != JNI_FALSE,
        (double)eps,
        adv_buf
    );

    (*env)->ReleaseFloatArrayElements(env, rewards, p_rewards, JNI_ABORT);
    (*env)->ReleaseLongArrayElements(env, group_ids, p_gids, JNI_ABORT);

    if (st == SYNOP_OK) {
        (*env)->SetFloatArrayRegion(env, out_adv, 0, len, (const jfloat *)adv_buf);
    }

    if (heap_alloc) {
        free(adv_buf);
        free(gids_u64);
    }
    return (jint)st;
}

JNIEXPORT jlong JNICALL
Java_rs_synop_jni_SynopJniBridge_rlUniformReplayCreate(
    JNIEnv *env,
    jclass cls,
    jlong capacity
) {
    (void)env;
    (void)cls;
    if (capacity <= 0) {
        return (jlong)0;
    }
    SynopUniformReplayBufferHandle *handle = NULL;
    SynopStatus st = synop_rl_uniform_replay_new((size_t)capacity, 42u, &handle);
    if (st != SYNOP_OK || handle == NULL) {
        return (jlong)0;
    }
    return synop_replay_ptr_to_jlong(handle);
}

JNIEXPORT jint JNICALL
Java_rs_synop_jni_SynopJniBridge_rlUniformReplayPush(
    JNIEnv *env,
    jclass cls,
    jlong handle,
    jfloatArray obs,
    jfloatArray action,
    jfloat reward,
    jfloatArray next_obs,
    jboolean terminated,
    jboolean truncated
) {
    (void)cls;
    if (handle == 0 || obs == NULL || action == NULL || next_obs == NULL) {
        return (jint)SYNOP_ERR_NULL_POINTER;
    }
    jsize obs_len = (*env)->GetArrayLength(env, obs);
    jsize act_len = (*env)->GetArrayLength(env, action);
    jsize next_len = (*env)->GetArrayLength(env, next_obs);
    if (obs_len < 0 || act_len < 0 || next_len < 0) {
        return (jint)SYNOP_ERR_INVALID_ARG;
    }

    jfloat *p_obs = (obs_len > 0) ? (*env)->GetFloatArrayElements(env, obs, NULL) : NULL;
    if (obs_len > 0 && p_obs == NULL) {
        return (jint)SYNOP_ERR_COMPUTE;
    }
    jfloat *p_act = (act_len > 0) ? (*env)->GetFloatArrayElements(env, action, NULL) : NULL;
    if (act_len > 0 && p_act == NULL) {
        if (p_obs != NULL) (*env)->ReleaseFloatArrayElements(env, obs, p_obs, JNI_ABORT);
        return (jint)SYNOP_ERR_COMPUTE;
    }
    jfloat *p_next = (next_len > 0) ? (*env)->GetFloatArrayElements(env, next_obs, NULL) : NULL;
    if (next_len > 0 && p_next == NULL) {
        if (p_act != NULL) (*env)->ReleaseFloatArrayElements(env, action, p_act, JNI_ABORT);
        if (p_obs != NULL) (*env)->ReleaseFloatArrayElements(env, obs, p_obs, JNI_ABORT);
        return (jint)SYNOP_ERR_COMPUTE;
    }

    float empty_f32 = 0.0f;
    SynopStatus st = synop_rl_uniform_replay_push(
        synop_jlong_to_replay_ptr(handle),
        (p_obs != NULL) ? (const float *)p_obs : &empty_f32,
        (size_t)obs_len,
        (p_act != NULL) ? (const float *)p_act : &empty_f32,
        (size_t)act_len,
        (float)reward,
        (p_next != NULL) ? (const float *)p_next : &empty_f32,
        (size_t)next_len,
        terminated != JNI_FALSE,
        truncated != JNI_FALSE,
        0.0f,
        0.0f
    );

    if (p_next != NULL) (*env)->ReleaseFloatArrayElements(env, next_obs, p_next, JNI_ABORT);
    if (p_act != NULL) (*env)->ReleaseFloatArrayElements(env, action, p_act, JNI_ABORT);
    if (p_obs != NULL) (*env)->ReleaseFloatArrayElements(env, obs, p_obs, JNI_ABORT);
    return (jint)st;
}

JNIEXPORT jlong JNICALL
Java_rs_synop_jni_SynopJniBridge_rlUniformReplayLen(
    JNIEnv *env,
    jclass cls,
    jlong handle
) {
    (void)env;
    (void)cls;
    if (handle == 0) {
        return (jlong)-1;
    }
    size_t len = 0u;
    SynopStatus st = synop_rl_uniform_replay_len(synop_jlong_to_replay_ptr(handle), &len);
    if (st != SYNOP_OK) {
        return (jlong)-1;
    }
    return (jlong)len;
}

JNIEXPORT void JNICALL
Java_rs_synop_jni_SynopJniBridge_rlUniformReplayFree(
    JNIEnv *env,
    jclass cls,
    jlong handle
) {
    (void)env;
    (void)cls;
    if (handle != 0) {
        synop_rl_uniform_replay_free(synop_jlong_to_replay_ptr(handle));
    }
}

/* =========================================================================
 * SyncVecEnv JavaVM Callback Bridge
 * ========================================================================= */

static JavaVM *g_synop_jvm = NULL;

JNIEXPORT jint JNICALL
JNI_OnLoad(JavaVM *vm, void *reserved) {
    (void)reserved;
    g_synop_jvm = vm;
    return JNI_VERSION_1_6;
}

typedef struct JniVecEnvCtx {
    JavaVM *jvm;
    jobject callback_global_ref;
    jmethodID reset_mid;
    jmethodID step_mid;
} JniVecEnvCtx;

static inline jlong synop_vec_env_ptr_to_jlong(const SynopSyncVecEnvHandle *ptr) {
    return (jlong)(uint64_t)(uintptr_t)ptr;
}

static inline SynopSyncVecEnvHandle *synop_jlong_to_vec_env_ptr(jlong handle) {
    return (SynopSyncVecEnvHandle *)(uintptr_t)(uint64_t)handle;
}

static JNIEnv *synop_jni_get_env(JavaVM *jvm, bool *out_attached) {
    if (jvm == NULL || out_attached == NULL) {
        return NULL;
    }
    *out_attached = false;
    void *raw_env = NULL;
    jint rc = (*jvm)->GetEnv(jvm, &raw_env, JNI_VERSION_1_6);
    if (rc == JNI_OK && raw_env != NULL) {
        return (JNIEnv *)raw_env;
    }
    if (rc == JNI_EDETACHED) {
#ifdef __ANDROID__
        JNIEnv *attached_env = NULL;
        if ((*jvm)->AttachCurrentThread(jvm, &attached_env, NULL) == JNI_OK && attached_env != NULL) {
            *out_attached = true;
            return attached_env;
        }
#else
        if ((*jvm)->AttachCurrentThread(jvm, &raw_env, NULL) == JNI_OK && raw_env != NULL) {
            *out_attached = true;
            return (JNIEnv *)raw_env;
        }
#endif
    }
    return NULL;
}

static SynopStatus jni_vec_env_reset_thunk(
    size_t env_idx,
    bool has_seed,
    uint64_t seed,
    void *user_data,
    float *out_obs,
    size_t obs_dim
) {
    JniVecEnvCtx *ctx = (JniVecEnvCtx *)user_data;
    if (ctx == NULL || ctx->jvm == NULL || ctx->callback_global_ref == NULL || out_obs == NULL) {
        return SYNOP_ERR_NULL_POINTER;
    }
    if (obs_dim > (size_t)INT32_MAX || env_idx > (size_t)INT32_MAX) {
        return SYNOP_ERR_INVALID_ARG;
    }

    bool attached = false;
    JNIEnv *env = synop_jni_get_env(ctx->jvm, &attached);
    if (env == NULL) {
        return SYNOP_ERR_RL;
    }

    SynopStatus result = SYNOP_OK;
    jfloatArray j_out_obs = (*env)->NewFloatArray(env, (jsize)obs_dim);
    if (j_out_obs == NULL) {
        if ((*env)->ExceptionCheck(env)) {
            (*env)->ExceptionClear(env);
        }
        result = SYNOP_ERR_RL;
    } else {
        jint rc = (*env)->CallIntMethod(
            env,
            ctx->callback_global_ref,
            ctx->reset_mid,
            (jint)env_idx,
            has_seed ? JNI_TRUE : JNI_FALSE,
            (jlong)seed,
            j_out_obs
        );
        if ((*env)->ExceptionCheck(env)) {
            (*env)->ExceptionClear(env);
            result = SYNOP_ERR_RL;
        } else if (rc != (jint)SYNOP_OK) {
            result = (SynopStatus)rc;
        } else {
            (*env)->GetFloatArrayRegion(env, j_out_obs, 0, (jsize)obs_dim, (jfloat *)out_obs);
            if ((*env)->ExceptionCheck(env)) {
                (*env)->ExceptionClear(env);
                result = SYNOP_ERR_RL;
            }
        }
        (*env)->DeleteLocalRef(env, j_out_obs);
    }

    if (attached) {
        (*ctx->jvm)->DetachCurrentThread(ctx->jvm);
    }
    return result;
}

static SynopStatus jni_vec_env_step_thunk(
    size_t env_idx,
    const float *action,
    size_t action_dim,
    void *user_data,
    float *out_obs,
    size_t obs_dim,
    float *out_reward,
    bool *out_terminated,
    bool *out_truncated
) {
    JniVecEnvCtx *ctx = (JniVecEnvCtx *)user_data;
    if (ctx == NULL || ctx->jvm == NULL || ctx->callback_global_ref == NULL ||
        action == NULL || out_obs == NULL ||
        out_reward == NULL || out_terminated == NULL || out_truncated == NULL) {
        return SYNOP_ERR_NULL_POINTER;
    }
    if (obs_dim > (size_t)INT32_MAX || action_dim > (size_t)INT32_MAX || env_idx > (size_t)INT32_MAX) {
        return SYNOP_ERR_INVALID_ARG;
    }

    bool attached = false;
    JNIEnv *env = synop_jni_get_env(ctx->jvm, &attached);
    if (env == NULL) {
        return SYNOP_ERR_RL;
    }

    SynopStatus result = SYNOP_OK;
    jfloatArray j_action = (*env)->NewFloatArray(env, (jsize)action_dim);
    jfloatArray j_out_obs = (j_action != NULL) ? (*env)->NewFloatArray(env, (jsize)obs_dim) : NULL;
    jfloatArray j_out_rf = (j_out_obs != NULL) ? (*env)->NewFloatArray(env, 3) : NULL;

    if (j_action == NULL || j_out_obs == NULL || j_out_rf == NULL) {
        if ((*env)->ExceptionCheck(env)) {
            (*env)->ExceptionClear(env);
        }
        result = SYNOP_ERR_RL;
    } else {
        (*env)->SetFloatArrayRegion(env, j_action, 0, (jsize)action_dim, (const jfloat *)action);
        if ((*env)->ExceptionCheck(env)) {
            (*env)->ExceptionClear(env);
            result = SYNOP_ERR_RL;
        } else {
            jint rc = (*env)->CallIntMethod(
                env,
                ctx->callback_global_ref,
                ctx->step_mid,
                (jint)env_idx,
                j_action,
                j_out_obs,
                j_out_rf
            );
            if ((*env)->ExceptionCheck(env)) {
                (*env)->ExceptionClear(env);
                result = SYNOP_ERR_RL;
            } else if (rc != (jint)SYNOP_OK) {
                result = (SynopStatus)rc;
            } else {
                jfloat rf[3] = { 0.0f, 0.0f, 0.0f };
                (*env)->GetFloatArrayRegion(env, j_out_obs, 0, (jsize)obs_dim, (jfloat *)out_obs);
                (*env)->GetFloatArrayRegion(env, j_out_rf, 0, 3, rf);
                if ((*env)->ExceptionCheck(env)) {
                    (*env)->ExceptionClear(env);
                    result = SYNOP_ERR_RL;
                } else {
                    *out_reward = (float)rf[0];
                    *out_terminated = (rf[1] != 0.0f);
                    *out_truncated = (rf[2] != 0.0f);
                }
            }
        }
    }

    if (j_out_rf != NULL) (*env)->DeleteLocalRef(env, j_out_rf);
    if (j_out_obs != NULL) (*env)->DeleteLocalRef(env, j_out_obs);
    if (j_action != NULL) (*env)->DeleteLocalRef(env, j_action);

    if (attached) {
        (*ctx->jvm)->DetachCurrentThread(ctx->jvm);
    }
    return result;
}

static void jni_vec_env_drop_thunk(void *user_data) {
    JniVecEnvCtx *ctx = (JniVecEnvCtx *)user_data;
    if (ctx == NULL) {
        return;
    }
    if (ctx->jvm != NULL && ctx->callback_global_ref != NULL) {
        bool attached = false;
        JNIEnv *env = synop_jni_get_env(ctx->jvm, &attached);
        if (env != NULL) {
            (*env)->DeleteGlobalRef(env, ctx->callback_global_ref);
            if (attached) {
                (*ctx->jvm)->DetachCurrentThread(ctx->jvm);
            }
        }
    }
    free(ctx);
}

JNIEXPORT jint JNICALL
Java_rs_synop_jni_SynopJniBridge_rlSyncVecEnvCreate(
    JNIEnv *env,
    jclass cls,
    jint num_envs,
    jint obs_dim,
    jint action_dim,
    jobject callback,
    jlongArray out_handle
) {
    (void)cls;
    SynopStatus out_st = synop_validate_out_handle_array(env, out_handle);
    if (out_st != SYNOP_OK) {
        return (jint)out_st;
    }
    jlong zero = 0;
    if (callback == NULL) {
        (*env)->SetLongArrayRegion(env, out_handle, 0, 1, &zero);
        return (jint)SYNOP_ERR_NULL_POINTER;
    }
    if (num_envs <= 0 || obs_dim <= 0 || action_dim <= 0) {
        (*env)->SetLongArrayRegion(env, out_handle, 0, 1, &zero);
        return (jint)SYNOP_ERR_INVALID_ARG;
    }

    JavaVM *jvm = g_synop_jvm;
    if (jvm == NULL) {
        if ((*env)->GetJavaVM(env, &jvm) != JNI_OK || jvm == NULL) {
            (*env)->SetLongArrayRegion(env, out_handle, 0, 1, &zero);
            return (jint)SYNOP_ERR_RL;
        }
    }

    jclass cb_cls = (*env)->GetObjectClass(env, callback);
    if (cb_cls == NULL) {
        if ((*env)->ExceptionCheck(env)) {
            (*env)->ExceptionClear(env);
        }
        (*env)->SetLongArrayRegion(env, out_handle, 0, 1, &zero);
        return (jint)SYNOP_ERR_RL;
    }

    jmethodID reset_mid = (*env)->GetMethodID(env, cb_cls, "onReset", "(IZJ[F)I");
    jmethodID step_mid = (reset_mid != NULL)
        ? (*env)->GetMethodID(env, cb_cls, "onStep", "(I[F[F[F)I")
        : NULL;
    (*env)->DeleteLocalRef(env, cb_cls);
    if (reset_mid == NULL || step_mid == NULL) {
        if ((*env)->ExceptionCheck(env)) {
            (*env)->ExceptionClear(env);
        }
        (*env)->SetLongArrayRegion(env, out_handle, 0, 1, &zero);
        return (jint)SYNOP_ERR_RL;
    }

    JniVecEnvCtx *ctx = (JniVecEnvCtx *)calloc(1u, sizeof(JniVecEnvCtx));
    if (ctx == NULL) {
        (*env)->SetLongArrayRegion(env, out_handle, 0, 1, &zero);
        return (jint)SYNOP_ERR_COMPUTE;
    }
    ctx->jvm = jvm;
    ctx->reset_mid = reset_mid;
    ctx->step_mid = step_mid;
    ctx->callback_global_ref = (*env)->NewGlobalRef(env, callback);
    if (ctx->callback_global_ref == NULL) {
        if ((*env)->ExceptionCheck(env)) {
            (*env)->ExceptionClear(env);
        }
        free(ctx);
        (*env)->SetLongArrayRegion(env, out_handle, 0, 1, &zero);
        return (jint)SYNOP_ERR_RL;
    }

    SynopSyncVecEnvHandle *handle = NULL;
    SynopStatus st = synop_rl_sync_vec_env_new(
        (size_t)num_envs,
        (size_t)obs_dim,
        (size_t)action_dim,
        jni_vec_env_reset_thunk,
        jni_vec_env_step_thunk,
        (void *)ctx,
        jni_vec_env_drop_thunk,
        &handle
    );
    if (st != SYNOP_OK || handle == NULL) {
        (*env)->DeleteGlobalRef(env, ctx->callback_global_ref);
        free(ctx);
        (*env)->SetLongArrayRegion(env, out_handle, 0, 1, &zero);
        return (jint)((st == SYNOP_OK) ? SYNOP_ERR_RL : st);
    }

    jlong hval = synop_vec_env_ptr_to_jlong(handle);
    (*env)->SetLongArrayRegion(env, out_handle, 0, 1, &hval);
    return (jint)SYNOP_OK;
}

JNIEXPORT jint JNICALL
Java_rs_synop_jni_SynopJniBridge_rlSyncVecEnvResetAll(
    JNIEnv *env,
    jclass cls,
    jlong handle,
    jboolean has_seed,
    jlong seed,
    jfloatArray out_obs_flat
) {
    (void)cls;
    if (handle == 0 || out_obs_flat == NULL) {
        return (jint)SYNOP_ERR_NULL_POINTER;
    }

    SynopSyncVecEnvHandle *venv = synop_jlong_to_vec_env_ptr(handle);
    size_t num_envs = 0u;
    size_t obs_dim = 0u;
    SynopStatus st = synop_rl_sync_vec_env_num_envs(venv, &num_envs);
    if (st == SYNOP_OK) {
        st = synop_rl_sync_vec_env_obs_dim(venv, &obs_dim);
    }
    if (st != SYNOP_OK) {
        return (jint)st;
    }
    if (num_envs == 0u || obs_dim == 0u || obs_dim > (size_t)INT32_MAX / num_envs) {
        return (jint)SYNOP_ERR_INVALID_ARG;
    }
    size_t expected_obs = num_envs * obs_dim;

    jsize out_len = (*env)->GetArrayLength(env, out_obs_flat);
    if (out_len < 0 || (size_t)out_len < expected_obs) {
        return (jint)SYNOP_ERR_INVALID_ARG;
    }

    float stack_obs[64];
    float *obs_buf = (expected_obs <= 64u)
        ? stack_obs
        : (float *)malloc(expected_obs * sizeof(float));
    if (obs_buf == NULL) {
        return (jint)SYNOP_ERR_COMPUTE;
    }

    st = synop_rl_sync_vec_env_reset_all(
        venv,
        has_seed != JNI_FALSE,
        (uint64_t)seed,
        obs_buf,
        expected_obs
    );
    if (st == SYNOP_OK) {
        (*env)->SetFloatArrayRegion(env, out_obs_flat, 0, (jsize)expected_obs, (const jfloat *)obs_buf);
    }

    if (obs_buf != stack_obs) {
        free(obs_buf);
    }
    return (jint)st;
}

JNIEXPORT jint JNICALL
Java_rs_synop_jni_SynopJniBridge_rlSyncVecEnvStepAll(
    JNIEnv *env,
    jclass cls,
    jlong handle,
    jfloatArray actions_flat,
    jfloatArray out_obs_flat,
    jfloatArray out_rewards,
    jbyteArray out_terminated,
    jbyteArray out_truncated
) {
    (void)cls;
    if (handle == 0 || actions_flat == NULL || out_obs_flat == NULL ||
        out_rewards == NULL || out_terminated == NULL || out_truncated == NULL) {
        return (jint)SYNOP_ERR_NULL_POINTER;
    }

    SynopSyncVecEnvHandle *venv = synop_jlong_to_vec_env_ptr(handle);
    size_t num_envs = 0u;
    size_t obs_dim = 0u;
    size_t action_dim = 0u;
    SynopStatus st = synop_rl_sync_vec_env_num_envs(venv, &num_envs);
    if (st == SYNOP_OK) st = synop_rl_sync_vec_env_obs_dim(venv, &obs_dim);
    if (st == SYNOP_OK) st = synop_rl_sync_vec_env_action_dim(venv, &action_dim);
    if (st != SYNOP_OK) {
        return (jint)st;
    }
    if (num_envs == 0u || obs_dim == 0u || action_dim == 0u ||
        num_envs > (size_t)INT32_MAX ||
        obs_dim > (size_t)INT32_MAX / num_envs ||
        action_dim > (size_t)INT32_MAX / num_envs) {
        return (jint)SYNOP_ERR_INVALID_ARG;
    }

    size_t expected_act = num_envs * action_dim;
    size_t expected_obs = num_envs * obs_dim;

    jsize act_len = (*env)->GetArrayLength(env, actions_flat);
    jsize obs_len = (*env)->GetArrayLength(env, out_obs_flat);
    jsize rew_len = (*env)->GetArrayLength(env, out_rewards);
    jsize term_len = (*env)->GetArrayLength(env, out_terminated);
    jsize trunc_len = (*env)->GetArrayLength(env, out_truncated);
    if (act_len < 0 || (size_t)act_len != expected_act ||
        obs_len < 0 || (size_t)obs_len < expected_obs ||
        rew_len < 0 || (size_t)rew_len < num_envs ||
        term_len < 0 || (size_t)term_len < num_envs ||
        trunc_len < 0 || (size_t)trunc_len < num_envs) {
        return (jint)SYNOP_ERR_INVALID_ARG;
    }

    float stack_act[64];
    float stack_obs[64];
    SynopRlEnvStepInfo stack_steps[16];
    jfloat stack_rew[16];
    jbyte stack_term[16];
    jbyte stack_trunc[16];

    float *act_buf = (expected_act <= 64u) ? stack_act : (float *)malloc(expected_act * sizeof(float));
    float *obs_buf = (expected_obs <= 64u) ? stack_obs : (float *)malloc(expected_obs * sizeof(float));
    SynopRlEnvStepInfo *steps_buf = (num_envs <= 16u)
        ? stack_steps
        : (SynopRlEnvStepInfo *)malloc(num_envs * sizeof(SynopRlEnvStepInfo));
    jfloat *rew_buf = (num_envs <= 16u) ? stack_rew : (jfloat *)malloc(num_envs * sizeof(jfloat));
    jbyte *term_buf = (num_envs <= 16u) ? stack_term : (jbyte *)malloc(num_envs * sizeof(jbyte));
    jbyte *trunc_buf = (num_envs <= 16u) ? stack_trunc : (jbyte *)malloc(num_envs * sizeof(jbyte));

    if (act_buf == NULL || obs_buf == NULL || steps_buf == NULL ||
        rew_buf == NULL || term_buf == NULL || trunc_buf == NULL) {
        if (trunc_buf != NULL && trunc_buf != stack_trunc) free(trunc_buf);
        if (term_buf != NULL && term_buf != stack_term) free(term_buf);
        if (rew_buf != NULL && rew_buf != stack_rew) free(rew_buf);
        if (steps_buf != NULL && steps_buf != stack_steps) free(steps_buf);
        if (obs_buf != NULL && obs_buf != stack_obs) free(obs_buf);
        if (act_buf != NULL && act_buf != stack_act) free(act_buf);
        return (jint)SYNOP_ERR_COMPUTE;
    }

    (*env)->GetFloatArrayRegion(env, actions_flat, 0, (jsize)expected_act, (jfloat *)act_buf);
    memset(steps_buf, 0, num_envs * sizeof(SynopRlEnvStepInfo));

    st = synop_rl_sync_vec_env_step_all(
        venv,
        act_buf,
        expected_act,
        obs_buf,
        expected_obs,
        steps_buf,
        num_envs
    );

    if (st == SYNOP_OK) {
        for (size_t i = 0u; i < num_envs; ++i) {
            rew_buf[i] = (jfloat)steps_buf[i].reward;
            term_buf[i] = (jbyte)(steps_buf[i].terminated != 0u ? 1 : 0);
            trunc_buf[i] = (jbyte)(steps_buf[i].truncated != 0u ? 1 : 0);
        }
        (*env)->SetFloatArrayRegion(env, out_obs_flat, 0, (jsize)expected_obs, (const jfloat *)obs_buf);
        (*env)->SetFloatArrayRegion(env, out_rewards, 0, (jsize)num_envs, rew_buf);
        (*env)->SetByteArrayRegion(env, out_terminated, 0, (jsize)num_envs, term_buf);
        (*env)->SetByteArrayRegion(env, out_truncated, 0, (jsize)num_envs, trunc_buf);
    }

    if (trunc_buf != stack_trunc) free(trunc_buf);
    if (term_buf != stack_term) free(term_buf);
    if (rew_buf != stack_rew) free(rew_buf);
    if (steps_buf != stack_steps) free(steps_buf);
    if (obs_buf != stack_obs) free(obs_buf);
    if (act_buf != stack_act) free(act_buf);
    return (jint)st;
}

JNIEXPORT void JNICALL
Java_rs_synop_jni_SynopJniBridge_rlSyncVecEnvFree(
    JNIEnv *env,
    jclass cls,
    jlong handle
) {
    (void)env;
    (void)cls;
    if (handle != 0) {
        synop_rl_sync_vec_env_free(synop_jlong_to_vec_env_ptr(handle));
    }
}
