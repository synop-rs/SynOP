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

    printf("[C99 pedantic smoke] PASS (ABI=0x%08x, ops=%u)\n",
           synop_abi_version(), synop_core_op_count());
    return 0;
}
