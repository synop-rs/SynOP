/* Pure ISO C99 ABI subheader for SynOP Interop Axis 1 (`synop-translate`):
 * Central Hub Canonical Model IR, DialectVerifier, Bidirectional Weight/Layout Translator,
 * Multi-Target 7-Dialect Code Emitter, Live Numerical Equivalence Oracle, and RewriteRegistry.
 * Included inside `synop_c.h` (or standalone).
 * Passes `gcc -std=c99 -Wall -Wextra -Werror -pedantic` and
 * `g++ -std=c++20 -Wall -Wextra -Werror -fno-exceptions -fno-rtti`. */
#ifndef SYNOP_C_TRANSLATE_H_
#define SYNOP_C_TRANSLATE_H_

#ifndef SYNOP_C_H_
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "synop_c.h"
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* 1. 2 Fixed-Layout POD Structs matching `crates/synop-ffi/src/translate.rs`. */

typedef struct SynopEquivalenceReport {
    uint32_t passed;
    uint32_t _pad0;
    uint64_t num_elements;
    uint64_t non_finite_count;
    double max_abs_err;
    double max_rel_err;
    double cosine_similarity;
} SynopEquivalenceReport;
SYNOP_STATIC_ASSERT(sizeof(SynopEquivalenceReport) == 48, "SynopEquivalenceReport size");

typedef struct SynopHubCertSummary {
    uint32_t certified;
    uint32_t all_finite;
    uint32_t grad_check_passed;
    uint32_t norm_has_critical;
    uint64_t dims_tested_count;
    double grad_max_rel_err;
} SynopHubCertSummary;
SYNOP_STATIC_ASSERT(sizeof(SynopHubCertSummary) == 32, "SynopHubCertSummary size");

/* 2. 20 Pure C99 ABI Symbols for `synop-translate`.
 * Every `char** out_*` string is heap-allocated by Rust and MUST be released via
 * `synop_string_free(char* ptr)` (declared in `synop_c.h`). */

SynopStatus synop_translate_supported_dialects_json(char** out_json);

SynopStatus synop_translate_supported_hf_families_json(char** out_json);

SynopStatus synop_translate_ingest_hf_config(
    const char* config_json,
    const char* model_name_opt,
    char** out_ir_json
);

SynopStatus synop_translate_purify_and_verify(
    const char* ir_json,
    char** out_report_json
);

SynopStatus synop_translate_transpile_ir(
    const char* ir_json,
    const char* target_dialect,
    char** out_receipt_json
);

SynopStatus synop_translate_transpile_hf_config(
    const char* config_json,
    const char* target_dialect,
    const char* model_name_opt,
    char** out_receipt_json
);

SynopStatus synop_translate_weave_all(
    const char* ir_json,
    char** out_woven_json
);

SynopStatus synop_translate_build_weight_plan(
    const char* ir_json,
    const char* target_dialect,
    char** out_plan_json,
    char** out_python_script
);

SynopStatus synop_translate_transpose_2d_f32(
    const float* src,
    size_t rows,
    size_t cols,
    float* dst,
    size_t dst_len
);

SynopStatus synop_translate_transpose_oihw_to_hwio_f32(
    const float* src,
    size_t o,
    size_t i,
    size_t kh,
    size_t kw,
    float* dst,
    size_t dst_len
);

SynopStatus synop_translate_transpose_hwio_to_oihw_f32(
    const float* src,
    size_t kh,
    size_t kw,
    size_t i,
    size_t o,
    float* dst,
    size_t dst_len
);

SynopStatus synop_translate_split_fused_qkv_f32(
    const float* src,
    size_t q_dim,
    size_t k_dim,
    size_t v_dim,
    size_t in_dim,
    float* out_q,
    float* out_k,
    float* out_v
);

SynopStatus synop_translate_fuse_qkv_f32(
    const float* q,
    const float* k,
    const float* v,
    size_t q_dim,
    size_t k_dim,
    size_t v_dim,
    size_t in_dim,
    float* dst,
    size_t dst_len
);

SynopStatus synop_translate_rope_interleaved_to_half_f32(
    const float* src,
    size_t num_heads,
    size_t head_dim,
    size_t in_dim,
    float* dst,
    size_t dst_len
);

SynopStatus synop_translate_rope_half_to_interleaved_f32(
    const float* src,
    size_t num_heads,
    size_t head_dim,
    size_t in_dim,
    float* dst,
    size_t dst_len
);

SynopStatus synop_translate_verify_equivalence_f32(
    const float* source_out,
    const float* target_out,
    size_t len,
    double rtol,
    double atol,
    SynopEquivalenceReport* out_report
);

SynopStatus synop_translate_certify_model_hub(
    const char* ir_json,
    const size_t* batch_dims,
    size_t dims_len,
    uint64_t seed,
    SynopHubCertSummary* out_summary,
    char** out_json_opt
);

SynopStatus synop_translate_list_rewrite_ops_json(char** out_json);

SynopStatus synop_translate_symbol_through_hub_json(
    const char* source_dialect,
    const char* symbol,
    const char* target_dialect,
    char** out_rule_json
);

SynopStatus synop_translate_kwarg_through_hub_json(
    const char* source_dialect,
    const char* canonical_op,
    const char* kwarg,
    const char* target_dialect,
    char** out_proj_json
);

#ifdef __cplusplus
}
#endif

#endif /* SYNOP_C_TRANSLATE_H_ */
