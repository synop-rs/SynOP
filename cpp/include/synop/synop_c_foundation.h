/* Pure C99 ABI subheader for SynOP Stage 1 Foundation Layer (`synop-dtype` + `synop-opschema`).
 * Included inside `synop_c.h` after `SynopStatus` and `synop_abi.h`.
 * Passes `gcc -std=c99 -Wall -Wextra -Werror -pedantic` and
 * `g++ -std=c++20 -Wall -Wextra -Werror -fno-exceptions -fno-rtti`. */
#ifndef SYNOP_C_FOUNDATION_H_
#define SYNOP_C_FOUNDATION_H_

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "synop_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Foundation #1: `synop-dtype` POD Structs & Opaque Handles
 * ============================================================================ */

/* Opaque 8-byte RAII handle owning a Rust `synop_dtype::PhiloxRng`. */
typedef struct SynopPhiloxRngHandle SynopPhiloxRngHandle;

typedef struct SynopDTypeInfo {
    char canonical_name[64];
    char category[32];
    uint32_t bit_width;
    uint32_t byte_size;
    uint8_t is_floating;
    uint8_t is_integer;
    uint8_t is_complex;
    uint8_t is_signed;
    uint8_t is_fp8;
    uint8_t _pad[3];
} SynopDTypeInfo;
SYNOP_STATIC_ASSERT(sizeof(SynopDTypeInfo) == 112, "SynopDTypeInfo size");

typedef struct SynopFloatSpecInfo {
    char name[32];
    uint32_t exp_bits;
    uint32_t mantissa_bits;
    int32_t bias;
    uint32_t total_bits;
    int32_t min_exponent;
    int32_t max_exponent;
    uint8_t is_sub_byte;
    uint8_t has_inf;
    uint8_t has_nan;
    uint8_t supports_subnormal;
    uint8_t is_signed;
    uint8_t _pad[3];
} SynopFloatSpecInfo;
SYNOP_STATIC_ASSERT(sizeof(SynopFloatSpecInfo) == 64, "SynopFloatSpecInfo size");

typedef struct SynopFloatSpecLimitsInfo {
    char default_rounding[32];
    double max_finite_f32;
    double min_normal_f32;
    uint32_t total_bits;
    int32_t min_exponent;
    int32_t max_exponent;
    uint32_t min_normal_bits;
    uint32_t max_finite_bits;
    uint32_t lowest_finite_bits;
    uint32_t min_subnormal_bits;
    uint32_t pos_inf_bits;
    uint32_t neg_inf_bits;
    uint32_t canonical_nan_bits;
    uint8_t has_min_subnormal;
    uint8_t has_pos_inf;
    uint8_t has_neg_inf;
    uint8_t has_canonical_nan;
    uint8_t _pad[4];
} SynopFloatSpecLimitsInfo;
SYNOP_STATIC_ASSERT(sizeof(SynopFloatSpecLimitsInfo) == 96, "SynopFloatSpecLimitsInfo size");

typedef struct SynopQuantBlockSpecInfo {
    char scheme[32];
    char scale_granularity[32];
    char scale_storage[32];
    uint32_t block_elements;
    uint32_t data_block_bytes;
    uint32_t alignment_bytes;
} SynopQuantBlockSpecInfo;
SYNOP_STATIC_ASSERT(sizeof(SynopQuantBlockSpecInfo) == 108, "SynopQuantBlockSpecInfo size");

typedef struct SynopQuantSliceVerdict {
    char kind[32];
    uint64_t start_block;
    uint64_t num_blocks;
    uint64_t data_byte_offset;
    uint64_t elem_trim_left;
    uint64_t elem_trim_right;
} SynopQuantSliceVerdict;
SYNOP_STATIC_ASSERT(sizeof(SynopQuantSliceVerdict) == 72, "SynopQuantSliceVerdict size");

typedef struct SynopNvfp4TwoLevelScales {
    double global_scale;
    uint32_t block_scale_bits;
    uint32_t _pad;
} SynopNvfp4TwoLevelScales;
SYNOP_STATIC_ASSERT(sizeof(SynopNvfp4TwoLevelScales) == 16, "SynopNvfp4TwoLevelScales size");

typedef struct SynopComplex128Pair {
    double re;
    double im;
} SynopComplex128Pair;
SYNOP_STATIC_ASSERT(sizeof(SynopComplex128Pair) == 16, "SynopComplex128Pair size");

typedef struct SynopRngDomains {
    uint64_t weight_init;
    uint64_t dropout;
    uint64_t diffusion_init;
    uint64_t diffusion_step;
    uint64_t diffusion_timestep;
    uint64_t dlm_corrupt;
    uint64_t dlm_sample;
    uint64_t dlm_remask;
    uint64_t token_sample;
    uint64_t spec_verify;
    uint64_t data_shuffle;
    uint64_t sketch_linalg;
    uint64_t telemetry;
} SynopRngDomains;
SYNOP_STATIC_ASSERT(sizeof(SynopRngDomains) == 104, "SynopRngDomains size");

typedef struct SynopDTypeCodecCatalog {
    uint32_t complex32_bytes;
    uint32_t complex64_bytes;
    uint32_t complex128_bytes;
    uint32_t complex256_bytes;
    uint32_t gguf_q4_0_block_bytes;
    uint32_t gguf_q8_0_block_bytes;
    uint32_t gguf_q4_k_block_bytes;
    uint32_t gguf_q5_k_block_bytes;
    uint32_t gguf_q6_k_block_bytes;
    uint32_t gguf_iq2_xxs_block_bytes;
    uint32_t gguf_iq4_nl_block_bytes;
    uint32_t dtype_tag_bytes;
    uint32_t storage_format_tag_bytes;
} SynopDTypeCodecCatalog;
SYNOP_STATIC_ASSERT(sizeof(SynopDTypeCodecCatalog) == 52, "SynopDTypeCodecCatalog size");

/* ============================================================================
 * Foundation #2: `synop-opschema` POD Structs
 * ============================================================================ */

typedef struct SynopOpDescriptorInfo {
    uint32_t opcode;
    uint32_t arity_in;
    uint32_t arity_out;
    uint32_t arg_count;
    uint32_t return_count;
    uint32_t _pad;
    uint64_t flags;
    char name[64];
    char qualified_name[96];
    char op_namespace[32];
    char domain[48];
    char adjoint_policy[64];
    char doc[256];
} SynopOpDescriptorInfo;
SYNOP_STATIC_ASSERT(sizeof(SynopOpDescriptorInfo) == 592, "SynopOpDescriptorInfo size");

typedef struct SynopOpNumericPolicyInfo {
    uint64_t low_prec_allow_mask;
    uint32_t fp32_coord_operand_mask;
    uint32_t _pad;
    char input_promote_rule[48];
    char coord_and_aux_guard[48];
    char fwd_accum_dtype[32];
    char bwd_accum_dtype[32];
    char min_reduce_dtype[32];
} SynopOpNumericPolicyInfo;
SYNOP_STATIC_ASSERT(sizeof(SynopOpNumericPolicyInfo) == 208, "SynopOpNumericPolicyInfo size");

typedef struct SynopOpDetailsInfo {
    uint32_t opcode;
    uint32_t arg_count;
    uint32_t return_count;
    uint32_t _pad;
    char name[64];
    char qualified_name[96];
    char domain[48];
    char adjoint_policy[64];
    char args_summary[256];
    char returns_summary[256];
    char doc[256];
} SynopOpDetailsInfo;
SYNOP_STATIC_ASSERT(sizeof(SynopOpDetailsInfo) == 1056, "SynopOpDetailsInfo size");

typedef struct SynopInferredTensorMeta {
    int64_t dims[8];
    uint32_t rank;
    uint32_t _pad;
    char format[64];
} SynopInferredTensorMeta;
SYNOP_STATIC_ASSERT(sizeof(SynopInferredTensorMeta) == 136, "SynopInferredTensorMeta size");

typedef struct SynopCompileContextCheck {
    char stance[32];
    char exec_mode[32];
    char sdpa_pref[32];
    char denormal_mode[32];
    uint8_t allows_recompile;
    uint8_t is_lazy;
    uint8_t _pad[2];
} SynopCompileContextCheck;
SYNOP_STATIC_ASSERT(sizeof(SynopCompileContextCheck) == 132, "SynopCompileContextCheck size");

typedef struct SynopOpSchemaSlotCatalog {
    uint32_t schema_abi_version;
    uint32_t core_op_table_len;
    uint32_t core_op_slots_len;
    uint32_t active_slot_count;
    uint32_t path_id_bytes;
    uint32_t region_id_bytes;
    uint32_t sharding_spec_id_bytes;
    uint32_t sym_dim_id_bytes;
    uint32_t alias_group_id_bytes;
} SynopOpSchemaSlotCatalog;
SYNOP_STATIC_ASSERT(sizeof(SynopOpSchemaSlotCatalog) == 36, "SynopOpSchemaSlotCatalog size");

/* ============================================================================
 * Foundation #1: `synop-dtype` Functions
 * ============================================================================ */

size_t synop_dtype_count(void);
SynopStatus synop_dtype_name_at(
    size_t idx,
    char* out_buf,
    size_t buf_cap,
    size_t* out_len
);
SynopStatus synop_dtype_info(
    const char* name_cstr,
    SynopDTypeInfo* out_info
);
SynopStatus synop_dtype_classify_cast(
    const char* src_cstr,
    const char* dst_cstr,
    char* out_buf,
    size_t buf_cap,
    size_t* out_len
);
SynopStatus synop_dtype_category(
    const char* name_cstr,
    char* out_buf,
    size_t buf_cap,
    size_t* out_len
);

SynopStatus synop_dtype_float_spec_info(
    const char* name_cstr,
    SynopFloatSpecInfo* out
);
SynopStatus synop_dtype_float_spec_limits(
    const char* name_cstr,
    SynopFloatSpecLimitsInfo* out
);
SynopStatus synop_dtype_softfloat_roundtrip_f32(
    const char* spec_name,
    float value,
    float* out_val
);
SynopStatus synop_dtype_softfloat_roundtrip_f32_slice(
    const char* spec_name,
    const char* rounding_mode,
    const float* values,
    size_t len,
    float* out_values
);

size_t synop_dtype_quant_scheme_count(void);
SynopStatus synop_dtype_quant_scheme_name_at(
    size_t idx,
    char* out_buf,
    size_t buf_cap,
    size_t* out_len
);
SynopStatus synop_dtype_quant_block_spec(
    const char* scheme,
    SynopQuantBlockSpecInfo* out
);
SynopStatus synop_dtype_quant_required_sizes(
    const char* scheme,
    size_t numel,
    size_t* out_data_bytes,
    size_t* out_scale_f32s
);
SynopStatus synop_dtype_quantize_block_f32(
    const char* scheme,
    const float* values,
    size_t len,
    uint8_t* out_data,
    size_t data_cap,
    size_t* out_data_len,
    float* out_scales,
    size_t scales_cap,
    size_t* out_scales_len
);
SynopStatus synop_dtype_dequantize_block_f32(
    const char* scheme,
    const uint8_t* data,
    size_t data_len,
    const float* scales,
    size_t scales_len,
    float* out_values,
    size_t numel
);
SynopStatus synop_dtype_quantized_dot_f32(
    const char* scheme,
    const uint8_t* data,
    size_t data_len,
    const float* scales,
    size_t scales_len,
    const float* rhs,
    size_t rhs_len,
    double* out_dot
);
SynopStatus synop_dtype_validate_quant_inner_dim(
    const char* scheme,
    uint64_t inner_dim
);
SynopStatus synop_dtype_validate_quant_slice(
    const char* scheme,
    uint64_t inner_offset,
    uint64_t inner_len,
    bool allow_lazy_dequant,
    SynopQuantSliceVerdict* out_verdict
);
bool synop_dtype_custom_quant_exists(uint16_t id);

SynopStatus synop_dtype_pack_bitpacked1(
    const float* values,
    size_t len,
    float threshold,
    uint64_t* out_words,
    size_t words_cap,
    size_t* out_word_count,
    uint64_t* out_active_count
);
SynopStatus synop_dtype_unpack_bitpacked1(
    const uint64_t* words,
    size_t word_count,
    size_t num_bits,
    float* out_values,
    size_t out_cap
);
SynopStatus synop_dtype_iter_active_bits(
    uint64_t word,
    uint32_t* out_indices,
    size_t cap,
    size_t* out_count
);
SynopStatus synop_dtype_surrogate_grad(
    const char* kind,
    float x,
    float alpha,
    bool use_default_alpha,
    float threshold,
    float* out_grad
);

SynopStatus synop_dtype_compute_fp8_scale(
    float amax,
    const char* target_dtype,
    int32_t margin_exp2,
    float* out_scale
);
SynopStatus synop_dtype_compute_nvfp4_two_level_scales(
    float tensor_amax,
    float block_amax,
    SynopNvfp4TwoLevelScales* out
);
SynopStatus synop_dtype_reduce_amax_history(
    const float* history,
    size_t len,
    const char* algo,
    float ema_decay,
    float* out_amax
);
SynopStatus synop_dtype_cast_dense_bytes(
    const uint8_t* src,
    size_t src_len,
    const char* src_dtype,
    const char* dst_dtype,
    uint8_t* dst,
    size_t dst_cap,
    size_t* out_dst_len
);

SynopStatus synop_dtype_encode_fp4_e2m1_x2(
    const float* src,
    size_t src_len,
    uint8_t* dst,
    size_t dst_cap,
    size_t* out_dst_len
);
SynopStatus synop_dtype_decode_fp4_e2m1_x2(
    const uint8_t* src,
    size_t src_len,
    float* dst,
    size_t dst_cap,
    size_t* out_dst_len
);
SynopStatus synop_dtype_complex_mul_f64(
    double a_re,
    double a_im,
    double b_re,
    double b_im,
    SynopComplex128Pair* out
);
SynopStatus synop_dtype_read_dense_elem_c128(
    const uint8_t* buf,
    size_t buf_len,
    const char* dtype,
    size_t idx,
    SynopComplex128Pair* out
);
SynopStatus synop_dtype_write_dense_elem_c128(
    const char* dtype,
    double re,
    double im,
    uint8_t* out_buf,
    size_t buf_cap,
    size_t* out_written
);
SynopStatus synop_dtype_finite_f32(float v, float* out_val);
SynopStatus synop_dtype_finite_f64(double v, double* out_val);

SynopStatus synop_dtype_philox4x32_block(
    uint32_t key0,
    uint32_t key1,
    uint32_t c0,
    uint32_t c1,
    uint32_t c2,
    uint32_t c3,
    uint32_t* out4
);
SynopStatus synop_philox_rng_new(
    uint64_t seed,
    uint64_t domain,
    SynopPhiloxRngHandle** out_handle
);
SynopStatus synop_philox_rng_fork(
    const SynopPhiloxRngHandle* handle,
    uint64_t sub_tag,
    SynopPhiloxRngHandle** out_handle
);
void synop_philox_rng_free(SynopPhiloxRngHandle* handle);
SynopStatus synop_philox_rng_next_u32(SynopPhiloxRngHandle* handle, uint32_t* out);
SynopStatus synop_philox_rng_next_u64(SynopPhiloxRngHandle* handle, uint64_t* out);
SynopStatus synop_philox_rng_next_unit_f32(SynopPhiloxRngHandle* handle, float* out);
SynopStatus synop_philox_rng_next_open01_f32(SynopPhiloxRngHandle* handle, float* out);
SynopStatus synop_philox_rng_next_unit_f64(SynopPhiloxRngHandle* handle, double* out);
SynopStatus synop_philox_rng_next_open01_f64(SynopPhiloxRngHandle* handle, double* out);
SynopStatus synop_philox_rng_next_rademacher_f64(SynopPhiloxRngHandle* handle, double* out);
SynopStatus synop_philox_rng_next_bounded_u32(
    SynopPhiloxRngHandle* handle,
    uint32_t bound,
    uint32_t* out
);
SynopStatus synop_philox_rng_next_bounded_u64(
    SynopPhiloxRngHandle* handle,
    uint64_t bound,
    uint64_t* out
);
SynopStatus synop_philox_rng_next_uniform_f32_fill(
    SynopPhiloxRngHandle* handle,
    float* out,
    size_t count
);
SynopStatus synop_philox_rng_next_normal_f32_fill(
    SynopPhiloxRngHandle* handle,
    float* out,
    size_t count
);
SynopStatus synop_philox_rng_shuffle_indices(
    SynopPhiloxRngHandle* handle,
    uint32_t* out,
    size_t n
);
SynopStatus synop_dtype_rng_domains(SynopRngDomains* out);
SynopStatus synop_dtype_codec_catalog(SynopDTypeCodecCatalog* out);
SynopStatus synop_dtype_turboquant_mse_roundtrip_f32(
    const float* input,
    size_t len,
    uint8_t bits,
    uint64_t seed,
    float* out_reconstructed,
    float* out_vector_norm,
    size_t* out_packed_bytes
);
SynopStatus synop_dtype_turboquant_prod_inner_product_f32(
    const float* q,
    const float* k,
    size_t len,
    uint8_t bits,
    uint64_t seed,
    float* out_inner_product,
    size_t* out_packed_bytes
);

/* ============================================================================
 * Foundation #2: `synop-opschema` Functions
 * ============================================================================ */

uint32_t synop_opschema_total_defined_core_ops(void);
size_t synop_opschema_list_count(void);
SynopStatus synop_opschema_get_at(size_t idx, SynopOpDescriptorInfo* out);
SynopStatus synop_opschema_get_op(uint32_t opcode, SynopOpDescriptorInfo* out);
SynopStatus synop_opschema_get_op_by_name(const char* name, SynopOpDescriptorInfo* out);
SynopStatus synop_opschema_get_numeric_policy(
    uint32_t opcode,
    SynopOpNumericPolicyInfo* out
);
SynopStatus synop_opschema_get_op_details(
    uint32_t opcode,
    SynopOpDetailsInfo* out
);
SynopStatus synop_opschema_infer_core_op_meta(
    uint32_t opcode,
    size_t input_count,
    const size_t* input_ranks,
    const int64_t* input_dims_flat,
    size_t input_dims_total,
    const char* const* input_dtypes,
    SynopInferredTensorMeta* out_metas,
    size_t out_cap,
    size_t* out_count
);
SynopStatus synop_opschema_check_compile_context(
    const char* stance,
    const char* exec_mode,
    const char* sdpa_pref,
    bool flush_denormals,
    uint32_t frame_count,
    uint32_t accum_count,
    SynopCompileContextCheck* out
);
SynopStatus synop_opschema_slot_catalog(SynopOpSchemaSlotCatalog* out);

#ifdef __cplusplus
}
#endif

#endif /* SYNOP_C_FOUNDATION_H_ */
