//! Pure C99 ABI (`extern "C"`) for SynOP Stage 1 Foundation Layer
//! (`synop-dtype` — 100.0% `pub use` parity + `synop-opschema` — 100.0% `pub use` parity).
//!
//! Every entry point is guarded by `crate::firewall::ffi_guard` (PanicFirewall) and validates
//! every pointer / C string / slice via `NonNull::new` + `CStr::from_ptr` / `require_non_null` /
//! `require_slice` / `require_slice_mut`.

mod types;
mod dtype_quant;
mod dtype_numeric;
mod rng_codec;
mod opschema;

pub(crate) use self::types::{parse_dtype, parse_quant_scheme};

pub use self::types::{
    SynopCompileContextCheck, SynopComplex128Pair, SynopDTypeCodecCatalog, SynopDTypeInfo,
    SynopFloatSpecInfo, SynopFloatSpecLimitsInfo, SynopInferredTensorMeta,
    SynopNvfp4TwoLevelScales, SynopOpDescriptorInfo, SynopOpDetailsInfo, SynopOpNumericPolicyInfo,
    SynopOpSchemaSlotCatalog, SynopPhiloxRngHandle, SynopQuantBlockSpecInfo,
    SynopQuantSliceVerdict, SynopRngDomains,
};
pub use self::dtype_quant::{
    synop_dtype_category, synop_dtype_classify_cast, synop_dtype_count,
    synop_dtype_custom_quant_exists, synop_dtype_dequantize_block_f32, synop_dtype_float_spec_info,
    synop_dtype_float_spec_limits, synop_dtype_info, synop_dtype_name_at,
    synop_dtype_quant_block_spec, synop_dtype_quant_required_sizes, synop_dtype_quant_scheme_count,
    synop_dtype_quant_scheme_name_at, synop_dtype_quantize_block_f32,
    synop_dtype_quantized_dot_f32, synop_dtype_softfloat_roundtrip_f32,
    synop_dtype_softfloat_roundtrip_f32_slice, synop_dtype_validate_quant_inner_dim,
    synop_dtype_validate_quant_slice,
};
pub use self::dtype_numeric::{
    synop_dtype_cast_dense_bytes, synop_dtype_complex_mul_f64, synop_dtype_compute_fp8_scale,
    synop_dtype_compute_nvfp4_two_level_scales, synop_dtype_decode_fp4_e2m1_x2,
    synop_dtype_encode_fp4_e2m1_x2, synop_dtype_finite_f32, synop_dtype_finite_f64,
    synop_dtype_iter_active_bits, synop_dtype_pack_bitpacked1, synop_dtype_philox4x32_block,
    synop_dtype_read_dense_elem_c128, synop_dtype_reduce_amax_history, synop_dtype_surrogate_grad,
    synop_dtype_unpack_bitpacked1, synop_dtype_write_dense_elem_c128,
};
pub use self::rng_codec::{
    synop_dtype_codec_catalog, synop_dtype_rng_domains, synop_dtype_turboquant_mse_roundtrip_f32,
    synop_dtype_turboquant_prod_inner_product_f32, synop_philox_rng_fork, synop_philox_rng_free,
    synop_philox_rng_new, synop_philox_rng_next_bounded_u32, synop_philox_rng_next_bounded_u64,
    synop_philox_rng_next_normal_f32_fill, synop_philox_rng_next_open01_f32,
    synop_philox_rng_next_open01_f64, synop_philox_rng_next_rademacher_f64,
    synop_philox_rng_next_u32, synop_philox_rng_next_u64, synop_philox_rng_next_uniform_f32_fill,
    synop_philox_rng_next_unit_f32, synop_philox_rng_next_unit_f64,
    synop_philox_rng_shuffle_indices,
};
pub use self::opschema::{
    synop_opschema_check_compile_context, synop_opschema_get_at, synop_opschema_get_numeric_policy,
    synop_opschema_get_op, synop_opschema_get_op_by_name, synop_opschema_get_op_details,
    synop_opschema_infer_core_op_meta, synop_opschema_list_count, synop_opschema_slot_catalog,
    synop_opschema_total_defined_core_ops,
};
