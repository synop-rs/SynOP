package rs.synop.nativeabi;

import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.MemoryLayout;
import java.lang.foreign.MemoryLayout.PathElement;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.StructLayout;
import java.lang.foreign.ValueLayout;
import java.lang.invoke.MethodHandle;
import java.lang.invoke.VarHandle;
import java.nio.charset.StandardCharsets;

/**
 * Exact Panama FFM struct layouts (15 C99 PODs) and downcall {@link MethodHandle} bindings
 * (62 C99 symbols) for {@code cpp/include/synop/synop_c_foundation.h}.
 */
public final class NativeFoundation {
    private NativeFoundation() {}

    // =========================================================================
    // Foundation #1 (`synop-dtype`) POD Struct Layouts (9 PODs)
    // =========================================================================

    /** {@code SynopDTypeInfo}: 112 bytes, align 4. */
    public static final StructLayout DTYPE_INFO_LAYOUT = MemoryLayout.structLayout(
            MemoryLayout.sequenceLayout(64, ValueLayout.JAVA_BYTE).withName("canonical_name"),
            MemoryLayout.sequenceLayout(32, ValueLayout.JAVA_BYTE).withName("category"),
            ValueLayout.JAVA_INT.withName("bit_width"),
            ValueLayout.JAVA_INT.withName("byte_size"),
            ValueLayout.JAVA_BYTE.withName("is_floating"),
            ValueLayout.JAVA_BYTE.withName("is_integer"),
            ValueLayout.JAVA_BYTE.withName("is_complex"),
            ValueLayout.JAVA_BYTE.withName("is_signed"),
            ValueLayout.JAVA_BYTE.withName("is_fp8"),
            MemoryLayout.paddingLayout(3)
    );

    public static final long OFF_DTYPE_INFO_CANONICAL_NAME =
            DTYPE_INFO_LAYOUT.byteOffset(PathElement.groupElement("canonical_name"));
    public static final long OFF_DTYPE_INFO_CATEGORY =
            DTYPE_INFO_LAYOUT.byteOffset(PathElement.groupElement("category"));
    public static final VarHandle VH_DTYPE_INFO_BIT_WIDTH =
            DTYPE_INFO_LAYOUT.varHandle(PathElement.groupElement("bit_width"));
    public static final VarHandle VH_DTYPE_INFO_BYTE_SIZE =
            DTYPE_INFO_LAYOUT.varHandle(PathElement.groupElement("byte_size"));
    public static final VarHandle VH_DTYPE_INFO_IS_FLOATING =
            DTYPE_INFO_LAYOUT.varHandle(PathElement.groupElement("is_floating"));
    public static final VarHandle VH_DTYPE_INFO_IS_INTEGER =
            DTYPE_INFO_LAYOUT.varHandle(PathElement.groupElement("is_integer"));
    public static final VarHandle VH_DTYPE_INFO_IS_COMPLEX =
            DTYPE_INFO_LAYOUT.varHandle(PathElement.groupElement("is_complex"));
    public static final VarHandle VH_DTYPE_INFO_IS_SIGNED =
            DTYPE_INFO_LAYOUT.varHandle(PathElement.groupElement("is_signed"));
    public static final VarHandle VH_DTYPE_INFO_IS_FP8 =
            DTYPE_INFO_LAYOUT.varHandle(PathElement.groupElement("is_fp8"));

    /** {@code SynopFloatSpecInfo}: 64 bytes, align 4. */
    public static final StructLayout FLOAT_SPEC_INFO_LAYOUT = MemoryLayout.structLayout(
            MemoryLayout.sequenceLayout(32, ValueLayout.JAVA_BYTE).withName("name"),
            ValueLayout.JAVA_INT.withName("exp_bits"),
            ValueLayout.JAVA_INT.withName("mantissa_bits"),
            ValueLayout.JAVA_INT.withName("bias"),
            ValueLayout.JAVA_INT.withName("total_bits"),
            ValueLayout.JAVA_INT.withName("min_exponent"),
            ValueLayout.JAVA_INT.withName("max_exponent"),
            ValueLayout.JAVA_BYTE.withName("is_sub_byte"),
            ValueLayout.JAVA_BYTE.withName("has_inf"),
            ValueLayout.JAVA_BYTE.withName("has_nan"),
            ValueLayout.JAVA_BYTE.withName("supports_subnormal"),
            ValueLayout.JAVA_BYTE.withName("is_signed"),
            MemoryLayout.paddingLayout(3)
    );

    public static final long OFF_FLOAT_SPEC_NAME =
            FLOAT_SPEC_INFO_LAYOUT.byteOffset(PathElement.groupElement("name"));
    public static final VarHandle VH_FLOAT_SPEC_EXP_BITS =
            FLOAT_SPEC_INFO_LAYOUT.varHandle(PathElement.groupElement("exp_bits"));
    public static final VarHandle VH_FLOAT_SPEC_MANTISSA_BITS =
            FLOAT_SPEC_INFO_LAYOUT.varHandle(PathElement.groupElement("mantissa_bits"));
    public static final VarHandle VH_FLOAT_SPEC_BIAS =
            FLOAT_SPEC_INFO_LAYOUT.varHandle(PathElement.groupElement("bias"));
    public static final VarHandle VH_FLOAT_SPEC_TOTAL_BITS =
            FLOAT_SPEC_INFO_LAYOUT.varHandle(PathElement.groupElement("total_bits"));
    public static final VarHandle VH_FLOAT_SPEC_MIN_EXPONENT =
            FLOAT_SPEC_INFO_LAYOUT.varHandle(PathElement.groupElement("min_exponent"));
    public static final VarHandle VH_FLOAT_SPEC_MAX_EXPONENT =
            FLOAT_SPEC_INFO_LAYOUT.varHandle(PathElement.groupElement("max_exponent"));
    public static final VarHandle VH_FLOAT_SPEC_IS_SUB_BYTE =
            FLOAT_SPEC_INFO_LAYOUT.varHandle(PathElement.groupElement("is_sub_byte"));
    public static final VarHandle VH_FLOAT_SPEC_HAS_INF =
            FLOAT_SPEC_INFO_LAYOUT.varHandle(PathElement.groupElement("has_inf"));
    public static final VarHandle VH_FLOAT_SPEC_HAS_NAN =
            FLOAT_SPEC_INFO_LAYOUT.varHandle(PathElement.groupElement("has_nan"));
    public static final VarHandle VH_FLOAT_SPEC_SUPPORTS_SUBNORMAL =
            FLOAT_SPEC_INFO_LAYOUT.varHandle(PathElement.groupElement("supports_subnormal"));
    public static final VarHandle VH_FLOAT_SPEC_IS_SIGNED =
            FLOAT_SPEC_INFO_LAYOUT.varHandle(PathElement.groupElement("is_signed"));

    /** {@code SynopFloatSpecLimitsInfo}: 96 bytes, align 8. */
    public static final StructLayout FLOAT_SPEC_LIMITS_INFO_LAYOUT = MemoryLayout.structLayout(
            MemoryLayout.sequenceLayout(32, ValueLayout.JAVA_BYTE).withName("default_rounding"),
            ValueLayout.JAVA_DOUBLE.withName("max_finite_f32"),
            ValueLayout.JAVA_DOUBLE.withName("min_normal_f32"),
            ValueLayout.JAVA_INT.withName("total_bits"),
            ValueLayout.JAVA_INT.withName("min_exponent"),
            ValueLayout.JAVA_INT.withName("max_exponent"),
            ValueLayout.JAVA_INT.withName("min_normal_bits"),
            ValueLayout.JAVA_INT.withName("max_finite_bits"),
            ValueLayout.JAVA_INT.withName("lowest_finite_bits"),
            ValueLayout.JAVA_INT.withName("min_subnormal_bits"),
            ValueLayout.JAVA_INT.withName("pos_inf_bits"),
            ValueLayout.JAVA_INT.withName("neg_inf_bits"),
            ValueLayout.JAVA_INT.withName("canonical_nan_bits"),
            ValueLayout.JAVA_BYTE.withName("has_min_subnormal"),
            ValueLayout.JAVA_BYTE.withName("has_pos_inf"),
            ValueLayout.JAVA_BYTE.withName("has_neg_inf"),
            ValueLayout.JAVA_BYTE.withName("has_canonical_nan"),
            MemoryLayout.paddingLayout(4)
    );

    public static final long OFF_FLOAT_LIMITS_DEFAULT_ROUNDING =
            FLOAT_SPEC_LIMITS_INFO_LAYOUT.byteOffset(PathElement.groupElement("default_rounding"));
    public static final VarHandle VH_FLOAT_LIMITS_MAX_FINITE_F32 =
            FLOAT_SPEC_LIMITS_INFO_LAYOUT.varHandle(PathElement.groupElement("max_finite_f32"));
    public static final VarHandle VH_FLOAT_LIMITS_MIN_NORMAL_F32 =
            FLOAT_SPEC_LIMITS_INFO_LAYOUT.varHandle(PathElement.groupElement("min_normal_f32"));
    public static final VarHandle VH_FLOAT_LIMITS_TOTAL_BITS =
            FLOAT_SPEC_LIMITS_INFO_LAYOUT.varHandle(PathElement.groupElement("total_bits"));
    public static final VarHandle VH_FLOAT_LIMITS_MIN_EXPONENT =
            FLOAT_SPEC_LIMITS_INFO_LAYOUT.varHandle(PathElement.groupElement("min_exponent"));
    public static final VarHandle VH_FLOAT_LIMITS_MAX_EXPONENT =
            FLOAT_SPEC_LIMITS_INFO_LAYOUT.varHandle(PathElement.groupElement("max_exponent"));
    public static final VarHandle VH_FLOAT_LIMITS_MIN_NORMAL_BITS =
            FLOAT_SPEC_LIMITS_INFO_LAYOUT.varHandle(PathElement.groupElement("min_normal_bits"));
    public static final VarHandle VH_FLOAT_LIMITS_MAX_FINITE_BITS =
            FLOAT_SPEC_LIMITS_INFO_LAYOUT.varHandle(PathElement.groupElement("max_finite_bits"));
    public static final VarHandle VH_FLOAT_LIMITS_LOWEST_FINITE_BITS =
            FLOAT_SPEC_LIMITS_INFO_LAYOUT.varHandle(PathElement.groupElement("lowest_finite_bits"));
    public static final VarHandle VH_FLOAT_LIMITS_MIN_SUBNORMAL_BITS =
            FLOAT_SPEC_LIMITS_INFO_LAYOUT.varHandle(PathElement.groupElement("min_subnormal_bits"));
    public static final VarHandle VH_FLOAT_LIMITS_POS_INF_BITS =
            FLOAT_SPEC_LIMITS_INFO_LAYOUT.varHandle(PathElement.groupElement("pos_inf_bits"));
    public static final VarHandle VH_FLOAT_LIMITS_NEG_INF_BITS =
            FLOAT_SPEC_LIMITS_INFO_LAYOUT.varHandle(PathElement.groupElement("neg_inf_bits"));
    public static final VarHandle VH_FLOAT_LIMITS_CANONICAL_NAN_BITS =
            FLOAT_SPEC_LIMITS_INFO_LAYOUT.varHandle(PathElement.groupElement("canonical_nan_bits"));
    public static final VarHandle VH_FLOAT_LIMITS_HAS_MIN_SUBNORMAL =
            FLOAT_SPEC_LIMITS_INFO_LAYOUT.varHandle(PathElement.groupElement("has_min_subnormal"));
    public static final VarHandle VH_FLOAT_LIMITS_HAS_POS_INF =
            FLOAT_SPEC_LIMITS_INFO_LAYOUT.varHandle(PathElement.groupElement("has_pos_inf"));
    public static final VarHandle VH_FLOAT_LIMITS_HAS_NEG_INF =
            FLOAT_SPEC_LIMITS_INFO_LAYOUT.varHandle(PathElement.groupElement("has_neg_inf"));
    public static final VarHandle VH_FLOAT_LIMITS_HAS_CANONICAL_NAN =
            FLOAT_SPEC_LIMITS_INFO_LAYOUT.varHandle(PathElement.groupElement("has_canonical_nan"));

    /** {@code SynopQuantBlockSpecInfo}: 108 bytes, align 4. */
    public static final StructLayout QUANT_BLOCK_SPEC_INFO_LAYOUT = MemoryLayout.structLayout(
            MemoryLayout.sequenceLayout(32, ValueLayout.JAVA_BYTE).withName("scheme"),
            MemoryLayout.sequenceLayout(32, ValueLayout.JAVA_BYTE).withName("scale_granularity"),
            MemoryLayout.sequenceLayout(32, ValueLayout.JAVA_BYTE).withName("scale_storage"),
            ValueLayout.JAVA_INT.withName("block_elements"),
            ValueLayout.JAVA_INT.withName("data_block_bytes"),
            ValueLayout.JAVA_INT.withName("alignment_bytes")
    );

    public static final long OFF_QUANT_SPEC_SCHEME =
            QUANT_BLOCK_SPEC_INFO_LAYOUT.byteOffset(PathElement.groupElement("scheme"));
    public static final long OFF_QUANT_SPEC_SCALE_GRANULARITY =
            QUANT_BLOCK_SPEC_INFO_LAYOUT.byteOffset(PathElement.groupElement("scale_granularity"));
    public static final long OFF_QUANT_SPEC_SCALE_STORAGE =
            QUANT_BLOCK_SPEC_INFO_LAYOUT.byteOffset(PathElement.groupElement("scale_storage"));
    public static final VarHandle VH_QUANT_SPEC_BLOCK_ELEMENTS =
            QUANT_BLOCK_SPEC_INFO_LAYOUT.varHandle(PathElement.groupElement("block_elements"));
    public static final VarHandle VH_QUANT_SPEC_DATA_BLOCK_BYTES =
            QUANT_BLOCK_SPEC_INFO_LAYOUT.varHandle(PathElement.groupElement("data_block_bytes"));
    public static final VarHandle VH_QUANT_SPEC_ALIGNMENT_BYTES =
            QUANT_BLOCK_SPEC_INFO_LAYOUT.varHandle(PathElement.groupElement("alignment_bytes"));

    /** {@code SynopQuantSliceVerdict}: 72 bytes, align 8. */
    public static final StructLayout QUANT_SLICE_VERDICT_LAYOUT = MemoryLayout.structLayout(
            MemoryLayout.sequenceLayout(32, ValueLayout.JAVA_BYTE).withName("kind"),
            ValueLayout.JAVA_LONG.withName("start_block"),
            ValueLayout.JAVA_LONG.withName("num_blocks"),
            ValueLayout.JAVA_LONG.withName("data_byte_offset"),
            ValueLayout.JAVA_LONG.withName("elem_trim_left"),
            ValueLayout.JAVA_LONG.withName("elem_trim_right")
    );

    public static final long OFF_QUANT_SLICE_KIND =
            QUANT_SLICE_VERDICT_LAYOUT.byteOffset(PathElement.groupElement("kind"));
    public static final VarHandle VH_QUANT_SLICE_START_BLOCK =
            QUANT_SLICE_VERDICT_LAYOUT.varHandle(PathElement.groupElement("start_block"));
    public static final VarHandle VH_QUANT_SLICE_NUM_BLOCKS =
            QUANT_SLICE_VERDICT_LAYOUT.varHandle(PathElement.groupElement("num_blocks"));
    public static final VarHandle VH_QUANT_SLICE_DATA_BYTE_OFFSET =
            QUANT_SLICE_VERDICT_LAYOUT.varHandle(PathElement.groupElement("data_byte_offset"));
    public static final VarHandle VH_QUANT_SLICE_ELEM_TRIM_LEFT =
            QUANT_SLICE_VERDICT_LAYOUT.varHandle(PathElement.groupElement("elem_trim_left"));
    public static final VarHandle VH_QUANT_SLICE_ELEM_TRIM_RIGHT =
            QUANT_SLICE_VERDICT_LAYOUT.varHandle(PathElement.groupElement("elem_trim_right"));

    /** {@code SynopNvfp4TwoLevelScales}: 16 bytes, align 8. */
    public static final StructLayout NVFP4_TWO_LEVEL_SCALES_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_DOUBLE.withName("global_scale"),
            ValueLayout.JAVA_INT.withName("block_scale_bits"),
            MemoryLayout.paddingLayout(4)
    );

    public static final VarHandle VH_NVFP4_GLOBAL_SCALE =
            NVFP4_TWO_LEVEL_SCALES_LAYOUT.varHandle(PathElement.groupElement("global_scale"));
    public static final VarHandle VH_NVFP4_BLOCK_SCALE_BITS =
            NVFP4_TWO_LEVEL_SCALES_LAYOUT.varHandle(PathElement.groupElement("block_scale_bits"));

    /** {@code SynopComplex128Pair}: 16 bytes, align 8. */
    public static final StructLayout COMPLEX128_PAIR_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_DOUBLE.withName("re"),
            ValueLayout.JAVA_DOUBLE.withName("im")
    );

    public static final VarHandle VH_COMPLEX128_RE =
            COMPLEX128_PAIR_LAYOUT.varHandle(PathElement.groupElement("re"));
    public static final VarHandle VH_COMPLEX128_IM =
            COMPLEX128_PAIR_LAYOUT.varHandle(PathElement.groupElement("im"));

    /** {@code SynopRngDomains}: 104 bytes, align 8. */
    public static final StructLayout RNG_DOMAINS_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_LONG.withName("weight_init"),
            ValueLayout.JAVA_LONG.withName("dropout"),
            ValueLayout.JAVA_LONG.withName("diffusion_init"),
            ValueLayout.JAVA_LONG.withName("diffusion_step"),
            ValueLayout.JAVA_LONG.withName("diffusion_timestep"),
            ValueLayout.JAVA_LONG.withName("dlm_corrupt"),
            ValueLayout.JAVA_LONG.withName("dlm_sample"),
            ValueLayout.JAVA_LONG.withName("dlm_remask"),
            ValueLayout.JAVA_LONG.withName("token_sample"),
            ValueLayout.JAVA_LONG.withName("spec_verify"),
            ValueLayout.JAVA_LONG.withName("data_shuffle"),
            ValueLayout.JAVA_LONG.withName("sketch_linalg"),
            ValueLayout.JAVA_LONG.withName("telemetry")
    );

    public static final VarHandle VH_RNG_WEIGHT_INIT =
            RNG_DOMAINS_LAYOUT.varHandle(PathElement.groupElement("weight_init"));
    public static final VarHandle VH_RNG_DROPOUT =
            RNG_DOMAINS_LAYOUT.varHandle(PathElement.groupElement("dropout"));
    public static final VarHandle VH_RNG_DIFFUSION_INIT =
            RNG_DOMAINS_LAYOUT.varHandle(PathElement.groupElement("diffusion_init"));
    public static final VarHandle VH_RNG_DIFFUSION_STEP =
            RNG_DOMAINS_LAYOUT.varHandle(PathElement.groupElement("diffusion_step"));
    public static final VarHandle VH_RNG_DIFFUSION_TIMESTEP =
            RNG_DOMAINS_LAYOUT.varHandle(PathElement.groupElement("diffusion_timestep"));
    public static final VarHandle VH_RNG_DLM_CORRUPT =
            RNG_DOMAINS_LAYOUT.varHandle(PathElement.groupElement("dlm_corrupt"));
    public static final VarHandle VH_RNG_DLM_SAMPLE =
            RNG_DOMAINS_LAYOUT.varHandle(PathElement.groupElement("dlm_sample"));
    public static final VarHandle VH_RNG_DLM_REMASK =
            RNG_DOMAINS_LAYOUT.varHandle(PathElement.groupElement("dlm_remask"));
    public static final VarHandle VH_RNG_TOKEN_SAMPLE =
            RNG_DOMAINS_LAYOUT.varHandle(PathElement.groupElement("token_sample"));
    public static final VarHandle VH_RNG_SPEC_VERIFY =
            RNG_DOMAINS_LAYOUT.varHandle(PathElement.groupElement("spec_verify"));
    public static final VarHandle VH_RNG_DATA_SHUFFLE =
            RNG_DOMAINS_LAYOUT.varHandle(PathElement.groupElement("data_shuffle"));
    public static final VarHandle VH_RNG_SKETCH_LINALG =
            RNG_DOMAINS_LAYOUT.varHandle(PathElement.groupElement("sketch_linalg"));
    public static final VarHandle VH_RNG_TELEMETRY =
            RNG_DOMAINS_LAYOUT.varHandle(PathElement.groupElement("telemetry"));

    /** {@code SynopDTypeCodecCatalog}: 52 bytes, align 4. */
    public static final StructLayout DTYPE_CODEC_CATALOG_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_INT.withName("complex32_bytes"),
            ValueLayout.JAVA_INT.withName("complex64_bytes"),
            ValueLayout.JAVA_INT.withName("complex128_bytes"),
            ValueLayout.JAVA_INT.withName("complex256_bytes"),
            ValueLayout.JAVA_INT.withName("gguf_q4_0_block_bytes"),
            ValueLayout.JAVA_INT.withName("gguf_q8_0_block_bytes"),
            ValueLayout.JAVA_INT.withName("gguf_q4_k_block_bytes"),
            ValueLayout.JAVA_INT.withName("gguf_q5_k_block_bytes"),
            ValueLayout.JAVA_INT.withName("gguf_q6_k_block_bytes"),
            ValueLayout.JAVA_INT.withName("gguf_iq2_xxs_block_bytes"),
            ValueLayout.JAVA_INT.withName("gguf_iq4_nl_block_bytes"),
            ValueLayout.JAVA_INT.withName("dtype_tag_bytes"),
            ValueLayout.JAVA_INT.withName("storage_format_tag_bytes")
    );

    public static final VarHandle VH_CODEC_COMPLEX32_BYTES =
            DTYPE_CODEC_CATALOG_LAYOUT.varHandle(PathElement.groupElement("complex32_bytes"));
    public static final VarHandle VH_CODEC_COMPLEX64_BYTES =
            DTYPE_CODEC_CATALOG_LAYOUT.varHandle(PathElement.groupElement("complex64_bytes"));
    public static final VarHandle VH_CODEC_COMPLEX128_BYTES =
            DTYPE_CODEC_CATALOG_LAYOUT.varHandle(PathElement.groupElement("complex128_bytes"));
    public static final VarHandle VH_CODEC_COMPLEX256_BYTES =
            DTYPE_CODEC_CATALOG_LAYOUT.varHandle(PathElement.groupElement("complex256_bytes"));
    public static final VarHandle VH_CODEC_GGUF_Q4_0_BLOCK_BYTES =
            DTYPE_CODEC_CATALOG_LAYOUT.varHandle(PathElement.groupElement("gguf_q4_0_block_bytes"));
    public static final VarHandle VH_CODEC_GGUF_Q8_0_BLOCK_BYTES =
            DTYPE_CODEC_CATALOG_LAYOUT.varHandle(PathElement.groupElement("gguf_q8_0_block_bytes"));
    public static final VarHandle VH_CODEC_GGUF_Q4_K_BLOCK_BYTES =
            DTYPE_CODEC_CATALOG_LAYOUT.varHandle(PathElement.groupElement("gguf_q4_k_block_bytes"));
    public static final VarHandle VH_CODEC_GGUF_Q5_K_BLOCK_BYTES =
            DTYPE_CODEC_CATALOG_LAYOUT.varHandle(PathElement.groupElement("gguf_q5_k_block_bytes"));
    public static final VarHandle VH_CODEC_GGUF_Q6_K_BLOCK_BYTES =
            DTYPE_CODEC_CATALOG_LAYOUT.varHandle(PathElement.groupElement("gguf_q6_k_block_bytes"));
    public static final VarHandle VH_CODEC_GGUF_IQ2_XXS_BLOCK_BYTES =
            DTYPE_CODEC_CATALOG_LAYOUT.varHandle(PathElement.groupElement("gguf_iq2_xxs_block_bytes"));
    public static final VarHandle VH_CODEC_GGUF_IQ4_NL_BLOCK_BYTES =
            DTYPE_CODEC_CATALOG_LAYOUT.varHandle(PathElement.groupElement("gguf_iq4_nl_block_bytes"));
    public static final VarHandle VH_CODEC_DTYPE_TAG_BYTES =
            DTYPE_CODEC_CATALOG_LAYOUT.varHandle(PathElement.groupElement("dtype_tag_bytes"));
    public static final VarHandle VH_CODEC_STORAGE_FORMAT_TAG_BYTES =
            DTYPE_CODEC_CATALOG_LAYOUT.varHandle(PathElement.groupElement("storage_format_tag_bytes"));

    // =========================================================================
    // Foundation #2 (`synop-opschema`) POD Struct Layouts (6 PODs)
    // =========================================================================

    /** {@code SynopOpDescriptorInfo}: 592 bytes, align 8. */
    public static final StructLayout OP_DESCRIPTOR_INFO_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_INT.withName("opcode"),
            ValueLayout.JAVA_INT.withName("arity_in"),
            ValueLayout.JAVA_INT.withName("arity_out"),
            ValueLayout.JAVA_INT.withName("arg_count"),
            ValueLayout.JAVA_INT.withName("return_count"),
            MemoryLayout.paddingLayout(4),
            ValueLayout.JAVA_LONG.withName("flags"),
            MemoryLayout.sequenceLayout(64, ValueLayout.JAVA_BYTE).withName("name"),
            MemoryLayout.sequenceLayout(96, ValueLayout.JAVA_BYTE).withName("qualified_name"),
            MemoryLayout.sequenceLayout(32, ValueLayout.JAVA_BYTE).withName("op_namespace"),
            MemoryLayout.sequenceLayout(48, ValueLayout.JAVA_BYTE).withName("domain"),
            MemoryLayout.sequenceLayout(64, ValueLayout.JAVA_BYTE).withName("adjoint_policy"),
            MemoryLayout.sequenceLayout(256, ValueLayout.JAVA_BYTE).withName("doc")
    );

    public static final VarHandle VH_OP_DESC_OPCODE =
            OP_DESCRIPTOR_INFO_LAYOUT.varHandle(PathElement.groupElement("opcode"));
    public static final VarHandle VH_OP_DESC_ARITY_IN =
            OP_DESCRIPTOR_INFO_LAYOUT.varHandle(PathElement.groupElement("arity_in"));
    public static final VarHandle VH_OP_DESC_ARITY_OUT =
            OP_DESCRIPTOR_INFO_LAYOUT.varHandle(PathElement.groupElement("arity_out"));
    public static final VarHandle VH_OP_DESC_ARG_COUNT =
            OP_DESCRIPTOR_INFO_LAYOUT.varHandle(PathElement.groupElement("arg_count"));
    public static final VarHandle VH_OP_DESC_RETURN_COUNT =
            OP_DESCRIPTOR_INFO_LAYOUT.varHandle(PathElement.groupElement("return_count"));
    public static final VarHandle VH_OP_DESC_FLAGS =
            OP_DESCRIPTOR_INFO_LAYOUT.varHandle(PathElement.groupElement("flags"));
    public static final long OFF_OP_DESC_NAME =
            OP_DESCRIPTOR_INFO_LAYOUT.byteOffset(PathElement.groupElement("name"));
    public static final long OFF_OP_DESC_QUALIFIED_NAME =
            OP_DESCRIPTOR_INFO_LAYOUT.byteOffset(PathElement.groupElement("qualified_name"));
    public static final long OFF_OP_DESC_NAMESPACE =
            OP_DESCRIPTOR_INFO_LAYOUT.byteOffset(PathElement.groupElement("op_namespace"));
    public static final long OFF_OP_DESC_DOMAIN =
            OP_DESCRIPTOR_INFO_LAYOUT.byteOffset(PathElement.groupElement("domain"));
    public static final long OFF_OP_DESC_ADJOINT_POLICY =
            OP_DESCRIPTOR_INFO_LAYOUT.byteOffset(PathElement.groupElement("adjoint_policy"));
    public static final long OFF_OP_DESC_DOC =
            OP_DESCRIPTOR_INFO_LAYOUT.byteOffset(PathElement.groupElement("doc"));

    /** {@code SynopOpNumericPolicyInfo}: 208 bytes, align 8. */
    public static final StructLayout OP_NUMERIC_POLICY_INFO_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_LONG.withName("low_prec_allow_mask"),
            ValueLayout.JAVA_INT.withName("fp32_coord_operand_mask"),
            MemoryLayout.paddingLayout(4),
            MemoryLayout.sequenceLayout(48, ValueLayout.JAVA_BYTE).withName("input_promote_rule"),
            MemoryLayout.sequenceLayout(48, ValueLayout.JAVA_BYTE).withName("coord_and_aux_guard"),
            MemoryLayout.sequenceLayout(32, ValueLayout.JAVA_BYTE).withName("fwd_accum_dtype"),
            MemoryLayout.sequenceLayout(32, ValueLayout.JAVA_BYTE).withName("bwd_accum_dtype"),
            MemoryLayout.sequenceLayout(32, ValueLayout.JAVA_BYTE).withName("min_reduce_dtype")
    );

    public static final VarHandle VH_OP_POLICY_LOW_PREC_ALLOW_MASK =
            OP_NUMERIC_POLICY_INFO_LAYOUT.varHandle(PathElement.groupElement("low_prec_allow_mask"));
    public static final VarHandle VH_OP_POLICY_FP32_COORD_OPERAND_MASK =
            OP_NUMERIC_POLICY_INFO_LAYOUT.varHandle(PathElement.groupElement("fp32_coord_operand_mask"));
    public static final long OFF_OP_POLICY_INPUT_PROMOTE_RULE =
            OP_NUMERIC_POLICY_INFO_LAYOUT.byteOffset(PathElement.groupElement("input_promote_rule"));
    public static final long OFF_OP_POLICY_COORD_AND_AUX_GUARD =
            OP_NUMERIC_POLICY_INFO_LAYOUT.byteOffset(PathElement.groupElement("coord_and_aux_guard"));
    public static final long OFF_OP_POLICY_FWD_ACCUM_DTYPE =
            OP_NUMERIC_POLICY_INFO_LAYOUT.byteOffset(PathElement.groupElement("fwd_accum_dtype"));
    public static final long OFF_OP_POLICY_BWD_ACCUM_DTYPE =
            OP_NUMERIC_POLICY_INFO_LAYOUT.byteOffset(PathElement.groupElement("bwd_accum_dtype"));
    public static final long OFF_OP_POLICY_MIN_REDUCE_DTYPE =
            OP_NUMERIC_POLICY_INFO_LAYOUT.byteOffset(PathElement.groupElement("min_reduce_dtype"));

    /** {@code SynopOpDetailsInfo}: 1056 bytes, align 4. */
    public static final StructLayout OP_DETAILS_INFO_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_INT.withName("opcode"),
            ValueLayout.JAVA_INT.withName("arg_count"),
            ValueLayout.JAVA_INT.withName("return_count"),
            MemoryLayout.paddingLayout(4),
            MemoryLayout.sequenceLayout(64, ValueLayout.JAVA_BYTE).withName("name"),
            MemoryLayout.sequenceLayout(96, ValueLayout.JAVA_BYTE).withName("qualified_name"),
            MemoryLayout.sequenceLayout(48, ValueLayout.JAVA_BYTE).withName("domain"),
            MemoryLayout.sequenceLayout(64, ValueLayout.JAVA_BYTE).withName("adjoint_policy"),
            MemoryLayout.sequenceLayout(256, ValueLayout.JAVA_BYTE).withName("args_summary"),
            MemoryLayout.sequenceLayout(256, ValueLayout.JAVA_BYTE).withName("returns_summary"),
            MemoryLayout.sequenceLayout(256, ValueLayout.JAVA_BYTE).withName("doc")
    );

    public static final VarHandle VH_OP_DETAILS_OPCODE =
            OP_DETAILS_INFO_LAYOUT.varHandle(PathElement.groupElement("opcode"));
    public static final VarHandle VH_OP_DETAILS_ARG_COUNT =
            OP_DETAILS_INFO_LAYOUT.varHandle(PathElement.groupElement("arg_count"));
    public static final VarHandle VH_OP_DETAILS_RETURN_COUNT =
            OP_DETAILS_INFO_LAYOUT.varHandle(PathElement.groupElement("return_count"));
    public static final long OFF_OP_DETAILS_NAME =
            OP_DETAILS_INFO_LAYOUT.byteOffset(PathElement.groupElement("name"));
    public static final long OFF_OP_DETAILS_QUALIFIED_NAME =
            OP_DETAILS_INFO_LAYOUT.byteOffset(PathElement.groupElement("qualified_name"));
    public static final long OFF_OP_DETAILS_DOMAIN =
            OP_DETAILS_INFO_LAYOUT.byteOffset(PathElement.groupElement("domain"));
    public static final long OFF_OP_DETAILS_ADJOINT_POLICY =
            OP_DETAILS_INFO_LAYOUT.byteOffset(PathElement.groupElement("adjoint_policy"));
    public static final long OFF_OP_DETAILS_ARGS_SUMMARY =
            OP_DETAILS_INFO_LAYOUT.byteOffset(PathElement.groupElement("args_summary"));
    public static final long OFF_OP_DETAILS_RETURNS_SUMMARY =
            OP_DETAILS_INFO_LAYOUT.byteOffset(PathElement.groupElement("returns_summary"));
    public static final long OFF_OP_DETAILS_DOC =
            OP_DETAILS_INFO_LAYOUT.byteOffset(PathElement.groupElement("doc"));

    /** {@code SynopInferredTensorMeta}: 136 bytes, align 8. */
    public static final StructLayout INFERRED_TENSOR_META_LAYOUT = MemoryLayout.structLayout(
            MemoryLayout.sequenceLayout(8, ValueLayout.JAVA_LONG).withName("dims"),
            ValueLayout.JAVA_INT.withName("rank"),
            MemoryLayout.paddingLayout(4),
            MemoryLayout.sequenceLayout(64, ValueLayout.JAVA_BYTE).withName("format")
    );

    public static final long OFF_INFERRED_META_DIMS =
            INFERRED_TENSOR_META_LAYOUT.byteOffset(PathElement.groupElement("dims"));
    public static final VarHandle VH_INFERRED_META_RANK =
            INFERRED_TENSOR_META_LAYOUT.varHandle(PathElement.groupElement("rank"));
    public static final long OFF_INFERRED_META_FORMAT =
            INFERRED_TENSOR_META_LAYOUT.byteOffset(PathElement.groupElement("format"));

    /** {@code SynopCompileContextCheck}: 132 bytes, align 1. */
    public static final StructLayout COMPILE_CONTEXT_CHECK_LAYOUT = MemoryLayout.structLayout(
            MemoryLayout.sequenceLayout(32, ValueLayout.JAVA_BYTE).withName("stance"),
            MemoryLayout.sequenceLayout(32, ValueLayout.JAVA_BYTE).withName("exec_mode"),
            MemoryLayout.sequenceLayout(32, ValueLayout.JAVA_BYTE).withName("sdpa_pref"),
            MemoryLayout.sequenceLayout(32, ValueLayout.JAVA_BYTE).withName("denormal_mode"),
            ValueLayout.JAVA_BYTE.withName("allows_recompile"),
            ValueLayout.JAVA_BYTE.withName("is_lazy"),
            MemoryLayout.paddingLayout(2)
    );

    public static final long OFF_COMPILE_CTX_STANCE =
            COMPILE_CONTEXT_CHECK_LAYOUT.byteOffset(PathElement.groupElement("stance"));
    public static final long OFF_COMPILE_CTX_EXEC_MODE =
            COMPILE_CONTEXT_CHECK_LAYOUT.byteOffset(PathElement.groupElement("exec_mode"));
    public static final long OFF_COMPILE_CTX_SDPA_PREF =
            COMPILE_CONTEXT_CHECK_LAYOUT.byteOffset(PathElement.groupElement("sdpa_pref"));
    public static final long OFF_COMPILE_CTX_DENORMAL_MODE =
            COMPILE_CONTEXT_CHECK_LAYOUT.byteOffset(PathElement.groupElement("denormal_mode"));
    public static final VarHandle VH_COMPILE_CTX_ALLOWS_RECOMPILE =
            COMPILE_CONTEXT_CHECK_LAYOUT.varHandle(PathElement.groupElement("allows_recompile"));
    public static final VarHandle VH_COMPILE_CTX_IS_LAZY =
            COMPILE_CONTEXT_CHECK_LAYOUT.varHandle(PathElement.groupElement("is_lazy"));

    /** {@code SynopOpSchemaSlotCatalog}: 36 bytes, align 4. */
    public static final StructLayout OPSCHEMA_SLOT_CATALOG_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_INT.withName("schema_abi_version"),
            ValueLayout.JAVA_INT.withName("core_op_table_len"),
            ValueLayout.JAVA_INT.withName("core_op_slots_len"),
            ValueLayout.JAVA_INT.withName("active_slot_count"),
            ValueLayout.JAVA_INT.withName("path_id_bytes"),
            ValueLayout.JAVA_INT.withName("region_id_bytes"),
            ValueLayout.JAVA_INT.withName("sharding_spec_id_bytes"),
            ValueLayout.JAVA_INT.withName("sym_dim_id_bytes"),
            ValueLayout.JAVA_INT.withName("alias_group_id_bytes")
    );

    public static final VarHandle VH_SLOT_SCHEMA_ABI_VERSION =
            OPSCHEMA_SLOT_CATALOG_LAYOUT.varHandle(PathElement.groupElement("schema_abi_version"));
    public static final VarHandle VH_SLOT_CORE_OP_TABLE_LEN =
            OPSCHEMA_SLOT_CATALOG_LAYOUT.varHandle(PathElement.groupElement("core_op_table_len"));
    public static final VarHandle VH_SLOT_CORE_OP_SLOTS_LEN =
            OPSCHEMA_SLOT_CATALOG_LAYOUT.varHandle(PathElement.groupElement("core_op_slots_len"));
    public static final VarHandle VH_SLOT_ACTIVE_SLOT_COUNT =
            OPSCHEMA_SLOT_CATALOG_LAYOUT.varHandle(PathElement.groupElement("active_slot_count"));
    public static final VarHandle VH_SLOT_PATH_ID_BYTES =
            OPSCHEMA_SLOT_CATALOG_LAYOUT.varHandle(PathElement.groupElement("path_id_bytes"));
    public static final VarHandle VH_SLOT_REGION_ID_BYTES =
            OPSCHEMA_SLOT_CATALOG_LAYOUT.varHandle(PathElement.groupElement("region_id_bytes"));
    public static final VarHandle VH_SLOT_SHARDING_SPEC_ID_BYTES =
            OPSCHEMA_SLOT_CATALOG_LAYOUT.varHandle(PathElement.groupElement("sharding_spec_id_bytes"));
    public static final VarHandle VH_SLOT_SYM_DIM_ID_BYTES =
            OPSCHEMA_SLOT_CATALOG_LAYOUT.varHandle(PathElement.groupElement("sym_dim_id_bytes"));
    public static final VarHandle VH_SLOT_ALIAS_GROUP_ID_BYTES =
            OPSCHEMA_SLOT_CATALOG_LAYOUT.varHandle(PathElement.groupElement("alias_group_id_bytes"));

    // =========================================================================
    // Foundation #1 (`synop-dtype`) Functions (52 symbols)
    // =========================================================================

    public static final MethodHandle SYNOP_DTYPE_COUNT = SynopNativeLib.downcall(
            "synop_dtype_count",
            FunctionDescriptor.of(ValueLayout.JAVA_LONG));

    public static final MethodHandle SYNOP_DTYPE_NAME_AT = SynopNativeLib.downcall(
            "synop_dtype_name_at",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_DTYPE_INFO = SynopNativeLib.downcall(
            "synop_dtype_info",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_DTYPE_CLASSIFY_CAST = SynopNativeLib.downcall(
            "synop_dtype_classify_cast",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_DTYPE_CATEGORY = SynopNativeLib.downcall(
            "synop_dtype_category",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_DTYPE_FLOAT_SPEC_INFO = SynopNativeLib.downcall(
            "synop_dtype_float_spec_info",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_DTYPE_FLOAT_SPEC_LIMITS = SynopNativeLib.downcall(
            "synop_dtype_float_spec_limits",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_DTYPE_SOFTFLOAT_ROUNDTRIP_F32 = SynopNativeLib.downcall(
            "synop_dtype_softfloat_roundtrip_f32",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_DTYPE_SOFTFLOAT_ROUNDTRIP_F32_SLICE = SynopNativeLib.downcall(
            "synop_dtype_softfloat_roundtrip_f32_slice",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_DTYPE_QUANT_SCHEME_COUNT = SynopNativeLib.downcall(
            "synop_dtype_quant_scheme_count",
            FunctionDescriptor.of(ValueLayout.JAVA_LONG));

    public static final MethodHandle SYNOP_DTYPE_QUANT_SCHEME_NAME_AT = SynopNativeLib.downcall(
            "synop_dtype_quant_scheme_name_at",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_DTYPE_QUANT_BLOCK_SPEC = SynopNativeLib.downcall(
            "synop_dtype_quant_block_spec",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_DTYPE_QUANT_REQUIRED_SIZES = SynopNativeLib.downcall(
            "synop_dtype_quant_required_sizes",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_DTYPE_QUANTIZE_BLOCK_F32 = SynopNativeLib.downcall(
            "synop_dtype_quantize_block_f32",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_DTYPE_DEQUANTIZE_BLOCK_F32 = SynopNativeLib.downcall(
            "synop_dtype_dequantize_block_f32",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG));

    public static final MethodHandle SYNOP_DTYPE_QUANTIZED_DOT_F32 = SynopNativeLib.downcall(
            "synop_dtype_quantized_dot_f32",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_DTYPE_VALIDATE_QUANT_INNER_DIM = SynopNativeLib.downcall(
            "synop_dtype_validate_quant_inner_dim",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG));

    public static final MethodHandle SYNOP_DTYPE_VALIDATE_QUANT_SLICE = SynopNativeLib.downcall(
            "synop_dtype_validate_quant_slice",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_DTYPE_CUSTOM_QUANT_EXISTS = SynopNativeLib.downcall(
            "synop_dtype_custom_quant_exists",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.JAVA_SHORT));

    public static final MethodHandle SYNOP_DTYPE_PACK_BITPACKED1 = SynopNativeLib.downcall(
            "synop_dtype_pack_bitpacked1",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_DTYPE_UNPACK_BITPACKED1 = SynopNativeLib.downcall(
            "synop_dtype_unpack_bitpacked1",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG));

    public static final MethodHandle SYNOP_DTYPE_ITER_ACTIVE_BITS = SynopNativeLib.downcall(
            "synop_dtype_iter_active_bits",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_DTYPE_SURROGATE_GRAD = SynopNativeLib.downcall(
            "synop_dtype_surrogate_grad",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_DTYPE_COMPUTE_FP8_SCALE = SynopNativeLib.downcall(
            "synop_dtype_compute_fp8_scale",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_DTYPE_COMPUTE_NVFP4_TWO_LEVEL_SCALES = SynopNativeLib.downcall(
            "synop_dtype_compute_nvfp4_two_level_scales",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_DTYPE_REDUCE_AMAX_HISTORY = SynopNativeLib.downcall(
            "synop_dtype_reduce_amax_history",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_DTYPE_CAST_DENSE_BYTES = SynopNativeLib.downcall(
            "synop_dtype_cast_dense_bytes",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_DTYPE_ENCODE_FP4_E2M1_X2 = SynopNativeLib.downcall(
            "synop_dtype_encode_fp4_e2m1_x2",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_DTYPE_DECODE_FP4_E2M1_X2 = SynopNativeLib.downcall(
            "synop_dtype_decode_fp4_e2m1_x2",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_DTYPE_COMPLEX_MUL_F64 = SynopNativeLib.downcall(
            "synop_dtype_complex_mul_f64",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_DTYPE_READ_DENSE_ELEM_C128 = SynopNativeLib.downcall(
            "synop_dtype_read_dense_elem_c128",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_DTYPE_WRITE_DENSE_ELEM_C128 = SynopNativeLib.downcall(
            "synop_dtype_write_dense_elem_c128",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_DTYPE_FINITE_F32 = SynopNativeLib.downcall(
            "synop_dtype_finite_f32",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_DTYPE_FINITE_F64 = SynopNativeLib.downcall(
            "synop_dtype_finite_f64",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_DTYPE_PHILOX4X32_BLOCK = SynopNativeLib.downcall(
            "synop_dtype_philox4x32_block",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_PHILOX_RNG_NEW = SynopNativeLib.downcall(
            "synop_philox_rng_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_PHILOX_RNG_FORK = SynopNativeLib.downcall(
            "synop_philox_rng_fork",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_PHILOX_RNG_FREE = SynopNativeLib.downcall(
            "synop_philox_rng_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    private static final FunctionDescriptor PHILOX_OUT_PTR_DESC = FunctionDescriptor.of(
            ValueLayout.JAVA_INT,
            ValueLayout.ADDRESS,
            ValueLayout.ADDRESS);

    public static final MethodHandle SYNOP_PHILOX_RNG_NEXT_U32 =
            SynopNativeLib.downcall("synop_philox_rng_next_u32", PHILOX_OUT_PTR_DESC);

    public static final MethodHandle SYNOP_PHILOX_RNG_NEXT_U64 =
            SynopNativeLib.downcall("synop_philox_rng_next_u64", PHILOX_OUT_PTR_DESC);

    public static final MethodHandle SYNOP_PHILOX_RNG_NEXT_UNIT_F32 =
            SynopNativeLib.downcall("synop_philox_rng_next_unit_f32", PHILOX_OUT_PTR_DESC);

    public static final MethodHandle SYNOP_PHILOX_RNG_NEXT_OPEN01_F32 =
            SynopNativeLib.downcall("synop_philox_rng_next_open01_f32", PHILOX_OUT_PTR_DESC);

    public static final MethodHandle SYNOP_PHILOX_RNG_NEXT_UNIT_F64 =
            SynopNativeLib.downcall("synop_philox_rng_next_unit_f64", PHILOX_OUT_PTR_DESC);

    public static final MethodHandle SYNOP_PHILOX_RNG_NEXT_OPEN01_F64 =
            SynopNativeLib.downcall("synop_philox_rng_next_open01_f64", PHILOX_OUT_PTR_DESC);

    public static final MethodHandle SYNOP_PHILOX_RNG_NEXT_RADEMACHER_F64 =
            SynopNativeLib.downcall("synop_philox_rng_next_rademacher_f64", PHILOX_OUT_PTR_DESC);

    public static final MethodHandle SYNOP_PHILOX_RNG_NEXT_BOUNDED_U32 = SynopNativeLib.downcall(
            "synop_philox_rng_next_bounded_u32",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_PHILOX_RNG_NEXT_BOUNDED_U64 = SynopNativeLib.downcall(
            "synop_philox_rng_next_bounded_u64",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    private static final FunctionDescriptor PHILOX_FILL_DESC = FunctionDescriptor.of(
            ValueLayout.JAVA_INT,
            ValueLayout.ADDRESS,
            ValueLayout.ADDRESS,
            ValueLayout.JAVA_LONG);

    public static final MethodHandle SYNOP_PHILOX_RNG_NEXT_UNIFORM_F32_FILL =
            SynopNativeLib.downcall("synop_philox_rng_next_uniform_f32_fill", PHILOX_FILL_DESC);

    public static final MethodHandle SYNOP_PHILOX_RNG_NEXT_NORMAL_F32_FILL =
            SynopNativeLib.downcall("synop_philox_rng_next_normal_f32_fill", PHILOX_FILL_DESC);

    public static final MethodHandle SYNOP_PHILOX_RNG_SHUFFLE_INDICES =
            SynopNativeLib.downcall("synop_philox_rng_shuffle_indices", PHILOX_FILL_DESC);

    public static final MethodHandle SYNOP_DTYPE_RNG_DOMAINS = SynopNativeLib.downcall(
            "synop_dtype_rng_domains",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_DTYPE_CODEC_CATALOG = SynopNativeLib.downcall(
            "synop_dtype_codec_catalog",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_DTYPE_TURBOQUANT_MSE_ROUNDTRIP_F32 = SynopNativeLib.downcall(
            "synop_dtype_turboquant_mse_roundtrip_f32",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_BYTE,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_DTYPE_TURBOQUANT_PROD_INNER_PRODUCT_F32 = SynopNativeLib.downcall(
            "synop_dtype_turboquant_prod_inner_product_f32",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_BYTE,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    // =========================================================================
    // Foundation #2 (`synop-opschema`) Functions (10 symbols)
    // =========================================================================

    public static final MethodHandle SYNOP_OPSCHEMA_TOTAL_DEFINED_CORE_OPS = SynopNativeLib.downcall(
            "synop_opschema_total_defined_core_ops",
            FunctionDescriptor.of(ValueLayout.JAVA_INT));

    public static final MethodHandle SYNOP_OPSCHEMA_LIST_COUNT = SynopNativeLib.downcall(
            "synop_opschema_list_count",
            FunctionDescriptor.of(ValueLayout.JAVA_LONG));

    public static final MethodHandle SYNOP_OPSCHEMA_GET_AT = SynopNativeLib.downcall(
            "synop_opschema_get_at",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_OPSCHEMA_GET_OP = SynopNativeLib.downcall(
            "synop_opschema_get_op",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_OPSCHEMA_GET_OP_BY_NAME = SynopNativeLib.downcall(
            "synop_opschema_get_op_by_name",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_OPSCHEMA_GET_NUMERIC_POLICY = SynopNativeLib.downcall(
            "synop_opschema_get_numeric_policy",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_OPSCHEMA_GET_OP_DETAILS = SynopNativeLib.downcall(
            "synop_opschema_get_op_details",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_OPSCHEMA_INFER_CORE_OP_META = SynopNativeLib.downcall(
            "synop_opschema_infer_core_op_meta",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_OPSCHEMA_CHECK_COMPILE_CONTEXT = SynopNativeLib.downcall(
            "synop_opschema_check_compile_context",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_OPSCHEMA_SLOT_CATALOG = SynopNativeLib.downcall(
            "synop_opschema_slot_catalog",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS));

    // =========================================================================
    // Fixed-size POD char[N] UTF-8 String Extraction Helper
    // =========================================================================

    /**
     * Extracts a NUL-terminated UTF-8 string from a fixed-size {@code char[maxBytes]} field
     * inside a C99 POD struct, safely bounded by {@code maxBytes}.
     */
    public static String readFixedCString(MemorySegment structSeg, long fieldOffset, long maxBytes) {
        if (structSeg == null || structSeg.equals(MemorySegment.NULL) || maxBytes <= 0L) {
            return "";
        }
        MemorySegment slice = structSeg.asSlice(fieldOffset, maxBytes);
        long len = 0L;
        while (len < maxBytes && slice.get(ValueLayout.JAVA_BYTE, len) != 0) {
            len++;
        }
        if (len == 0L) {
            return "";
        }
        byte[] bytes = slice.asSlice(0L, len).toArray(ValueLayout.JAVA_BYTE);
        return new String(bytes, StandardCharsets.UTF_8);
    }
}
