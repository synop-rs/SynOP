package rs.synop.nativeabi;

import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.MemoryLayout;
import java.lang.foreign.MemoryLayout.PathElement;
import java.lang.foreign.StructLayout;
import java.lang.foreign.ValueLayout;
import java.lang.invoke.MethodHandle;
import java.lang.invoke.VarHandle;

/**
 * Exact Panama FFM struct layouts and downcall {@link MethodHandle} bindings for
 * {@code cpp/include/synop/synop_c_model.h} (12 C99 POD structs, 124 functions).
 */
public final class NativeModel {
    private NativeModel() {}

    // =========================================================================
    // C99 POD Struct Layouts (12/12 verified against SYNOP_STATIC_ASSERT)
    // =========================================================================

    /** 1. {@code SynopModelHfConfigInfo}: 112 bytes, align 8. */
    public static final StructLayout HF_CONFIG_INFO_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_DOUBLE.withName("rope_theta"),
            ValueLayout.JAVA_DOUBLE.withName("rms_norm_eps"),
            ValueLayout.JAVA_INT.withName("vocab_size"),
            ValueLayout.JAVA_INT.withName("hidden_size"),
            ValueLayout.JAVA_INT.withName("intermediate_size"),
            ValueLayout.JAVA_INT.withName("num_hidden_layers"),
            ValueLayout.JAVA_INT.withName("num_attention_heads"),
            ValueLayout.JAVA_INT.withName("num_key_value_heads"),
            ValueLayout.JAVA_INT.withName("architectures_count"),
            MemoryLayout.paddingLayout(4),
            MemoryLayout.sequenceLayout(64L, ValueLayout.JAVA_BYTE).withName("model_type")
    );

    public static final VarHandle VH_HF_ROPE_THETA =
            HF_CONFIG_INFO_LAYOUT.varHandle(PathElement.groupElement("rope_theta"));
    public static final VarHandle VH_HF_RMS_NORM_EPS =
            HF_CONFIG_INFO_LAYOUT.varHandle(PathElement.groupElement("rms_norm_eps"));
    public static final VarHandle VH_HF_VOCAB_SIZE =
            HF_CONFIG_INFO_LAYOUT.varHandle(PathElement.groupElement("vocab_size"));
    public static final VarHandle VH_HF_HIDDEN_SIZE =
            HF_CONFIG_INFO_LAYOUT.varHandle(PathElement.groupElement("hidden_size"));
    public static final VarHandle VH_HF_INTERMEDIATE_SIZE =
            HF_CONFIG_INFO_LAYOUT.varHandle(PathElement.groupElement("intermediate_size"));
    public static final VarHandle VH_HF_NUM_HIDDEN_LAYERS =
            HF_CONFIG_INFO_LAYOUT.varHandle(PathElement.groupElement("num_hidden_layers"));
    public static final VarHandle VH_HF_NUM_ATTENTION_HEADS =
            HF_CONFIG_INFO_LAYOUT.varHandle(PathElement.groupElement("num_attention_heads"));
    public static final VarHandle VH_HF_NUM_KEY_VALUE_HEADS =
            HF_CONFIG_INFO_LAYOUT.varHandle(PathElement.groupElement("num_key_value_heads"));
    public static final VarHandle VH_HF_ARCHITECTURES_COUNT =
            HF_CONFIG_INFO_LAYOUT.varHandle(PathElement.groupElement("architectures_count"));
    public static final long OFF_HF_MODEL_TYPE =
            HF_CONFIG_INFO_LAYOUT.byteOffset(PathElement.groupElement("model_type"));

    /** 2. {@code SynopModelCardInfo}: 208 bytes, align 8. */
    public static final StructLayout MODEL_CARD_INFO_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_LONG.withName("parameter_count_total"),
            ValueLayout.JAVA_LONG.withName("parameter_count_tied_unique"),
            ValueLayout.JAVA_LONG.withName("topology_fingerprint"),
            ValueLayout.JAVA_LONG.withName("capabilities_bits"),
            ValueLayout.JAVA_INT.withName("vocab_size"),
            ValueLayout.JAVA_INT.withName("max_context_len"),
            ValueLayout.JAVA_INT.withName("runtime_slot_count"),
            MemoryLayout.paddingLayout(4),
            MemoryLayout.sequenceLayout(96L, ValueLayout.JAVA_BYTE).withName("model_id"),
            MemoryLayout.sequenceLayout(64L, ValueLayout.JAVA_BYTE).withName("arch_family")
    );

    public static final VarHandle VH_CARD_PARAMETER_COUNT_TOTAL =
            MODEL_CARD_INFO_LAYOUT.varHandle(PathElement.groupElement("parameter_count_total"));
    public static final VarHandle VH_CARD_PARAMETER_COUNT_TIED_UNIQUE =
            MODEL_CARD_INFO_LAYOUT.varHandle(PathElement.groupElement("parameter_count_tied_unique"));
    public static final VarHandle VH_CARD_TOPOLOGY_FINGERPRINT =
            MODEL_CARD_INFO_LAYOUT.varHandle(PathElement.groupElement("topology_fingerprint"));
    public static final VarHandle VH_CARD_CAPABILITIES_BITS =
            MODEL_CARD_INFO_LAYOUT.varHandle(PathElement.groupElement("capabilities_bits"));
    public static final VarHandle VH_CARD_VOCAB_SIZE =
            MODEL_CARD_INFO_LAYOUT.varHandle(PathElement.groupElement("vocab_size"));
    public static final VarHandle VH_CARD_MAX_CONTEXT_LEN =
            MODEL_CARD_INFO_LAYOUT.varHandle(PathElement.groupElement("max_context_len"));
    public static final VarHandle VH_CARD_RUNTIME_SLOT_COUNT =
            MODEL_CARD_INFO_LAYOUT.varHandle(PathElement.groupElement("runtime_slot_count"));
    public static final long OFF_CARD_MODEL_ID =
            MODEL_CARD_INFO_LAYOUT.byteOffset(PathElement.groupElement("model_id"));
    public static final long OFF_CARD_ARCH_FAMILY =
            MODEL_CARD_INFO_LAYOUT.byteOffset(PathElement.groupElement("arch_family"));

    /** 3. {@code SynopModelTopologyInfo}: 120 bytes, align 8. */
    public static final StructLayout MODEL_TOPOLOGY_INFO_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_LONG.withName("role_capabilities_bits"),
            ValueLayout.JAVA_INT.withName("subnet_count"),
            ValueLayout.JAVA_INT.withName("param_count"),
            ValueLayout.JAVA_INT.withName("edge_count"),
            ValueLayout.JAVA_INT.withName("port_binding_count"),
            MemoryLayout.sequenceLayout(96L, ValueLayout.JAVA_BYTE).withName("model_id")
    );

    public static final VarHandle VH_TOPO_ROLE_CAPABILITIES_BITS =
            MODEL_TOPOLOGY_INFO_LAYOUT.varHandle(PathElement.groupElement("role_capabilities_bits"));
    public static final VarHandle VH_TOPO_SUBNET_COUNT =
            MODEL_TOPOLOGY_INFO_LAYOUT.varHandle(PathElement.groupElement("subnet_count"));
    public static final VarHandle VH_TOPO_PARAM_COUNT =
            MODEL_TOPOLOGY_INFO_LAYOUT.varHandle(PathElement.groupElement("param_count"));
    public static final VarHandle VH_TOPO_EDGE_COUNT =
            MODEL_TOPOLOGY_INFO_LAYOUT.varHandle(PathElement.groupElement("edge_count"));
    public static final VarHandle VH_TOPO_PORT_BINDING_COUNT =
            MODEL_TOPOLOGY_INFO_LAYOUT.varHandle(PathElement.groupElement("port_binding_count"));
    public static final long OFF_TOPO_MODEL_ID =
            MODEL_TOPOLOGY_INFO_LAYOUT.byteOffset(PathElement.groupElement("model_id"));

    /** 4. {@code SynopModelPrecisionScopeInfo}: 152 bytes, align 1. */
    public static final StructLayout PRECISION_SCOPE_INFO_LAYOUT = MemoryLayout.structLayout(
            MemoryLayout.sequenceLayout(24L, ValueLayout.JAVA_BYTE).withName("forward_dtype"),
            MemoryLayout.sequenceLayout(24L, ValueLayout.JAVA_BYTE).withName("backward_dtype"),
            MemoryLayout.sequenceLayout(24L, ValueLayout.JAVA_BYTE).withName("accum_dtype"),
            MemoryLayout.sequenceLayout(24L, ValueLayout.JAVA_BYTE).withName("norm_accum_dtype"),
            MemoryLayout.sequenceLayout(24L, ValueLayout.JAVA_BYTE).withName("softmax_accum_dtype"),
            MemoryLayout.sequenceLayout(24L, ValueLayout.JAVA_BYTE).withName("residual_dtype"),
            ValueLayout.JAVA_BYTE.withName("allow_tf32"),
            ValueLayout.JAVA_BYTE.withName("allow_fp8_gemm"),
            MemoryLayout.paddingLayout(6)
    );

    public static final long OFF_PSCOPE_FORWARD_DTYPE =
            PRECISION_SCOPE_INFO_LAYOUT.byteOffset(PathElement.groupElement("forward_dtype"));
    public static final long OFF_PSCOPE_BACKWARD_DTYPE =
            PRECISION_SCOPE_INFO_LAYOUT.byteOffset(PathElement.groupElement("backward_dtype"));
    public static final long OFF_PSCOPE_ACCUM_DTYPE =
            PRECISION_SCOPE_INFO_LAYOUT.byteOffset(PathElement.groupElement("accum_dtype"));
    public static final long OFF_PSCOPE_NORM_ACCUM_DTYPE =
            PRECISION_SCOPE_INFO_LAYOUT.byteOffset(PathElement.groupElement("norm_accum_dtype"));
    public static final long OFF_PSCOPE_SOFTMAX_ACCUM_DTYPE =
            PRECISION_SCOPE_INFO_LAYOUT.byteOffset(PathElement.groupElement("softmax_accum_dtype"));
    public static final long OFF_PSCOPE_RESIDUAL_DTYPE =
            PRECISION_SCOPE_INFO_LAYOUT.byteOffset(PathElement.groupElement("residual_dtype"));
    public static final VarHandle VH_PSCOPE_ALLOW_TF32 =
            PRECISION_SCOPE_INFO_LAYOUT.varHandle(PathElement.groupElement("allow_tf32"));
    public static final VarHandle VH_PSCOPE_ALLOW_FP8_GEMM =
            PRECISION_SCOPE_INFO_LAYOUT.varHandle(PathElement.groupElement("allow_fp8_gemm"));

    /** 5. {@code SynopModelPrecisionPathInfo}: 104 bytes, align 1. */
    public static final StructLayout PRECISION_PATH_INFO_LAYOUT = MemoryLayout.structLayout(
            MemoryLayout.sequenceLayout(48L, ValueLayout.JAVA_BYTE).withName("weight_format"),
            MemoryLayout.sequenceLayout(24L, ValueLayout.JAVA_BYTE).withName("forward_dtype"),
            MemoryLayout.sequenceLayout(24L, ValueLayout.JAVA_BYTE).withName("accum_dtype"),
            ValueLayout.JAVA_BYTE.withName("fp32_coord_pinned"),
            MemoryLayout.paddingLayout(7)
    );

    public static final long OFF_PPATH_WEIGHT_FORMAT =
            PRECISION_PATH_INFO_LAYOUT.byteOffset(PathElement.groupElement("weight_format"));
    public static final long OFF_PPATH_FORWARD_DTYPE =
            PRECISION_PATH_INFO_LAYOUT.byteOffset(PathElement.groupElement("forward_dtype"));
    public static final long OFF_PPATH_ACCUM_DTYPE =
            PRECISION_PATH_INFO_LAYOUT.byteOffset(PathElement.groupElement("accum_dtype"));
    public static final VarHandle VH_PPATH_FP32_COORD_PINNED =
            PRECISION_PATH_INFO_LAYOUT.varHandle(PathElement.groupElement("fp32_coord_pinned"));

    /** 6. {@code SynopModelQatStePolicyInfo}: 8 bytes, align 4. */
    public static final StructLayout QAT_STE_POLICY_INFO_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_INT.withName("surrogate_kind"),
            ValueLayout.JAVA_BYTE.withName("mode"),
            ValueLayout.JAVA_BYTE.withName("is_dual_axis"),
            ValueLayout.JAVA_BYTE.withName("stochastic_bwd_rounding"),
            ValueLayout.JAVA_BYTE.withName("clamp_grad_outside_range")
    );

    public static final VarHandle VH_QAT_SURROGATE_KIND =
            QAT_STE_POLICY_INFO_LAYOUT.varHandle(PathElement.groupElement("surrogate_kind"));
    public static final VarHandle VH_QAT_MODE =
            QAT_STE_POLICY_INFO_LAYOUT.varHandle(PathElement.groupElement("mode"));
    public static final VarHandle VH_QAT_IS_DUAL_AXIS =
            QAT_STE_POLICY_INFO_LAYOUT.varHandle(PathElement.groupElement("is_dual_axis"));
    public static final VarHandle VH_QAT_STOCHASTIC_BWD_ROUNDING =
            QAT_STE_POLICY_INFO_LAYOUT.varHandle(PathElement.groupElement("stochastic_bwd_rounding"));
    public static final VarHandle VH_QAT_CLAMP_GRAD_OUTSIDE_RANGE =
            QAT_STE_POLICY_INFO_LAYOUT.varHandle(PathElement.groupElement("clamp_grad_outside_range"));

    /** 7. {@code SynopModelKvCachePrecisionInfo}: 84 bytes, align 4. */
    public static final StructLayout KV_CACHE_PRECISION_INFO_LAYOUT = MemoryLayout.structLayout(
            MemoryLayout.sequenceLayout(24L, ValueLayout.JAVA_BYTE).withName("k_dtype"),
            MemoryLayout.sequenceLayout(24L, ValueLayout.JAVA_BYTE).withName("v_dtype"),
            MemoryLayout.sequenceLayout(24L, ValueLayout.JAVA_BYTE).withName("scale_dtype"),
            ValueLayout.JAVA_INT.withName("quant_group_size"),
            ValueLayout.JAVA_BYTE.withName("descale_granularity"),
            ValueLayout.JAVA_BYTE.withName("k_scaling"),
            ValueLayout.JAVA_BYTE.withName("v_scaling"),
            ValueLayout.JAVA_BYTE.withName("allow_fp8_qk_gemm"),
            ValueLayout.JAVA_BYTE.withName("force_fp32_softmax_lse"),
            ValueLayout.JAVA_BYTE.withName("is_valid"),
            MemoryLayout.paddingLayout(2)
    );

    public static final long OFF_KVP_K_DTYPE =
            KV_CACHE_PRECISION_INFO_LAYOUT.byteOffset(PathElement.groupElement("k_dtype"));
    public static final long OFF_KVP_V_DTYPE =
            KV_CACHE_PRECISION_INFO_LAYOUT.byteOffset(PathElement.groupElement("v_dtype"));
    public static final long OFF_KVP_SCALE_DTYPE =
            KV_CACHE_PRECISION_INFO_LAYOUT.byteOffset(PathElement.groupElement("scale_dtype"));
    public static final VarHandle VH_KVP_QUANT_GROUP_SIZE =
            KV_CACHE_PRECISION_INFO_LAYOUT.varHandle(PathElement.groupElement("quant_group_size"));
    public static final VarHandle VH_KVP_DESCALE_GRANULARITY =
            KV_CACHE_PRECISION_INFO_LAYOUT.varHandle(PathElement.groupElement("descale_granularity"));
    public static final VarHandle VH_KVP_K_SCALING =
            KV_CACHE_PRECISION_INFO_LAYOUT.varHandle(PathElement.groupElement("k_scaling"));
    public static final VarHandle VH_KVP_V_SCALING =
            KV_CACHE_PRECISION_INFO_LAYOUT.varHandle(PathElement.groupElement("v_scaling"));
    public static final VarHandle VH_KVP_ALLOW_FP8_QK_GEMM =
            KV_CACHE_PRECISION_INFO_LAYOUT.varHandle(PathElement.groupElement("allow_fp8_qk_gemm"));
    public static final VarHandle VH_KVP_FORCE_FP32_SOFTMAX_LSE =
            KV_CACHE_PRECISION_INFO_LAYOUT.varHandle(PathElement.groupElement("force_fp32_softmax_lse"));
    public static final VarHandle VH_KVP_IS_VALID =
            KV_CACHE_PRECISION_INFO_LAYOUT.varHandle(PathElement.groupElement("is_valid"));

    /** 8. {@code SynopModelModalitySpanHeaderInfo}: 112 bytes, align 4. */
    public static final StructLayout MODALITY_SPAN_HEADER_INFO_LAYOUT = MemoryLayout.structLayout(
            MemoryLayout.sequenceLayout(32L, ValueLayout.JAVA_BYTE).withName("mm_hash"),
            ValueLayout.JAVA_INT.withName("token_offset"),
            ValueLayout.JAVA_INT.withName("token_len"),
            ValueLayout.JAVA_INT.withName("custom_modality_id"),
            ValueLayout.JAVA_BYTE.withName("flags"),
            MemoryLayout.paddingLayout(3),
            MemoryLayout.sequenceLayout(32L, ValueLayout.JAVA_BYTE).withName("encoder_role"),
            MemoryLayout.sequenceLayout(32L, ValueLayout.JAVA_BYTE).withName("kind")
    );

    public static final long OFF_MSPAN_MM_HASH =
            MODALITY_SPAN_HEADER_INFO_LAYOUT.byteOffset(PathElement.groupElement("mm_hash"));
    public static final VarHandle VH_MSPAN_TOKEN_OFFSET =
            MODALITY_SPAN_HEADER_INFO_LAYOUT.varHandle(PathElement.groupElement("token_offset"));
    public static final VarHandle VH_MSPAN_TOKEN_LEN =
            MODALITY_SPAN_HEADER_INFO_LAYOUT.varHandle(PathElement.groupElement("token_len"));
    public static final VarHandle VH_MSPAN_CUSTOM_MODALITY_ID =
            MODALITY_SPAN_HEADER_INFO_LAYOUT.varHandle(PathElement.groupElement("custom_modality_id"));
    public static final VarHandle VH_MSPAN_FLAGS =
            MODALITY_SPAN_HEADER_INFO_LAYOUT.varHandle(PathElement.groupElement("flags"));
    public static final long OFF_MSPAN_ENCODER_ROLE =
            MODALITY_SPAN_HEADER_INFO_LAYOUT.byteOffset(PathElement.groupElement("encoder_role"));
    public static final long OFF_MSPAN_KIND =
            MODALITY_SPAN_HEADER_INFO_LAYOUT.byteOffset(PathElement.groupElement("kind"));

    /** 9. {@code SynopModelEncoderProjectorBridgeInfo}: 144 bytes, align 4. */
    public static final StructLayout ENCODER_PROJECTOR_BRIDGE_INFO_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_INT.withName("output_dim"),
            ValueLayout.JAVA_INT.withName("custom_modality_id"),
            ValueLayout.JAVA_BYTE.withName("has_projector_role"),
            ValueLayout.JAVA_BYTE.withName("requires_fp32_coords"),
            MemoryLayout.paddingLayout(6),
            MemoryLayout.sequenceLayout(32L, ValueLayout.JAVA_BYTE).withName("kind"),
            MemoryLayout.sequenceLayout(32L, ValueLayout.JAVA_BYTE).withName("encoder_role"),
            MemoryLayout.sequenceLayout(32L, ValueLayout.JAVA_BYTE).withName("projector_role"),
            MemoryLayout.sequenceLayout(32L, ValueLayout.JAVA_BYTE).withName("target_role")
    );

    public static final VarHandle VH_BRIDGE_OUTPUT_DIM =
            ENCODER_PROJECTOR_BRIDGE_INFO_LAYOUT.varHandle(PathElement.groupElement("output_dim"));
    public static final VarHandle VH_BRIDGE_CUSTOM_MODALITY_ID =
            ENCODER_PROJECTOR_BRIDGE_INFO_LAYOUT.varHandle(PathElement.groupElement("custom_modality_id"));
    public static final VarHandle VH_BRIDGE_HAS_PROJECTOR_ROLE =
            ENCODER_PROJECTOR_BRIDGE_INFO_LAYOUT.varHandle(PathElement.groupElement("has_projector_role"));
    public static final VarHandle VH_BRIDGE_REQUIRES_FP32_COORDS =
            ENCODER_PROJECTOR_BRIDGE_INFO_LAYOUT.varHandle(PathElement.groupElement("requires_fp32_coords"));
    public static final long OFF_BRIDGE_KIND =
            ENCODER_PROJECTOR_BRIDGE_INFO_LAYOUT.byteOffset(PathElement.groupElement("kind"));
    public static final long OFF_BRIDGE_ENCODER_ROLE =
            ENCODER_PROJECTOR_BRIDGE_INFO_LAYOUT.byteOffset(PathElement.groupElement("encoder_role"));
    public static final long OFF_BRIDGE_PROJECTOR_ROLE =
            ENCODER_PROJECTOR_BRIDGE_INFO_LAYOUT.byteOffset(PathElement.groupElement("projector_role"));
    public static final long OFF_BRIDGE_TARGET_ROLE =
            ENCODER_PROJECTOR_BRIDGE_INFO_LAYOUT.byteOffset(PathElement.groupElement("target_role"));

    /** 10. {@code SynopModelWeightSourceInfo}: 64 bytes, align 8. */
    public static final StructLayout WEIGHT_SOURCE_INFO_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_LONG.withName("total_bytes"),
            ValueLayout.JAVA_INT.withName("entry_count"),
            MemoryLayout.paddingLayout(4),
            MemoryLayout.sequenceLayout(48L, ValueLayout.JAVA_BYTE).withName("format_family")
    );

    public static final VarHandle VH_WSRC_TOTAL_BYTES =
            WEIGHT_SOURCE_INFO_LAYOUT.varHandle(PathElement.groupElement("total_bytes"));
    public static final VarHandle VH_WSRC_ENTRY_COUNT =
            WEIGHT_SOURCE_INFO_LAYOUT.varHandle(PathElement.groupElement("entry_count"));
    public static final long OFF_WSRC_FORMAT_FAMILY =
            WEIGHT_SOURCE_INFO_LAYOUT.byteOffset(PathElement.groupElement("format_family"));

    /** 11. {@code SynopModelStateStampInfo}: 24 bytes, align 8. */
    public static final StructLayout STATE_STAMP_INFO_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_LONG.withName("epoch"),
            ValueLayout.JAVA_LONG.withName("generation"),
            ValueLayout.JAVA_INT.withName("slot_count"),
            MemoryLayout.paddingLayout(4)
    );

    public static final VarHandle VH_STAMP_EPOCH =
            STATE_STAMP_INFO_LAYOUT.varHandle(PathElement.groupElement("epoch"));
    public static final VarHandle VH_STAMP_GENERATION =
            STATE_STAMP_INFO_LAYOUT.varHandle(PathElement.groupElement("generation"));
    public static final VarHandle VH_STAMP_SLOT_COUNT =
            STATE_STAMP_INFO_LAYOUT.varHandle(PathElement.groupElement("slot_count"));

    /** 12. {@code SynopModelArchitectureCatalog}: 48 bytes, align 4. */
    public static final StructLayout ARCHITECTURE_CATALOG_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_INT.withName("exported_symbol_count"),
            ValueLayout.JAVA_INT.withName("builtin_recipe_count"),
            ValueLayout.JAVA_INT.withName("quant_recipe_preset_count"),
            ValueLayout.JAVA_INT.withName("weight_source_format_count"),
            ValueLayout.JAVA_INT.withName("gpt2_unicode_vocab_size"),
            ValueLayout.JAVA_INT.withName("model_config_bytes"),
            ValueLayout.JAVA_INT.withName("path_precision_entry_bytes"),
            ValueLayout.JAVA_INT.withName("state_epoch_stamp_bytes"),
            ValueLayout.JAVA_INT.withName("modality_hash_bytes"),
            ValueLayout.JAVA_INT.withName("modality_span_header_bytes"),
            ValueLayout.JAVA_INT.withName("weight_shard_entry_bytes"),
            MemoryLayout.paddingLayout(4)
    );

    public static final VarHandle VH_CAT_EXPORTED_SYMBOL_COUNT =
            ARCHITECTURE_CATALOG_LAYOUT.varHandle(PathElement.groupElement("exported_symbol_count"));
    public static final VarHandle VH_CAT_BUILTIN_RECIPE_COUNT =
            ARCHITECTURE_CATALOG_LAYOUT.varHandle(PathElement.groupElement("builtin_recipe_count"));
    public static final VarHandle VH_CAT_QUANT_RECIPE_PRESET_COUNT =
            ARCHITECTURE_CATALOG_LAYOUT.varHandle(PathElement.groupElement("quant_recipe_preset_count"));
    public static final VarHandle VH_CAT_WEIGHT_SOURCE_FORMAT_COUNT =
            ARCHITECTURE_CATALOG_LAYOUT.varHandle(PathElement.groupElement("weight_source_format_count"));
    public static final VarHandle VH_CAT_GPT2_UNICODE_VOCAB_SIZE =
            ARCHITECTURE_CATALOG_LAYOUT.varHandle(PathElement.groupElement("gpt2_unicode_vocab_size"));
    public static final VarHandle VH_CAT_MODEL_CONFIG_BYTES =
            ARCHITECTURE_CATALOG_LAYOUT.varHandle(PathElement.groupElement("model_config_bytes"));
    public static final VarHandle VH_CAT_PATH_PRECISION_ENTRY_BYTES =
            ARCHITECTURE_CATALOG_LAYOUT.varHandle(PathElement.groupElement("path_precision_entry_bytes"));
    public static final VarHandle VH_CAT_STATE_EPOCH_STAMP_BYTES =
            ARCHITECTURE_CATALOG_LAYOUT.varHandle(PathElement.groupElement("state_epoch_stamp_bytes"));
    public static final VarHandle VH_CAT_MODALITY_HASH_BYTES =
            ARCHITECTURE_CATALOG_LAYOUT.varHandle(PathElement.groupElement("modality_hash_bytes"));
    public static final VarHandle VH_CAT_MODALITY_SPAN_HEADER_BYTES =
            ARCHITECTURE_CATALOG_LAYOUT.varHandle(PathElement.groupElement("modality_span_header_bytes"));
    public static final VarHandle VH_CAT_WEIGHT_SHARD_ENTRY_BYTES =
            ARCHITECTURE_CATALOG_LAYOUT.varHandle(PathElement.groupElement("weight_shard_entry_bytes"));

    // =========================================================================
    // Reusable FunctionDescriptors
    // =========================================================================

    private static final FunctionDescriptor FREE_DESC =
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS);

    private static final FunctionDescriptor STATUS_1A = FunctionDescriptor.of(
            ValueLayout.JAVA_INT, ValueLayout.ADDRESS);

    private static final FunctionDescriptor STATUS_2A = FunctionDescriptor.of(
            ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS);

    private static final FunctionDescriptor STATUS_3A = FunctionDescriptor.of(
            ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS);

    private static final FunctionDescriptor HANDLE_STRING_OUT_DESC = FunctionDescriptor.of(
            ValueLayout.JAVA_INT,
            ValueLayout.ADDRESS,
            ValueLayout.ADDRESS,
            ValueLayout.JAVA_LONG,
            ValueLayout.ADDRESS);

    private static final FunctionDescriptor HANDLE_INDEX_STRING_OUT_DESC = FunctionDescriptor.of(
            ValueLayout.JAVA_INT,
            ValueLayout.ADDRESS,
            ValueLayout.JAVA_LONG,
            ValueLayout.ADDRESS,
            ValueLayout.JAVA_LONG,
            ValueLayout.ADDRESS);

    private static final FunctionDescriptor HANDLE_KEY_MAP_OUT_DESC = FunctionDescriptor.of(
            ValueLayout.JAVA_INT,
            ValueLayout.ADDRESS,
            ValueLayout.ADDRESS,
            ValueLayout.ADDRESS,
            ValueLayout.JAVA_LONG,
            ValueLayout.ADDRESS,
            ValueLayout.ADDRESS);

    // =========================================================================
    // 1. HfConfig, ArchitectureRegistry & BuiltArchitecture (25 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_MODEL_HF_CONFIG_FROM_JSON =
            SynopNativeLib.downcall("synop_model_hf_config_from_json", STATUS_2A);

    public static final MethodHandle SYNOP_MODEL_HF_CONFIG_FREE =
            SynopNativeLib.downcall("synop_model_hf_config_free", FREE_DESC);

    public static final MethodHandle SYNOP_MODEL_HF_CONFIG_INFO =
            SynopNativeLib.downcall("synop_model_hf_config_info", STATUS_2A);

    public static final MethodHandle SYNOP_MODEL_HF_CONFIG_ARCHITECTURE_AT =
            SynopNativeLib.downcall("synop_model_hf_config_architecture_at", HANDLE_INDEX_STRING_OUT_DESC);

    public static final MethodHandle SYNOP_MODEL_ARCH_REGISTRY_WITH_BUILTINS =
            SynopNativeLib.downcall("synop_model_arch_registry_with_builtins", STATUS_1A);

    public static final MethodHandle SYNOP_MODEL_ARCH_REGISTRY_FREE =
            SynopNativeLib.downcall("synop_model_arch_registry_free", FREE_DESC);

    public static final MethodHandle SYNOP_MODEL_ARCH_REGISTRY_RECIPE_COUNT =
            SynopNativeLib.downcall("synop_model_arch_registry_recipe_count", STATUS_2A);

    public static final MethodHandle SYNOP_MODEL_ARCH_REGISTRY_SUPPORTS_MODEL_TYPE =
            SynopNativeLib.downcall("synop_model_arch_registry_supports_model_type", STATUS_3A);

    public static final MethodHandle SYNOP_MODEL_ARCH_REGISTRY_BUILD_FROM_JSON =
            SynopNativeLib.downcall(
                    "synop_model_arch_registry_build_from_json",
                    FunctionDescriptor.of(
                            ValueLayout.JAVA_INT,
                            ValueLayout.ADDRESS,
                            ValueLayout.ADDRESS,
                            ValueLayout.JAVA_LONG,
                            ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_MODEL_ARCH_REGISTRY_BUILD_FROM_CONFIG =
            SynopNativeLib.downcall(
                    "synop_model_arch_registry_build_from_config",
                    FunctionDescriptor.of(
                            ValueLayout.JAVA_INT,
                            ValueLayout.ADDRESS,
                            ValueLayout.ADDRESS,
                            ValueLayout.JAVA_LONG,
                            ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_MODEL_BUILT_ARCH_FREE =
            SynopNativeLib.downcall("synop_model_built_arch_free", FREE_DESC);

    public static final MethodHandle SYNOP_MODEL_BUILT_ARCH_FAMILY_NAME =
            SynopNativeLib.downcall("synop_model_built_arch_family_name", HANDLE_STRING_OUT_DESC);

    public static final MethodHandle SYNOP_MODEL_BUILT_ARCH_MODEL_TYPE =
            SynopNativeLib.downcall("synop_model_built_arch_model_type", HANDLE_STRING_OUT_DESC);

    public static final MethodHandle SYNOP_MODEL_BUILT_ARCH_CARD =
            SynopNativeLib.downcall("synop_model_built_arch_card", STATUS_2A);

    public static final MethodHandle SYNOP_MODEL_BUILT_ARCH_TOPOLOGY =
            SynopNativeLib.downcall("synop_model_built_arch_topology", STATUS_2A);

    public static final MethodHandle SYNOP_MODEL_BUILT_ARCH_PARAM_PATH_AT =
            SynopNativeLib.downcall("synop_model_built_arch_param_path_at", HANDLE_INDEX_STRING_OUT_DESC);

    public static final MethodHandle SYNOP_MODEL_BUILT_ARCH_CANONICAL_PARAM_PATH_AT =
            SynopNativeLib.downcall(
                    "synop_model_built_arch_canonical_param_path_at", HANDLE_INDEX_STRING_OUT_DESC);

    public static final MethodHandle SYNOP_MODEL_BUILT_ARCH_MAP_HF_KEY =
            SynopNativeLib.downcall("synop_model_built_arch_map_hf_key", HANDLE_KEY_MAP_OUT_DESC);

    public static final MethodHandle SYNOP_MODEL_BUILT_ARCH_FORWARD =
            SynopNativeLib.downcall(
                    "synop_model_built_arch_forward",
                    FunctionDescriptor.of(
                            ValueLayout.JAVA_INT,
                            ValueLayout.ADDRESS,
                            ValueLayout.ADDRESS,
                            ValueLayout.ADDRESS,
                            ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_MODEL_BUILT_ARCH_PRECISION_MANAGER =
            SynopNativeLib.downcall("synop_model_built_arch_precision_manager", STATUS_3A);

    public static final MethodHandle SYNOP_MODEL_BUILT_ARCH_CREATE_WEIGHT_BANK =
            SynopNativeLib.downcall("synop_model_built_arch_create_weight_bank", STATUS_2A);

    public static final MethodHandle SYNOP_MODEL_BUILT_ARCH_CREATE_ADAPTER_BANK =
            SynopNativeLib.downcall(
                    "synop_model_built_arch_create_adapter_bank",
                    FunctionDescriptor.of(
                            ValueLayout.JAVA_INT,
                            ValueLayout.ADDRESS,
                            ValueLayout.ADDRESS,
                            ValueLayout.JAVA_INT,
                            ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_MODEL_BUILT_ARCH_CREATE_BOUND_RUNTIME =
            SynopNativeLib.downcall("synop_model_built_arch_create_bound_runtime", STATUS_3A);

    public static final MethodHandle SYNOP_MODEL_BUILT_ARCH_STATE_CONTAINER =
            SynopNativeLib.downcall("synop_model_built_arch_state_container", STATUS_2A);

    public static final MethodHandle SYNOP_MODEL_BUILT_ARCH_INSPECT_WEIGHT_SOURCE =
            SynopNativeLib.downcall(
                    "synop_model_built_arch_inspect_weight_source",
                    FunctionDescriptor.of(
                            ValueLayout.JAVA_INT,
                            ValueLayout.ADDRESS,
                            ValueLayout.ADDRESS,
                            ValueLayout.ADDRESS,
                            ValueLayout.JAVA_LONG,
                            ValueLayout.ADDRESS));

    // =========================================================================
    // 2. WeightBank, AdapterLayerWeights, AdapterBank & BoundModelRuntime (16 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_MODEL_WEIGHT_BANK_FREE =
            SynopNativeLib.downcall("synop_model_weight_bank_free", FREE_DESC);

    public static final MethodHandle SYNOP_MODEL_WEIGHT_BANK_EPOCH =
            SynopNativeLib.downcall("synop_model_weight_bank_epoch", STATUS_2A);

    public static final MethodHandle SYNOP_MODEL_WEIGHT_BANK_TOTAL_PHYSICAL_BYTES =
            SynopNativeLib.downcall("synop_model_weight_bank_total_physical_bytes", STATUS_2A);

    public static final MethodHandle SYNOP_MODEL_WEIGHT_BANK_VERIFY_COMPLETE =
            SynopNativeLib.downcall("synop_model_weight_bank_verify_complete", STATUS_2A);

    public static final MethodHandle SYNOP_MODEL_ADAPTER_LAYER_LORA =
            SynopNativeLib.downcall(
                    "synop_model_adapter_layer_lora",
                    FunctionDescriptor.of(
                            ValueLayout.JAVA_INT,
                            ValueLayout.JAVA_INT,
                            ValueLayout.ADDRESS,
                            ValueLayout.ADDRESS,
                            ValueLayout.JAVA_SHORT,
                            ValueLayout.JAVA_FLOAT,
                            ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_MODEL_ADAPTER_LAYER_STEERING =
            SynopNativeLib.downcall(
                    "synop_model_adapter_layer_steering",
                    FunctionDescriptor.of(
                            ValueLayout.JAVA_INT,
                            ValueLayout.JAVA_INT,
                            ValueLayout.ADDRESS,
                            ValueLayout.JAVA_FLOAT,
                            ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_MODEL_ADAPTER_LAYER_FREE =
            SynopNativeLib.downcall("synop_model_adapter_layer_free", FREE_DESC);

    public static final MethodHandle SYNOP_MODEL_ADAPTER_LAYER_APPLY =
            SynopNativeLib.downcall("synop_model_adapter_layer_apply", STATUS_3A);

    public static final MethodHandle SYNOP_MODEL_ADAPTER_BANK_FREE =
            SynopNativeLib.downcall("synop_model_adapter_bank_free", FREE_DESC);

    public static final MethodHandle SYNOP_MODEL_ADAPTER_BANK_ADAPTER_COUNT =
            SynopNativeLib.downcall("synop_model_adapter_bank_adapter_count", STATUS_2A);

    public static final MethodHandle SYNOP_MODEL_ADAPTER_BANK_REGISTER_ADAPTER =
            SynopNativeLib.downcall(
                    "synop_model_adapter_bank_register_adapter",
                    FunctionDescriptor.of(
                            ValueLayout.JAVA_INT,
                            ValueLayout.ADDRESS,
                            ValueLayout.JAVA_INT,
                            ValueLayout.ADDRESS,
                            ValueLayout.ADDRESS,
                            ValueLayout.ADDRESS,
                            ValueLayout.ADDRESS,
                            ValueLayout.JAVA_LONG,
                            ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_MODEL_ADAPTER_BANK_SWAP_ACTIVE_ADAPTER =
            SynopNativeLib.downcall(
                    "synop_model_adapter_bank_swap_active_adapter",
                    FunctionDescriptor.of(
                            ValueLayout.JAVA_INT,
                            ValueLayout.ADDRESS,
                            ValueLayout.JAVA_BOOLEAN,
                            ValueLayout.JAVA_INT,
                            ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_MODEL_ADAPTER_BANK_UNLOAD_ADAPTER =
            SynopNativeLib.downcall(
                    "synop_model_adapter_bank_unload_adapter",
                    FunctionDescriptor.of(
                            ValueLayout.JAVA_INT,
                            ValueLayout.ADDRESS,
                            ValueLayout.JAVA_INT,
                            ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_MODEL_BOUND_RUNTIME_FREE =
            SynopNativeLib.downcall("synop_model_bound_runtime_free", FREE_DESC);

    public static final MethodHandle SYNOP_MODEL_BOUND_RUNTIME_MODEL_ID =
            SynopNativeLib.downcall("synop_model_bound_runtime_model_id", HANDLE_STRING_OUT_DESC);

    public static final MethodHandle SYNOP_MODEL_BOUND_RUNTIME_ADAPTER_COUNT =
            SynopNativeLib.downcall("synop_model_bound_runtime_adapter_count", STATUS_2A);

    // =========================================================================
    // 3. Precision SSOT (8 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_MODEL_PRECISION_MANAGER_FREE =
            SynopNativeLib.downcall("synop_model_precision_manager_free", FREE_DESC);

    public static final MethodHandle SYNOP_MODEL_PRECISION_MANAGER_GUARD_EPOCH =
            SynopNativeLib.downcall("synop_model_precision_manager_guard_epoch", STATUS_2A);

    public static final MethodHandle SYNOP_MODEL_PRECISION_MANAGER_RESOLVE_PATH =
            SynopNativeLib.downcall(
                    "synop_model_precision_manager_resolve_path",
                    FunctionDescriptor.of(
                            ValueLayout.JAVA_INT,
                            ValueLayout.ADDRESS,
                            ValueLayout.JAVA_INT,
                            ValueLayout.ADDRESS,
                            ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_MODEL_PRECISION_SCOPE_FROM_DTYPE =
            SynopNativeLib.downcall("synop_model_precision_scope_from_dtype", STATUS_2A);

    public static final MethodHandle SYNOP_MODEL_QUANT_RECIPE_PRESET_COUNT =
            SynopNativeLib.downcall("synop_model_quant_recipe_preset_count", STATUS_1A);

    public static final MethodHandle SYNOP_MODEL_QUANT_RECIPE_PRESET_AT =
            SynopNativeLib.downcall(
                    "synop_model_quant_recipe_preset_at",
                    FunctionDescriptor.of(
                            ValueLayout.JAVA_INT,
                            ValueLayout.JAVA_LONG,
                            ValueLayout.ADDRESS,
                            ValueLayout.JAVA_LONG,
                            ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_MODEL_QAT_STE_POLICY_INIT =
            SynopNativeLib.downcall(
                    "synop_model_qat_ste_policy_init",
                    FunctionDescriptor.of(
                            ValueLayout.JAVA_INT,
                            ValueLayout.JAVA_BOOLEAN,
                            ValueLayout.JAVA_BOOLEAN,
                            ValueLayout.JAVA_BOOLEAN,
                            ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_MODEL_KV_CACHE_PRECISION_SPEC_VALIDATE =
            SynopNativeLib.downcall(
                    "synop_model_kv_cache_precision_spec_validate",
                    FunctionDescriptor.of(
                            ValueLayout.JAVA_INT,
                            ValueLayout.ADDRESS,
                            ValueLayout.ADDRESS,
                            ValueLayout.ADDRESS,
                            ValueLayout.ADDRESS,
                            ValueLayout.ADDRESS,
                            ValueLayout.ADDRESS,
                            ValueLayout.JAVA_BOOLEAN,
                            ValueLayout.JAVA_BOOLEAN,
                            ValueLayout.JAVA_SHORT,
                            ValueLayout.ADDRESS));

    // =========================================================================
    // 4. CoW ModelStateContainer (10 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_MODEL_STATE_CONTAINER_FREE =
            SynopNativeLib.downcall("synop_model_state_container_free", FREE_DESC);

    public static final MethodHandle SYNOP_MODEL_STATE_CONTAINER_STAMP =
            SynopNativeLib.downcall("synop_model_state_container_stamp", STATUS_2A);

    public static final MethodHandle SYNOP_MODEL_STATE_CONTAINER_ADVANCE_EPOCH =
            SynopNativeLib.downcall(
                    "synop_model_state_container_advance_epoch",
                    FunctionDescriptor.of(
                            ValueLayout.JAVA_INT,
                            ValueLayout.ADDRESS,
                            ValueLayout.JAVA_LONG,
                            ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_MODEL_STATE_CONTAINER_INSERT_SPIKING =
            SynopNativeLib.downcall(
                    "synop_model_state_container_insert_spiking",
                    FunctionDescriptor.of(
                            ValueLayout.JAVA_INT,
                            ValueLayout.ADDRESS,
                            ValueLayout.ADDRESS,
                            ValueLayout.JAVA_INT,
                            ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_MODEL_STATE_CONTAINER_INSERT_WORLD_LATENT =
            SynopNativeLib.downcall(
                    "synop_model_state_container_insert_world_latent",
                    FunctionDescriptor.of(
                            ValueLayout.JAVA_INT,
                            ValueLayout.ADDRESS,
                            ValueLayout.ADDRESS,
                            ValueLayout.JAVA_INT,
                            ValueLayout.ADDRESS,
                            ValueLayout.JAVA_LONG));

    public static final MethodHandle SYNOP_MODEL_STATE_CONTAINER_INSERT_CONTROL_WINDOW =
            SynopNativeLib.downcall(
                    "synop_model_state_container_insert_control_window",
                    FunctionDescriptor.of(
                            ValueLayout.JAVA_INT,
                            ValueLayout.ADDRESS,
                            ValueLayout.ADDRESS,
                            ValueLayout.JAVA_INT,
                            ValueLayout.ADDRESS,
                            ValueLayout.ADDRESS,
                            ValueLayout.JAVA_INT,
                            ValueLayout.JAVA_LONG));

    public static final MethodHandle SYNOP_MODEL_STATE_CONTAINER_INSERT_DENOISING_TRAJECTORY =
            SynopNativeLib.downcall(
                    "synop_model_state_container_insert_denoising_trajectory",
                    FunctionDescriptor.of(
                            ValueLayout.JAVA_INT,
                            ValueLayout.ADDRESS,
                            ValueLayout.ADDRESS,
                            ValueLayout.JAVA_INT,
                            ValueLayout.ADDRESS,
                            ValueLayout.JAVA_INT));

    public static final MethodHandle SYNOP_MODEL_STATE_CONTAINER_INSERT_DISCRETE_DIFFUSION =
            SynopNativeLib.downcall(
                    "synop_model_state_container_insert_discrete_diffusion",
                    FunctionDescriptor.of(
                            ValueLayout.JAVA_INT,
                            ValueLayout.ADDRESS,
                            ValueLayout.ADDRESS,
                            ValueLayout.JAVA_INT,
                            ValueLayout.ADDRESS,
                            ValueLayout.JAVA_LONG,
                            ValueLayout.JAVA_LONG,
                            ValueLayout.JAVA_INT,
                            ValueLayout.JAVA_INT,
                            ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_MODEL_STATE_CONTAINER_INSERT_CALIBRATION_STATS =
            SynopNativeLib.downcall(
                    "synop_model_state_container_insert_calibration_stats",
                    FunctionDescriptor.of(
                            ValueLayout.JAVA_INT,
                            ValueLayout.ADDRESS,
                            ValueLayout.ADDRESS,
                            ValueLayout.JAVA_INT,
                            ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_MODEL_STATE_CONTAINER_FORK_BRANCH =
            SynopNativeLib.downcall(
                    "synop_model_state_container_fork_branch",
                    FunctionDescriptor.of(
                            ValueLayout.JAVA_INT,
                            ValueLayout.ADDRESS,
                            ValueLayout.JAVA_BOOLEAN,
                            ValueLayout.ADDRESS));

    // =========================================================================
    // 5. Pure-Rust Multilingual Tokenizers (16 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_MODEL_TOKENIZER_FROM_HF_JSON =
            SynopNativeLib.downcall("synop_model_tokenizer_from_hf_json", STATUS_2A);

    public static final MethodHandle SYNOP_MODEL_TOKENIZER_BYTE_LEVEL_BPE_NEW =
            SynopNativeLib.downcall(
                    "synop_model_tokenizer_byte_level_bpe_new",
                    FunctionDescriptor.of(
                            ValueLayout.JAVA_INT,
                            ValueLayout.ADDRESS,
                            ValueLayout.ADDRESS,
                            ValueLayout.JAVA_LONG,
                            ValueLayout.ADDRESS,
                            ValueLayout.ADDRESS,
                            ValueLayout.JAVA_LONG,
                            ValueLayout.ADDRESS,
                            ValueLayout.JAVA_LONG,
                            ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_MODEL_TOKENIZER_WORDPIECE_NEW =
            SynopNativeLib.downcall(
                    "synop_model_tokenizer_wordpiece_new",
                    FunctionDescriptor.of(
                            ValueLayout.JAVA_INT,
                            ValueLayout.ADDRESS,
                            ValueLayout.ADDRESS,
                            ValueLayout.JAVA_LONG,
                            ValueLayout.ADDRESS,
                            ValueLayout.ADDRESS,
                            ValueLayout.JAVA_LONG,
                            ValueLayout.JAVA_BOOLEAN,
                            ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_MODEL_TOKENIZER_UNIGRAM_NEW =
            SynopNativeLib.downcall(
                    "synop_model_tokenizer_unigram_new",
                    FunctionDescriptor.of(
                            ValueLayout.JAVA_INT,
                            ValueLayout.ADDRESS,
                            ValueLayout.ADDRESS,
                            ValueLayout.JAVA_LONG,
                            ValueLayout.ADDRESS,
                            ValueLayout.JAVA_LONG,
                            ValueLayout.JAVA_BOOLEAN,
                            ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_MODEL_TOKENIZER_FREE =
            SynopNativeLib.downcall("synop_model_tokenizer_free", FREE_DESC);

    public static final MethodHandle SYNOP_MODEL_TOKENIZER_ALGORITHM_NAME =
            SynopNativeLib.downcall("synop_model_tokenizer_algorithm_name", HANDLE_STRING_OUT_DESC);

    public static final MethodHandle SYNOP_MODEL_TOKENIZER_VOCAB_SIZE =
            SynopNativeLib.downcall("synop_model_tokenizer_vocab_size", STATUS_2A);

    public static final MethodHandle SYNOP_MODEL_TOKENIZER_TOKEN_TO_ID =
            SynopNativeLib.downcall(
                    "synop_model_tokenizer_token_to_id",
                    FunctionDescriptor.of(
                            ValueLayout.JAVA_INT,
                            ValueLayout.ADDRESS,
                            ValueLayout.ADDRESS,
                            ValueLayout.ADDRESS,
                            ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_MODEL_TOKENIZER_ID_TO_TOKEN =
            SynopNativeLib.downcall(
                    "synop_model_tokenizer_id_to_token",
                    FunctionDescriptor.of(
                            ValueLayout.JAVA_INT,
                            ValueLayout.ADDRESS,
                            ValueLayout.JAVA_INT,
                            ValueLayout.ADDRESS,
                            ValueLayout.JAVA_LONG,
                            ValueLayout.ADDRESS,
                            ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_MODEL_TOKENIZER_IS_SPECIAL_TOKEN =
            SynopNativeLib.downcall(
                    "synop_model_tokenizer_is_special_token",
                    FunctionDescriptor.of(
                            ValueLayout.JAVA_INT,
                            ValueLayout.ADDRESS,
                            ValueLayout.JAVA_INT,
                            ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_MODEL_TOKENIZER_ENCODE =
            SynopNativeLib.downcall(
                    "synop_model_tokenizer_encode",
                    FunctionDescriptor.of(
                            ValueLayout.JAVA_INT,
                            ValueLayout.ADDRESS,
                            ValueLayout.ADDRESS,
                            ValueLayout.JAVA_BOOLEAN,
                            ValueLayout.ADDRESS,
                            ValueLayout.JAVA_LONG,
                            ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_MODEL_TOKENIZER_DECODE =
            SynopNativeLib.downcall(
                    "synop_model_tokenizer_decode",
                    FunctionDescriptor.of(
                            ValueLayout.JAVA_INT,
                            ValueLayout.ADDRESS,
                            ValueLayout.ADDRESS,
                            ValueLayout.JAVA_LONG,
                            ValueLayout.JAVA_BOOLEAN,
                            ValueLayout.ADDRESS,
                            ValueLayout.JAVA_LONG,
                            ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_MODEL_TOKENIZER_REGISTRY_NEW =
            SynopNativeLib.downcall("synop_model_tokenizer_registry_new", STATUS_1A);

    public static final MethodHandle SYNOP_MODEL_TOKENIZER_REGISTRY_FREE =
            SynopNativeLib.downcall("synop_model_tokenizer_registry_free", FREE_DESC);

    public static final MethodHandle SYNOP_MODEL_TOKENIZER_REGISTRY_LOAD_HF_JSON =
            SynopNativeLib.downcall("synop_model_tokenizer_registry_load_hf_json", STATUS_3A);

    public static final MethodHandle SYNOP_MODEL_GPT2_BYTE_TO_UNICODE_AT =
            SynopNativeLib.downcall(
                    "synop_model_gpt2_byte_to_unicode_at",
                    FunctionDescriptor.of(
                            ValueLayout.JAVA_INT,
                            ValueLayout.JAVA_BYTE,
                            ValueLayout.ADDRESS,
                            ValueLayout.JAVA_LONG,
                            ValueLayout.ADDRESS));

    // =========================================================================
    // 6. Multimodal Routing, BLAKE2b-256, Safety Bounds & Bridges (16 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_MODEL_MODALITY_REQUIRES_FP32_COORDS =
            SynopNativeLib.downcall("synop_model_modality_requires_fp32_coords", STATUS_2A);

    public static final MethodHandle SYNOP_MODEL_MODALITY_HASH =
            SynopNativeLib.downcall(
                    "synop_model_modality_hash",
                    FunctionDescriptor.of(
                            ValueLayout.JAVA_INT,
                            ValueLayout.ADDRESS,
                            ValueLayout.JAVA_INT,
                            ValueLayout.ADDRESS,
                            ValueLayout.JAVA_LONG,
                            ValueLayout.ADDRESS,
                            ValueLayout.ADDRESS,
                            ValueLayout.JAVA_LONG,
                            ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_MODEL_BLAKE2B_256 =
            SynopNativeLib.downcall(
                    "synop_model_blake2b_256",
                    FunctionDescriptor.of(
                            ValueLayout.JAVA_INT,
                            ValueLayout.ADDRESS,
                            ValueLayout.JAVA_LONG,
                            ValueLayout.ADDRESS,
                            ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_MODEL_ACTION_SAFETY_BOUNDS_NEW =
            SynopNativeLib.downcall(
                    "synop_model_action_safety_bounds_new",
                    FunctionDescriptor.of(
                            ValueLayout.JAVA_INT,
                            ValueLayout.ADDRESS,
                            ValueLayout.ADDRESS,
                            ValueLayout.JAVA_LONG,
                            ValueLayout.JAVA_BOOLEAN,
                            ValueLayout.JAVA_FLOAT,
                            ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_MODEL_ACTION_SAFETY_BOUNDS_FREE =
            SynopNativeLib.downcall("synop_model_action_safety_bounds_free", FREE_DESC);

    public static final MethodHandle SYNOP_MODEL_ACTION_SAFETY_BOUNDS_CLAMP =
            SynopNativeLib.downcall(
                    "synop_model_action_safety_bounds_clamp",
                    FunctionDescriptor.of(
                            ValueLayout.JAVA_INT,
                            ValueLayout.ADDRESS,
                            ValueLayout.ADDRESS,
                            ValueLayout.ADDRESS,
                            ValueLayout.JAVA_LONG,
                            ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_MODEL_MODALITY_PAYLOAD_NEW =
            SynopNativeLib.downcall("synop_model_modality_payload_new", STATUS_3A);

    public static final MethodHandle SYNOP_MODEL_MODALITY_PAYLOAD_FREE =
            SynopNativeLib.downcall("synop_model_modality_payload_free", FREE_DESC);

    public static final MethodHandle SYNOP_MODEL_MODALITY_PAYLOAD_VALIDATE =
            SynopNativeLib.downcall("synop_model_modality_payload_validate", STATUS_2A);

    public static final MethodHandle SYNOP_MODEL_MODALITY_PAYLOAD_KIND =
            SynopNativeLib.downcall("synop_model_modality_payload_kind", HANDLE_STRING_OUT_DESC);

    public static final MethodHandle SYNOP_MODEL_MODALITY_CODEC_REGISTRY_NEW =
            SynopNativeLib.downcall("synop_model_modality_codec_registry_new", STATUS_1A);

    public static final MethodHandle SYNOP_MODEL_MODALITY_CODEC_REGISTRY_FREE =
            SynopNativeLib.downcall("synop_model_modality_codec_registry_free", FREE_DESC);

    public static final MethodHandle SYNOP_MODEL_MODALITY_CODEC_REGISTRY_REGISTER_DENSE_F32_INPUT =
            SynopNativeLib.downcall(
                    "synop_model_modality_codec_registry_register_dense_f32_input",
                    FunctionDescriptor.of(
                            ValueLayout.JAVA_INT,
                            ValueLayout.ADDRESS,
                            ValueLayout.JAVA_INT,
                            ValueLayout.ADDRESS,
                            ValueLayout.JAVA_INT));

    public static final MethodHandle SYNOP_MODEL_MODALITY_CODEC_REGISTRY_HAS_INPUT_CODEC =
            SynopNativeLib.downcall("synop_model_modality_codec_registry_has_input_codec", STATUS_3A);

    public static final MethodHandle SYNOP_MODEL_MODALITY_SPAN_HEADER_INIT =
            SynopNativeLib.downcall(
                    "synop_model_modality_span_header_init",
                    FunctionDescriptor.of(
                            ValueLayout.JAVA_INT,
                            ValueLayout.JAVA_INT,
                            ValueLayout.JAVA_INT,
                            ValueLayout.ADDRESS,
                            ValueLayout.ADDRESS,
                            ValueLayout.JAVA_BYTE,
                            ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_MODEL_ENCODER_PROJECTOR_BRIDGE_INIT =
            SynopNativeLib.downcall(
                    "synop_model_encoder_projector_bridge_init",
                    FunctionDescriptor.of(
                            ValueLayout.JAVA_INT,
                            ValueLayout.ADDRESS,
                            ValueLayout.ADDRESS,
                            ValueLayout.ADDRESS,
                            ValueLayout.JAVA_INT,
                            ValueLayout.ADDRESS,
                            ValueLayout.JAVA_BOOLEAN,
                            ValueLayout.ADDRESS));

    // =========================================================================
    // 7. PathGlobMatcher, ParamTransform, WeightKeyMapper, ShardedManifest & ModelGraphBuilder (27 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_MODEL_PATH_GLOB_MATCHER_NEW =
            SynopNativeLib.downcall("synop_model_path_glob_matcher_new", STATUS_2A);

    public static final MethodHandle SYNOP_MODEL_PATH_GLOB_MATCHER_FREE =
            SynopNativeLib.downcall("synop_model_path_glob_matcher_free", FREE_DESC);

    public static final MethodHandle SYNOP_MODEL_PATH_GLOB_MATCHER_PATTERN =
            SynopNativeLib.downcall("synop_model_path_glob_matcher_pattern", HANDLE_STRING_OUT_DESC);

    public static final MethodHandle SYNOP_MODEL_PATH_GLOB_MATCHER_MATCHES =
            SynopNativeLib.downcall("synop_model_path_glob_matcher_matches", STATUS_3A);

    public static final MethodHandle SYNOP_MODEL_PARAM_TRANSFORM_WEIGHT_NORM =
            SynopNativeLib.downcall(
                    "synop_model_param_transform_weight_norm",
                    FunctionDescriptor.of(
                            ValueLayout.JAVA_INT,
                            ValueLayout.ADDRESS,
                            ValueLayout.JAVA_BYTE,
                            ValueLayout.JAVA_FLOAT,
                            ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_MODEL_PARAM_TRANSFORM_SPECTRAL_NORM =
            SynopNativeLib.downcall(
                    "synop_model_param_transform_spectral_norm",
                    FunctionDescriptor.of(
                            ValueLayout.JAVA_INT,
                            ValueLayout.ADDRESS,
                            ValueLayout.JAVA_BYTE,
                            ValueLayout.JAVA_FLOAT,
                            ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_MODEL_PARAM_TRANSFORM_SEMI_STRUCTURED_2TO4 =
            SynopNativeLib.downcall(
                    "synop_model_param_transform_semi_structured_2to4",
                    FunctionDescriptor.of(
                            ValueLayout.JAVA_INT,
                            ValueLayout.ADDRESS,
                            ValueLayout.JAVA_BYTE,
                            ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_MODEL_PARAM_TRANSFORM_SCALE_SHIFT =
            SynopNativeLib.downcall(
                    "synop_model_param_transform_scale_shift",
                    FunctionDescriptor.of(
                            ValueLayout.JAVA_INT,
                            ValueLayout.ADDRESS,
                            ValueLayout.ADDRESS,
                            ValueLayout.JAVA_BYTE,
                            ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_MODEL_PARAM_TRANSFORM_FREE =
            SynopNativeLib.downcall("synop_model_param_transform_free", FREE_DESC);

    public static final MethodHandle SYNOP_MODEL_PARAM_TRANSFORM_APPLY =
            SynopNativeLib.downcall("synop_model_param_transform_apply", STATUS_3A);

    public static final MethodHandle SYNOP_MODEL_WEIGHT_KEY_MAPPER_NEW =
            SynopNativeLib.downcall("synop_model_weight_key_mapper_new", STATUS_1A);

    public static final MethodHandle SYNOP_MODEL_WEIGHT_KEY_MAPPER_FREE =
            SynopNativeLib.downcall("synop_model_weight_key_mapper_free", FREE_DESC);

    public static final MethodHandle SYNOP_MODEL_WEIGHT_KEY_MAPPER_ADD_EXACT =
            SynopNativeLib.downcall("synop_model_weight_key_mapper_add_exact", STATUS_3A);

    public static final MethodHandle SYNOP_MODEL_WEIGHT_KEY_MAPPER_ADD_PREFIX =
            SynopNativeLib.downcall("synop_model_weight_key_mapper_add_prefix", STATUS_3A);

    public static final MethodHandle SYNOP_MODEL_WEIGHT_KEY_MAPPER_RULE_COUNT =
            SynopNativeLib.downcall("synop_model_weight_key_mapper_rule_count", STATUS_2A);

    public static final MethodHandle SYNOP_MODEL_WEIGHT_KEY_MAPPER_MAP_HF_TO_SYNOP =
            SynopNativeLib.downcall("synop_model_weight_key_mapper_map_hf_to_synop", HANDLE_KEY_MAP_OUT_DESC);

    public static final MethodHandle SYNOP_MODEL_WEIGHT_KEY_MAPPER_MAP_SYNOP_TO_HF =
            SynopNativeLib.downcall("synop_model_weight_key_mapper_map_synop_to_hf", HANDLE_KEY_MAP_OUT_DESC);

    public static final MethodHandle SYNOP_MODEL_SHARDED_MANIFEST_NEW =
            SynopNativeLib.downcall(
                    "synop_model_sharded_manifest_new",
                    FunctionDescriptor.of(
                            ValueLayout.JAVA_INT,
                            ValueLayout.ADDRESS,
                            ValueLayout.ADDRESS,
                            ValueLayout.ADDRESS,
                            ValueLayout.ADDRESS,
                            ValueLayout.JAVA_LONG,
                            ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_MODEL_SHARDED_MANIFEST_FREE =
            SynopNativeLib.downcall("synop_model_sharded_manifest_free", FREE_DESC);

    public static final MethodHandle SYNOP_MODEL_SHARDED_MANIFEST_SHARD_COUNT =
            SynopNativeLib.downcall("synop_model_sharded_manifest_shard_count", STATUS_2A);

    public static final MethodHandle SYNOP_MODEL_SHARDED_MANIFEST_FINGERPRINT =
            SynopNativeLib.downcall("synop_model_sharded_manifest_fingerprint", STATUS_2A);

    public static final MethodHandle SYNOP_MODEL_GRAPH_BUILDER_NEW =
            SynopNativeLib.downcall(
                    "synop_model_graph_builder_new",
                    FunctionDescriptor.of(
                            ValueLayout.JAVA_INT,
                            ValueLayout.ADDRESS,
                            ValueLayout.JAVA_INT,
                            ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_MODEL_GRAPH_BUILDER_FREE =
            SynopNativeLib.downcall("synop_model_graph_builder_free", FREE_DESC);

    public static final MethodHandle SYNOP_MODEL_GRAPH_BUILDER_ADD_LINEAR_SUBNET =
            SynopNativeLib.downcall(
                    "synop_model_graph_builder_add_linear_subnet",
                    FunctionDescriptor.of(
                            ValueLayout.JAVA_INT,
                            ValueLayout.ADDRESS,
                            ValueLayout.ADDRESS,
                            ValueLayout.JAVA_INT,
                            ValueLayout.JAVA_INT,
                            ValueLayout.JAVA_LONG));

    public static final MethodHandle SYNOP_MODEL_GRAPH_BUILDER_CONNECT_PORTS =
            SynopNativeLib.downcall(
                    "synop_model_graph_builder_connect_ports",
                    FunctionDescriptor.of(
                            ValueLayout.JAVA_INT,
                            ValueLayout.ADDRESS,
                            ValueLayout.ADDRESS,
                            ValueLayout.ADDRESS,
                            ValueLayout.ADDRESS,
                            ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_MODEL_GRAPH_BUILDER_PIN_FP32_COORD_PATH =
            SynopNativeLib.downcall("synop_model_graph_builder_pin_fp32_coord_path", STATUS_2A);

    public static final MethodHandle SYNOP_MODEL_GRAPH_BUILDER_BUILD_SUMMARY =
            SynopNativeLib.downcall("synop_model_graph_builder_build_summary", STATUS_2A);

    // =========================================================================
    // 8. JSON Parser, Builtin Recipe Specs & Full 138-Symbol Catalog (6 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_MODEL_PARSE_JSON_KIND =
            SynopNativeLib.downcall("synop_model_parse_json_kind", HANDLE_STRING_OUT_DESC);

    public static final MethodHandle SYNOP_MODEL_BUILTIN_RECIPE_COUNT =
            SynopNativeLib.downcall("synop_model_builtin_recipe_count", STATUS_1A);

    public static final MethodHandle SYNOP_MODEL_BUILTIN_RECIPE_FAMILY_AT =
            SynopNativeLib.downcall(
                    "synop_model_builtin_recipe_family_at",
                    FunctionDescriptor.of(
                            ValueLayout.JAVA_INT,
                            ValueLayout.JAVA_LONG,
                            ValueLayout.ADDRESS,
                            ValueLayout.JAVA_LONG,
                            ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_MODEL_BUILTIN_RECIPE_MODEL_TYPE_COUNT =
            SynopNativeLib.downcall(
                    "synop_model_builtin_recipe_model_type_count",
                    FunctionDescriptor.of(
                            ValueLayout.JAVA_INT,
                            ValueLayout.JAVA_LONG,
                            ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_MODEL_BUILTIN_RECIPE_MODEL_TYPE_AT =
            SynopNativeLib.downcall(
                    "synop_model_builtin_recipe_model_type_at",
                    FunctionDescriptor.of(
                            ValueLayout.JAVA_INT,
                            ValueLayout.JAVA_LONG,
                            ValueLayout.JAVA_LONG,
                            ValueLayout.ADDRESS,
                            ValueLayout.JAVA_LONG,
                            ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_MODEL_ARCHITECTURE_CATALOG =
            SynopNativeLib.downcall("synop_model_architecture_catalog", STATUS_1A);
}
