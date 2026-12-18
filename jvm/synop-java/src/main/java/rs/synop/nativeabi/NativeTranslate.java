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
 * {@code cpp/include/synop/synop_c_translate.h} (2 fixed-layout C99 POD structs,
 * {@code synop_string_free}, and all 20 {@code synop_translate_*} functions).
 */
public final class NativeTranslate {
    private NativeTranslate() {}

    // =========================================================================
    // 1. 2 Fixed-Layout C99 POD StructLayouts (verified against SYNOP_STATIC_ASSERT)
    // =========================================================================

    /** 1. {@code SynopEquivalenceReport}: 48 bytes, align 8. */
    public static final StructLayout EQUIVALENCE_REPORT_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_INT.withName("passed"),
            ValueLayout.JAVA_INT.withName("_pad0"),
            ValueLayout.JAVA_LONG.withName("num_elements"),
            ValueLayout.JAVA_LONG.withName("non_finite_count"),
            ValueLayout.JAVA_DOUBLE.withName("max_abs_err"),
            ValueLayout.JAVA_DOUBLE.withName("max_rel_err"),
            ValueLayout.JAVA_DOUBLE.withName("cosine_similarity")
    );
    public static final VarHandle VH_EQ_PASSED =
            EQUIVALENCE_REPORT_LAYOUT.varHandle(PathElement.groupElement("passed"));
    public static final VarHandle VH_EQ_NUM_ELEMENTS =
            EQUIVALENCE_REPORT_LAYOUT.varHandle(PathElement.groupElement("num_elements"));
    public static final VarHandle VH_EQ_NON_FINITE_COUNT =
            EQUIVALENCE_REPORT_LAYOUT.varHandle(PathElement.groupElement("non_finite_count"));
    public static final VarHandle VH_EQ_MAX_ABS_ERR =
            EQUIVALENCE_REPORT_LAYOUT.varHandle(PathElement.groupElement("max_abs_err"));
    public static final VarHandle VH_EQ_MAX_REL_ERR =
            EQUIVALENCE_REPORT_LAYOUT.varHandle(PathElement.groupElement("max_rel_err"));
    public static final VarHandle VH_EQ_COSINE_SIMILARITY =
            EQUIVALENCE_REPORT_LAYOUT.varHandle(PathElement.groupElement("cosine_similarity"));

    /** 2. {@code SynopHubCertSummary}: 32 bytes, align 8. */
    public static final StructLayout HUB_CERT_SUMMARY_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_INT.withName("certified"),
            ValueLayout.JAVA_INT.withName("all_finite"),
            ValueLayout.JAVA_INT.withName("grad_check_passed"),
            ValueLayout.JAVA_INT.withName("norm_has_critical"),
            ValueLayout.JAVA_LONG.withName("dims_tested_count"),
            ValueLayout.JAVA_DOUBLE.withName("grad_max_rel_err")
    );
    public static final VarHandle VH_CERT_CERTIFIED =
            HUB_CERT_SUMMARY_LAYOUT.varHandle(PathElement.groupElement("certified"));
    public static final VarHandle VH_CERT_ALL_FINITE =
            HUB_CERT_SUMMARY_LAYOUT.varHandle(PathElement.groupElement("all_finite"));
    public static final VarHandle VH_CERT_GRAD_CHECK_PASSED =
            HUB_CERT_SUMMARY_LAYOUT.varHandle(PathElement.groupElement("grad_check_passed"));
    public static final VarHandle VH_CERT_NORM_HAS_CRITICAL =
            HUB_CERT_SUMMARY_LAYOUT.varHandle(PathElement.groupElement("norm_has_critical"));
    public static final VarHandle VH_CERT_DIMS_TESTED_COUNT =
            HUB_CERT_SUMMARY_LAYOUT.varHandle(PathElement.groupElement("dims_tested_count"));
    public static final VarHandle VH_CERT_GRAD_MAX_REL_ERR =
            HUB_CERT_SUMMARY_LAYOUT.varHandle(PathElement.groupElement("grad_max_rel_err"));

    // =========================================================================
    // 2. Heap-Allocated UTF-8 C String Releaser (`synop_c.h`)
    // =========================================================================

    /** {@code void synop_string_free(char* ptr)} */
    public static final MethodHandle SYNOP_STRING_FREE = SynopNativeLib.downcall(
            "synop_string_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    // =========================================================================
    // 3. All 20 Pure C99 ABI Symbols (`synop_c_translate.h`)
    // =========================================================================

    private static final FunctionDescriptor OUT_JSON_ONLY_DESC =
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS);

    private static final FunctionDescriptor STR_TO_OUT_JSON_DESC =
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS);

    private static final FunctionDescriptor TWO_STR_TO_OUT_JSON_DESC = FunctionDescriptor.of(
            ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS);

    private static final FunctionDescriptor THREE_STR_TO_OUT_JSON_DESC = FunctionDescriptor.of(
            ValueLayout.JAVA_INT,
            ValueLayout.ADDRESS,
            ValueLayout.ADDRESS,
            ValueLayout.ADDRESS,
            ValueLayout.ADDRESS);

    private static final FunctionDescriptor TRANSPOSE_4D_DESC = FunctionDescriptor.of(
            ValueLayout.JAVA_INT,
            ValueLayout.ADDRESS,
            ValueLayout.JAVA_LONG,
            ValueLayout.JAVA_LONG,
            ValueLayout.JAVA_LONG,
            ValueLayout.JAVA_LONG,
            ValueLayout.ADDRESS,
            ValueLayout.JAVA_LONG);

    private static final FunctionDescriptor ROPE_PERMUTE_DESC = FunctionDescriptor.of(
            ValueLayout.JAVA_INT,
            ValueLayout.ADDRESS,
            ValueLayout.JAVA_LONG,
            ValueLayout.JAVA_LONG,
            ValueLayout.JAVA_LONG,
            ValueLayout.ADDRESS,
            ValueLayout.JAVA_LONG);

    /** 1. {@code synop_translate_supported_dialects_json} */
    public static final MethodHandle SYNOP_TRANSLATE_SUPPORTED_DIALECTS_JSON =
            SynopNativeLib.downcall("synop_translate_supported_dialects_json", OUT_JSON_ONLY_DESC);

    /** 2. {@code synop_translate_supported_hf_families_json} */
    public static final MethodHandle SYNOP_TRANSLATE_SUPPORTED_HF_FAMILIES_JSON =
            SynopNativeLib.downcall("synop_translate_supported_hf_families_json", OUT_JSON_ONLY_DESC);

    /** 3. {@code synop_translate_ingest_hf_config} */
    public static final MethodHandle SYNOP_TRANSLATE_INGEST_HF_CONFIG =
            SynopNativeLib.downcall("synop_translate_ingest_hf_config", TWO_STR_TO_OUT_JSON_DESC);

    /** 4. {@code synop_translate_purify_and_verify} */
    public static final MethodHandle SYNOP_TRANSLATE_PURIFY_AND_VERIFY =
            SynopNativeLib.downcall("synop_translate_purify_and_verify", STR_TO_OUT_JSON_DESC);

    /** 5. {@code synop_translate_transpile_ir} */
    public static final MethodHandle SYNOP_TRANSLATE_TRANSPILE_IR =
            SynopNativeLib.downcall("synop_translate_transpile_ir", TWO_STR_TO_OUT_JSON_DESC);

    /** 6. {@code synop_translate_transpile_hf_config} */
    public static final MethodHandle SYNOP_TRANSLATE_TRANSPILE_HF_CONFIG =
            SynopNativeLib.downcall("synop_translate_transpile_hf_config", THREE_STR_TO_OUT_JSON_DESC);

    /** 7. {@code synop_translate_weave_all} */
    public static final MethodHandle SYNOP_TRANSLATE_WEAVE_ALL =
            SynopNativeLib.downcall("synop_translate_weave_all", STR_TO_OUT_JSON_DESC);

    /** 8. {@code synop_translate_build_weight_plan} */
    public static final MethodHandle SYNOP_TRANSLATE_BUILD_WEIGHT_PLAN = SynopNativeLib.downcall(
            "synop_translate_build_weight_plan",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    /** 9. {@code synop_translate_transpose_2d_f32} */
    public static final MethodHandle SYNOP_TRANSLATE_TRANSPOSE_2D_F32 = SynopNativeLib.downcall(
            "synop_translate_transpose_2d_f32",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG));

    /** 10. {@code synop_translate_transpose_oihw_to_hwio_f32} */
    public static final MethodHandle SYNOP_TRANSLATE_TRANSPOSE_OIHW_TO_HWIO_F32 =
            SynopNativeLib.downcall("synop_translate_transpose_oihw_to_hwio_f32", TRANSPOSE_4D_DESC);

    /** 11. {@code synop_translate_transpose_hwio_to_oihw_f32} */
    public static final MethodHandle SYNOP_TRANSLATE_TRANSPOSE_HWIO_TO_OIHW_F32 =
            SynopNativeLib.downcall("synop_translate_transpose_hwio_to_oihw_f32", TRANSPOSE_4D_DESC);

    /** 12. {@code synop_translate_split_fused_qkv_f32} */
    public static final MethodHandle SYNOP_TRANSLATE_SPLIT_FUSED_QKV_F32 = SynopNativeLib.downcall(
            "synop_translate_split_fused_qkv_f32",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    /** 13. {@code synop_translate_fuse_qkv_f32} */
    public static final MethodHandle SYNOP_TRANSLATE_FUSE_QKV_F32 = SynopNativeLib.downcall(
            "synop_translate_fuse_qkv_f32",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG));

    /** 14. {@code synop_translate_rope_interleaved_to_half_f32} */
    public static final MethodHandle SYNOP_TRANSLATE_ROPE_INTERLEAVED_TO_HALF_F32 =
            SynopNativeLib.downcall("synop_translate_rope_interleaved_to_half_f32", ROPE_PERMUTE_DESC);

    /** 15. {@code synop_translate_rope_half_to_interleaved_f32} */
    public static final MethodHandle SYNOP_TRANSLATE_ROPE_HALF_TO_INTERLEAVED_F32 =
            SynopNativeLib.downcall("synop_translate_rope_half_to_interleaved_f32", ROPE_PERMUTE_DESC);

    /** 16. {@code synop_translate_verify_equivalence_f32} */
    public static final MethodHandle SYNOP_TRANSLATE_VERIFY_EQUIVALENCE_F32 = SynopNativeLib.downcall(
            "synop_translate_verify_equivalence_f32",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.ADDRESS));

    /** 17. {@code synop_translate_certify_model_hub} */
    public static final MethodHandle SYNOP_TRANSLATE_CERTIFY_MODEL_HUB = SynopNativeLib.downcall(
            "synop_translate_certify_model_hub",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    /** 18. {@code synop_translate_list_rewrite_ops_json} */
    public static final MethodHandle SYNOP_TRANSLATE_LIST_REWRITE_OPS_JSON =
            SynopNativeLib.downcall("synop_translate_list_rewrite_ops_json", OUT_JSON_ONLY_DESC);

    /** 19. {@code synop_translate_symbol_through_hub_json} */
    public static final MethodHandle SYNOP_TRANSLATE_SYMBOL_THROUGH_HUB_JSON =
            SynopNativeLib.downcall("synop_translate_symbol_through_hub_json", THREE_STR_TO_OUT_JSON_DESC);

    /** 20. {@code synop_translate_kwarg_through_hub_json} */
    public static final MethodHandle SYNOP_TRANSLATE_KWARG_THROUGH_HUB_JSON = SynopNativeLib.downcall(
            "synop_translate_kwarg_through_hub_json",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));
}
