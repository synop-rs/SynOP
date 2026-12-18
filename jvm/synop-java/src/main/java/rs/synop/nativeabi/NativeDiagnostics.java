package rs.synop.nativeabi;

import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.MemoryLayout;
import java.lang.foreign.MemoryLayout.PathElement;
import java.lang.foreign.StructLayout;
import java.lang.foreign.ValueLayout;
import java.lang.invoke.MethodHandle;
import java.lang.invoke.VarHandle;

/**
 * Exact Panama FFM struct layouts, callback descriptors, and downcall {@link MethodHandle}
 * bindings for {@code cpp/include/synop/synop_c_diagnostics.h} (5 C99 POD structs, 3 callback
 * typedefs, 16 functions).
 */
public final class NativeDiagnostics {
    private NativeDiagnostics() {}

    // =========================================================================
    // Finite-Difference Method Tags (matching synop_c_diagnostics.h)
    // =========================================================================

    public static final int SYNOP_FD_FORWARD_1ST = 0;
    public static final int SYNOP_FD_CENTRAL_2ND = 1;
    public static final int SYNOP_FD_RICHARDSON_4TH = 2;

    // =========================================================================
    // 1. 3 C99 Callback FunctionDescriptors
    // =========================================================================

    /** {@code SynopStatus (*SynopDiagScalarFn)(const double* x, size_t len, void* user_data, double* out_val)} */
    public static final FunctionDescriptor SCALAR_FN = FunctionDescriptor.of(
            ValueLayout.JAVA_INT,
            ValueLayout.ADDRESS,
            ValueLayout.JAVA_LONG,
            ValueLayout.ADDRESS,
            ValueLayout.ADDRESS);

    /** {@code SynopStatus (*SynopDiagVecFn)(const double* v, size_t in_len, void* user_data, double* out_y, size_t out_len)} */
    public static final FunctionDescriptor VEC_FN = FunctionDescriptor.of(
            ValueLayout.JAVA_INT,
            ValueLayout.ADDRESS,
            ValueLayout.JAVA_LONG,
            ValueLayout.ADDRESS,
            ValueLayout.ADDRESS,
            ValueLayout.JAVA_LONG);

    /** {@code void (*SynopDiagDropFn)(void* user_data)} */
    public static final FunctionDescriptor DROP_FN = FunctionDescriptor.ofVoid(ValueLayout.ADDRESS);

    // =========================================================================
    // 2. 5 Fixed-Layout C99 POD StructLayouts (verified against SYNOP_STATIC_ASSERT)
    // =========================================================================

    /** 1. {@code SynopJacobianSpectrumInfo}: 80 bytes, align 8. */
    public static final StructLayout JACOBIAN_SPECTRUM_INFO_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_LONG.withName("in_dim"),
            ValueLayout.JAVA_LONG.withName("out_dim"),
            ValueLayout.JAVA_DOUBLE.withName("sigma_max"),
            ValueLayout.JAVA_DOUBLE.withName("sigma_min"),
            ValueLayout.JAVA_DOUBLE.withName("condition_number"),
            ValueLayout.JAVA_DOUBLE.withName("frobenius_norm_sq"),
            ValueLayout.JAVA_DOUBLE.withName("frobenius_norm"),
            ValueLayout.JAVA_DOUBLE.withName("mean_squared_gain_chi1"),
            ValueLayout.JAVA_DOUBLE.withName("stable_rank"),
            ValueLayout.JAVA_DOUBLE.withName("effective_rank")
    );
    public static final VarHandle VH_JSPEC_IN_DIM =
            JACOBIAN_SPECTRUM_INFO_LAYOUT.varHandle(PathElement.groupElement("in_dim"));
    public static final VarHandle VH_JSPEC_OUT_DIM =
            JACOBIAN_SPECTRUM_INFO_LAYOUT.varHandle(PathElement.groupElement("out_dim"));
    public static final VarHandle VH_JSPEC_SIGMA_MAX =
            JACOBIAN_SPECTRUM_INFO_LAYOUT.varHandle(PathElement.groupElement("sigma_max"));
    public static final VarHandle VH_JSPEC_SIGMA_MIN =
            JACOBIAN_SPECTRUM_INFO_LAYOUT.varHandle(PathElement.groupElement("sigma_min"));
    public static final VarHandle VH_JSPEC_CONDITION_NUMBER =
            JACOBIAN_SPECTRUM_INFO_LAYOUT.varHandle(PathElement.groupElement("condition_number"));
    public static final VarHandle VH_JSPEC_FROBENIUS_NORM_SQ =
            JACOBIAN_SPECTRUM_INFO_LAYOUT.varHandle(PathElement.groupElement("frobenius_norm_sq"));
    public static final VarHandle VH_JSPEC_FROBENIUS_NORM =
            JACOBIAN_SPECTRUM_INFO_LAYOUT.varHandle(PathElement.groupElement("frobenius_norm"));
    public static final VarHandle VH_JSPEC_MEAN_SQUARED_GAIN_CHI1 =
            JACOBIAN_SPECTRUM_INFO_LAYOUT.varHandle(PathElement.groupElement("mean_squared_gain_chi1"));
    public static final VarHandle VH_JSPEC_STABLE_RANK =
            JACOBIAN_SPECTRUM_INFO_LAYOUT.varHandle(PathElement.groupElement("stable_rank"));
    public static final VarHandle VH_JSPEC_EFFECTIVE_RANK =
            JACOBIAN_SPECTRUM_INFO_LAYOUT.varHandle(PathElement.groupElement("effective_rank"));

    /** 2. {@code SynopGradCheckInfo}: 56 bytes, align 8. */
    public static final StructLayout GRAD_CHECK_INFO_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_LONG.withName("num_elements"),
            ValueLayout.JAVA_LONG.withName("worst_index"),
            ValueLayout.JAVA_LONG.withName("non_finite_count"),
            ValueLayout.JAVA_DOUBLE.withName("max_abs_err"),
            ValueLayout.JAVA_DOUBLE.withName("max_rel_err"),
            ValueLayout.JAVA_DOUBLE.withName("mean_abs_err"),
            ValueLayout.JAVA_BYTE.withName("passed"),
            ValueLayout.JAVA_BYTE.withName("method"),
            MemoryLayout.paddingLayout(6)
    );
    public static final VarHandle VH_GC_NUM_ELEMENTS =
            GRAD_CHECK_INFO_LAYOUT.varHandle(PathElement.groupElement("num_elements"));
    public static final VarHandle VH_GC_WORST_INDEX =
            GRAD_CHECK_INFO_LAYOUT.varHandle(PathElement.groupElement("worst_index"));
    public static final VarHandle VH_GC_NON_FINITE_COUNT =
            GRAD_CHECK_INFO_LAYOUT.varHandle(PathElement.groupElement("non_finite_count"));
    public static final VarHandle VH_GC_MAX_ABS_ERR =
            GRAD_CHECK_INFO_LAYOUT.varHandle(PathElement.groupElement("max_abs_err"));
    public static final VarHandle VH_GC_MAX_REL_ERR =
            GRAD_CHECK_INFO_LAYOUT.varHandle(PathElement.groupElement("max_rel_err"));
    public static final VarHandle VH_GC_MEAN_ABS_ERR =
            GRAD_CHECK_INFO_LAYOUT.varHandle(PathElement.groupElement("mean_abs_err"));
    public static final VarHandle VH_GC_PASSED =
            GRAD_CHECK_INFO_LAYOUT.varHandle(PathElement.groupElement("passed"));
    public static final VarHandle VH_GC_METHOD =
            GRAD_CHECK_INFO_LAYOUT.varHandle(PathElement.groupElement("method"));

    /** 3. {@code SynopAdjointCheckInfo}: 48 bytes, align 8. */
    public static final StructLayout ADJOINT_CHECK_INFO_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_LONG.withName("num_probes"),
            ValueLayout.JAVA_LONG.withName("worst_probe"),
            ValueLayout.JAVA_LONG.withName("non_finite_count"),
            ValueLayout.JAVA_DOUBLE.withName("max_abs_err"),
            ValueLayout.JAVA_DOUBLE.withName("max_rel_err"),
            ValueLayout.JAVA_BYTE.withName("passed"),
            MemoryLayout.paddingLayout(7)
    );
    public static final VarHandle VH_ADJ_NUM_PROBES =
            ADJOINT_CHECK_INFO_LAYOUT.varHandle(PathElement.groupElement("num_probes"));
    public static final VarHandle VH_ADJ_WORST_PROBE =
            ADJOINT_CHECK_INFO_LAYOUT.varHandle(PathElement.groupElement("worst_probe"));
    public static final VarHandle VH_ADJ_NON_FINITE_COUNT =
            ADJOINT_CHECK_INFO_LAYOUT.varHandle(PathElement.groupElement("non_finite_count"));
    public static final VarHandle VH_ADJ_MAX_ABS_ERR =
            ADJOINT_CHECK_INFO_LAYOUT.varHandle(PathElement.groupElement("max_abs_err"));
    public static final VarHandle VH_ADJ_MAX_REL_ERR =
            ADJOINT_CHECK_INFO_LAYOUT.varHandle(PathElement.groupElement("max_rel_err"));
    public static final VarHandle VH_ADJ_PASSED =
            ADJOINT_CHECK_INFO_LAYOUT.varHandle(PathElement.groupElement("passed"));

    /** 4. {@code SynopTensorNormInfo}: 112 bytes, align 8. */
    public static final StructLayout TENSOR_NORM_INFO_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_LONG.withName("numel"),
            ValueLayout.JAVA_LONG.withName("nan_count"),
            ValueLayout.JAVA_LONG.withName("pos_inf_count"),
            ValueLayout.JAVA_LONG.withName("neg_inf_count"),
            ValueLayout.JAVA_DOUBLE.withName("l1_norm"),
            ValueLayout.JAVA_DOUBLE.withName("l2_norm"),
            ValueLayout.JAVA_DOUBLE.withName("linf_norm"),
            ValueLayout.JAVA_DOUBLE.withName("rms_norm"),
            ValueLayout.JAVA_DOUBLE.withName("crest_factor"),
            ValueLayout.JAVA_DOUBLE.withName("zero_fraction"),
            ValueLayout.JAVA_DOUBLE.withName("subnormal_fraction"),
            ValueLayout.JAVA_DOUBLE.withName("fp8_e4m3_headroom_db"),
            ValueLayout.JAVA_DOUBLE.withName("spectral_norm"),
            ValueLayout.JAVA_DOUBLE.withName("stable_rank")
    );
    public static final VarHandle VH_TNORM_NUMEL =
            TENSOR_NORM_INFO_LAYOUT.varHandle(PathElement.groupElement("numel"));
    public static final VarHandle VH_TNORM_NAN_COUNT =
            TENSOR_NORM_INFO_LAYOUT.varHandle(PathElement.groupElement("nan_count"));
    public static final VarHandle VH_TNORM_POS_INF_COUNT =
            TENSOR_NORM_INFO_LAYOUT.varHandle(PathElement.groupElement("pos_inf_count"));
    public static final VarHandle VH_TNORM_NEG_INF_COUNT =
            TENSOR_NORM_INFO_LAYOUT.varHandle(PathElement.groupElement("neg_inf_count"));
    public static final VarHandle VH_TNORM_L1_NORM =
            TENSOR_NORM_INFO_LAYOUT.varHandle(PathElement.groupElement("l1_norm"));
    public static final VarHandle VH_TNORM_L2_NORM =
            TENSOR_NORM_INFO_LAYOUT.varHandle(PathElement.groupElement("l2_norm"));
    public static final VarHandle VH_TNORM_LINF_NORM =
            TENSOR_NORM_INFO_LAYOUT.varHandle(PathElement.groupElement("linf_norm"));
    public static final VarHandle VH_TNORM_RMS_NORM =
            TENSOR_NORM_INFO_LAYOUT.varHandle(PathElement.groupElement("rms_norm"));
    public static final VarHandle VH_TNORM_CREST_FACTOR =
            TENSOR_NORM_INFO_LAYOUT.varHandle(PathElement.groupElement("crest_factor"));
    public static final VarHandle VH_TNORM_ZERO_FRACTION =
            TENSOR_NORM_INFO_LAYOUT.varHandle(PathElement.groupElement("zero_fraction"));
    public static final VarHandle VH_TNORM_SUBNORMAL_FRACTION =
            TENSOR_NORM_INFO_LAYOUT.varHandle(PathElement.groupElement("subnormal_fraction"));
    public static final VarHandle VH_TNORM_FP8_HEADROOM_DB =
            TENSOR_NORM_INFO_LAYOUT.varHandle(PathElement.groupElement("fp8_e4m3_headroom_db"));
    public static final VarHandle VH_TNORM_SPECTRAL_NORM =
            TENSOR_NORM_INFO_LAYOUT.varHandle(PathElement.groupElement("spectral_norm"));
    public static final VarHandle VH_TNORM_STABLE_RANK =
            TENSOR_NORM_INFO_LAYOUT.varHandle(PathElement.groupElement("stable_rank"));

    /** 5. {@code SynopLayerHealthInfo}: 64 bytes, align 8. */
    public static final StructLayout LAYER_HEALTH_INFO_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_DOUBLE.withName("weight_l2"),
            ValueLayout.JAVA_DOUBLE.withName("grad_l2"),
            ValueLayout.JAVA_DOUBLE.withName("update_l2"),
            ValueLayout.JAVA_DOUBLE.withName("update_to_weight_ratio"),
            ValueLayout.JAVA_DOUBLE.withName("grad_to_weight_ratio"),
            ValueLayout.JAVA_DOUBLE.withName("grad_norm_z_score"),
            ValueLayout.JAVA_BYTE.withName("clip_saturated"),
            ValueLayout.JAVA_BYTE.withName("has_critical"),
            ValueLayout.JAVA_SHORT.withName("finding_count"),
            MemoryLayout.paddingLayout(4),
            ValueLayout.JAVA_INT.withName("path_id"),
            MemoryLayout.paddingLayout(4)
    );
    public static final VarHandle VH_HEALTH_WEIGHT_L2 =
            LAYER_HEALTH_INFO_LAYOUT.varHandle(PathElement.groupElement("weight_l2"));
    public static final VarHandle VH_HEALTH_GRAD_L2 =
            LAYER_HEALTH_INFO_LAYOUT.varHandle(PathElement.groupElement("grad_l2"));
    public static final VarHandle VH_HEALTH_UPDATE_L2 =
            LAYER_HEALTH_INFO_LAYOUT.varHandle(PathElement.groupElement("update_l2"));
    public static final VarHandle VH_HEALTH_UPDATE_TO_WEIGHT_RATIO =
            LAYER_HEALTH_INFO_LAYOUT.varHandle(PathElement.groupElement("update_to_weight_ratio"));
    public static final VarHandle VH_HEALTH_GRAD_TO_WEIGHT_RATIO =
            LAYER_HEALTH_INFO_LAYOUT.varHandle(PathElement.groupElement("grad_to_weight_ratio"));
    public static final VarHandle VH_HEALTH_GRAD_NORM_Z_SCORE =
            LAYER_HEALTH_INFO_LAYOUT.varHandle(PathElement.groupElement("grad_norm_z_score"));
    public static final VarHandle VH_HEALTH_CLIP_SATURATED =
            LAYER_HEALTH_INFO_LAYOUT.varHandle(PathElement.groupElement("clip_saturated"));
    public static final VarHandle VH_HEALTH_HAS_CRITICAL =
            LAYER_HEALTH_INFO_LAYOUT.varHandle(PathElement.groupElement("has_critical"));
    public static final VarHandle VH_HEALTH_FINDING_COUNT =
            LAYER_HEALTH_INFO_LAYOUT.varHandle(PathElement.groupElement("finding_count"));
    public static final VarHandle VH_HEALTH_PATH_ID =
            LAYER_HEALTH_INFO_LAYOUT.varHandle(PathElement.groupElement("path_id"));

    // =========================================================================
    // 3. 16 Pure C99 ABI Downcall MethodHandles (16/16)
    // =========================================================================

    private static final FunctionDescriptor EXPORT_DESC = FunctionDescriptor.of(
            ValueLayout.JAVA_INT,
            ValueLayout.ADDRESS,
            ValueLayout.ADDRESS,
            ValueLayout.JAVA_LONG,
            ValueLayout.ADDRESS);

    /** 1. {@code synop_diag_jacobian_exact_matrix} */
    public static final MethodHandle SYNOP_DIAG_JACOBIAN_EXACT_MATRIX = SynopNativeLib.downcall(
            "synop_diag_jacobian_exact_matrix",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    /** 2. {@code synop_diag_jacobian_matrix_free} */
    public static final MethodHandle SYNOP_DIAG_JACOBIAN_MATRIX_FREE = SynopNativeLib.downcall(
            "synop_diag_jacobian_matrix_free",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    /** 3. {@code synop_diag_jacobian_sensitivity} */
    public static final MethodHandle SYNOP_DIAG_JACOBIAN_SENSITIVITY = SynopNativeLib.downcall(
            "synop_diag_jacobian_sensitivity",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    /** 4. {@code synop_diag_grad_check_scalar} */
    public static final MethodHandle SYNOP_DIAG_GRAD_CHECK_SCALAR = SynopNativeLib.downcall(
            "synop_diag_grad_check_scalar",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    /** 5. {@code synop_diag_grad_check_adjoint} */
    public static final MethodHandle SYNOP_DIAG_GRAD_CHECK_ADJOINT = SynopNativeLib.downcall(
            "synop_diag_grad_check_adjoint",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    /** 6. {@code synop_diag_grad_check_hessian_symmetry} */
    public static final MethodHandle SYNOP_DIAG_GRAD_CHECK_HESSIAN_SYMMETRY = SynopNativeLib.downcall(
            "synop_diag_grad_check_hessian_symmetry",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    /** 7. {@code synop_diag_tensor_norms} */
    public static final MethodHandle SYNOP_DIAG_TENSOR_NORMS = SynopNativeLib.downcall(
            "synop_diag_tensor_norms",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    /** 8. {@code synop_diag_suite_new} */
    public static final MethodHandle SYNOP_DIAG_SUITE_NEW = SynopNativeLib.downcall(
            "synop_diag_suite_new",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    /** 9. {@code synop_diag_suite_free} */
    public static final MethodHandle SYNOP_DIAG_SUITE_FREE = SynopNativeLib.downcall(
            "synop_diag_suite_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    /** 10. {@code synop_diag_suite_observe_layer} */
    public static final MethodHandle SYNOP_DIAG_SUITE_OBSERVE_LAYER = SynopNativeLib.downcall(
            "synop_diag_suite_observe_layer",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.ADDRESS));

    /** 11. {@code synop_diag_suite_record_jacobian} */
    public static final MethodHandle SYNOP_DIAG_SUITE_RECORD_JACOBIAN = SynopNativeLib.downcall(
            "synop_diag_suite_record_jacobian",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    /** 12. {@code synop_diag_suite_record_grad_check} */
    public static final MethodHandle SYNOP_DIAG_SUITE_RECORD_GRAD_CHECK = SynopNativeLib.downcall(
            "synop_diag_suite_record_grad_check",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.JAVA_DOUBLE));

    /** 13. {@code synop_diag_suite_export_json} */
    public static final MethodHandle SYNOP_DIAG_SUITE_EXPORT_JSON = SynopNativeLib.downcall(
            "synop_diag_suite_export_json", EXPORT_DESC);

    /** 14. {@code synop_diag_suite_export_markdown} */
    public static final MethodHandle SYNOP_DIAG_SUITE_EXPORT_MARKDOWN = SynopNativeLib.downcall(
            "synop_diag_suite_export_markdown", EXPORT_DESC);

    /** 15. {@code synop_diag_suite_export_html} */
    public static final MethodHandle SYNOP_DIAG_SUITE_EXPORT_HTML = SynopNativeLib.downcall(
            "synop_diag_suite_export_html", EXPORT_DESC);

    /** 16. {@code synop_diag_suite_has_critical} */
    public static final MethodHandle SYNOP_DIAG_SUITE_HAS_CRITICAL = SynopNativeLib.downcall(
            "synop_diag_suite_has_critical",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));
}
