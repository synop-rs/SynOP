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
 * Exact Panama FFM struct layouts and downcall {@link MethodHandle} bindings for
 * {@code cpp/include/synop/synop_c.h} (lines 1-235).
 */
public final class NativeCore {
    private NativeCore() {}

    // =========================================================================
    // C99 POD Struct Layouts (verified against SYNOP_STATIC_ASSERT in synop_c.h)
    // =========================================================================

    /** {@code SynopNumericStatusInfo}: 12 bytes, align 4. */
    public static final StructLayout NUMERIC_STATUS_INFO_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_INT.withName("raw_bits"),
            ValueLayout.JAVA_INT.withName("first_op_tag"),
            ValueLayout.JAVA_BYTE.withName("is_clean"),
            ValueLayout.JAVA_BYTE.withName("has_nan"),
            ValueLayout.JAVA_BYTE.withName("has_pos_inf"),
            ValueLayout.JAVA_BYTE.withName("has_neg_inf")
    );

    public static final VarHandle VH_NUMERIC_RAW_BITS =
            NUMERIC_STATUS_INFO_LAYOUT.varHandle(PathElement.groupElement("raw_bits"));
    public static final VarHandle VH_NUMERIC_FIRST_OP_TAG =
            NUMERIC_STATUS_INFO_LAYOUT.varHandle(PathElement.groupElement("first_op_tag"));
    public static final VarHandle VH_NUMERIC_IS_CLEAN =
            NUMERIC_STATUS_INFO_LAYOUT.varHandle(PathElement.groupElement("is_clean"));
    public static final VarHandle VH_NUMERIC_HAS_NAN =
            NUMERIC_STATUS_INFO_LAYOUT.varHandle(PathElement.groupElement("has_nan"));
    public static final VarHandle VH_NUMERIC_HAS_POS_INF =
            NUMERIC_STATUS_INFO_LAYOUT.varHandle(PathElement.groupElement("has_pos_inf"));
    public static final VarHandle VH_NUMERIC_HAS_NEG_INF =
            NUMERIC_STATUS_INFO_LAYOUT.varHandle(PathElement.groupElement("has_neg_inf"));

    /** {@code SynopGrpoLossResult}: 40 bytes, align 8. */
    public static final StructLayout GRPO_LOSS_RESULT_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_DOUBLE.withName("total_loss"),
            ValueLayout.JAVA_DOUBLE.withName("policy_loss"),
            ValueLayout.JAVA_DOUBLE.withName("kl_loss"),
            ValueLayout.JAVA_DOUBLE.withName("clip_fraction"),
            ValueLayout.JAVA_DOUBLE.withName("approx_kl")
    );

    public static final VarHandle VH_GRPO_TOTAL_LOSS =
            GRPO_LOSS_RESULT_LAYOUT.varHandle(PathElement.groupElement("total_loss"));
    public static final VarHandle VH_GRPO_POLICY_LOSS =
            GRPO_LOSS_RESULT_LAYOUT.varHandle(PathElement.groupElement("policy_loss"));
    public static final VarHandle VH_GRPO_KL_LOSS =
            GRPO_LOSS_RESULT_LAYOUT.varHandle(PathElement.groupElement("kl_loss"));
    public static final VarHandle VH_GRPO_CLIP_FRACTION =
            GRPO_LOSS_RESULT_LAYOUT.varHandle(PathElement.groupElement("clip_fraction"));
    public static final VarHandle VH_GRPO_APPROX_KL =
            GRPO_LOSS_RESULT_LAYOUT.varHandle(PathElement.groupElement("approx_kl"));

    // =========================================================================
    // PanicFirewall TLS Error Inspection
    // =========================================================================

    public static final MethodHandle SYNOP_LAST_ERROR_UTF8 = SynopNativeLib.downcall(
            "synop_last_error_utf8",
            FunctionDescriptor.of(ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_LAST_ERROR_CODE = SynopNativeLib.downcall(
            "synop_last_error_code",
            FunctionDescriptor.of(ValueLayout.JAVA_INT));

    public static final MethodHandle SYNOP_CLEAR_LAST_ERROR = SynopNativeLib.downcall(
            "synop_clear_last_error",
            FunctionDescriptor.ofVoid());

    // =========================================================================
    // Metadata & SSOT ABI Introspection
    // =========================================================================

    public static final MethodHandle SYNOP_VERSION_UTF8 = SynopNativeLib.downcall(
            "synop_version_utf8",
            FunctionDescriptor.of(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_ABI_VERSION = SynopNativeLib.downcall(
            "synop_abi_version",
            FunctionDescriptor.of(ValueLayout.JAVA_INT));

    public static final MethodHandle SYNOP_CORE_OP_COUNT = SynopNativeLib.downcall(
            "synop_core_op_count",
            FunctionDescriptor.of(ValueLayout.JAVA_INT));

    public static final MethodHandle SYNOP_TARGET_BACKENDS_COUNT = SynopNativeLib.downcall(
            "synop_target_backends_count",
            FunctionDescriptor.of(ValueLayout.JAVA_LONG));

    public static final MethodHandle SYNOP_TARGET_BACKEND_AT = SynopNativeLib.downcall(
            "synop_target_backend_at",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    // =========================================================================
    // Safety Primitives (Domain Scalars, DeviceAddr, NumericStatus)
    // =========================================================================

    public static final MethodHandle SYNOP_VALIDATE_F32_SLICE = SynopNativeLib.downcall(
            "synop_validate_f32_slice",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_VALIDATE_F64_SLICE = SynopNativeLib.downcall(
            "synop_validate_f64_slice",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_VALIDATE_FINITE_F32 = SynopNativeLib.downcall(
            "synop_validate_finite_f32",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.JAVA_FLOAT, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_VALIDATE_FINITE_F64 = SynopNativeLib.downcall(
            "synop_validate_finite_f64",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.JAVA_DOUBLE, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_VALIDATE_POSITIVE_F32 = SynopNativeLib.downcall(
            "synop_validate_positive_f32",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.JAVA_FLOAT, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_VALIDATE_NON_NEGATIVE_F32 = SynopNativeLib.downcall(
            "synop_validate_non_negative_f32",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.JAVA_FLOAT, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_VALIDATE_UNIT_INTERVAL_F32 = SynopNativeLib.downcall(
            "synop_validate_unit_interval_f32",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.JAVA_FLOAT, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_VALIDATE_LOG_PROB_F32 = SynopNativeLib.downcall(
            "synop_validate_log_prob_f32",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.JAVA_FLOAT, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_IS_VALID_DEVICE_ADDR = SynopNativeLib.downcall(
            "synop_is_valid_device_addr",
            FunctionDescriptor.of(ValueLayout.JAVA_BOOLEAN, ValueLayout.JAVA_LONG));

    public static final MethodHandle SYNOP_NUMERIC_STATUS_SNAPSHOT = SynopNativeLib.downcall(
            "synop_numeric_status_snapshot",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NUMERIC_STATUS_CLEAR = SynopNativeLib.downcall(
            "synop_numeric_status_clear",
            FunctionDescriptor.of(ValueLayout.JAVA_INT));

    // =========================================================================
    // Tensor Lifecycle & Core Ops
    // =========================================================================

    private static final FunctionDescriptor TENSOR_FROM_SLICE_DESC = FunctionDescriptor.of(
            ValueLayout.JAVA_INT,
            ValueLayout.ADDRESS,
            ValueLayout.JAVA_LONG,
            ValueLayout.ADDRESS,
            ValueLayout.JAVA_LONG,
            ValueLayout.ADDRESS);

    public static final MethodHandle SYNOP_TENSOR_FROM_F32 =
            SynopNativeLib.downcall("synop_tensor_from_f32", TENSOR_FROM_SLICE_DESC);

    public static final MethodHandle SYNOP_TENSOR_FROM_F32_FINITE =
            SynopNativeLib.downcall("synop_tensor_from_f32_finite", TENSOR_FROM_SLICE_DESC);

    public static final MethodHandle SYNOP_TENSOR_FROM_F32_MASK_SAFE =
            SynopNativeLib.downcall("synop_tensor_from_f32_mask_safe", TENSOR_FROM_SLICE_DESC);

    public static final MethodHandle SYNOP_TENSOR_CAUSAL_MASK_F32 = SynopNativeLib.downcall(
            "synop_tensor_causal_mask_f32",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_TENSOR_ZEROS_F32 = SynopNativeLib.downcall(
            "synop_tensor_zeros_f32",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_TENSOR_ONES_F32 = SynopNativeLib.downcall(
            "synop_tensor_ones_f32",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_TENSOR_CLONE = SynopNativeLib.downcall(
            "synop_tensor_clone",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_TENSOR_FREE = SynopNativeLib.downcall(
            "synop_tensor_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_TENSOR_RANK = SynopNativeLib.downcall(
            "synop_tensor_rank",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_TENSOR_NUMEL = SynopNativeLib.downcall(
            "synop_tensor_numel",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_TENSOR_SHAPE = SynopNativeLib.downcall(
            "synop_tensor_shape",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_TENSOR_FROM_F64 =
            SynopNativeLib.downcall("synop_tensor_from_f64", TENSOR_FROM_SLICE_DESC);

    public static final MethodHandle SYNOP_TENSOR_FROM_I64 =
            SynopNativeLib.downcall("synop_tensor_from_i64", TENSOR_FROM_SLICE_DESC);

    private static final FunctionDescriptor TENSOR_COPY_DESC = FunctionDescriptor.of(
            ValueLayout.JAVA_INT,
            ValueLayout.ADDRESS,
            ValueLayout.ADDRESS,
            ValueLayout.JAVA_LONG);

    public static final MethodHandle SYNOP_TENSOR_COPY_F64 =
            SynopNativeLib.downcall("synop_tensor_copy_f64", TENSOR_COPY_DESC);

    public static final MethodHandle SYNOP_TENSOR_COPY_I64 =
            SynopNativeLib.downcall("synop_tensor_copy_i64", TENSOR_COPY_DESC);

    public static final MethodHandle SYNOP_TENSOR_DTYPE_TAG = SynopNativeLib.downcall(
            "synop_tensor_dtype_tag",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_TENSOR_COPY_F32 =
            SynopNativeLib.downcall("synop_tensor_copy_f32", TENSOR_COPY_DESC);

    public static final MethodHandle SYNOP_TENSOR_ASSERT_FINITE = SynopNativeLib.downcall(
            "synop_tensor_assert_finite",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_TENSOR_ASSERT_MASK_SAFE = SynopNativeLib.downcall(
            "synop_tensor_assert_mask_safe",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS));

    private static final FunctionDescriptor TENSOR_BINARY_DESC = FunctionDescriptor.of(
            ValueLayout.JAVA_INT,
            ValueLayout.ADDRESS,
            ValueLayout.ADDRESS,
            ValueLayout.ADDRESS);

    public static final MethodHandle SYNOP_TENSOR_ADD =
            SynopNativeLib.downcall("synop_tensor_add", TENSOR_BINARY_DESC);

    public static final MethodHandle SYNOP_TENSOR_ADD_FINITE =
            SynopNativeLib.downcall("synop_tensor_add_finite", TENSOR_BINARY_DESC);

    public static final MethodHandle SYNOP_TENSOR_SUB =
            SynopNativeLib.downcall("synop_tensor_sub", TENSOR_BINARY_DESC);

    public static final MethodHandle SYNOP_TENSOR_MUL =
            SynopNativeLib.downcall("synop_tensor_mul", TENSOR_BINARY_DESC);

    public static final MethodHandle SYNOP_TENSOR_MATMUL = SynopNativeLib.downcall(
            "synop_tensor_matmul",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.ADDRESS));

    private static final FunctionDescriptor TENSOR_UNARY_DESC = FunctionDescriptor.of(
            ValueLayout.JAVA_INT,
            ValueLayout.ADDRESS,
            ValueLayout.ADDRESS);

    public static final MethodHandle SYNOP_TENSOR_SOFTMAX =
            SynopNativeLib.downcall("synop_tensor_softmax", TENSOR_UNARY_DESC);

    public static final MethodHandle SYNOP_TENSOR_SOFTMAX_MASK_SAFE =
            SynopNativeLib.downcall("synop_tensor_softmax_mask_safe", TENSOR_UNARY_DESC);

    public static final MethodHandle SYNOP_TENSOR_APPLY_ADDITIVE_MASK =
            SynopNativeLib.downcall("synop_tensor_apply_additive_mask", TENSOR_BINARY_DESC);

    public static final MethodHandle SYNOP_TENSOR_LOG_SOFTMAX_MASK_SAFE =
            SynopNativeLib.downcall("synop_tensor_log_softmax_mask_safe", TENSOR_UNARY_DESC);

    // =========================================================================
    // VerifiedGrads & Layer 6 RL
    // =========================================================================

    public static final MethodHandle SYNOP_CLIP_AND_VERIFY_GRADS = SynopNativeLib.downcall(
            "synop_clip_and_verify_grads",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_RL_GRPO_LOSS = SynopNativeLib.downcall(
            "synop_rl_grpo_loss",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_RL_OPD_DIVERGENCE_LOSS = SynopNativeLib.downcall(
            "synop_rl_opd_divergence_loss",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS));

    // =========================================================================
    // Low-level UTF-8 C String Helpers
    // =========================================================================

    @SuppressWarnings("restricted")
    public static String readCString(MemorySegment ptr) {
        if (ptr == null || ptr.equals(MemorySegment.NULL)) {
            return "";
        }
        return ptr.reinterpret(Long.MAX_VALUE).getString(0, StandardCharsets.UTF_8);
    }

    @SuppressWarnings("restricted")
    public static String readUtf8Bytes(MemorySegment ptr, long byteLength) {
        if (ptr == null || ptr.equals(MemorySegment.NULL) || byteLength <= 0L) {
            return "";
        }
        byte[] bytes = ptr.reinterpret(byteLength).toArray(ValueLayout.JAVA_BYTE);
        return new String(bytes, StandardCharsets.UTF_8);
    }

    public static RuntimeException wrapThrowable(Throwable t) {
        if (t instanceof RuntimeException re) {
            return re;
        }
        if (t instanceof Error err) {
            throw err;
        }
        return new RuntimeException("Native FFM invocation failed", t);
    }
}
