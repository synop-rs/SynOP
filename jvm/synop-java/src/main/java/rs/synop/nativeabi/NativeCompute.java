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
 * {@code cpp/include/synop/synop_c_compute.h} (4 C99 POD structs, 138 functions).
 */
public final class NativeCompute {
    private NativeCompute() {}

    // =========================================================================
    // C99 Tag Constants (matching synop_c_compute.h)
    // =========================================================================

    public static final int SYNOP_BINARY_ADD = 0;
    public static final int SYNOP_BINARY_SUB = 1;
    public static final int SYNOP_BINARY_MUL = 2;
    public static final int SYNOP_BINARY_DIV = 3;
    public static final int SYNOP_BINARY_MAX = 4;
    public static final int SYNOP_BINARY_MIN = 5;

    public static final int SYNOP_CMP_EQ = 0;
    public static final int SYNOP_CMP_NE = 1;
    public static final int SYNOP_CMP_LT = 2;
    public static final int SYNOP_CMP_LE = 3;
    public static final int SYNOP_CMP_GT = 4;
    public static final int SYNOP_CMP_GE = 5;

    public static final int SYNOP_UNARY_EXP = 0;
    public static final int SYNOP_UNARY_LOG = 1;
    public static final int SYNOP_UNARY_SQRT = 2;
    public static final int SYNOP_UNARY_RSQRT = 3;
    public static final int SYNOP_UNARY_ABS = 4;
    public static final int SYNOP_UNARY_NEG = 5;
    public static final int SYNOP_UNARY_SIN = 6;
    public static final int SYNOP_UNARY_COS = 7;
    public static final int SYNOP_UNARY_POW_SCALAR = 8;
    public static final int SYNOP_UNARY_CLAMP = 9;

    public static final int SYNOP_ACT_RELU = 0;
    public static final int SYNOP_ACT_GELU = 1;
    public static final int SYNOP_ACT_SILU = 2;
    public static final int SYNOP_ACT_SIGMOID = 3;
    public static final int SYNOP_ACT_TANH = 4;
    public static final int SYNOP_ACT_GELU_EXACT = 5;
    public static final int SYNOP_ACT_LEAKY_RELU = 6;
    public static final int SYNOP_ACT_ELU = 7;
    public static final int SYNOP_ACT_SELU = 8;
    public static final int SYNOP_ACT_CELU = 9;
    public static final int SYNOP_ACT_RELU6 = 10;
    public static final int SYNOP_ACT_HARDSWISH = 11;
    public static final int SYNOP_ACT_HARDSIGMOID = 12;
    public static final int SYNOP_ACT_HARDTANH = 13;
    public static final int SYNOP_ACT_MISH = 14;
    public static final int SYNOP_ACT_SOFTPLUS = 15;
    public static final int SYNOP_ACT_SOFTSIGN = 16;
    public static final int SYNOP_ACT_LOG_SIGMOID = 17;

    public static final int SYNOP_INTERP_NEAREST = 0;
    public static final int SYNOP_INTERP_BILINEAR = 1;

    public static final int SYNOP_PAD_ZERO = 0;
    public static final int SYNOP_PAD_REFLECTION = 1;
    public static final int SYNOP_PAD_REPLICATION = 2;

    public static final int SYNOP_LOSS_REDUCTION_MEAN = 0;
    public static final int SYNOP_LOSS_REDUCTION_SUM = 1;
    public static final int SYNOP_LOSS_REDUCTION_NONE = 2;

    public static final int SYNOP_LINEAR_ATTN_ADDITIVE = 0;
    public static final int SYNOP_LINEAR_ATTN_GATED_DELTA = 1;

    public static final int SYNOP_KV_CACHE_F32 = 0;
    public static final int SYNOP_KV_CACHE_INT8_PER_TOKEN = 1;
    public static final int SYNOP_KV_CACHE_FP8_E4M3_PER_TOKEN = 2;

    public static final int SYNOP_GGUF_SCHEME_Q4_0 = 0;
    public static final int SYNOP_GGUF_SCHEME_Q8_0 = 1;
    public static final int SYNOP_GGUF_SCHEME_Q4_K = 2;
    public static final int SYNOP_GGUF_SCHEME_Q6_K = 3;

    public static final int SYNOP_EVT_ACT_NONE = 0;
    public static final int SYNOP_EVT_ACT_RELU = 1;
    public static final int SYNOP_EVT_ACT_GELU = 2;
    public static final int SYNOP_EVT_ACT_SILU = 3;
    public static final int SYNOP_EVT_ACT_SWIGLU_INTERLEAVED = 4;

    public static final int SYNOP_SUBCUBIC_RECURSION_AUTO = -1;
    public static final int SYNOP_SUBCUBIC_RECURSION_CUBIC = 0;
    public static final int SYNOP_SUBCUBIC_RECURSION_SW1 = 1;
    public static final int SYNOP_SUBCUBIC_RECURSION_SW2 = 2;

    public static final int SYNOP_SUBCUBIC_PRECISION_FP32 = 0;
    public static final int SYNOP_SUBCUBIC_PRECISION_BF16 = 1;
    public static final int SYNOP_SUBCUBIC_PRECISION_FP8_E4M3_BF16_OUT = 2;
    public static final int SYNOP_SUBCUBIC_PRECISION_FP4_E2M1_BF16_OUT = 3;

    // =========================================================================
    // C99 POD Struct Layouts (4/4 verified against SYNOP_STATIC_ASSERT)
    // =========================================================================

    /** {@code SynopFlashAttnReceipt}: 136 bytes, align 4. */
    public static final StructLayout FLASH_ATTN_RECEIPT_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_INT.withName("sm_arch"),
            ValueLayout.JAVA_BYTE.withName("used_external_port"),
            MemoryLayout.paddingLayout(3),
            MemoryLayout.sequenceLayout(48, ValueLayout.JAVA_BYTE).withName("backend_name"),
            MemoryLayout.sequenceLayout(48, ValueLayout.JAVA_BYTE).withName("version"),
            MemoryLayout.sequenceLayout(32, ValueLayout.JAVA_BYTE).withName("arch_family")
    );

    public static final VarHandle VH_FA_SM_ARCH =
            FLASH_ATTN_RECEIPT_LAYOUT.varHandle(PathElement.groupElement("sm_arch"));
    public static final VarHandle VH_FA_USED_EXTERNAL_PORT =
            FLASH_ATTN_RECEIPT_LAYOUT.varHandle(PathElement.groupElement("used_external_port"));
    public static final long OFF_FA_BACKEND_NAME =
            FLASH_ATTN_RECEIPT_LAYOUT.byteOffset(PathElement.groupElement("backend_name"));
    public static final long OFF_FA_VERSION =
            FLASH_ATTN_RECEIPT_LAYOUT.byteOffset(PathElement.groupElement("version"));
    public static final long OFF_FA_ARCH_FAMILY =
            FLASH_ATTN_RECEIPT_LAYOUT.byteOffset(PathElement.groupElement("arch_family"));

    /** {@code SynopAelifParams}: 48 bytes, align 4. */
    public static final StructLayout AELIF_PARAMS_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_FLOAT.withName("c_mem"),
            ValueLayout.JAVA_FLOAT.withName("g_leak"),
            ValueLayout.JAVA_FLOAT.withName("e_leak"),
            ValueLayout.JAVA_FLOAT.withName("v_thresh"),
            ValueLayout.JAVA_FLOAT.withName("delta_t"),
            ValueLayout.JAVA_FLOAT.withName("v_peak"),
            ValueLayout.JAVA_FLOAT.withName("v_reset"),
            ValueLayout.JAVA_FLOAT.withName("tau_w"),
            ValueLayout.JAVA_FLOAT.withName("a_subthresh"),
            ValueLayout.JAVA_FLOAT.withName("b_spike_adapt"),
            ValueLayout.JAVA_FLOAT.withName("dt"),
            ValueLayout.JAVA_FLOAT.withName("exp_clamp")
    );

    public static final VarHandle VH_AELIF_C_MEM =
            AELIF_PARAMS_LAYOUT.varHandle(PathElement.groupElement("c_mem"));
    public static final VarHandle VH_AELIF_G_LEAK =
            AELIF_PARAMS_LAYOUT.varHandle(PathElement.groupElement("g_leak"));
    public static final VarHandle VH_AELIF_E_LEAK =
            AELIF_PARAMS_LAYOUT.varHandle(PathElement.groupElement("e_leak"));
    public static final VarHandle VH_AELIF_V_THRESH =
            AELIF_PARAMS_LAYOUT.varHandle(PathElement.groupElement("v_thresh"));
    public static final VarHandle VH_AELIF_DELTA_T =
            AELIF_PARAMS_LAYOUT.varHandle(PathElement.groupElement("delta_t"));
    public static final VarHandle VH_AELIF_V_PEAK =
            AELIF_PARAMS_LAYOUT.varHandle(PathElement.groupElement("v_peak"));
    public static final VarHandle VH_AELIF_V_RESET =
            AELIF_PARAMS_LAYOUT.varHandle(PathElement.groupElement("v_reset"));
    public static final VarHandle VH_AELIF_TAU_W =
            AELIF_PARAMS_LAYOUT.varHandle(PathElement.groupElement("tau_w"));
    public static final VarHandle VH_AELIF_A_SUBTHRESH =
            AELIF_PARAMS_LAYOUT.varHandle(PathElement.groupElement("a_subthresh"));
    public static final VarHandle VH_AELIF_B_SPIKE_ADAPT =
            AELIF_PARAMS_LAYOUT.varHandle(PathElement.groupElement("b_spike_adapt"));
    public static final VarHandle VH_AELIF_DT =
            AELIF_PARAMS_LAYOUT.varHandle(PathElement.groupElement("dt"));
    public static final VarHandle VH_AELIF_EXP_CLAMP =
            AELIF_PARAMS_LAYOUT.varHandle(PathElement.groupElement("exp_clamp"));

    /** {@code SynopComplex64}: 16 bytes, align 8. */
    public static final StructLayout COMPLEX64_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_DOUBLE.withName("re"),
            ValueLayout.JAVA_DOUBLE.withName("im")
    );

    public static final VarHandle VH_COMPLEX64_RE =
            COMPLEX64_LAYOUT.varHandle(PathElement.groupElement("re"));
    public static final VarHandle VH_COMPLEX64_IM =
            COMPLEX64_LAYOUT.varHandle(PathElement.groupElement("im"));

    /** {@code SynopComputeKernelCatalog}: 48 bytes, align 4. */
    public static final StructLayout COMPUTE_KERNEL_CATALOG_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_INT.withName("pub_use_symbol_count"),
            ValueLayout.JAVA_INT.withName("flash_attn_cuda_src_bytes"),
            ValueLayout.JAVA_INT.withName("audio_vision_3d_cuda_src_bytes"),
            ValueLayout.JAVA_INT.withName("dense_tensor_bytes"),
            ValueLayout.JAVA_INT.withName("quantized_q4_0_bytes"),
            ValueLayout.JAVA_INT.withName("generator_bytes"),
            ValueLayout.JAVA_INT.withName("generator_state_bytes"),
            ValueLayout.JAVA_INT.withName("broadcast_plan_bytes"),
            ValueLayout.JAVA_INT.withName("numeric_status_bytes"),
            ValueLayout.JAVA_INT.withName("typed_tensor_finite_bytes"),
            ValueLayout.JAVA_INT.withName("typed_tensor_mask_safe_bytes"),
            ValueLayout.JAVA_INT.withName("caching_allocator_bytes")
    );

    public static final VarHandle VH_CAT_PUB_USE_SYMBOL_COUNT =
            COMPUTE_KERNEL_CATALOG_LAYOUT.varHandle(PathElement.groupElement("pub_use_symbol_count"));
    public static final VarHandle VH_CAT_FLASH_ATTN_CUDA_SRC_BYTES =
            COMPUTE_KERNEL_CATALOG_LAYOUT.varHandle(PathElement.groupElement("flash_attn_cuda_src_bytes"));
    public static final VarHandle VH_CAT_AUDIO_VISION_3D_CUDA_SRC_BYTES =
            COMPUTE_KERNEL_CATALOG_LAYOUT.varHandle(PathElement.groupElement("audio_vision_3d_cuda_src_bytes"));
    public static final VarHandle VH_CAT_DENSE_TENSOR_BYTES =
            COMPUTE_KERNEL_CATALOG_LAYOUT.varHandle(PathElement.groupElement("dense_tensor_bytes"));
    public static final VarHandle VH_CAT_QUANTIZED_Q4_0_BYTES =
            COMPUTE_KERNEL_CATALOG_LAYOUT.varHandle(PathElement.groupElement("quantized_q4_0_bytes"));
    public static final VarHandle VH_CAT_GENERATOR_BYTES =
            COMPUTE_KERNEL_CATALOG_LAYOUT.varHandle(PathElement.groupElement("generator_bytes"));
    public static final VarHandle VH_CAT_GENERATOR_STATE_BYTES =
            COMPUTE_KERNEL_CATALOG_LAYOUT.varHandle(PathElement.groupElement("generator_state_bytes"));
    public static final VarHandle VH_CAT_BROADCAST_PLAN_BYTES =
            COMPUTE_KERNEL_CATALOG_LAYOUT.varHandle(PathElement.groupElement("broadcast_plan_bytes"));
    public static final VarHandle VH_CAT_NUMERIC_STATUS_BYTES =
            COMPUTE_KERNEL_CATALOG_LAYOUT.varHandle(PathElement.groupElement("numeric_status_bytes"));
    public static final VarHandle VH_CAT_TYPED_TENSOR_FINITE_BYTES =
            COMPUTE_KERNEL_CATALOG_LAYOUT.varHandle(PathElement.groupElement("typed_tensor_finite_bytes"));
    public static final VarHandle VH_CAT_TYPED_TENSOR_MASK_SAFE_BYTES =
            COMPUTE_KERNEL_CATALOG_LAYOUT.varHandle(PathElement.groupElement("typed_tensor_mask_safe_bytes"));
    public static final VarHandle VH_CAT_CACHING_ALLOCATOR_BYTES =
            COMPUTE_KERNEL_CATALOG_LAYOUT.varHandle(PathElement.groupElement("caching_allocator_bytes"));

    /** {@code SynopSubCubicConfig}: 40 bytes, align 8. */
    public static final StructLayout SUBCUBIC_CONFIG_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_INT.withName("recursion_mode"),
            ValueLayout.JAVA_INT.withName("precision_mode"),
            ValueLayout.JAVA_LONG.withName("cubic_cutoff_min_dim"),
            ValueLayout.JAVA_LONG.withName("sw2_min_dim"),
            ValueLayout.JAVA_LONG.withName("seed"),
            ValueLayout.JAVA_BYTE.withName("enable_permutation"),
            MemoryLayout.paddingLayout(7)
    );

    public static final VarHandle VH_SC_CFG_RECURSION_MODE =
            SUBCUBIC_CONFIG_LAYOUT.varHandle(PathElement.groupElement("recursion_mode"));
    public static final VarHandle VH_SC_CFG_PRECISION_MODE =
            SUBCUBIC_CONFIG_LAYOUT.varHandle(PathElement.groupElement("precision_mode"));
    public static final VarHandle VH_SC_CFG_CUBIC_CUTOFF_MIN_DIM =
            SUBCUBIC_CONFIG_LAYOUT.varHandle(PathElement.groupElement("cubic_cutoff_min_dim"));
    public static final VarHandle VH_SC_CFG_SW2_MIN_DIM =
            SUBCUBIC_CONFIG_LAYOUT.varHandle(PathElement.groupElement("sw2_min_dim"));
    public static final VarHandle VH_SC_CFG_SEED =
            SUBCUBIC_CONFIG_LAYOUT.varHandle(PathElement.groupElement("seed"));
    public static final VarHandle VH_SC_CFG_ENABLE_PERMUTATION =
            SUBCUBIC_CONFIG_LAYOUT.varHandle(PathElement.groupElement("enable_permutation"));

    /** {@code SynopSubCubicPlanResult}: 32 bytes, align 8. */
    public static final StructLayout SUBCUBIC_PLAN_RESULT_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_DOUBLE.withName("theoretical_flop_ratio"),
            ValueLayout.JAVA_INT.withName("recursion_mode"),
            ValueLayout.JAVA_INT.withName("sub_gemm_count"),
            ValueLayout.JAVA_INT.withName("k1_kernel_count"),
            ValueLayout.JAVA_INT.withName("k4_kernel_count"),
            ValueLayout.JAVA_INT.withName("precision_mode"),
            ValueLayout.JAVA_BYTE.withName("preserves_bf16_output"),
            MemoryLayout.paddingLayout(3)
    );

    public static final VarHandle VH_SC_PLAN_THEORETICAL_FLOP_RATIO =
            SUBCUBIC_PLAN_RESULT_LAYOUT.varHandle(PathElement.groupElement("theoretical_flop_ratio"));
    public static final VarHandle VH_SC_PLAN_RECURSION_MODE =
            SUBCUBIC_PLAN_RESULT_LAYOUT.varHandle(PathElement.groupElement("recursion_mode"));
    public static final VarHandle VH_SC_PLAN_SUB_GEMM_COUNT =
            SUBCUBIC_PLAN_RESULT_LAYOUT.varHandle(PathElement.groupElement("sub_gemm_count"));
    public static final VarHandle VH_SC_PLAN_K1_KERNEL_COUNT =
            SUBCUBIC_PLAN_RESULT_LAYOUT.varHandle(PathElement.groupElement("k1_kernel_count"));
    public static final VarHandle VH_SC_PLAN_K4_KERNEL_COUNT =
            SUBCUBIC_PLAN_RESULT_LAYOUT.varHandle(PathElement.groupElement("k4_kernel_count"));
    public static final VarHandle VH_SC_PLAN_PRECISION_MODE =
            SUBCUBIC_PLAN_RESULT_LAYOUT.varHandle(PathElement.groupElement("precision_mode"));
    public static final VarHandle VH_SC_PLAN_PRESERVES_BF16_OUTPUT =
            SUBCUBIC_PLAN_RESULT_LAYOUT.varHandle(PathElement.groupElement("preserves_bf16_output"));

    // =========================================================================
    // Reusable FunctionDescriptor Templates
    // =========================================================================

    private static final FunctionDescriptor DESC_TENSOR_FROM_SLICE = FunctionDescriptor.of(
            ValueLayout.JAVA_INT,
            ValueLayout.ADDRESS,
            ValueLayout.JAVA_LONG,
            ValueLayout.ADDRESS,
            ValueLayout.JAVA_LONG,
            ValueLayout.ADDRESS);

    private static final FunctionDescriptor DESC_TENSOR_COPY = FunctionDescriptor.of(
            ValueLayout.JAVA_INT,
            ValueLayout.ADDRESS,
            ValueLayout.ADDRESS,
            ValueLayout.JAVA_LONG);

    private static final FunctionDescriptor DESC_UNARY_TENSOR = FunctionDescriptor.of(
            ValueLayout.JAVA_INT,
            ValueLayout.ADDRESS,
            ValueLayout.ADDRESS);

    private static final FunctionDescriptor DESC_BINARY_TENSOR = FunctionDescriptor.of(
            ValueLayout.JAVA_INT,
            ValueLayout.ADDRESS,
            ValueLayout.ADDRESS,
            ValueLayout.ADDRESS);

    private static final FunctionDescriptor DESC_DIM_KEEPDIM = FunctionDescriptor.of(
            ValueLayout.JAVA_INT,
            ValueLayout.ADDRESS,
            ValueLayout.JAVA_LONG,
            ValueLayout.JAVA_BOOLEAN,
            ValueLayout.ADDRESS);

    private static final FunctionDescriptor DESC_LOSS_2_IN = FunctionDescriptor.of(
            ValueLayout.JAVA_INT,
            ValueLayout.ADDRESS,
            ValueLayout.ADDRESS,
            ValueLayout.ADDRESS,
            ValueLayout.ADDRESS);

    // =========================================================================
    // 1. Integer Tensor Ingress / Readback Helpers (4 functions: 1-4)
    // =========================================================================

    public static final MethodHandle SYNOP_COMPUTE_TENSOR_FROM_U32 =
            SynopNativeLib.downcall("synop_compute_tensor_from_u32", DESC_TENSOR_FROM_SLICE);

    public static final MethodHandle SYNOP_COMPUTE_TENSOR_FROM_I32 =
            SynopNativeLib.downcall("synop_compute_tensor_from_i32", DESC_TENSOR_FROM_SLICE);

    public static final MethodHandle SYNOP_COMPUTE_TENSOR_COPY_U32 =
            SynopNativeLib.downcall("synop_compute_tensor_copy_u32", DESC_TENSOR_COPY);

    public static final MethodHandle SYNOP_COMPUTE_TENSOR_COPY_I32 =
            SynopNativeLib.downcall("synop_compute_tensor_copy_i32", DESC_TENSOR_COPY);

    // =========================================================================
    // 2. Philox SynopGeneratorHandle (9 functions: 5-13)
    // =========================================================================

    public static final MethodHandle SYNOP_GENERATOR_NEW = SynopNativeLib.downcall(
            "synop_generator_new",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_GENERATOR_FREE = SynopNativeLib.downcall(
            "synop_generator_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_GENERATOR_SEED = SynopNativeLib.downcall(
            "synop_generator_seed",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_GENERATOR_RESEED = SynopNativeLib.downcall(
            "synop_generator_reseed",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG));

    public static final MethodHandle SYNOP_GENERATOR_FORK = SynopNativeLib.downcall(
            "synop_generator_fork",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_GENERATOR_UNIFORM_F32 = SynopNativeLib.downcall(
            "synop_generator_uniform_f32",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_GENERATOR_RANDN_F32 = SynopNativeLib.downcall(
            "synop_generator_randn_f32",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_GENERATOR_BERNOULLI_F32 = SynopNativeLib.downcall(
            "synop_generator_bernoulli_f32",
            DESC_BINARY_TENSOR);

    public static final MethodHandle SYNOP_GENERATOR_MULTINOMIAL_ROWS = SynopNativeLib.downcall(
            "synop_generator_multinomial_rows",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG));

    // =========================================================================
    // 3. Dtype Promotion & FlashAttention Dispatch (3 functions: 14-16)
    // =========================================================================

    public static final MethodHandle SYNOP_COMPUTE_PROMOTE_DTYPES = SynopNativeLib.downcall(
            "synop_compute_promote_dtypes",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_COMPUTE_RESOLVE_FLASH_ATTN_VERSION = SynopNativeLib.downcall(
            "synop_compute_resolve_flash_attn_version",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_COMPUTE_DISPATCH_FLASH_ATTN = SynopNativeLib.downcall(
            "synop_compute_dispatch_flash_attn",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    // =========================================================================
    // 4. Core Tensor Ops, Broadcast, Cmp, Activations, Unary Math & MaskSafe (13 functions: 17-29)
    // =========================================================================

    public static final MethodHandle SYNOP_COMPUTE_BINARY_BROADCAST = SynopNativeLib.downcall(
            "synop_compute_binary_broadcast",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_COMPUTE_CMP_BROADCAST = SynopNativeLib.downcall(
            "synop_compute_cmp_broadcast",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_COMPUTE_MASKED_FILL = SynopNativeLib.downcall(
            "synop_compute_masked_fill",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_COMPUTE_ACTIVATION = SynopNativeLib.downcall(
            "synop_compute_activation",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_COMPUTE_UNARY_MATH = SynopNativeLib.downcall(
            "synop_compute_unary_math",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_COMPUTE_SWIGLU =
            SynopNativeLib.downcall("synop_compute_swiglu", DESC_BINARY_TENSOR);

    public static final MethodHandle SYNOP_COMPUTE_GEGLU =
            SynopNativeLib.downcall("synop_compute_geglu", DESC_BINARY_TENSOR);

    public static final MethodHandle SYNOP_COMPUTE_PRELU =
            SynopNativeLib.downcall("synop_compute_prelu", DESC_BINARY_TENSOR);

    public static final MethodHandle SYNOP_COMPUTE_EMBEDDING =
            SynopNativeLib.downcall("synop_compute_embedding", DESC_BINARY_TENSOR);

    public static final MethodHandle SYNOP_COMPUTE_ADD_BIAS = SynopNativeLib.downcall(
            "synop_compute_add_bias",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_COMPUTE_DROPOUT = SynopNativeLib.downcall(
            "synop_compute_dropout",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_COMPUTE_APPLY_ADDITIVE_MASK =
            SynopNativeLib.downcall("synop_compute_apply_additive_mask", DESC_BINARY_TENSOR);

    public static final MethodHandle SYNOP_COMPUTE_LOG_SOFTMAX_MASK_SAFE =
            SynopNativeLib.downcall("synop_compute_log_softmax_mask_safe", DESC_UNARY_TENSOR);

    // =========================================================================
    // 5. Normalization Ops (4 functions: 30-33)
    // =========================================================================

    public static final MethodHandle SYNOP_COMPUTE_RMSNORM = SynopNativeLib.downcall(
            "synop_compute_rmsnorm",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_COMPUTE_LAYERNORM = SynopNativeLib.downcall(
            "synop_compute_layernorm",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_COMPUTE_GROUPNORM = SynopNativeLib.downcall(
            "synop_compute_groupnorm",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_COMPUTE_BATCHNORM2D = SynopNativeLib.downcall(
            "synop_compute_batchnorm2d",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    // =========================================================================
    // 6. Reductions & Shape / Index Ops (14 functions: 34-47)
    // =========================================================================

    public static final MethodHandle SYNOP_COMPUTE_SUM_DIM =
            SynopNativeLib.downcall("synop_compute_sum_dim", DESC_DIM_KEEPDIM);

    public static final MethodHandle SYNOP_COMPUTE_MEAN_DIM =
            SynopNativeLib.downcall("synop_compute_mean_dim", DESC_DIM_KEEPDIM);

    public static final MethodHandle SYNOP_COMPUTE_VAR_DIM = SynopNativeLib.downcall(
            "synop_compute_var_dim",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_COMPUTE_LOGSUMEXP_DIM =
            SynopNativeLib.downcall("synop_compute_logsumexp_dim", DESC_DIM_KEEPDIM);

    public static final MethodHandle SYNOP_COMPUTE_ARGMAX_DIM = SynopNativeLib.downcall(
            "synop_compute_argmax_dim",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_COMPUTE_CUMSUM_DIM =
            SynopNativeLib.downcall("synop_compute_cumsum_dim", DESC_DIM_KEEPDIM);

    public static final MethodHandle SYNOP_COMPUTE_TOPK_DIM = SynopNativeLib.downcall(
            "synop_compute_topk_dim",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_COMPUTE_CAT_DIM = SynopNativeLib.downcall(
            "synop_compute_cat_dim",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_COMPUTE_STACK_DIM = SynopNativeLib.downcall(
            "synop_compute_stack_dim",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_COMPUTE_SLICE_DIM = SynopNativeLib.downcall(
            "synop_compute_slice_dim",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_COMPUTE_PERMUTE_ND = SynopNativeLib.downcall(
            "synop_compute_permute_nd",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_COMPUTE_INDEX_SELECT = SynopNativeLib.downcall(
            "synop_compute_index_select",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_COMPUTE_WHERE_SELECT = SynopNativeLib.downcall(
            "synop_compute_where_select",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_COMPUTE_TRIL_TRIU = SynopNativeLib.downcall(
            "synop_compute_tril_triu",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.ADDRESS));

    // =========================================================================
    // 7. Conv / Pool / Vision Ops (7 functions: 48-54)
    // =========================================================================

    public static final MethodHandle SYNOP_COMPUTE_CONV1D = SynopNativeLib.downcall(
            "synop_compute_conv1d",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_COMPUTE_CONV2D = SynopNativeLib.downcall(
            "synop_compute_conv2d",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_COMPUTE_MAX_POOL2D = SynopNativeLib.downcall(
            "synop_compute_max_pool2d",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_COMPUTE_AVG_POOL2D = SynopNativeLib.downcall(
            "synop_compute_avg_pool2d",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_COMPUTE_ADAPTIVE_AVG_POOL2D = SynopNativeLib.downcall(
            "synop_compute_adaptive_avg_pool2d",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_COMPUTE_INTERPOLATE_2D = SynopNativeLib.downcall(
            "synop_compute_interpolate_2d",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_COMPUTE_PAD_2D = SynopNativeLib.downcall(
            "synop_compute_pad_2d",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS));

    // =========================================================================
    // 8. Attention / RoPE / SSM / Quant / MoE / SNN / Spectral (11 functions: 55-65)
    // =========================================================================

    public static final MethodHandle SYNOP_COMPUTE_SDPA = SynopNativeLib.downcall(
            "synop_compute_sdpa",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_COMPUTE_ROPE = SynopNativeLib.downcall(
            "synop_compute_rope",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_COMPUTE_SSM_SCAN = SynopNativeLib.downcall(
            "synop_compute_ssm_scan",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_COMPUTE_QUANTIZED_LINEAR_Q4_0 = SynopNativeLib.downcall(
            "synop_compute_quantized_linear_q4_0",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_COMPUTE_LIF_STEP = SynopNativeLib.downcall(
            "synop_compute_lif_step",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_COMPUTE_AELIF_PARAMS_DEFAULT = SynopNativeLib.downcall(
            "synop_compute_aelif_params_default",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_COMPUTE_AELIF_STEP = SynopNativeLib.downcall(
            "synop_compute_aelif_step",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_COMPUTE_MOE_TOPK_PERMUTE =
            SynopNativeLib.downcall("synop_compute_moe_topk_permute", DESC_BINARY_TENSOR);

    public static final MethodHandle SYNOP_COMPUTE_MOE_UNPERMUTE_COMBINE = SynopNativeLib.downcall(
            "synop_compute_moe_unpermute_combine",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_COMPUTE_FFT_1D = SynopNativeLib.downcall(
            "synop_compute_fft_1d",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG));

    public static final MethodHandle SYNOP_COMPUTE_TTT_LINEAR_INNER_STEP = SynopNativeLib.downcall(
            "synop_compute_ttt_linear_inner_step",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    // =========================================================================
    // 9. Loss Forward + Backward (8 functions: 66-73)
    // =========================================================================

    public static final MethodHandle SYNOP_COMPUTE_CROSS_ENTROPY_FWD_BWD =
            SynopNativeLib.downcall("synop_compute_cross_entropy_fwd_bwd", DESC_LOSS_2_IN);

    public static final MethodHandle SYNOP_COMPUTE_MSE_LOSS_FWD_BWD =
            SynopNativeLib.downcall("synop_compute_mse_loss_fwd_bwd", DESC_LOSS_2_IN);

    public static final MethodHandle SYNOP_COMPUTE_L1_LOSS_FWD_BWD =
            SynopNativeLib.downcall("synop_compute_l1_loss_fwd_bwd", DESC_LOSS_2_IN);

    public static final MethodHandle SYNOP_COMPUTE_HUBER_LOSS_FWD_BWD = SynopNativeLib.downcall(
            "synop_compute_huber_loss_fwd_bwd",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_COMPUTE_BCE_WITH_LOGITS_FWD_BWD =
            SynopNativeLib.downcall("synop_compute_bce_with_logits_fwd_bwd", DESC_LOSS_2_IN);

    public static final MethodHandle SYNOP_COMPUTE_KL_DIV_FWD_BWD =
            SynopNativeLib.downcall("synop_compute_kl_div_fwd_bwd", DESC_LOSS_2_IN);

    public static final MethodHandle SYNOP_COMPUTE_SMOOTH_L1_LOSS_FWD_BWD = SynopNativeLib.downcall(
            "synop_compute_smooth_l1_loss_fwd_bwd",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_COMPUTE_NLL_LOSS_FWD_BWD = SynopNativeLib.downcall(
            "synop_compute_nll_loss_fwd_bwd",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    // =========================================================================
    // 10. Standalone Backward & Fused Optimizers (8 functions: 74-81)
    // =========================================================================

    public static final MethodHandle SYNOP_COMPUTE_UNARY_MATH_BWD = SynopNativeLib.downcall(
            "synop_compute_unary_math_bwd",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_COMPUTE_LAYERNORM_BWD = SynopNativeLib.downcall(
            "synop_compute_layernorm_bwd",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_COMPUTE_SDPA_BWD = SynopNativeLib.downcall(
            "synop_compute_sdpa_bwd",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_COMPUTE_ADAMW_STEP = SynopNativeLib.downcall(
            "synop_compute_adamw_step",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_INT));

    public static final MethodHandle SYNOP_COMPUTE_ADAM_FUSED_STEP = SynopNativeLib.downcall(
            "synop_compute_adam_fused_step",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.JAVA_INT));

    public static final MethodHandle SYNOP_COMPUTE_SGD_FUSED_STEP = SynopNativeLib.downcall(
            "synop_compute_sgd_fused_step",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.JAVA_INT));

    public static final MethodHandle SYNOP_COMPUTE_L2_NORM_SQ_F32 = SynopNativeLib.downcall(
            "synop_compute_l2_norm_sq_f32",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_COMPUTE_SCALE_INPLACE_F32 = SynopNativeLib.downcall(
            "synop_compute_scale_inplace_f32",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_FLOAT));

    // =========================================================================
    // 10b. Additional Fused Optimizers (7 functions: 82-88)
    // =========================================================================

    public static final MethodHandle SYNOP_COMPUTE_RMSPROP_FUSED_STEP = SynopNativeLib.downcall(
            "synop_compute_rmsprop_fused_step",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_BOOLEAN));

    public static final MethodHandle SYNOP_COMPUTE_ADAGRAD_FUSED_STEP = SynopNativeLib.downcall(
            "synop_compute_adagrad_fused_step",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_INT));

    public static final MethodHandle SYNOP_COMPUTE_ADADELTA_FUSED_STEP = SynopNativeLib.downcall(
            "synop_compute_adadelta_fused_step",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT));

    public static final MethodHandle SYNOP_COMPUTE_NADAM_FUSED_STEP = SynopNativeLib.downcall(
            "synop_compute_nadam_fused_step",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_INT));

    public static final MethodHandle SYNOP_COMPUTE_RADAM_FUSED_STEP = SynopNativeLib.downcall(
            "synop_compute_radam_fused_step",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_INT));

    public static final MethodHandle SYNOP_COMPUTE_LION_FUSED_STEP = SynopNativeLib.downcall(
            "synop_compute_lion_fused_step",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT));

    public static final MethodHandle SYNOP_COMPUTE_ADAFACTOR_STEP = SynopNativeLib.downcall(
            "synop_compute_adafactor_step",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT));

    // =========================================================================
    // 10c. Additional Math / Shape / Reduction / Cast / FFT / Conv / Losses (14 functions: 89-102)
    // =========================================================================

    public static final MethodHandle SYNOP_COMPUTE_GATHER_DIM = SynopNativeLib.downcall(
            "synop_compute_gather_dim",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_COMPUTE_SCATTER_ADD_DIM = SynopNativeLib.downcall(
            "synop_compute_scatter_add_dim",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_COMPUTE_MAX_MIN_DIM = SynopNativeLib.downcall(
            "synop_compute_max_min_dim",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_COMPUTE_TRANSPOSE_12 =
            SynopNativeLib.downcall("synop_compute_transpose_12", DESC_UNARY_TENSOR);

    public static final MethodHandle SYNOP_COMPUTE_FFT_2D = SynopNativeLib.downcall(
            "synop_compute_fft_2d",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG));

    public static final MethodHandle SYNOP_COMPUTE_CAST_F32_TO_BF16 =
            SynopNativeLib.downcall("synop_compute_cast_f32_to_bf16", DESC_UNARY_TENSOR);

    public static final MethodHandle SYNOP_COMPUTE_CAST_BF16_TO_F32 =
            SynopNativeLib.downcall("synop_compute_cast_bf16_to_f32", DESC_UNARY_TENSOR);

    public static final MethodHandle SYNOP_COMPUTE_LOG_SOFTMAX =
            SynopNativeLib.downcall("synop_compute_log_softmax", DESC_UNARY_TENSOR);

    public static final MethodHandle SYNOP_COMPUTE_CONV3D = SynopNativeLib.downcall(
            "synop_compute_conv3d",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_COMPUTE_CONV_TRANSPOSE2D = SynopNativeLib.downcall(
            "synop_compute_conv_transpose2d",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_COMPUTE_CTC_LOSS_FWD_BWD = SynopNativeLib.downcall(
            "synop_compute_ctc_loss_fwd_bwd",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_COMPUTE_COSINE_EMBEDDING_LOSS_FWD_BWD = SynopNativeLib.downcall(
            "synop_compute_cosine_embedding_loss_fwd_bwd",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_COMPUTE_MARGIN_RANKING_LOSS_FWD_BWD = SynopNativeLib.downcall(
            "synop_compute_margin_ranking_loss_fwd_bwd",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_COMPUTE_TRIPLET_MARGIN_LOSS_FWD_BWD = SynopNativeLib.downcall(
            "synop_compute_triplet_margin_loss_fwd_bwd",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    // =========================================================================
    // 10d. Additional Attention / Sequence / RNG Kernels (9 functions: 103-111)
    // =========================================================================

    public static final MethodHandle SYNOP_COMPUTE_LINEAR_ATTENTION_RECURRENCE = SynopNativeLib.downcall(
            "synop_compute_linear_attention_recurrence",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_COMPUTE_FLASH_ATTN_VARLEN = SynopNativeLib.downcall(
            "synop_compute_flash_attn_varlen",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_COMPUTE_PAGED_ATTENTION_SPLITK = SynopNativeLib.downcall(
            "synop_compute_paged_attention_splitk",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_COMPUTE_PARALLEL_ASSOCIATIVE_SCAN =
            SynopNativeLib.downcall("synop_compute_parallel_associative_scan", DESC_BINARY_TENSOR);

    public static final MethodHandle SYNOP_COMPUTE_RAND_TENSOR = SynopNativeLib.downcall(
            "synop_compute_rand_tensor",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_COMPUTE_RANDN_TENSOR = SynopNativeLib.downcall(
            "synop_compute_randn_tensor",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_COMPUTE_BERNOULLI_TENSOR = SynopNativeLib.downcall(
            "synop_compute_bernoulli_tensor",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_COMPUTE_MULTINOMIAL_ROWS = SynopNativeLib.downcall(
            "synop_compute_multinomial_rows",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG));

    public static final MethodHandle SYNOP_COMPUTE_SAMPLE_GUMBEL_MAX_LOGITS = SynopNativeLib.downcall(
            "synop_compute_sample_gumbel_max_logits",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    // =========================================================================
    // 10e. Core Backward Kernels (13 functions: 112-124)
    // =========================================================================

    public static final MethodHandle SYNOP_COMPUTE_ACTIVATION_BWD = SynopNativeLib.downcall(
            "synop_compute_activation_bwd",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_COMPUTE_BINARY_BROADCAST_BWD = SynopNativeLib.downcall(
            "synop_compute_binary_broadcast_bwd",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_COMPUTE_CONV1D_BWD = SynopNativeLib.downcall(
            "synop_compute_conv1d_bwd",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_COMPUTE_CONV2D_BWD = SynopNativeLib.downcall(
            "synop_compute_conv2d_bwd",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_COMPUTE_EMBEDDING_BWD = SynopNativeLib.downcall(
            "synop_compute_embedding_bwd",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_COMPUTE_RMSNORM_BWD = SynopNativeLib.downcall(
            "synop_compute_rmsnorm_bwd",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_COMPUTE_GROUPNORM_BWD = SynopNativeLib.downcall(
            "synop_compute_groupnorm_bwd",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_COMPUTE_SOFTMAX_BWD =
            SynopNativeLib.downcall("synop_compute_softmax_bwd", DESC_BINARY_TENSOR);

    public static final MethodHandle SYNOP_COMPUTE_LOG_SOFTMAX_BWD =
            SynopNativeLib.downcall("synop_compute_log_softmax_bwd", DESC_BINARY_TENSOR);

    public static final MethodHandle SYNOP_COMPUTE_ROPE_BWD = SynopNativeLib.downcall(
            "synop_compute_rope_bwd",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_COMPUTE_SWIGLU_BWD = SynopNativeLib.downcall(
            "synop_compute_swiglu_bwd",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_COMPUTE_GEGLU_BWD = SynopNativeLib.downcall(
            "synop_compute_geglu_bwd",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_COMPUTE_SSM_SCAN_BWD = SynopNativeLib.downcall(
            "synop_compute_ssm_scan_bwd",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    // =========================================================================
    // 10f. FP8 Quantization/Linear, Fused Decode Micro-Ops & GGUF / Group-INT4 (10 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_COMPUTE_QUANTIZE_FP8_E4M3 = SynopNativeLib.downcall(
            "synop_compute_quantize_fp8_e4m3",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_COMPUTE_FP8_SCALED_LINEAR = SynopNativeLib.downcall(
            "synop_compute_fp8_scaled_linear",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_COMPUTE_FUSED_RESIDUAL_RMSNORM = SynopNativeLib.downcall(
            "synop_compute_fused_residual_rmsnorm",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_COMPUTE_FUSED_SILU_MUL =
            SynopNativeLib.downcall("synop_compute_fused_silu_mul", DESC_BINARY_TENSOR);

    public static final MethodHandle SYNOP_COMPUTE_GGUF_PACK_Q4_K =
            SynopNativeLib.downcall("synop_compute_gguf_pack_q4_k", DESC_UNARY_TENSOR);

    public static final MethodHandle SYNOP_COMPUTE_GGUF_PACK_Q8_0 =
            SynopNativeLib.downcall("synop_compute_gguf_pack_q8_0", DESC_UNARY_TENSOR);

    public static final MethodHandle SYNOP_COMPUTE_GGUF_LINEAR = SynopNativeLib.downcall(
            "synop_compute_gguf_linear",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_COMPUTE_GROUP_INT4_PACK = SynopNativeLib.downcall(
            "synop_compute_group_int4_pack",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_COMPUTE_GROUP_INT4_LINEAR = SynopNativeLib.downcall(
            "synop_compute_group_int4_linear",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_COMPUTE_GGUF_DEQUANTIZE = SynopNativeLib.downcall(
            "synop_compute_gguf_dequantize",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS));

    // =========================================================================
    // 10g. Householder Gated DeltaProduct (GDP), AdaLN-RMSNorm & Adaptive-Delta (3 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_COMPUTE_GATED_DELTAPRODUCT_RECURRENCE = SynopNativeLib.downcall(
            "synop_compute_gated_deltaproduct_recurrence",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_BYTE,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_COMPUTE_ADALN_RMSNORM = SynopNativeLib.downcall(
            "synop_compute_adaln_rmsnorm",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_COMPUTE_ADAPTIVE_DELTA_STATE_UPDATE = SynopNativeLib.downcall(
            "synop_compute_adaptive_delta_state_update",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    // =========================================================================
    // 10h. Multimodal Frontier Ops: Radial Attention, SVG2, SageAttention,
    //      TDT Transducer Loss/Decode & FAST DCT Action Codec (7 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_RADIAL_SPATIOTEMPORAL_ATTN = SynopNativeLib.downcall(
            "synop_radial_spatiotemporal_attn",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_BYTE,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SVG2_SEMANTIC_BLOCK_SPARSE_ATTN = SynopNativeLib.downcall(
            "synop_svg2_semantic_block_sparse_attn",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_BYTE,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SAGE_SMOOTH_QUANT_ATTN = SynopNativeLib.downcall(
            "synop_sage_smooth_quant_attn",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_BYTE,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_TDT_TRANSDUCER_FORWARD_LOSS = SynopNativeLib.downcall(
            "synop_tdt_transducer_forward_loss",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_TDT_GREEDY_DECODE = SynopNativeLib.downcall(
            "synop_tdt_greedy_decode",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_FAST_DCT_ACTION_ENCODE = SynopNativeLib.downcall(
            "synop_fast_dct_action_encode",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_FAST_DCT_ACTION_DECODE = SynopNativeLib.downcall(
            "synop_fast_dct_action_decode",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.ADDRESS));

    // =========================================================================
    // 10i. CuTe Swizzle, Composable EVT Matmul & SubCubic-LLM (arXiv:2612.40290) (5 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_CUTE_SWIZZLE_OFFSET = SynopNativeLib.downcall(
            "synop_cute_swizzle_offset",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_EVT_MATMUL = SynopNativeLib.downcall(
            "synop_evt_matmul",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_BYTE,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_BYTE,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SUBCUBIC_SELECT_PLAN = SynopNativeLib.downcall(
            "synop_subcubic_select_plan",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SUBCUBIC_MATMUL = SynopNativeLib.downcall(
            "synop_subcubic_matmul",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SUBCUBIC_MATMUL_SWIGLU_FUSED = SynopNativeLib.downcall(
            "synop_subcubic_matmul_swiglu_fused",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    // =========================================================================
    // 11. Kernel Catalog & 331/331 Parity Witness (1 function: 125)
    // =========================================================================

    public static final MethodHandle SYNOP_COMPUTE_KERNEL_CATALOG = SynopNativeLib.downcall(
            "synop_compute_kernel_catalog",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS));

    // =========================================================================
    // Fixed-Width NUL-Terminated C String Helper
    // =========================================================================

    /**
     * Reads a NUL-terminated UTF-8 string from a fixed-capacity byte array inside a POD struct.
     */
    public static String readFixedCString(MemorySegment segment, long offset, long maxBytes) {
        long len = 0L;
        while (len < maxBytes && segment.get(ValueLayout.JAVA_BYTE, offset + len) != 0) {
            len++;
        }
        if (len == 0L) {
            return "";
        }
        byte[] bytes = segment.asSlice(offset, len).toArray(ValueLayout.JAVA_BYTE);
        return new String(bytes, StandardCharsets.UTF_8);
    }
}
