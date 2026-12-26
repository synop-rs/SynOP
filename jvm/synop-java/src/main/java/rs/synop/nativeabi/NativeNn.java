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
 * {@code cpp/include/synop/synop_c_nn.h} (7 C99 POD structs, 305 functions).
 */
public final class NativeNn {
    private NativeNn() {}

    // =========================================================================
    // C99 Tag Constants (matching synop_c_nn.h)
    // =========================================================================

    public static final int SYNOP_NN_ACT_RELU = 0;
    public static final int SYNOP_NN_ACT_GELU = 1;
    public static final int SYNOP_NN_ACT_SILU = 2;
    public static final int SYNOP_NN_ACT_SIGMOID = 3;
    public static final int SYNOP_NN_ACT_TANH = 4;
    public static final int SYNOP_NN_UPSAMPLE_NEAREST = 0;
    public static final int SYNOP_NN_UPSAMPLE_BILINEAR = 1;
    public static final int SYNOP_NN_PAD_ZERO = 0;
    public static final int SYNOP_NN_PAD_REFLECTION = 1;
    public static final int SYNOP_NN_PAD_REPLICATION = 2;
    public static final int SYNOP_NN_INJECT_NONE = 0;
    public static final int SYNOP_NN_INJECT_ADDITIVE = 1;
    public static final int SYNOP_NN_INJECT_GATED = 2;
    public static final int SYNOP_NN_AFFINITY_SOFTMAX = 0;
    public static final int SYNOP_NN_AFFINITY_SIGMOID = 1;
    public static final int SYNOP_NN_PRED_EPSILON = 0;
    public static final int SYNOP_NN_PRED_SAMPLE = 1;
    public static final int SYNOP_NN_PRED_V_PREDICTION = 2;
    public static final int SYNOP_NN_VAR_FIXED_SMALL = 0;
    public static final int SYNOP_NN_VAR_FIXED_LARGE = 1;
    public static final int SYNOP_NN_SCATTER_SUM = 0;
    public static final int SYNOP_NN_SCATTER_MEAN = 1;
    public static final int SYNOP_NN_SCATTER_MAX = 2;
    public static final int SYNOP_NN_SURROGATE_FAST_SIGMOID = 0;
    public static final int SYNOP_NN_SURROGATE_ATAN = 1;
    public static final int SYNOP_NN_SURROGATE_SUPER_SPIKE = 2;
    public static final int SYNOP_NN_SURROGATE_TRIANGULAR = 3;
    public static final int SYNOP_NN_RESET_ZERO_HARD = 0;
    public static final int SYNOP_NN_RESET_SUBTRACT_SOFT = 1;
    public static final int SYNOP_NN_AELIF_ADAPTING = 0;
    public static final int SYNOP_NN_AELIF_BURSTING = 1;
    public static final int SYNOP_NN_AELIF_TONIC = 2;
    public static final int SYNOP_NN_IZHIKEVICH_REGULAR_SPIKING = 0;
    public static final int SYNOP_NN_IZHIKEVICH_FAST_SPIKING = 1;
    public static final int SYNOP_NN_IZHIKEVICH_CHATTERING = 2;
    public static final int SYNOP_NN_ACTION_DIRECT_REGRESSION = 0;
    public static final int SYNOP_NN_ACTION_FLOW_VELOCITY = 1;
    public static final int SYNOP_NN_SAMPLER_SEQUENTIAL = 0;
    public static final int SYNOP_NN_SAMPLER_RANDOM = 1;
    public static final int SYNOP_NN_SAMPLER_WEIGHTED = 2;
    public static final int SYNOP_NN_DLOOP_SUM_LOG_PROB = 0;
    public static final int SYNOP_NN_DLOOP_MEAN_LOG_PROB = 1;
    public static final int SYNOP_NN_DLOOP_PRODUCT_PROB = 2;

    // =========================================================================
    // C99 POD Struct Layouts (7/7 verified against SYNOP_STATIC_ASSERT)
    // =========================================================================

    /** {@code SynopNnLlamaConfig}: 32 bytes, align 4. */
    public static final StructLayout LLAMA_CONFIG_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_INT.withName("vocab_size"),
            ValueLayout.JAVA_INT.withName("d_model"),
            ValueLayout.JAVA_INT.withName("n_layers"),
            ValueLayout.JAVA_INT.withName("n_heads"),
            ValueLayout.JAVA_INT.withName("n_kv_heads"),
            ValueLayout.JAVA_INT.withName("d_ff"),
            ValueLayout.JAVA_FLOAT.withName("rope_theta"),
            ValueLayout.JAVA_FLOAT.withName("rms_eps")
    );

    public static final VarHandle VH_LLAMA_VOCAB_SIZE =
            LLAMA_CONFIG_LAYOUT.varHandle(PathElement.groupElement("vocab_size"));
    public static final VarHandle VH_LLAMA_D_MODEL =
            LLAMA_CONFIG_LAYOUT.varHandle(PathElement.groupElement("d_model"));
    public static final VarHandle VH_LLAMA_N_LAYERS =
            LLAMA_CONFIG_LAYOUT.varHandle(PathElement.groupElement("n_layers"));
    public static final VarHandle VH_LLAMA_N_HEADS =
            LLAMA_CONFIG_LAYOUT.varHandle(PathElement.groupElement("n_heads"));
    public static final VarHandle VH_LLAMA_N_KV_HEADS =
            LLAMA_CONFIG_LAYOUT.varHandle(PathElement.groupElement("n_kv_heads"));
    public static final VarHandle VH_LLAMA_D_FF =
            LLAMA_CONFIG_LAYOUT.varHandle(PathElement.groupElement("d_ff"));
    public static final VarHandle VH_LLAMA_ROPE_THETA =
            LLAMA_CONFIG_LAYOUT.varHandle(PathElement.groupElement("rope_theta"));
    public static final VarHandle VH_LLAMA_RMS_EPS =
            LLAMA_CONFIG_LAYOUT.varHandle(PathElement.groupElement("rms_eps"));

    /** {@code SynopNnRaonProjectionMetrics}: 16 bytes, align 8. */
    public static final StructLayout RAON_PROJECTION_METRICS_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_DOUBLE.withName("rho"),
            ValueLayout.JAVA_DOUBLE.withName("gamma")
    );

    public static final VarHandle VH_RAON_RHO =
            RAON_PROJECTION_METRICS_LAYOUT.varHandle(PathElement.groupElement("rho"));
    public static final VarHandle VH_RAON_GAMMA =
            RAON_PROJECTION_METRICS_LAYOUT.varHandle(PathElement.groupElement("gamma"));

    /** {@code SynopNnMoeTelemetry}: 32 bytes, align 8. */
    public static final StructLayout MOE_TELEMETRY_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_DOUBLE.withName("total_balance_loss"),
            ValueLayout.JAVA_DOUBLE.withName("load_cv"),
            ValueLayout.JAVA_INT.withName("num_tokens"),
            ValueLayout.JAVA_INT.withName("top_k"),
            ValueLayout.JAVA_INT.withName("total_routed_assignments"),
            ValueLayout.JAVA_INT.withName("dropped_assignments")
    );

    public static final VarHandle VH_MOE_TOTAL_BALANCE_LOSS =
            MOE_TELEMETRY_LAYOUT.varHandle(PathElement.groupElement("total_balance_loss"));
    public static final VarHandle VH_MOE_LOAD_CV =
            MOE_TELEMETRY_LAYOUT.varHandle(PathElement.groupElement("load_cv"));
    public static final VarHandle VH_MOE_NUM_TOKENS =
            MOE_TELEMETRY_LAYOUT.varHandle(PathElement.groupElement("num_tokens"));
    public static final VarHandle VH_MOE_TOP_K =
            MOE_TELEMETRY_LAYOUT.varHandle(PathElement.groupElement("top_k"));
    public static final VarHandle VH_MOE_TOTAL_ROUTED_ASSIGNMENTS =
            MOE_TELEMETRY_LAYOUT.varHandle(PathElement.groupElement("total_routed_assignments"));
    public static final VarHandle VH_MOE_DROPPED_ASSIGNMENTS =
            MOE_TELEMETRY_LAYOUT.varHandle(PathElement.groupElement("dropped_assignments"));

    /** {@code SynopNnMaskedDiffusionElbo}: 16 bytes, align 8. */
    public static final StructLayout MASKED_DIFFUSION_ELBO_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_DOUBLE.withName("loss"),
            ValueLayout.JAVA_INT.withName("masked_count"),
            MemoryLayout.paddingLayout(4)
    );

    public static final VarHandle VH_ELBO_LOSS =
            MASKED_DIFFUSION_ELBO_LAYOUT.varHandle(PathElement.groupElement("loss"));
    public static final VarHandle VH_ELBO_MASKED_COUNT =
            MASKED_DIFFUSION_ELBO_LAYOUT.varHandle(PathElement.groupElement("masked_count"));

    /** {@code SynopNnBitPackedStats}: 16 bytes, align 8. */
    public static final StructLayout BIT_PACKED_STATS_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_DOUBLE.withName("density"),
            ValueLayout.JAVA_INT.withName("active_events"),
            MemoryLayout.paddingLayout(4)
    );

    public static final VarHandle VH_BITPACKED_DENSITY =
            BIT_PACKED_STATS_LAYOUT.varHandle(PathElement.groupElement("density"));
    public static final VarHandle VH_BITPACKED_ACTIVE_EVENTS =
            BIT_PACKED_STATS_LAYOUT.varHandle(PathElement.groupElement("active_events"));

    /** {@code SynopNnDiffusionStepConfig}: 32 bytes, align 4. */
    public static final StructLayout DIFFUSION_STEP_CONFIG_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_INT.withName("prediction_type"),
            ValueLayout.JAVA_INT.withName("variance_type"),
            ValueLayout.JAVA_INT.withName("num_inference_steps"),
            ValueLayout.JAVA_FLOAT.withName("clip_sample"),
            ValueLayout.JAVA_FLOAT.withName("dynamic_thresholding_ratio"),
            ValueLayout.JAVA_BYTE.withName("has_clip_sample"),
            ValueLayout.JAVA_BYTE.withName("has_dynamic_thresholding"),
            MemoryLayout.paddingLayout(2),
            ValueLayout.JAVA_FLOAT.withName("flow_s_churn"),
            ValueLayout.JAVA_FLOAT.withName("flow_s_noise")
    );

    public static final VarHandle VH_DIFF_PREDICTION_TYPE =
            DIFFUSION_STEP_CONFIG_LAYOUT.varHandle(PathElement.groupElement("prediction_type"));
    public static final VarHandle VH_DIFF_VARIANCE_TYPE =
            DIFFUSION_STEP_CONFIG_LAYOUT.varHandle(PathElement.groupElement("variance_type"));
    public static final VarHandle VH_DIFF_NUM_INFERENCE_STEPS =
            DIFFUSION_STEP_CONFIG_LAYOUT.varHandle(PathElement.groupElement("num_inference_steps"));
    public static final VarHandle VH_DIFF_CLIP_SAMPLE =
            DIFFUSION_STEP_CONFIG_LAYOUT.varHandle(PathElement.groupElement("clip_sample"));
    public static final VarHandle VH_DIFF_DYNAMIC_THRESHOLDING_RATIO =
            DIFFUSION_STEP_CONFIG_LAYOUT.varHandle(PathElement.groupElement("dynamic_thresholding_ratio"));
    public static final VarHandle VH_DIFF_HAS_CLIP_SAMPLE =
            DIFFUSION_STEP_CONFIG_LAYOUT.varHandle(PathElement.groupElement("has_clip_sample"));
    public static final VarHandle VH_DIFF_HAS_DYNAMIC_THRESHOLDING =
            DIFFUSION_STEP_CONFIG_LAYOUT.varHandle(PathElement.groupElement("has_dynamic_thresholding"));
    public static final VarHandle VH_DIFF_FLOW_S_CHURN =
            DIFFUSION_STEP_CONFIG_LAYOUT.varHandle(PathElement.groupElement("flow_s_churn"));
    public static final VarHandle VH_DIFF_FLOW_S_NOISE =
            DIFFUSION_STEP_CONFIG_LAYOUT.varHandle(PathElement.groupElement("flow_s_noise"));

    /** {@code SynopNnCatalog}: 64 bytes, align 4. */
    public static final StructLayout NN_CATALOG_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_INT.withName("pub_use_symbol_count"),
            ValueLayout.JAVA_INT.withName("linear_bytes"),
            ValueLayout.JAVA_INT.withName("llama_config_bytes"),
            ValueLayout.JAVA_INT.withName("llama_model_bytes"),
            ValueLayout.JAVA_INT.withName("kv_cache_bytes"),
            ValueLayout.JAVA_INT.withName("universal_attn_bytes"),
            ValueLayout.JAVA_INT.withName("linear_attn_bytes"),
            ValueLayout.JAVA_INT.withName("universal_moe_bytes"),
            ValueLayout.JAVA_INT.withName("sparse_attn_bytes"),
            ValueLayout.JAVA_INT.withName("engram_block_bytes"),
            ValueLayout.JAVA_INT.withName("hnet_block_bytes"),
            ValueLayout.JAVA_INT.withName("noise_flow_scheduler_bytes"),
            ValueLayout.JAVA_INT.withName("discrete_diffusion_bytes"),
            ValueLayout.JAVA_INT.withName("spikformer_block_bytes"),
            ValueLayout.JAVA_INT.withName("graph_batch_bytes"),
            ValueLayout.JAVA_INT.withName("action_dynamics_bytes")
    );

    public static final VarHandle VH_CAT_PUB_USE_SYMBOL_COUNT =
            NN_CATALOG_LAYOUT.varHandle(PathElement.groupElement("pub_use_symbol_count"));
    public static final VarHandle VH_CAT_LINEAR_BYTES =
            NN_CATALOG_LAYOUT.varHandle(PathElement.groupElement("linear_bytes"));
    public static final VarHandle VH_CAT_LLAMA_CONFIG_BYTES =
            NN_CATALOG_LAYOUT.varHandle(PathElement.groupElement("llama_config_bytes"));
    public static final VarHandle VH_CAT_LLAMA_MODEL_BYTES =
            NN_CATALOG_LAYOUT.varHandle(PathElement.groupElement("llama_model_bytes"));
    public static final VarHandle VH_CAT_KV_CACHE_BYTES =
            NN_CATALOG_LAYOUT.varHandle(PathElement.groupElement("kv_cache_bytes"));
    public static final VarHandle VH_CAT_UNIVERSAL_ATTN_BYTES =
            NN_CATALOG_LAYOUT.varHandle(PathElement.groupElement("universal_attn_bytes"));
    public static final VarHandle VH_CAT_LINEAR_ATTN_BYTES =
            NN_CATALOG_LAYOUT.varHandle(PathElement.groupElement("linear_attn_bytes"));
    public static final VarHandle VH_CAT_UNIVERSAL_MOE_BYTES =
            NN_CATALOG_LAYOUT.varHandle(PathElement.groupElement("universal_moe_bytes"));
    public static final VarHandle VH_CAT_SPARSE_ATTN_BYTES =
            NN_CATALOG_LAYOUT.varHandle(PathElement.groupElement("sparse_attn_bytes"));
    public static final VarHandle VH_CAT_ENGRAM_BLOCK_BYTES =
            NN_CATALOG_LAYOUT.varHandle(PathElement.groupElement("engram_block_bytes"));
    public static final VarHandle VH_CAT_HNET_BLOCK_BYTES =
            NN_CATALOG_LAYOUT.varHandle(PathElement.groupElement("hnet_block_bytes"));
    public static final VarHandle VH_CAT_NOISE_FLOW_SCHEDULER_BYTES =
            NN_CATALOG_LAYOUT.varHandle(PathElement.groupElement("noise_flow_scheduler_bytes"));
    public static final VarHandle VH_CAT_DISCRETE_DIFFUSION_BYTES =
            NN_CATALOG_LAYOUT.varHandle(PathElement.groupElement("discrete_diffusion_bytes"));
    public static final VarHandle VH_CAT_SPIKFORMER_BLOCK_BYTES =
            NN_CATALOG_LAYOUT.varHandle(PathElement.groupElement("spikformer_block_bytes"));
    public static final VarHandle VH_CAT_GRAPH_BATCH_BYTES =
            NN_CATALOG_LAYOUT.varHandle(PathElement.groupElement("graph_batch_bytes"));
    public static final VarHandle VH_CAT_ACTION_DYNAMICS_BYTES =
            NN_CATALOG_LAYOUT.varHandle(PathElement.groupElement("action_dynamics_bytes"));


    // =========================================================================
    // 1. Core Layers, UnaryModule Factories, Sequential, RunningNorm & PortFusion
    // =========================================================================

    public static final MethodHandle SYNOP_NN_LINEAR_NEW = SynopNativeLib.downcall(
            "synop_nn_linear_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_LINEAR_FREE = SynopNativeLib.downcall(
            "synop_nn_linear_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_LINEAR_DIMS = SynopNativeLib.downcall(
            "synop_nn_linear_dims",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_LINEAR_WEIGHT = SynopNativeLib.downcall(
            "synop_nn_linear_weight",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_LINEAR_BIAS = SynopNativeLib.downcall(
            "synop_nn_linear_bias",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_LINEAR_SET_WEIGHT = SynopNativeLib.downcall(
            "synop_nn_linear_set_weight",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_LINEAR_SET_BIAS = SynopNativeLib.downcall(
            "synop_nn_linear_set_bias",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_LINEAR_FORWARD = SynopNativeLib.downcall(
            "synop_nn_linear_forward",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_LINEAR_QUANTIZE_BLOCK = SynopNativeLib.downcall(
            "synop_nn_linear_quantize_block",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_EMBEDDING_NEW = SynopNativeLib.downcall(
            "synop_nn_embedding_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_EMBEDDING_FREE = SynopNativeLib.downcall(
            "synop_nn_embedding_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_EMBEDDING_WEIGHT = SynopNativeLib.downcall(
            "synop_nn_embedding_weight",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_EMBEDDING_FORWARD = SynopNativeLib.downcall(
            "synop_nn_embedding_forward",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_RMSNORM_NEW = SynopNativeLib.downcall(
            "synop_nn_rmsnorm_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_RMSNORM_FREE = SynopNativeLib.downcall(
            "synop_nn_rmsnorm_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_RMSNORM_WEIGHT = SynopNativeLib.downcall(
            "synop_nn_rmsnorm_weight",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_RMSNORM_EPS = SynopNativeLib.downcall(
            "synop_nn_rmsnorm_eps",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_RMSNORM_FORWARD = SynopNativeLib.downcall(
            "synop_nn_rmsnorm_forward",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_UNARY_FREE = SynopNativeLib.downcall(
            "synop_nn_unary_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_UNARY_FORWARD = SynopNativeLib.downcall(
            "synop_nn_unary_forward",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_UNARY_PARAM_COUNT = SynopNativeLib.downcall(
            "synop_nn_unary_param_count",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_UNARY_LINEAR = SynopNativeLib.downcall(
            "synop_nn_unary_linear",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_UNARY_RMSNORM = SynopNativeLib.downcall(
            "synop_nn_unary_rmsnorm",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_UNARY_LAYERNORM = SynopNativeLib.downcall(
            "synop_nn_unary_layernorm",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_UNARY_GROUPNORM = SynopNativeLib.downcall(
            "synop_nn_unary_groupnorm",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_UNARY_BATCHNORM1D = SynopNativeLib.downcall(
            "synop_nn_unary_batchnorm1d",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_UNARY_BATCHNORM2D = SynopNativeLib.downcall(
            "synop_nn_unary_batchnorm2d",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_UNARY_INSTANCENORM2D = SynopNativeLib.downcall(
            "synop_nn_unary_instancenorm2d",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_UNARY_CONV1D = SynopNativeLib.downcall(
            "synop_nn_unary_conv1d",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_UNARY_CONV2D = SynopNativeLib.downcall(
            "synop_nn_unary_conv2d",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_UNARY_CONV3D = SynopNativeLib.downcall(
            "synop_nn_unary_conv3d",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_UNARY_CONV_TRANSPOSE2D = SynopNativeLib.downcall(
            "synop_nn_unary_conv_transpose2d",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_UNARY_MAX_POOL2D = SynopNativeLib.downcall(
            "synop_nn_unary_max_pool2d",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_UNARY_AVG_POOL2D = SynopNativeLib.downcall(
            "synop_nn_unary_avg_pool2d",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_UNARY_ADAPTIVE_AVG_POOL2D = SynopNativeLib.downcall(
            "synop_nn_unary_adaptive_avg_pool2d",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_UNARY_UPSAMPLE2D = SynopNativeLib.downcall(
            "synop_nn_unary_upsample2d",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_UNARY_PIXEL_SHUFFLE = SynopNativeLib.downcall(
            "synop_nn_unary_pixel_shuffle",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_UNARY_PIXEL_UNSHUFFLE = SynopNativeLib.downcall(
            "synop_nn_unary_pixel_unshuffle",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_UNARY_PAD2D = SynopNativeLib.downcall(
            "synop_nn_unary_pad2d",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_UNARY_DROPOUT = SynopNativeLib.downcall(
            "synop_nn_unary_dropout",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.JAVA_FLOAT, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_UNARY_DROPOUT2D = SynopNativeLib.downcall(
            "synop_nn_unary_dropout2d",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.JAVA_FLOAT, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_UNARY_DROP_PATH = SynopNativeLib.downcall(
            "synop_nn_unary_drop_path",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.JAVA_FLOAT, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_UNARY_PRELU = SynopNativeLib.downcall(
            "synop_nn_unary_prelu",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_UNARY_FLATTEN = SynopNativeLib.downcall(
            "synop_nn_unary_flatten",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_UNARY_ACTIVATION = SynopNativeLib.downcall(
            "synop_nn_unary_activation",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_UNARY_RESIDUAL_BLOCK = SynopNativeLib.downcall(
            "synop_nn_unary_residual_block",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_UNARY_SSM_BLOCK = SynopNativeLib.downcall(
            "synop_nn_unary_ssm_block",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_UNARY_DEFORM_CONV2D = SynopNativeLib.downcall(
            "synop_nn_unary_deform_conv2d",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_UNARY_SPECTRAL_CONV1D = SynopNativeLib.downcall(
            "synop_nn_unary_spectral_conv1d",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_SEQUENTIAL_NEW = SynopNativeLib.downcall(
            "synop_nn_sequential_new",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_SEQUENTIAL_FREE = SynopNativeLib.downcall(
            "synop_nn_sequential_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_SEQUENTIAL_PUSH = SynopNativeLib.downcall(
            "synop_nn_sequential_push",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_SEQUENTIAL_LEN = SynopNativeLib.downcall(
            "synop_nn_sequential_len",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_SEQUENTIAL_PARAM_COUNT = SynopNativeLib.downcall(
            "synop_nn_sequential_param_count",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_SEQUENTIAL_FORWARD = SynopNativeLib.downcall(
            "synop_nn_sequential_forward",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_RUNNING_NORM_STATS_NEW = SynopNativeLib.downcall(
            "synop_nn_running_norm_stats_new",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_RUNNING_NORM_STATS_FREE = SynopNativeLib.downcall(
            "synop_nn_running_norm_stats_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_RUNNING_NORM_STATS_TENSORS = SynopNativeLib.downcall(
            "synop_nn_running_norm_stats_tensors",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_PORT_FUSION_NEW = SynopNativeLib.downcall(
            "synop_nn_port_fusion_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_PORT_FUSION_FREE = SynopNativeLib.downcall(
            "synop_nn_port_fusion_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_PORT_FUSION_FORWARD = SynopNativeLib.downcall(
            "synop_nn_port_fusion_forward",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_UNARY_PORT_ADAPTER_APPLY = SynopNativeLib.downcall(
            "synop_nn_unary_port_adapter_apply",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));


    // =========================================================================
    // 2. Residual Highways & Birkhoff Polytope (Raon-Helmert / Sinkhorn / mHC / AttnRes)
    // =========================================================================

    public static final MethodHandle SYNOP_NN_BUILD_HELMERT_BASIS = SynopNativeLib.downcall(
            "synop_nn_build_helmert_basis",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_JOIN_PARAM_PATH = SynopNativeLib.downcall(
            "synop_nn_join_param_path",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_RAON_PROJECTOR_NEW = SynopNativeLib.downcall(
            "synop_nn_raon_projector_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_RAON_PROJECTOR_FREE = SynopNativeLib.downcall(
            "synop_nn_raon_projector_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_RAON_PROJECTOR_PARAM_LEN = SynopNativeLib.downcall(
            "synop_nn_raon_projector_param_len",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_RAON_PROJECTOR_PROJECT = SynopNativeLib.downcall(
            "synop_nn_raon_projector_project",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_RAON_PROJECTOR_PROJECT_DETAILED = SynopNativeLib.downcall(
            "synop_nn_raon_projector_project_detailed",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_SINKHORN_PROJECTOR_NEW = SynopNativeLib.downcall(
            "synop_nn_sinkhorn_projector_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_SINKHORN_PROJECTOR_FREE = SynopNativeLib.downcall(
            "synop_nn_sinkhorn_projector_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_SINKHORN_PROJECTOR_PROJECT = SynopNativeLib.downcall(
            "synop_nn_sinkhorn_projector_project",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_RESIDUAL_STANDARD_NEW = SynopNativeLib.downcall(
            "synop_nn_residual_standard_new",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_RESIDUAL_HYPER_NEW = SynopNativeLib.downcall(
            "synop_nn_residual_hyper_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_RESIDUAL_GATED_NEW = SynopNativeLib.downcall(
            "synop_nn_residual_gated_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_RESIDUAL_MHC_RAON_NEW = SynopNativeLib.downcall(
            "synop_nn_residual_mhc_raon_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_RESIDUAL_MHC_SINKHORN_NEW = SynopNativeLib.downcall(
            "synop_nn_residual_mhc_sinkhorn_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_RESIDUAL_FREE = SynopNativeLib.downcall(
            "synop_nn_residual_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_RESIDUAL_NAME = SynopNativeLib.downcall(
            "synop_nn_residual_name",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_RESIDUAL_NUM_BRANCHES = SynopNativeLib.downcall(
            "synop_nn_residual_num_branches",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_RESIDUAL_APPLY_STEP = SynopNativeLib.downcall(
            "synop_nn_residual_apply_step",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_RESIDUAL_MHC_MIXING_MATRIX = SynopNativeLib.downcall(
            "synop_nn_residual_mhc_mixing_matrix",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_ATTN_RESIDUAL_FULL_NEW = SynopNativeLib.downcall(
            "synop_nn_attn_residual_full_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_ATTN_RESIDUAL_BLOCK_NEW = SynopNativeLib.downcall(
            "synop_nn_attn_residual_block_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_ATTN_RESIDUAL_FREE = SynopNativeLib.downcall(
            "synop_nn_attn_residual_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_ATTN_RESIDUAL_ATTEND = SynopNativeLib.downcall(
            "synop_nn_attn_residual_attend",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));


    // =========================================================================
    // 3. Attention, Sparse Attention, KV Compressors, Linear / Hybrid / Looped
    // =========================================================================

    public static final MethodHandle SYNOP_NN_MHA_NEW = SynopNativeLib.downcall(
            "synop_nn_mha_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_MHA_FREE = SynopNativeLib.downcall(
            "synop_nn_mha_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_MHA_FORWARD = SynopNativeLib.downcall(
            "synop_nn_mha_forward",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_UNIVERSAL_ATTN_CAUSAL_GQA = SynopNativeLib.downcall(
            "synop_nn_universal_attn_causal_gqa",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_UNIVERSAL_ATTN_BIDIRECTIONAL = SynopNativeLib.downcall(
            "synop_nn_universal_attn_bidirectional",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_UNIVERSAL_ATTN_CAUSAL_MLA = SynopNativeLib.downcall(
            "synop_nn_universal_attn_causal_mla",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_UNIVERSAL_ATTN_FREE = SynopNativeLib.downcall(
            "synop_nn_universal_attn_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_UNIVERSAL_ATTN_FORWARD = SynopNativeLib.downcall(
            "synop_nn_universal_attn_forward",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_SPARSE_ATTN_GATED_MLA = SynopNativeLib.downcall(
            "synop_nn_sparse_attn_gated_mla",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_SPARSE_ATTN_FREE = SynopNativeLib.downcall(
            "synop_nn_sparse_attn_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_SPARSE_ATTN_FORWARD = SynopNativeLib.downcall(
            "synop_nn_sparse_attn_forward",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_KV_COMPRESSOR_AVG_POOL = SynopNativeLib.downcall(
            "synop_nn_kv_compressor_avg_pool",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_KV_COMPRESSOR_SOFTMAX_POOL = SynopNativeLib.downcall(
            "synop_nn_kv_compressor_softmax_pool",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_KV_COMPRESSOR_FPS_KMEANS = SynopNativeLib.downcall(
            "synop_nn_kv_compressor_fps_kmeans",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_KV_COMPRESSOR_HEAVY = SynopNativeLib.downcall(
            "synop_nn_kv_compressor_heavy",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_KV_COMPRESSOR_IDENTITY = SynopNativeLib.downcall(
            "synop_nn_kv_compressor_identity",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_KV_COMPRESSOR_FREE = SynopNativeLib.downcall(
            "synop_nn_kv_compressor_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_KV_COMPRESSOR_RATIO = SynopNativeLib.downcall(
            "synop_nn_kv_compressor_ratio",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_KV_COMPRESSOR_COMPRESS_KEYS = SynopNativeLib.downcall(
            "synop_nn_kv_compressor_compress_keys",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_LINEAR_ATTN_NEW = SynopNativeLib.downcall(
            "synop_nn_linear_attn_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_LINEAR_ATTN_FREE = SynopNativeLib.downcall(
            "synop_nn_linear_attn_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_LINEAR_ATTN_FORWARD = SynopNativeLib.downcall(
            "synop_nn_linear_attn_forward",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_HYBRID_BLOCK_NEW = SynopNativeLib.downcall(
            "synop_nn_hybrid_block_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_HYBRID_BLOCK_FREE = SynopNativeLib.downcall(
            "synop_nn_hybrid_block_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_HYBRID_BLOCK_MIXER_KIND = SynopNativeLib.downcall(
            "synop_nn_hybrid_block_mixer_kind",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_HYBRID_BLOCK_FORWARD = SynopNativeLib.downcall(
            "synop_nn_hybrid_block_forward",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_LOOPED_BLOCK_NEW = SynopNativeLib.downcall(
            "synop_nn_looped_block_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_LOOPED_BLOCK_FREE = SynopNativeLib.downcall(
            "synop_nn_looped_block_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_LOOPED_BLOCK_FORWARD = SynopNativeLib.downcall(
            "synop_nn_looped_block_forward",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));


    // =========================================================================
    // 4. Universal MoE, Router, Experts, Latent Projector & Aux-Loss-Free Bias
    // =========================================================================

    public static final MethodHandle SYNOP_NN_UNIVERSAL_MOE_NEW = SynopNativeLib.downcall(
            "synop_nn_universal_moe_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_UNIVERSAL_MOE_FREE = SynopNativeLib.downcall(
            "synop_nn_universal_moe_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_UNIVERSAL_MOE_FORWARD = SynopNativeLib.downcall(
            "synop_nn_universal_moe_forward",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_MOE_ROUTER_NEW = SynopNativeLib.downcall(
            "synop_nn_moe_router_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_MOE_ROUTER_FREE = SynopNativeLib.downcall(
            "synop_nn_moe_router_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_MOE_ROUTER_ROUTE = SynopNativeLib.downcall(
            "synop_nn_moe_router_route",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_MOE_LAYER_NEW = SynopNativeLib.downcall(
            "synop_nn_moe_layer_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_MOE_LAYER_FREE = SynopNativeLib.downcall(
            "synop_nn_moe_layer_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_MOE_LAYER_FORWARD = SynopNativeLib.downcall(
            "synop_nn_moe_layer_forward",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_AUX_BIAS_NEW = SynopNativeLib.downcall(
            "synop_nn_aux_bias_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_AUX_BIAS_FREE = SynopNativeLib.downcall(
            "synop_nn_aux_bias_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_AUX_BIAS_UPDATE = SynopNativeLib.downcall(
            "synop_nn_aux_bias_update",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG));

    public static final MethodHandle SYNOP_NN_AUX_BIAS_COPY = SynopNativeLib.downcall(
            "synop_nn_aux_bias_copy",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_LATENT_PROJECTOR_NEW = SynopNativeLib.downcall(
            "synop_nn_latent_projector_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_LATENT_PROJECTOR_FREE = SynopNativeLib.downcall(
            "synop_nn_latent_projector_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_LATENT_PROJECTOR_RATIO = SynopNativeLib.downcall(
            "synop_nn_latent_projector_ratio",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_LATENT_PROJECTOR_COMPRESS = SynopNativeLib.downcall(
            "synop_nn_latent_projector_compress",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_LATENT_PROJECTOR_EXPAND = SynopNativeLib.downcall(
            "synop_nn_latent_projector_expand",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_SWIGLU_EXPERT_NEW = SynopNativeLib.downcall(
            "synop_nn_swiglu_expert_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_SWIGLU_EXPERT_FREE = SynopNativeLib.downcall(
            "synop_nn_swiglu_expert_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_SWIGLU_EXPERT_FORWARD = SynopNativeLib.downcall(
            "synop_nn_swiglu_expert_forward",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_SHARED_EXPERT_NEW = SynopNativeLib.downcall(
            "synop_nn_shared_expert_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_SHARED_EXPERT_FREE = SynopNativeLib.downcall(
            "synop_nn_shared_expert_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_SHARED_EXPERT_FORWARD = SynopNativeLib.downcall(
            "synop_nn_shared_expert_forward",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));


    // =========================================================================
    // 5. LlamaForCausalLM, LlamaBlock, KvCache & Q4_0 Quantized Llama
    // =========================================================================

    public static final MethodHandle SYNOP_NN_KV_CACHE_NEW = SynopNativeLib.downcall(
            "synop_nn_kv_cache_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_KV_CACHE_FREE = SynopNativeLib.downcall(
            "synop_nn_kv_cache_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_KV_CACHE_INFO = SynopNativeLib.downcall(
            "synop_nn_kv_cache_info",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_KV_CACHE_RESET = SynopNativeLib.downcall(
            "synop_nn_kv_cache_reset",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_LLAMA_BLOCK_NEW = SynopNativeLib.downcall(
            "synop_nn_llama_block_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_LLAMA_BLOCK_FREE = SynopNativeLib.downcall(
            "synop_nn_llama_block_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_LLAMA_BLOCK_FORWARD = SynopNativeLib.downcall(
            "synop_nn_llama_block_forward",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_LLAMA_BLOCK_NUM_PARAMS = SynopNativeLib.downcall(
            "synop_nn_llama_block_num_params",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_LLAMA_NEW = SynopNativeLib.downcall(
            "synop_nn_llama_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_LLAMA_FREE = SynopNativeLib.downcall(
            "synop_nn_llama_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_LLAMA_FORWARD = SynopNativeLib.downcall(
            "synop_nn_llama_forward",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_LLAMA_PREFILL = SynopNativeLib.downcall(
            "synop_nn_llama_prefill",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_LLAMA_DECODE_STEP = SynopNativeLib.downcall(
            "synop_nn_llama_decode_step",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_LLAMA_FORWARD_BACKWARD_LOSS = SynopNativeLib.downcall(
            "synop_nn_llama_forward_backward_loss",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_LLAMA_SAVE_SAFETENSORS = SynopNativeLib.downcall(
            "synop_nn_llama_save_safetensors",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_LLAMA_LOAD_SAFETENSORS = SynopNativeLib.downcall(
            "synop_nn_llama_load_safetensors",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_LLAMA_EXPORT_GGUF_Q4_0 = SynopNativeLib.downcall(
            "synop_nn_llama_export_gguf_q4_0",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_QUANTIZED_LINEAR_Q4_0_FROM_F32 = SynopNativeLib.downcall(
            "synop_nn_quantized_linear_q4_0_from_f32",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_QUANTIZED_LINEAR_Q4_0_FREE = SynopNativeLib.downcall(
            "synop_nn_quantized_linear_q4_0_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_QUANTIZED_LINEAR_Q4_0_FORWARD = SynopNativeLib.downcall(
            "synop_nn_quantized_linear_q4_0_forward",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_QUANTIZED_LLAMA_LOAD_GGUF_MMAP = SynopNativeLib.downcall(
            "synop_nn_quantized_llama_load_gguf_mmap",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_QUANTIZED_LLAMA_FREE = SynopNativeLib.downcall(
            "synop_nn_quantized_llama_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_QUANTIZED_LLAMA_FORWARD = SynopNativeLib.downcall(
            "synop_nn_quantized_llama_forward",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_QUANTIZED_LLAMA_PREFILL = SynopNativeLib.downcall(
            "synop_nn_quantized_llama_prefill",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_QUANTIZED_LLAMA_DECODE_STEP = SynopNativeLib.downcall(
            "synop_nn_quantized_llama_decode_step",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));


    // =========================================================================
    // 6. Engram Memory, H-Net, Scientific, Equivariant, Sparse 3D & RNNs
    // =========================================================================

    public static final MethodHandle SYNOP_NN_ENGRAM_NEW = SynopNativeLib.downcall(
            "synop_nn_engram_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_ENGRAM_FREE = SynopNativeLib.downcall(
            "synop_nn_engram_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_ENGRAM_FORWARD = SynopNativeLib.downcall(
            "synop_nn_engram_forward",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_TOKEN_CANON_IDENTITY = SynopNativeLib.downcall(
            "synop_nn_token_canon_identity",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_TOKEN_CANON_FROM_SURFACES = SynopNativeLib.downcall(
            "synop_nn_token_canon_from_surfaces",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_TOKEN_CANON_FREE = SynopNativeLib.downcall(
            "synop_nn_token_canon_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_TOKEN_CANON_UNIQUE_COUNT = SynopNativeLib.downcall(
            "synop_nn_token_canon_unique_count",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_TOKEN_CANON_CANONICALIZE = SynopNativeLib.downcall(
            "synop_nn_token_canon_canonicalize",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_NGRAM_HASHER_NEW = SynopNativeLib.downcall(
            "synop_nn_ngram_hasher_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_NGRAM_HASHER_FREE = SynopNativeLib.downcall(
            "synop_nn_ngram_hasher_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_NGRAM_HASHER_INFO = SynopNativeLib.downcall(
            "synop_nn_ngram_hasher_info",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_NGRAM_HASHER_HASH_SEQUENCE = SynopNativeLib.downcall(
            "synop_nn_ngram_hasher_hash_sequence",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_HNET_NEW = SynopNativeLib.downcall(
            "synop_nn_hnet_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_HNET_FREE = SynopNativeLib.downcall(
            "synop_nn_hnet_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_HNET_FORWARD = SynopNativeLib.downcall(
            "synop_nn_hnet_forward",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_HNET_RAGGED_NEW = SynopNativeLib.downcall(
            "synop_nn_hnet_ragged_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_HNET_RAGGED_FREE = SynopNativeLib.downcall(
            "synop_nn_hnet_ragged_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_HNET_RAGGED_FORWARD = SynopNativeLib.downcall(
            "synop_nn_hnet_ragged_forward",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_CHUNK_ROUTER_NEW = SynopNativeLib.downcall(
            "synop_nn_chunk_router_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_CHUNK_ROUTER_FREE = SynopNativeLib.downcall(
            "synop_nn_chunk_router_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_CHUNK_ROUTER_ROUTE = SynopNativeLib.downcall(
            "synop_nn_chunk_router_route",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_FNO2D_NEW = SynopNativeLib.downcall(
            "synop_nn_fno2d_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_FNO2D_FREE = SynopNativeLib.downcall(
            "synop_nn_fno2d_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_FNO2D_FORWARD = SynopNativeLib.downcall(
            "synop_nn_fno2d_forward",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_SPECTRAL_CONV2D_NEW = SynopNativeLib.downcall(
            "synop_nn_spectral_conv2d_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_SPECTRAL_CONV2D_FREE = SynopNativeLib.downcall(
            "synop_nn_spectral_conv2d_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_SPECTRAL_CONV2D_FORWARD = SynopNativeLib.downcall(
            "synop_nn_spectral_conv2d_forward",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_TTT_LINEAR_NEW = SynopNativeLib.downcall(
            "synop_nn_ttt_linear_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_TTT_LINEAR_FREE = SynopNativeLib.downcall(
            "synop_nn_ttt_linear_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_TTT_LINEAR_FORWARD = SynopNativeLib.downcall(
            "synop_nn_ttt_linear_forward",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_EQUIVARIANT_TP_NEW = SynopNativeLib.downcall(
            "synop_nn_equivariant_tp_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_EQUIVARIANT_TP_FREE = SynopNativeLib.downcall(
            "synop_nn_equivariant_tp_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_EQUIVARIANT_TP_FORWARD = SynopNativeLib.downcall(
            "synop_nn_equivariant_tp_forward",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_VOXEL_RULEBOOK_BUILD = SynopNativeLib.downcall(
            "synop_nn_voxel_rulebook_build",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_VOXEL_RULEBOOK_FREE = SynopNativeLib.downcall(
            "synop_nn_voxel_rulebook_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_VOXEL_RULEBOOK_STATS = SynopNativeLib.downcall(
            "synop_nn_voxel_rulebook_stats",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_SPARSE_CONV3D_NEW = SynopNativeLib.downcall(
            "synop_nn_sparse_conv3d_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_SPARSE_CONV3D_FREE = SynopNativeLib.downcall(
            "synop_nn_sparse_conv3d_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_SPARSE_CONV3D_FORWARD = SynopNativeLib.downcall(
            "synop_nn_sparse_conv3d_forward",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_GRU_CELL_NEW = SynopNativeLib.downcall(
            "synop_nn_gru_cell_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_GRU_CELL_FREE = SynopNativeLib.downcall(
            "synop_nn_gru_cell_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_GRU_CELL_UNROLL = SynopNativeLib.downcall(
            "synop_nn_gru_cell_unroll",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_LSTM_CELL_NEW = SynopNativeLib.downcall(
            "synop_nn_lstm_cell_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_LSTM_CELL_FREE = SynopNativeLib.downcall(
            "synop_nn_lstm_cell_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_LSTM_CELL_UNROLL = SynopNativeLib.downcall(
            "synop_nn_lstm_cell_unroll",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));


    // =========================================================================
    // 7. Diffusion / Flow / Discrete Diffusion & Speculative Drafters
    // =========================================================================

    public static final MethodHandle SYNOP_NN_NOISE_FLOW_RECTIFIED_FLOW = SynopNativeLib.downcall(
            "synop_nn_noise_flow_rectified_flow",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.JAVA_FLOAT, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_NOISE_FLOW_DDIM_DEFAULT = SynopNativeLib.downcall(
            "synop_nn_noise_flow_ddim_default",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_NOISE_FLOW_FREE = SynopNativeLib.downcall(
            "synop_nn_noise_flow_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_NOISE_FLOW_TIMESTEPS = SynopNativeLib.downcall(
            "synop_nn_noise_flow_timesteps",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_NOISE_FLOW_ADD_NOISE = SynopNativeLib.downcall(
            "synop_nn_noise_flow_add_noise",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_NOISE_FLOW_STEP = SynopNativeLib.downcall(
            "synop_nn_noise_flow_step",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_NOISE_FLOW_SAMPLE_LOGIT_NORMAL = SynopNativeLib.downcall(
            "synop_nn_noise_flow_sample_logit_normal",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG));

    public static final MethodHandle SYNOP_NN_NOISE_FLOW_SINUSOIDAL_EMBEDDING = SynopNativeLib.downcall(
            "synop_nn_noise_flow_sinusoidal_embedding",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_DIT_BLOCK_NEW = SynopNativeLib.downcall(
            "synop_nn_dit_block_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_DIT_BLOCK_FREE = SynopNativeLib.downcall(
            "synop_nn_dit_block_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_DIT_BLOCK_FORWARD = SynopNativeLib.downcall(
            "synop_nn_dit_block_forward",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_DISCRETE_DIFFUSION_LLADA = SynopNativeLib.downcall(
            "synop_nn_discrete_diffusion_llada",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_DISCRETE_DIFFUSION_GEMMA = SynopNativeLib.downcall(
            "synop_nn_discrete_diffusion_gemma",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_DISCRETE_DIFFUSION_TIDAR = SynopNativeLib.downcall(
            "synop_nn_discrete_diffusion_tidar",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_DISCRETE_DIFFUSION_FREE = SynopNativeLib.downcall(
            "synop_nn_discrete_diffusion_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_DISCRETE_DIFFUSION_CORRUPT = SynopNativeLib.downcall(
            "synop_nn_discrete_diffusion_corrupt",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_DISCRETE_DIFFUSION_ELBO_LOSS = SynopNativeLib.downcall(
            "synop_nn_discrete_diffusion_elbo_loss",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_DRAFTER_MTP_CHAIN_NEW = SynopNativeLib.downcall(
            "synop_nn_drafter_mtp_chain_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_DRAFTER_DFLASH_NEW = SynopNativeLib.downcall(
            "synop_nn_drafter_dflash_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_DRAFTER_DSPARK_NEW = SynopNativeLib.downcall(
            "synop_nn_drafter_dspark_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_DRAFTER_FREE = SynopNativeLib.downcall(
            "synop_nn_drafter_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_DRAFTER_PROPOSE = SynopNativeLib.downcall(
            "synop_nn_drafter_propose",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_DRAFTER_MTP_TRAINING_LOSS = SynopNativeLib.downcall(
            "synop_nn_drafter_mtp_training_loss",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_MTP_DEPTH_HEAD_NEW = SynopNativeLib.downcall(
            "synop_nn_mtp_depth_head_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_MTP_DEPTH_HEAD_FREE = SynopNativeLib.downcall(
            "synop_nn_mtp_depth_head_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_MTP_DEPTH_HEAD_STEP = SynopNativeLib.downcall(
            "synop_nn_mtp_depth_head_step",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_VERIFY_SCHEDULER_NEW = SynopNativeLib.downcall(
            "synop_nn_verify_scheduler_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_VERIFY_SCHEDULER_FREE = SynopNativeLib.downcall(
            "synop_nn_verify_scheduler_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_VERIFY_SCHEDULER_SHOULD_STOP = SynopNativeLib.downcall(
            "synop_nn_verify_scheduler_should_stop",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_VERIFY_SCHEDULER_CHOOSE_LEN = SynopNativeLib.downcall(
            "synop_nn_verify_scheduler_choose_len",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));


    // =========================================================================
    // 8. Graph Neural Networks (GNN)
    // =========================================================================

    public static final MethodHandle SYNOP_NN_GRAPH_BATCH_NEW = SynopNativeLib.downcall(
            "synop_nn_graph_batch_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_GRAPH_BATCH_FREE = SynopNativeLib.downcall(
            "synop_nn_graph_batch_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_GRAPH_BATCH_COUNTS = SynopNativeLib.downcall(
            "synop_nn_graph_batch_counts",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_GRAPH_BATCH_SET_EDGE_ATTR = SynopNativeLib.downcall(
            "synop_nn_graph_batch_set_edge_attr",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_GRAPH_BATCH_SET_EDGE_TYPE = SynopNativeLib.downcall(
            "synop_nn_graph_batch_set_edge_type",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG));

    public static final MethodHandle SYNOP_NN_GCN_CONV_NEW = SynopNativeLib.downcall(
            "synop_nn_gcn_conv_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_GCN_CONV_FREE = SynopNativeLib.downcall(
            "synop_nn_gcn_conv_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_GCN_CONV_FORWARD = SynopNativeLib.downcall(
            "synop_nn_gcn_conv_forward",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_GRAPH_GATV2_NEW = SynopNativeLib.downcall(
            "synop_nn_graph_gatv2_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_GRAPH_SAGE_NEW = SynopNativeLib.downcall(
            "synop_nn_graph_sage_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_GRAPH_GIN_NEW = SynopNativeLib.downcall(
            "synop_nn_graph_gin_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_GRAPH_MPNN_EDGE_NEW = SynopNativeLib.downcall(
            "synop_nn_graph_mpnn_edge_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_GRAPH_RGCN_NEW = SynopNativeLib.downcall(
            "synop_nn_graph_rgcn_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_GRAPH_GLOBAL_POOL_NEW = SynopNativeLib.downcall(
            "synop_nn_graph_global_pool_new",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_GRAPH_GPS_BLOCK_NEW = SynopNativeLib.downcall(
            "synop_nn_graph_gps_block_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_GRAPH_LAYER_FREE = SynopNativeLib.downcall(
            "synop_nn_graph_layer_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_GRAPH_LAYER_FORWARD = SynopNativeLib.downcall(
            "synop_nn_graph_layer_forward",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));


    // =========================================================================
    // 9. Neuromorphic SNN (LIF, PLIF, ALIF, AELIF, Izhikevich, Spikformer, BitPacked, e-prop, STDP)
    // =========================================================================

    public static final MethodHandle SYNOP_NN_LIF_NEW = SynopNativeLib.downcall(
            "synop_nn_lif_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_LIF_FREE = SynopNativeLib.downcall(
            "synop_nn_lif_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_LIF_STEP = SynopNativeLib.downcall(
            "synop_nn_lif_step",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_PLIF_NEW = SynopNativeLib.downcall(
            "synop_nn_plif_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_PLIF_FREE = SynopNativeLib.downcall(
            "synop_nn_plif_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_PLIF_STEP = SynopNativeLib.downcall(
            "synop_nn_plif_step",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_PLIF_EFFECTIVE_BETAS = SynopNativeLib.downcall(
            "synop_nn_plif_effective_betas",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_ALIF_NEW = SynopNativeLib.downcall(
            "synop_nn_alif_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_ALIF_FREE = SynopNativeLib.downcall(
            "synop_nn_alif_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_ALIF_STEP = SynopNativeLib.downcall(
            "synop_nn_alif_step",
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

    public static final MethodHandle SYNOP_NN_AELIF_NEW = SynopNativeLib.downcall(
            "synop_nn_aelif_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_AELIF_FREE = SynopNativeLib.downcall(
            "synop_nn_aelif_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_AELIF_STEP = SynopNativeLib.downcall(
            "synop_nn_aelif_step",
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

    public static final MethodHandle SYNOP_NN_AELIF_BLOCK_NEW = SynopNativeLib.downcall(
            "synop_nn_aelif_block_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_AELIF_BLOCK_FREE = SynopNativeLib.downcall(
            "synop_nn_aelif_block_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_AELIF_BLOCK_FORWARD = SynopNativeLib.downcall(
            "synop_nn_aelif_block_forward",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_IZHIKEVICH_NEW = SynopNativeLib.downcall(
            "synop_nn_izhikevich_new",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_IZHIKEVICH_FREE = SynopNativeLib.downcall(
            "synop_nn_izhikevich_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_IZHIKEVICH_INIT_STATE = SynopNativeLib.downcall(
            "synop_nn_izhikevich_init_state",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_IZHIKEVICH_STEP = SynopNativeLib.downcall(
            "synop_nn_izhikevich_step",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_SPIKFORMER_NEW = SynopNativeLib.downcall(
            "synop_nn_spikformer_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_SPIKFORMER_FREE = SynopNativeLib.downcall(
            "synop_nn_spikformer_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_SPIKFORMER_FORWARD = SynopNativeLib.downcall(
            "synop_nn_spikformer_forward",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_BITPACKED_LINEAR_NEW = SynopNativeLib.downcall(
            "synop_nn_bitpacked_linear_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_BITPACKED_LINEAR_FREE = SynopNativeLib.downcall(
            "synop_nn_bitpacked_linear_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_BITPACKED_LINEAR_FORWARD = SynopNativeLib.downcall(
            "synop_nn_bitpacked_linear_forward",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_EPROP_LINEAR_NEW = SynopNativeLib.downcall(
            "synop_nn_eprop_linear_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_EPROP_LINEAR_FREE = SynopNativeLib.downcall(
            "synop_nn_eprop_linear_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_EPROP_LINEAR_STEP = SynopNativeLib.downcall(
            "synop_nn_eprop_linear_step",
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

    public static final MethodHandle SYNOP_NN_STDP_SYNAPSE_NEW = SynopNativeLib.downcall(
            "synop_nn_stdp_synapse_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_STDP_SYNAPSE_FREE = SynopNativeLib.downcall(
            "synop_nn_stdp_synapse_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_STDP_SYNAPSE_UPDATE = SynopNativeLib.downcall(
            "synop_nn_stdp_synapse_update",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG));

    public static final MethodHandle SYNOP_NN_STDP_SYNAPSE_COPY_WEIGHT = SynopNativeLib.downcall(
            "synop_nn_stdp_synapse_copy_weight",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));


    // =========================================================================
    // 10. Embodied World Models & TensorDataset / DataLoader
    // =========================================================================

    public static final MethodHandle SYNOP_NN_ACTION_DYNAMICS_NEW = SynopNativeLib.downcall(
            "synop_nn_action_dynamics_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_ACTION_DYNAMICS_FREE = SynopNativeLib.downcall(
            "synop_nn_action_dynamics_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_ACTION_DYNAMICS_STEP = SynopNativeLib.downcall(
            "synop_nn_action_dynamics_step",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_ACTION_HEAD_NEW = SynopNativeLib.downcall(
            "synop_nn_action_head_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_ACTION_HEAD_FREE = SynopNativeLib.downcall(
            "synop_nn_action_head_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_ACTION_HEAD_FORWARD = SynopNativeLib.downcall(
            "synop_nn_action_head_forward",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_TENSOR_DATASET_NEW = SynopNativeLib.downcall(
            "synop_nn_tensor_dataset_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_TENSOR_DATASET_FREE = SynopNativeLib.downcall(
            "synop_nn_tensor_dataset_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_TENSOR_DATASET_LEN = SynopNativeLib.downcall(
            "synop_nn_tensor_dataset_len",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_TENSOR_DATASET_GET = SynopNativeLib.downcall(
            "synop_nn_tensor_dataset_get",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_DATA_LOADER_NEW = SynopNativeLib.downcall(
            "synop_nn_data_loader_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_DATA_LOADER_FREE = SynopNativeLib.downcall(
            "synop_nn_data_loader_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_DATA_LOADER_COUNT_BATCHES = SynopNativeLib.downcall(
            "synop_nn_data_loader_count_batches",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_DATA_LOADER_COLLECT_BATCH = SynopNativeLib.downcall(
            "synop_nn_data_loader_collect_batch",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));


    // =========================================================================
    // 11. Complete 188-Symbol Catalog
    // =========================================================================

    public static final MethodHandle SYNOP_NN_CATALOG = SynopNativeLib.downcall(
            "synop_nn_catalog",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS));

    // =========================================================================
    // 12. Generalized Spatial, Multimodal Generation & 3D Geometric/Bio Attention
    // =========================================================================

    public static final MethodHandle SYNOP_NN_SWIN_WINDOW_ATTN_NEW = SynopNativeLib.downcall(
            "synop_nn_swin_window_attn_new",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.JAVA_LONG, ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG, ValueLayout.JAVA_LONG, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_NN_SWIN_WINDOW_ATTN_FREE = SynopNativeLib.downcall(
            "synop_nn_swin_window_attn_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_NN_SWIN_WINDOW_ATTN_FORWARD = SynopNativeLib.downcall(
            "synop_nn_swin_window_attn_forward",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_AXIAL_ATTN_NEW = SynopNativeLib.downcall(
            "synop_nn_axial_attn_new",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.JAVA_LONG, ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_BOOLEAN, ValueLayout.JAVA_BOOLEAN, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_NN_AXIAL_ATTN_FREE = SynopNativeLib.downcall(
            "synop_nn_axial_attn_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_NN_AXIAL_ATTN_FORWARD_2D = SynopNativeLib.downcall(
            "synop_nn_axial_attn_forward_2d",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_NN_AXIAL_ATTN_FORWARD_3D = SynopNativeLib.downcall(
            "synop_nn_axial_attn_forward_3d",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_MMDIT_BLOCK_NEW = SynopNativeLib.downcall(
            "synop_nn_mmdit_block_new",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.JAVA_LONG, ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG, ValueLayout.JAVA_LONG, ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.JAVA_LONG, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_NN_MMDIT_BLOCK_FREE = SynopNativeLib.downcall(
            "synop_nn_mmdit_block_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_NN_MMDIT_BLOCK_FORWARD = SynopNativeLib.downcall(
            "synop_nn_mmdit_block_forward",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_AUDIOVISUAL_SYNC_NEW = SynopNativeLib.downcall(
            "synop_nn_audiovisual_sync_new",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.JAVA_LONG, ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_NN_AUDIOVISUAL_SYNC_FREE = SynopNativeLib.downcall(
            "synop_nn_audiovisual_sync_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_NN_AUDIOVISUAL_SYNC_FORWARD = SynopNativeLib.downcall(
            "synop_nn_audiovisual_sync_forward",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_CAUSAL_CONV3D_NEW = SynopNativeLib.downcall(
            "synop_nn_causal_conv3d_new",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.JAVA_LONG, ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG, ValueLayout.JAVA_LONG, ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG, ValueLayout.JAVA_LONG, ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG, ValueLayout.JAVA_LONG, ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.JAVA_LONG, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_NN_CAUSAL_CONV3D_FREE = SynopNativeLib.downcall(
            "synop_nn_causal_conv3d_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_NN_CAUSAL_CONV3D_FORWARD = SynopNativeLib.downcall(
            "synop_nn_causal_conv3d_forward",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_CONV_TRANSPOSE1D_NEW = SynopNativeLib.downcall(
            "synop_nn_conv_transpose1d_new",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.JAVA_LONG, ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG, ValueLayout.JAVA_LONG, ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG, ValueLayout.JAVA_BOOLEAN, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_NN_CONV_TRANSPOSE1D_FREE = SynopNativeLib.downcall(
            "synop_nn_conv_transpose1d_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_NN_CONV_TRANSPOSE1D_FORWARD = SynopNativeLib.downcall(
            "synop_nn_conv_transpose1d_forward",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_SNAKE_ACTIVATION_NEW = SynopNativeLib.downcall(
            "synop_nn_snake_activation_new",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_NN_SNAKE_ACTIVATION_FREE = SynopNativeLib.downcall(
            "synop_nn_snake_activation_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_NN_SNAKE_ACTIVATION_FORWARD = SynopNativeLib.downcall(
            "synop_nn_snake_activation_forward",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_TRIANGLE_ATTN_NEW = SynopNativeLib.downcall(
            "synop_nn_triangle_attn_new",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.JAVA_LONG, ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG, ValueLayout.JAVA_BOOLEAN, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_NN_TRIANGLE_ATTN_FREE = SynopNativeLib.downcall(
            "synop_nn_triangle_attn_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_NN_TRIANGLE_ATTN_FORWARD = SynopNativeLib.downcall(
            "synop_nn_triangle_attn_forward",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_TRIANGLE_MULT_NEW = SynopNativeLib.downcall(
            "synop_nn_triangle_mult_new",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.JAVA_LONG, ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_BOOLEAN, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_NN_TRIANGLE_MULT_FREE = SynopNativeLib.downcall(
            "synop_nn_triangle_mult_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_NN_TRIANGLE_MULT_FORWARD = SynopNativeLib.downcall(
            "synop_nn_triangle_mult_forward",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NN_IPA_NEW = SynopNativeLib.downcall(
            "synop_nn_ipa_new",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.JAVA_LONG, ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG, ValueLayout.JAVA_LONG, ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_NN_IPA_FREE = SynopNativeLib.downcall(
            "synop_nn_ipa_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_NN_IPA_FORWARD = SynopNativeLib.downcall(
            "synop_nn_ipa_forward",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    // =========================================================================
    // 13. NAVER DLoop Confidence-Gated Speculative Drafting (1 function)
    // =========================================================================

    public static final MethodHandle SYNOP_NN_DLOOP_STAGE_CONFIDENCE = SynopNativeLib.downcall(
            "synop_nn_dloop_stage_confidence",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS));

    // =========================================================================
    // 14. Looped Diffusion & Real-Time Chunking (RTC) Stitching (2 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_RTC_BLEND_PREFIX_INPAINT = SynopNativeLib.downcall(
            "synop_rtc_blend_prefix_inpaint",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG));

    public static final MethodHandle SYNOP_LATENT_CYCLE_SHIFT_FRAMES = SynopNativeLib.downcall(
            "synop_latent_cycle_shift_frames",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_BYTE,
                    ValueLayout.ADDRESS));

}
