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
 * {@code cpp/include/synop/synop_c_graph.h} (5 C99 POD structs, 83 functions).
 */
public final class NativeGraph {
    private NativeGraph() {}

    // =========================================================================
    // C99 POD Struct Layouts (5/5 verified against SYNOP_STATIC_ASSERT in synop_c_graph.h)
    // =========================================================================

    /** {@code SynopPassReport}: 24 bytes, align 4. */
    public static final StructLayout PASS_REPORT_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_INT.withName("orig_live_ops"),
            ValueLayout.JAVA_INT.withName("dce_removed"),
            ValueLayout.JAVA_INT.withName("cse_deduped"),
            ValueLayout.JAVA_INT.withName("fused_add_rmsnorm"),
            ValueLayout.JAVA_INT.withName("fused_bias_act"),
            ValueLayout.JAVA_INT.withName("opt_live_ops")
    );

    public static final VarHandle VH_PASS_ORIG_LIVE_OPS =
            PASS_REPORT_LAYOUT.varHandle(PathElement.groupElement("orig_live_ops"));
    public static final VarHandle VH_PASS_DCE_REMOVED =
            PASS_REPORT_LAYOUT.varHandle(PathElement.groupElement("dce_removed"));
    public static final VarHandle VH_PASS_CSE_DEDUPED =
            PASS_REPORT_LAYOUT.varHandle(PathElement.groupElement("cse_deduped"));
    public static final VarHandle VH_PASS_FUSED_ADD_RMSNORM =
            PASS_REPORT_LAYOUT.varHandle(PathElement.groupElement("fused_add_rmsnorm"));
    public static final VarHandle VH_PASS_FUSED_BIAS_ACT =
            PASS_REPORT_LAYOUT.varHandle(PathElement.groupElement("fused_bias_act"));
    public static final VarHandle VH_PASS_OPT_LIVE_OPS =
            PASS_REPORT_LAYOUT.varHandle(PathElement.groupElement("opt_live_ops"));

    /** {@code SynopGeneralFusionReport}: 20 bytes, align 4. */
    public static final StructLayout GENERAL_FUSION_REPORT_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_INT.withName("regions_created"),
            ValueLayout.JAVA_INT.withName("nodes_absorbed"),
            ValueLayout.JAVA_INT.withName("elementwise_regions"),
            ValueLayout.JAVA_INT.withName("rmsnorm_fused_regions"),
            ValueLayout.JAVA_INT.withName("fma_rewrites")
    );

    public static final VarHandle VH_GFUSION_REGIONS_CREATED =
            GENERAL_FUSION_REPORT_LAYOUT.varHandle(PathElement.groupElement("regions_created"));
    public static final VarHandle VH_GFUSION_NODES_ABSORBED =
            GENERAL_FUSION_REPORT_LAYOUT.varHandle(PathElement.groupElement("nodes_absorbed"));
    public static final VarHandle VH_GFUSION_ELEMENTWISE_REGIONS =
            GENERAL_FUSION_REPORT_LAYOUT.varHandle(PathElement.groupElement("elementwise_regions"));
    public static final VarHandle VH_GFUSION_RMSNORM_FUSED_REGIONS =
            GENERAL_FUSION_REPORT_LAYOUT.varHandle(PathElement.groupElement("rmsnorm_fused_regions"));
    public static final VarHandle VH_GFUSION_FMA_REWRITES =
            GENERAL_FUSION_REPORT_LAYOUT.varHandle(PathElement.groupElement("fma_rewrites"));

    /** {@code SynopSymBinding}: 16 bytes, align 8. */
    public static final StructLayout SYM_BINDING_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_INT.withName("var_id"),
            MemoryLayout.paddingLayout(4),
            ValueLayout.JAVA_LONG.withName("value")
    );

    public static final VarHandle VH_SYM_BINDING_VAR_ID =
            SYM_BINDING_LAYOUT.varHandle(PathElement.groupElement("var_id"));
    public static final VarHandle VH_SYM_BINDING_VALUE =
            SYM_BINDING_LAYOUT.varHandle(PathElement.groupElement("value"));

    /** {@code SynopSymBounds}: 16 bytes, align 8. */
    public static final StructLayout SYM_BOUNDS_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_LONG.withName("min_val"),
            ValueLayout.JAVA_LONG.withName("max_val")
    );

    public static final VarHandle VH_SYM_BOUNDS_MIN_VAL =
            SYM_BOUNDS_LAYOUT.varHandle(PathElement.groupElement("min_val"));
    public static final VarHandle VH_SYM_BOUNDS_MAX_VAL =
            SYM_BOUNDS_LAYOUT.varHandle(PathElement.groupElement("max_val"));

    /** {@code SynopGraphCompilerCatalog}: 128 bytes, align 4. */
    public static final StructLayout GRAPH_COMPILER_CATALOG_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_INT.withName("pub_use_symbol_count"),
            ValueLayout.JAVA_INT.withName("cached_cpu_jit_kernels"),
            ValueLayout.JAVA_INT.withName("codegen_target_count"),
            ValueLayout.JAVA_INT.withName("attention_mask_count"),
            ValueLayout.JAVA_INT.withName("jit_tier_count"),
            ValueLayout.JAVA_BYTE.withName("host_supports_native_jit"),
            ValueLayout.JAVA_BYTE.withName("cuda_supports_graph_capture"),
            MemoryLayout.paddingLayout(2),
            MemoryLayout.sequenceLayout(48, ValueLayout.JAVA_BYTE).withName("cpu_backend_name"),
            MemoryLayout.sequenceLayout(56, ValueLayout.JAVA_BYTE).withName("cuda_backend_name")
    );

    public static final VarHandle VH_CAT_PUB_USE_SYMBOL_COUNT =
            GRAPH_COMPILER_CATALOG_LAYOUT.varHandle(PathElement.groupElement("pub_use_symbol_count"));
    public static final VarHandle VH_CAT_CACHED_CPU_JIT_KERNELS =
            GRAPH_COMPILER_CATALOG_LAYOUT.varHandle(PathElement.groupElement("cached_cpu_jit_kernels"));
    public static final VarHandle VH_CAT_CODEGEN_TARGET_COUNT =
            GRAPH_COMPILER_CATALOG_LAYOUT.varHandle(PathElement.groupElement("codegen_target_count"));
    public static final VarHandle VH_CAT_ATTENTION_MASK_COUNT =
            GRAPH_COMPILER_CATALOG_LAYOUT.varHandle(PathElement.groupElement("attention_mask_count"));
    public static final VarHandle VH_CAT_JIT_TIER_COUNT =
            GRAPH_COMPILER_CATALOG_LAYOUT.varHandle(PathElement.groupElement("jit_tier_count"));
    public static final VarHandle VH_CAT_HOST_SUPPORTS_NATIVE_JIT =
            GRAPH_COMPILER_CATALOG_LAYOUT.varHandle(PathElement.groupElement("host_supports_native_jit"));
    public static final VarHandle VH_CAT_CUDA_SUPPORTS_GRAPH_CAPTURE =
            GRAPH_COMPILER_CATALOG_LAYOUT.varHandle(PathElement.groupElement("cuda_supports_graph_capture"));
    public static final long OFF_CAT_CPU_BACKEND_NAME =
            GRAPH_COMPILER_CATALOG_LAYOUT.byteOffset(PathElement.groupElement("cpu_backend_name"));
    public static final long OFF_CAT_CUDA_BACKEND_NAME =
            GRAPH_COMPILER_CATALOG_LAYOUT.byteOffset(PathElement.groupElement("cuda_backend_name"));

    // =========================================================================
    // Reusable Function Descriptors
    // =========================================================================

    private static final FunctionDescriptor HANDLE_OUT_DESC =
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS);

    private static final FunctionDescriptor HANDLE_FREE_DESC =
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS);

    private static final FunctionDescriptor HANDLE_QUERY_OUT_DESC =
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS);

    private static final FunctionDescriptor BINARY_ID_DESC = FunctionDescriptor.of(
            ValueLayout.JAVA_INT,
            ValueLayout.ADDRESS,
            ValueLayout.JAVA_INT,
            ValueLayout.JAVA_INT,
            ValueLayout.ADDRESS);

    private static final FunctionDescriptor UNARY_ID_DESC = FunctionDescriptor.of(
            ValueLayout.JAVA_INT,
            ValueLayout.ADDRESS,
            ValueLayout.JAVA_INT,
            ValueLayout.ADDRESS);

    private static final FunctionDescriptor SCALE_ID_DESC = FunctionDescriptor.of(
            ValueLayout.JAVA_INT,
            ValueLayout.ADDRESS,
            ValueLayout.JAVA_INT,
            ValueLayout.JAVA_FLOAT,
            ValueLayout.ADDRESS);

    private static final FunctionDescriptor MATMUL_ID_DESC = FunctionDescriptor.of(
            ValueLayout.JAVA_INT,
            ValueLayout.ADDRESS,
            ValueLayout.JAVA_INT,
            ValueLayout.JAVA_INT,
            ValueLayout.JAVA_BOOLEAN,
            ValueLayout.ADDRESS);

    private static final FunctionDescriptor INPUT_DESC = FunctionDescriptor.of(
            ValueLayout.JAVA_INT,
            ValueLayout.ADDRESS,
            ValueLayout.ADDRESS,
            ValueLayout.JAVA_LONG,
            ValueLayout.ADDRESS,
            ValueLayout.ADDRESS);

    // =========================================================================
    // 1. GraphBuilder (14 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_GRAPH_BUILDER_NEW =
            SynopNativeLib.downcall("synop_graph_builder_new", HANDLE_OUT_DESC);

    public static final MethodHandle SYNOP_GRAPH_BUILDER_FREE =
            SynopNativeLib.downcall("synop_graph_builder_free", HANDLE_FREE_DESC);

    public static final MethodHandle SYNOP_GRAPH_BUILDER_INPUT =
            SynopNativeLib.downcall("synop_graph_builder_input", INPUT_DESC);

    public static final MethodHandle SYNOP_GRAPH_BUILDER_PARAM = SynopNativeLib.downcall(
            "synop_graph_builder_param",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_GRAPH_BUILDER_ADD =
            SynopNativeLib.downcall("synop_graph_builder_add", BINARY_ID_DESC);

    public static final MethodHandle SYNOP_GRAPH_BUILDER_SUB =
            SynopNativeLib.downcall("synop_graph_builder_sub", BINARY_ID_DESC);

    public static final MethodHandle SYNOP_GRAPH_BUILDER_MUL =
            SynopNativeLib.downcall("synop_graph_builder_mul", BINARY_ID_DESC);

    public static final MethodHandle SYNOP_GRAPH_BUILDER_SCALE =
            SynopNativeLib.downcall("synop_graph_builder_scale", SCALE_ID_DESC);

    public static final MethodHandle SYNOP_GRAPH_BUILDER_MATMUL =
            SynopNativeLib.downcall("synop_graph_builder_matmul", MATMUL_ID_DESC);

    public static final MethodHandle SYNOP_GRAPH_BUILDER_ACTIVATION = SynopNativeLib.downcall(
            "synop_graph_builder_activation",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_GRAPH_BUILDER_RMSNORM = SynopNativeLib.downcall(
            "synop_graph_builder_rmsnorm",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_GRAPH_BUILDER_SWIGLU =
            SynopNativeLib.downcall("synop_graph_builder_swiglu", BINARY_ID_DESC);

    public static final MethodHandle SYNOP_GRAPH_BUILDER_SET_OUTPUTS = SynopNativeLib.downcall(
            "synop_graph_builder_set_outputs",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG));

    public static final MethodHandle SYNOP_GRAPH_BUILDER_BUILD =
            SynopNativeLib.downcall("synop_graph_builder_build", HANDLE_QUERY_OUT_DESC);

    // =========================================================================
    // 2. IrGraph Introspection, Compiler Passes & AOT Container (12 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_IR_GRAPH_FREE =
            SynopNativeLib.downcall("synop_ir_graph_free", HANDLE_FREE_DESC);

    public static final MethodHandle SYNOP_IR_GRAPH_NUM_NODES =
            SynopNativeLib.downcall("synop_ir_graph_num_nodes", HANDLE_QUERY_OUT_DESC);

    public static final MethodHandle SYNOP_IR_GRAPH_NUM_VALUES =
            SynopNativeLib.downcall("synop_ir_graph_num_values", HANDLE_QUERY_OUT_DESC);

    public static final MethodHandle SYNOP_IR_GRAPH_LIVE_COMPUTE_OPS =
            SynopNativeLib.downcall("synop_ir_graph_live_compute_ops", HANDLE_QUERY_OUT_DESC);

    public static final MethodHandle SYNOP_IR_GRAPH_VERIFY_ALIAS_HAZARD_FREE =
            SynopNativeLib.downcall("synop_ir_graph_verify_alias_hazard_free", HANDLE_QUERY_OUT_DESC);

    public static final MethodHandle SYNOP_IR_GRAPH_OPTIMIZE =
            SynopNativeLib.downcall("synop_ir_graph_optimize", HANDLE_QUERY_OUT_DESC);

    public static final MethodHandle SYNOP_IR_GRAPH_CSE_PASS =
            SynopNativeLib.downcall("synop_ir_graph_cse_pass", HANDLE_QUERY_OUT_DESC);

    public static final MethodHandle SYNOP_IR_GRAPH_DCE_PASS =
            SynopNativeLib.downcall("synop_ir_graph_dce_pass", HANDLE_QUERY_OUT_DESC);

    public static final MethodHandle SYNOP_IR_GRAPH_FUSION_PASS = SynopNativeLib.downcall(
            "synop_ir_graph_fusion_pass",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_IR_GRAPH_GENERAL_FUSION_PASS =
            SynopNativeLib.downcall("synop_ir_graph_general_fusion_pass", HANDLE_QUERY_OUT_DESC);

    public static final MethodHandle SYNOP_IR_GRAPH_SAVE_AOT_BYTES = SynopNativeLib.downcall(
            "synop_ir_graph_save_aot_bytes",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_IR_GRAPH_LOAD_AOT_BYTES = SynopNativeLib.downcall(
            "synop_ir_graph_load_aot_bytes",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    // =========================================================================
    // 3. GraphExecutor (8 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_GRAPH_EXECUTOR_COMPILE = SynopNativeLib.downcall(
            "synop_graph_executor_compile",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_GRAPH_EXECUTOR_FREE =
            SynopNativeLib.downcall("synop_graph_executor_free", HANDLE_FREE_DESC);

    public static final MethodHandle SYNOP_GRAPH_EXECUTOR_LIVE_KERNEL_COUNT =
            SynopNativeLib.downcall("synop_graph_executor_live_kernel_count", HANDLE_QUERY_OUT_DESC);

    public static final MethodHandle SYNOP_GRAPH_EXECUTOR_JIT_KERNEL_COUNT =
            SynopNativeLib.downcall("synop_graph_executor_jit_kernel_count", HANDLE_QUERY_OUT_DESC);

    public static final MethodHandle SYNOP_GRAPH_EXECUTOR_SET_INPUT_F32 = SynopNativeLib.downcall(
            "synop_graph_executor_set_input_f32",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG));

    public static final MethodHandle SYNOP_GRAPH_EXECUTOR_EXECUTE =
            SynopNativeLib.downcall("synop_graph_executor_execute", HANDLE_OUT_DESC);

    public static final MethodHandle SYNOP_GRAPH_EXECUTOR_READ_OUTPUT_F32 = SynopNativeLib.downcall(
            "synop_graph_executor_read_output_f32",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_GRAPH_EXECUTOR_OUTPUT_TENSOR =
            SynopNativeLib.downcall("synop_graph_executor_output_tensor", UNARY_ID_DESC);

    // =========================================================================
    // 4. Dynamic GraphTracer (13 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_GRAPH_TRACER_NEW =
            SynopNativeLib.downcall("synop_graph_tracer_new", HANDLE_OUT_DESC);

    public static final MethodHandle SYNOP_GRAPH_TRACER_FREE =
            SynopNativeLib.downcall("synop_graph_tracer_free", HANDLE_FREE_DESC);

    public static final MethodHandle SYNOP_GRAPH_TRACER_INPUT =
            SynopNativeLib.downcall("synop_graph_tracer_input", INPUT_DESC);

    public static final MethodHandle SYNOP_GRAPH_TRACER_ADD =
            SynopNativeLib.downcall("synop_graph_tracer_add", BINARY_ID_DESC);

    public static final MethodHandle SYNOP_GRAPH_TRACER_SUB =
            SynopNativeLib.downcall("synop_graph_tracer_sub", BINARY_ID_DESC);

    public static final MethodHandle SYNOP_GRAPH_TRACER_MUL =
            SynopNativeLib.downcall("synop_graph_tracer_mul", BINARY_ID_DESC);

    public static final MethodHandle SYNOP_GRAPH_TRACER_SCALE =
            SynopNativeLib.downcall("synop_graph_tracer_scale", SCALE_ID_DESC);

    public static final MethodHandle SYNOP_GRAPH_TRACER_RELU =
            SynopNativeLib.downcall("synop_graph_tracer_relu", UNARY_ID_DESC);

    public static final MethodHandle SYNOP_GRAPH_TRACER_GELU =
            SynopNativeLib.downcall("synop_graph_tracer_gelu", UNARY_ID_DESC);

    public static final MethodHandle SYNOP_GRAPH_TRACER_SILU =
            SynopNativeLib.downcall("synop_graph_tracer_silu", UNARY_ID_DESC);

    public static final MethodHandle SYNOP_GRAPH_TRACER_MATMUL =
            SynopNativeLib.downcall("synop_graph_tracer_matmul", MATMUL_ID_DESC);

    public static final MethodHandle SYNOP_GRAPH_TRACER_SWIGLU =
            SynopNativeLib.downcall("synop_graph_tracer_swiglu", BINARY_ID_DESC);

    public static final MethodHandle SYNOP_GRAPH_TRACER_FINISH = SynopNativeLib.downcall(
            "synop_graph_tracer_finish",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    // =========================================================================
    // 5. Static Liveness MemoryPlan (5 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_MEMORY_PLAN_FROM_GRAPH =
            SynopNativeLib.downcall("synop_memory_plan_from_graph", HANDLE_QUERY_OUT_DESC);

    public static final MethodHandle SYNOP_MEMORY_PLAN_FREE =
            SynopNativeLib.downcall("synop_memory_plan_free", HANDLE_FREE_DESC);

    public static final MethodHandle SYNOP_MEMORY_PLAN_SLOT_COUNT =
            SynopNativeLib.downcall("synop_memory_plan_slot_count", HANDLE_QUERY_OUT_DESC);

    public static final MethodHandle SYNOP_MEMORY_PLAN_NAIVE_BYTES =
            SynopNativeLib.downcall("synop_memory_plan_naive_bytes", HANDLE_QUERY_OUT_DESC);

    public static final MethodHandle SYNOP_MEMORY_PLAN_PLANNED_BYTES =
            SynopNativeLib.downcall("synop_memory_plan_planned_bytes", HANDLE_QUERY_OUT_DESC);

    // =========================================================================
    // 6. PointsToAliasDb (4 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_ALIAS_DB_ANALYZE = SynopNativeLib.downcall(
            "synop_alias_db_analyze",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_ALIAS_DB_FREE =
            SynopNativeLib.downcall("synop_alias_db_free", HANDLE_FREE_DESC);

    public static final MethodHandle SYNOP_ALIAS_DB_VERIFY_HAZARD_FREE =
            SynopNativeLib.downcall("synop_alias_db_verify_hazard_free", HANDLE_QUERY_OUT_DESC);

    public static final MethodHandle SYNOP_ALIAS_DB_HAZARD_COUNT =
            SynopNativeLib.downcall("synop_alias_db_hazard_count", HANDLE_QUERY_OUT_DESC);

    // =========================================================================
    // 7. 7-Layer SymbolicGuardCache (7 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_GUARD_CACHE_NEW =
            SynopNativeLib.downcall("synop_guard_cache_new", HANDLE_OUT_DESC);

    public static final MethodHandle SYNOP_GUARD_CACHE_FREE =
            SynopNativeLib.downcall("synop_guard_cache_free", HANDLE_FREE_DESC);

    public static final MethodHandle SYNOP_GUARD_CACHE_HITS =
            SynopNativeLib.downcall("synop_guard_cache_hits", HANDLE_QUERY_OUT_DESC);

    public static final MethodHandle SYNOP_GUARD_CACHE_MISSES =
            SynopNativeLib.downcall("synop_guard_cache_misses", HANDLE_QUERY_OUT_DESC);

    public static final MethodHandle SYNOP_GUARD_CACHE_LEN =
            SynopNativeLib.downcall("synop_guard_cache_len", HANDLE_QUERY_OUT_DESC);

    public static final MethodHandle SYNOP_GUARD_CACHE_IS_EMPTY =
            SynopNativeLib.downcall("synop_guard_cache_is_empty", HANDLE_QUERY_OUT_DESC);

    public static final MethodHandle SYNOP_GUARD_CACHE_INVALIDATE_PRECISION_EPOCH = SynopNativeLib.downcall(
            "synop_guard_cache_invalidate_precision_epoch",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    // =========================================================================
    // 8. 4-Tier Adaptive TieredJitEngine (5 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_TIERED_JIT_NEW = SynopNativeLib.downcall(
            "synop_tiered_jit_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_TIERED_JIT_FREE =
            SynopNativeLib.downcall("synop_tiered_jit_free", HANDLE_FREE_DESC);

    public static final MethodHandle SYNOP_TIERED_JIT_CALL_COUNT =
            SynopNativeLib.downcall("synop_tiered_jit_call_count", HANDLE_QUERY_OUT_DESC);

    public static final MethodHandle SYNOP_TIERED_JIT_ARTIFACT_COUNT =
            SynopNativeLib.downcall("synop_tiered_jit_artifact_count", HANDLE_QUERY_OUT_DESC);

    public static final MethodHandle SYNOP_TIERED_JIT_RUN_F32 = SynopNativeLib.downcall(
            "synop_tiered_jit_run_f32",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    // =========================================================================
    // 9. Symbolic Shape Engine (SymEngine & SymExpr) (10 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_SYM_ENGINE_NEW =
            SynopNativeLib.downcall("synop_sym_engine_new", HANDLE_OUT_DESC);

    public static final MethodHandle SYNOP_SYM_ENGINE_FREE =
            SynopNativeLib.downcall("synop_sym_engine_free", HANDLE_FREE_DESC);

    public static final MethodHandle SYNOP_SYM_ENGINE_NEW_VAR = SynopNativeLib.downcall(
            "synop_sym_engine_new_var",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SYM_ENGINE_ADD_GE_CONSTRAINT = SynopNativeLib.downcall(
            "synop_sym_engine_add_ge_constraint",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG));

    public static final MethodHandle SYNOP_SYM_ENGINE_BOUNDS_OF = SynopNativeLib.downcall(
            "synop_sym_engine_bounds_of",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SYM_ENGINE_EVAL = SynopNativeLib.downcall(
            "synop_sym_engine_eval",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SYM_EXPR_CONSTANT = SynopNativeLib.downcall(
            "synop_sym_expr_constant",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SYM_EXPR_ADD = SynopNativeLib.downcall(
            "synop_sym_expr_add",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SYM_EXPR_MUL = SynopNativeLib.downcall(
            "synop_sym_expr_mul",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SYM_EXPR_FREE =
            SynopNativeLib.downcall("synop_sym_expr_free", HANDLE_FREE_DESC);

    // =========================================================================
    // 10. Reverse-Mode Autodiff, Native AVX2 Codegen, SPIR-V & Catalog (5 functions)
    // =========================================================================

    private static final FunctionDescriptor BACKWARD_GRAPH_DESC = FunctionDescriptor.of(
            ValueLayout.JAVA_INT,
            ValueLayout.ADDRESS,
            ValueLayout.JAVA_INT,
            ValueLayout.JAVA_INT,
            ValueLayout.JAVA_BOOLEAN,
            ValueLayout.ADDRESS);

    public static final MethodHandle SYNOP_GRAPH_BUILD_MSE_BACKWARD =
            SynopNativeLib.downcall("synop_graph_build_mse_backward", BACKWARD_GRAPH_DESC);

    public static final MethodHandle SYNOP_GRAPH_BUILD_CE_BACKWARD =
            SynopNativeLib.downcall("synop_graph_build_ce_backward", BACKWARD_GRAPH_DESC);

    public static final MethodHandle SYNOP_GRAPH_EMIT_X86_64_AVX2_ADD_KERNEL = SynopNativeLib.downcall(
            "synop_graph_emit_x86_64_avx2_add_kernel",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_GRAPH_VERIFY_SPIRV_BINARY = SynopNativeLib.downcall(
            "synop_graph_verify_spirv_binary",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_GRAPH_COMPILER_CATALOG =
            SynopNativeLib.downcall("synop_graph_compiler_catalog", HANDLE_OUT_DESC);

    // =========================================================================
    // Fixed-Width NUL-Terminated C String Helper
    // =========================================================================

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
