package rs.synop.nativeabi;

import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.MemoryLayout;
import java.lang.foreign.MemoryLayout.PathElement;
import java.lang.foreign.StructLayout;
import java.lang.foreign.ValueLayout;
import java.lang.invoke.MethodHandle;
import java.lang.invoke.VarHandle;

/**
 * Exact Panama FFM struct layout and downcall {@link MethodHandle} bindings for
 * {@code cpp/include/synop/synop_c_dist.h} (1 C99 POD struct, 50 functions).
 */
public final class NativeDist {
    private NativeDist() {}

    // =========================================================================
    // Placement Kind Constants (matching synop_c_dist.h)
    // =========================================================================

    public static final int SYNOP_PLACEMENT_SHARD = 0;
    public static final int SYNOP_PLACEMENT_REPLICATE = 1;
    public static final int SYNOP_PLACEMENT_PARTIAL = 2;

    // =========================================================================
    // C99 POD Struct Layout (1/1 verified against SYNOP_STATIC_ASSERT in synop_c_dist.h)
    // =========================================================================

    /** {@code SynopDistRuntimeCatalog}: 28 bytes, align 4. */
    public static final StructLayout DIST_RUNTIME_CATALOG_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_INT.withName("pub_use_symbol_count"),
            ValueLayout.JAVA_INT.withName("nccl_split_nocolor"),
            ValueLayout.JAVA_INT.withName("nccl_unique_id_bytes"),
            ValueLayout.JAVA_INT.withName("nccl_vtable_bytes"),
            ValueLayout.JAVA_INT.withName("reduce_op_count"),
            ValueLayout.JAVA_INT.withName("parallelism_mode_count"),
            ValueLayout.JAVA_BYTE.withName("nccl_available"),
            MemoryLayout.paddingLayout(3)
    );

    public static final VarHandle VH_CAT_PUB_USE_SYMBOL_COUNT =
            DIST_RUNTIME_CATALOG_LAYOUT.varHandle(PathElement.groupElement("pub_use_symbol_count"));
    public static final VarHandle VH_CAT_NCCL_SPLIT_NOCOLOR =
            DIST_RUNTIME_CATALOG_LAYOUT.varHandle(PathElement.groupElement("nccl_split_nocolor"));
    public static final VarHandle VH_CAT_NCCL_UNIQUE_ID_BYTES =
            DIST_RUNTIME_CATALOG_LAYOUT.varHandle(PathElement.groupElement("nccl_unique_id_bytes"));
    public static final VarHandle VH_CAT_NCCL_VTABLE_BYTES =
            DIST_RUNTIME_CATALOG_LAYOUT.varHandle(PathElement.groupElement("nccl_vtable_bytes"));
    public static final VarHandle VH_CAT_REDUCE_OP_COUNT =
            DIST_RUNTIME_CATALOG_LAYOUT.varHandle(PathElement.groupElement("reduce_op_count"));
    public static final VarHandle VH_CAT_PARALLELISM_MODE_COUNT =
            DIST_RUNTIME_CATALOG_LAYOUT.varHandle(PathElement.groupElement("parallelism_mode_count"));
    public static final VarHandle VH_CAT_NCCL_AVAILABLE =
            DIST_RUNTIME_CATALOG_LAYOUT.varHandle(PathElement.groupElement("nccl_available"));

    // =========================================================================
    // 1. N-D DeviceMesh (8 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_DIST_DEVICE_MESH_NEW = SynopNativeLib.downcall(
            "synop_dist_device_mesh_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_DIST_DEVICE_MESH_FREE = SynopNativeLib.downcall(
            "synop_dist_device_mesh_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_DIST_DEVICE_MESH_NDIM = SynopNativeLib.downcall(
            "synop_dist_device_mesh_ndim",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_DIST_DEVICE_MESH_WORLD_SIZE = SynopNativeLib.downcall(
            "synop_dist_device_mesh_world_size",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_DIST_DEVICE_MESH_DIM_SIZE = SynopNativeLib.downcall(
            "synop_dist_device_mesh_dim_size",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_DIST_DEVICE_MESH_COORD_OF = SynopNativeLib.downcall(
            "synop_dist_device_mesh_coord_of",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_DIST_DEVICE_MESH_GLOBAL_RANK_AT = SynopNativeLib.downcall(
            "synop_dist_device_mesh_global_rank_at",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_DIST_DEVICE_MESH_AXIS_GROUP_RANKS = SynopNativeLib.downcall(
            "synop_dist_device_mesh_axis_group_ranks",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    // =========================================================================
    // 2. Placement (6 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_DIST_PLACEMENT_SHARD = SynopNativeLib.downcall(
            "synop_dist_placement_shard",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_DIST_PLACEMENT_REPLICATE = SynopNativeLib.downcall(
            "synop_dist_placement_replicate",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_DIST_PLACEMENT_PARTIAL = SynopNativeLib.downcall(
            "synop_dist_placement_partial",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_DIST_PLACEMENT_FREE = SynopNativeLib.downcall(
            "synop_dist_placement_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_DIST_PLACEMENT_KIND = SynopNativeLib.downcall(
            "synop_dist_placement_kind",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_DIST_PLACEMENT_SHARD_DIM = SynopNativeLib.downcall(
            "synop_dist_placement_shard_dim",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    // =========================================================================
    // 3. DTensor (5 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_DIST_DISTRIBUTE_DTENSOR = SynopNativeLib.downcall(
            "synop_dist_distribute_dtensor",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_DIST_DTENSOR_FREE = SynopNativeLib.downcall(
            "synop_dist_dtensor_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_DIST_DTENSOR_LOCAL_BYTES_PER_RANK = SynopNativeLib.downcall(
            "synop_dist_dtensor_local_bytes_per_rank",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_DIST_DTENSOR_SHARD_COUNT = SynopNativeLib.downcall(
            "synop_dist_dtensor_shard_count",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_DIST_DTENSOR_LOCAL_SHARD_AT = SynopNativeLib.downcall(
            "synop_dist_dtensor_local_shard_at",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    // =========================================================================
    // 4. Tensor Parallelism (Colwise / Rowwise / TP MLP) (11 functions)
    // =========================================================================

    private static final FunctionDescriptor TP_LINEAR_FROM_WEIGHT_DESC = FunctionDescriptor.of(
            ValueLayout.JAVA_INT,
            ValueLayout.ADDRESS,
            ValueLayout.ADDRESS,
            ValueLayout.ADDRESS,
            ValueLayout.JAVA_LONG,
            ValueLayout.JAVA_INT,
            ValueLayout.JAVA_INT,
            ValueLayout.JAVA_BOOLEAN,
            ValueLayout.ADDRESS);

    private static final FunctionDescriptor TP_FORWARD_DESC = FunctionDescriptor.of(
            ValueLayout.JAVA_INT,
            ValueLayout.ADDRESS,
            ValueLayout.ADDRESS,
            ValueLayout.JAVA_LONG,
            ValueLayout.ADDRESS);

    public static final MethodHandle SYNOP_DIST_COLWISE_LINEAR_FROM_FULL_WEIGHT = SynopNativeLib.downcall(
            "synop_dist_colwise_linear_from_full_weight",
            TP_LINEAR_FROM_WEIGHT_DESC);

    public static final MethodHandle SYNOP_DIST_COLWISE_LINEAR_FREE = SynopNativeLib.downcall(
            "synop_dist_colwise_linear_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_DIST_COLWISE_LINEAR_OUT_FEATURES_LOCAL = SynopNativeLib.downcall(
            "synop_dist_colwise_linear_out_features_local",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_DIST_COLWISE_LINEAR_FORWARD = SynopNativeLib.downcall(
            "synop_dist_colwise_linear_forward",
            TP_FORWARD_DESC);

    public static final MethodHandle SYNOP_DIST_ROWWISE_LINEAR_FROM_FULL_WEIGHT = SynopNativeLib.downcall(
            "synop_dist_rowwise_linear_from_full_weight",
            TP_LINEAR_FROM_WEIGHT_DESC);

    public static final MethodHandle SYNOP_DIST_ROWWISE_LINEAR_FREE = SynopNativeLib.downcall(
            "synop_dist_rowwise_linear_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_DIST_ROWWISE_LINEAR_IN_FEATURES_LOCAL = SynopNativeLib.downcall(
            "synop_dist_rowwise_linear_in_features_local",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_DIST_ROWWISE_LINEAR_FORWARD = SynopNativeLib.downcall(
            "synop_dist_rowwise_linear_forward",
            TP_FORWARD_DESC);

    public static final MethodHandle SYNOP_DIST_TP_MLP_FROM_FULL_WEIGHTS = SynopNativeLib.downcall(
            "synop_dist_tp_mlp_from_full_weights",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_DIST_TP_MLP_FREE = SynopNativeLib.downcall(
            "synop_dist_tp_mlp_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_DIST_TP_MLP_FORWARD = SynopNativeLib.downcall(
            "synop_dist_tp_mlp_forward",
            TP_FORWARD_DESC);

    // =========================================================================
    // 5. FSDP2 / 2D HSDP (7 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_DIST_FULLY_SHARD_CONFIG_NEW = SynopNativeLib.downcall(
            "synop_dist_fully_shard_config_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_DIST_FULLY_SHARD_CONFIG_FREE = SynopNativeLib.downcall(
            "synop_dist_fully_shard_config_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_DIST_FULLY_SHARDED_MODEL_NEW = SynopNativeLib.downcall(
            "synop_dist_fully_sharded_model_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_DIST_FULLY_SHARDED_MODEL_FREE = SynopNativeLib.downcall(
            "synop_dist_fully_sharded_model_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_DIST_FULLY_SHARDED_MODEL_SHARD_MLP_UNIT = SynopNativeLib.downcall(
            "synop_dist_fully_sharded_model_shard_mlp_unit",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_DIST_FULLY_SHARDED_MODEL_NUM_UNITS = SynopNativeLib.downcall(
            "synop_dist_fully_sharded_model_num_units",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_DIST_FULLY_SHARDED_MODEL_IS_HSDP_2D = SynopNativeLib.downcall(
            "synop_dist_fully_sharded_model_is_hsdp_2d",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    // =========================================================================
    // 6. Legacy 1D DDP & FSDP (4 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_DIST_DDP_GROUP_NEW = SynopNativeLib.downcall(
            "synop_dist_ddp_group_new",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_DIST_DDP_GROUP_FREE = SynopNativeLib.downcall(
            "synop_dist_ddp_group_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_DIST_DDP_GROUP_SYNC_GRADIENTS = SynopNativeLib.downcall(
            "synop_dist_ddp_group_sync_gradients",
            TP_FORWARD_DESC);

    public static final MethodHandle SYNOP_DIST_FSDP_SHARD_ALL_GATHER = SynopNativeLib.downcall(
            "synop_dist_fsdp_shard_all_gather",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG));

    // =========================================================================
    // 7. 1F1B Pipeline Schedule & MagiSparse Context Parallelism (6 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_DIST_PIPELINE_1F1B_SCHEDULE_LEN = SynopNativeLib.downcall(
            "synop_dist_pipeline_1f1b_schedule_len",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_DIST_PLAN_MAGISPARSE_CP = SynopNativeLib.downcall(
            "synop_dist_plan_magisparse_cp",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_DIST_MAGISPARSE_PLAN_FREE = SynopNativeLib.downcall(
            "synop_dist_magisparse_plan_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_DIST_MAGISPARSE_PLAN_CP_SIZE = SynopNativeLib.downcall(
            "synop_dist_magisparse_plan_cp_size",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_DIST_MAGISPARSE_PLAN_TOTAL_TOKENS = SynopNativeLib.downcall(
            "synop_dist_magisparse_plan_total_tokens",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_DIST_MAGISPARSE_PLAN_FLOP_IMBALANCE_RATIO = SynopNativeLib.downcall(
            "synop_dist_magisparse_plan_flop_imbalance_ratio",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    // =========================================================================
    // 8. NCCL Runtime Probe & 53-Symbol Runtime Catalog (3 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_DIST_NCCL_AVAILABLE = SynopNativeLib.downcall(
            "synop_dist_nccl_available",
            FunctionDescriptor.of(ValueLayout.JAVA_BOOLEAN));

    public static final MethodHandle SYNOP_DIST_NCCL_SPLIT_NOCOLOR = SynopNativeLib.downcall(
            "synop_dist_nccl_split_nocolor",
            FunctionDescriptor.of(ValueLayout.JAVA_INT));

    public static final MethodHandle SYNOP_DIST_RUNTIME_CATALOG = SynopNativeLib.downcall(
            "synop_dist_runtime_catalog",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS));

    // =========================================================================
    // 9. Next-Gen LLM, Domain & Auto-Sharding Parallelism (5 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_DIST_ZERO_BUBBLE_PP_BUBBLE_FRACTION = SynopNativeLib.downcall(
            "synop_dist_zero_bubble_pp_bubble_fraction",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_DIST_DUALPIPE_BUBBLE_FRACTION = SynopNativeLib.downcall(
            "synop_dist_dualpipe_bubble_fraction",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_DIST_INTERLEAVED_1F1B_BUBBLE_FRACTION = SynopNativeLib.downcall(
            "synop_dist_interleaved_1f1b_bubble_fraction",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_DIST_ZIGZAG_CHUNK_PAIR = SynopNativeLib.downcall(
            "synop_dist_zigzag_chunk_pair",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_DIST_AUTO_SHARDING_DP_TP_MLP_COMM_BYTES = SynopNativeLib.downcall(
            "synop_dist_auto_sharding_dp_tp_mlp_comm_bytes",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));
}
