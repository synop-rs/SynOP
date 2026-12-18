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
 * {@code cpp/include/synop/synop_c_framework.h} (6 C99 POD structs, 53 functions).
 */
public final class NativeFramework {
    private NativeFramework() {}

    // =========================================================================
    // Callback Action Tag Constants
    // =========================================================================

    public static final int CALLBACK_ACTION_CONTINUE = 0;
    public static final int CALLBACK_ACTION_STOP = 1;

    // =========================================================================
    // C99 POD Struct Layouts (6/6 verified against SYNOP_STATIC_ASSERT)
    // =========================================================================

    /** {@code SynopTrainConfigInfo}: 80 bytes, align 8. */
    public static final StructLayout TRAIN_CONFIG_INFO_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_LONG.withName("max_steps"),
            ValueLayout.JAVA_LONG.withName("grad_accum_steps"),
            ValueLayout.JAVA_DOUBLE.withName("learning_rate"),
            ValueLayout.JAVA_DOUBLE.withName("max_grad_norm"),
            ValueLayout.JAVA_LONG.withName("seed"),
            ValueLayout.JAVA_LONG.withName("log_every"),
            ValueLayout.JAVA_LONG.withName("eval_every"),
            ValueLayout.JAVA_LONG.withName("checkpoint_every"),
            ValueLayout.JAVA_LONG.withName("weight_sync_every"),
            ValueLayout.JAVA_BYTE.withName("has_max_grad_norm"),
            ValueLayout.JAVA_BYTE.withName("has_eval_every"),
            ValueLayout.JAVA_BYTE.withName("has_checkpoint_every"),
            ValueLayout.JAVA_BYTE.withName("has_weight_sync_every"),
            MemoryLayout.paddingLayout(4)
    );

    public static final VarHandle VH_TC_MAX_STEPS =
            TRAIN_CONFIG_INFO_LAYOUT.varHandle(PathElement.groupElement("max_steps"));
    public static final VarHandle VH_TC_GRAD_ACCUM_STEPS =
            TRAIN_CONFIG_INFO_LAYOUT.varHandle(PathElement.groupElement("grad_accum_steps"));
    public static final VarHandle VH_TC_LEARNING_RATE =
            TRAIN_CONFIG_INFO_LAYOUT.varHandle(PathElement.groupElement("learning_rate"));
    public static final VarHandle VH_TC_MAX_GRAD_NORM =
            TRAIN_CONFIG_INFO_LAYOUT.varHandle(PathElement.groupElement("max_grad_norm"));
    public static final VarHandle VH_TC_SEED =
            TRAIN_CONFIG_INFO_LAYOUT.varHandle(PathElement.groupElement("seed"));
    public static final VarHandle VH_TC_LOG_EVERY =
            TRAIN_CONFIG_INFO_LAYOUT.varHandle(PathElement.groupElement("log_every"));
    public static final VarHandle VH_TC_EVAL_EVERY =
            TRAIN_CONFIG_INFO_LAYOUT.varHandle(PathElement.groupElement("eval_every"));
    public static final VarHandle VH_TC_CHECKPOINT_EVERY =
            TRAIN_CONFIG_INFO_LAYOUT.varHandle(PathElement.groupElement("checkpoint_every"));
    public static final VarHandle VH_TC_WEIGHT_SYNC_EVERY =
            TRAIN_CONFIG_INFO_LAYOUT.varHandle(PathElement.groupElement("weight_sync_every"));
    public static final VarHandle VH_TC_HAS_MAX_GRAD_NORM =
            TRAIN_CONFIG_INFO_LAYOUT.varHandle(PathElement.groupElement("has_max_grad_norm"));
    public static final VarHandle VH_TC_HAS_EVAL_EVERY =
            TRAIN_CONFIG_INFO_LAYOUT.varHandle(PathElement.groupElement("has_eval_every"));
    public static final VarHandle VH_TC_HAS_CHECKPOINT_EVERY =
            TRAIN_CONFIG_INFO_LAYOUT.varHandle(PathElement.groupElement("has_checkpoint_every"));
    public static final VarHandle VH_TC_HAS_WEIGHT_SYNC_EVERY =
            TRAIN_CONFIG_INFO_LAYOUT.varHandle(PathElement.groupElement("has_weight_sync_every"));

    /** {@code SynopMetricEntry}: 72 bytes, align 8. */
    public static final StructLayout METRIC_ENTRY_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_DOUBLE.withName("value"),
            MemoryLayout.sequenceLayout(64L, ValueLayout.JAVA_BYTE).withName("key")
    );

    public static final VarHandle VH_METRIC_VALUE =
            METRIC_ENTRY_LAYOUT.varHandle(PathElement.groupElement("value"));
    public static final long OFF_METRIC_KEY =
            METRIC_ENTRY_LAYOUT.byteOffset(PathElement.groupElement("key"));
    public static final long LEN_METRIC_KEY = 64L;

    /** {@code SynopCheckpointMetaInfo}: 160 bytes, align 8. */
    public static final StructLayout CHECKPOINT_META_INFO_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_LONG.withName("step"),
            ValueLayout.JAVA_LONG.withName("weight_generation"),
            ValueLayout.JAVA_INT.withName("param_count"),
            ValueLayout.JAVA_INT.withName("metric_count"),
            ValueLayout.JAVA_INT.withName("extra_count"),
            MemoryLayout.paddingLayout(4),
            MemoryLayout.sequenceLayout(128L, ValueLayout.JAVA_BYTE).withName("tag")
    );

    public static final VarHandle VH_CKPT_STEP =
            CHECKPOINT_META_INFO_LAYOUT.varHandle(PathElement.groupElement("step"));
    public static final VarHandle VH_CKPT_WEIGHT_GENERATION =
            CHECKPOINT_META_INFO_LAYOUT.varHandle(PathElement.groupElement("weight_generation"));
    public static final VarHandle VH_CKPT_PARAM_COUNT =
            CHECKPOINT_META_INFO_LAYOUT.varHandle(PathElement.groupElement("param_count"));
    public static final VarHandle VH_CKPT_METRIC_COUNT =
            CHECKPOINT_META_INFO_LAYOUT.varHandle(PathElement.groupElement("metric_count"));
    public static final VarHandle VH_CKPT_EXTRA_COUNT =
            CHECKPOINT_META_INFO_LAYOUT.varHandle(PathElement.groupElement("extra_count"));
    public static final long OFF_CKPT_TAG =
            CHECKPOINT_META_INFO_LAYOUT.byteOffset(PathElement.groupElement("tag"));
    public static final long LEN_CKPT_TAG = 128L;

    /** {@code SynopStepSummaryInfo}: 40 bytes, align 8. */
    public static final StructLayout STEP_SUMMARY_INFO_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_LONG.withName("step"),
            ValueLayout.JAVA_DOUBLE.withName("loss"),
            ValueLayout.JAVA_DOUBLE.withName("grad_norm"),
            ValueLayout.JAVA_LONG.withName("weight_generation"),
            ValueLayout.JAVA_INT.withName("metric_count"),
            MemoryLayout.paddingLayout(4)
    );

    public static final VarHandle VH_STEP_STEP =
            STEP_SUMMARY_INFO_LAYOUT.varHandle(PathElement.groupElement("step"));
    public static final VarHandle VH_STEP_LOSS =
            STEP_SUMMARY_INFO_LAYOUT.varHandle(PathElement.groupElement("loss"));
    public static final VarHandle VH_STEP_GRAD_NORM =
            STEP_SUMMARY_INFO_LAYOUT.varHandle(PathElement.groupElement("grad_norm"));
    public static final VarHandle VH_STEP_WEIGHT_GENERATION =
            STEP_SUMMARY_INFO_LAYOUT.varHandle(PathElement.groupElement("weight_generation"));
    public static final VarHandle VH_STEP_METRIC_COUNT =
            STEP_SUMMARY_INFO_LAYOUT.varHandle(PathElement.groupElement("metric_count"));

    /** {@code SynopTrainRunSummaryInfo}: 32 bytes, align 8. */
    public static final StructLayout TRAIN_RUN_SUMMARY_INFO_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_LONG.withName("total_steps"),
            ValueLayout.JAVA_DOUBLE.withName("final_loss"),
            ValueLayout.JAVA_LONG.withName("final_weight_generation"),
            ValueLayout.JAVA_INT.withName("metric_count"),
            ValueLayout.JAVA_BYTE.withName("stopped_early"),
            MemoryLayout.paddingLayout(3)
    );

    public static final VarHandle VH_RUN_TOTAL_STEPS =
            TRAIN_RUN_SUMMARY_INFO_LAYOUT.varHandle(PathElement.groupElement("total_steps"));
    public static final VarHandle VH_RUN_FINAL_LOSS =
            TRAIN_RUN_SUMMARY_INFO_LAYOUT.varHandle(PathElement.groupElement("final_loss"));
    public static final VarHandle VH_RUN_FINAL_WEIGHT_GENERATION =
            TRAIN_RUN_SUMMARY_INFO_LAYOUT.varHandle(PathElement.groupElement("final_weight_generation"));
    public static final VarHandle VH_RUN_METRIC_COUNT =
            TRAIN_RUN_SUMMARY_INFO_LAYOUT.varHandle(PathElement.groupElement("metric_count"));
    public static final VarHandle VH_RUN_STOPPED_EARLY =
            TRAIN_RUN_SUMMARY_INFO_LAYOUT.varHandle(PathElement.groupElement("stopped_early"));

    /** {@code SynopFrameworkCatalog}: 32 bytes, align 4. */
    public static final StructLayout FRAMEWORK_CATALOG_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_INT.withName("pub_use_symbol_count"),
            ValueLayout.JAVA_INT.withName("callback_action_count"),
            ValueLayout.JAVA_INT.withName("train_event_kind_count"),
            ValueLayout.JAVA_INT.withName("train_config_bytes"),
            ValueLayout.JAVA_INT.withName("grad_accum_bytes"),
            ValueLayout.JAVA_INT.withName("step_summary_bytes"),
            ValueLayout.JAVA_INT.withName("train_run_summary_bytes"),
            ValueLayout.JAVA_INT.withName("checkpoint_meta_bytes")
    );

    public static final VarHandle VH_CAT_PUB_USE_SYMBOL_COUNT =
            FRAMEWORK_CATALOG_LAYOUT.varHandle(PathElement.groupElement("pub_use_symbol_count"));
    public static final VarHandle VH_CAT_CALLBACK_ACTION_COUNT =
            FRAMEWORK_CATALOG_LAYOUT.varHandle(PathElement.groupElement("callback_action_count"));
    public static final VarHandle VH_CAT_TRAIN_EVENT_KIND_COUNT =
            FRAMEWORK_CATALOG_LAYOUT.varHandle(PathElement.groupElement("train_event_kind_count"));
    public static final VarHandle VH_CAT_TRAIN_CONFIG_BYTES =
            FRAMEWORK_CATALOG_LAYOUT.varHandle(PathElement.groupElement("train_config_bytes"));
    public static final VarHandle VH_CAT_GRAD_ACCUM_BYTES =
            FRAMEWORK_CATALOG_LAYOUT.varHandle(PathElement.groupElement("grad_accum_bytes"));
    public static final VarHandle VH_CAT_STEP_SUMMARY_BYTES =
            FRAMEWORK_CATALOG_LAYOUT.varHandle(PathElement.groupElement("step_summary_bytes"));
    public static final VarHandle VH_CAT_TRAIN_RUN_SUMMARY_BYTES =
            FRAMEWORK_CATALOG_LAYOUT.varHandle(PathElement.groupElement("train_run_summary_bytes"));
    public static final VarHandle VH_CAT_CHECKPOINT_META_BYTES =
            FRAMEWORK_CATALOG_LAYOUT.varHandle(PathElement.groupElement("checkpoint_meta_bytes"));

    // =========================================================================
    // Shared Descriptors
    // =========================================================================

    private static final FunctionDescriptor OUT_ONLY_DESC =
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS);

    private static final FunctionDescriptor FREE_DESC =
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS);

    private static final FunctionDescriptor HANDLE_OUT_DESC =
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS);

    private static final FunctionDescriptor HANDLE_INDEX_OUT_DESC = FunctionDescriptor.of(
            ValueLayout.JAVA_INT,
            ValueLayout.ADDRESS,
            ValueLayout.JAVA_LONG,
            ValueLayout.ADDRESS);

    private static final FunctionDescriptor HANDLE_INDEX_BUF_DESC = FunctionDescriptor.of(
            ValueLayout.JAVA_INT,
            ValueLayout.ADDRESS,
            ValueLayout.JAVA_LONG,
            ValueLayout.ADDRESS,
            ValueLayout.JAVA_LONG,
            ValueLayout.ADDRESS);

    // =========================================================================
    // 1. TrainConfig (5 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_FRAMEWORK_TRAIN_CONFIG_DEFAULT_INFO =
            SynopNativeLib.downcall("synop_framework_train_config_default_info", OUT_ONLY_DESC);

    public static final MethodHandle SYNOP_FRAMEWORK_TRAIN_CONFIG_NEW =
            SynopNativeLib.downcall("synop_framework_train_config_new", HANDLE_OUT_DESC);

    public static final MethodHandle SYNOP_FRAMEWORK_TRAIN_CONFIG_FREE =
            SynopNativeLib.downcall("synop_framework_train_config_free", FREE_DESC);

    public static final MethodHandle SYNOP_FRAMEWORK_TRAIN_CONFIG_INFO =
            SynopNativeLib.downcall("synop_framework_train_config_info", HANDLE_OUT_DESC);

    public static final MethodHandle SYNOP_FRAMEWORK_TRAIN_CONFIG_VALIDATE =
            SynopNativeLib.downcall("synop_framework_train_config_validate", OUT_ONLY_DESC);

    // =========================================================================
    // 2. GradAccumController & L2 Gradient Clipping (6 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_FRAMEWORK_GRAD_ACCUM_NEW = SynopNativeLib.downcall(
            "synop_framework_grad_accum_new",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_FRAMEWORK_GRAD_ACCUM_FREE =
            SynopNativeLib.downcall("synop_framework_grad_accum_free", FREE_DESC);

    public static final MethodHandle SYNOP_FRAMEWORK_GRAD_ACCUM_RECORD_MICRO_STEP =
            SynopNativeLib.downcall("synop_framework_grad_accum_record_micro_step", HANDLE_OUT_DESC);

    public static final MethodHandle SYNOP_FRAMEWORK_GRAD_ACCUM_OPTIMIZER_STEP =
            SynopNativeLib.downcall("synop_framework_grad_accum_optimizer_step", HANDLE_OUT_DESC);

    public static final MethodHandle SYNOP_FRAMEWORK_GRAD_ACCUM_SCALE =
            SynopNativeLib.downcall("synop_framework_grad_accum_scale", HANDLE_OUT_DESC);

    public static final MethodHandle SYNOP_FRAMEWORK_CLIP_GRAD_NORM_L2 = SynopNativeLib.downcall(
            "synop_framework_clip_grad_norm_l2",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.ADDRESS));

    // =========================================================================
    // 3. MetricMap (7 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_FRAMEWORK_METRIC_MAP_NEW =
            SynopNativeLib.downcall("synop_framework_metric_map_new", OUT_ONLY_DESC);

    public static final MethodHandle SYNOP_FRAMEWORK_METRIC_MAP_FREE =
            SynopNativeLib.downcall("synop_framework_metric_map_free", FREE_DESC);

    public static final MethodHandle SYNOP_FRAMEWORK_METRIC_MAP_INSERT = SynopNativeLib.downcall(
            "synop_framework_metric_map_insert",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_DOUBLE));

    public static final MethodHandle SYNOP_FRAMEWORK_METRIC_MAP_GET = SynopNativeLib.downcall(
            "synop_framework_metric_map_get",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_FRAMEWORK_METRIC_MAP_LEN =
            SynopNativeLib.downcall("synop_framework_metric_map_len", HANDLE_OUT_DESC);

    public static final MethodHandle SYNOP_FRAMEWORK_METRIC_MAP_ENTRY_AT =
            SynopNativeLib.downcall("synop_framework_metric_map_entry_at", HANDLE_INDEX_OUT_DESC);

    public static final MethodHandle SYNOP_FRAMEWORK_METRIC_MAP_EXTEND_WITH_PREFIX = SynopNativeLib.downcall(
            "synop_framework_metric_map_extend_with_prefix",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    // =========================================================================
    // 4. InMemoryCheckpointStore & CheckpointSnapshot (11 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_FRAMEWORK_CHECKPOINT_STORE_NEW =
            SynopNativeLib.downcall("synop_framework_checkpoint_store_new", OUT_ONLY_DESC);

    public static final MethodHandle SYNOP_FRAMEWORK_CHECKPOINT_STORE_FREE =
            SynopNativeLib.downcall("synop_framework_checkpoint_store_free", FREE_DESC);

    public static final MethodHandle SYNOP_FRAMEWORK_CHECKPOINT_STORE_SAVE = SynopNativeLib.downcall(
            "synop_framework_checkpoint_store_save",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_FRAMEWORK_CHECKPOINT_STORE_LOAD = SynopNativeLib.downcall(
            "synop_framework_checkpoint_store_load",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_FRAMEWORK_CHECKPOINT_STORE_LIST_TAGS_COUNT =
            SynopNativeLib.downcall("synop_framework_checkpoint_store_list_tags_count", HANDLE_OUT_DESC);

    public static final MethodHandle SYNOP_FRAMEWORK_CHECKPOINT_STORE_LIST_TAG_AT =
            SynopNativeLib.downcall("synop_framework_checkpoint_store_list_tag_at", HANDLE_INDEX_BUF_DESC);

    public static final MethodHandle SYNOP_FRAMEWORK_CHECKPOINT_SNAPSHOT_FREE =
            SynopNativeLib.downcall("synop_framework_checkpoint_snapshot_free", FREE_DESC);

    public static final MethodHandle SYNOP_FRAMEWORK_CHECKPOINT_SNAPSHOT_META =
            SynopNativeLib.downcall("synop_framework_checkpoint_snapshot_meta", HANDLE_OUT_DESC);

    public static final MethodHandle SYNOP_FRAMEWORK_CHECKPOINT_SNAPSHOT_PARAM_NAME_AT =
            SynopNativeLib.downcall("synop_framework_checkpoint_snapshot_param_name_at", HANDLE_INDEX_BUF_DESC);

    public static final MethodHandle SYNOP_FRAMEWORK_CHECKPOINT_SNAPSHOT_PARAM_COPY_AT =
            SynopNativeLib.downcall("synop_framework_checkpoint_snapshot_param_copy_at", HANDLE_INDEX_BUF_DESC);

    public static final MethodHandle SYNOP_FRAMEWORK_CHECKPOINT_SNAPSHOT_METRIC_AT =
            SynopNativeLib.downcall("synop_framework_checkpoint_snapshot_metric_at", HANDLE_INDEX_OUT_DESC);

    // =========================================================================
    // 5. HistoryCallback & CallbackChain (15 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_FRAMEWORK_HISTORY_CALLBACK_NEW =
            SynopNativeLib.downcall("synop_framework_history_callback_new", OUT_ONLY_DESC);

    public static final MethodHandle SYNOP_FRAMEWORK_HISTORY_CALLBACK_FREE =
            SynopNativeLib.downcall("synop_framework_history_callback_free", FREE_DESC);

    public static final MethodHandle SYNOP_FRAMEWORK_HISTORY_CALLBACK_RECORD_STEP = SynopNativeLib.downcall(
            "synop_framework_history_callback_record_step",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG));

    public static final MethodHandle SYNOP_FRAMEWORK_HISTORY_CALLBACK_STEP_COUNT =
            SynopNativeLib.downcall("synop_framework_history_callback_step_count", HANDLE_OUT_DESC);

    public static final MethodHandle SYNOP_FRAMEWORK_HISTORY_CALLBACK_STEP_INFO_AT = SynopNativeLib.downcall(
            "synop_framework_history_callback_step_info_at",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_FRAMEWORK_HISTORY_CALLBACK_STEP_METRIC_AT = SynopNativeLib.downcall(
            "synop_framework_history_callback_step_metric_at",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_FRAMEWORK_HISTORY_CALLBACK_SYNC_COUNT =
            SynopNativeLib.downcall("synop_framework_history_callback_sync_count", HANDLE_OUT_DESC);

    public static final MethodHandle SYNOP_FRAMEWORK_HISTORY_CALLBACK_CHECKPOINT_COUNT =
            SynopNativeLib.downcall("synop_framework_history_callback_checkpoint_count", HANDLE_OUT_DESC);

    public static final MethodHandle SYNOP_FRAMEWORK_CALLBACK_CHAIN_NEW =
            SynopNativeLib.downcall("synop_framework_callback_chain_new", OUT_ONLY_DESC);

    public static final MethodHandle SYNOP_FRAMEWORK_CALLBACK_CHAIN_FREE =
            SynopNativeLib.downcall("synop_framework_callback_chain_free", FREE_DESC);

    public static final MethodHandle SYNOP_FRAMEWORK_CALLBACK_CHAIN_PUSH_HISTORY =
            SynopNativeLib.downcall("synop_framework_callback_chain_push_history", HANDLE_OUT_DESC);

    public static final MethodHandle SYNOP_FRAMEWORK_CALLBACK_CHAIN_IS_EMPTY =
            SynopNativeLib.downcall("synop_framework_callback_chain_is_empty", HANDLE_OUT_DESC);

    public static final MethodHandle SYNOP_FRAMEWORK_CALLBACK_CHAIN_EMIT_STEP_END = SynopNativeLib.downcall(
            "synop_framework_callback_chain_emit_step_end",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_FRAMEWORK_CALLBACK_CHAIN_EMIT_WEIGHT_SYNC = SynopNativeLib.downcall(
            "synop_framework_callback_chain_emit_weight_sync",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_FRAMEWORK_CALLBACK_CHAIN_EMIT_CHECKPOINT_SAVED = SynopNativeLib.downcall(
            "synop_framework_callback_chain_emit_checkpoint_saved",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    // =========================================================================
    // 6. StepSummary & TrainRunSummary (8 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_FRAMEWORK_STEP_SUMMARY_NEW = SynopNativeLib.downcall(
            "synop_framework_step_summary_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_FRAMEWORK_STEP_SUMMARY_FREE =
            SynopNativeLib.downcall("synop_framework_step_summary_free", FREE_DESC);

    public static final MethodHandle SYNOP_FRAMEWORK_STEP_SUMMARY_INFO =
            SynopNativeLib.downcall("synop_framework_step_summary_info", HANDLE_OUT_DESC);

    public static final MethodHandle SYNOP_FRAMEWORK_STEP_SUMMARY_METRIC_AT =
            SynopNativeLib.downcall("synop_framework_step_summary_metric_at", HANDLE_INDEX_OUT_DESC);

    public static final MethodHandle SYNOP_FRAMEWORK_TRAIN_RUN_SUMMARY_NEW = SynopNativeLib.downcall(
            "synop_framework_train_run_summary_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_FRAMEWORK_TRAIN_RUN_SUMMARY_FREE =
            SynopNativeLib.downcall("synop_framework_train_run_summary_free", FREE_DESC);

    public static final MethodHandle SYNOP_FRAMEWORK_TRAIN_RUN_SUMMARY_INFO =
            SynopNativeLib.downcall("synop_framework_train_run_summary_info", HANDLE_OUT_DESC);

    public static final MethodHandle SYNOP_FRAMEWORK_TRAIN_RUN_SUMMARY_METRIC_AT =
            SynopNativeLib.downcall("synop_framework_train_run_summary_metric_at", HANDLE_INDEX_OUT_DESC);

    // =========================================================================
    // 7. Full 17-Symbol Runtime Catalog (1 function)
    // =========================================================================

    public static final MethodHandle SYNOP_FRAMEWORK_RUNTIME_CATALOG =
            SynopNativeLib.downcall("synop_framework_runtime_catalog", OUT_ONLY_DESC);
}
