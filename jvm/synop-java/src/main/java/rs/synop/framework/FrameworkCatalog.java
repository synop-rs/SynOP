package rs.synop.framework;

import java.lang.foreign.MemorySegment;
import rs.synop.nativeabi.NativeFramework;

/**
 * Runtime catalog mirroring {@code SynopFrameworkCatalog} (32 bytes).
 */
public record FrameworkCatalog(
        int pubUseSymbolCount,
        int callbackActionCount,
        int trainEventKindCount,
        int trainConfigBytes,
        int gradAccumBytes,
        int stepSummaryBytes,
        int trainRunSummaryBytes,
        int checkpointMetaBytes
) {
    public static FrameworkCatalog fromNative(MemorySegment seg) {
        return new FrameworkCatalog(
                (int) NativeFramework.VH_CAT_PUB_USE_SYMBOL_COUNT.get(seg, 0L),
                (int) NativeFramework.VH_CAT_CALLBACK_ACTION_COUNT.get(seg, 0L),
                (int) NativeFramework.VH_CAT_TRAIN_EVENT_KIND_COUNT.get(seg, 0L),
                (int) NativeFramework.VH_CAT_TRAIN_CONFIG_BYTES.get(seg, 0L),
                (int) NativeFramework.VH_CAT_GRAD_ACCUM_BYTES.get(seg, 0L),
                (int) NativeFramework.VH_CAT_STEP_SUMMARY_BYTES.get(seg, 0L),
                (int) NativeFramework.VH_CAT_TRAIN_RUN_SUMMARY_BYTES.get(seg, 0L),
                (int) NativeFramework.VH_CAT_CHECKPOINT_META_BYTES.get(seg, 0L));
    }
}
