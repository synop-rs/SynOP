package rs.synop.framework;

import java.lang.foreign.MemorySegment;
import rs.synop.nativeabi.NativeFramework;

/**
 * Immutable checkpoint snapshot metadata mirroring {@code SynopCheckpointMetaInfo} (160 bytes).
 */
public record CheckpointMetaInfo(
        long step,
        long weightGeneration,
        int paramCount,
        int metricCount,
        int extraCount,
        String tag
) {
    public static CheckpointMetaInfo fromNative(MemorySegment seg) {
        return new CheckpointMetaInfo(
                (long) NativeFramework.VH_CKPT_STEP.get(seg, 0L),
                (long) NativeFramework.VH_CKPT_WEIGHT_GENERATION.get(seg, 0L),
                (int) NativeFramework.VH_CKPT_PARAM_COUNT.get(seg, 0L),
                (int) NativeFramework.VH_CKPT_METRIC_COUNT.get(seg, 0L),
                (int) NativeFramework.VH_CKPT_EXTRA_COUNT.get(seg, 0L),
                Framework.readFixedCString(
                        seg, NativeFramework.OFF_CKPT_TAG, NativeFramework.LEN_CKPT_TAG));
    }
}
