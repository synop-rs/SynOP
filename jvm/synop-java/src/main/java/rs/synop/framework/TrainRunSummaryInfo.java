package rs.synop.framework;

import java.lang.foreign.MemorySegment;
import rs.synop.nativeabi.NativeFramework;

/**
 * Immutable training run summary snapshot mirroring {@code SynopTrainRunSummaryInfo} (32 bytes).
 */
public record TrainRunSummaryInfo(
        long totalSteps,
        double finalLoss,
        long finalWeightGeneration,
        int metricCount,
        boolean stoppedEarly
) {
    public static TrainRunSummaryInfo fromNative(MemorySegment seg) {
        return new TrainRunSummaryInfo(
                (long) NativeFramework.VH_RUN_TOTAL_STEPS.get(seg, 0L),
                (double) NativeFramework.VH_RUN_FINAL_LOSS.get(seg, 0L),
                (long) NativeFramework.VH_RUN_FINAL_WEIGHT_GENERATION.get(seg, 0L),
                (int) NativeFramework.VH_RUN_METRIC_COUNT.get(seg, 0L),
                ((byte) NativeFramework.VH_RUN_STOPPED_EARLY.get(seg, 0L)) != 0);
    }
}
