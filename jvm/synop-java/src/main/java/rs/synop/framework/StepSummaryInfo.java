package rs.synop.framework;

import java.lang.foreign.MemorySegment;
import rs.synop.nativeabi.NativeFramework;

/**
 * Immutable step summary snapshot mirroring {@code SynopStepSummaryInfo} (40 bytes).
 */
public record StepSummaryInfo(
        long step,
        double loss,
        double gradNorm,
        long weightGeneration,
        int metricCount
) {
    public static StepSummaryInfo fromNative(MemorySegment seg) {
        return new StepSummaryInfo(
                (long) NativeFramework.VH_STEP_STEP.get(seg, 0L),
                (double) NativeFramework.VH_STEP_LOSS.get(seg, 0L),
                (double) NativeFramework.VH_STEP_GRAD_NORM.get(seg, 0L),
                (long) NativeFramework.VH_STEP_WEIGHT_GENERATION.get(seg, 0L),
                (int) NativeFramework.VH_STEP_METRIC_COUNT.get(seg, 0L));
    }
}
