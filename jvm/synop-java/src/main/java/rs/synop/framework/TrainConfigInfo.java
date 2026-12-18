package rs.synop.framework;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import rs.synop.nativeabi.NativeFramework;

/**
 * Immutable POD snapshot mirroring {@code SynopTrainConfigInfo} (80 bytes).
 */
public record TrainConfigInfo(
        long maxSteps,
        long gradAccumSteps,
        double learningRate,
        double maxGradNorm,
        long seed,
        long logEvery,
        long evalEvery,
        long checkpointEvery,
        long weightSyncEvery,
        boolean hasMaxGradNorm,
        boolean hasEvalEvery,
        boolean hasCheckpointEvery,
        boolean hasWeightSyncEvery
) {
    public MemorySegment toNative(Arena arena) {
        MemorySegment seg = arena.allocate(NativeFramework.TRAIN_CONFIG_INFO_LAYOUT);
        NativeFramework.VH_TC_MAX_STEPS.set(seg, 0L, maxSteps);
        NativeFramework.VH_TC_GRAD_ACCUM_STEPS.set(seg, 0L, gradAccumSteps);
        NativeFramework.VH_TC_LEARNING_RATE.set(seg, 0L, learningRate);
        NativeFramework.VH_TC_MAX_GRAD_NORM.set(seg, 0L, maxGradNorm);
        NativeFramework.VH_TC_SEED.set(seg, 0L, seed);
        NativeFramework.VH_TC_LOG_EVERY.set(seg, 0L, logEvery);
        NativeFramework.VH_TC_EVAL_EVERY.set(seg, 0L, evalEvery);
        NativeFramework.VH_TC_CHECKPOINT_EVERY.set(seg, 0L, checkpointEvery);
        NativeFramework.VH_TC_WEIGHT_SYNC_EVERY.set(seg, 0L, weightSyncEvery);
        NativeFramework.VH_TC_HAS_MAX_GRAD_NORM.set(seg, 0L, (byte) (hasMaxGradNorm ? 1 : 0));
        NativeFramework.VH_TC_HAS_EVAL_EVERY.set(seg, 0L, (byte) (hasEvalEvery ? 1 : 0));
        NativeFramework.VH_TC_HAS_CHECKPOINT_EVERY.set(seg, 0L, (byte) (hasCheckpointEvery ? 1 : 0));
        NativeFramework.VH_TC_HAS_WEIGHT_SYNC_EVERY.set(seg, 0L, (byte) (hasWeightSyncEvery ? 1 : 0));
        return seg;
    }

    public static TrainConfigInfo fromNative(MemorySegment seg) {
        return new TrainConfigInfo(
                (long) NativeFramework.VH_TC_MAX_STEPS.get(seg, 0L),
                (long) NativeFramework.VH_TC_GRAD_ACCUM_STEPS.get(seg, 0L),
                (double) NativeFramework.VH_TC_LEARNING_RATE.get(seg, 0L),
                (double) NativeFramework.VH_TC_MAX_GRAD_NORM.get(seg, 0L),
                (long) NativeFramework.VH_TC_SEED.get(seg, 0L),
                (long) NativeFramework.VH_TC_LOG_EVERY.get(seg, 0L),
                (long) NativeFramework.VH_TC_EVAL_EVERY.get(seg, 0L),
                (long) NativeFramework.VH_TC_CHECKPOINT_EVERY.get(seg, 0L),
                (long) NativeFramework.VH_TC_WEIGHT_SYNC_EVERY.get(seg, 0L),
                ((byte) NativeFramework.VH_TC_HAS_MAX_GRAD_NORM.get(seg, 0L)) != 0,
                ((byte) NativeFramework.VH_TC_HAS_EVAL_EVERY.get(seg, 0L)) != 0,
                ((byte) NativeFramework.VH_TC_HAS_CHECKPOINT_EVERY.get(seg, 0L)) != 0,
                ((byte) NativeFramework.VH_TC_HAS_WEIGHT_SYNC_EVERY.get(seg, 0L)) != 0);
    }
}
