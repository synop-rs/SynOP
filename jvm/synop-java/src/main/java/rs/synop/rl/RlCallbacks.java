package rs.synop.rl;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.lang.invoke.MethodHandle;
import java.lang.invoke.MethodHandles;
import java.lang.invoke.MethodType;
import java.util.Objects;
import rs.synop.nativeabi.NativeRl;
import rs.synop.nativeabi.SynopNativeLib;
import rs.synop.safety.SynopException;
import rs.synop.safety.SynopStatus;

/**
 * Functional callback interfaces and real Panama {@link java.lang.foreign.Linker#upcallStub}
 * trampoline factories for all 7 C99 RL callback typedefs in {@code synop_c_rl.h}.
 */
public final class RlCallbacks {
    private RlCallbacks() {}

    // =========================================================================
    // Public Callback Functional Interfaces & Result Records
    // =========================================================================

    @FunctionalInterface
    public interface RewardSampleCallback {
        float score(
                long sampleId,
                long groupId,
                int[] promptIds,
                int[] responseIds,
                float[] oldLogProbs);
    }

    @FunctionalInterface
    public interface SampleVecCallback {
        float[] compute(
                long sampleId,
                long groupId,
                int[] promptIds,
                int[] responseIds,
                float[] oldLogProbs,
                int targetLen);
    }

    public record ApplyStepOutput(double gradNorm, long nextWeightGeneration) {}

    @FunctionalInterface
    public interface ApplyStepCallback {
        ApplyStepOutput apply(
                float[][] sampleGrads,
                double learningRate,
                Double maxGradNorm,
                long currentWeightGeneration);
    }

    public record RolloutSampleOutput(
            int[] responseIds,
            float[] oldLogProbs,
            float[] refLogProbs,
            float[] values
    ) {}

    @FunctionalInterface
    public interface RolloutSampleCallback {
        RolloutSampleOutput generate(
                long promptId,
                int[] promptIds,
                int groupMemberIdx,
                int maxResponseLen);
    }

    @FunctionalInterface
    public interface EnvResetCallback {
        float[] reset(int envIdx, Long seed, int obsDim);
    }

    public record EnvStepOutput(
            float[] obs,
            float reward,
            boolean terminated,
            boolean truncated
    ) {}

    @FunctionalInterface
    public interface EnvStepCallback {
        EnvStepOutput step(int envIdx, float[] action, int obsDim);
    }

    // =========================================================================
    // Upcall Trampoline MethodHandles
    // =========================================================================

    private static final MethodHandle DROP_TRAMPOLINE;
    private static final MethodHandle REWARD_TRAMPOLINE;
    private static final MethodHandle SAMPLE_VEC_TRAMPOLINE;
    private static final MethodHandle APPLY_STEP_TRAMPOLINE;
    private static final MethodHandle ROLLOUT_TRAMPOLINE;
    private static final MethodHandle ENV_RESET_TRAMPOLINE;
    private static final MethodHandle ENV_STEP_TRAMPOLINE;

    static {
        try {
            MethodHandles.Lookup lookup = MethodHandles.lookup();
            DROP_TRAMPOLINE = lookup.findStatic(
                    RlCallbacks.class,
                    "dropTrampoline",
                    MethodType.methodType(void.class, Runnable.class, MemorySegment.class));
            REWARD_TRAMPOLINE = lookup.findStatic(
                    RlCallbacks.class,
                    "rewardTrampoline",
                    MethodType.methodType(
                            int.class,
                            RewardSampleCallback.class,
                            long.class,
                            long.class,
                            MemorySegment.class,
                            long.class,
                            MemorySegment.class,
                            long.class,
                            MemorySegment.class,
                            long.class,
                            MemorySegment.class,
                            MemorySegment.class));
            SAMPLE_VEC_TRAMPOLINE = lookup.findStatic(
                    RlCallbacks.class,
                    "sampleVecTrampoline",
                    MethodType.methodType(
                            int.class,
                            SampleVecCallback.class,
                            long.class,
                            long.class,
                            MemorySegment.class,
                            long.class,
                            MemorySegment.class,
                            long.class,
                            MemorySegment.class,
                            long.class,
                            MemorySegment.class,
                            MemorySegment.class,
                            long.class));
            APPLY_STEP_TRAMPOLINE = lookup.findStatic(
                    RlCallbacks.class,
                    "applyStepTrampoline",
                    MethodType.methodType(
                            int.class,
                            ApplyStepCallback.class,
                            MemorySegment.class,
                            MemorySegment.class,
                            long.class,
                            double.class,
                            boolean.class,
                            double.class,
                            MemorySegment.class,
                            MemorySegment.class,
                            MemorySegment.class));
            ROLLOUT_TRAMPOLINE = lookup.findStatic(
                    RlCallbacks.class,
                    "rolloutTrampoline",
                    MethodType.methodType(
                            int.class,
                            RolloutSampleCallback.class,
                            long.class,
                            MemorySegment.class,
                            long.class,
                            long.class,
                            MemorySegment.class,
                            MemorySegment.class,
                            MemorySegment.class,
                            MemorySegment.class,
                            MemorySegment.class,
                            long.class,
                            MemorySegment.class,
                            MemorySegment.class,
                            MemorySegment.class));
            ENV_RESET_TRAMPOLINE = lookup.findStatic(
                    RlCallbacks.class,
                    "envResetTrampoline",
                    MethodType.methodType(
                            int.class,
                            EnvResetCallback.class,
                            long.class,
                            boolean.class,
                            long.class,
                            MemorySegment.class,
                            MemorySegment.class,
                            long.class));
            ENV_STEP_TRAMPOLINE = lookup.findStatic(
                    RlCallbacks.class,
                    "envStepTrampoline",
                    MethodType.methodType(
                            int.class,
                            EnvStepCallback.class,
                            long.class,
                            MemorySegment.class,
                            long.class,
                            MemorySegment.class,
                            MemorySegment.class,
                            long.class,
                            MemorySegment.class,
                            MemorySegment.class,
                            MemorySegment.class));
        } catch (ReflectiveOperationException e) {
            throw new ExceptionInInitializerError(e);
        }
    }

    // =========================================================================
    // Upcall Stub Factories (Arena-scoped, real Panama Linker.upcallStub)
    // =========================================================================

    @SuppressWarnings("restricted")
    static MemorySegment dropStub(Arena arena, Runnable onDrop) {
        if (onDrop == null) {
            return MemorySegment.NULL;
        }
        MethodHandle bound = MethodHandles.insertArguments(DROP_TRAMPOLINE, 0, onDrop);
        return SynopNativeLib.linker().upcallStub(bound, NativeRl.CB_DROP_DESC, arena);
    }

    @SuppressWarnings("restricted")
    static MemorySegment rewardStub(Arena arena, RewardSampleCallback cb) {
        if (cb == null) {
            return MemorySegment.NULL;
        }
        MethodHandle bound = MethodHandles.insertArguments(REWARD_TRAMPOLINE, 0, cb);
        return SynopNativeLib.linker().upcallStub(bound, NativeRl.CB_REWARD_SAMPLE_DESC, arena);
    }

    @SuppressWarnings("restricted")
    static MemorySegment sampleVecStub(Arena arena, SampleVecCallback cb) {
        if (cb == null) {
            return MemorySegment.NULL;
        }
        MethodHandle bound = MethodHandles.insertArguments(SAMPLE_VEC_TRAMPOLINE, 0, cb);
        return SynopNativeLib.linker().upcallStub(bound, NativeRl.CB_SAMPLE_VEC_DESC, arena);
    }

    @SuppressWarnings("restricted")
    static MemorySegment applyStepStub(Arena arena, ApplyStepCallback cb) {
        if (cb == null) {
            return MemorySegment.NULL;
        }
        MethodHandle bound = MethodHandles.insertArguments(APPLY_STEP_TRAMPOLINE, 0, cb);
        return SynopNativeLib.linker().upcallStub(bound, NativeRl.CB_APPLY_STEP_DESC, arena);
    }

    @SuppressWarnings("restricted")
    static MemorySegment rolloutStub(Arena arena, RolloutSampleCallback cb) {
        if (cb == null) {
            return MemorySegment.NULL;
        }
        MethodHandle bound = MethodHandles.insertArguments(ROLLOUT_TRAMPOLINE, 0, cb);
        return SynopNativeLib.linker().upcallStub(bound, NativeRl.CB_ROLLOUT_SAMPLE_DESC, arena);
    }

    @SuppressWarnings("restricted")
    static MemorySegment envResetStub(Arena arena, EnvResetCallback cb) {
        if (cb == null) {
            return MemorySegment.NULL;
        }
        MethodHandle bound = MethodHandles.insertArguments(ENV_RESET_TRAMPOLINE, 0, cb);
        return SynopNativeLib.linker().upcallStub(bound, NativeRl.CB_ENV_RESET_DESC, arena);
    }

    @SuppressWarnings("restricted")
    static MemorySegment envStepStub(Arena arena, EnvStepCallback cb) {
        if (cb == null) {
            return MemorySegment.NULL;
        }
        MethodHandle bound = MethodHandles.insertArguments(ENV_STEP_TRAMPOLINE, 0, cb);
        return SynopNativeLib.linker().upcallStub(bound, NativeRl.CB_ENV_STEP_DESC, arena);
    }

    // =========================================================================
    // Trampoline Implementations (never unwind Java exceptions into native)
    // =========================================================================

    private static void dropTrampoline(Runnable onDrop, MemorySegment userData) {
        try {
            onDrop.run();
        } catch (Throwable ignored) {
            // Never unwind Java exceptions across C99 drop callback boundary.
        }
    }

    @SuppressWarnings("restricted")
    private static int rewardTrampoline(
            RewardSampleCallback cb,
            long sampleId,
            long groupId,
            MemorySegment promptPtr,
            long promptLen,
            MemorySegment respPtr,
            long respLen,
            MemorySegment oldLpPtr,
            long oldLpLen,
            MemorySegment userData,
            MemorySegment outScore) {
        try {
            int[] promptIds = readIntArray(promptPtr, promptLen);
            int[] responseIds = readIntArray(respPtr, respLen);
            float[] oldLogProbs = readFloatArray(oldLpPtr, oldLpLen);
            float score = cb.score(sampleId, groupId, promptIds, responseIds, oldLogProbs);
            if (!Float.isFinite(score)) {
                return SynopStatus.ERR_NON_FINITE.code();
            }
            outScore.reinterpret(ValueLayout.JAVA_FLOAT.byteSize())
                    .set(ValueLayout.JAVA_FLOAT, 0L, score);
            return SynopStatus.OK.code();
        } catch (Throwable t) {
            return statusFromThrowable(t);
        }
    }

    @SuppressWarnings("restricted")
    private static int sampleVecTrampoline(
            SampleVecCallback cb,
            long sampleId,
            long groupId,
            MemorySegment promptPtr,
            long promptLen,
            MemorySegment respPtr,
            long respLen,
            MemorySegment oldLpPtr,
            long oldLpLen,
            MemorySegment userData,
            MemorySegment outValues,
            long outLen) {
        try {
            int[] promptIds = readIntArray(promptPtr, promptLen);
            int[] responseIds = readIntArray(respPtr, respLen);
            float[] oldLogProbs = readFloatArray(oldLpPtr, oldLpLen);
            int n = Math.toIntExact(outLen);
            float[] result = cb.compute(sampleId, groupId, promptIds, responseIds, oldLogProbs, n);
            if (result == null || result.length != n) {
                return SynopStatus.ERR_INVALID_ARG.code();
            }
            if (n > 0) {
                MemorySegment dst = outValues.reinterpret(outLen * ValueLayout.JAVA_FLOAT.byteSize());
                MemorySegment.copy(result, 0, dst, ValueLayout.JAVA_FLOAT, 0L, n);
            }
            return SynopStatus.OK.code();
        } catch (Throwable t) {
            return statusFromThrowable(t);
        }
    }

    @SuppressWarnings("restricted")
    private static int applyStepTrampoline(
            ApplyStepCallback cb,
            MemorySegment gradsFlatPtr,
            MemorySegment sampleGradLensPtr,
            long numSamples,
            double learningRate,
            boolean hasMaxGradNorm,
            double maxGradNorm,
            MemorySegment userData,
            MemorySegment outGradNorm,
            MemorySegment inoutWeightGen) {
        try {
            int n = Math.toIntExact(numSamples);
            long[] lens = readLongArray(sampleGradLensPtr, n);
            long total = 0L;
            for (long l : lens) {
                total += l;
            }
            float[] flat = readFloatArray(gradsFlatPtr, total);
            float[][] sampleGrads = new float[n][];
            int offset = 0;
            for (int i = 0; i < n; i++) {
                int len = Math.toIntExact(lens[i]);
                float[] g = new float[len];
                System.arraycopy(flat, offset, g, 0, len);
                sampleGrads[i] = g;
                offset += len;
            }
            MemorySegment genSeg = inoutWeightGen.reinterpret(ValueLayout.JAVA_LONG.byteSize());
            long currentGen = genSeg.get(ValueLayout.JAVA_LONG, 0L);
            ApplyStepOutput out = Objects.requireNonNull(
                    cb.apply(
                            sampleGrads,
                            learningRate,
                            hasMaxGradNorm ? maxGradNorm : null,
                            currentGen),
                    "ApplyStepOutput");
            if (!Double.isFinite(out.gradNorm())) {
                return SynopStatus.ERR_NON_FINITE.code();
            }
            outGradNorm.reinterpret(ValueLayout.JAVA_DOUBLE.byteSize())
                    .set(ValueLayout.JAVA_DOUBLE, 0L, out.gradNorm());
            genSeg.set(ValueLayout.JAVA_LONG, 0L, out.nextWeightGeneration());
            return SynopStatus.OK.code();
        } catch (Throwable t) {
            return statusFromThrowable(t);
        }
    }

    @SuppressWarnings("restricted")
    private static int rolloutTrampoline(
            RolloutSampleCallback cb,
            long promptId,
            MemorySegment promptPtr,
            long promptLen,
            long groupMemberIdx,
            MemorySegment userData,
            MemorySegment outResponseIds,
            MemorySegment outOldLogProbs,
            MemorySegment outRefLogProbs,
            MemorySegment outValues,
            long maxResponseLen,
            MemorySegment outResponseLen,
            MemorySegment outHasRef,
            MemorySegment outHasValues) {
        try {
            int[] promptIds = readIntArray(promptPtr, promptLen);
            int maxLen = Math.toIntExact(maxResponseLen);
            RolloutSampleOutput out = Objects.requireNonNull(
                    cb.generate(promptId, promptIds, Math.toIntExact(groupMemberIdx), maxLen),
                    "RolloutSampleOutput");
            int[] respIds = out.responseIds();
            float[] oldLps = out.oldLogProbs();
            if (respIds == null || oldLps == null || respIds.length == 0
                    || respIds.length > maxLen || oldLps.length != respIds.length) {
                return SynopStatus.ERR_INVALID_ARG.code();
            }
            int len = respIds.length;
            MemorySegment dstResp = outResponseIds.reinterpret((long) len * ValueLayout.JAVA_INT.byteSize());
            MemorySegment.copy(respIds, 0, dstResp, ValueLayout.JAVA_INT, 0L, len);
            MemorySegment dstOld = outOldLogProbs.reinterpret((long) len * ValueLayout.JAVA_FLOAT.byteSize());
            MemorySegment.copy(oldLps, 0, dstOld, ValueLayout.JAVA_FLOAT, 0L, len);

            float[] refLps = out.refLogProbs();
            boolean hasRef = refLps != null;
            if (hasRef) {
                if (refLps.length != len) {
                    return SynopStatus.ERR_INVALID_ARG.code();
                }
                MemorySegment dstRef = outRefLogProbs.reinterpret((long) len * ValueLayout.JAVA_FLOAT.byteSize());
                MemorySegment.copy(refLps, 0, dstRef, ValueLayout.JAVA_FLOAT, 0L, len);
            }
            outHasRef.reinterpret(ValueLayout.JAVA_BOOLEAN.byteSize())
                    .set(ValueLayout.JAVA_BOOLEAN, 0L, hasRef);

            float[] vals = out.values();
            boolean hasVals = vals != null;
            if (hasVals) {
                if (vals.length != len) {
                    return SynopStatus.ERR_INVALID_ARG.code();
                }
                MemorySegment dstVals = outValues.reinterpret((long) len * ValueLayout.JAVA_FLOAT.byteSize());
                MemorySegment.copy(vals, 0, dstVals, ValueLayout.JAVA_FLOAT, 0L, len);
            }
            outHasValues.reinterpret(ValueLayout.JAVA_BOOLEAN.byteSize())
                    .set(ValueLayout.JAVA_BOOLEAN, 0L, hasVals);

            outResponseLen.reinterpret(ValueLayout.JAVA_LONG.byteSize())
                    .set(ValueLayout.JAVA_LONG, 0L, (long) len);
            return SynopStatus.OK.code();
        } catch (Throwable t) {
            return statusFromThrowable(t);
        }
    }

    @SuppressWarnings("restricted")
    private static int envResetTrampoline(
            EnvResetCallback cb,
            long envIdx,
            boolean hasSeed,
            long seed,
            MemorySegment userData,
            MemorySegment outObs,
            long obsDim) {
        try {
            int dim = Math.toIntExact(obsDim);
            float[] obs = cb.reset(Math.toIntExact(envIdx), hasSeed ? seed : null, dim);
            if (obs == null || obs.length != dim) {
                return SynopStatus.ERR_INVALID_ARG.code();
            }
            if (dim > 0) {
                MemorySegment dst = outObs.reinterpret(obsDim * ValueLayout.JAVA_FLOAT.byteSize());
                MemorySegment.copy(obs, 0, dst, ValueLayout.JAVA_FLOAT, 0L, dim);
            }
            return SynopStatus.OK.code();
        } catch (Throwable t) {
            return statusFromThrowable(t);
        }
    }

    @SuppressWarnings("restricted")
    private static int envStepTrampoline(
            EnvStepCallback cb,
            long envIdx,
            MemorySegment actionPtr,
            long actionDim,
            MemorySegment userData,
            MemorySegment outObs,
            long obsDim,
            MemorySegment outReward,
            MemorySegment outTerminated,
            MemorySegment outTruncated) {
        try {
            float[] action = readFloatArray(actionPtr, actionDim);
            int dim = Math.toIntExact(obsDim);
            EnvStepOutput out = Objects.requireNonNull(
                    cb.step(Math.toIntExact(envIdx), action, dim),
                    "EnvStepOutput");
            if (out.obs() == null || out.obs().length != dim) {
                return SynopStatus.ERR_INVALID_ARG.code();
            }
            if (!Float.isFinite(out.reward())) {
                return SynopStatus.ERR_NON_FINITE.code();
            }
            if (dim > 0) {
                MemorySegment dst = outObs.reinterpret(obsDim * ValueLayout.JAVA_FLOAT.byteSize());
                MemorySegment.copy(out.obs(), 0, dst, ValueLayout.JAVA_FLOAT, 0L, dim);
            }
            outReward.reinterpret(ValueLayout.JAVA_FLOAT.byteSize())
                    .set(ValueLayout.JAVA_FLOAT, 0L, out.reward());
            outTerminated.reinterpret(ValueLayout.JAVA_BOOLEAN.byteSize())
                    .set(ValueLayout.JAVA_BOOLEAN, 0L, out.terminated());
            outTruncated.reinterpret(ValueLayout.JAVA_BOOLEAN.byteSize())
                    .set(ValueLayout.JAVA_BOOLEAN, 0L, out.truncated());
            return SynopStatus.OK.code();
        } catch (Throwable t) {
            return statusFromThrowable(t);
        }
    }

    // =========================================================================
    // Low-Level Read Helpers
    // =========================================================================

    @SuppressWarnings("restricted")
    private static int[] readIntArray(MemorySegment ptr, long len) {
        int n = Math.toIntExact(len);
        if (n == 0 || ptr == null || ptr.equals(MemorySegment.NULL)) {
            return new int[0];
        }
        return ptr.reinterpret(len * ValueLayout.JAVA_INT.byteSize()).toArray(ValueLayout.JAVA_INT);
    }

    @SuppressWarnings("restricted")
    private static float[] readFloatArray(MemorySegment ptr, long len) {
        int n = Math.toIntExact(len);
        if (n == 0 || ptr == null || ptr.equals(MemorySegment.NULL)) {
            return new float[0];
        }
        return ptr.reinterpret(len * ValueLayout.JAVA_FLOAT.byteSize()).toArray(ValueLayout.JAVA_FLOAT);
    }

    @SuppressWarnings("restricted")
    private static long[] readLongArray(MemorySegment ptr, long len) {
        int n = Math.toIntExact(len);
        if (n == 0 || ptr == null || ptr.equals(MemorySegment.NULL)) {
            return new long[0];
        }
        return ptr.reinterpret(len * ValueLayout.JAVA_LONG.byteSize()).toArray(ValueLayout.JAVA_LONG);
    }

    private static int statusFromThrowable(Throwable t) {
        if (t instanceof SynopException se) {
            return se.status().code();
        }
        if (t instanceof IllegalArgumentException) {
            return SynopStatus.ERR_INVALID_ARG.code();
        }
        return SynopStatus.ERR_RL.code();
    }
}
