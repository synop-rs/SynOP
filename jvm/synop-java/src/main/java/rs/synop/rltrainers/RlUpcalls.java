package rs.synop.rltrainers;

import java.lang.foreign.Arena;
import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.lang.invoke.MethodHandle;
import java.lang.invoke.MethodHandles;
import java.lang.invoke.MethodType;
import rs.synop.nativeabi.NativeRlTrainers;
import rs.synop.nativeabi.SynopNativeLib;
import rs.synop.rltrainers.RlTrainerTypes.*;
import rs.synop.safety.SynopStatus;

/**
 * Package-private Panama {@link java.lang.foreign.Linker#upcallStub} factories and native
 * marshaling helpers for all 33 C99 callback typedefs used by the 14 promoted RL trainers.
 */
final class RlUpcalls {
    private static final int OK = SynopStatus.OK.code();
    private static final int ERR_RL = SynopStatus.ERR_RL.code();
    private static final int ERR_INVALID_ARG = SynopStatus.ERR_INVALID_ARG.code();
    private static final MethodHandles.Lookup LOOKUP = MethodHandles.lookup();

    private RlUpcalls() {}

    // =========================================================================
    // Low-Level Native Memory Helpers
    // =========================================================================

    private static boolean isInvalidOrDangling(MemorySegment ptr) {
        return ptr == null || ptr.address() < 4096L;
    }

    @SuppressWarnings("restricted")
    private static float[] readFloats(MemorySegment ptr, long len) {
        if (len <= 0L || isInvalidOrDangling(ptr)) {
            return new float[0];
        }
        return ptr.reinterpret(len * Float.BYTES).toArray(ValueLayout.JAVA_FLOAT);
    }

    @SuppressWarnings("restricted")
    private static int[] readInts(MemorySegment ptr, long len) {
        if (len <= 0L || isInvalidOrDangling(ptr)) {
            return new int[0];
        }
        return ptr.reinterpret(len * Integer.BYTES).toArray(ValueLayout.JAVA_INT);
    }

    @SuppressWarnings("restricted")
    private static long[] readLongs(MemorySegment ptr, long len) {
        if (len <= 0L || isInvalidOrDangling(ptr)) {
            return new long[0];
        }
        return ptr.reinterpret(len * Long.BYTES).toArray(ValueLayout.JAVA_LONG);
    }

    @SuppressWarnings("restricted")
    private static byte[] readBytes(MemorySegment ptr, long len) {
        if (len <= 0L || isInvalidOrDangling(ptr)) {
            return new byte[0];
        }
        return ptr.reinterpret(len).toArray(ValueLayout.JAVA_BYTE);
    }

    @SuppressWarnings("restricted")
    private static void writeFloats(MemorySegment ptr, float[] src, int offset, int count) {
        if (count <= 0) {
            return;
        }
        MemorySegment dst = ptr.reinterpret((long) (offset + count) * Float.BYTES);
        MemorySegment.copy(src, 0, dst, ValueLayout.JAVA_FLOAT, (long) offset * Float.BYTES, count);
    }

    @SuppressWarnings("restricted")
    private static void writeInts(MemorySegment ptr, int[] src, int offset, int count) {
        if (count <= 0) {
            return;
        }
        MemorySegment dst = ptr.reinterpret((long) (offset + count) * Integer.BYTES);
        MemorySegment.copy(src, 0, dst, ValueLayout.JAVA_INT, (long) offset * Integer.BYTES, count);
    }

    @SuppressWarnings("restricted")
    private static void writeLongs(MemorySegment ptr, long[] src, int count) {
        if (count <= 0) {
            return;
        }
        MemorySegment dst = ptr.reinterpret((long) count * Long.BYTES);
        MemorySegment.copy(src, 0, dst, ValueLayout.JAVA_LONG, 0L, count);
    }

    @SuppressWarnings("restricted")
    private static void writeFloat(MemorySegment ptr, float value) {
        ptr.reinterpret(Float.BYTES).set(ValueLayout.JAVA_FLOAT, 0L, value);
    }

    @SuppressWarnings("restricted")
    private static void writeDouble(MemorySegment ptr, double value) {
        ptr.reinterpret(Double.BYTES).set(ValueLayout.JAVA_DOUBLE, 0L, value);
    }

    @SuppressWarnings("restricted")
    private static void writeInt(MemorySegment ptr, int value) {
        ptr.reinterpret(Integer.BYTES).set(ValueLayout.JAVA_INT, 0L, value);
    }

    @SuppressWarnings("restricted")
    private static void writeLong(MemorySegment ptr, long value) {
        ptr.reinterpret(Long.BYTES).set(ValueLayout.JAVA_LONG, 0L, value);
    }

    @SuppressWarnings("restricted")
    private static long readLong(MemorySegment ptr) {
        return ptr.reinterpret(Long.BYTES).get(ValueLayout.JAVA_LONG, 0L);
    }

    @SuppressWarnings("restricted")
    private static void writeBool(MemorySegment ptr, boolean value) {
        ptr.reinterpret(1L).set(ValueLayout.JAVA_BOOLEAN, 0L, value);
    }

    private static long sumLongs(long[] values) {
        long sum = 0L;
        for (long v : values) {
            sum += v;
        }
        return sum;
    }

    static MemorySegment allocFloats(Arena arena, float[] values) {
        if (values == null || values.length == 0) {
            return arena.allocate(ValueLayout.JAVA_FLOAT, 1L);
        }
        return arena.allocateFrom(ValueLayout.JAVA_FLOAT, values);
    }

    static MemorySegment allocInts(Arena arena, int[] values) {
        if (values == null || values.length == 0) {
            return arena.allocate(ValueLayout.JAVA_INT, 1L);
        }
        return arena.allocateFrom(ValueLayout.JAVA_INT, values);
    }

    static MemorySegment allocLongs(Arena arena, long[] values) {
        if (values == null || values.length == 0) {
            return arena.allocate(ValueLayout.JAVA_LONG, 1L);
        }
        return arena.allocateFrom(ValueLayout.JAVA_LONG, values);
    }

    @SuppressWarnings("restricted")
    private static MemorySegment bindUpcall(
            Arena arena,
            String methodName,
            MethodType methodType,
            Object callback,
            FunctionDescriptor descriptor
    ) {
        try {
            MethodHandle target = LOOKUP.findStatic(RlUpcalls.class, methodName, methodType)
                    .bindTo(callback);
            return SynopNativeLib.linker().upcallStub(target, descriptor, arena);
        } catch (ReflectiveOperationException e) {
            throw new ExceptionInInitializerError(e);
        }
    }

    // =========================================================================
    // Shared Upcalls (4): DropFn, ApplyStepFn, EnvResetFn, EnvStepFn
    // =========================================================================

    static MemorySegment dropStub(Arena arena, Runnable onDrop) {
        if (onDrop == null) {
            return MemorySegment.NULL;
        }
        return bindUpcall(
                arena,
                "trampolineDrop",
                MethodType.methodType(void.class, Runnable.class, MemorySegment.class),
                onDrop,
                NativeRlTrainers.DROP_FN_DESC);
    }

    private static void trampolineDrop(Runnable onDrop, MemorySegment userData) {
        try {
            onDrop.run();
        } catch (Throwable ignored) {
            // Never unwind across native FFI drop boundary.
        }
    }

    static MemorySegment applyStepStub(Arena arena, ApplyStepCallback cb) {
        return bindUpcall(
                arena,
                "trampolineApplyStep",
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
                        MemorySegment.class),
                cb,
                NativeRlTrainers.APPLY_STEP_FN_DESC);
    }

    private static int trampolineApplyStep(
            ApplyStepCallback cb,
            MemorySegment gradsFlat,
            MemorySegment sampleGradLens,
            long numSamples,
            double learningRate,
            boolean hasMaxGradNorm,
            double maxGradNorm,
            MemorySegment userData,
            MemorySegment outGradNorm,
            MemorySegment inoutWeightGen
    ) {
        try {
            long[] lens = readLongs(sampleGradLens, numSamples);
            float[] grads = readFloats(gradsFlat, sumLongs(lens));
            long currentGen = readLong(inoutWeightGen);
            ApplyStepResult res = cb.apply(new ApplyStepInput(
                    grads, lens, learningRate, hasMaxGradNorm ? maxGradNorm : null, currentGen));
            if (res == null) {
                return ERR_RL;
            }
            writeDouble(outGradNorm, res.gradNorm());
            writeLong(inoutWeightGen, res.weightGeneration());
            return OK;
        } catch (Throwable t) {
            return ERR_RL;
        }
    }

    static MemorySegment envResetStub(Arena arena, EnvResetCallback cb) {
        return bindUpcall(
                arena,
                "trampolineEnvReset",
                MethodType.methodType(
                        int.class,
                        EnvResetCallback.class,
                        long.class,
                        boolean.class,
                        long.class,
                        MemorySegment.class,
                        MemorySegment.class,
                        long.class),
                cb,
                NativeRlTrainers.ENV_RESET_FN_DESC);
    }

    private static int trampolineEnvReset(
            EnvResetCallback cb,
            long envIdx,
            boolean hasSeed,
            long seed,
            MemorySegment userData,
            MemorySegment outObs,
            long obsDim
    ) {
        try {
            float[] obs = cb.reset((int) envIdx, hasSeed ? seed : null, (int) obsDim);
            if (obs == null || obs.length < (int) obsDim) {
                return ERR_INVALID_ARG;
            }
            writeFloats(outObs, obs, 0, (int) obsDim);
            return OK;
        } catch (Throwable t) {
            return ERR_RL;
        }
    }

    static MemorySegment envStepStub(Arena arena, EnvStepCallback cb) {
        return bindUpcall(
                arena,
                "trampolineEnvStep",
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
                        MemorySegment.class),
                cb,
                NativeRlTrainers.ENV_STEP_FN_DESC);
    }

    private static int trampolineEnvStep(
            EnvStepCallback cb,
            long envIdx,
            MemorySegment actionPtr,
            long actionDim,
            MemorySegment userData,
            MemorySegment outObs,
            long obsDim,
            MemorySegment outReward,
            MemorySegment outTerminated,
            MemorySegment outTruncated
    ) {
        try {
            float[] action = readFloats(actionPtr, actionDim);
            EnvStepResult res = cb.step((int) envIdx, action, (int) obsDim);
            if (res == null || res.obs() == null || res.obs().length < (int) obsDim) {
                return ERR_INVALID_ARG;
            }
            writeFloats(outObs, res.obs(), 0, (int) obsDim);
            writeFloat(outReward, res.reward());
            writeBool(outTerminated, res.terminated());
            writeBool(outTruncated, res.truncated());
            return OK;
        } catch (Throwable t) {
            return ERR_RL;
        }
    }

    // =========================================================================
    // 1. Control & World RL Upcalls (14 callbacks)
    // =========================================================================

    static MemorySegment controlActStub(Arena arena, ControlActCallback cb) {
        return bindUpcall(
                arena,
                "trampolineControlAct",
                MethodType.methodType(
                        int.class,
                        ControlActCallback.class,
                        MemorySegment.class,
                        long.class,
                        MemorySegment.class,
                        MemorySegment.class,
                        long.class,
                        MemorySegment.class,
                        MemorySegment.class),
                cb,
                NativeRlTrainers.CONTROL_ACT_FN_DESC);
    }

    private static int trampolineControlAct(
            ControlActCallback cb,
            MemorySegment obsPtr,
            long obsDim,
            MemorySegment userData,
            MemorySegment outAction,
            long actionDim,
            MemorySegment outLogProb,
            MemorySegment outValue
    ) {
        try {
            ControlActResult res = cb.act(readFloats(obsPtr, obsDim), (int) actionDim);
            if (res == null || res.action() == null || res.action().length < (int) actionDim) {
                return ERR_INVALID_ARG;
            }
            writeFloats(outAction, res.action(), 0, (int) actionDim);
            writeFloat(outLogProb, res.logProb());
            writeFloat(outValue, res.value());
            return OK;
        } catch (Throwable t) {
            return ERR_RL;
        }
    }

    static MemorySegment controlValueStub(Arena arena, ControlValueCallback cb) {
        return bindUpcall(
                arena,
                "trampolineControlValue",
                MethodType.methodType(
                        int.class,
                        ControlValueCallback.class,
                        MemorySegment.class,
                        long.class,
                        MemorySegment.class,
                        MemorySegment.class),
                cb,
                NativeRlTrainers.CONTROL_VALUE_FN_DESC);
    }

    private static int trampolineControlValue(
            ControlValueCallback cb,
            MemorySegment obsPtr,
            long obsDim,
            MemorySegment userData,
            MemorySegment outValue
    ) {
        try {
            writeFloat(outValue, cb.value(readFloats(obsPtr, obsDim)));
            return OK;
        } catch (Throwable t) {
            return ERR_RL;
        }
    }

    static MemorySegment controlEvalStub(Arena arena, ControlEvalCallback cb) {
        return bindUpcall(
                arena,
                "trampolineControlEval",
                MethodType.methodType(
                        int.class,
                        ControlEvalCallback.class,
                        MemorySegment.class,
                        long.class,
                        MemorySegment.class,
                        long.class,
                        MemorySegment.class,
                        MemorySegment.class,
                        MemorySegment.class,
                        MemorySegment.class),
                cb,
                NativeRlTrainers.CONTROL_EVAL_FN_DESC);
    }

    private static int trampolineControlEval(
            ControlEvalCallback cb,
            MemorySegment obsPtr,
            long obsDim,
            MemorySegment actionPtr,
            long actionDim,
            MemorySegment userData,
            MemorySegment outLogProb,
            MemorySegment outValue,
            MemorySegment outEntropy
    ) {
        try {
            ControlEvalResult res = cb.eval(readFloats(obsPtr, obsDim), readFloats(actionPtr, actionDim));
            if (res == null) {
                return ERR_RL;
            }
            writeFloat(outLogProb, res.logProb());
            writeFloat(outValue, res.value());
            writeFloat(outEntropy, res.entropy());
            return OK;
        } catch (Throwable t) {
            return ERR_RL;
        }
    }

    static MemorySegment controlUpdateStub(Arena arena, ControlUpdateCallback cb) {
        return bindUpcall(
                arena,
                "trampolineControlUpdate",
                MethodType.methodType(
                        int.class,
                        ControlUpdateCallback.class,
                        MemorySegment.class,
                        long.class,
                        MemorySegment.class,
                        long.class,
                        MemorySegment.class,
                        MemorySegment.class,
                        long.class,
                        double.class,
                        double.class,
                        boolean.class,
                        double.class,
                        MemorySegment.class,
                        MemorySegment.class,
                        MemorySegment.class),
                cb,
                NativeRlTrainers.CONTROL_UPDATE_FN_DESC);
    }

    private static int trampolineControlUpdate(
            ControlUpdateCallback cb,
            MemorySegment obsFlat,
            long obsDim,
            MemorySegment actionsFlat,
            long actionStride,
            MemorySegment logProbGrads,
            MemorySegment returnsPtr,
            long count,
            double vfCoef,
            double learningRate,
            boolean hasMaxGradNorm,
            double maxGradNorm,
            MemorySegment userData,
            MemorySegment outGradNorm,
            MemorySegment inoutWeightGen
    ) {
        try {
            long currentGen = readLong(inoutWeightGen);
            ApplyStepResult res = cb.update(new ControlUpdateInput(
                    readFloats(obsFlat, count * obsDim),
                    (int) obsDim,
                    readFloats(actionsFlat, count * actionStride),
                    (int) actionStride,
                    readFloats(logProbGrads, count),
                    readFloats(returnsPtr, count),
                    (int) count,
                    vfCoef,
                    learningRate,
                    hasMaxGradNorm ? maxGradNorm : null,
                    currentGen));
            if (res == null) {
                return ERR_RL;
            }
            writeDouble(outGradNorm, res.gradNorm());
            writeLong(inoutWeightGen, res.weightGeneration());
            return OK;
        } catch (Throwable t) {
            return ERR_RL;
        }
    }

    static MemorySegment sacSampleStub(Arena arena, SacSampleCallback cb) {
        return bindUpcall(
                arena,
                "trampolineSacSample",
                MethodType.methodType(
                        int.class,
                        SacSampleCallback.class,
                        MemorySegment.class,
                        long.class,
                        boolean.class,
                        MemorySegment.class,
                        MemorySegment.class,
                        long.class,
                        MemorySegment.class),
                cb,
                NativeRlTrainers.SAC_SAMPLE_FN_DESC);
    }

    private static int trampolineSacSample(
            SacSampleCallback cb,
            MemorySegment obsPtr,
            long obsDim,
            boolean deterministic,
            MemorySegment userData,
            MemorySegment outAction,
            long actionDim,
            MemorySegment outLogProb
    ) {
        try {
            SacSampleResult res = cb.sample(readFloats(obsPtr, obsDim), deterministic, (int) actionDim);
            if (res == null || res.action() == null || res.action().length < (int) actionDim) {
                return ERR_INVALID_ARG;
            }
            writeFloats(outAction, res.action(), 0, (int) actionDim);
            writeFloat(outLogProb, res.logProb());
            return OK;
        } catch (Throwable t) {
            return ERR_RL;
        }
    }

    static MemorySegment sacEvalQStub(Arena arena, SacEvalQCallback cb) {
        return bindUpcall(
                arena,
                "trampolineSacEvalQ",
                MethodType.methodType(
                        int.class,
                        SacEvalQCallback.class,
                        MemorySegment.class,
                        long.class,
                        MemorySegment.class,
                        long.class,
                        MemorySegment.class,
                        MemorySegment.class,
                        MemorySegment.class),
                cb,
                NativeRlTrainers.SAC_EVAL_Q_FN_DESC);
    }

    private static int trampolineSacEvalQ(
            SacEvalQCallback cb,
            MemorySegment obsPtr,
            long obsDim,
            MemorySegment actionPtr,
            long actionDim,
            MemorySegment userData,
            MemorySegment outQ1,
            MemorySegment outQ2
    ) {
        try {
            SacQPair res = cb.evalQ(readFloats(obsPtr, obsDim), readFloats(actionPtr, actionDim));
            if (res == null) {
                return ERR_RL;
            }
            writeFloat(outQ1, res.q1());
            writeFloat(outQ2, res.q2());
            return OK;
        } catch (Throwable t) {
            return ERR_RL;
        }
    }

    static MemorySegment sacUpdateCriticsStub(Arena arena, SacUpdateCriticsCallback cb) {
        return bindUpcall(
                arena,
                "trampolineSacUpdateCritics",
                MethodType.methodType(
                        int.class,
                        SacUpdateCriticsCallback.class,
                        MemorySegment.class,
                        long.class,
                        MemorySegment.class,
                        long.class,
                        MemorySegment.class,
                        MemorySegment.class,
                        long.class,
                        double.class,
                        MemorySegment.class,
                        MemorySegment.class,
                        MemorySegment.class),
                cb,
                NativeRlTrainers.SAC_UPDATE_CRITICS_FN_DESC);
    }

    private static int trampolineSacUpdateCritics(
            SacUpdateCriticsCallback cb,
            MemorySegment obsFlat,
            long obsDim,
            MemorySegment actionsFlat,
            long actionDim,
            MemorySegment targets,
            MemorySegment isWeights,
            long count,
            double learningRate,
            MemorySegment userData,
            MemorySegment outGradNorm,
            MemorySegment inoutWeightGen
    ) {
        try {
            long currentGen = readLong(inoutWeightGen);
            ApplyStepResult res = cb.updateCritics(new SacCriticsUpdateInput(
                    readFloats(obsFlat, count * obsDim),
                    (int) obsDim,
                    readFloats(actionsFlat, count * actionDim),
                    (int) actionDim,
                    readFloats(targets, count),
                    readFloats(isWeights, count),
                    (int) count,
                    learningRate,
                    currentGen));
            if (res == null) {
                return ERR_RL;
            }
            writeDouble(outGradNorm, res.gradNorm());
            writeLong(inoutWeightGen, res.weightGeneration());
            return OK;
        } catch (Throwable t) {
            return ERR_RL;
        }
    }

    static MemorySegment sacUpdateActorStub(Arena arena, SacUpdateActorCallback cb) {
        return bindUpcall(
                arena,
                "trampolineSacUpdateActor",
                MethodType.methodType(
                        int.class,
                        SacUpdateActorCallback.class,
                        MemorySegment.class,
                        long.class,
                        long.class,
                        double.class,
                        double.class,
                        MemorySegment.class,
                        MemorySegment.class,
                        MemorySegment.class),
                cb,
                NativeRlTrainers.SAC_UPDATE_ACTOR_FN_DESC);
    }

    private static int trampolineSacUpdateActor(
            SacUpdateActorCallback cb,
            MemorySegment obsFlat,
            long obsDim,
            long count,
            double alpha,
            double learningRate,
            MemorySegment userData,
            MemorySegment outGradNorm,
            MemorySegment inoutWeightGen
    ) {
        try {
            long currentGen = readLong(inoutWeightGen);
            ApplyStepResult res = cb.updateActor(new SacActorUpdateInput(
                    readFloats(obsFlat, count * obsDim),
                    (int) obsDim,
                    (int) count,
                    alpha,
                    learningRate,
                    currentGen));
            if (res == null) {
                return ERR_RL;
            }
            writeDouble(outGradNorm, res.gradNorm());
            writeLong(inoutWeightGen, res.weightGeneration());
            return OK;
        } catch (Throwable t) {
            return ERR_RL;
        }
    }

    static MemorySegment softTargetUpdateStub(Arena arena, SoftTargetUpdateCallback cb) {
        return bindUpcall(
                arena,
                "trampolineSoftTargetUpdate",
                MethodType.methodType(
                        int.class,
                        SoftTargetUpdateCallback.class,
                        double.class,
                        MemorySegment.class),
                cb,
                NativeRlTrainers.SOFT_TARGET_UPDATE_FN_DESC);
    }

    private static int trampolineSoftTargetUpdate(
            SoftTargetUpdateCallback cb,
            double tau,
            MemorySegment userData
    ) {
        try {
            cb.updateTarget(tau);
            return OK;
        } catch (Throwable t) {
            return ERR_RL;
        }
    }

    static MemorySegment dqnQValuesStub(Arena arena, DqnQValuesCallback cb) {
        return bindUpcall(
                arena,
                "trampolineDqnQValues",
                MethodType.methodType(
                        int.class,
                        DqnQValuesCallback.class,
                        MemorySegment.class,
                        long.class,
                        MemorySegment.class,
                        MemorySegment.class,
                        long.class),
                cb,
                NativeRlTrainers.DQN_Q_VALUES_FN_DESC);
    }

    private static int trampolineDqnQValues(
            DqnQValuesCallback cb,
            MemorySegment obsPtr,
            long obsDim,
            MemorySegment userData,
            MemorySegment outQValues,
            long numActions
    ) {
        try {
            float[] qVals = cb.qValues(readFloats(obsPtr, obsDim), (int) numActions);
            if (qVals == null || qVals.length < (int) numActions) {
                return ERR_INVALID_ARG;
            }
            writeFloats(outQValues, qVals, 0, (int) numActions);
            return OK;
        } catch (Throwable t) {
            return ERR_RL;
        }
    }

    static MemorySegment dqnUpdateStub(Arena arena, DqnUpdateCallback cb) {
        return bindUpcall(
                arena,
                "trampolineDqnUpdate",
                MethodType.methodType(
                        int.class,
                        DqnUpdateCallback.class,
                        MemorySegment.class,
                        long.class,
                        MemorySegment.class,
                        MemorySegment.class,
                        MemorySegment.class,
                        long.class,
                        double.class,
                        double.class,
                        MemorySegment.class,
                        MemorySegment.class,
                        MemorySegment.class),
                cb,
                NativeRlTrainers.DQN_UPDATE_FN_DESC);
    }

    private static int trampolineDqnUpdate(
            DqnUpdateCallback cb,
            MemorySegment obsFlat,
            long obsDim,
            MemorySegment actionsPtr,
            MemorySegment targetsPtr,
            MemorySegment isWeightsPtr,
            long count,
            double huberDelta,
            double learningRate,
            MemorySegment userData,
            MemorySegment outGradNorm,
            MemorySegment inoutWeightGen
    ) {
        try {
            long currentGen = readLong(inoutWeightGen);
            ApplyStepResult res = cb.updateQ(new DqnUpdateInput(
                    readFloats(obsFlat, count * obsDim),
                    (int) obsDim,
                    readInts(actionsPtr, count),
                    readFloats(targetsPtr, count),
                    readFloats(isWeightsPtr, count),
                    (int) count,
                    huberDelta,
                    learningRate,
                    currentGen));
            if (res == null) {
                return ERR_RL;
            }
            writeDouble(outGradNorm, res.gradNorm());
            writeLong(inoutWeightGen, res.weightGeneration());
            return OK;
        } catch (Throwable t) {
            return ERR_RL;
        }
    }

    static MemorySegment worldUpdateStub(Arena arena, WorldUpdateCallback cb) {
        return bindUpcall(
                arena,
                "trampolineWorldUpdate",
                MethodType.methodType(
                        int.class,
                        WorldUpdateCallback.class,
                        MemorySegment.class,
                        long.class,
                        MemorySegment.class,
                        long.class,
                        MemorySegment.class,
                        MemorySegment.class,
                        MemorySegment.class,
                        long.class,
                        double.class,
                        MemorySegment.class,
                        MemorySegment.class),
                cb,
                NativeRlTrainers.WORLD_UPDATE_FN_DESC);
    }

    @SuppressWarnings("restricted")
    private static int trampolineWorldUpdate(
            WorldUpdateCallback cb,
            MemorySegment obsFlat,
            long obsDim,
            MemorySegment actionsFlat,
            long actionDim,
            MemorySegment rewardsPtr,
            MemorySegment nextObsFlat,
            MemorySegment terminatedPtr,
            long count,
            double learningRate,
            MemorySegment userData,
            MemorySegment outStatsPtr
    ) {
        try {
            WorldModelUpdateStats stats = cb.updateWorldModel(new WorldUpdateInput(
                    readFloats(obsFlat, count * obsDim),
                    (int) obsDim,
                    readFloats(actionsFlat, count * actionDim),
                    (int) actionDim,
                    readFloats(rewardsPtr, count),
                    readFloats(nextObsFlat, count * obsDim),
                    readBytes(terminatedPtr, count),
                    (int) count,
                    learningRate));
            if (stats == null) {
                return ERR_RL;
            }
            stats.writeTo(outStatsPtr.reinterpret(NativeRlTrainers.WORLD_MODEL_UPDATE_STATS_LAYOUT.byteSize()));
            return OK;
        } catch (Throwable t) {
            return ERR_RL;
        }
    }

    static MemorySegment worldImagineStub(Arena arena, WorldImagineCallback cb) {
        return bindUpcall(
                arena,
                "trampolineWorldImagine",
                MethodType.methodType(
                        int.class,
                        WorldImagineCallback.class,
                        MemorySegment.class,
                        long.class,
                        long.class,
                        long.class,
                        long.class,
                        long.class,
                        MemorySegment.class,
                        MemorySegment.class,
                        MemorySegment.class,
                        MemorySegment.class,
                        MemorySegment.class,
                        MemorySegment.class,
                        MemorySegment.class),
                cb,
                NativeRlTrainers.WORLD_IMAGINE_FN_DESC);
    }

    private static int trampolineWorldImagine(
            WorldImagineCallback cb,
            MemorySegment startObsFlat,
            long batchSize,
            long obsDim,
            long horizon,
            long latentDim,
            long actionDim,
            MemorySegment userData,
            MemorySegment outLatentsFlat,
            MemorySegment outActionsFlat,
            MemorySegment outRewardsFlat,
            MemorySegment outContinuesFlat,
            MemorySegment outValuesFlat,
            MemorySegment outLogProbsFlat
    ) {
        try {
            WorldImagineOutput out = cb.imagine(
                    readFloats(startObsFlat, batchSize * obsDim),
                    (int) batchSize,
                    (int) obsDim,
                    (int) horizon,
                    (int) latentDim,
                    (int) actionDim);
            int bh = (int) (batchSize * horizon);
            int bhLat = bh * (int) latentDim;
            int bhAct = bh * (int) actionDim;
            if (out == null
                    || out.latentsFlat().length < bhLat
                    || out.actionsFlat().length < bhAct
                    || out.rewardsFlat().length < bh
                    || out.continuesFlat().length < bh
                    || out.valuesFlat().length < bh
                    || out.logProbsFlat().length < bh) {
                return ERR_INVALID_ARG;
            }
            writeFloats(outLatentsFlat, out.latentsFlat(), 0, bhLat);
            writeFloats(outActionsFlat, out.actionsFlat(), 0, bhAct);
            writeFloats(outRewardsFlat, out.rewardsFlat(), 0, bh);
            writeFloats(outContinuesFlat, out.continuesFlat(), 0, bh);
            writeFloats(outValuesFlat, out.valuesFlat(), 0, bh);
            writeFloats(outLogProbsFlat, out.logProbsFlat(), 0, bh);
            return OK;
        } catch (Throwable t) {
            return ERR_RL;
        }
    }

    static MemorySegment worldUpdateAcStub(Arena arena, WorldUpdateAcCallback cb) {
        return bindUpcall(
                arena,
                "trampolineWorldUpdateAc",
                MethodType.methodType(
                        int.class,
                        WorldUpdateAcCallback.class,
                        MemorySegment.class,
                        MemorySegment.class,
                        MemorySegment.class,
                        long.class,
                        long.class,
                        long.class,
                        double.class,
                        MemorySegment.class,
                        MemorySegment.class,
                        MemorySegment.class,
                        MemorySegment.class,
                        MemorySegment.class),
                cb,
                NativeRlTrainers.WORLD_UPDATE_AC_FN_DESC);
    }

    private static int trampolineWorldUpdateAc(
            WorldUpdateAcCallback cb,
            MemorySegment latentsFlat,
            MemorySegment lambdaReturnsFlat,
            MemorySegment advantagesFlat,
            long batchSize,
            long horizon,
            long latentDim,
            double learningRate,
            MemorySegment userData,
            MemorySegment outActorLoss,
            MemorySegment outCriticLoss,
            MemorySegment outGradNorm,
            MemorySegment inoutWeightGen
    ) {
        try {
            long bh = batchSize * horizon;
            long currentGen = readLong(inoutWeightGen);
            WorldUpdateAcResult res = cb.updateActorCritic(new WorldUpdateAcInput(
                    readFloats(latentsFlat, bh * latentDim),
                    readFloats(lambdaReturnsFlat, bh),
                    readFloats(advantagesFlat, bh),
                    (int) batchSize,
                    (int) horizon,
                    (int) latentDim,
                    learningRate,
                    currentGen));
            if (res == null) {
                return ERR_RL;
            }
            writeDouble(outActorLoss, res.actorLoss());
            writeDouble(outCriticLoss, res.criticLoss());
            writeDouble(outGradNorm, res.gradNorm());
            writeLong(inoutWeightGen, res.weightGeneration());
            return OK;
        } catch (Throwable t) {
            return ERR_RL;
        }
    }

    // =========================================================================
    // 2. Diffusion / Flow Upcalls (4 callbacks)
    // =========================================================================

    static MemorySegment denoisingVecStub(Arena arena, DenoisingVecCallback cb) {
        if (cb == null) {
            return MemorySegment.NULL;
        }
        return bindUpcall(
                arena,
                "trampolineDenoisingVec",
                MethodType.methodType(
                        int.class,
                        DenoisingVecCallback.class,
                        long.class,
                        long.class,
                        MemorySegment.class,
                        long.class,
                        MemorySegment.class,
                        MemorySegment.class,
                        long.class,
                        MemorySegment.class,
                        long.class,
                        MemorySegment.class,
                        MemorySegment.class,
                        long.class),
                cb,
                NativeRlTrainers.DENOISING_VEC_FN_DESC);
    }

    private static int trampolineDenoisingVec(
            DenoisingVecCallback cb,
            long sampleId,
            long groupId,
            MemorySegment timestepsPtr,
            long numSteps,
            MemorySegment stepLogProbsPtr,
            MemorySegment finalSamplePtr,
            long sampleLen,
            MemorySegment promptEmbPtr,
            long condLen,
            MemorySegment userData,
            MemorySegment outValues,
            long outLen
    ) {
        try {
            DenoisingSampleView view = new DenoisingSampleView(
                    sampleId,
                    groupId,
                    readFloats(timestepsPtr, numSteps),
                    readFloats(stepLogProbsPtr, numSteps),
                    readFloats(finalSamplePtr, sampleLen),
                    readFloats(promptEmbPtr, condLen));
            float[] vals = cb.eval(view, (int) outLen);
            if (vals == null || vals.length < (int) outLen) {
                return ERR_INVALID_ARG;
            }
            writeFloats(outValues, vals, 0, (int) outLen);
            return OK;
        } catch (Throwable t) {
            return ERR_RL;
        }
    }

    static MemorySegment denoisingRolloutStub(Arena arena, DenoisingRolloutCallback cb) {
        return bindUpcall(
                arena,
                "trampolineDenoisingRollout",
                MethodType.methodType(
                        int.class,
                        DenoisingRolloutCallback.class,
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
                        MemorySegment.class,
                        long.class,
                        MemorySegment.class),
                cb,
                NativeRlTrainers.DENOISING_ROLLOUT_FN_DESC);
    }

    private static int trampolineDenoisingRollout(
            DenoisingRolloutCallback cb,
            long promptId,
            MemorySegment condPtr,
            long condLen,
            long groupMemberIdx,
            MemorySegment userData,
            MemorySegment outLatentShape,
            MemorySegment outTimesteps,
            MemorySegment outStepLogProbs,
            MemorySegment outStepRefLogProbs,
            long maxSteps,
            MemorySegment outNumSteps,
            MemorySegment outHasRef,
            MemorySegment outFinalSample,
            long maxSampleLen,
            MemorySegment outSampleLen
    ) {
        try {
            DenoisingRolloutOutput o = cb.rollout(promptId, readFloats(condPtr, condLen), (int) groupMemberIdx);
            if (o == null || o.timesteps() == null || o.stepLogProbs() == null) {
                return ERR_INVALID_ARG;
            }
            int numSteps = o.timesteps().length;
            if (numSteps <= 0 || numSteps > (int) maxSteps || o.stepLogProbs().length < numSteps) {
                return ERR_INVALID_ARG;
            }
            if (o.latentShape() != null && o.latentShape().length >= 5) {
                writeLongs(outLatentShape, o.latentShape(), 5);
            }
            writeFloats(outTimesteps, o.timesteps(), 0, numSteps);
            writeFloats(outStepLogProbs, o.stepLogProbs(), 0, numSteps);
            boolean hasRef = o.stepRefLogProbs() != null && o.stepRefLogProbs().length >= numSteps;
            if (hasRef) {
                writeFloats(outStepRefLogProbs, o.stepRefLogProbs(), 0, numSteps);
            }
            writeLong(outNumSteps, numSteps);
            writeBool(outHasRef, hasRef);
            int sampleLen = o.finalSample() == null ? 0 : o.finalSample().length;
            if (sampleLen > (int) maxSampleLen) {
                return ERR_INVALID_ARG;
            }
            if (sampleLen > 0) {
                writeFloats(outFinalSample, o.finalSample(), 0, sampleLen);
            }
            writeLong(outSampleLen, sampleLen);
            return OK;
        } catch (Throwable t) {
            return ERR_RL;
        }
    }

    static MemorySegment denoisingRewardStub(Arena arena, DenoisingRewardCallback cb) {
        return bindUpcall(
                arena,
                "trampolineDenoisingReward",
                MethodType.methodType(
                        int.class,
                        DenoisingRewardCallback.class,
                        long.class,
                        long.class,
                        MemorySegment.class,
                        long.class,
                        MemorySegment.class,
                        long.class,
                        MemorySegment.class,
                        MemorySegment.class),
                cb,
                NativeRlTrainers.DENOISING_REWARD_FN_DESC);
    }

    private static int trampolineDenoisingReward(
            DenoisingRewardCallback cb,
            long sampleId,
            long groupId,
            MemorySegment finalSamplePtr,
            long sampleLen,
            MemorySegment promptEmbPtr,
            long condLen,
            MemorySegment userData,
            MemorySegment outScore
    ) {
        try {
            float score = cb.score(
                    sampleId,
                    groupId,
                    readFloats(finalSamplePtr, sampleLen),
                    readFloats(promptEmbPtr, condLen));
            writeFloat(outScore, score);
            return OK;
        } catch (Throwable t) {
            return ERR_RL;
        }
    }

    static MemorySegment diffRewardStub(Arena arena, DiffRewardCallback cb) {
        return bindUpcall(
                arena,
                "trampolineDiffReward",
                MethodType.methodType(
                        int.class,
                        DiffRewardCallback.class,
                        MemorySegment.class,
                        long.class,
                        MemorySegment.class,
                        long.class,
                        MemorySegment.class,
                        long.class,
                        MemorySegment.class,
                        MemorySegment.class,
                        MemorySegment.class),
                cb,
                NativeRlTrainers.DIFF_REWARD_FN_DESC);
    }

    private static int trampolineDiffReward(
            DiffRewardCallback cb,
            MemorySegment predPtr,
            long predLen,
            MemorySegment finalSamplePtr,
            long sampleLen,
            MemorySegment promptEmbPtr,
            long condLen,
            MemorySegment userData,
            MemorySegment outReward,
            MemorySegment outGrad
    ) {
        try {
            DiffRewardResult res = cb.evaluate(
                    readFloats(predPtr, predLen),
                    readFloats(finalSamplePtr, sampleLen),
                    readFloats(promptEmbPtr, condLen));
            if (res == null || res.grad() == null || res.grad().length < (int) predLen) {
                return ERR_INVALID_ARG;
            }
            writeFloat(outReward, res.reward());
            writeFloats(outGrad, res.grad(), 0, (int) predLen);
            return OK;
        } catch (Throwable t) {
            return ERR_RL;
        }
    }

    // =========================================================================
    // 3. Video RL Upcalls (3 callbacks)
    // =========================================================================

    static MemorySegment videoRolloutStub(Arena arena, VideoRolloutCallback cb) {
        return bindUpcall(
                arena,
                "trampolineVideoRollout",
                MethodType.methodType(
                        int.class,
                        VideoRolloutCallback.class,
                        long.class,
                        MemorySegment.class,
                        long.class,
                        long.class,
                        MemorySegment.class,
                        MemorySegment.class,
                        MemorySegment.class,
                        MemorySegment.class,
                        long.class,
                        MemorySegment.class,
                        MemorySegment.class,
                        MemorySegment.class,
                        long.class,
                        long.class,
                        MemorySegment.class,
                        MemorySegment.class),
                cb,
                NativeRlTrainers.VIDEO_ROLLOUT_FN_DESC);
    }

    private static int trampolineVideoRollout(
            VideoRolloutCallback cb,
            long promptId,
            MemorySegment condPtr,
            long condLen,
            long groupMemberIdx,
            MemorySegment userData,
            MemorySegment outLatentShape,
            MemorySegment outChunkLogProbs,
            MemorySegment outChunkRefLogProbs,
            long maxChunks,
            MemorySegment outNumChunks,
            MemorySegment outHasRef,
            MemorySegment outFrameLatentsFlat,
            long maxFrames,
            long frameLatentDim,
            MemorySegment outNumFrames,
            MemorySegment outFps
    ) {
        try {
            VideoRolloutOutput o = cb.rollout(
                    promptId, readFloats(condPtr, condLen), (int) groupMemberIdx, (int) frameLatentDim);
            if (o == null || o.chunkLogProbs() == null || o.frameLatentsFlat() == null) {
                return ERR_INVALID_ARG;
            }
            int numChunks = o.chunkLogProbs().length;
            if (numChunks <= 0 || numChunks > (int) maxChunks) {
                return ERR_INVALID_ARG;
            }
            int numFrames = o.numFrames();
            int neededFrameFloats = numFrames * (int) frameLatentDim;
            if (numFrames <= 0 || numFrames > (int) maxFrames || o.frameLatentsFlat().length < neededFrameFloats) {
                return ERR_INVALID_ARG;
            }
            if (o.latentShape() != null && o.latentShape().length >= 5) {
                writeLongs(outLatentShape, o.latentShape(), 5);
            }
            writeFloats(outChunkLogProbs, o.chunkLogProbs(), 0, numChunks);
            boolean hasRef = o.chunkRefLogProbs() != null && o.chunkRefLogProbs().length >= numChunks;
            if (hasRef) {
                writeFloats(outChunkRefLogProbs, o.chunkRefLogProbs(), 0, numChunks);
            }
            writeLong(outNumChunks, numChunks);
            writeBool(outHasRef, hasRef);
            writeFloats(outFrameLatentsFlat, o.frameLatentsFlat(), 0, neededFrameFloats);
            writeLong(outNumFrames, numFrames);
            writeFloat(outFps, o.fps());
            return OK;
        } catch (Throwable t) {
            return ERR_RL;
        }
    }

    static MemorySegment videoVecStub(Arena arena, VideoVecCallback cb) {
        if (cb == null) {
            return MemorySegment.NULL;
        }
        return bindUpcall(
                arena,
                "trampolineVideoVec",
                MethodType.methodType(
                        int.class,
                        VideoVecCallback.class,
                        long.class,
                        long.class,
                        MemorySegment.class,
                        long.class,
                        MemorySegment.class,
                        long.class,
                        long.class,
                        MemorySegment.class,
                        long.class,
                        MemorySegment.class,
                        MemorySegment.class,
                        long.class),
                cb,
                NativeRlTrainers.VIDEO_VEC_FN_DESC);
    }

    private static int trampolineVideoVec(
            VideoVecCallback cb,
            long sampleId,
            long groupId,
            MemorySegment chunkLogProbsPtr,
            long numChunks,
            MemorySegment frameLatentsFlatPtr,
            long numFrames,
            long frameLatentDim,
            MemorySegment condPtr,
            long condLen,
            MemorySegment userData,
            MemorySegment outValues,
            long outLen
    ) {
        try {
            VideoSampleView view = new VideoSampleView(
                    sampleId,
                    groupId,
                    readFloats(chunkLogProbsPtr, numChunks),
                    readFloats(frameLatentsFlatPtr, numFrames * frameLatentDim),
                    (int) numFrames,
                    (int) frameLatentDim,
                    readFloats(condPtr, condLen));
            float[] vals = cb.eval(view, (int) outLen);
            if (vals == null || vals.length < (int) outLen) {
                return ERR_INVALID_ARG;
            }
            writeFloats(outValues, vals, 0, (int) outLen);
            return OK;
        } catch (Throwable t) {
            return ERR_RL;
        }
    }

    static MemorySegment videoRewardStub(Arena arena, VideoRewardCallback cb) {
        return bindUpcall(
                arena,
                "trampolineVideoReward",
                MethodType.methodType(
                        int.class,
                        VideoRewardCallback.class,
                        long.class,
                        long.class,
                        MemorySegment.class,
                        long.class,
                        long.class,
                        MemorySegment.class,
                        long.class,
                        float.class,
                        MemorySegment.class,
                        MemorySegment.class),
                cb,
                NativeRlTrainers.VIDEO_REWARD_FN_DESC);
    }

    private static int trampolineVideoReward(
            VideoRewardCallback cb,
            long sampleId,
            long groupId,
            MemorySegment frameLatentsFlatPtr,
            long numFrames,
            long frameLatentDim,
            MemorySegment condPtr,
            long condLen,
            float fps,
            MemorySegment userData,
            MemorySegment outScore
    ) {
        try {
            float score = cb.score(
                    sampleId,
                    groupId,
                    readFloats(frameLatentsFlatPtr, numFrames * frameLatentDim),
                    (int) numFrames,
                    (int) frameLatentDim,
                    readFloats(condPtr, condLen),
                    fps);
            writeFloat(outScore, score);
            return OK;
        } catch (Throwable t) {
            return ERR_RL;
        }
    }

    // =========================================================================
    // 4. Audio LM Upcalls (3 callbacks)
    // =========================================================================

    static MemorySegment audioLmRolloutStub(Arena arena, AudioLmRolloutCallback cb) {
        return bindUpcall(
                arena,
                "trampolineAudioLmRollout",
                MethodType.methodType(
                        int.class,
                        AudioLmRolloutCallback.class,
                        long.class,
                        MemorySegment.class,
                        long.class,
                        long.class,
                        MemorySegment.class,
                        MemorySegment.class,
                        MemorySegment.class,
                        MemorySegment.class,
                        long.class,
                        MemorySegment.class,
                        MemorySegment.class,
                        MemorySegment.class,
                        MemorySegment.class,
                        long.class,
                        long.class,
                        MemorySegment.class,
                        MemorySegment.class,
                        MemorySegment.class,
                        MemorySegment.class),
                cb,
                NativeRlTrainers.AUDIO_LM_ROLLOUT_FN_DESC);
    }

    private static int trampolineAudioLmRollout(
            AudioLmRolloutCallback cb,
            long promptId,
            MemorySegment promptTokensPtr,
            long promptLen,
            long groupMemberIdx,
            MemorySegment userData,
            MemorySegment outTextIds,
            MemorySegment outTextOldLps,
            MemorySegment outTextRefLps,
            long maxTextLen,
            MemorySegment outTextLen,
            MemorySegment outCbTokensFlat,
            MemorySegment outCbOldLpsFlat,
            MemorySegment outCbRefLpsFlat,
            long numCodebooks,
            long maxAudioFrames,
            MemorySegment outAudioFrames,
            MemorySegment outHasRef,
            MemorySegment outSampleRateHz,
            MemorySegment outFrameRateHz
    ) {
        try {
            AudioLmRolloutOutput o = cb.rollout(
                    promptId,
                    readInts(promptTokensPtr, promptLen),
                    (int) groupMemberIdx,
                    (int) numCodebooks);
            if (o == null) {
                return ERR_INVALID_ARG;
            }
            int textLen = o.textIds() == null ? 0 : o.textIds().length;
            if (textLen > (int) maxTextLen) {
                return ERR_INVALID_ARG;
            }
            if (textLen > 0) {
                if (o.textOldLogProbs() == null || o.textOldLogProbs().length < textLen) {
                    return ERR_INVALID_ARG;
                }
                writeInts(outTextIds, o.textIds(), 0, textLen);
                writeFloats(outTextOldLps, o.textOldLogProbs(), 0, textLen);
            }
            int ncb = (int) numCodebooks;
            int audioFrames = 0;
            if (ncb > 0 && o.codebookTokens() != null && o.codebookTokens().length >= ncb) {
                audioFrames = o.codebookTokens()[0].length;
            }
            if (audioFrames > (int) maxAudioFrames) {
                return ERR_INVALID_ARG;
            }
            boolean hasRef = (textLen == 0 || (o.textRefLogProbs() != null && o.textRefLogProbs().length >= textLen))
                    && (audioFrames == 0 || (o.codebookRefLogProbs() != null && o.codebookRefLogProbs().length >= ncb));
            if (hasRef && textLen > 0) {
                writeFloats(outTextRefLps, o.textRefLogProbs(), 0, textLen);
            }
            if (audioFrames > 0) {
                for (int q = 0; q < ncb; q++) {
                    int rowStart = q * (int) maxAudioFrames;
                    writeInts(outCbTokensFlat, o.codebookTokens()[q], rowStart, audioFrames);
                    writeFloats(outCbOldLpsFlat, o.codebookOldLogProbs()[q], rowStart, audioFrames);
                    if (hasRef) {
                        writeFloats(outCbRefLpsFlat, o.codebookRefLogProbs()[q], rowStart, audioFrames);
                    }
                }
            }
            writeLong(outTextLen, textLen);
            writeLong(outAudioFrames, audioFrames);
            writeBool(outHasRef, hasRef);
            writeInt(outSampleRateHz, o.sampleRateHz() > 0 ? o.sampleRateHz() : 24000);
            writeFloat(outFrameRateHz, o.frameRateHz() > 0.0f ? o.frameRateHz() : 25.0f);
            return OK;
        } catch (Throwable t) {
            return ERR_RL;
        }
    }

    static MemorySegment audioLmVecStub(Arena arena, AudioLmVecCallback cb) {
        if (cb == null) {
            return MemorySegment.NULL;
        }
        return bindUpcall(
                arena,
                "trampolineAudioLmVec",
                MethodType.methodType(
                        int.class,
                        AudioLmVecCallback.class,
                        long.class,
                        long.class,
                        MemorySegment.class,
                        long.class,
                        MemorySegment.class,
                        long.class,
                        long.class,
                        MemorySegment.class,
                        MemorySegment.class,
                        long.class),
                cb,
                NativeRlTrainers.AUDIO_LM_VEC_FN_DESC);
    }

    private static int trampolineAudioLmVec(
            AudioLmVecCallback cb,
            long sampleId,
            long groupId,
            MemorySegment textIdsPtr,
            long textLen,
            MemorySegment cbTokensFlatPtr,
            long numCodebooks,
            long audioFrames,
            MemorySegment userData,
            MemorySegment outValues,
            long outLen
    ) {
        try {
            AudioLmSampleView view = new AudioLmSampleView(
                    sampleId,
                    groupId,
                    readInts(textIdsPtr, textLen),
                    readInts(cbTokensFlatPtr, numCodebooks * audioFrames),
                    (int) numCodebooks,
                    (int) audioFrames);
            float[] vals = cb.eval(view, (int) outLen);
            if (vals == null || vals.length < (int) outLen) {
                return ERR_INVALID_ARG;
            }
            writeFloats(outValues, vals, 0, (int) outLen);
            return OK;
        } catch (Throwable t) {
            return ERR_RL;
        }
    }

    static MemorySegment audioLmRewardStub(Arena arena, AudioLmRewardCallback cb) {
        return bindUpcall(
                arena,
                "trampolineAudioLmReward",
                MethodType.methodType(
                        int.class,
                        AudioLmRewardCallback.class,
                        long.class,
                        long.class,
                        MemorySegment.class,
                        long.class,
                        MemorySegment.class,
                        long.class,
                        long.class,
                        int.class,
                        float.class,
                        MemorySegment.class,
                        MemorySegment.class),
                cb,
                NativeRlTrainers.AUDIO_LM_REWARD_FN_DESC);
    }

    private static int trampolineAudioLmReward(
            AudioLmRewardCallback cb,
            long sampleId,
            long groupId,
            MemorySegment textIdsPtr,
            long textLen,
            MemorySegment cbTokensFlatPtr,
            long numCodebooks,
            long audioFrames,
            int sampleRateHz,
            float frameRateHz,
            MemorySegment userData,
            MemorySegment outScore
    ) {
        try {
            AudioLmSampleView view = new AudioLmSampleView(
                    sampleId,
                    groupId,
                    readInts(textIdsPtr, textLen),
                    readInts(cbTokensFlatPtr, numCodebooks * audioFrames),
                    (int) numCodebooks,
                    (int) audioFrames);
            writeFloat(outScore, cb.score(view, sampleRateHz, frameRateHz));
            return OK;
        } catch (Throwable t) {
            return ERR_RL;
        }
    }

    // =========================================================================
    // 5. Distillation & Self-Forcing Upcalls (5 callbacks)
    // =========================================================================

    static MemorySegment generatorStub(Arena arena, GeneratorCallback cb) {
        return bindUpcall(
                arena,
                "trampolineGenerator",
                MethodType.methodType(
                        int.class,
                        GeneratorCallback.class,
                        MemorySegment.class,
                        long.class,
                        MemorySegment.class,
                        long.class,
                        float.class,
                        MemorySegment.class,
                        MemorySegment.class,
                        long.class),
                cb,
                NativeRlTrainers.GENERATOR_FN_DESC);
    }

    private static int trampolineGenerator(
            GeneratorCallback cb,
            MemorySegment inputPtr,
            long latentDim,
            MemorySegment condPtr,
            long condDim,
            float timestep,
            MemorySegment userData,
            MemorySegment outSample,
            long outLen
    ) {
        try {
            float[] res = cb.generate(
                    readFloats(inputPtr, latentDim),
                    readFloats(condPtr, condDim),
                    timestep,
                    (int) outLen);
            if (res == null || res.length < (int) outLen) {
                return ERR_INVALID_ARG;
            }
            writeFloats(outSample, res, 0, (int) outLen);
            return OK;
        } catch (Throwable t) {
            return ERR_RL;
        }
    }

    static MemorySegment generatorApplyStepStub(Arena arena, GeneratorApplyStepCallback cb) {
        return bindUpcall(
                arena,
                "trampolineGeneratorApplyStep",
                MethodType.methodType(
                        int.class,
                        GeneratorApplyStepCallback.class,
                        MemorySegment.class,
                        MemorySegment.class,
                        MemorySegment.class,
                        MemorySegment.class,
                        MemorySegment.class,
                        MemorySegment.class,
                        MemorySegment.class,
                        long.class,
                        double.class,
                        boolean.class,
                        double.class,
                        MemorySegment.class,
                        MemorySegment.class,
                        MemorySegment.class),
                cb,
                NativeRlTrainers.GENERATOR_APPLY_STEP_FN_DESC);
    }

    private static int trampolineGeneratorApplyStep(
            GeneratorApplyStepCallback cb,
            MemorySegment noiseFlat,
            MemorySegment noiseLensPtr,
            MemorySegment condsFlat,
            MemorySegment condLensPtr,
            MemorySegment timestepsPtr,
            MemorySegment outputGradsFlat,
            MemorySegment gradLensPtr,
            long batchSize,
            double learningRate,
            boolean hasMaxGradNorm,
            double maxGradNorm,
            MemorySegment userData,
            MemorySegment outGradNorm,
            MemorySegment inoutWeightGen
    ) {
        try {
            long[] nLens = readLongs(noiseLensPtr, batchSize);
            long[] cLens = readLongs(condLensPtr, batchSize);
            long[] gLens = readLongs(gradLensPtr, batchSize);
            long currentGen = readLong(inoutWeightGen);
            ApplyStepResult res = cb.apply(new GeneratorApplyStepInput(
                    readFloats(noiseFlat, sumLongs(nLens)),
                    nLens,
                    readFloats(condsFlat, sumLongs(cLens)),
                    cLens,
                    readFloats(timestepsPtr, batchSize),
                    readFloats(outputGradsFlat, sumLongs(gLens)),
                    gLens,
                    (int) batchSize,
                    learningRate,
                    hasMaxGradNorm ? maxGradNorm : null,
                    currentGen));
            if (res == null) {
                return ERR_RL;
            }
            writeDouble(outGradNorm, res.gradNorm());
            writeLong(inoutWeightGen, res.weightGeneration());
            return OK;
        } catch (Throwable t) {
            return ERR_RL;
        }
    }

    static MemorySegment scoreCriticUpdateStub(Arena arena, ScoreCriticUpdateCallback cb) {
        return bindUpcall(
                arena,
                "trampolineScoreCriticUpdate",
                MethodType.methodType(
                        int.class,
                        ScoreCriticUpdateCallback.class,
                        MemorySegment.class,
                        MemorySegment.class,
                        MemorySegment.class,
                        MemorySegment.class,
                        MemorySegment.class,
                        MemorySegment.class,
                        long.class,
                        double.class,
                        MemorySegment.class,
                        MemorySegment.class),
                cb,
                NativeRlTrainers.SCORE_CRITIC_UPDATE_FN_DESC);
    }

    private static int trampolineScoreCriticUpdate(
            ScoreCriticUpdateCallback cb,
            MemorySegment noisyFlat,
            MemorySegment noisyLensPtr,
            MemorySegment condsFlat,
            MemorySegment condLensPtr,
            MemorySegment timestepsPtr,
            MemorySegment targetsFlat,
            long batchSize,
            double learningRate,
            MemorySegment userData,
            MemorySegment outGradNorm
    ) {
        try {
            long[] nLens = readLongs(noisyLensPtr, batchSize);
            long[] cLens = readLongs(condLensPtr, batchSize);
            long nTotal = sumLongs(nLens);
            double gradNorm = cb.update(new ScoreCriticUpdateInput(
                    readFloats(noisyFlat, nTotal),
                    nLens,
                    readFloats(condsFlat, sumLongs(cLens)),
                    cLens,
                    readFloats(timestepsPtr, batchSize),
                    readFloats(targetsFlat, nTotal),
                    (int) batchSize,
                    learningRate));
            writeDouble(outGradNorm, gradNorm);
            return OK;
        } catch (Throwable t) {
            return ERR_RL;
        }
    }

    static MemorySegment ganLogitStub(Arena arena, GanLogitCallback cb) {
        if (cb == null) {
            return MemorySegment.NULL;
        }
        return bindUpcall(
                arena,
                "trampolineGanLogit",
                MethodType.methodType(
                        int.class,
                        GanLogitCallback.class,
                        MemorySegment.class,
                        long.class,
                        MemorySegment.class,
                        long.class,
                        float.class,
                        MemorySegment.class,
                        MemorySegment.class),
                cb,
                NativeRlTrainers.GAN_LOGIT_FN_DESC);
    }

    private static int trampolineGanLogit(
            GanLogitCallback cb,
            MemorySegment noisyXPtr,
            long latentDim,
            MemorySegment condPtr,
            long condDim,
            float timestep,
            MemorySegment userData,
            MemorySegment outLogit
    ) {
        try {
            float logit = cb.logit(readFloats(noisyXPtr, latentDim), readFloats(condPtr, condDim), timestep);
            writeFloat(outLogit, logit);
            return OK;
        } catch (Throwable t) {
            return ERR_RL;
        }
    }

    static MemorySegment ganUpdateStub(Arena arena, GanUpdateCallback cb) {
        if (cb == null) {
            return MemorySegment.NULL;
        }
        return bindUpcall(
                arena,
                "trampolineGanUpdate",
                MethodType.methodType(
                        int.class,
                        GanUpdateCallback.class,
                        MemorySegment.class,
                        MemorySegment.class,
                        MemorySegment.class,
                        MemorySegment.class,
                        MemorySegment.class,
                        MemorySegment.class,
                        long.class,
                        double.class,
                        MemorySegment.class,
                        MemorySegment.class),
                cb,
                NativeRlTrainers.GAN_UPDATE_FN_DESC);
    }

    private static int trampolineGanUpdate(
            GanUpdateCallback cb,
            MemorySegment realNoisyFlat,
            MemorySegment fakeNoisyFlat,
            MemorySegment latentLensPtr,
            MemorySegment condsFlat,
            MemorySegment condLensPtr,
            MemorySegment timestepsPtr,
            long batchSize,
            double learningRate,
            MemorySegment userData,
            MemorySegment outGradNorm
    ) {
        try {
            long[] lLens = readLongs(latentLensPtr, batchSize);
            long[] cLens = readLongs(condLensPtr, batchSize);
            long lTotal = sumLongs(lLens);
            double gradNorm = cb.update(new GanUpdateInput(
                    readFloats(realNoisyFlat, lTotal),
                    readFloats(fakeNoisyFlat, lTotal),
                    lLens,
                    readFloats(condsFlat, sumLongs(cLens)),
                    cLens,
                    readFloats(timestepsPtr, batchSize),
                    (int) batchSize,
                    learningRate));
            writeDouble(outGradNorm, gradNorm);
            return OK;
        } catch (Throwable t) {
            return ERR_RL;
        }
    }
}
