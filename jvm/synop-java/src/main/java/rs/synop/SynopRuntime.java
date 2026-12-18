package rs.synop;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.Objects;
import rs.synop.nativeabi.NativeCore;
import rs.synop.safety.DomainScalars.GrpoLossResult;
import rs.synop.safety.DomainScalars.NumericStatusInfo;
import rs.synop.safety.SynopError;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * Top-level runtime entry point for SynOP metadata, PanicFirewall TLS inspection,
 * slice validators, {@code DeviceNumericStatus} latch, and Layer 6 RL smoke kernels.
 */
public final class SynopRuntime {
    private SynopRuntime() {}

    /** Divergence modes accepted by {@code synop_rl_opd_divergence_loss}. */
    public enum OpdMode {
        REVERSE_KL(0),
        FORWARD_KL(1),
        JENSEN_SHANNON(2);

        private final int code;

        OpdMode(int code) {
            this.code = code;
        }

        public int code() {
            return code;
        }
    }

    // =========================================================================
    // Metadata & SSOT Introspection
    // =========================================================================

    public static String version() {
        try {
            MemorySegment ptr = (MemorySegment) NativeCore.SYNOP_VERSION_UTF8.invokeExact();
            return NativeCore.readCString(ptr);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static int abiVersion() {
        try {
            return (int) NativeCore.SYNOP_ABI_VERSION.invokeExact();
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static int coreOpCount() {
        try {
            return (int) NativeCore.SYNOP_CORE_OP_COUNT.invokeExact();
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<List<String>> targetBackends() {
        try {
            long count = (long) NativeCore.SYNOP_TARGET_BACKENDS_COUNT.invokeExact();
            if (count > Integer.MAX_VALUE) {
                return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "backend count overflow: " + count);
            }
            List<String> backends = new ArrayList<>((int) count);
            for (long i = 0; i < count; i++) {
                SynopResult<String> nameRes = readTargetBackendAt(i);
                if (nameRes.isErr()) {
                    return SynopResult.err(nameRes.error());
                }
                backends.add(nameRes.unwrap());
            }
            return SynopResult.ok(List.copyOf(backends));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    private static SynopResult<String> readTargetBackendAt(long index) {
        try (Arena arena = Arena.ofConfined()) {
            long cap = 256L;
            MemorySegment buf = arena.allocate(cap);
            MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeCore.SYNOP_TARGET_BACKEND_AT.invokeExact(index, buf, cap, outLen);
            long len = outLen.get(ValueLayout.JAVA_LONG, 0L);
            if (status != SynopStatus.OK.code() && len + 1L > cap) {
                cap = len + 1L;
                buf = arena.allocate(cap);
                status = (int) NativeCore.SYNOP_TARGET_BACKEND_AT.invokeExact(index, buf, cap, outLen);
                len = outLen.get(ValueLayout.JAVA_LONG, 0L);
            }
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            byte[] bytes = buf.asSlice(0L, len).toArray(ValueLayout.JAVA_BYTE);
            return SynopResult.ok(new String(bytes, StandardCharsets.UTF_8));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    // =========================================================================
    // PanicFirewall Thread-Local Error Inspection
    // =========================================================================

    public static SynopError lastError() {
        return SynopError.fromThreadLocal();
    }

    public static SynopStatus lastErrorCode() {
        try {
            int code = (int) NativeCore.SYNOP_LAST_ERROR_CODE.invokeExact();
            return SynopStatus.fromCode(code);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static void clearLastError() {
        try {
            NativeCore.SYNOP_CLEAR_LAST_ERROR.invokeExact();
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    // =========================================================================
    // Slice Validators & DeviceNumericStatus Latch
    // =========================================================================

    public static SynopResult<Void> validateF32Slice(float[] data) {
        return validateF32Slice(data, null);
    }

    public static SynopResult<Void> validateF32Slice(float[] data, long[] outBadIndex) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment dataSeg = data == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, data);
            long len = data == null ? 1L : data.length;
            MemorySegment badIdxSeg = outBadIndex != null && outBadIndex.length > 0
                    ? arena.allocate(ValueLayout.JAVA_LONG)
                    : MemorySegment.NULL;
            int status = (int) NativeCore.SYNOP_VALIDATE_F32_SLICE.invokeExact(dataSeg, len, badIdxSeg);
            if (status != SynopStatus.OK.code()) {
                if (outBadIndex != null && outBadIndex.length > 0) {
                    outBadIndex[0] = badIdxSeg.get(ValueLayout.JAVA_LONG, 0L);
                }
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(null);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Void> validateF64Slice(double[] data) {
        return validateF64Slice(data, null);
    }

    public static SynopResult<Void> validateF64Slice(double[] data, long[] outBadIndex) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment dataSeg = data == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_DOUBLE, data);
            long len = data == null ? 1L : data.length;
            MemorySegment badIdxSeg = outBadIndex != null && outBadIndex.length > 0
                    ? arena.allocate(ValueLayout.JAVA_LONG)
                    : MemorySegment.NULL;
            int status = (int) NativeCore.SYNOP_VALIDATE_F64_SLICE.invokeExact(dataSeg, len, badIdxSeg);
            if (status != SynopStatus.OK.code()) {
                if (outBadIndex != null && outBadIndex.length > 0) {
                    outBadIndex[0] = badIdxSeg.get(ValueLayout.JAVA_LONG, 0L);
                }
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(null);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<NumericStatusInfo> numericStatusSnapshot() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(NativeCore.NUMERIC_STATUS_INFO_LAYOUT);
            int status = (int) NativeCore.SYNOP_NUMERIC_STATUS_SNAPSHOT.invokeExact(out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            int rawBits = (int) NativeCore.VH_NUMERIC_RAW_BITS.get(out, 0L);
            int firstOpTag = (int) NativeCore.VH_NUMERIC_FIRST_OP_TAG.get(out, 0L);
            boolean isClean = ((byte) NativeCore.VH_NUMERIC_IS_CLEAN.get(out, 0L)) != 0;
            boolean hasNan = ((byte) NativeCore.VH_NUMERIC_HAS_NAN.get(out, 0L)) != 0;
            boolean hasPosInf = ((byte) NativeCore.VH_NUMERIC_HAS_POS_INF.get(out, 0L)) != 0;
            boolean hasNegInf = ((byte) NativeCore.VH_NUMERIC_HAS_NEG_INF.get(out, 0L)) != 0;
            return SynopResult.ok(new NumericStatusInfo(
                    rawBits, firstOpTag, isClean, hasNan, hasPosInf, hasNegInf));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Void> numericStatusClear() {
        try {
            int status = (int) NativeCore.SYNOP_NUMERIC_STATUS_CLEAR.invokeExact();
            return status == SynopStatus.OK.code()
                    ? SynopResult.ok(null)
                    : SynopResult.fromNativeError(status);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    // =========================================================================
    // Layer 6 RL Smoke Kernels
    // =========================================================================

    public static SynopResult<GrpoLossResult> grpoLoss(
            float[] policyLogProbs,
            float[] oldLogProbs,
            float[] refLogProbs,
            float[] advantages) {
        return grpoLoss(policyLogProbs, oldLogProbs, refLogProbs, advantages, 0.2, 0.2, 0.04);
    }

    public static SynopResult<GrpoLossResult> grpoLoss(
            float[] policyLogProbs,
            float[] oldLogProbs,
            float[] refLogProbs,
            float[] advantages,
            double clipLow,
            double clipHigh,
            double klBeta) {
        if (policyLogProbs != null && oldLogProbs != null && advantages != null) {
            int len = policyLogProbs.length;
            if (oldLogProbs.length != len || advantages.length != len
                    || (refLogProbs != null && refLogProbs.length != len)) {
                return SynopResult.err(
                        SynopStatus.ERR_INVALID_ARG,
                        "GRPO input slices must have equal length");
            }
        }
        try (Arena arena = Arena.ofConfined()) {
            long len = policyLogProbs != null ? policyLogProbs.length
                    : (oldLogProbs != null ? oldLogProbs.length
                    : (advantages != null ? advantages.length : 1L));
            MemorySegment polSeg = policyLogProbs == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, policyLogProbs);
            MemorySegment oldSeg = oldLogProbs == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, oldLogProbs);
            MemorySegment refSeg = refLogProbs == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, refLogProbs);
            MemorySegment advSeg = advantages == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, advantages);
            MemorySegment out = arena.allocate(NativeCore.GRPO_LOSS_RESULT_LAYOUT);

            int status = (int) NativeCore.SYNOP_RL_GRPO_LOSS.invokeExact(
                    polSeg, oldSeg, refSeg, advSeg, len, clipLow, clipHigh, klBeta, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new GrpoLossResult(
                    (double) NativeCore.VH_GRPO_TOTAL_LOSS.get(out, 0L),
                    (double) NativeCore.VH_GRPO_POLICY_LOSS.get(out, 0L),
                    (double) NativeCore.VH_GRPO_KL_LOSS.get(out, 0L),
                    (double) NativeCore.VH_GRPO_CLIP_FRACTION.get(out, 0L),
                    (double) NativeCore.VH_GRPO_APPROX_KL.get(out, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Double> opdDivergenceLoss(
            float[] studentLogProbs,
            float[] teacherLogProbs,
            OpdMode mode) {
        Objects.requireNonNull(mode, "mode");
        return opdDivergenceLoss(studentLogProbs, teacherLogProbs, mode.code());
    }

    public static SynopResult<Double> opdDivergenceLoss(
            float[] studentLogProbs,
            float[] teacherLogProbs,
            int mode) {
        if (studentLogProbs != null && teacherLogProbs != null
                && studentLogProbs.length != teacherLogProbs.length) {
            return SynopResult.err(
                    SynopStatus.ERR_INVALID_ARG,
                    "OPD student and teacher slices must have equal length");
        }
        try (Arena arena = Arena.ofConfined()) {
            long len = studentLogProbs != null ? studentLogProbs.length
                    : (teacherLogProbs != null ? teacherLogProbs.length : 1L);
            MemorySegment stuSeg = studentLogProbs == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, studentLogProbs);
            MemorySegment teaSeg = teacherLogProbs == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, teacherLogProbs);
            MemorySegment outLoss = arena.allocate(ValueLayout.JAVA_DOUBLE);

            int status = (int) NativeCore.SYNOP_RL_OPD_DIVERGENCE_LOSS.invokeExact(
                    stuSeg, teaSeg, len, mode, outLoss);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outLoss.get(ValueLayout.JAVA_DOUBLE, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
