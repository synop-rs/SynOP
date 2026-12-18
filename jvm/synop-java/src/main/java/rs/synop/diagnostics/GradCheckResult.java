package rs.synop.diagnostics;

import java.lang.foreign.MemorySegment;
import java.util.Objects;
import rs.synop.nativeabi.NativeDiagnostics;

/**
 * Scalar gradient check result mirroring {@code SynopGradCheckInfo} plus computed numeric gradient.
 */
public record GradCheckResult(
        long numElements,
        long worstIndex,
        long nonFiniteCount,
        double maxAbsErr,
        double maxRelErr,
        double meanAbsErr,
        boolean passed,
        FiniteDiffMethod method,
        double[] numericGrad) {

    public GradCheckResult {
        Objects.requireNonNull(method, "method");
        numericGrad = numericGrad == null ? new double[0] : numericGrad.clone();
    }

    @Override
    public double[] numericGrad() {
        return numericGrad.clone();
    }

    static GradCheckResult readFrom(MemorySegment seg, double[] numericGrad) {
        byte passedByte = (byte) NativeDiagnostics.VH_GC_PASSED.get(seg, 0L);
        byte methodByte = (byte) NativeDiagnostics.VH_GC_METHOD.get(seg, 0L);
        return new GradCheckResult(
                (long) NativeDiagnostics.VH_GC_NUM_ELEMENTS.get(seg, 0L),
                (long) NativeDiagnostics.VH_GC_WORST_INDEX.get(seg, 0L),
                (long) NativeDiagnostics.VH_GC_NON_FINITE_COUNT.get(seg, 0L),
                (double) NativeDiagnostics.VH_GC_MAX_ABS_ERR.get(seg, 0L),
                (double) NativeDiagnostics.VH_GC_MAX_REL_ERR.get(seg, 0L),
                (double) NativeDiagnostics.VH_GC_MEAN_ABS_ERR.get(seg, 0L),
                passedByte != 0,
                FiniteDiffMethod.fromTag(Byte.toUnsignedInt(methodByte)),
                numericGrad);
    }

    void writeInfoTo(MemorySegment seg) {
        seg.fill((byte) 0);
        NativeDiagnostics.VH_GC_NUM_ELEMENTS.set(seg, 0L, numElements);
        NativeDiagnostics.VH_GC_WORST_INDEX.set(seg, 0L, worstIndex);
        NativeDiagnostics.VH_GC_NON_FINITE_COUNT.set(seg, 0L, nonFiniteCount);
        NativeDiagnostics.VH_GC_MAX_ABS_ERR.set(seg, 0L, maxAbsErr);
        NativeDiagnostics.VH_GC_MAX_REL_ERR.set(seg, 0L, maxRelErr);
        NativeDiagnostics.VH_GC_MEAN_ABS_ERR.set(seg, 0L, meanAbsErr);
        NativeDiagnostics.VH_GC_PASSED.set(seg, 0L, (byte) (passed ? 1 : 0));
        NativeDiagnostics.VH_GC_METHOD.set(seg, 0L, (byte) method.tag());
    }
}
