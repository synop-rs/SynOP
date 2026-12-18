package rs.synop.diagnostics;

import java.lang.foreign.MemorySegment;
import rs.synop.nativeabi.NativeDiagnostics;

/**
 * Matrix-free VJP/JVP adjoint consistency or Hessian symmetry test result mirroring
 * {@code SynopAdjointCheckInfo}.
 */
public record AdjointCheckResult(
        long numProbes,
        long worstProbe,
        long nonFiniteCount,
        double maxAbsErr,
        double maxRelErr,
        boolean passed) {

    static AdjointCheckResult readFrom(MemorySegment seg) {
        byte passedByte = (byte) NativeDiagnostics.VH_ADJ_PASSED.get(seg, 0L);
        return new AdjointCheckResult(
                (long) NativeDiagnostics.VH_ADJ_NUM_PROBES.get(seg, 0L),
                (long) NativeDiagnostics.VH_ADJ_WORST_PROBE.get(seg, 0L),
                (long) NativeDiagnostics.VH_ADJ_NON_FINITE_COUNT.get(seg, 0L),
                (double) NativeDiagnostics.VH_ADJ_MAX_ABS_ERR.get(seg, 0L),
                (double) NativeDiagnostics.VH_ADJ_MAX_REL_ERR.get(seg, 0L),
                passedByte != 0);
    }
}
