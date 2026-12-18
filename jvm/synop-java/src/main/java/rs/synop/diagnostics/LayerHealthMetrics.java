package rs.synop.diagnostics;

import java.lang.foreign.MemorySegment;
import rs.synop.nativeabi.NativeDiagnostics;

/**
 * Per-layer weight/gradient/update health summary mirroring {@code SynopLayerHealthInfo}.
 * Absent optional metrics ({@code gradL2}, {@code updateL2}, ratios, {@code gradNormZScore})
 * are {@code -1.0}.
 */
public record LayerHealthMetrics(
        double weightL2,
        double gradL2,
        double updateL2,
        double updateToWeightRatio,
        double gradToWeightRatio,
        double gradNormZScore,
        boolean clipSaturated,
        boolean hasCritical,
        int findingCount,
        int pathId) {

    static LayerHealthMetrics readFrom(MemorySegment seg) {
        byte clipByte = (byte) NativeDiagnostics.VH_HEALTH_CLIP_SATURATED.get(seg, 0L);
        byte critByte = (byte) NativeDiagnostics.VH_HEALTH_HAS_CRITICAL.get(seg, 0L);
        short findings = (short) NativeDiagnostics.VH_HEALTH_FINDING_COUNT.get(seg, 0L);
        return new LayerHealthMetrics(
                (double) NativeDiagnostics.VH_HEALTH_WEIGHT_L2.get(seg, 0L),
                (double) NativeDiagnostics.VH_HEALTH_GRAD_L2.get(seg, 0L),
                (double) NativeDiagnostics.VH_HEALTH_UPDATE_L2.get(seg, 0L),
                (double) NativeDiagnostics.VH_HEALTH_UPDATE_TO_WEIGHT_RATIO.get(seg, 0L),
                (double) NativeDiagnostics.VH_HEALTH_GRAD_TO_WEIGHT_RATIO.get(seg, 0L),
                (double) NativeDiagnostics.VH_HEALTH_GRAD_NORM_Z_SCORE.get(seg, 0L),
                clipByte != 0,
                critByte != 0,
                Short.toUnsignedInt(findings),
                (int) NativeDiagnostics.VH_HEALTH_PATH_ID.get(seg, 0L));
    }
}
