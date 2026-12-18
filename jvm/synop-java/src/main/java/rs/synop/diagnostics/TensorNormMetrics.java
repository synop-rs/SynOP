package rs.synop.diagnostics;

import java.lang.foreign.MemorySegment;
import rs.synop.nativeabi.NativeDiagnostics;

/**
 * Exact 1D/2D tensor norm, sparsity, FP8 E4M3 headroom, and spectral summary mirroring
 * {@code SynopTensorNormInfo}. {@code spectralNorm} and {@code stableRank} are {@code -1.0}
 * when 1D or not computed.
 */
public record TensorNormMetrics(
        long numel,
        long nanCount,
        long posInfCount,
        long negInfCount,
        double l1Norm,
        double l2Norm,
        double linfNorm,
        double rmsNorm,
        double crestFactor,
        double zeroFraction,
        double subnormalFraction,
        double fp8E4m3HeadroomDb,
        double spectralNorm,
        double stableRank) {

    public boolean hasSpectralNorm() {
        return spectralNorm >= 0.0;
    }

    static TensorNormMetrics readFrom(MemorySegment seg) {
        return new TensorNormMetrics(
                (long) NativeDiagnostics.VH_TNORM_NUMEL.get(seg, 0L),
                (long) NativeDiagnostics.VH_TNORM_NAN_COUNT.get(seg, 0L),
                (long) NativeDiagnostics.VH_TNORM_POS_INF_COUNT.get(seg, 0L),
                (long) NativeDiagnostics.VH_TNORM_NEG_INF_COUNT.get(seg, 0L),
                (double) NativeDiagnostics.VH_TNORM_L1_NORM.get(seg, 0L),
                (double) NativeDiagnostics.VH_TNORM_L2_NORM.get(seg, 0L),
                (double) NativeDiagnostics.VH_TNORM_LINF_NORM.get(seg, 0L),
                (double) NativeDiagnostics.VH_TNORM_RMS_NORM.get(seg, 0L),
                (double) NativeDiagnostics.VH_TNORM_CREST_FACTOR.get(seg, 0L),
                (double) NativeDiagnostics.VH_TNORM_ZERO_FRACTION.get(seg, 0L),
                (double) NativeDiagnostics.VH_TNORM_SUBNORMAL_FRACTION.get(seg, 0L),
                (double) NativeDiagnostics.VH_TNORM_FP8_HEADROOM_DB.get(seg, 0L),
                (double) NativeDiagnostics.VH_TNORM_SPECTRAL_NORM.get(seg, 0L),
                (double) NativeDiagnostics.VH_TNORM_STABLE_RANK.get(seg, 0L));
    }
}
