package rs.synop.diagnostics;

import java.lang.foreign.MemorySegment;
import rs.synop.nativeabi.NativeDiagnostics;

/**
 * Spectral summary of a Jacobian matrix (exact cyclic Jacobi SVD or matrix-free randomized
 * Hutchinson + subspace iteration), mirroring {@code SynopJacobianSpectrumInfo} plus extracted
 * singular values.
 */
public record JacobianSpectrum(
        long inDim,
        long outDim,
        double sigmaMax,
        double sigmaMin,
        double conditionNumber,
        double frobeniusNormSq,
        double frobeniusNorm,
        double meanSquaredGainChi1,
        double stableRank,
        double effectiveRank,
        double[] singularValues) {

    public JacobianSpectrum {
        singularValues = singularValues == null ? new double[0] : singularValues.clone();
    }

    @Override
    public double[] singularValues() {
        return singularValues.clone();
    }

    static JacobianSpectrum readFrom(MemorySegment seg, double[] svs) {
        return new JacobianSpectrum(
                (long) NativeDiagnostics.VH_JSPEC_IN_DIM.get(seg, 0L),
                (long) NativeDiagnostics.VH_JSPEC_OUT_DIM.get(seg, 0L),
                (double) NativeDiagnostics.VH_JSPEC_SIGMA_MAX.get(seg, 0L),
                (double) NativeDiagnostics.VH_JSPEC_SIGMA_MIN.get(seg, 0L),
                (double) NativeDiagnostics.VH_JSPEC_CONDITION_NUMBER.get(seg, 0L),
                (double) NativeDiagnostics.VH_JSPEC_FROBENIUS_NORM_SQ.get(seg, 0L),
                (double) NativeDiagnostics.VH_JSPEC_FROBENIUS_NORM.get(seg, 0L),
                (double) NativeDiagnostics.VH_JSPEC_MEAN_SQUARED_GAIN_CHI1.get(seg, 0L),
                (double) NativeDiagnostics.VH_JSPEC_STABLE_RANK.get(seg, 0L),
                (double) NativeDiagnostics.VH_JSPEC_EFFECTIVE_RANK.get(seg, 0L),
                svs);
    }

    void writeInfoTo(MemorySegment seg) {
        NativeDiagnostics.VH_JSPEC_IN_DIM.set(seg, 0L, inDim);
        NativeDiagnostics.VH_JSPEC_OUT_DIM.set(seg, 0L, outDim);
        NativeDiagnostics.VH_JSPEC_SIGMA_MAX.set(seg, 0L, sigmaMax);
        NativeDiagnostics.VH_JSPEC_SIGMA_MIN.set(seg, 0L, sigmaMin);
        NativeDiagnostics.VH_JSPEC_CONDITION_NUMBER.set(seg, 0L, conditionNumber);
        NativeDiagnostics.VH_JSPEC_FROBENIUS_NORM_SQ.set(seg, 0L, frobeniusNormSq);
        NativeDiagnostics.VH_JSPEC_FROBENIUS_NORM.set(seg, 0L, frobeniusNorm);
        NativeDiagnostics.VH_JSPEC_MEAN_SQUARED_GAIN_CHI1.set(seg, 0L, meanSquaredGainChi1);
        NativeDiagnostics.VH_JSPEC_STABLE_RANK.set(seg, 0L, stableRank);
        NativeDiagnostics.VH_JSPEC_EFFECTIVE_RANK.set(seg, 0L, effectiveRank);
    }
}
