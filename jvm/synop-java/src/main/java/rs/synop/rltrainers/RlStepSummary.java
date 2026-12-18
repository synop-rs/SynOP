package rs.synop.rltrainers;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import rs.synop.nativeabi.NativeRlTrainers;

/**
 * Self-contained Java mirror of {@code SynopRlStepSummary} (64 bytes, align 8).
 */
public record RlStepSummary(
        long step,
        double loss,
        double gradNorm,
        long weightGeneration,
        double[] auxMetrics
) {
    public RlStepSummary {
        auxMetrics = auxMetrics == null ? new double[4] : auxMetrics.clone();
    }

    @Override
    public double[] auxMetrics() {
        return auxMetrics.clone();
    }

    static RlStepSummary fromSegment(MemorySegment seg) {
        long step = (long) NativeRlTrainers.VH_SUMMARY_STEP.get(seg, 0L);
        double loss = (double) NativeRlTrainers.VH_SUMMARY_LOSS.get(seg, 0L);
        double gradNorm = (double) NativeRlTrainers.VH_SUMMARY_GRAD_NORM.get(seg, 0L);
        long weightGen = (long) NativeRlTrainers.VH_SUMMARY_WEIGHT_GENERATION.get(seg, 0L);
        double[] aux = new double[4];
        for (int i = 0; i < 4; i++) {
            aux[i] = seg.get(
                    ValueLayout.JAVA_DOUBLE,
                    NativeRlTrainers.OFF_SUMMARY_AUX_METRICS + (long) i * Double.BYTES);
        }
        return new RlStepSummary(step, loss, gradNorm, weightGen, aux);
    }
}
