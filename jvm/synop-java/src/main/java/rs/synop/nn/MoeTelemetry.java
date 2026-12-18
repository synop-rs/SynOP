package rs.synop.nn;

import java.lang.foreign.MemorySegment;
import rs.synop.nativeabi.NativeNn;

/**
 * Immutable mirror of C99 POD {@code SynopNnMoeTelemetry} (32 bytes, align 8).
 */
public record MoeTelemetry(
        double totalBalanceLoss,
        double loadCv,
        int numTokens,
        int topK,
        int totalRoutedAssignments,
        int droppedAssignments
) {
    static MoeTelemetry readFrom(MemorySegment seg) {
        return new MoeTelemetry(
                (double) NativeNn.VH_MOE_TOTAL_BALANCE_LOSS.get(seg, 0L),
                (double) NativeNn.VH_MOE_LOAD_CV.get(seg, 0L),
                (int) NativeNn.VH_MOE_NUM_TOKENS.get(seg, 0L),
                (int) NativeNn.VH_MOE_TOP_K.get(seg, 0L),
                (int) NativeNn.VH_MOE_TOTAL_ROUTED_ASSIGNMENTS.get(seg, 0L),
                (int) NativeNn.VH_MOE_DROPPED_ASSIGNMENTS.get(seg, 0L));
    }
}
