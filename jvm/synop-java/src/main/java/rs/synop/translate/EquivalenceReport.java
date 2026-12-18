package rs.synop.translate;

import java.lang.foreign.MemorySegment;
import rs.synop.nativeabi.NativeTranslate;

/**
 * Numerical equivalence verification result mirroring C99 {@code SynopEquivalenceReport}
 * (48 bytes, align 8).
 */
public record EquivalenceReport(
        boolean passed,
        long numElements,
        long nonFiniteCount,
        double maxAbsErr,
        double maxRelErr,
        double cosineSimilarity) {

    static EquivalenceReport readFrom(MemorySegment seg) {
        return new EquivalenceReport(
                ((int) NativeTranslate.VH_EQ_PASSED.get(seg, 0L)) != 0,
                (long) NativeTranslate.VH_EQ_NUM_ELEMENTS.get(seg, 0L),
                (long) NativeTranslate.VH_EQ_NON_FINITE_COUNT.get(seg, 0L),
                (double) NativeTranslate.VH_EQ_MAX_ABS_ERR.get(seg, 0L),
                (double) NativeTranslate.VH_EQ_MAX_REL_ERR.get(seg, 0L),
                (double) NativeTranslate.VH_EQ_COSINE_SIMILARITY.get(seg, 0L));
    }
}
