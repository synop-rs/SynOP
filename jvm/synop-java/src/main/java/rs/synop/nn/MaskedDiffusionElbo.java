package rs.synop.nn;

import java.lang.foreign.MemorySegment;
import rs.synop.nativeabi.NativeNn;

/**
 * Immutable mirror of C99 POD {@code SynopNnMaskedDiffusionElbo} (16 bytes, align 8).
 */
public record MaskedDiffusionElbo(double loss, int maskedCount) {
    static MaskedDiffusionElbo readFrom(MemorySegment seg) {
        return new MaskedDiffusionElbo(
                (double) NativeNn.VH_ELBO_LOSS.get(seg, 0L),
                (int) NativeNn.VH_ELBO_MASKED_COUNT.get(seg, 0L));
    }
}
