package rs.synop.nn;

import java.lang.foreign.MemorySegment;
import rs.synop.nativeabi.NativeNn;

/**
 * Immutable mirror of C99 POD {@code SynopNnBitPackedStats} (16 bytes, align 8).
 */
public record BitPackedStats(double density, int activeEvents) {
    static BitPackedStats readFrom(MemorySegment seg) {
        return new BitPackedStats(
                (double) NativeNn.VH_BITPACKED_DENSITY.get(seg, 0L),
                (int) NativeNn.VH_BITPACKED_ACTIVE_EVENTS.get(seg, 0L));
    }
}
