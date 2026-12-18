package rs.synop.nn;

import java.lang.foreign.MemorySegment;
import rs.synop.nativeabi.NativeNn;

/**
 * Immutable mirror of C99 POD {@code SynopNnRaonProjectionMetrics} (16 bytes, align 8).
 */
public record RaonProjectionMetrics(double rho, double gamma) {
    static RaonProjectionMetrics readFrom(MemorySegment seg) {
        return new RaonProjectionMetrics(
                (double) NativeNn.VH_RAON_RHO.get(seg, 0L),
                (double) NativeNn.VH_RAON_GAMMA.get(seg, 0L));
    }
}
