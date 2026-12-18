package rs.synop.model;

import java.lang.foreign.MemorySegment;
import rs.synop.nativeabi.NativeModel;

/**
 * Immutable mirror of C99 POD {@code SynopModelStateStampInfo} (24 bytes, align 8).
 */
public record StateStampInfo(
        long epoch,
        long generation,
        int slotCount
) {
    static StateStampInfo readFrom(MemorySegment seg) {
        return new StateStampInfo(
                (long) NativeModel.VH_STAMP_EPOCH.get(seg, 0L),
                (long) NativeModel.VH_STAMP_GENERATION.get(seg, 0L),
                (int) NativeModel.VH_STAMP_SLOT_COUNT.get(seg, 0L));
    }
}
