package rs.synop.model;

import java.lang.foreign.MemorySegment;
import rs.synop.nativeabi.NativeModel;

/**
 * Immutable mirror of C99 POD {@code SynopModelWeightSourceInfo} (64 bytes, align 8).
 */
public record WeightSourceInfo(
        long totalBytes,
        int entryCount,
        String formatFamily
) {
    static WeightSourceInfo readFrom(MemorySegment seg) {
        return new WeightSourceInfo(
                (long) NativeModel.VH_WSRC_TOTAL_BYTES.get(seg, 0L),
                (int) NativeModel.VH_WSRC_ENTRY_COUNT.get(seg, 0L),
                ModelTensorBridge.readFixedCString(seg, NativeModel.OFF_WSRC_FORMAT_FAMILY, 48));
    }
}
