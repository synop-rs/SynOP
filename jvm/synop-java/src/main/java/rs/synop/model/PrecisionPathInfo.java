package rs.synop.model;

import java.lang.foreign.MemorySegment;
import rs.synop.nativeabi.NativeModel;

/**
 * Immutable mirror of C99 POD {@code SynopModelPrecisionPathInfo} (104 bytes, align 1).
 */
public record PrecisionPathInfo(
        String weightFormat,
        String forwardDtype,
        String accumDtype,
        boolean fp32CoordPinned
) {
    static PrecisionPathInfo readFrom(MemorySegment seg) {
        return new PrecisionPathInfo(
                ModelTensorBridge.readFixedCString(seg, NativeModel.OFF_PPATH_WEIGHT_FORMAT, 48),
                ModelTensorBridge.readFixedCString(seg, NativeModel.OFF_PPATH_FORWARD_DTYPE, 24),
                ModelTensorBridge.readFixedCString(seg, NativeModel.OFF_PPATH_ACCUM_DTYPE, 24),
                ((byte) NativeModel.VH_PPATH_FP32_COORD_PINNED.get(seg, 0L)) != 0);
    }
}
