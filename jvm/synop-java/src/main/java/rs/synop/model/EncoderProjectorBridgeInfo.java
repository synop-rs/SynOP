package rs.synop.model;

import java.lang.foreign.MemorySegment;
import rs.synop.nativeabi.NativeModel;

/**
 * Immutable mirror of C99 POD {@code SynopModelEncoderProjectorBridgeInfo} (144 bytes, align 4).
 */
public record EncoderProjectorBridgeInfo(
        int outputDim,
        int customModalityId,
        boolean hasProjectorRole,
        boolean requiresFp32Coords,
        String kind,
        String encoderRole,
        String projectorRole,
        String targetRole
) {
    static EncoderProjectorBridgeInfo readFrom(MemorySegment seg) {
        return new EncoderProjectorBridgeInfo(
                (int) NativeModel.VH_BRIDGE_OUTPUT_DIM.get(seg, 0L),
                (int) NativeModel.VH_BRIDGE_CUSTOM_MODALITY_ID.get(seg, 0L),
                ((byte) NativeModel.VH_BRIDGE_HAS_PROJECTOR_ROLE.get(seg, 0L)) != 0,
                ((byte) NativeModel.VH_BRIDGE_REQUIRES_FP32_COORDS.get(seg, 0L)) != 0,
                ModelTensorBridge.readFixedCString(seg, NativeModel.OFF_BRIDGE_KIND, 32),
                ModelTensorBridge.readFixedCString(seg, NativeModel.OFF_BRIDGE_ENCODER_ROLE, 32),
                ModelTensorBridge.readFixedCString(seg, NativeModel.OFF_BRIDGE_PROJECTOR_ROLE, 32),
                ModelTensorBridge.readFixedCString(seg, NativeModel.OFF_BRIDGE_TARGET_ROLE, 32));
    }
}
