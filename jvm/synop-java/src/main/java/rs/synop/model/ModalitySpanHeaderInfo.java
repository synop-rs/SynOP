package rs.synop.model;

import java.lang.foreign.MemorySegment;
import java.util.Arrays;
import rs.synop.nativeabi.NativeModel;

/**
 * Immutable mirror of C99 POD {@code SynopModelModalitySpanHeaderInfo} (112 bytes, align 4).
 */
public record ModalitySpanHeaderInfo(
        byte[] mmHash,
        int tokenOffset,
        int tokenLen,
        int customModalityId,
        int flags,
        String encoderRole,
        String kind
) {
    public ModalitySpanHeaderInfo {
        mmHash = mmHash == null ? new byte[32] : mmHash.clone();
    }

    @Override
    public byte[] mmHash() {
        return mmHash.clone();
    }

    @Override
    public boolean equals(Object o) {
        if (this == o) {
            return true;
        }
        if (!(o instanceof ModalitySpanHeaderInfo other)) {
            return false;
        }
        return tokenOffset == other.tokenOffset
                && tokenLen == other.tokenLen
                && customModalityId == other.customModalityId
                && flags == other.flags
                && Arrays.equals(mmHash, other.mmHash)
                && java.util.Objects.equals(encoderRole, other.encoderRole)
                && java.util.Objects.equals(kind, other.kind);
    }

    @Override
    public int hashCode() {
        int result = java.util.Objects.hash(tokenOffset, tokenLen, customModalityId, flags, encoderRole, kind);
        return 31 * result + Arrays.hashCode(mmHash);
    }

    static ModalitySpanHeaderInfo readFrom(MemorySegment seg) {
        return new ModalitySpanHeaderInfo(
                ModelTensorBridge.readFixedBytes(seg, NativeModel.OFF_MSPAN_MM_HASH, 32),
                (int) NativeModel.VH_MSPAN_TOKEN_OFFSET.get(seg, 0L),
                (int) NativeModel.VH_MSPAN_TOKEN_LEN.get(seg, 0L),
                (int) NativeModel.VH_MSPAN_CUSTOM_MODALITY_ID.get(seg, 0L),
                Byte.toUnsignedInt((byte) NativeModel.VH_MSPAN_FLAGS.get(seg, 0L)),
                ModelTensorBridge.readFixedCString(seg, NativeModel.OFF_MSPAN_ENCODER_ROLE, 32),
                ModelTensorBridge.readFixedCString(seg, NativeModel.OFF_MSPAN_KIND, 32));
    }
}
