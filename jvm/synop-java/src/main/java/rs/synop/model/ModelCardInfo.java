package rs.synop.model;

import java.lang.foreign.MemorySegment;
import rs.synop.nativeabi.NativeModel;

/**
 * Immutable mirror of C99 POD {@code SynopModelCardInfo} (208 bytes, align 8).
 */
public record ModelCardInfo(
        long parameterCountTotal,
        long parameterCountTiedUnique,
        long topologyFingerprint,
        long capabilitiesBits,
        int vocabSize,
        int maxContextLen,
        int runtimeSlotCount,
        String modelId,
        String archFamily
) {
    static ModelCardInfo readFrom(MemorySegment seg) {
        return new ModelCardInfo(
                (long) NativeModel.VH_CARD_PARAMETER_COUNT_TOTAL.get(seg, 0L),
                (long) NativeModel.VH_CARD_PARAMETER_COUNT_TIED_UNIQUE.get(seg, 0L),
                (long) NativeModel.VH_CARD_TOPOLOGY_FINGERPRINT.get(seg, 0L),
                (long) NativeModel.VH_CARD_CAPABILITIES_BITS.get(seg, 0L),
                (int) NativeModel.VH_CARD_VOCAB_SIZE.get(seg, 0L),
                (int) NativeModel.VH_CARD_MAX_CONTEXT_LEN.get(seg, 0L),
                (int) NativeModel.VH_CARD_RUNTIME_SLOT_COUNT.get(seg, 0L),
                ModelTensorBridge.readFixedCString(seg, NativeModel.OFF_CARD_MODEL_ID, 96),
                ModelTensorBridge.readFixedCString(seg, NativeModel.OFF_CARD_ARCH_FAMILY, 64));
    }
}
