package rs.synop.serve;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import rs.synop.nativeabi.NativeServe;

/**
 * Layer KV transfer telemetry record matching C99 {@code SynopServeKvLayerTelemetryRec} (32 bytes).
 */
public record KvLayerTelemetryRec(
        long reqIdRaw,
        long timestampNs,
        float kvBwGbps,
        float coalesceRatio,
        float cqLatencyUs,
        short layerIdx,
        byte recordKind,
        byte flags
) {
    MemorySegment toNative(Arena arena) {
        MemorySegment seg = arena.allocate(NativeServe.KV_LAYER_TELEMETRY_REC_LAYOUT);
        writeTo(seg, 0L);
        return seg;
    }

    void writeTo(MemorySegment seg, long baseOffset) {
        NativeServe.VH_KLTR_REQ_ID_RAW.set(seg, baseOffset, reqIdRaw);
        NativeServe.VH_KLTR_TIMESTAMP_NS.set(seg, baseOffset, timestampNs);
        NativeServe.VH_KLTR_KV_BW_GBPS.set(seg, baseOffset, kvBwGbps);
        NativeServe.VH_KLTR_COALESCE_RATIO.set(seg, baseOffset, coalesceRatio);
        NativeServe.VH_KLTR_CQ_LATENCY_US.set(seg, baseOffset, cqLatencyUs);
        NativeServe.VH_KLTR_LAYER_IDX.set(seg, baseOffset, layerIdx);
        NativeServe.VH_KLTR_RECORD_KIND.set(seg, baseOffset, recordKind);
        NativeServe.VH_KLTR_FLAGS.set(seg, baseOffset, flags);
    }

    static KvLayerTelemetryRec fromNative(MemorySegment seg, long baseOffset) {
        return new KvLayerTelemetryRec(
                (long) NativeServe.VH_KLTR_REQ_ID_RAW.get(seg, baseOffset),
                (long) NativeServe.VH_KLTR_TIMESTAMP_NS.get(seg, baseOffset),
                (float) NativeServe.VH_KLTR_KV_BW_GBPS.get(seg, baseOffset),
                (float) NativeServe.VH_KLTR_COALESCE_RATIO.get(seg, baseOffset),
                (float) NativeServe.VH_KLTR_CQ_LATENCY_US.get(seg, baseOffset),
                (short) NativeServe.VH_KLTR_LAYER_IDX.get(seg, baseOffset),
                (byte) NativeServe.VH_KLTR_RECORD_KIND.get(seg, baseOffset),
                (byte) NativeServe.VH_KLTR_FLAGS.get(seg, baseOffset));
    }
}
