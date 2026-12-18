package rs.synop.serve;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import rs.synop.nativeabi.NativeServe;
import rs.synop.safety.SynopResult;

/**
 * Disaggregated prefill/decode configuration matching C99 {@code SynopServeDisaggConfig} (24 bytes).
 */
public record DisaggConfig(
        int role,
        int localPeerId,
        int transferTimeoutMs,
        int cqWaitTimeoutMs,
        byte maxSpansPerWr,
        boolean enableLayerwisePipeline,
        boolean enableNvlinkFastPath
) {
    public static SynopResult<DisaggConfig> createDefault(
            int roleTag, int localPeerId, boolean enableLayerwisePipeline) {
        return Serve.disaggConfigDefault(roleTag, localPeerId, enableLayerwisePipeline);
    }

    MemorySegment toNative(Arena arena) {
        MemorySegment seg = arena.allocate(NativeServe.DISAGG_CONFIG_LAYOUT);
        NativeServe.VH_DC_ROLE.set(seg, 0L, role);
        NativeServe.VH_DC_LOCAL_PEER_ID.set(seg, 0L, localPeerId);
        NativeServe.VH_DC_TRANSFER_TIMEOUT_MS.set(seg, 0L, transferTimeoutMs);
        NativeServe.VH_DC_CQ_WAIT_TIMEOUT_MS.set(seg, 0L, cqWaitTimeoutMs);
        NativeServe.VH_DC_MAX_SPANS_PER_WR.set(seg, 0L, maxSpansPerWr);
        NativeServe.VH_DC_ENABLE_LAYERWISE_PIPELINE.set(
                seg, 0L, (byte) (enableLayerwisePipeline ? 1 : 0));
        NativeServe.VH_DC_ENABLE_NVLINK_FAST_PATH.set(
                seg, 0L, (byte) (enableNvlinkFastPath ? 1 : 0));
        return seg;
    }

    static DisaggConfig fromNative(MemorySegment seg) {
        return new DisaggConfig(
                (int) NativeServe.VH_DC_ROLE.get(seg, 0L),
                (int) NativeServe.VH_DC_LOCAL_PEER_ID.get(seg, 0L),
                (int) NativeServe.VH_DC_TRANSFER_TIMEOUT_MS.get(seg, 0L),
                (int) NativeServe.VH_DC_CQ_WAIT_TIMEOUT_MS.get(seg, 0L),
                (byte) NativeServe.VH_DC_MAX_SPANS_PER_WR.get(seg, 0L),
                ((byte) NativeServe.VH_DC_ENABLE_LAYERWISE_PIPELINE.get(seg, 0L)) != 0,
                ((byte) NativeServe.VH_DC_ENABLE_NVLINK_FAST_PATH.get(seg, 0L)) != 0);
    }
}
