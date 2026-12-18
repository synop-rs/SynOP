package rs.synop.serve;

import java.lang.foreign.MemorySegment;
import rs.synop.nativeabi.NativeServe;

/**
 * Live SLO snapshot matching C99 {@code SynopServeSloSnapshot} (80 bytes).
 */
public record SloSnapshot(
        long capturedAtNs,
        long ttftP50Us,
        long ttftP99Us,
        long tpotP50Us,
        long tpotP99Us,
        long queueWaitP99Us,
        long specAcceptedTokens,
        double kvUtilizationRatio,
        double prefixHitRate,
        int kvUsedPages,
        int kvTotalPages
) {
    static SloSnapshot fromNative(MemorySegment seg) {
        return new SloSnapshot(
                (long) NativeServe.VH_SLO_CAPTURED_AT_NS.get(seg, 0L),
                (long) NativeServe.VH_SLO_TTFT_P50_US.get(seg, 0L),
                (long) NativeServe.VH_SLO_TTFT_P99_US.get(seg, 0L),
                (long) NativeServe.VH_SLO_TPOT_P50_US.get(seg, 0L),
                (long) NativeServe.VH_SLO_TPOT_P99_US.get(seg, 0L),
                (long) NativeServe.VH_SLO_QUEUE_WAIT_P99_US.get(seg, 0L),
                (long) NativeServe.VH_SLO_SPEC_ACCEPTED_TOKENS.get(seg, 0L),
                (double) NativeServe.VH_SLO_KV_UTILIZATION_RATIO.get(seg, 0L),
                (double) NativeServe.VH_SLO_PREFIX_HIT_RATE.get(seg, 0L),
                (int) NativeServe.VH_SLO_KV_USED_PAGES.get(seg, 0L),
                (int) NativeServe.VH_SLO_KV_TOTAL_PAGES.get(seg, 0L));
    }
}
