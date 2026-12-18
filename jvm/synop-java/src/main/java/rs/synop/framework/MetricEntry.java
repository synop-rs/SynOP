package rs.synop.framework;

import java.lang.foreign.MemorySegment;
import rs.synop.nativeabi.NativeFramework;

/**
 * Immutable scalar metric entry mirroring {@code SynopMetricEntry} (72 bytes).
 */
public record MetricEntry(String key, double value) {
    public static MetricEntry fromNative(MemorySegment seg) {
        double val = (double) NativeFramework.VH_METRIC_VALUE.get(seg, 0L);
        String key = Framework.readFixedCString(
                seg, NativeFramework.OFF_METRIC_KEY, NativeFramework.LEN_METRIC_KEY);
        return new MetricEntry(key, val);
    }
}
