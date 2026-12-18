package rs.synop.framework;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.charset.StandardCharsets;
import java.util.Map;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeFramework;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * Top-level Layer 6 Core Training Framework operations and internal marshalling helpers.
 */
public final class Framework {
    private Framework() {}

    /**
     * Clips {@code grads} in-place to maximum L2 norm {@code maxNorm} and returns the pre-clip L2 norm.
     */
    public static SynopResult<Double> clipGradNormL2(float[] grads, double maxNorm) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment gradsSeg = grads == null
                    ? MemorySegment.NULL
                    : (grads.length == 0
                            ? MemorySegment.NULL
                            : arena.allocateFrom(ValueLayout.JAVA_FLOAT, grads));
            long len = grads == null ? 0L : grads.length;
            MemorySegment outNorm = arena.allocate(ValueLayout.JAVA_DOUBLE);
            int status = (int) NativeFramework.SYNOP_FRAMEWORK_CLIP_GRAD_NORM_L2.invokeExact(
                    gradsSeg, len, maxNorm, outNorm);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            if (grads != null && grads.length > 0) {
                MemorySegment.copy(gradsSeg, ValueLayout.JAVA_FLOAT, 0L, grads, 0, grads.length);
            }
            return SynopResult.ok(outNorm.get(ValueLayout.JAVA_DOUBLE, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    /**
     * Queries the 17-symbol {@code synop-framework} runtime catalog.
     */
    public static SynopResult<FrameworkCatalog> runtimeCatalog() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(NativeFramework.FRAMEWORK_CATALOG_LAYOUT);
            int status = (int) NativeFramework.SYNOP_FRAMEWORK_RUNTIME_CATALOG.invokeExact(out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(FrameworkCatalog.fromNative(out));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    // =========================================================================
    // Package-Private Marshalling Helpers
    // =========================================================================

    static String readFixedCString(MemorySegment seg, long offset, long maxLen) {
        int len = 0;
        while (len < maxLen) {
            byte b = seg.get(ValueLayout.JAVA_BYTE, offset + len);
            if (b == 0) {
                break;
            }
            len++;
        }
        if (len == 0) {
            return "";
        }
        byte[] bytes = new byte[len];
        MemorySegment.copy(seg, ValueLayout.JAVA_BYTE, offset, bytes, 0, len);
        return new String(bytes, StandardCharsets.UTF_8);
    }

    record MetricArrays(MemorySegment keysPtr, MemorySegment valsPtr, long count) {}

    static MetricArrays packMetrics(Arena arena, Map<String, Double> metrics) {
        if (metrics == null || metrics.isEmpty()) {
            return new MetricArrays(MemorySegment.NULL, MemorySegment.NULL, 0L);
        }
        int n = metrics.size();
        MemorySegment keysPtr = arena.allocate(ValueLayout.ADDRESS, n);
        MemorySegment valsPtr = arena.allocate(ValueLayout.JAVA_DOUBLE, n);
        int i = 0;
        for (Map.Entry<String, Double> entry : metrics.entrySet()) {
            String k = entry.getKey();
            Double v = entry.getValue();
            keysPtr.setAtIndex(
                    ValueLayout.ADDRESS,
                    i,
                    k == null ? MemorySegment.NULL : arena.allocateFrom(k, StandardCharsets.UTF_8));
            valsPtr.setAtIndex(ValueLayout.JAVA_DOUBLE, i, v == null ? Double.NaN : v);
            i++;
        }
        return new MetricArrays(keysPtr, valsPtr, n);
    }
}
