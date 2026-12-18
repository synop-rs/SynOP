package rs.synop.framework;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.charset.StandardCharsets;
import java.util.OptionalDouble;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeFramework;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * RAII wrapper over {@code SynopMetricMapHandle}.
 */
public final class MetricMap implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private MetricMap(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<MetricMap> create() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeFramework.SYNOP_FRAMEWORK_METRIC_MAP_NEW.invokeExact(out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new MetricMap(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public boolean isValid() {
        return !handle.get().equals(MemorySegment.NULL);
    }

    MemorySegment rawHandle() {
        return handle.get();
    }

    @Override
    public void close() {
        MemorySegment h = handle.getAndSet(MemorySegment.NULL);
        if (!h.equals(MemorySegment.NULL)) {
            try {
                NativeFramework.SYNOP_FRAMEWORK_METRIC_MAP_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<Void> insert(String key, double value) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment keySeg = key == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(key, StandardCharsets.UTF_8);
            int status = (int) NativeFramework.SYNOP_FRAMEWORK_METRIC_MAP_INSERT.invokeExact(
                    handle.get(), keySeg, value);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(null);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<OptionalDouble> get(String key) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment keySeg = key == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(key, StandardCharsets.UTF_8);
            MemorySegment outVal = arena.allocate(ValueLayout.JAVA_DOUBLE);
            MemorySegment outFound = arena.allocate(ValueLayout.JAVA_BOOLEAN);
            int status = (int) NativeFramework.SYNOP_FRAMEWORK_METRIC_MAP_GET.invokeExact(
                    handle.get(), keySeg, outVal, outFound);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            if (outFound.get(ValueLayout.JAVA_BOOLEAN, 0L)) {
                return SynopResult.ok(OptionalDouble.of(outVal.get(ValueLayout.JAVA_DOUBLE, 0L)));
            }
            return SynopResult.ok(OptionalDouble.empty());
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Long> len() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeFramework.SYNOP_FRAMEWORK_METRIC_MAP_LEN.invokeExact(
                    handle.get(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_LONG, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<MetricEntry> entryAt(long index) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(NativeFramework.METRIC_ENTRY_LAYOUT);
            int status = (int) NativeFramework.SYNOP_FRAMEWORK_METRIC_MAP_ENTRY_AT.invokeExact(
                    handle.get(), index, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(MetricEntry.fromNative(out));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Void> extendWithPrefix(String prefix, MetricMap other) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment prefixSeg = prefix == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(prefix, StandardCharsets.UTF_8);
            MemorySegment otherHandle = other == null ? MemorySegment.NULL : other.rawHandle();
            int status = (int) NativeFramework.SYNOP_FRAMEWORK_METRIC_MAP_EXTEND_WITH_PREFIX
                    .invokeExact(handle.get(), prefixSeg, otherHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(null);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
