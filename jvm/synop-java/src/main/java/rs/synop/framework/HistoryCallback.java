package rs.synop.framework;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.Map;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeFramework;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * RAII wrapper over {@code SynopHistoryCallbackHandle}.
 */
public final class HistoryCallback implements AutoCloseable {
    public record RecordedStepInfo(long step, long metricCount) {}

    private final AtomicReference<MemorySegment> handle;

    private HistoryCallback(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<HistoryCallback> create() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeFramework.SYNOP_FRAMEWORK_HISTORY_CALLBACK_NEW.invokeExact(out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new HistoryCallback(out.get(ValueLayout.ADDRESS, 0L)));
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
                NativeFramework.SYNOP_FRAMEWORK_HISTORY_CALLBACK_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<Void> recordStep(long step, double loss, Map<String, Double> metrics) {
        try (Arena arena = Arena.ofConfined()) {
            Framework.MetricArrays packed = Framework.packMetrics(arena, metrics);
            int status = (int) NativeFramework.SYNOP_FRAMEWORK_HISTORY_CALLBACK_RECORD_STEP
                    .invokeExact(
                            handle.get(),
                            step,
                            loss,
                            packed.keysPtr(),
                            packed.valsPtr(),
                            packed.count());
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(null);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Long> stepCount() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeFramework.SYNOP_FRAMEWORK_HISTORY_CALLBACK_STEP_COUNT
                    .invokeExact(handle.get(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_LONG, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<RecordedStepInfo> stepInfoAt(long index) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outStep = arena.allocate(ValueLayout.JAVA_LONG);
            MemorySegment outMetricCount = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeFramework.SYNOP_FRAMEWORK_HISTORY_CALLBACK_STEP_INFO_AT
                    .invokeExact(handle.get(), index, outStep, outMetricCount);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new RecordedStepInfo(
                    outStep.get(ValueLayout.JAVA_LONG, 0L),
                    outMetricCount.get(ValueLayout.JAVA_LONG, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<MetricEntry> stepMetricAt(long stepIndex, long metricIndex) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(NativeFramework.METRIC_ENTRY_LAYOUT);
            int status = (int) NativeFramework.SYNOP_FRAMEWORK_HISTORY_CALLBACK_STEP_METRIC_AT
                    .invokeExact(handle.get(), stepIndex, metricIndex, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(MetricEntry.fromNative(out));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Long> syncCount() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeFramework.SYNOP_FRAMEWORK_HISTORY_CALLBACK_SYNC_COUNT
                    .invokeExact(handle.get(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_LONG, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Long> checkpointCount() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeFramework.SYNOP_FRAMEWORK_HISTORY_CALLBACK_CHECKPOINT_COUNT
                    .invokeExact(handle.get(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_LONG, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
