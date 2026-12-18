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
 * RAII wrapper over {@code SynopTrainRunSummaryHandle}.
 */
public final class TrainRunSummary implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private TrainRunSummary(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<TrainRunSummary> create(
            long totalSteps,
            boolean stoppedEarly,
            double finalLoss,
            long finalWeightGeneration,
            Map<String, Double> metrics) {
        try (Arena arena = Arena.ofConfined()) {
            Framework.MetricArrays packed = Framework.packMetrics(arena, metrics);
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeFramework.SYNOP_FRAMEWORK_TRAIN_RUN_SUMMARY_NEW.invokeExact(
                    totalSteps,
                    stoppedEarly,
                    finalLoss,
                    finalWeightGeneration,
                    packed.keysPtr(),
                    packed.valsPtr(),
                    packed.count(),
                    out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new TrainRunSummary(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public boolean isValid() {
        return !handle.get().equals(MemorySegment.NULL);
    }

    @Override
    public void close() {
        MemorySegment h = handle.getAndSet(MemorySegment.NULL);
        if (!h.equals(MemorySegment.NULL)) {
            try {
                NativeFramework.SYNOP_FRAMEWORK_TRAIN_RUN_SUMMARY_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<TrainRunSummaryInfo> info() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(NativeFramework.TRAIN_RUN_SUMMARY_INFO_LAYOUT);
            int status = (int) NativeFramework.SYNOP_FRAMEWORK_TRAIN_RUN_SUMMARY_INFO.invokeExact(
                    handle.get(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(TrainRunSummaryInfo.fromNative(out));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<MetricEntry> metricAt(long index) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(NativeFramework.METRIC_ENTRY_LAYOUT);
            int status = (int) NativeFramework.SYNOP_FRAMEWORK_TRAIN_RUN_SUMMARY_METRIC_AT
                    .invokeExact(handle.get(), index, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(MetricEntry.fromNative(out));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
