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
 * RAII wrapper over {@code SynopStepSummaryHandle}.
 */
public final class StepSummary implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private StepSummary(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<StepSummary> create(
            long step,
            double loss,
            double gradNorm,
            long weightGeneration,
            Map<String, Double> metrics) {
        try (Arena arena = Arena.ofConfined()) {
            Framework.MetricArrays packed = Framework.packMetrics(arena, metrics);
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeFramework.SYNOP_FRAMEWORK_STEP_SUMMARY_NEW.invokeExact(
                    step,
                    loss,
                    gradNorm,
                    weightGeneration,
                    packed.keysPtr(),
                    packed.valsPtr(),
                    packed.count(),
                    out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new StepSummary(out.get(ValueLayout.ADDRESS, 0L)));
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
                NativeFramework.SYNOP_FRAMEWORK_STEP_SUMMARY_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<StepSummaryInfo> info() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(NativeFramework.STEP_SUMMARY_INFO_LAYOUT);
            int status = (int) NativeFramework.SYNOP_FRAMEWORK_STEP_SUMMARY_INFO.invokeExact(
                    handle.get(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(StepSummaryInfo.fromNative(out));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<MetricEntry> metricAt(long index) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(NativeFramework.METRIC_ENTRY_LAYOUT);
            int status = (int) NativeFramework.SYNOP_FRAMEWORK_STEP_SUMMARY_METRIC_AT.invokeExact(
                    handle.get(), index, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(MetricEntry.fromNative(out));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
