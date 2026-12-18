package rs.synop.serve;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeServe;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;
import rs.synop.serve.ServeOutputs.HdrHistogramSummary;
import rs.synop.serve.ServeOutputs.MinMaxUs;

/**
 * RAII wrapper over {@code SynopServeHdrHistogramHandle}.
 */
public final class HdrHistogram implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private HdrHistogram(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<HdrHistogram> create() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeServe.SYNOP_SERVE_HDR_HISTOGRAM_NEW.invokeExact(out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new HdrHistogram(out.get(ValueLayout.ADDRESS, 0L)));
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
                NativeServe.SYNOP_SERVE_HDR_HISTOGRAM_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<Void> recordUs(long latencyUs) {
        try {
            int status = (int) NativeServe.SYNOP_SERVE_HDR_HISTOGRAM_RECORD_US.invokeExact(
                    handle.get(), latencyUs);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(null);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<HdrHistogramSummary> summary() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outCount = arena.allocate(ValueLayout.JAVA_LONG);
            MemorySegment outMean = arena.allocate(ValueLayout.JAVA_DOUBLE);
            MemorySegment outMinMax = arena.allocate(NativeServe.MIN_MAX_US_LAYOUT);
            int status = (int) NativeServe.SYNOP_SERVE_HDR_HISTOGRAM_SUMMARY.invokeExact(
                    handle.get(), outCount, outMean, outMinMax);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new HdrHistogramSummary(
                    outCount.get(ValueLayout.JAVA_LONG, 0L),
                    outMean.get(ValueLayout.JAVA_DOUBLE, 0L),
                    MinMaxUs.fromNative(outMinMax)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Long> percentileUs(double quantile) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outUs = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeServe.SYNOP_SERVE_HDR_HISTOGRAM_PERCENTILE_US.invokeExact(
                    handle.get(), quantile, outUs);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outUs.get(ValueLayout.JAVA_LONG, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
