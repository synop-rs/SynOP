package rs.synop.inspect;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.inspect.InspectTypes.HwTelemetrySampleInfo;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeInspect;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * RAII wrapper over {@code SynopTelemetryCollectorHandle} (hardware telemetry ring buffer).
 */
public final class TelemetryCollector implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private TelemetryCollector(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<TelemetryCollector> create(long maxSamples) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeInspect.SYNOP_INSPECT_TELEMETRY_NEW.invokeExact(maxSamples, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new TelemetryCollector(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public boolean isValid() {
        return !handle.get().equals(MemorySegment.NULL);
    }

    public MemorySegment rawHandle() {
        return handle.get();
    }

    @Override
    public void close() {
        MemorySegment h = handle.getAndSet(MemorySegment.NULL);
        if (!h.equals(MemorySegment.NULL)) {
            try {
                NativeInspect.SYNOP_INSPECT_TELEMETRY_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<Void> record(
            long allocatedBytes, long peakBytes, long kernelLaunches, long elapsedUs) {
        try {
            int status = (int) NativeInspect.SYNOP_INSPECT_TELEMETRY_RECORD.invokeExact(
                    rawHandle(), allocatedBytes, peakBytes, kernelLaunches, elapsedUs);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(null);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Long> maxPeakBytes() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeInspect.SYNOP_INSPECT_TELEMETRY_MAX_PEAK_BYTES.invokeExact(
                    rawHandle(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_LONG, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<HwTelemetrySampleInfo[]> snapshot() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outCount = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeInspect.SYNOP_INSPECT_TELEMETRY_SNAPSHOT.invokeExact(
                    rawHandle(), MemorySegment.NULL, 0L, outCount);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            int count = Math.toIntExact(outCount.get(ValueLayout.JAVA_LONG, 0L));
            if (count == 0) {
                return SynopResult.ok(new HwTelemetrySampleInfo[0]);
            }
            MemorySegment arr = arena.allocate(NativeInspect.HW_TELEMETRY_SAMPLE_INFO_LAYOUT, count);
            status = (int) NativeInspect.SYNOP_INSPECT_TELEMETRY_SNAPSHOT.invokeExact(
                    rawHandle(), arr, (long) count, outCount);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            long stride = NativeInspect.HW_TELEMETRY_SAMPLE_INFO_LAYOUT.byteSize();
            HwTelemetrySampleInfo[] samples = new HwTelemetrySampleInfo[count];
            for (int i = 0; i < count; i++) {
                MemorySegment elem = arr.asSlice((long) i * stride, stride);
                samples[i] = new HwTelemetrySampleInfo(
                        (long) NativeInspect.VH_TEL_TIMESTAMP_NS.get(elem, 0L),
                        (long) NativeInspect.VH_TEL_ALLOCATED_BYTES.get(elem, 0L),
                        (long) NativeInspect.VH_TEL_PEAK_BYTES.get(elem, 0L),
                        (long) NativeInspect.VH_TEL_KERNEL_LAUNCHES.get(elem, 0L),
                        (long) NativeInspect.VH_TEL_ELAPSED_US.get(elem, 0L));
            }
            return SynopResult.ok(samples);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
